#include "fastsasa_trajectory.h"
#include "fastsasa_backend_internal.h"
#include "fastsasa_cpu.h"
#include "fastsasa_device.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double FASTSASA_TRAJ_PI = 3.141592653589793238462643383279502884;

static int
trajectory_parameters(const fastsasa_parameters *parameters,
                      double *probe_radius,
                      int *n_points,
                      int *algorithm)
{
    *probe_radius = parameters != NULL ? parameters->probe_radius : 1.4;
    *n_points = parameters != NULL ? parameters->n_points : 100;
    *algorithm = parameters != NULL ? parameters->algorithm : FASTSASA_ALGORITHM_SHRAKE_RUPLEY;
    return *probe_radius >= 0.0 && *n_points > 0 &&
           (*algorithm == FASTSASA_ALGORITHM_SHRAKE_RUPLEY ||
            *algorithm == FASTSASA_ALGORITHM_LEE_RICHARDS);
}

static double *
expanded_radii_new(const double *radii,
                   int n_atoms,
                   double probe_radius)
{
    double *expanded = (double *)malloc(sizeof(double) * (size_t)n_atoms);

    if (expanded == NULL) return NULL;
    for (int atom = 0; atom < n_atoms; ++atom) expanded[atom] = radii[atom] + probe_radius;
    return expanded;
}

static double *
test_points_new(int n_points)
{
    const double dlong = FASTSASA_TRAJ_PI * (3.0 - sqrt(5.0));
    const double dz = 2.0 / (double)n_points;
    double longitude = 0.0;
    double z = 1.0 - dz / 2.0;
    double *points = (double *)malloc(sizeof(double) * 3u * (size_t)n_points);

    if (points == NULL) return NULL;
    for (int i = 0; i < n_points; ++i) {
        const double r = sqrt(1.0 - z * z);
        points[3 * i] = cos(longitude) * r;
        points[3 * i + 1] = sin(longitude) * r;
        points[3 * i + 2] = z;
        z -= dz;
        longitude += dlong;
    }
    return points;
}

static int
validate_trajectory_input(const fastsasa_topology *topology,
                          const fastsasa_soa_frames *frames,
                          const fastsasa_parameters *parameters,
                          double *probe_radius,
                          int *n_points,
                          int *algorithm)
{
    if (topology == NULL || frames == NULL) return FASTSASA_INVALID_ARGUMENT;
    if (topology->radii == NULL || topology->n_atoms <= 0) return FASTSASA_INVALID_ARGUMENT;
    if (frames->x == NULL || frames->y == NULL || frames->z == NULL ||
        frames->n_frames <= 0) {
        return FASTSASA_INVALID_ARGUMENT;
    }
    if (!trajectory_parameters(parameters, probe_radius, n_points, algorithm)) {
        return FASTSASA_INVALID_ARGUMENT;
    }
    return FASTSASA_SUCCESS;
}

static int
kahan_add(double value,
          double *sum,
          double *compensation)
{
    const double corrected = value - *compensation;
    const double next = *sum + corrected;

    *compensation = (next - *sum) - corrected;
    *sum = next;
    return FASTSASA_SUCCESS;
}

static int
sum_atoms(const double *atom_sasa,
          int n_atoms,
          double *total)
{
    double compensation = 0.0;

    *total = 0.0;
    for (int atom = 0; atom < n_atoms; ++atom) {
        kahan_add(atom_sasa[atom], total, &compensation);
    }
    return FASTSASA_SUCCESS;
}

static int
sum_residues(const double *atom_sasa,
             const int *residue_ids,
             int n_atoms,
             int n_residues,
             double *residue_sasa)
{
    double *compensation;

    if (residue_ids == NULL || residue_sasa == NULL || n_residues <= 0) {
        return FASTSASA_INVALID_ARGUMENT;
    }
    compensation = (double *)calloc((size_t)n_residues, sizeof(double));
    if (compensation == NULL) return FASTSASA_MEMORY_ERROR;
    memset(residue_sasa, 0, sizeof(double) * (size_t)n_residues);
    for (int atom = 0; atom < n_atoms; ++atom) {
        const int residue = residue_ids[atom];
        if (residue >= 0 && residue < n_residues) {
            kahan_add(atom_sasa[atom], &residue_sasa[residue], &compensation[residue]);
        }
    }
    free(compensation);
    return FASTSASA_SUCCESS;
}

static int
sum_selections(const double *atom_sasa,
               const unsigned int *selection_masks,
               const int *atoms,          /* atom of each area; NULL: all in order */
               int n_areas,
               int n_selections,
               double *selection_sasa)
{
    double *compensation;

    if (selection_masks == NULL || selection_sasa == NULL ||
        n_selections <= 0 || n_selections > 31) {
        return FASTSASA_INVALID_ARGUMENT;
    }
    compensation = (double *)calloc((size_t)n_selections, sizeof(double));
    if (compensation == NULL) return FASTSASA_MEMORY_ERROR;
    memset(selection_sasa, 0, sizeof(double) * (size_t)n_selections);
    for (int area = 0; area < n_areas; ++area) {
        const unsigned int mask = selection_masks[atoms != NULL ? atoms[area] : area];

        for (int selection = 0; selection < n_selections; ++selection) {
            if (mask & (1u << selection)) {
                kahan_add(atom_sasa[area],
                          &selection_sasa[selection],
                          &compensation[selection]);
            }
        }
    }
    free(compensation);
    return FASTSASA_SUCCESS;
}

/* Where the areas of a run of merged frames go; unused outputs are NULL. */
typedef struct {
    const fastsasa_sr_input *input;    /* constants; residue_ids and selections */
    double *atom_sasa;
    double *total_sasa;
    double *residue_sasa;
    double *selection_sasa;
} frame_sinks;

typedef struct {
    const frame_sinks *sinks;
    const double *areas;
    int first;
    int n_areas;                       /* per frame */
    int *status;                       /* per frame */
} collect_job;

static void
collect_frame(void *arg, int index)
{
    const collect_job *job = (const collect_job *)arg;
    const frame_sinks *sinks = job->sinks;
    const fastsasa_sr_input *input = sinks->input;
    const double *areas = job->areas + (size_t)index * (size_t)job->n_areas;
    const size_t frame = (size_t)job->first + (size_t)index;
    int status = FASTSASA_SUCCESS;

    if (sinks->atom_sasa != NULL) {
        memcpy(sinks->atom_sasa + frame * (size_t)input->n_atoms, areas, sizeof(double) * (size_t)job->n_areas);
    }
    if (sinks->total_sasa != NULL) sum_atoms(areas, job->n_areas, &sinks->total_sasa[frame]);
    if (sinks->residue_sasa != NULL) {
        status = sum_residues(areas, input->residue_ids, job->n_areas, input->n_residues,
                              sinks->residue_sasa + frame * (size_t)input->n_residues);
    }
    if (status == FASTSASA_SUCCESS && sinks->selection_sasa != NULL) {
        status = sum_selections(areas, input->selection_masks, input->active_center_indices, job->n_areas,
                                input->n_selections, sinks->selection_sasa + frame * (size_t)input->n_selections);
    }
    job->status[index] = status;
}

/*
 * Runs a Shrake-Rupley trajectory with many frames per CUDA launch and up to
 * three launches in flight: while the device works on two, the host sums the
 * areas of the one just finished and packs the next, both on the CPU pool.
 * Results are the per-frame path's bit for bit. Returns 0 when the launches
 * do not apply or one failed; the caller then runs frame by frame, which
 * also reports the error if the input is at fault.
 */
static int
run_merged_frames(fastsasa_context *context,
                  const fastsasa_soa_frames *frames,
                  const frame_sinks *sinks)
{
    enum { MAX_IN_FLIGHT = 3, MAX_LAUNCH = 128 };
    struct { int first, count, used; } slots[MAX_IN_FLIGHT] = {{0, 0, 0}};
    fastsasa_sr_input input = *sinks->input;
    const int n_areas = input.active_center_indices != NULL ? input.n_active_centers : input.n_atoms;
    int frame_status[MAX_LAUNCH];
    fastsasa_context **lanes;
    int launch;
    int n_lanes;
    int next = 0;
    int ok = 1;

    if (frames->n_frames < 2 || strcmp(fastsasa_context_backend(context), "cuda") != 0) return 0;
    launch = fastsasa_device_merged_frames(input.n_atoms, n_areas, input.n_points, frames->n_frames);
    if (launch <= 0) return 0;
    if (launch > MAX_LAUNCH) launch = MAX_LAUNCH;
    n_lanes = (frames->n_frames - 1) / launch + 1;
    if (n_lanes > MAX_IN_FLIGHT) n_lanes = MAX_IN_FLIGHT;
    lanes = fastsasa_context_lanes(context, &n_lanes);
    if (lanes == NULL) return 0;

    for (int turn = 0, idle = 0; idle < n_lanes; ++turn) {
        const int lane = turn % n_lanes;

        if (slots[lane].count > 0) {
            const double *areas = NULL;
            const int status = fastsasa_context_merged_wait(lanes[lane], &areas);
            collect_job job = {sinks, areas, slots[lane].first, n_areas, frame_status};

            if (status != FASTSASA_SUCCESS) ok = 0;
            if (ok) {
                fastsasa_cpu_parallel_for(slots[lane].count, collect_frame, &job);
                for (int i = 0; i < slots[lane].count; ++i) ok &= frame_status[i] == FASTSASA_SUCCESS;
            }
            slots[lane].count = 0;
        }
        if (ok && next < frames->n_frames) {
            const int left = frames->n_frames - next;
            const size_t offset = (size_t)next * (size_t)input.n_atoms;

            input.x = frames->x + offset;
            input.y = frames->y + offset;
            input.z = frames->z + offset;
            if (fastsasa_context_merged_submit(lanes[lane], &input, left < launch ? left : launch,
                                               !slots[lane].used, &slots[lane].count) != FASTSASA_SUCCESS) {
                /* part of the launch may be queued already */
                (void)fastsasa_context_synchronize(lanes[lane]);
                slots[lane].count = 0;
                ok = 0;
            }
            slots[lane].first = next;
            slots[lane].used = 1;
            next += slots[lane].count;
        }
        idle = slots[lane].count > 0 ? 0 : idle + 1;
    }
    return ok;
}

static int
use_selected_center_optimization(void)
{
    const char *value = getenv("FASTSASA_SELECTED_CENTER");

    return value == NULL || value[0] == '\0' ||
           (strcmp(value, "0") != 0 &&
            strcmp(value, "false") != 0 &&
            strcmp(value, "FALSE") != 0);
}


int
fastsasa_context_calc_trajectory_soa(fastsasa_context *context,
                                   const fastsasa_topology *topology,
                                   const fastsasa_soa_frames *frames,
                                   const fastsasa_parameters *parameters,
                                   double *total_sasa,
                                   double *atom_sasa_frames,
                                   double *residue_sasa_frames)
{
    fastsasa_sr_input input;
    double probe_radius;
    int n_points;
    int algorithm;
    double *expanded_radii;
    double *test_points;
    double *scratch_sasa = NULL;
    int status;

    if (context == NULL || total_sasa == NULL) return FASTSASA_INVALID_ARGUMENT;
    status = validate_trajectory_input(topology, frames, parameters, &probe_radius, &n_points, &algorithm);
    if (status != FASTSASA_SUCCESS) return status;
    if (atom_sasa_frames != NULL && residue_sasa_frames != NULL) return FASTSASA_INVALID_ARGUMENT;
    if (residue_sasa_frames != NULL &&
        (topology->residue_ids == NULL || topology->n_residues <= 0)) {
        return FASTSASA_INVALID_ARGUMENT;
    }

    expanded_radii = expanded_radii_new(topology->radii, topology->n_atoms, probe_radius);
    test_points = algorithm == FASTSASA_ALGORITHM_SHRAKE_RUPLEY ? test_points_new(n_points) : NULL;
    if (expanded_radii == NULL ||
        (algorithm == FASTSASA_ALGORITHM_SHRAKE_RUPLEY && test_points == NULL)) {
        free(expanded_radii);
        free(test_points);
        return FASTSASA_MEMORY_ERROR;
    }
    if (residue_sasa_frames != NULL || algorithm == FASTSASA_ALGORITHM_LEE_RICHARDS) {
        scratch_sasa = (double *)malloc(sizeof(double) * (size_t)topology->n_atoms);
        if (scratch_sasa == NULL) {
            free(expanded_radii);
            free(test_points);
            return FASTSASA_MEMORY_ERROR;
        }
    }

    memset(&input, 0, sizeof(input));
    input.n_atoms = topology->n_atoms;
    input.n_points = n_points;
    input.radii = expanded_radii;
    input.test_points = test_points;
    input.reuse_test_points = 1;
    if (residue_sasa_frames != NULL) {
        input.residue_ids = topology->residue_ids;
        input.n_residues = topology->n_residues;
    }

    if (strcmp(fastsasa_context_backend(context), "vulkan") == 0 &&
        frames->n_frames > 1) {
        status = fastsasa_context_vulkan_frames(
            context, &input, frames->x, frames->y, frames->z,
            frames->n_frames,
            algorithm == FASTSASA_ALGORITHM_LEE_RICHARDS,
            atom_sasa_frames, total_sasa, residue_sasa_frames, NULL);
        if (status == FASTSASA_SUCCESS) {
            free(scratch_sasa);
            free(test_points);
            free(expanded_radii);
            return status;
        }
        /* Batched Vulkan execution is a throughput path; on any failure the
         * validated per-frame loop below remains the correct fallback. */
        status = FASTSASA_SUCCESS;
    }

    if (algorithm == FASTSASA_ALGORITHM_SHRAKE_RUPLEY) {
        const frame_sinks sinks = {&input, atom_sasa_frames, total_sasa, residue_sasa_frames, NULL};

        if (run_merged_frames(context, frames, &sinks)) {
            free(scratch_sasa);
            free(test_points);
            free(expanded_radii);
            return FASTSASA_SUCCESS;
        }
    }

    if (algorithm == FASTSASA_ALGORITHM_SHRAKE_RUPLEY &&
        atom_sasa_frames == NULL &&
        residue_sasa_frames == NULL &&
        frames->n_frames > 1) {
        int n_lanes = fastsasa_recommended_parallel_frames(topology->n_atoms,
                                                         n_points,
                                                         frames->n_frames,
                                                         0);
        if (strcmp(fastsasa_context_backend(context), "vulkan") == 0) n_lanes = 1;
        if (n_lanes > frames->n_frames) n_lanes = frames->n_frames;
        if (n_lanes > 1) {
            fastsasa_context **lanes = fastsasa_context_frame_lanes(context, frames->n_frames, &n_lanes);

            if (lanes != NULL) {
                for (int frame = 0; frame < frames->n_frames && status == FASTSASA_SUCCESS; frame += n_lanes) {
                    const int chunk = frames->n_frames - frame < n_lanes ? frames->n_frames - frame : n_lanes;
                    int submitted = 0;

                    for (int lane = 0; lane < chunk; ++lane) {
                        const int frame_index = frame + lane;

                        input.x = frames->x + (size_t)frame_index * (size_t)topology->n_atoms;
                        input.y = frames->y + (size_t)frame_index * (size_t)topology->n_atoms;
                        input.z = frames->z + (size_t)frame_index * (size_t)topology->n_atoms;
                        status = fastsasa_context_shrake_rupley_cell_list_total_async(lanes[lane],
                                                                                    &input,
                                                                                    &total_sasa[frame_index]);
                        if (status != FASTSASA_SUCCESS) break;
                        ++submitted;
                    }
                    for (int lane = 0; lane < submitted; ++lane) {
                        const int synchronize_status = fastsasa_context_synchronize(lanes[lane]);

                        if (status == FASTSASA_SUCCESS && synchronize_status != FASTSASA_SUCCESS) {
                            status = synchronize_status;
                        }
                    }
                }
                free(scratch_sasa);
                free(test_points);
                free(expanded_radii);
                return status;
            }
        }
    }

    for (int frame = 0; frame < frames->n_frames; ++frame) {
        double *frame_sasa = atom_sasa_frames != NULL
                                 ? atom_sasa_frames + (size_t)frame * (size_t)topology->n_atoms
                                 : scratch_sasa;

        input.x = frames->x + (size_t)frame * (size_t)topology->n_atoms;
        input.y = frames->y + (size_t)frame * (size_t)topology->n_atoms;
        input.z = frames->z + (size_t)frame * (size_t)topology->n_atoms;
        input.residue_sasa = residue_sasa_frames != NULL
                                  ? residue_sasa_frames + (size_t)frame * (size_t)topology->n_residues
                                  : NULL;

        if (algorithm == FASTSASA_ALGORITHM_LEE_RICHARDS) {
            frame_sasa = atom_sasa_frames != NULL
                             ? atom_sasa_frames + (size_t)frame * (size_t)topology->n_atoms
                             : scratch_sasa;
            status = fastsasa_context_lee_richards(context, &input, frame_sasa);
            if (status == FASTSASA_SUCCESS) {
                status = sum_atoms(frame_sasa, topology->n_atoms, &total_sasa[frame]);
            }
            if (status == FASTSASA_SUCCESS && residue_sasa_frames != NULL) {
                status = sum_residues(frame_sasa,
                                      topology->residue_ids,
                                      topology->n_atoms,
                                      topology->n_residues,
                                      input.residue_sasa);
            }
        } else if (frame_sasa != NULL) {
            status = fastsasa_context_shrake_rupley_cell_list(context, &input, frame_sasa);
            if (status == FASTSASA_SUCCESS) {
                status = sum_atoms(frame_sasa, topology->n_atoms, &total_sasa[frame]);
            }
        } else {
            status = fastsasa_context_shrake_rupley_cell_list_total(context,
                                                                  &input,
                                                                  &total_sasa[frame]);
        }
        if (status != FASTSASA_SUCCESS) break;
    }

    free(scratch_sasa);
    free(test_points);
    free(expanded_radii);
    return status;
}

int
fastsasa_context_calc_trajectory_soa_selection(fastsasa_context *context,
                                             const fastsasa_topology *topology,
                                             const fastsasa_soa_frames *frames,
                                             const unsigned int *selection_masks,
                                             int n_selections,
                                             const fastsasa_parameters *parameters,
                                             double *total_sasa,
                                             double *selection_sasa_frames)
{
    fastsasa_sr_input input;
    double probe_radius;
    int n_points;
    int algorithm;
    double *expanded_radii;
    double *test_points;
    double *scratch_sasa = NULL;
    int *active_center_indices = NULL;
    int n_active_centers = 0;
    int need_scratch_sasa;
    int selected_center;
    int status;

    if (context == NULL || selection_sasa_frames == NULL) {
        return FASTSASA_INVALID_ARGUMENT;
    }
    status = validate_trajectory_input(topology, frames, parameters, &probe_radius, &n_points, &algorithm);
    if (status != FASTSASA_SUCCESS) return status;
    if (selection_masks == NULL || n_selections <= 0 || n_selections > 31) {
        return FASTSASA_INVALID_ARGUMENT;
    }

    expanded_radii = expanded_radii_new(topology->radii, topology->n_atoms, probe_radius);
    test_points = algorithm == FASTSASA_ALGORITHM_SHRAKE_RUPLEY ? test_points_new(n_points) : NULL;
    selected_center = total_sasa == NULL &&
                      algorithm == FASTSASA_ALGORITHM_SHRAKE_RUPLEY &&
                      use_selected_center_optimization();
    need_scratch_sasa = algorithm == FASTSASA_ALGORITHM_LEE_RICHARDS ||
                        total_sasa != NULL ||
                        !selected_center;
    if (need_scratch_sasa) {
        scratch_sasa = (double *)malloc(sizeof(double) * (size_t)topology->n_atoms);
    }
    if (expanded_radii == NULL ||
        (algorithm == FASTSASA_ALGORITHM_SHRAKE_RUPLEY && test_points == NULL) ||
        (need_scratch_sasa && scratch_sasa == NULL)) {
        free(scratch_sasa);
        free(expanded_radii);
        free(test_points);
        return FASTSASA_MEMORY_ERROR;
    }
    if (selected_center) {
        active_center_indices = (int *)malloc(sizeof(int) * (size_t)topology->n_atoms);
        if (active_center_indices == NULL) {
            free(scratch_sasa);
            free(expanded_radii);
            free(test_points);
            return FASTSASA_MEMORY_ERROR;
        }
        for (int atom = 0; atom < topology->n_atoms; ++atom) {
            if (selection_masks[atom] != 0u) {
                active_center_indices[n_active_centers++] = atom;
            }
        }
    }

    memset(&input, 0, sizeof(input));
    input.n_atoms = topology->n_atoms;
    input.n_points = n_points;
    input.radii = expanded_radii;
    input.test_points = test_points;
    input.reuse_test_points = 1;
    input.selection_masks = selection_masks;
    input.n_selections = n_selections;
    if (selected_center) {
        input.active_center_mask = (1u << n_selections) - 1u;
        if (n_active_centers > 0) {
            input.active_center_indices = active_center_indices;
            input.n_active_centers = n_active_centers;
        }
    }

    if (strcmp(fastsasa_context_backend(context), "vulkan") == 0 &&
        frames->n_frames > 1) {
        status = fastsasa_context_vulkan_frames(
            context, &input, frames->x, frames->y, frames->z,
            frames->n_frames,
            algorithm == FASTSASA_ALGORITHM_LEE_RICHARDS,
            NULL, total_sasa, NULL, selection_sasa_frames);
        if (status == FASTSASA_SUCCESS) {
            free(active_center_indices);
            free(scratch_sasa);
            free(test_points);
            free(expanded_radii);
            return status;
        }
        /* Batched Vulkan execution is a throughput path; on any failure the
         * validated per-frame loop below remains the correct fallback. */
        status = FASTSASA_SUCCESS;
    }

    if (algorithm == FASTSASA_ALGORITHM_SHRAKE_RUPLEY && (!selected_center || n_active_centers > 0)) {
        const frame_sinks sinks = {&input, NULL, total_sasa, NULL, selection_sasa_frames};

        if (run_merged_frames(context, frames, &sinks)) {
            free(active_center_indices);
            free(scratch_sasa);
            free(test_points);
            free(expanded_radii);
            return FASTSASA_SUCCESS;
        }
    }

    if (selected_center && frames->n_frames > 1) {
        int n_lanes = fastsasa_recommended_parallel_frames(topology->n_atoms,
                                                         n_points,
                                                         frames->n_frames,
                                                         1);
        if (strcmp(fastsasa_context_backend(context), "vulkan") == 0) n_lanes = 1;
        if (n_lanes > frames->n_frames) n_lanes = frames->n_frames;
        if (n_lanes > 1) {
            fastsasa_context **lanes = fastsasa_context_frame_lanes(context, frames->n_frames, &n_lanes);

            if (lanes != NULL) {
                for (int frame = 0; frame < frames->n_frames && status == FASTSASA_SUCCESS; frame += n_lanes) {
                    const int chunk = frames->n_frames - frame < n_lanes ? frames->n_frames - frame : n_lanes;
                    int submitted = 0;

                    for (int lane = 0; lane < chunk; ++lane) {
                        const int frame_index = frame + lane;

                        input.x = frames->x + (size_t)frame_index * (size_t)topology->n_atoms;
                        input.y = frames->y + (size_t)frame_index * (size_t)topology->n_atoms;
                        input.z = frames->z + (size_t)frame_index * (size_t)topology->n_atoms;
                        input.selection_sasa = selection_sasa_frames + (size_t)frame_index * (size_t)n_selections;
                        status = fastsasa_context_shrake_rupley_cell_list_async(lanes[lane],
                                                                              &input,
                                                                              NULL);
                        if (status != FASTSASA_SUCCESS) break;
                        ++submitted;
                    }
                    for (int lane = 0; lane < submitted; ++lane) {
                        const int synchronize_status = fastsasa_context_synchronize(lanes[lane]);

                        if (status == FASTSASA_SUCCESS && synchronize_status != FASTSASA_SUCCESS) {
                            status = synchronize_status;
                        }
                    }
                }
                free(active_center_indices);
                free(scratch_sasa);
                free(test_points);
                free(expanded_radii);
                return status;
            }
        }
    }

    for (int frame = 0; frame < frames->n_frames; ++frame) {
        input.x = frames->x + (size_t)frame * (size_t)topology->n_atoms;
        input.y = frames->y + (size_t)frame * (size_t)topology->n_atoms;
        input.z = frames->z + (size_t)frame * (size_t)topology->n_atoms;
        input.selection_sasa = selection_sasa_frames + (size_t)frame * (size_t)n_selections;
        if (algorithm == FASTSASA_ALGORITHM_LEE_RICHARDS) {
            status = fastsasa_context_lee_richards(context, &input, scratch_sasa);
            if (status == FASTSASA_SUCCESS) {
                status = sum_selections(scratch_sasa,
                                        selection_masks,
                                        NULL,
                                        topology->n_atoms,
                                        n_selections,
                                        input.selection_sasa);
            }
        } else if (selected_center) {
            status = fastsasa_context_shrake_rupley_cell_list(context, &input, NULL);
        } else {
            status = fastsasa_context_shrake_rupley_cell_list(context, &input, scratch_sasa);
        }
        if (status != FASTSASA_SUCCESS) break;
        if (total_sasa != NULL) {
            status = sum_atoms(scratch_sasa, topology->n_atoms, &total_sasa[frame]);
        }
        if (status != FASTSASA_SUCCESS) break;
    }

    free(active_center_indices);
    free(scratch_sasa);
    free(test_points);
    free(expanded_radii);
    return status;
}
