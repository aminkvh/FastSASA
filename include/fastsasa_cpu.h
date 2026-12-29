#ifndef FASTSASA_CPU_H
#define FASTSASA_CPU_H

#include "fastsasa_trajectory.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int fastsasa_cpu_default_threads(void);

int fastsasa_cpu_shrake_rupley(int n_atoms,
                            int n_points,
                            const double *x,
                            const double *y,
                            const double *z,
                            const double *expanded_radii,
                            const double *test_points,
                            int n_threads,
                            double *sasa);

/*
 * Same as fastsasa_cpu_shrake_rupley, but precision selects
 * FASTSASA_PRECISION_FP64 (default, identical to fastsasa_cpu_shrake_rupley)
 * or FASTSASA_PRECISION_FP32 (see fastsasa.h) for faster reduced-precision
 * compute. Input and output arrays stay double either way; only the internal
 * arithmetic changes precision.
 */
int fastsasa_cpu_shrake_rupley_precision(int n_atoms,
                                       int n_points,
                                       const double *x,
                                       const double *y,
                                       const double *z,
                                       const double *expanded_radii,
                                       const double *test_points,
                                       int n_threads,
                                       int precision,
                                       double *sasa);

/*
 * Shrake-Rupley for the listed centre atoms only, with every atom still
 * acting as an occluder; the other entries of sasa are set to zero. The
 * computed values equal fastsasa_cpu_shrake_rupley_precision's bit for bit,
 * at a cost proportional to n_centers. Used for selection analysis where
 * the rest of the system is context only.
 */
int fastsasa_cpu_shrake_rupley_centers(int n_atoms,
                                       int n_points,
                                       const double *x,
                                       const double *y,
                                       const double *z,
                                       const double *expanded_radii,
                                       const double *test_points,
                                       int n_threads,
                                       int precision,
                                       const int *centers,
                                       int n_centers,
                                       double *sasa);

/* Mask-accelerated exact Shrake-Rupley (FP64, n_points <= 1024). Same
 * result as fastsasa_cpu_shrake_rupley bit for bit; typically 3-4x faster on
 * the CPU. The one-time direction table (~6 ms at 128 points) is cached per
 * process. fastsasa_cpu_shrake_rupley selects this kernel automatically once
 * the work in the process repays that build, or always/never with
 * FASTSASA_CPU_KERNEL=mask|reference; fastsasa_cpu_mask_policy() reports
 * that decision. Returns -100 for inputs the kernel does not handle. */
int fastsasa_cpu_shrake_rupley_mask(int n_atoms,
                                    int n_points,
                                    const double *x,
                                    const double *y,
                                    const double *z,
                                    const double *expanded_radii,
                                    const double *test_points,
                                    int n_threads,
                                    double *sasa);
/* Neighbour-list cells are this much wider than the largest reach, so that
 * rounding in floor((x - min) / cell) cannot put an overlapping pair more
 * cells apart than the stencil covers: the quotient is off by a few units in
 * the last place of (box / cell), which reaches 0.1% only for grids of more
 * than about 1,000 cells to a side in FP32 and never in FP64. The Vulkan
 * backend, whose FP32 shaders also decide FP64 results on some devices,
 * widens the cells of such grids further. */
#define FASTSASA_CELL_PAD 1.001

/* Centre distance below which a neighbour's cap direction is not trusted and
 * all its points go through the exact test: (6 + 9 R_max / R_i) u extent /
 * dot_pad, with u = 2^-24 and extent bounding the box-local coordinates.
 * Derivation at kDotPad in src/fastsasa_cpu_mask.cc; the GPU kernels
 * evaluate the same formula. */
#define FASTSASA_FLOAT_UNIT 5.9604644775390625e-8
static inline double
fastsasa_cpu_mask_near_distance(double extent, double radius, double max_radius, double dot_pad)
{
    return (6.0 + 9.0 * max_radius / radius) * FASTSASA_FLOAT_UNIT * extent / dot_pad;
}

int fastsasa_cpu_mask_policy(int n_atoms, int n_points, const double *test_points, int n_threads);

/* Read-only view of the cached direction table, for backends that run the
 * same mask construction on a device. entry[(bin * threshold_bins + q) * 2 *
 * words + w] holds the blocked row (w < words) then the band row; bins are
 * an octahedral resolution x resolution grid; q = floor((t + 1) *
 * threshold_bins / 2) clamped. Release the handle when the view is no
 * longer needed; the table itself stays cached in the process. */
typedef struct fastsasa_cpu_mask_table_view {
    int n_points;
    int words;
    int resolution;
    int threshold_bins;
    double dot_pad;
    double max_delta;
    const double *delta;              /* resolution * resolution */
    const uint64_t *entry;
    size_t entry_count;               /* number of 64-bit words in entry */
} fastsasa_cpu_mask_table_view;
void *fastsasa_cpu_mask_table_acquire(int n_points, const double *test_points, fastsasa_cpu_mask_table_view *view);
void fastsasa_cpu_mask_table_release(void *handle);
/* FP32 counterpart: bit-identical to fastsasa_cpu_shrake_rupley_precision at
 * FASTSASA_PRECISION_FP32, selected by the same policy. */
int fastsasa_cpu_shrake_rupley_mask_fp32(int n_atoms,
                                         int n_points,
                                         const double *x,
                                         const double *y,
                                         const double *z,
                                         const double *expanded_radii,
                                         const double *test_points,
                                         int n_threads,
                                         double *sasa);

/*
 * Writes a row-major n_atoms x n_points mask marking which Shrake-Rupley
 * test points on each atom's probe-expanded sphere are solvent accessible.
 * Uses the identical point test as fastsasa_cpu_shrake_rupley, so
 * (row sum / n_points) * 4 * pi * expanded_radius^2 equals the atom SASA.
 * Intended for surface visualization exports.
 */
int fastsasa_cpu_exposed_points(int n_atoms,
                              int n_points,
                              const double *x,
                              const double *y,
                              const double *z,
                              const double *expanded_radii,
                              const double *test_points,
                              int n_threads,
                              unsigned char *exposed);

int fastsasa_cpu_lee_richards(int n_atoms,
                           int n_slices,
                           const double *x,
                           const double *y,
                           const double *z,
                           const double *expanded_radii,
                           int n_threads,
                           double *sasa);

/*
 * Lee-Richards area of one atom with a brute-force neighbour scan; used by
 * the CUDA backend to recompute the rare atoms whose slice exceeds the
 * device arc buffer, so GPU results stay bit-identical to this reference.
 */
int fastsasa_cpu_lee_richards_atom(int n_atoms,
                                 int n_slices,
                                 const double *x,
                                 const double *y,
                                 const double *z,
                                 const double *expanded_radii,
                                 int atom,
                                 double *area);

/*
 * Lee-Richards areas of the listed atoms only (areas[i] for centers[i]),
 * using the threaded cell-list path; bit-identical to the full calculation.
 * The GPU backends use it to recompute atoms that overflow their arc buffers.
 */
int fastsasa_cpu_lee_richards_centers(int n_atoms,
                                      int n_slices,
                                      const double *x,
                                      const double *y,
                                      const double *z,
                                      const double *expanded_radii,
                                      int n_threads,
                                      const int *centers,
                                      int n_centers,
                                      double *areas);

int fastsasa_cpu_calc_trajectory_soa(const fastsasa_topology *topology,
                                   const fastsasa_soa_frames *frames,
                                   const fastsasa_parameters *parameters,
                                   int n_threads,
                                   double *total_sasa,
                                   double *atom_sasa_frames,
                                   double *residue_sasa_frames);

int fastsasa_cpu_calc_trajectory_soa_selection(const fastsasa_topology *topology,
                                             const fastsasa_soa_frames *frames,
                                             const unsigned int *selection_masks,
                                             int n_selections,
                                             const fastsasa_parameters *parameters,
                                             int n_threads,
                                             double *total_sasa,
                                             double *selection_sasa_frames);

#ifdef __cplusplus
}
#endif

#endif
