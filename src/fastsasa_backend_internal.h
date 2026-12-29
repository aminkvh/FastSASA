#ifndef FASTSASA_BACKEND_INTERNAL_H
#define FASTSASA_BACKEND_INTERNAL_H

#include "fastsasa.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Runs body(context, i) for every i in [0, n) on the CPU worker pool; serial
 * when n is 1, the pool has one thread or no thread can be started. body
 * must not throw. Used by the GPU backends to pack frames and form per-frame
 * sums. */
void fastsasa_cpu_parallel_for(int n, void (*body)(void *context, int index), void *context);

int fastsasa_context_vulkan_frames(fastsasa_context *context,
                                 const fastsasa_sr_input *input,
                                 const double *frame_x,
                                 const double *frame_y,
                                 const double *frame_z,
                                 int n_frames,
                                 int lee_richards,
                                 double *atom_sasa_frames,
                                 double *total_sasa_frames,
                                 double *residue_sasa_frames,
                                 double *selection_sasa_frames);

/* Contexts for parallel trajectory frames: lanes[0] is primary, the rest
 * are owned by it and reused across calls. *n_lanes is the count wanted on
 * entry and the count granted on return; NULL when only one is granted. */
fastsasa_context **fastsasa_context_frame_lanes(fastsasa_context *primary, int n_frames, int *n_lanes);

/* Many frames per CUDA launch; fastsasa_device.h describes the calls. The
 * context's precision applies. Not available on Vulkan contexts, whose
 * batching is behind fastsasa_context_vulkan_frames(). */
int fastsasa_context_merged_submit(fastsasa_context *context, const fastsasa_sr_input *input,
                                   int n_frames, int fresh, int *accepted);
int fastsasa_context_merged_wait(fastsasa_context *context, const double **areas);

/* A pool of up to *n contexts like primary (which is the first and owns the
 * rest) for launches in flight together. *n returns the number available. */
fastsasa_context **fastsasa_context_lanes(fastsasa_context *primary, int *n);

#ifdef __cplusplus
}
#endif

#endif
