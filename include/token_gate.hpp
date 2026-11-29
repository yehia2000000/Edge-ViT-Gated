#ifndef __TOKEN_GATE_HPP__
#define __TOKEN_GATE_HPP__

#include "dcl.hpp"

// ============================================================================
// Codec-driven token gating with motion-compensated reuse.
//
// Every token of a frame is either
//   ACTIVE : computed in every layer. The list lives in queue 0 of Edge-MoE's
//            expert queues, so compute_linear's indirect (gather/scatter) path and
//            the gated attention run on these rows only.
//   REUSED : not computed. After each layer its output is
//                x[t] = sum_{i<4} w[t][i] * cache_prev[layer][src[t][i]]
//            i.e. the previous frame's output of that layer, bilinearly interpolated
//            at the position the motion vector points to. A static block uses
//            src = {t, ...}, w = {1, 0, 0, 0}.
// The host (ARM) builds both lists from the H.264 metadata; the hardware does not
// know about macroblock types, residuals or motion vectors.
// Each layer's output is also written to cache_cur[layer] for the next frame; the
// host swaps cache_prev / cache_cur between frames.
// ============================================================================

constexpr unsigned int NUM_TOKEN_QUEUES = 1;
constexpr unsigned int ACTIVE_QUEUE = 0;
constexpr unsigned int REUSE_TAPS = 4;

extern unsigned int expert_queues[NUM_TOKEN_QUEUES][NUM_PATCHES];
extern fm_t expert_scores[NUM_TOKEN_QUEUES][NUM_PATCHES];   // unused (use_score is always false)
extern unsigned int expert_queue_lens[NUM_TOKEN_QUEUES];

// Copy the host's active-token list into queue 0.
// num_active == NUM_PATCHES selects the original dense path inside compute_linear.
void set_active_tokens(const unsigned int active_list[NUM_PATCHES], unsigned int num_active);

// Copy the host's reuse table on chip.
void set_reuse_table(
    const unsigned int reuse_list[NUM_PATCHES],
    const unsigned int reuse_src[NUM_PATCHES][REUSE_TAPS],
    const wt_reuse_t reuse_w[NUM_PATCHES][REUSE_TAPS],
    unsigned int num_reused
);

// x[reuse_list[j]] = sum_i w[j][i] * cache_prev[src[j][i]]   for j < num_reused
void apply_reuse(patch_blocks_t x, patch_blocks_t cache_prev);

// dst = src (all tokens)
void copy_patches(patch_blocks_t src, patch_blocks_t dst);

#endif
