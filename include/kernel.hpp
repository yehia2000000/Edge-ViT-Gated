#ifndef __KERNEL_HPP__
#define __KERNEL_HPP__

#include "dcl.hpp"
#include "attention.hpp"
#include "layernorm.hpp"
#include "token_gate.hpp"

// ============================================================================
// ViT_compute: plain 12-layer ViT backbone with codec-driven token reuse.
//
// Gating ports (new vs Edge-MoE):
//   active_list[num_active]  : tokens computed in every layer (Q, attention, proj, FFN)
//   reuse_list[num_reused]   : tokens not computed; after each layer
//        x[t] = sum_i reuse_w[j][i] * layer_cache_prev[layer][reuse_src[j][i]]
//   layer_cache_prev[layer]  : every layer's output from the previous frame (read)
//   layer_cache_cur[layer]   : every layer's output of this frame (written); the host
//                              swaps the two buffers between frames
//   num_active == NUM_PATCHES and num_reused == 0 : dense (identical to ungated)
// K and V are always computed for all tokens. The first frame and I-frames run dense.
// ============================================================================

extern "C"
{
    void ViT_compute(
        unsigned int num_images,
        bool reload_one_time_weights,
        image_t images[],
        patch_blocks_t x[],
        patch_blocks_t tmp1,
        patch_blocks_t tmp2,
        patch_blocks_t tmp3,
        patch_blocks_t tmp4,
        fm_block_t tmp_hidden[NUM_PATCHES * ceildiv(VIT_HIDDEN_DIM, FEATURE_BLOCK_SIZE)],
        qxk_out_t attn,
        softmax_info_t attn_softmax_info,
        wt_patch_embed_t patch_embed_weights[FEATURE_DIM][INPUT_CHANNELS][PATCH_HEIGHT][PATCH_WIDTH],
        wt_bias_t patch_embed_bias[FEATURE_DIM],
        patch_blocks_t pos_embed,
        wt_linear_t attn_weights[NUM_LAYERS][NUM_ATTN_LINEAR][FEATURE_DIM][FEATURE_DIM],
        wt_attn_bias_t attn_bias[NUM_LAYERS][NUM_ATTN_LINEAR][FEATURE_DIM],
        wt_linear_t vit_weights_l1[NUM_LAYERS][VIT_HIDDEN_DIM][FEATURE_DIM],
        wt_bias_t vit_bias_l1[NUM_LAYERS][VIT_HIDDEN_DIM],
        wt_linear_t vit_weights_l2[NUM_LAYERS][FEATURE_DIM][VIT_HIDDEN_DIM],
        wt_bias_t vit_bias_l2[NUM_LAYERS][FEATURE_DIM],
        wt_norm_t norm_weights[NUM_LAYERS][NUM_LAYER_NORMS][FEATURE_DIM],
        wt_bias_t norm_bias[NUM_LAYERS][NUM_LAYER_NORMS][FEATURE_DIM],
        const unsigned int active_list[NUM_PATCHES],
        unsigned int num_active,
        const unsigned int reuse_list[NUM_PATCHES],
        const unsigned int reuse_src[NUM_PATCHES][REUSE_TAPS],
        const wt_reuse_t reuse_w[NUM_PATCHES][REUSE_TAPS],
        unsigned int num_reused,
        patch_blocks_t layer_cache_prev[NUM_LAYERS],
        patch_blocks_t layer_cache_cur[NUM_LAYERS],
        unsigned int debug_id
    );
}

#endif
