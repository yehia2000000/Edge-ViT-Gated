#ifndef __DATATYPES_HPP__
#define __DATATYPES_HPP__

#include "model.hpp"
#include <ap_fixed.h>
#include <hls_vector.h>

typedef ap_fixed<32, 10> fm_t;
typedef ap_fixed<16, 2> wt_linear_t;
typedef ap_fixed<16, 4> wt_attn_bias_t;   // real YOLOS-Tiny: max|w| 2.97
typedef ap_fixed<16, 5> wt_bias_t;
typedef ap_fixed<16, 4> wt_norm_t;        // real YOLOS-Tiny: max|w| 2.79
typedef ap_fixed<16, 2> wt_patch_embed_t; // real YOLOS-Tiny: max|w| 1.55 after folding 1/std
typedef ap_ufixed<16, 1> wt_reuse_t;      // bilinear weights of reused tokens, [0, 1]

typedef ap_ufixed<8, 0> pixel_t;
typedef pixel_t image_t[INPUT_CHANNELS][INPUT_HEIGHT][INPUT_WIDTH];

#endif
