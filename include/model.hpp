#ifndef __MODEL_HPP__
#define __MODEL_HPP__

// ============================================================================
// Plain ViT backbone (all 12 blocks dense FFN; the MoE path of Edge-MoE is gone).
//
// Dimensions match YOLOS-Tiny / DeiT-Tiny: hidden 192, 3 heads, MLP 768, 12 layers.
// Geometry is CIF so that one 16x16 H.264 macroblock == one ViT patch token.
//
// Token layout (NUM_PATCHES = total tokens the kernel processes):
//   token 0                                  : CLS
//   tokens 1 .. NUM_IMAGE_PATCHES             : image patches, raster order
//                                               (token = macroblock index + 1)
//   tokens NUM_IMAGE_PATCHES+1 .. end         : YOLOS detection tokens
// Set NUM_DET_TOKENS = 0 for a plain DeiT-style classifier backbone.
// ============================================================================

constexpr unsigned int INPUT_CHANNELS = 3;
constexpr unsigned int INPUT_WIDTH = 352;   // CIF
constexpr unsigned int INPUT_HEIGHT = 288;  // CIF

constexpr unsigned int FEATURE_DIM = 192;
constexpr unsigned int VIT_HIDDEN_DIM = 768;

constexpr unsigned int PATCH_WIDTH = 16;
constexpr unsigned int PATCH_HEIGHT = 16;

constexpr unsigned int NUM_PATCH_COLS = INPUT_WIDTH / PATCH_WIDTH;     // 22
constexpr unsigned int NUM_PATCH_ROWS = INPUT_HEIGHT / PATCH_HEIGHT;   // 18
constexpr unsigned int NUM_IMAGE_PATCHES = NUM_PATCH_COLS * NUM_PATCH_ROWS;  // 396
constexpr unsigned int NUM_DET_TOKENS = 100;                           // YOLOS
constexpr unsigned int FIRST_DET_TOKEN = 1 + NUM_IMAGE_PATCHES;
constexpr unsigned int NUM_PATCHES = 1 + NUM_IMAGE_PATCHES + NUM_DET_TOKENS;  // 497

constexpr unsigned int NUM_LAYERS = 12;
constexpr unsigned int NUM_HEADS = 3;

#endif
