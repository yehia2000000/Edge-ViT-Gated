// ============================================================================
// vit_tb.cpp - C-simulation testbench for the gated ViT kernel (plays the ARM role).
//
//   vit_tb [DATA_DIR] [full|gated] [NUM_FRAMES] [DEBUG_ID] [POLICY] [MV_SOURCE]
//   DEBUG_ID (default 0 = off) stops the kernel early, like Edge-MoE: 256 = after patch
//   embedding, layer*16+8 = after the attention residual, layer*16+12 = after the layer.
//   POLICY    A | B0 | B1 | B2 | B3            (see token_classify.hpp)
//   MV_SOURCE block | gop | prevgop
//   Without them, DATA_DIR/policy.txt ("B0 prevgop", written with the goldens) is used.
//
// DATA_DIR layout (written by scripts/make_synthetic.py or scripts/export_yolos.py):
//   weights/*.float32.bin            kernel weights
//   frames/frame_K.float32.bin       [3][H][W] pixels in [0,1) (u8/256)
//   mb_info.txt                      H.264 macroblock metadata for the same frames
//   golden/full_K.float32.bin        optional: dense reference after layer 11
//   golden/gated_K.float32.bin       optional: gated reference after layer 11
//   golden/active_K.txt              optional: active list the gated golden used
//   golden/reuse_K.txt               optional: reuse table the gated golden used
//                                    (token src0..src3 w0..w3, weights as integer * 2^15)
//
// Per frame: build the active list and the reuse table from mb_info (frame 0 / I-frames:
// dense), run ViT_compute with the layer caches of the previous frame, write
// DATA_DIR/out/x_<mode>_K.float32.bin and compare with golden.
// Exit code 0 only if every compared frame is within MSE_PASS_THRESHOLD.
// ============================================================================

#include "../include/kernel.hpp"
#include "../include/tbutil.hpp"
#include "token_classify.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

constexpr double MSE_PASS_THRESHOLD = 1e-3;

static image_t images[1];
static patch_blocks_t x[1];
static patch_blocks_t tmp1, tmp2, tmp3, tmp4;
static fm_block_t tmp_hidden[NUM_PATCHES * ceildiv(VIT_HIDDEN_DIM, FEATURE_BLOCK_SIZE)];
static qxk_out_t attn;
static softmax_info_t attn_softmax_info;
static wt_patch_embed_t patch_embed_weights_in[FEATURE_DIM][INPUT_CHANNELS][PATCH_HEIGHT][PATCH_WIDTH];
static wt_bias_t patch_embed_bias_in[FEATURE_DIM];
static patch_blocks_t pos_embed;
static wt_linear_t attn_weights[NUM_LAYERS][NUM_ATTN_LINEAR][FEATURE_DIM][FEATURE_DIM];
static wt_attn_bias_t attn_bias[NUM_LAYERS][NUM_ATTN_LINEAR][FEATURE_DIM];
static wt_linear_t vit_weights_l1[NUM_LAYERS][VIT_HIDDEN_DIM][FEATURE_DIM];
static wt_bias_t vit_bias_l1[NUM_LAYERS][VIT_HIDDEN_DIM];
static wt_linear_t vit_weights_l2[NUM_LAYERS][FEATURE_DIM][VIT_HIDDEN_DIM];
static wt_bias_t vit_bias_l2[NUM_LAYERS][FEATURE_DIM];
static wt_norm_t norm_weights[NUM_LAYERS][NUM_LAYER_NORMS][FEATURE_DIM];
static wt_bias_t norm_bias[NUM_LAYERS][NUM_LAYER_NORMS][FEATURE_DIM];
static unsigned int active_list[NUM_PATCHES];
static unsigned int reuse_list[NUM_PATCHES];
static unsigned int reuse_src[NUM_PATCHES][REUSE_TAPS];
static wt_reuse_t reuse_w[NUM_PATCHES][REUSE_TAPS];
static patch_blocks_t layer_cache_a[NUM_LAYERS];
static patch_blocks_t layer_cache_b[NUM_LAYERS];

static string g_dir;

template <typename T>
static bool load(const string& name, T& dst)
{
    string path = g_dir + "/weights/" + name + ".float32.bin";
    ifstream ifs(path, ios::binary);
    if (!ifs) { cerr << "cannot open " << path << endl; return false; }
    read(ifs, dst);
    if (!ifs) { cerr << "short read " << path << endl; return false; }
    return true;
}

static bool load_weights()
{
    bool ok = load("patch_embed_weight", patch_embed_weights_in)
           && load("patch_embed_bias", patch_embed_bias_in)
           && load("pos_embed", pos_embed);
    for (unsigned int l = 0; ok && l < NUM_LAYERS; l++)
    {
        string p = "l" + to_string(l) + "_";
        ifstream qkv(g_dir + "/weights/" + p + "qkv_weight.float32.bin", ios::binary);
        read(qkv, attn_weights[l][ATTN_Q]); read(qkv, attn_weights[l][ATTN_K]); read(qkv, attn_weights[l][ATTN_V]);
        ifstream qkvb(g_dir + "/weights/" + p + "qkv_bias.float32.bin", ios::binary);
        read(qkvb, attn_bias[l][ATTN_Q]); read(qkvb, attn_bias[l][ATTN_K]); read(qkvb, attn_bias[l][ATTN_V]);
        ok = qkv && qkvb
          && load(p + "attn_proj_weight", attn_weights[l][ATTN_PROJ])
          && load(p + "attn_proj_bias", attn_bias[l][ATTN_PROJ])
          && load(p + "fc1_weight", vit_weights_l1[l]) && load(p + "fc1_bias", vit_bias_l1[l])
          && load(p + "fc2_weight", vit_weights_l2[l]) && load(p + "fc2_bias", vit_bias_l2[l])
          && load(p + "norm1_weight", norm_weights[l][NORM_1]) && load(p + "norm1_bias", norm_bias[l][NORM_1])
          && load(p + "norm2_weight", norm_weights[l][NORM_2]) && load(p + "norm2_bias", norm_bias[l][NORM_2]);
        if (!ok) cerr << "failed loading layer " << l << " (qkv files may be missing)" << endl;
    }
    return ok;
}

static bool read_floats(const string& path, vector<float>& v, size_t n)
{
    ifstream ifs(path, ios::binary);
    if (!ifs) return false;
    v.resize(n);
    ifs.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
    return bool(ifs);
}

int main(int argc, char* argv[])
{
    g_dir = (argc > 1) ? argv[1] : ".";
    const string mode = (argc > 2) ? argv[2] : "gated";
    const int num_frames = (argc > 3) ? atoi(argv[3]) : 4;
    const bool gated = (mode == "gated");
    const unsigned int debug_id = (argc > 4) ? (unsigned int)atoi(argv[4]) : 0;
    string policy = "B0", mv_source = "prevgop";
    {
        ifstream pf(g_dir + "/policy.txt");
        if (pf) pf >> policy >> mv_source;
    }
    if (argc > 5) policy = argv[5];
    if (argc > 6) mv_source = argv[6];

    cout << "Edge-ViT csim | data=" << g_dir << " mode=" << mode << " frames=" << num_frames
         << " | tokens=" << NUM_PATCHES << " (1 CLS + " << NUM_IMAGE_PATCHES << " patches + "
         << NUM_DET_TOKENS << " det)";
    if (gated) cout << " | policy " << policy << ", mv " << mv_source;
    cout << endl;

    if (!load_weights()) return 2;

    vector<FrameClasses> classes;
    vector<GopMotion> gmotion;
    if (gated)
    {
        classes = parse_mb_info(g_dir + "/mb_info.txt", NUM_IMAGE_PATCHES);
        gmotion = gop_motion(classes);
        cout << "mb_info: " << classes.size() << " frames, " << gmotion.size() << " GOP(s)" << endl;
        if ((int)classes.size() < num_frames) { cerr << "mb_info has fewer frames than requested" << endl; return 2; }
    }

    int failures = 0, compared = 0;
    unsigned long rows_total = 0, rows_dense = 0;

    for (int k = 0; k < num_frames; k++)
    {
        // ---- frame pixels ----
        vector<float> pix;
        string fpath = g_dir + "/frames/frame_" + to_string(k) + ".float32.bin";
        if (!read_floats(fpath, pix, (size_t)INPUT_CHANNELS * INPUT_HEIGHT * INPUT_WIDTH))
        { cerr << "cannot read " << fpath << endl; return 2; }
        size_t i = 0;
        for (unsigned int c = 0; c < INPUT_CHANNELS; c++)
            for (unsigned int yy = 0; yy < INPUT_HEIGHT; yy++)
                for (unsigned int xx = 0; xx < INPUT_WIDTH; xx++)
                    images[0][c][yy][xx] = pix[i++];

        // ---- active list + reuse table (the ARM's decision) ----
        unsigned int num_active = NUM_PATCHES, num_reused = 0;
        string cls_note = "dense";
        bool is_gated = false;
        if (gated)
        {
            is_gated = build_tables(classes, gmotion, k, policy, mv_source, NUM_PATCH_COLS, NUM_PATCH_ROWS,
                                    NUM_PATCHES, FIRST_DET_TOKEN, active_list, num_active,
                                    reuse_list, reuse_src, reuse_w, num_reused);
            if (is_gated)
            {
                ostringstream oss;
                oss << "COPIED=" << classes[k].count[TOK_COPIED] << " MOVED=" << classes[k].count[TOK_MOVED]
                    << " ACTIVE=" << classes[k].count[TOK_ACTIVE] << " reused=" << num_reused;
                cls_note = oss.str();
            }
        }
        else
        {
            for (unsigned int t = 0; t < NUM_PATCHES; t++) active_list[t] = t;
        }
        rows_total += num_active;
        rows_dense += NUM_PATCHES;

        // cross-check against the tables the golden was made with, if saved
        if (gated)
        {
            ifstream al(g_dir + "/golden/active_" + to_string(k) + ".txt");
            if (al)
            {
                vector<unsigned int> ref; unsigned int t;
                while (al >> t) ref.push_back(t);
                bool same = (ref.size() == num_active);
                for (unsigned int j = 0; same && j < num_active; j++) same = (ref[j] == active_list[j]);
                if (!same) { cerr << "frame " << k << ": active list differs from golden/active_" << k << ".txt" << endl; failures++; }
            }
            ifstream rf(g_dir + "/golden/reuse_" + to_string(k) + ".txt");
            if (rf)
            {
                unsigned int n = 0, mism = 0, t, s0, s1, s2, s3;
                long w0, w1, w2, w3;
                while (rf >> t >> s0 >> s1 >> s2 >> s3 >> w0 >> w1 >> w2 >> w3)
                {
                    if (n >= num_reused) { mism++; n++; continue; }
                    long q[4];
                    for (int i = 0; i < 4; i++) q[i] = lround(reuse_w[n][i].to_double() * 32768.0);
                    if (t != reuse_list[n] || s0 != reuse_src[n][0] || s1 != reuse_src[n][1] || s2 != reuse_src[n][2] ||
                        s3 != reuse_src[n][3] || w0 != q[0] || w1 != q[1] || w2 != q[2] || w3 != q[3]) mism++;
                    n++;
                }
                if (n != num_reused || mism)
                { cerr << "frame " << k << ": reuse table differs from golden/reuse_" << k << ".txt (" << mism << " rows)" << endl; failures++; }
            }
        }

        patch_blocks_t* cache_prev = (k % 2 == 0) ? layer_cache_b : layer_cache_a;
        patch_blocks_t* cache_cur  = (k % 2 == 0) ? layer_cache_a : layer_cache_b;

        // ---- kernel ----
        ViT_compute(1, k == 0, images, x, tmp1, tmp2, tmp3, tmp4, tmp_hidden, attn, attn_softmax_info,
                    patch_embed_weights_in, patch_embed_bias_in, pos_embed, attn_weights, attn_bias,
                    vit_weights_l1, vit_bias_l1, vit_weights_l2, vit_bias_l2, norm_weights, norm_bias,
                    active_list, num_active, reuse_list, reuse_src, reuse_w, num_reused,
                    cache_prev, cache_cur, debug_id);

        // ---- dump + compare ----
        vector<float> out((size_t)NUM_PATCHES * FEATURE_DIM);
        for (unsigned int p = 0; p < NUM_PATCHES; p++)
            for (unsigned int d = 0; d < FEATURE_DIM; d++)
                out[(size_t)p * FEATURE_DIM + d] = (float)x[0][p][d / FEATURE_BLOCK_SIZE][d % FEATURE_BLOCK_SIZE].to_double();
        {
            ofstream o(g_dir + "/out/x_" + mode + "_" + to_string(k) + (debug_id ? "_dbg" + to_string(debug_id) : string()) + ".float32.bin", ios::binary);
            o.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(float));
        }

        vector<float> gold;
        string gpath = g_dir + "/golden/" + mode + "_" + to_string(k) + ".float32.bin";
        if (debug_id) gpath = g_dir + "/golden/dbg" + to_string(debug_id) + "_" + mode + "_" + to_string(k) + ".float32.bin";
        printf("frame %d: computed %3u/%u  [%s]", k, num_active, NUM_PATCHES, cls_note.c_str());
        if (read_floats(gpath, gold, out.size()))
        {
            double mse = 0, mae = 0, ref2 = 0;
            for (size_t j = 0; j < out.size(); j++)
            {
                double e = (double)out[j] - gold[j];
                mse += e * e; mae += fabs(e); ref2 += (double)gold[j] * gold[j];
            }
            mse /= out.size(); mae /= out.size();
            bool pass = mse <= MSE_PASS_THRESHOLD;
            printf("  MSE=%.3g MAE=%.3g relRMS=%.3g  %s", mse, mae, sqrt(mse / (ref2 / out.size())), pass ? "PASS" : "FAIL");
            compared++;
            if (!pass) failures++;
        }
        printf("\n");
        fflush(stdout);
    }

    printf("tokens computed: %lu / %lu (%.1f%% of dense)\n", rows_total, rows_dense,
           100.0 * rows_total / rows_dense);
    printf("%d frame(s) compared, %d failure(s)\n", compared, failures);
    return failures ? 1 : 0;
}
