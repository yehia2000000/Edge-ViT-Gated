#ifndef __TOKEN_CLASSIFY_HPP__
#define __TOKEN_CLASSIFY_HPP__

// ============================================================================
// Host-side (ARM) part of the token gating: H.264 macroblock metadata ->
// active-token list + reuse table for ViT_compute.
//
// mb_info.txt lines (CBP optional; without it "any non-zero residual" means cbp != 0):
//     MB <frame> <mb> <TYPE> [CBP <cbp>] mv <mvx> <mvy> pixels|resid v0 ... v255
// Frame numbers restart every GOP, so frames are indexed by a counter that advances
// whenever the written number changes. Macroblocks are placed by their mb index.
// Motion vectors are in pixels, H.264 convention: block at p is predicted from the
// reference at p + mv.
//
// Policy (per P-frame; frame 0 and I-frames run dense):
//   recompute : INTRA, missing, or residual with mean|resid| > T
//   reuse     : everything else (with policy A: only cbp == 0 and mv == 0)
//   A: T = none (static copies only)   B0: T = 0 (all cbp == 0)   B1/B2/B3: T = 1/2/3
// Reused token weights:
//   block mv == (0,0)          -> its own cached value, w = {1,0,0,0}
//   otherwise, motion source   -> bilinear at (row + mvy/16, col + mvx/16) in the token grid
//      "block"   : the macroblock's own mv
//      "gop"     : mean mv of the moving macroblocks of the current GOP (needs look-ahead)
//      "prevgop" : mean mv of the moving macroblocks of the previous GOP (first GOP: block)
// scripts/edgevit_io.py implements the same rules in the same arithmetic order, so the
// tables built here and there are identical.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

enum TokenClass { TOK_ACTIVE = 0, TOK_COPIED = 1, TOK_MOVED = 2, TOK_MISSING = 3 };

struct FrameClasses
{
    int gop_frame = -1;                 // frame number as written in mb_info
    bool is_intra_frame = true;         // every macroblock INTRA (I-frame)
    int gop = 0;                        // GOP index (advances at every I-frame after frame 0)
    std::vector<uint8_t> cls;           // [num_mbs], TOK_*
    std::vector<uint8_t> intra, seen;
    std::vector<int> cbp;
    std::vector<double> mvx, mvy, rmean;
    int count[4] = {0, 0, 0, 0};
};

inline TokenClass classify_mb(bool intra, int cbp, double mvx, double mvy)
{
    if (intra || cbp != 0) return TOK_ACTIVE;
    if (mvx == 0.0 && mvy == 0.0) return TOK_COPIED;
    return TOK_MOVED;
}

inline std::vector<FrameClasses> parse_mb_info(const std::string& path, unsigned int num_mbs)
{
    std::vector<FrameClasses> frames;
    std::ifstream in(path);
    if (!in) return frames;

    std::string line;
    int prev_written = -1;
    bool first = true;
    while (std::getline(in, line))
    {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream iss(line);
        std::string tok, type;
        int written = 0, mb = 0, cbp = -1;
        double mvx = 0.0, mvy = 0.0;

        if (!(iss >> tok) || tok != "MB") continue;
        if (!(iss >> written >> mb >> type)) continue;
        if (!(iss >> tok)) continue;
        if (tok == "CBP")
        {
            if (!(iss >> cbp >> tok)) continue;
        }
        if (tok != "mv" || !(iss >> mvx >> mvy)) continue;

        std::string data_kw;
        iss >> data_kw;
        double rsum = 0.0;
        int nvals = 0, v = 0;
        bool any_nonzero = false;
        if (data_kw == "resid")
            while (iss >> v) { rsum += (v < 0 ? -v : v); nvals++; if (v != 0) any_nonzero = true; }
        double rmean = nvals ? rsum / nvals : 0.0;
        if (cbp < 0) cbp = any_nonzero ? 1 : 0;

        if (first || written != prev_written)
        {
            FrameClasses f;
            f.gop_frame = written;
            f.cls.assign(num_mbs, TOK_MISSING);
            f.intra.assign(num_mbs, 0); f.seen.assign(num_mbs, 0); f.cbp.assign(num_mbs, 0);
            f.mvx.assign(num_mbs, 0.0); f.mvy.assign(num_mbs, 0.0); f.rmean.assign(num_mbs, 0.0);
            frames.push_back(f);
            prev_written = written;
            first = false;
        }
        FrameClasses& f = frames.back();
        if (mb < 0 || (unsigned int)mb >= num_mbs) continue;
        bool intra = (type == "INTRA");
        if (!intra) f.is_intra_frame = false;
        f.intra[mb] = intra; f.seen[mb] = 1; f.cbp[mb] = cbp;
        f.mvx[mb] = mvx; f.mvy[mb] = mvy; f.rmean[mb] = rmean;
        f.cls[mb] = (uint8_t)classify_mb(intra, cbp, mvx, mvy);
    }

    int gop = 0;
    for (size_t k = 0; k < frames.size(); k++)
    {
        FrameClasses& f = frames[k];
        for (size_t mb = 0; mb < f.cls.size(); mb++)
            if (!f.seen[mb]) f.is_intra_frame = false;
        if (k > 0 && f.is_intra_frame) gop++;
        f.gop = gop;
        for (auto c : f.cls) f.count[c]++;
    }
    return frames;
}

struct GopMotion { double mvx = 0.0, mvy = 0.0; bool valid = false; };

// Mean mv of the moving (mv != 0), non-INTRA macroblocks of each GOP, summed in frame
// order then macroblock order.
inline std::vector<GopMotion> gop_motion(const std::vector<FrameClasses>& frames)
{
    std::vector<GopMotion> g;
    std::vector<double> sx, sy;
    std::vector<long> n;
    for (const auto& f : frames)
    {
        if ((int)sx.size() <= f.gop) { sx.resize(f.gop + 1, 0.0); sy.resize(f.gop + 1, 0.0); n.resize(f.gop + 1, 0); }
        for (size_t mb = 0; mb < f.cls.size(); mb++)
            if (f.seen[mb] && !f.intra[mb] && (f.mvx[mb] != 0.0 || f.mvy[mb] != 0.0))
            { sx[f.gop] += f.mvx[mb]; sy[f.gop] += f.mvy[mb]; n[f.gop]++; }
    }
    g.resize(sx.size());
    for (size_t i = 0; i < sx.size(); i++)
        if (n[i] > 0) { g[i].mvx = sx[i] / n[i]; g[i].mvy = sy[i] / n[i]; g[i].valid = true; }
    return g;
}

inline double policy_threshold(const std::string& policy)   // < 0: policy A
{
    if (policy == "A") return -1.0;
    if (policy == "B0") return 0.0;
    if (policy == "B1") return 1.0;
    if (policy == "B2") return 2.0;
    if (policy == "B3") return 3.0;
    return 0.0;
}

// Fills active_list (CLS, recomputed patches, detection tokens) and the reuse table.
// Returns false (dense) for frame 0 and I-frames.
template <typename W>
inline bool build_tables(
    const std::vector<FrameClasses>& frames, const std::vector<GopMotion>& gm, size_t k,
    const std::string& policy, const std::string& mv_source,
    unsigned int grid_w, unsigned int grid_h, unsigned int num_tokens, unsigned int first_det_token,
    unsigned int active_list[], unsigned int& num_active,
    unsigned int reuse_list[], unsigned int reuse_src[][4], W reuse_w[][4], unsigned int& num_reused)
{
    num_active = 0; num_reused = 0;
    const FrameClasses& f = frames[k];
    if (k == 0 || f.is_intra_frame)
    {
        for (unsigned int t = 0; t < num_tokens; t++) active_list[num_active++] = t;
        return false;
    }
    const double T = policy_threshold(policy);
    bool use_g = false;
    double gx = 0.0, gy = 0.0;
    if (mv_source == "gop" && gm[f.gop].valid) { use_g = true; gx = gm[f.gop].mvx; gy = gm[f.gop].mvy; }
    if (mv_source == "prevgop" && f.gop > 0 && gm[f.gop - 1].valid) { use_g = true; gx = gm[f.gop - 1].mvx; gy = gm[f.gop - 1].mvy; }

    active_list[num_active++] = 0;
    for (unsigned int mb = 0; mb < f.cls.size(); mb++)
    {
        bool still = (f.mvx[mb] == 0.0 && f.mvy[mb] == 0.0);
        bool reuse;
        if (!f.seen[mb] || f.intra[mb]) reuse = false;
        else if (T < 0) reuse = (f.cbp[mb] == 0) && still;
        else reuse = (f.cbp[mb] == 0) || (f.rmean[mb] <= T);
        unsigned int t = mb + 1;
        if (!reuse) { active_list[num_active++] = t; continue; }

        unsigned int j = num_reused++;
        reuse_list[j] = t;
        if (still)
        {
            for (int i = 0; i < 4; i++) reuse_src[j][i] = t;
            reuse_w[j][0] = 1.0; reuse_w[j][1] = 0.0; reuse_w[j][2] = 0.0; reuse_w[j][3] = 0.0;
            continue;
        }
        double mx = use_g ? gx : f.mvx[mb];
        double my = use_g ? gy : f.mvy[mb];
        double r = mb / grid_w, c = mb % grid_w;
        double sr = std::min(std::max(r + my / 16.0, 0.0), double(grid_h - 1));
        double sc = std::min(std::max(c + mx / 16.0, 0.0), double(grid_w - 1));
        unsigned int r0 = (unsigned int)std::floor(sr), c0 = (unsigned int)std::floor(sc);
        unsigned int r1 = std::min(r0 + 1, grid_h - 1), c1 = std::min(c0 + 1, grid_w - 1);
        double fr = sr - r0, fc = sc - c0;
        reuse_src[j][0] = 1 + r0 * grid_w + c0; reuse_src[j][1] = 1 + r0 * grid_w + c1;
        reuse_src[j][2] = 1 + r1 * grid_w + c0; reuse_src[j][3] = 1 + r1 * grid_w + c1;
        reuse_w[j][0] = (1.0 - fr) * (1.0 - fc); reuse_w[j][1] = (1.0 - fr) * fc;
        reuse_w[j][2] = fr * (1.0 - fc);         reuse_w[j][3] = fr * fc;
    }
    for (unsigned int t = first_det_token; t < num_tokens; t++) active_list[num_active++] = t;
    return true;
}

#endif
