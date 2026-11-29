"""
policy_eval.py - accuracy vs. compute of the "option B" token-reuse policies on real YOLOS.

Run on your machine (torch + transformers, internet the first time):

  python3 scripts/policy_eval.py --yuv out_1.yuv --mb-info mb_info.txt --frames 60
  python3 scripts/policy_eval.py --yuv hall_cif.yuv --mb-info mb_info_hall.txt --frames 60 --csv hall.csv

Option B (per P-frame, frame 0 and I-frames are always dense):
  * a token is RECOMPUTED if its macroblock is INTRA, or has residual (cbp != 0) whose mean
    |residual| is above the threshold T of the policy; CLS and the 100 detection tokens are
    always recomputed
  * every other token is REUSED: at every layer its result is taken from the previous
    frame's cache, bilinearly interpolated at (row + mv_y/16, col + mv_x/16) in the token
    grid (mv in pixels, H.264 convention: current block = reference at block + mv).
    Blocks with mv = 0 simply take their own cached value.
  * the tables come from edgevit_io.build_tables, the same code that makes the hardware
    goldens, so this measures exactly what the kernel computes (in float).
  * mv source: block (each macroblock's mv), gop (mean of the current GOP, needs look-ahead)
    or prevgop (mean of the previous GOP; the choice for the hardware)
  * the interpolated values become the cache for the next frame, so errors can build up
    until the next I-frame - exactly what the hardware would do.

Policies:  A  = reuse COPIED only (mv = 0, cbp = 0)
           B0 = reuse every cbp == 0 block (COPIED + MOVED, interpolated)
           B1/B2/B3 = also reuse INTER blocks with mean|residual| <= 1 / 2 / 3

Two places to apply the reuse (both reported):
  ffn   = previous kernel (Phase 1): attention runs for every token, only the FFN output of
          reused tokens comes from the (interpolated) per-layer FFN cache
  layer = current kernel (Phase 2): reused tokens skip the whole layer; their layer output
          comes from the (interpolated) per-layer output cache. K and V are still computed
          for all tokens.

Accuracy is measured against the dense model on the same frame (dense = pseudo ground
truth): detection precision / recall / F1 (same label, IoU >= 0.5, score >= --score),
extra boxes per frame (false positives w.r.t. dense), and cosine similarity of the
detection-token features. Compute: rows recomputed, MACs saved and speedup from
latency_model.py (Edge-ViT cycle model).

--reuse-layers K [K ...]: reuse only in the first K of the 12 layers; deeper layers compute
every token (default 12 = reuse in every layer). Tests whether the accuracy loss comes from
reusing deep, global features: e.g. --reuse-layers 4 8 12.
AP75 (IoU >= 0.75) and AP (COCO-style, mean over IoU 0.50:0.95) are printed next to AP50: holding the boxes of an earlier frame shifts
moving objects, which IoU 0.5 tolerates and IoU 0.75 does not.

Box shift on skipped frames (rows marked "+shift"): a skipped frame normally shows the boxes
of the last computed frame unchanged. With the shift, every box is moved by the motion of the
macroblocks under it (median mv of the moving ones; H.264: content at p came from p + mv, so it
moved by -mv). --shift-mode mv reads the mv of every skipped frame; --shift-mode vel measures
each box's velocity once, on the computed frame, and keeps it constant while skipping.

Input is the CIF frame as the accelerator sees it (352x288, no resize), normalised as the
HF processor does. YOLOS is usually run at 800 px, so absolute detections at CIF are weaker
than in the YOLOS paper; the comparison dense vs. gated is what matters here.
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edgevit_io as E
import latency_model as LM

GW, GH = E.GRID_W, E.GRID_H
NTOK = E.NUM_TOKENS
NDET = E.NUM_DET_TOKENS


# --------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------
class Runner:
    def __init__(self, name):
        import torch
        from transformers import YolosForObjectDetection
        self.torch = torch
        self.m = YolosForObjectDetection.from_pretrained(name).eval()
        cfg = self.m.config
        assert cfg.hidden_size == E.D and cfg.num_detection_tokens == NDET, "expects YOLOS-Tiny geometry"
        self.mean, self.std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
        try:
            from transformers import AutoImageProcessor
            p = AutoImageProcessor.from_pretrained(name)
            self.mean, self.std = np.array(p.image_mean), np.array(p.image_std)
        except Exception:
            pass
        self.labels = cfg.id2label

    def pixels(self, u8):
        px = (u8 / 255.0 - self.mean.reshape(3, 1, 1)) / self.std.reshape(3, 1, 1)
        return self.torch.from_numpy(px[None]).float()

    def embed(self, px):
        return self.m.vit.embeddings(px)[0]                               # [497, 192]

    def layer(self, blk, x, rec, mode, reused, prev_cache, delta=None):
        """One encoder layer. rec: LongTensor of recomputed rows (None = all).
        reused = (rows, idx, w) torch tensors or None. Returns (x_out, cache_entry)."""
        torch = self.torch
        sa, proj = blk.attention.attention, blk.attention.output.dense
        H, hd = sa.num_attention_heads, sa.attention_head_size
        y = blk.layernorm_before(x)
        rows = torch.arange(x.shape[0]) if (rec is None or mode == "ffn") else rec
        q = sa.query(y[rows]).view(-1, H, hd).transpose(0, 1)
        k = sa.key(y).view(-1, H, hd).transpose(0, 1)
        v = sa.value(y).view(-1, H, hd).transpose(0, 1)
        o = ((q @ k.transpose(1, 2)) * hd ** -0.5).softmax(-1) @ v
        o = proj(o.transpose(0, 1).reshape(len(rows), -1))
        xa = x[rows] + o

        def ffn(z):
            return blk.output.dense(blk.intermediate(blk.layernorm_after(z)))

        def interp(cache):
            r, idx, w = reused
            return (cache[idx] * w[..., None]).sum(1), r

        if mode == "ffn":
            f = torch.empty_like(xa)
            fr = rows if rec is None else rec
            f[fr] = ffn(xa[fr])
            if reused is not None:
                val, r = interp(prev_cache)
                f[r] = val
            return xa + f, f
        # mode == "layer"
        out = torch.empty_like(x)
        out[rows] = xa + ffn(xa)
        if reused is not None:
            val, r = interp(prev_cache)
            out[r] = val if delta is None else val + delta
        return out, out

    def head(self, x):
        z = self.m.vit.layernorm(x)[-NDET:]
        logits = self.m.class_labels_classifier(z)
        boxes = self.m.bbox_predictor(z).sigmoid()
        return z, logits, boxes

    def run(self, px, mode="ffn", rec=None, reused=None, prev=None, k_reuse=12, rc=False):
        """k_reuse: gating (rec/reused) applies to the first k_reuse layers only; the deeper
        layers compute every token.
        rc (residual correction, layer mode): a reused token gets, in every layer,
          interp(cache_l) + (x0_now[t] - interp(x0_prev))
        x0 = patch embedding + position embedding, computed exactly for every token anyway.
        The term in brackets is the exact change of the token's embedding (motion residual,
        bilinear error, position embedding); the residual connections carry x0 unchanged to
        every layer, so it is added to every layer's cached output (first order: the change
        of the attention/FFN outputs is ignored). The cache keeps x0 as its last entry."""
        torch = self.torch
        layers = self.m.vit.encoder.layer
        with torch.no_grad():
            x = self.embed(px)
            x0 = x.clone()
            delta = None
            if rc and mode == "layer" and reused is not None and prev is not None and len(prev) > len(layers):
                r, idx, w = reused
                delta = x0[r] - (prev[-1][idx] * w[..., None]).sum(1)
            cache = []
            for li, blk in enumerate(layers):
                g = li < k_reuse
                x, c = self.layer(blk, x, rec if g else None, mode, reused if g else None,
                                  None if (prev is None or not g) else prev[li], delta if g else None)
                cache.append(c.clone())
            cache.append(x0)
            return self.head(x), cache


def detections(logits, boxes, thr):
    p = logits.softmax(-1)[:, :-1]
    s, lab = p.max(-1)
    keep = (s >= thr).nonzero().flatten()
    cx, cy, w, h = boxes[keep].numpy().T
    xyxy = np.stack([(cx - w / 2) * E.INPUT_WIDTH, (cy - h / 2) * E.INPUT_HEIGHT,
                     (cx + w / 2) * E.INPUT_WIDTH, (cy + h / 2) * E.INPUT_HEIGHT], 1) if len(keep) else np.zeros((0, 4))
    return [(int(lab[i]), float(s[i]), xyxy[j]) for j, i in enumerate(keep.tolist())]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def avg_prec(dets, gts, thr=0.5):
    """AP at IoU >= thr (same label) of scored detections against pseudo ground truth.
    dets: [(frame, label, score, box)], gts: {frame: [(label, score, box)]}. All-point
    interpolated precision/recall area, as in PASCAL VOC 2010+. Threshold-free: a box that
    only dips below the score threshold still counts, so it measures ranking quality."""
    n_gt = sum(len(v) for v in gts.values())
    if n_gt == 0:
        return float("nan")
    used = {k: [False] * len(v) for k, v in gts.items()}
    tps = []
    for k, lab, sc, box in sorted(dets, key=lambda d: -d[2]):
        best, bj = thr, -1
        for j, (l2, _, b2) in enumerate(gts.get(k, [])):
            if not used[k][j] and l2 == lab:
                o = iou(box, b2)
                if o >= best:
                    best, bj = o, j
        if bj >= 0:
            used[k][bj] = True
        tps.append(1 if bj >= 0 else 0)
    tp = np.cumsum(tps); fp = np.cumsum([1 - t for t in tps])
    rec = tp / n_gt; prec = tp / np.maximum(tp + fp, 1)
    mrec = np.concatenate([[0.0], rec, [1.0]]); mpre = np.concatenate([[1.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())


def ap_coco(dets, gts):
    """COCO-style AP: mean of the AP at IoU 0.50, 0.55, ..., 0.95."""
    return float(np.mean([avg_prec(dets, gts, t) for t in np.arange(0.5, 0.951, 0.05)]))


MB_CX = (np.arange(GW * GH) % GW) * 16 + 8
MB_CY = (np.arange(GW * GH) // GW) * 16 + 8


def box_motion(b, f):
    """Displacement (dx, dy) of the content under box b in frame f: minus the median mv of the
    moving, non-INTRA macroblocks whose centre lies in the box, if they cover >= 25 % of it."""
    x0, y0, x1, y1 = b
    inside = (MB_CX >= x0) & (MB_CX <= x1) & (MB_CY >= y0) & (MB_CY <= y1)
    if not inside.any():                                   # box smaller than a macroblock
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        i = int(min(max(cy // 16, 0), GH - 1) * GW + min(max(cx // 16, 0), GW - 1))
        inside = np.zeros(GW * GH, bool); inside[i] = True
    ok = inside & f["seen"] & ~f["intra"]
    moving = ok & (f["mv"] != 0).any(1)
    if not ok.any() or moving.sum() < 0.25 * inside.sum():
        return (0.0, 0.0)
    mv = f["mv"][moving]
    return (-float(np.median(mv[:, 0])), -float(np.median(mv[:, 1])))


def shift_box(b, d):
    dx, dy = d
    W_, H_ = E.INPUT_WIDTH, E.INPUT_HEIGHT
    return np.array([min(max(b[0] + dx, 0), W_), min(max(b[1] + dy, 0), H_),
                     min(max(b[2] + dx, 0), W_), min(max(b[3] + dy, 0), H_)])


def hold_init(ref, low, f):
    """Boxes of a computed frame, with each box's velocity measured on that frame."""
    return {"ref": list(ref), "low": list(low),
            "vref": [box_motion(b, f) for _, _, b in ref], "vlow": [box_motion(b, f) for _, _, b in low]}


def hold_step(h, f, mode):
    """One skipped frame: move every held box (mv of this frame, or its constant velocity)."""
    for key, vk in (("ref", "vref"), ("low", "vlow")):
        h[key] = [(lab, sc, shift_box(b, box_motion(b, f) if mode == "mv" else h[vk][i]))
                  for i, (lab, sc, b) in enumerate(h[key])]


def match(ref, det, thr=0.5):
    used, tp = set(), 0
    for lab, s, b in sorted(det, key=lambda d: -d[1]):
        best, bj = thr, -1
        for j, (l2, _, b2) in enumerate(ref):
            if j not in used and l2 == lab:
                o = iou(b, b2)
                if o >= best:
                    best, bj = o, j
        if bj >= 0:
            used.add(bj); tp += 1
    return tp


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yuv", required=True)
    ap.add_argument("--mb-info", required=True)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--model", default="hustvl/yolos-tiny")
    ap.add_argument("--policies", nargs="*", default=list(E.POLICIES))
    ap.add_argument("--modes", nargs="*", default=["layer"])
    ap.add_argument("--mv-source", default="prevgop", choices=list(E.MV_SOURCES),
                    help="per-macroblock mv, mean of the current GOP, or mean of the previous GOP")
    ap.add_argument("--score", type=float, default=0.5, help="detection score threshold")
    ap.add_argument("--csv", default="policy_eval.csv")
    ap.add_argument("--self-check", action="store_true", help="compare the dense path with the HF model")
    ap.add_argument("--max-age", type=int, default=0,
                    help="a token reused this many frames in a row is recomputed (refresh); 0 = no limit")
    ap.add_argument("--reuse-layers", nargs="*", type=int, default=[12],
                    help="reuse only in the first K layers (deeper layers compute every token); "
                         "several values allowed, e.g. 4 8 12")
    ap.add_argument("--resid-correct", action="store_true",
                    help="add the exact change of the embedding (x0_now - interpolated x0_prev) to every "
                         "reused token in every layer: interpolation + residual")
    ap.add_argument("--mv-tol", type=float, default=0.0,
                    help="policy A: a cbp == 0 block with |mv| = max(|mvx|, |mvy|) <= MV_TOL px is reused "
                         "in place like a COPIED block (0 = only mv == 0, the hardware default)")
    ap.add_argument("--shift-mode", default="mv", choices=["mv", "vel"],
                    help="+shift rows: move held boxes by each skipped frame's mv, or by a constant "
                         "per-box velocity measured on the computed frame")
    a = ap.parse_args()
    LAYERS = LM.L

    meta = E.parse_mb_info(a.mb_info)
    gm = E.gop_motion(meta)
    frames = list(E.read_yuv420_frames(a.yuv, a.start, a.frames))
    n = min(len(meta) - a.start, len(frames))
    if n < a.frames:
        print(f"[note] only {n} frames available")

    R = Runner(a.model)
    torch = R.torch
    run_keys = [(p, m, kl) for m in a.modes for p in a.policies
                for kl in (a.reuse_layers if m == "layer" else [LAYERS])]
    state = {key: None for key in run_keys}                  # per-layer caches of the previous frame
    age = {key: np.zeros(396, int) for key in run_keys}       # frames each token has been reused in a row
    rows_out, acc = [], {key: [] for key in run_keys}
    prev_ref, base, last_dense = None, [], 0
    AP_SCORE = 0.05                                            # detections kept for AP
    gts, ap_dets = {}, {key: [] for key in run_keys}
    hist_ref, hist_low = {}, {}                                # dense boxes per frame (for skip baselines)
    SKIP_PERIODS = (2, 3, 4)
    skip_rs = {pp: [] for pp in SKIP_PERIODS}
    skip_ap = {pp: [] for pp in SKIP_PERIODS}
    skip_rs_sh = {pp: [] for pp in SKIP_PERIODS}
    skip_ap_sh = {pp: [] for pp in SKIP_PERIODS}
    skip_hold = {pp: None for pp in SKIP_PERIODS}
    # codec-guided frame skipping: a macroblock "really changed" if it is INTRA, missing, or its
    # mean |residual| > R. Changes are OR-ed since the last computed frame; the frame is skipped
    # (boxes of the last computed frame kept) while the changed fraction stays <= tau.
    CODEC_R = (1.0, 2.0)
    CODEC_TAU = (0.02, 0.05, 0.10, 0.20)
    cs_keys = [(r_, t_) for r_ in CODEC_R for t_ in CODEC_TAU]
    cs_state = {ck: {"last": None, "union": np.zeros(396, bool)} for ck in cs_keys}
    cs_rs = {ck: [] for ck in cs_keys}
    cs_ap = {ck: [] for ck in cs_keys}
    cs_rs_sh = {ck: [] for ck in cs_keys}
    cs_ap_sh = {ck: [] for ck in cs_keys}
    cs_hold = {ck: None for ck in cs_keys}
    # the same skip rule, but a computed frame runs the GATED model: macroblocks that really
    # changed since the last computed frame are recomputed, every other token takes its own
    # cached layer outputs from the last computed frame (refreshed after --max-age reuses)
    # token rule on a computed frame:
    #   "R2": recompute macroblocks that really changed (INTRA / mean|resid| > 2) since the last
    #         computed frame, reuse the rest in place (aggressive)
    #   "A" : recompute every macroblock that was not COPIED (SKIP-like: cbp == 0 and mv == 0) in
    #         every frame since the last computed frame, reuse only those in place (strict)
    cg_keys = [(2.0, 0.05, "R2", LAYERS), (2.0, 0.10, "R2", LAYERS)] + \
              [(r_, t_, "A", kl) for (r_, t_) in ((2.0, 0.05), (1.0, 0.10), (2.0, 0.10))
               for kl in a.reuse_layers]
    cg_state = {ck: {"cache": None, "union": np.zeros(396, bool), "union_tok": np.zeros(396, bool),
                     "age": np.zeros(396, int), "boxes": None, "low": None} for ck in cg_keys}
    cg_rs = {ck: [] for ck in cg_keys}
    cg_ap = {ck: [] for ck in cg_keys}
    cg_rs_sh = {ck: [] for ck in cg_keys}
    cg_ap_sh = {ck: [] for ck in cg_keys}
    cg_hold = {ck: None for ck in cg_keys}
    cyc_dense = sum(LM.frame(NTOK, NTOK, E.INPUT_WIDTH, E.INPUT_HEIGHT).values())
    mac_dense = LM.macs(NTOK, NTOK, E.NUM_IMAGE_PATCHES)

    def cyc_of(rows, kl):       # gated in the first kl layers, dense in the rest
        g = sum(LM.frame(NTOK, rows, E.INPUT_WIDTH, E.INPUT_HEIGHT, reused=NTOK - rows).values())
        return (kl * g + (LAYERS - kl) * cyc_dense) / LAYERS

    def mac_of(rows, kl):
        g = LM.macs(NTOK, rows, E.NUM_IMAGE_PATCHES, reused=NTOK - rows)
        return (kl * g + (LAYERS - kl) * mac_dense) / LAYERS

    for k in range(n):
        y, u, v = frames[k]
        px = R.pixels(E.yuv420_to_rgb_u8(y, u, v))
        (zd, ld, bd), dcache = R.run(px, "ffn")               # dense reference (+ dense FFN cache)
        lcache = R.run(px, "layer")[1] if "layer" in a.modes else None   # dense layer-output cache
        ref = detections(ld, bd, a.score)
        if a.self_check and k == 0:
            with torch.no_grad():
                hf = R.m(px)
            print(f"self-check vs HF model: max|logits diff| = {(hf.logits[0] - ld).abs().max():.2e}, "
                  f"max|box diff| = {(hf.pred_boxes[0] - bd).abs().max():.2e}")
        kg = a.start + k
        dense_frame = (k == 0) or meta[kg]["is_intra"]
        if dense_frame:
            last_dense = k
        gop_pos = k - last_dense
        ref_low = detections(ld, bd, AP_SCORE)
        hist_ref[k], hist_low[k] = ref, ref_low
        if not dense_frame and prev_ref is not None:          # baseline: skip the frame, keep last boxes
            base.append({"tp": match(ref, prev_ref), "boxes": len(prev_ref), "dense_boxes": len(ref)})
        prev_ref = ref
        if not dense_frame:
            gts[k] = ref
            # equal-compute baselines: run the dense model on every p-th frame of the GOP and
            # keep the boxes of the last computed frame in between
            for pp in SKIP_PERIODS:
                lag = gop_pos % pp
                src_k = k - lag
                skip_rs[pp].append({"tp": match(ref, hist_ref[src_k]), "boxes": len(hist_ref[src_k]),
                                    "dense_boxes": len(ref), "computed": lag == 0})
                skip_ap[pp] += [(k, lab, sc, box) for lab, sc, box in hist_low[src_k]]
                if lag == 0 or skip_hold[pp] is None:
                    skip_hold[pp] = hold_init(ref, ref_low, meta[kg])
                else:
                    hold_step(skip_hold[pp], meta[kg], a.shift_mode)
                h_ = skip_hold[pp]
                skip_rs_sh[pp].append({"tp": match(ref, h_["ref"]), "boxes": len(h_["ref"]),
                                       "dense_boxes": len(ref), "computed": lag == 0})
                skip_ap_sh[pp] += [(k, lab, sc, box) for lab, sc, box in h_["low"]]
            f_ = meta[kg]
            for ck in cs_keys:
                r_, t_ = ck
                st_ = cs_state[ck]
                changed = (~f_["seen"]) | f_["intra"] | (f_["rmean"] > r_)
                st_["union"] |= changed
                if st_["last"] is None or st_["union"].mean() > t_:
                    st_["last"], computed = k, True
                    st_["union"][:] = False
                else:
                    computed = False
                src_k = st_["last"]
                cs_rs[ck].append({"tp": match(ref, hist_ref[src_k]), "boxes": len(hist_ref[src_k]),
                                  "dense_boxes": len(ref), "computed": computed})
                cs_ap[ck] += [(k, lab, sc, box) for lab, sc, box in hist_low[src_k]]
                if computed or cs_hold[ck] is None:
                    cs_hold[ck] = hold_init(ref, ref_low, f_)
                else:
                    hold_step(cs_hold[ck], f_, a.shift_mode)
                h_ = cs_hold[ck]
                cs_rs_sh[ck].append({"tp": match(ref, h_["ref"]), "boxes": len(h_["ref"]),
                                     "dense_boxes": len(ref), "computed": computed})
                cs_ap_sh[ck] += [(k, lab, sc, box) for lab, sc, box in h_["low"]]
            for ck in cg_keys:
                r_, t_, rule_, kl_ = ck
                st_ = cg_state[ck]
                real_change = (~f_["seen"]) | f_["intra"] | (f_["rmean"] > r_)
                not_copied = (~f_["seen"]) | f_["intra"] | (f_["cbp"] != 0) | (np.abs(f_["mv"]).max(1) > a.mv_tol)
                st_["union"] |= real_change
                st_["union_tok"] |= real_change if rule_ == "R2" else not_copied
                if st_["union"].mean() <= t_:
                    cyc_r, mac_r, nrow, computed = 0.0, 0.0, 0, False
                else:
                    ru = ~st_["union_tok"]
                    if a.max_age > 0:
                        ru &= st_["age"] < a.max_age
                    tok = (np.nonzero(ru)[0] + 1).astype(np.int64)
                    rec_tok = np.concatenate([[0], np.nonzero(~ru)[0] + 1,
                                              np.arange(E.FIRST_DET_TOKEN, NTOK)]).astype(np.int64)
                    reused = None
                    if len(tok):
                        src4 = np.repeat(tok[:, None], 4, 1)
                        w4 = np.zeros((len(tok), 4)); w4[:, 0] = 1.0
                        reused = (torch.from_numpy(tok), torch.from_numpy(src4), torch.from_numpy(w4).float())
                    (zg, lg, bg), st_["cache"] = R.run(px, "layer", torch.from_numpy(rec_tok), reused, st_["cache"],
                                                        k_reuse=kl_, rc=a.resid_correct)
                    st_["age"][ru] += 1
                    st_["age"][~ru] = 0
                    st_["union"][:] = False
                    st_["union_tok"][:] = False
                    st_["boxes"], st_["low"] = detections(lg, bg, a.score), detections(lg, bg, AP_SCORE)
                    nrow = len(rec_tok)
                    cyc_r = cyc_of(nrow, kl_) / cyc_dense
                    mac_r = mac_of(nrow, kl_) / mac_dense
                    computed = True
                cg_rs[ck].append({"tp": match(ref, st_["boxes"]), "boxes": len(st_["boxes"]), "dense_boxes": len(ref),
                                  "computed": computed, "cyc": cyc_r, "mac": mac_r, "rows": nrow})
                cg_ap[ck] += [(k, lab, sc, box) for lab, sc, box in st_["low"]]
                if computed or cg_hold[ck] is None:
                    cg_hold[ck] = hold_init(st_["boxes"], st_["low"], f_)
                else:
                    hold_step(cg_hold[ck], f_, a.shift_mode)
                h_ = cg_hold[ck]
                cg_rs_sh[ck].append({"tp": match(ref, h_["ref"]), "boxes": len(h_["ref"]), "dense_boxes": len(ref),
                                     "computed": computed, "cyc": cyc_r, "mac": mac_r, "rows": nrow})
                cg_ap_sh[ck] += [(k, lab, sc, box) for lab, sc, box in h_["low"]]
        else:
            for pp in SKIP_PERIODS:
                skip_hold[pp] = hold_init(ref, ref_low, meta[kg])
            for ck in cs_keys:                                  # an I-frame is computed: reset
                cs_state[ck]["last"] = k
                cs_state[ck]["union"][:] = False
                cs_hold[ck] = hold_init(ref, ref_low, meta[kg])
            for ck in cg_keys:
                st_ = cg_state[ck]
                st_["cache"] = lcache if lcache is not None else R.run(px, "layer")[1]
                st_["union"][:] = False
                st_["union_tok"][:] = False
                st_["age"][:] = 0
                st_["boxes"], st_["low"] = ref, ref_low
                cg_hold[ck] = hold_init(ref, ref_low, meta[kg])
        for key in run_keys:
            pol, mode, kl = key
            if dense_frame:
                cache = dcache if mode == "ffn" else lcache
                z, l, b, nrec = zd, ld, bd, NTOK
                age[key][:] = 0
            else:
                t = E.build_tables(meta, gm, kg, pol, a.mv_source, a.mv_tol)
                tok, src, w = t["tokens"], t["src"], t["w"]
                if a.max_age > 0:                                     # refresh tokens reused too long
                    keep = age[key][tok - 1] < a.max_age
                    rec_tok = np.sort(np.concatenate([t["active"], tok[~keep]]))
                    tok, src, w = tok[keep], src[keep], w[keep]
                else:
                    rec_tok = t["active"]
                reused_mask = np.zeros(396, bool)
                reused_mask[tok - 1] = True
                age[key][reused_mask] += 1
                age[key][~reused_mask] = 0
                reused = (torch.from_numpy(tok), torch.from_numpy(src), torch.from_numpy(w).float()) if len(tok) else None
                (z, l, b), cache = R.run(px, mode, torch.from_numpy(rec_tok), reused, state[key], k_reuse=kl,
                                        rc=a.resid_correct)
                nrec = len(rec_tok)
            state[key] = cache
            det = detections(l, b, a.score)
            tp = match(ref, det)
            if not dense_frame:
                ap_dets[key] += [(k, lab, sc, box) for lab, sc, box in detections(l, b, AP_SCORE)]
            cos = torch.nn.functional.cosine_similarity(z, zd, dim=-1).mean().item()
            rec = {"frame": kg, "gop_pos": gop_pos, "type": "I" if dense_frame else "P", "policy": pol, "mode": mode,
                   "reuse_layers": kl,
                   "rows": nrec, "dense_boxes": len(ref), "boxes": len(det), "tp": tp,
                   "extra": len(det) - tp, "missed": len(ref) - tp, "cos_det": round(cos, 5)}
            rows_out.append(rec)
            if not dense_frame:
                acc[key].append(rec)
        print(f"frame {k:3d} done ({'I' if dense_frame else 'P'}, dense boxes {len(ref)})", flush=True)

    with open(a.csv, "w", newline="") as fo:
        wr = csv.DictWriter(fo, fieldnames=list(rows_out[0]))
        wr.writeheader(); wr.writerows(rows_out)

    td = sum(LM.frame(NTOK, NTOK, E.INPUT_WIDTH, E.INPUT_HEIGHT).values())
    md = LM.macs(NTOK, NTOK, E.NUM_IMAGE_PATCHES)
    def f1(rs):
        tp = sum(r["tp"] for r in rs); nd = sum(r["boxes"] for r in rs); nr = sum(r["dense_boxes"] for r in rs)
        P = tp / nd if nd else 1.0; Rr = tp / nr if nr else 1.0
        return P, Rr, (2 * P * Rr / (P + Rr) if P + Rr else 0.0)

    any_rs = next((acc[k2] for k2 in run_keys if acc[k2]), [])
    print(f"\nP-frames only (I-frames are dense in every policy), mv source = {a.mv_source}, score >= {a.score}, "
          f"max-age = {a.max_age or 'none'}, mv-tol = {a.mv_tol:g} px, residual correction = {'on' if a.resid_correct else 'off'}, "
          f"box shift = {a.shift_mode}")
    if any_rs:
        print(f"dense model: {np.mean([r['dense_boxes'] for r in any_rs]):.2f} boxes per P-frame on average")
    if base:
        P, Rr, F = f1(base)
        print(f"baseline 'skip the frame, keep the previous frame's boxes' (100% saved on that frame): "
              f"precision {P:.3f} recall {Rr:.3f} F1 {F:.3f}")
    print(f"{'mode':5s} {'policy':6s} {'reuse in':>8s} {'rows/497':>8s} {'speedup':>8s} {'MAC saved':>9s} | {'precision':>9s} {'recall':>7s} "
          f"{'F1':>6s} {'AP50':>6s} {'AP75':>6s} {'AP':>6s} {'extra/fr':>8s} {'missed/fr':>9s} {'cos(det)':>8s}")
    for key in run_keys:
        pol, mode, kl = key
        rs = acc[key]
        if not rs:
            continue
        rows = int(round(np.mean([r["rows"] for r in rs])))
        if mode == "layer":
            sp = td / cyc_of(rows, kl)
            ms = (1 - mac_of(rows, kl) / md) * 100
        else:
            sp = td / sum(LM.frame_ffn_only(NTOK, rows, E.INPUT_WIDTH, E.INPUT_HEIGHT).values())
            ms = (1 - LM.macs_ffn_only(NTOK, rows, E.NUM_IMAGE_PATCHES) / md) * 100
        tp = sum(r["tp"] for r in rs); nd = sum(r["boxes"] for r in rs); nr = sum(r["dense_boxes"] for r in rs)
        P = tp / nd if nd else 1.0; Rr = tp / nr if nr else 1.0
        F = 2 * P * Rr / (P + Rr) if P + Rr else 0.0
        print(f"{mode:5s} {pol:6s} {'L1-' + str(kl):>8s} {rows:8d} {sp:7.2f}x {ms:8.1f}% | {P:9.3f} {Rr:7.3f} {F:6.3f} "
              f"{avg_prec(ap_dets[key], gts):6.3f} {avg_prec(ap_dets[key], gts, 0.75):6.3f} {ap_coco(ap_dets[key], gts):6.3f} "
              f"{np.mean([r['extra'] for r in rs]):8.2f} {np.mean([r['missed'] for r in rs]):9.2f} "
              f"{np.mean([r['cos_det'] for r in rs]):8.4f}")
    print("\nequal-compute baselines: dense model on every p-th frame of the GOP, boxes of the last computed")
    print("frame reused in between (no token gating). Same P-frames, same pseudo ground truth:")
    print(f"{'baseline':24s} {'P-frames run':>12s} {'speedup':>8s} {'MAC saved':>9s} | {'precision':>9s} {'recall':>7s} {'F1':>6s} {'AP50':>6s} {'AP75':>6s} {'AP':>6s}")
    for pp in SKIP_PERIODS:
        for rs, apd, suf in ((skip_rs[pp], skip_ap[pp], ""), (skip_rs_sh[pp], skip_ap_sh[pp], " +shift")):
            if not rs:
                continue
            frac = np.mean([r["computed"] for r in rs])
            P_, R_, F_ = f1(rs)
            print(f"{'run 1 of every ' + str(pp) + suf:24s} {frac*100:11.1f}% {1/max(frac, 1e-9):7.2f}x {(1-frac)*100:8.1f}% | "
                  f"{P_:9.3f} {R_:7.3f} {F_:6.3f} {avg_prec(apd, gts):6.3f} {avg_prec(apd, gts, 0.75):6.3f} {ap_coco(apd, gts):6.3f}")
    print("\ncodec-guided frame skipping: skip a P-frame while the macroblocks that really changed since the")
    print("last computed frame (INTRA, or mean|residual| > R) stay below tau; otherwise run the dense model:")
    print(f"{'rule':24s} {'P-frames run':>12s} {'speedup':>8s} {'MAC saved':>9s} | {'precision':>9s} {'recall':>7s} {'F1':>6s} {'AP50':>6s} {'AP75':>6s} {'AP':>6s}")
    for ck in cs_keys:
        for rs, apd, suf in ((cs_rs[ck], cs_ap[ck], ""), (cs_rs_sh[ck], cs_ap_sh[ck], " +shift")):
            if not rs:
                continue
            frac = np.mean([r["computed"] for r in rs])
            P_, R_, F_ = f1(rs)
            print(f"{('R=%g tau=%.2f' % ck) + suf:24s} {frac*100:11.1f}% {1/max(frac, 1e-9):7.2f}x {(1-frac)*100:8.1f}% | "
                  f"{P_:9.3f} {R_:7.3f} {F_:6.3f} {avg_prec(apd, gts):6.3f} {avg_prec(apd, gts, 0.75):6.3f} {ap_coco(apd, gts):6.3f}")
    print("\ncodec-guided frame skipping + token reuse on the computed frames")
    print("(token rule R2: reuse what did not really change; A: reuse only blocks COPIED in every frame since;")
    print(" L1-K: reuse in the first K layers only):")
    print(f"{'rule':28s} {'P-frames run':>12s} {'tokens/run':>10s} {'speedup':>8s} {'MAC saved':>9s} | {'precision':>9s} {'recall':>7s} "
          f"{'F1':>6s} {'AP50':>6s} {'AP75':>6s} {'AP':>6s}")
    for ck in cg_keys:
        for rs, apd, suf in ((cg_rs[ck], cg_ap[ck], ""), (cg_rs_sh[ck], cg_ap_sh[ck], " +shift")):
            if not rs:
                continue
            frac = np.mean([r["computed"] for r in rs])
            run_rows = [r["rows"] for r in rs if r["computed"]]
            cyc = np.mean([r["cyc"] for r in rs]); mac = np.mean([r["mac"] for r in rs])
            P_, R_, F_ = f1(rs)
            lab_ = f"R={ck[0]:g} tau={ck[1]:.2f} + {ck[2]}" + ("" if ck[3] == LAYERS else f" L1-{ck[3]}") + suf
            print(f"{lab_:28s} {frac*100:11.1f}% {np.mean(run_rows) if run_rows else 0:10.0f} "
                  f"{1/max(cyc, 1e-9):7.2f}x {(1-mac)*100:8.1f}% | {P_:9.3f} {R_:7.3f} {F_:6.3f} "
                  f"{avg_prec(apd, gts):6.3f} {avg_prec(apd, gts, 0.75):6.3f} {ap_coco(apd, gts):6.3f}")
    print("\nF1 by position in the GOP (frames since the last I-frame) - drift check:")
    print(f"{'mode':5s} {'policy':6s} {'reuse in':>8s} {'pos 1-3':>8s} {'pos 4-7':>8s} {'pos 8+':>8s}")
    for key in run_keys:
        rs = acc[key]
        if not rs:
            continue
        cols = []
        for lo, hi in ((1, 3), (4, 7), (8, 10 ** 6)):
            sub = [r for r in rs if lo <= r["gop_pos"] <= hi]
            cols.append(f"{f1(sub)[2]:8.3f}" if sub else f"{'-':>8s}")
        print(f"{key[1]:5s} {key[0]:6s} {'L1-' + str(key[2]):>8s} " + " ".join(cols))
    print(f"\nper-frame results: {a.csv}")


if __name__ == "__main__":
    main()
