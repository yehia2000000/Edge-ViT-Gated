"""
edgevit_io.py - numpy-only helpers shared by the export / synthetic / check scripts.

  export_backbone()   HF-YOLOS-style state dict (numpy)  ->  Edge-ViT .bin files
  load_backbone()     .bin files  ->  numpy weights (exactly what the kernel reads)
  reference_forward() float model of the kernel, dense or FFN-gated

Geometry and token layout must match include/model.hpp:
  token 0 = CLS, tokens 1..396 = image patches (raster, = macroblock + 1),
  tokens 397..496 = YOLOS detection tokens.
"""
import os
import re
import math
import numpy as np

# ---- must match include/model.hpp ----------------------------------------------------
INPUT_CHANNELS, INPUT_WIDTH, INPUT_HEIGHT = 3, 352, 288
PATCH = 16
D, HIDDEN, NUM_LAYERS, NUM_HEADS = 192, 768, 12, 3
GRID_W, GRID_H = INPUT_WIDTH // PATCH, INPUT_HEIGHT // PATCH          # 22 x 18
NUM_IMAGE_PATCHES = GRID_W * GRID_H                                   # 396
NUM_DET_TOKENS = 100
FIRST_DET_TOKEN = 1 + NUM_IMAGE_PATCHES
NUM_TOKENS = 1 + NUM_IMAGE_PATCHES + NUM_DET_TOKENS                   # 497 (= NUM_PATCHES)
ATTN_SCALE = 0.125                                                    # set in ViT_compute.cpp
NORM_EPS = 1e-6                                                       # set in ViT_compute.cpp

# ---- fixed-point types: read from include/datatypes.hpp so the export always rounds to the
#      grid the kernel actually uses (widen a type there and the export follows) ----------
_DEFAULT_TYPES = {"fm_t": (32, 10), "wt_linear_t": (16, 2), "wt_attn_bias_t": (16, 7),
                  "wt_bias_t": (16, 5), "wt_norm_t": (16, 5), "wt_patch_embed_t": (16, 0)}


def _read_types():
    hdr = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "include", "datatypes.hpp")
    types = dict(_DEFAULT_TYPES)
    try:
        for w, i, name in re.findall(r"typedef\s+ap_fixed<\s*(\d+)\s*,\s*(-?\d+)\s*>\s+(\w+)\s*;", open(hdr).read()):
            types[name] = (int(w), int(i))
    except OSError:
        pass
    return types


TYPES = _read_types()                                     # name -> (W, I) of ap_fixed<W,I>
STEPS = {t: 2.0 ** -(w - i) for t, (w, i) in TYPES.items()}       # LSB
RANGES = {t: 2.0 ** (i - 1) for t, (w, i) in TYPES.items()}       # |x| < 2^(I-1)


def type_label(t):
    w, i = TYPES[t]
    return f"{t} (ap_fixed<{w},{i}>)"


TENSOR_TYPE = {
    "patch_embed_weight": "wt_patch_embed_t",
    "patch_embed_bias": "wt_bias_t",
    "pos_embed": "fm_t",
    "qkv_weight": "wt_linear_t",
    "attn_proj_weight": "wt_linear_t",
    "qkv_bias": "wt_attn_bias_t",
    "attn_proj_bias": "wt_attn_bias_t",
    "fc1_weight": "wt_linear_t",
    "fc2_weight": "wt_linear_t",
    "fc1_bias": "wt_bias_t",
    "fc2_bias": "wt_bias_t",
    "norm1_weight": "wt_norm_t",
    "norm2_weight": "wt_norm_t",
    "norm1_bias": "wt_bias_t",
    "norm2_bias": "wt_bias_t",
}


def _kind(name):
    base = name.split("_", 1)[1] if name[0] == "l" and name[1].isdigit() else name
    return TENSOR_TYPE[base]


def to_grid(name, arr):
    """Round to nearest on the kernel type's grid. The kernel converts float->ap_fixed by
    truncation (AP_TRN); handing it values that are already on the grid makes that
    conversion exact and removes truncation's systematic downward bias."""
    step = STEPS[_kind(name)]
    return np.round(np.asarray(arr, np.float64) / step) * step


def _write(path, arr):
    np.ascontiguousarray(arr, dtype=np.float32).tofile(path)


def _hf(i, suffix):
    return f"vit.encoder.layer.{i}.{suffix}"


def export_backbone(sd, pos_embed_full, image_mean, image_std, out_dir):
    """
    sd             : dict name -> numpy array, HF YolosForObjectDetection naming
    pos_embed_full : [NUM_TOKENS, D] position embeddings already interpolated to the
                     CIF grid, ordered [cls, patches (raster), detection tokens]
    image_mean/std : per-channel normalisation of the HF image processor (0..1 scale)

    The kernel reads pixels as ap_ufixed<8,0>, i.e. u8/256. HF feeds
    (u8/255 - mean)/std. Both are linear in u8, so the normalisation is folded
    into the patch-embedding weight and bias here.
    Returns {file_name: max_abs} for every tensor written.
    """
    w = os.path.join(out_dir, "weights")
    os.makedirs(w, exist_ok=True)
    stats = {}

    def put(name, arr):
        arr = np.asarray(arr, dtype=np.float64)
        stats[name] = float(np.abs(arr).max())
        _write(os.path.join(w, name + ".float32.bin"), to_grid(name, arr))

    mean = np.asarray(image_mean, np.float64).reshape(3, 1, 1)
    std = np.asarray(image_std, np.float64).reshape(3, 1, 1)
    pw = sd["vit.embeddings.patch_embeddings.projection.weight"].astype(np.float64)  # [D,3,16,16]
    pb = sd["vit.embeddings.patch_embeddings.projection.bias"].astype(np.float64)
    pw_fold = pw * (256.0 / 255.0) / std[None]
    pb_fold = pb - (pw * (mean / std)[None]).sum(axis=(1, 2, 3))
    put("patch_embed_weight", pw_fold)
    put("patch_embed_bias", pb_fold)

    pe = np.array(pos_embed_full, np.float64).copy()
    assert pe.shape == (NUM_TOKENS, D), pe.shape
    pe[0] += sd["vit.embeddings.cls_token"].reshape(D)
    if NUM_DET_TOKENS:
        pe[FIRST_DET_TOKEN:] += sd["vit.embeddings.detection_tokens"].reshape(NUM_DET_TOKENS, D)
    put("pos_embed", pe)

    for i in range(NUM_LAYERS):
        a = "attention.attention."
        qkv_w = np.concatenate([sd[_hf(i, a + n + ".weight")] for n in ("query", "key", "value")], 0)
        qkv_b = np.concatenate([sd[_hf(i, a + n + ".bias")] for n in ("query", "key", "value")], 0)
        put(f"l{i}_qkv_weight", qkv_w)
        put(f"l{i}_qkv_bias", qkv_b)
        put(f"l{i}_attn_proj_weight", sd[_hf(i, "attention.output.dense.weight")])
        put(f"l{i}_attn_proj_bias", sd[_hf(i, "attention.output.dense.bias")])
        put(f"l{i}_fc1_weight", sd[_hf(i, "intermediate.dense.weight")])
        put(f"l{i}_fc1_bias", sd[_hf(i, "intermediate.dense.bias")])
        put(f"l{i}_fc2_weight", sd[_hf(i, "output.dense.weight")])
        put(f"l{i}_fc2_bias", sd[_hf(i, "output.dense.bias")])
        put(f"l{i}_norm1_weight", sd[_hf(i, "layernorm_before.weight")])
        put(f"l{i}_norm1_bias", sd[_hf(i, "layernorm_before.bias")])
        put(f"l{i}_norm2_weight", sd[_hf(i, "layernorm_after.weight")])
        put(f"l{i}_norm2_bias", sd[_hf(i, "layernorm_after.bias")])
    return stats


def check_weight_ranges(stats):
    """Return [(tensor, max_abs, limit, type_label, integer_bits_needed)] for tensors that
    would overflow their kernel type (ap_fixed wraps around on overflow)."""
    bad = []
    for name, m in stats.items():
        t = _kind(name)
        if m >= RANGES[t]:
            need = int(math.floor(math.log2(m))) + 2          # sign bit + integer bits
            bad.append((name, m, RANGES[t], type_label(t), need))
    return bad


def format_range_errors(bad):
    lines = []
    for name, m, lim, t, need in bad:
        w = int(t.split("<")[1].split(",")[0])
        lines.append(f"  {name}: max|w| = {m:.4f} >= {lim:g}, the limit of {t}. "
                     f"Widen it in include/datatypes.hpp to ap_fixed<{w},{need}> or more "
                     f"(the export reads the new type automatically).")
    return "\n".join(lines)


def load_backbone(out_dir):
    w = os.path.join(out_dir, "weights")
    rd = lambda n, shape: np.fromfile(os.path.join(w, n + ".float32.bin"), np.float32).reshape(shape).astype(np.float64)
    W = {
        "patch_w": rd("patch_embed_weight", (D, 3, PATCH, PATCH)),
        "patch_b": rd("patch_embed_bias", (D,)),
        "pos": rd("pos_embed", (NUM_TOKENS, D)),
        "layers": [],
    }
    for i in range(NUM_LAYERS):
        W["layers"].append({
            "qkv_w": rd(f"l{i}_qkv_weight", (3 * D, D)), "qkv_b": rd(f"l{i}_qkv_bias", (3 * D,)),
            "proj_w": rd(f"l{i}_attn_proj_weight", (D, D)), "proj_b": rd(f"l{i}_attn_proj_bias", (D,)),
            "fc1_w": rd(f"l{i}_fc1_weight", (HIDDEN, D)), "fc1_b": rd(f"l{i}_fc1_bias", (HIDDEN,)),
            "fc2_w": rd(f"l{i}_fc2_weight", (D, HIDDEN)), "fc2_b": rd(f"l{i}_fc2_bias", (D,)),
            "n1_w": rd(f"l{i}_norm1_weight", (D,)), "n1_b": rd(f"l{i}_norm1_bias", (D,)),
            "n2_w": rd(f"l{i}_norm2_weight", (D,)), "n2_b": rd(f"l{i}_norm2_bias", (D,)),
        })
    return W


def _ln(x, w, b):
    mu = x.mean(-1, keepdims=True)
    var = (x * x).mean(-1, keepdims=True) - mu * mu
    return (x - mu) / np.sqrt(var + NORM_EPS) * w + b


try:
    from scipy.special import erf as _erf
except ImportError:                                   # slower, same result
    _erf = np.vectorize(math.erf)


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def embed(W, img):
    """img: [3, H, W] float in [0,1) exactly as the kernel sees it (u8/256)."""
    p = img.reshape(3, GRID_H, PATCH, GRID_W, PATCH).transpose(1, 3, 0, 2, 4).reshape(NUM_IMAGE_PATCHES, -1)
    x = np.zeros((NUM_TOKENS, D))
    x[1:FIRST_DET_TOKEN] = p @ W["patch_w"].reshape(D, -1).T + W["patch_b"]
    return x + W["pos"]


def reference_forward(W, img, active=None, ffn_cache=None, stats=None):
    """
    Float model of ViT_compute. active=None -> dense. Otherwise active is an int array of
    token indices whose FFN is recomputed; the others take ffn_cache[layer] (previous frame).
    Returns (x_out [NUM_TOKENS, D], new_ffn_cache [L, NUM_TOKENS, D]).
    """
    x = embed(W, img)
    cache = np.zeros((NUM_LAYERS, NUM_TOKENS, D)) if ffn_cache is None else ffn_cache.copy()
    hd = D // NUM_HEADS
    for li, L in enumerate(W["layers"]):
        h = _ln(x, L["n1_w"], L["n1_b"])
        qkv = h @ L["qkv_w"].T + L["qkv_b"]
        q, k, v = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
        o = np.zeros_like(x)
        for hh in range(NUM_HEADS):
            sl = slice(hh * hd, (hh + 1) * hd)
            s = (q[:, sl] @ k[:, sl].T) * ATTN_SCALE
            if stats is not None:
                stats.setdefault("score", []).append(float(np.abs(s).max()))
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            o[:, sl] = s @ v[:, sl]
        x = x + (o @ L["proj_w"].T + L["proj_b"])
        h2 = _ln(x, L["n2_w"], L["n2_b"])
        rows = np.arange(NUM_TOKENS) if active is None else np.asarray(active)
        f1 = _gelu(h2[rows] @ L["fc1_w"].T + L["fc1_b"])
        cache[li, rows] = f1 @ L["fc2_w"].T + L["fc2_b"]
        x = x + cache[li]
        if stats is not None:
            stats.setdefault("x", []).append(float(np.abs(x).max()))
            stats.setdefault("fc1", []).append(float(np.abs(f1).max()))
            stats.setdefault("qkv", []).append(float(np.abs(qkv).max()))
    return x, cache


def reference_forward_reuse(W, img, tables=None, prev_cache=None, stats=None):
    """
    Float model of ViT_compute with whole-layer token reuse (what the kernel does now).
    tables=None -> dense. Otherwise tables is build_tables(...): the active tokens run the
    whole layer (Q, attention over all keys, proj, FFN); K and V are computed for every
    token; each reused token's layer output is
        sum_i w[j][i] * prev_cache[layer][src[j][i]].
    Returns (x_out [NUM_TOKENS, D], cache [L, NUM_TOKENS, D] = every layer's output).
    """
    x = embed(W, img)
    cache = np.zeros((NUM_LAYERS, NUM_TOKENS, D))
    rows = np.arange(NUM_TOKENS) if tables is None else np.asarray(tables["active"])
    if tables is not None:
        covered = np.zeros(NUM_TOKENS, int)
        covered[rows] += 1
        covered[tables["tokens"]] += 1
        assert (covered == 1).all(), "every token must be either active or reused"
    hd = D // NUM_HEADS
    for li, L in enumerate(W["layers"]):
        h = _ln(x, L["n1_w"], L["n1_b"])
        q = h[rows] @ L["qkv_w"][:D].T + L["qkv_b"][:D]
        k = h @ L["qkv_w"][D:2 * D].T + L["qkv_b"][D:2 * D]
        v = h @ L["qkv_w"][2 * D:].T + L["qkv_b"][2 * D:]
        o = np.zeros((len(rows), D))
        for hh in range(NUM_HEADS):
            sl = slice(hh * hd, (hh + 1) * hd)
            sc = (q[:, sl] @ k[:, sl].T) * ATTN_SCALE
            if stats is not None:
                stats.setdefault("score", []).append(float(np.abs(sc).max()))
            sc = np.exp(sc - sc.max(-1, keepdims=True))
            sc /= sc.sum(-1, keepdims=True)
            o[:, sl] = sc @ v[:, sl]
        xa = x[rows] + (o @ L["proj_w"].T + L["proj_b"])
        f1 = _gelu(_ln(xa, L["n2_w"], L["n2_b"]) @ L["fc1_w"].T + L["fc1_b"])
        xa = xa + (f1 @ L["fc2_w"].T + L["fc2_b"])
        xn = np.zeros_like(x)
        xn[rows] = xa
        if tables is not None and len(tables["tokens"]):
            xn[tables["tokens"]] = (prev_cache[li][tables["src"]] * tables["w"][..., None]).sum(1)
        cache[li] = xn
        x = xn
        if stats is not None:
            stats.setdefault("x", []).append(float(np.abs(x).max()))
            stats.setdefault("fc1", []).append(float(np.abs(f1).max()))
            stats.setdefault("qkv", []).append(float(max(np.abs(q).max(), np.abs(k).max(), np.abs(v).max())))
    return x, cache


# ---- mb_info -> tables (same rules and arithmetic as testbench/token_classify.hpp) ------
TOK_ACTIVE, TOK_COPIED, TOK_MOVED, TOK_MISSING = 0, 1, 2, 3
POLICIES = {"A": None, "B0": 0.0, "B1": 1.0, "B2": 2.0, "B3": 3.0}
MV_SOURCES = ("block", "gop", "prevgop")


def parse_mb_info(path):
    """Per frame: cls, intra, seen, cbp, mv [396,2] (pixels), rmean (mean |residual|),
    is_intra (I-frame), gop (index). A new frame starts whenever the written frame number
    changes (it restarts every GOP)."""
    frames, prev = [], None
    for line in open(path, errors="replace"):
        p = line.split()
        if len(p) < 7 or p[0] != "MB":
            continue
        written, mb, typ = int(p[1]), int(p[2]), p[3]
        i = 4
        cbp = None
        if p[i] == "CBP":
            cbp = int(p[i + 1]); i += 2
        if p[i] != "mv":
            continue
        mvx, mvy = float(p[i + 1]), float(p[i + 2]); i += 3
        vals = [int(v) for v in p[i + 1:]] if (i < len(p) and p[i] == "resid") else []
        rmean = (sum(abs(v) for v in vals) / len(vals)) if vals else 0.0
        if cbp is None:
            cbp = 1 if any(v != 0 for v in vals) else 0
        if written != prev:
            n = NUM_IMAGE_PATCHES
            frames.append({"gop_frame": written, "cls": np.full(n, TOK_MISSING, np.uint8),
                           "intra": np.zeros(n, bool), "seen": np.zeros(n, bool), "cbp": np.zeros(n, int),
                           "mv": np.zeros((n, 2)), "rmean": np.zeros(n)})
            prev = written
        f = frames[-1]
        if 0 <= mb < NUM_IMAGE_PATCHES:
            intra = (typ == "INTRA")
            f["intra"][mb], f["seen"][mb], f["cbp"][mb] = intra, True, cbp
            f["mv"][mb] = (mvx, mvy)
            f["rmean"][mb] = rmean
            f["cls"][mb] = TOK_ACTIVE if (intra or cbp != 0) else (TOK_COPIED if (mvx == 0 and mvy == 0) else TOK_MOVED)
    gop = 0
    for k, f in enumerate(frames):
        f["is_intra"] = bool(f["intra"].all() and f["seen"].all())
        if k > 0 and f["is_intra"]:
            gop += 1
        f["gop"] = gop
    return frames


def gop_motion(frames):
    """Mean mv of the moving, non-INTRA macroblocks of each GOP (None if none moved).
    Summed sequentially in frame then macroblock order, like the C++ host code."""
    sums = {}
    for f in frames:
        sx, sy, n = sums.get(f["gop"], (0.0, 0.0, 0))
        for mb in range(NUM_IMAGE_PATCHES):
            mvx, mvy = float(f["mv"][mb][0]), float(f["mv"][mb][1])
            if f["seen"][mb] and not f["intra"][mb] and (mvx != 0.0 or mvy != 0.0):
                sx += mvx; sy += mvy; n += 1
        sums[f["gop"]] = (sx, sy, n)
    return {g: ((sx / n, sy / n) if n else None) for g, (sx, sy, n) in sums.items()}


def build_tables(frames, gm, k, policy="B0", mv_source="prevgop", mv_tol=0.0):
    """What the ARM sends for frame k. None = dense (frame 0 or I-frame).
    mv_tol: a block whose |mv| = max(|mvx|, |mvy|) <= mv_tol px counts as still (reused in place,
    as if mv = 0); 0 = exact mv == 0 (the hardware default, testbench/token_classify.hpp). Otherwise
    {"active": int[], "tokens": int[], "src": int[n,4], "w": float[n,4], "wq": int[n,4]}
    with weights truncated to the kernel's 2^-15 grid (wq = w * 2^15)."""
    f = frames[k]
    if k == 0 or f["is_intra"]:
        return None
    T = POLICIES[policy]
    g = None
    if mv_source == "gop":
        g = gm.get(f["gop"])
    elif mv_source == "prevgop" and f["gop"] > 0:
        g = gm.get(f["gop"] - 1)
    active, tokens, src, wq = [0], [], [], []
    for mb in range(NUM_IMAGE_PATCHES):
        mvx, mvy = float(f["mv"][mb][0]), float(f["mv"][mb][1])
        still = max(abs(mvx), abs(mvy)) <= mv_tol
        if not f["seen"][mb] or f["intra"][mb]:
            reuse = False
        elif T is None:
            reuse = (f["cbp"][mb] == 0) and still
        else:
            reuse = (f["cbp"][mb] == 0) or (float(f["rmean"][mb]) <= T)
        t = mb + 1
        if not reuse:
            active.append(t)
            continue
        tokens.append(t)
        if still:
            src.append([t, t, t, t]); wq.append([32768, 0, 0, 0])
            continue
        mx, my = (g if g is not None else (mvx, mvy))
        r, c = mb // GRID_W, mb % GRID_W
        sr = min(max(r + my / 16.0, 0.0), float(GRID_H - 1))
        sc = min(max(c + mx / 16.0, 0.0), float(GRID_W - 1))
        r0, c0 = int(math.floor(sr)), int(math.floor(sc))
        r1, c1 = min(r0 + 1, GRID_H - 1), min(c0 + 1, GRID_W - 1)
        fr, fc = sr - r0, sc - c0
        src.append([1 + r0 * GRID_W + c0, 1 + r0 * GRID_W + c1, 1 + r1 * GRID_W + c0, 1 + r1 * GRID_W + c1])
        wq.append([math.floor(x * 32768.0) for x in ((1.0 - fr) * (1.0 - fc), (1.0 - fr) * fc, fr * (1.0 - fc), fr * fc)])
    active += list(range(FIRST_DET_TOKEN, NUM_TOKENS))
    wq = np.array(wq, np.int64).reshape(-1, 4)
    return {"active": np.array(active, np.int64), "tokens": np.array(tokens, np.int64),
            "src": np.array(src, np.int64).reshape(-1, 4), "wq": wq, "w": wq / 32768.0}


def write_tables(out_dir, k, tables):
    """golden/active_K.txt and golden/reuse_K.txt, read back by vit_tb.cpp as a cross-check."""
    act = np.arange(NUM_TOKENS) if tables is None else tables["active"]
    np.savetxt(os.path.join(out_dir, "golden", f"active_{k}.txt"), act, fmt="%d")
    with open(os.path.join(out_dir, "golden", f"reuse_{k}.txt"), "w") as fo:
        if tables is not None:
            for t, s4, w4 in zip(tables["tokens"], tables["src"], tables["wq"]):
                fo.write(f"{t} {s4[0]} {s4[1]} {s4[2]} {s4[3]} {w4[0]} {w4[1]} {w4[2]} {w4[3]}\n")


# ---- raw video ----------------------------------------------------------------------------
def read_yuv420_frames(path, start, count, width=INPUT_WIDTH, height=INPUT_HEIGHT):
    """8-bit planar I420 (.yuv as used by JM). Yields (Y, U, V) uint8 planes."""
    fsize = width * height * 3 // 2
    with open(path, "rb") as f:
        f.seek(start * fsize)
        for _ in range(count):
            buf = f.read(fsize)
            if len(buf) < fsize:
                return
            a = np.frombuffer(buf, np.uint8)
            y = a[:width * height].reshape(height, width)
            u = a[width * height:width * height * 5 // 4].reshape(height // 2, width // 2)
            v = a[width * height * 5 // 4:].reshape(height // 2, width // 2)
            yield y, u, v


def yuv420_to_rgb_u8(y, u, v):
    """BT.601 limited range (the convention of the standard CIF test sequences),
    chroma upsampled by 2x2 replication. Returns [3, H, W] uint8."""
    Y = y.astype(np.float64) - 16.0
    U = np.repeat(np.repeat(u, 2, 0), 2, 1).astype(np.float64) - 128.0
    V = np.repeat(np.repeat(v, 2, 0), 2, 1).astype(np.float64) - 128.0
    r = 1.164 * Y + 1.596 * V
    g = 1.164 * Y - 0.392 * U - 0.813 * V
    b = 1.164 * Y + 2.017 * U
    return np.clip(np.round(np.stack([r, g, b])), 0, 255).astype(np.uint8)
