"""
export_yolos.py - real YOLOS-Tiny backbone + a real CIF clip -> csim data for vit_tb.

Run this on your own machine (needs torch + transformers and internet for the first
download of the weights):

  pip install torch transformers scipy
  python3 scripts/export_yolos.py data/foreman \
      --yuv foreman_cif.yuv --mb-info mb_info.txt --frames 6 --check-torch

Then, in the project folder:
  ./vit_csim data/foreman full  6    (dense reference run; same arguments for Vitis csim)
  ./vit_csim data/foreman gated 6    (motion-gated run)

What it writes (same layout as make_synthetic.py):
  OUT/weights/*.float32.bin       YOLOS-Tiny backbone in the Edge-ViT layout, every tensor
                                  rounded to its kernel type grid (read from datatypes.hpp)
  OUT/frames/frame_K.float32.bin  [3][288][352] RGB pixels as the kernel reads them (u8/256)
  OUT/mb_info.txt                 the macroblock lines of the same frames (re-based to frame 0)
  OUT/golden/full_K.float32.bin   dense float reference after layer 11
  OUT/golden/gated_K.float32.bin  gated float reference (whole-layer reuse, --policy/--mv-source)
  OUT/golden/active_K.txt         token list the gated reference computed
  OUT/golden/reuse_K.txt          reuse table of the gated reference
  OUT/policy.txt                  "<policy> <mv-source>", read by vit_tb

Folding done here, so the kernel needs no extra hardware:
  * CLS token and the 100 detection tokens are added into pos_embed rows 0 and 397..496
  * HF normalisation (u8/255 - mean)/std is folded into the patch-embedding weight/bias,
    because the kernel reads pixels as ap_ufixed<8,0> = u8/256
  * pos_embed is interpolated from YOLOS' pre-training grid to the CIF 18x22 grid with the
    model's own bicubic interpolation

The script stops with a clear message if any tensor would overflow its ap_fixed type
(ap_fixed wraps on overflow, which would silently corrupt the result).

IMPORTANT about the clip: frame K of the .yuv must be the frame whose macroblocks are
frame K of mb_info.txt. With B-frames the decoder logs macroblocks in decoding order but
writes the .yuv in display order, and B/P blocks may reference frames other than the
previous one. Phase-1 gating assumes "COPIED = same as the previous processed frame", so
encode the test clip with P-frames only and one reference frame (JM: NumberBFrames = 0,
NumberReferenceFrames = 1; x264: -bf 0 -refs 1).
"""
import argparse
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edgevit_io as E


# --------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------
def load_yolos(name):
    try:
        import torch
        from transformers import YolosForObjectDetection
    except ImportError as e:
        raise SystemExit(f"this script needs torch and transformers ({e}). pip install torch transformers")

    model = YolosForObjectDetection.from_pretrained(name).eval()
    cfg = model.config
    expect = {"hidden_size": E.D, "num_hidden_layers": E.NUM_LAYERS, "num_attention_heads": E.NUM_HEADS,
              "intermediate_size": E.HIDDEN, "patch_size": E.PATCH, "num_detection_tokens": E.NUM_DET_TOKENS,
              "num_channels": E.INPUT_CHANNELS}
    wrong = {k: (getattr(cfg, k), v) for k, v in expect.items() if getattr(cfg, k) != v}
    if wrong:
        raise SystemExit(f"{name} does not match include/model.hpp: {wrong} (config, kernel)")
    if getattr(cfg, "use_mid_position_embeddings", False):
        raise SystemExit("use_mid_position_embeddings=True is not supported by the kernel (YOLOS-Tiny has it off)")
    if getattr(cfg, "hidden_act", "gelu") != "gelu":
        raise SystemExit(f"hidden_act={cfg.hidden_act}; the kernel implements exact GELU")
    if not getattr(cfg, "qkv_bias", True):
        raise SystemExit("qkv_bias=False; export a zero bias or adapt export_backbone")

    sd = {k: v.detach().double().cpu().numpy() for k, v in model.state_dict().items()}

    emb = model.vit.embeddings
    with torch.no_grad():
        pe = emb.interpolation(emb.position_embeddings, (E.INPUT_HEIGHT, E.INPUT_WIDTH))
    pe = pe[0].double().cpu().numpy()
    if pe.shape != (E.NUM_TOKENS, E.D):
        raise SystemExit(f"interpolated position embeddings have shape {pe.shape}, expected {(E.NUM_TOKENS, E.D)}")

    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    try:
        from transformers import AutoImageProcessor
        proc = AutoImageProcessor.from_pretrained(name)
        mean, std = list(proc.image_mean), list(proc.image_std)
    except Exception as e:                                            # offline etc.
        print(f"[warn] image processor not loaded ({e}); using ImageNet mean/std")

    eps = float(getattr(cfg, "layer_norm_eps", 1e-12))
    return model, sd, pe, mean, std, eps


def torch_encoder_output(model, u8):
    """Output of the last encoder layer (before YOLOS' final LayerNorm) for one frame,
    computed by the unmodified HF model from its normal input (u8/255 - mean)/std."""
    import torch
    from transformers import AutoImageProcessor
    try:
        proc = AutoImageProcessor.from_pretrained(model.name_or_path)
        mean, std = np.array(proc.image_mean), np.array(proc.image_std)
    except Exception:
        mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    px = (u8.astype(np.float64) / 255.0 - mean.reshape(3, 1, 1)) / std.reshape(3, 1, 1)
    grab = {}

    def hook(_m, _inp, out):
        grab["x"] = out[0] if isinstance(out, (tuple, list)) else out

    h = model.vit.encoder.layer[-1].register_forward_hook(hook)
    with torch.no_grad():
        model.vit(torch.from_numpy(px[None]).float())
    h.remove()
    return grab["x"][0].double().cpu().numpy()


# --------------------------------------------------------------------------------------
# mb_info slicing: keep the frames [start, start+count) and nothing else, so that
# frame K of the output folder is frame K of the sliced mb_info (vit_tb indexes from 0)
# --------------------------------------------------------------------------------------
def slice_mb_info(src, dst, start, count):
    kept, idx, prev = 0, -1, None
    with open(src, errors="replace") as fi, open(dst, "w") as fo:
        for line in fi:
            p = line.split()
            if len(p) < 3 or p[0] != "MB":
                continue
            if p[1] != prev:
                idx += 1
                prev = p[1]
            if start <= idx < start + count:
                fo.write(line.rstrip("\r\n") + "\n")
                kept += 1
            elif idx >= start + count:
                break
    return kept


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="output data folder (passed to vit_tb as DATA_DIR)")
    ap.add_argument("--yuv", required=True, help="raw I420 352x288 clip (the one the decoder produced)")
    ap.add_argument("--mb-info", required=True, help="mb_info.txt written by the decoder hook for the same clip")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--start", type=int, default=0, help="first frame (same index in .yuv and mb_info)")
    ap.add_argument("--model", default="hustvl/yolos-tiny")
    ap.add_argument("--policy", default="B0", choices=list(E.POLICIES))
    ap.add_argument("--mv-source", default="prevgop", choices=list(E.MV_SOURCES))
    ap.add_argument("--check-torch", action="store_true",
                    help="compare the float reference with the unmodified HF model on every frame")
    a = ap.parse_args()

    for sub in ("frames", "golden", "out"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)

    # ---- weights ----
    print(f"loading {a.model} ...")
    model, sd, pe, mean, std, eps = load_yolos(a.model)
    stats = E.export_backbone(sd, pe, mean, std, a.out)
    bad = E.check_weight_ranges(stats)
    worst = sorted(stats.items(), key=lambda kv: -kv[1] / E.RANGES[E._kind(kv[0])])[:5]
    print("closest to their type limit:")
    for n, m in worst:
        t = E._kind(n)
        print(f"   {n:24s} max|w|={m:8.4f}  limit {E.RANGES[t]:g}  ({E.type_label(t)})")
    if bad:
        raise SystemExit("\nweights out of fixed-point range (the kernel would wrap around):\n"
                         + E.format_range_errors(bad))
    # Types with unused integer bits waste precision. Example: wt_attn_bias_t = ap_fixed<16,7>
    # has a step of 2^-9, and on test weights it alone caused ~90% of the rounding error.
    per_type = {}
    for n, m in stats.items():
        t = E._kind(n)
        per_type[t] = max(per_type.get(t, 0.0), m)
    for t, m in sorted(per_type.items()):
        w, i = E.TYPES[t]
        need = max(int(np.floor(np.log2(m))) + 2, 1) if m > 0 else 1
        if t != "fm_t" and i > need + 1:
            print(f"[hint] {E.type_label(t)}: max|w| = {m:.3f} needs only {need} integer bits; "
                  f"ap_fixed<{w},{need + 1}> (one bit of headroom) would be {2 ** (i - need - 1)}x finer")
    if abs(eps - E.NORM_EPS) > 1e-9:
        print(f"[note] model layer_norm_eps={eps:g}, kernel uses {E.NORM_EPS:g} (ViT_compute.cpp); "
              f"the reference follows the kernel. Effect is negligible unless a token's variance is ~eps.")

    # ---- metadata ----
    mb_out = os.path.join(a.out, "mb_info.txt")
    n_lines = slice_mb_info(a.mb_info, mb_out, a.start, a.frames)
    classes = E.parse_mb_info(mb_out)
    gm = E.gop_motion(classes)
    with open(os.path.join(a.out, "policy.txt"), "w") as fo:
        fo.write(f"{a.policy} {a.mv_source}\n")
    if len(classes) < a.frames:
        raise SystemExit(f"mb_info has only {len(classes)} frame(s) from frame {a.start}; asked for {a.frames}")
    print(f"mb_info: {n_lines} lines, {len(classes)} frames kept")

    # ---- frames + goldens ----
    W = E.load_backbone(a.out)
    cache, worst_x = None, 0.0
    frames = list(E.read_yuv420_frames(a.yuv, a.start, a.frames))
    if len(frames) < a.frames:
        raise SystemExit(f"{a.yuv} has only {len(frames)} frame(s) from frame {a.start}")
    for k, (y, u, v) in enumerate(frames):
        u8 = E.yuv420_to_rgb_u8(y, u, v)
        x_in = (u8 / 256.0).astype(np.float32)
        x_in.tofile(os.path.join(a.out, "frames", f"frame_{k}.float32.bin"))
        x_in = x_in.astype(np.float64)

        st = {}
        full, _ = E.reference_forward_reuse(W, x_in, stats=st)
        full.astype(np.float32).tofile(os.path.join(a.out, "golden", f"full_{k}.float32.bin"))
        tables = E.build_tables(classes, gm, k, a.policy, a.mv_source)
        gated, cache = E.reference_forward_reuse(W, x_in, tables, cache)
        gated.astype(np.float32).tofile(os.path.join(a.out, "golden", f"gated_{k}.float32.bin"))
        E.write_tables(a.out, k, tables)
        lst = np.arange(E.NUM_TOKENS) if tables is None else tables["active"]

        peak = max(max(st["x"]), max(st["fc1"]), max(st["qkv"]), max(st.get("score", [0])))
        worst_x = max(worst_x, peak)
        cnt = np.bincount(classes[k]["cls"], minlength=4)
        rel = np.sqrt(((gated - full) ** 2).mean()) / np.sqrt((full ** 2).mean())
        line = (f"frame {k}: {'I' if (k == 0 or classes[k]['is_intra']) else 'P'}  COPIED={cnt[1]:3d} MOVED={cnt[2]:3d} "
                f"ACTIVE={cnt[0]:3d} missing={cnt[3]:3d}  computed {len(lst):3d}/{E.NUM_TOKENS}  "
                f"peak|act|={peak:6.1f}  gated-vs-dense relRMS={rel:.4f}")
        if a.check_torch:
            ref = torch_encoder_output(model, u8)
            rt = np.sqrt(((full - ref) ** 2).mean()) / np.sqrt((ref ** 2).mean())
            line += f"  ref-vs-HF relRMS={rt:.4f}"
        print(line, flush=True)

    lim = E.RANGES["fm_t"]
    if worst_x >= lim:
        raise SystemExit(f"activations reach {worst_x:.1f} >= {lim:g}, the range of {E.type_label('fm_t')}: "
                         f"widen fm_t in include/datatypes.hpp")
    print(f"peak activation {worst_x:.1f} of {lim:g} allowed by {E.type_label('fm_t')}")
    print(f"\ndone. next:\n  ./vit_csim {a.out} full {a.frames}\n  ./vit_csim {a.out} gated {a.frames}")


if __name__ == "__main__":
    main()
