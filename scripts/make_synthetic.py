"""
make_synthetic.py - self-contained test data for the gated ViT kernel (no torch needed).

Builds random weights in HF-YOLOS naming, pushes them through the same export path the
real model uses, and writes a synthetic clip whose macroblock classes are consistent
with its pixels (COPIED blocks are pixel-identical to the previous frame, MOVED blocks
are shifted copies). Goldens come from the float reference in edgevit_io.py.

  python3 scripts/make_synthetic.py OUT_DIR [--frames 4] [--seed 1] [--gop N]
                                   [--policy B0] [--mv-source prevgop]

OUT_DIR/
  weights/*.float32.bin      kernel weights (Edge-ViT layout)
  frames/frame_K.float32.bin [3][288][352] pixels as the kernel reads them (u8/256)
  mb_info.txt                synthetic H.264 metadata (CBP format)
  golden/full_K.float32.bin  dense reference output after layer 11
  golden/gated_K.float32.bin gated reference output (whole-layer reuse, --policy/--mv-source)
  golden/active_K.txt        active token list used for the gated golden
  golden/reuse_K.txt         reuse table used for the gated golden
  policy.txt                 "<policy> <mv-source>", read by vit_tb
"""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edgevit_io as E


def random_state_dict(rng):
    n = lambda *s, sd=0.05: rng.normal(0, sd, s)
    sd = {
        "vit.embeddings.cls_token": n(1, 1, E.D),
        "vit.embeddings.detection_tokens": n(1, E.NUM_DET_TOKENS, E.D),
        "vit.embeddings.patch_embeddings.projection.weight": n(E.D, 3, E.PATCH, E.PATCH, sd=0.015),
        "vit.embeddings.patch_embeddings.projection.bias": n(E.D, sd=0.02),
    }
    for i in range(E.NUM_LAYERS):
        h = lambda s: f"vit.encoder.layer.{i}.{s}"
        for q in ("query", "key", "value"):
            sd[h(f"attention.attention.{q}.weight")] = n(E.D, E.D)
            sd[h(f"attention.attention.{q}.bias")] = n(E.D, sd=0.02)
        sd[h("attention.output.dense.weight")] = n(E.D, E.D)
        sd[h("attention.output.dense.bias")] = n(E.D, sd=0.02)
        sd[h("intermediate.dense.weight")] = n(E.HIDDEN, E.D)
        sd[h("intermediate.dense.bias")] = n(E.HIDDEN, sd=0.02)
        sd[h("output.dense.weight")] = n(E.D, E.HIDDEN, sd=0.03)
        sd[h("output.dense.bias")] = n(E.D, sd=0.02)
        for ln in ("layernorm_before", "layernorm_after"):
            sd[h(f"{ln}.weight")] = 1.0 + n(E.D)
            sd[h(f"{ln}.bias")] = n(E.D, sd=0.02)
    return sd


def smooth_block(rng, h, w):
    """Random but spatially smooth u8 content."""
    base = rng.uniform(30, 220, (3, 1, 1))
    gy = rng.normal(0, 1.5, (3, 1, 1)) * np.arange(h).reshape(1, h, 1)
    gx = rng.normal(0, 1.5, (3, 1, 1)) * np.arange(w).reshape(1, 1, w)
    return np.clip(base + gy + gx + rng.normal(0, 6, (3, h, w)), 0, 255)


def make_clip(rng, frames, gop=0):
    H, W, P = E.INPUT_HEIGHT, E.INPUT_WIDTH, E.PATCH
    img = np.zeros((3, H, W))
    for r in range(E.GRID_H):
        for c in range(E.GRID_W):
            img[:, r*P:(r+1)*P, c*P:(c+1)*P] = smooth_block(rng, P, P)
    imgs, lines = [np.round(img)], []
    for mb in range(E.NUM_IMAGE_PATCHES):
        lines.append(f"MB 0 {mb} INTRA CBP 15 mv 0.00 0.00 pixels " + " ".join(["0"] * 256))

    obj_r, obj_c, oh, ow = 5, 3, 3, 4                       # 3x4-macroblock object moving right
    for k in range(1, frames):
        prev = imgs[-1]
        cur = prev.copy()
        cls = np.full((E.GRID_H, E.GRID_W), E.TOK_COPIED)
        mv = np.zeros((E.GRID_H, E.GRID_W, 2))
        c0 = obj_c + k                                       # object column this frame
        for r in range(obj_r, obj_r + oh):
            for c in range(c0 - 1, c0 + ow):                 # old trailing column .. new leading column
                if c == c0 - 1 or c == c0 + ow - 1:           # vacated / newly covered -> new content
                    cur[:, r*P:(r+1)*P, c*P:(c+1)*P] = smooth_block(rng, P, P)
                    cls[r, c] = E.TOK_ACTIVE
                else:                                         # interior: shifted copy, no residual
                    cur[:, r*P:(r+1)*P, c*P:(c+1)*P] = prev[:, r*P:(r+1)*P, (c-1)*P:c*P]
                    cls[r, c] = E.TOK_MOVED
                    mv[r, c] = (-16.0, 0.0)
        for _ in range(6):                                   # scattered coded blocks
            r, c = rng.integers(0, E.GRID_H), rng.integers(0, E.GRID_W)
            if cls[r, c] == E.TOK_COPIED:
                cur[:, r*P:(r+1)*P, c*P:(c+1)*P] = np.clip(cur[:, r*P:(r+1)*P, c*P:(c+1)*P] + rng.normal(0, 20, (3, P, P)), 0, 255)
                cls[r, c] = E.TOK_ACTIVE
        cur = np.round(cur)
        imgs.append(cur)
        written = (k % gop) * 2 if gop else k            # JM restarts the number every GOP
        if gop and k % gop == 0:                         # I-frame
            for mb in range(E.NUM_IMAGE_PATCHES):
                lines.append(f"MB {written} {mb} INTRA CBP 15 mv 0.00 0.00 pixels " + " ".join(["0"] * 256))
            continue
        for r in range(E.GRID_H):
            for c in range(E.GRID_W):
                mb = r * E.GRID_W + c
                if cls[r, c] == E.TOK_COPIED:
                    lines.append(f"MB {written} {mb} SKIP CBP 0 mv 0.00 0.00 resid " + " ".join(["0"] * 256))
                elif cls[r, c] == E.TOK_MOVED:
                    lines.append(f"MB {written} {mb} INTER CBP 0 mv {mv[r,c,0]:.2f} {mv[r,c,1]:.2f} resid " + " ".join(["0"] * 256))
                else:
                    lines.append(f"MB {written} {mb} INTER CBP 7 mv 0.00 0.00 resid " + " ".join(["3"] * 256))
    return imgs, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gop", type=int, default=0, help="insert an I-frame every N frames (0 = only frame 0)")
    ap.add_argument("--policy", default="B0", choices=list(E.POLICIES))
    ap.add_argument("--mv-source", default="prevgop", choices=list(E.MV_SOURCES))
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    for sub in ("frames", "golden", "out"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)

    sd = random_state_dict(rng)
    pos = rng.normal(0, 0.05, (E.NUM_TOKENS, E.D))
    stats = E.export_backbone(sd, pos, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], a.out)
    bad = E.check_weight_ranges(stats)
    if bad:
        raise SystemExit("weights out of fixed-point range:\n" + E.format_range_errors(bad))

    imgs, lines = make_clip(rng, a.frames, a.gop)
    with open(os.path.join(a.out, "mb_info.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    classes = E.parse_mb_info(os.path.join(a.out, "mb_info.txt"))
    assert len(classes) == a.frames

    with open(os.path.join(a.out, "policy.txt"), "w") as f:
        f.write(f"{a.policy} {a.mv_source}\n")
    gm = E.gop_motion(classes)

    W = E.load_backbone(a.out)
    cache = None
    for k, u8 in enumerate(imgs):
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
        cnt = np.bincount(classes[k]["cls"], minlength=4)
        n_act = E.NUM_TOKENS if tables is None else len(tables["active"])
        rel = np.sqrt(((gated - full) ** 2).mean()) / np.sqrt((full ** 2).mean())
        print(f"frame {k}: {'I' if (k == 0 or classes[k]['is_intra']) else 'P'} COPIED={cnt[1]:3d} MOVED={cnt[2]:3d} "
              f"ACTIVE={cnt[0]:3d}  computed {n_act}/{E.NUM_TOKENS}  max|x|={max(st['x']):.1f}  "
              f"gated-vs-full rel.RMS={rel:.4f}")


if __name__ == "__main__":
    main()
