"""
latency_model.py - cycle and MAC model of ViT_compute, dense vs gated (whole-layer reuse).

csynth cannot report a top-level latency for this kernel (compute_linear's loop bounds
depend on runtime dims and on num_active), so this model rebuilds it from the loop
structure of the source. Every term is "trip count x II" of a pipelined loop:

  compute_linear      dataflow; the MAC loop dominates: rows * ceil(out/16) * ceil(in/16)
  load_linear_weights out * ceil(in/16) AXI words + ~75 pipeline depth
  q x k, attn x v     ceil((N+3)/4) * N * 24   (ATTN_MATMUL_PARALLEL = 4 queries/cycle)
  layernorm           ~25.76 cycles/token      (calibrated)
  add                 24 cycles/token + 213
  patch embedding     3 ch * 16 rows * ceil(W/32) * 24 blocks at II=3, per patch row

Calibration (--check): the same formulas at the stock Edge-MoE size (129 tokens) are
compared with the stock csynth report numbers.

  python3 scripts/latency_model.py --active 122 --clock-mhz 100
"""
import argparse
import math

D_BLOCKS = 24          # 192 / FEATURE_BLOCK_SIZE(8)
LIN = 16               # LINEAR_IN_SIZE = LINEAR_OUT_SIZE
P = 4                  # ATTN_MATMUL_PARALLEL
D, HID, L = 192, 768, 12


def lin_cycles(rows, out_dim, in_dim):
    return rows * math.ceil(out_dim / LIN) * math.ceil(in_dim / LIN) + 100


def wload(out_dim, in_dim):
    return out_dim * math.ceil(in_dim / LIN) + 75 + 20      # + bias load


def attn_mm(n_q, n_k):
    return math.ceil((n_q + P - 1) / P) * n_k * D_BLOCKS + 136


def norm(n):
    return 395 / 2 + n * 25.76


def add(n):
    return n * D_BLOCKS + 213


def patch_embed(width, height):
    rows = height // 16
    return rows * (3 * 16 * math.ceil(width / 32) * D_BLOCKS * 3 + 600)


def layer_cycles(n, active, reused=0):
    """One layer of the current kernel: `active` tokens run Q, attention, proj and FFN;
    K and V are computed for all n tokens; `reused` tokens are rebuilt from the previous
    frame's layer cache (4 AXI reads per output block, II=4); every layer is copied to the
    cache for the next frame."""
    return {
        "layernorm x2": 2 * norm(n),
        "Q,proj linears": 2 * lin_cycles(active, D, D),
        "K,V linears": 2 * lin_cycles(n, D, D),
        "weight loads": 4 * wload(D, D) + wload(HID, D) + wload(D, HID),
        "q x k^T": attn_mm(active, n),
        "attn x V": attn_mm(active, n),
        "residual adds": 2 * add(n),
        "FFN fc1+fc2": lin_cycles(active, HID, D) + lin_cycles(active, D, HID),
        "reuse + cache copy": reused * (4 * D_BLOCKS + 10) + n * D_BLOCKS + 40,
    }


def macs(n, active, n_img, reused=0):
    per_layer = 2 * n * D * D + 2 * active * D * D + 2 * active * n * D + 2 * active * D * HID + reused * 4 * D
    return n_img * 768 * D + L * per_layer


def frame(n, active, width, height, reused=0):
    parts = {k: v * L for k, v in layer_cycles(n, active, reused).items()}
    parts["patch embedding"] = patch_embed(width, height) + 100 * D_BLOCKS
    parts["load token tables"] = active + 4 * reused
    return parts


def frame_ffn_only(n, ffn_rows, width, height):
    """Previous kernel (Phase 1): only the FFN is gated, attention runs for all tokens."""
    parts = {k: v * L for k, v in layer_cycles(n, n).items() if k not in ("FFN fc1+fc2", "reuse + cache copy")}
    parts["FFN fc1+fc2"] = L * (lin_cycles(ffn_rows, HID, D) + lin_cycles(ffn_rows, D, HID))
    parts["patch embedding"] = patch_embed(width, height) + 100 * D_BLOCKS
    return parts


def macs_ffn_only(n, ffn_rows, n_img):
    return n_img * 768 * D + L * (4 * n * D * D + 2 * n * n * D + 2 * ffn_rows * D * HID)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=497, help="NUM_PATCHES (CLS + patches + det)")
    ap.add_argument("--active", type=int, nargs="*", default=[122, 200, 300, 400],
                    help="computed tokens per gated frame (CLS + det + recomputed patches)")
    ap.add_argument("--clock-mhz", type=float, default=100.0)
    ap.add_argument("--width", type=int, default=352)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--check", action="store_true", help="compare formulas with the stock csynth report")
    a = ap.parse_args()

    if a.check:
        n = 129
        print("calibration vs stock Edge-MoE csynth (129 tokens, 256x128):")
        for name, model, rpt in [("compute_q_matmul_k", attn_mm(n, n), 102304),
                                 ("compute_attn_matmul_v", attn_mm(n, n), 102251),
                                 ("compute_norm", norm(n) - 395 / 2, 3324),
                                 ("compute_add", add(n), 3309),
                                 ("compute_patch_embed", patch_embed(256, 128), 221627)]:
            print(f"  {name:22s} model {model:9.0f}   csynth {rpt:9d}   ({(model - rpt) / rpt * 100:+.1f}%)")
        print()

    n = a.tokens
    n_img = (a.width // 16) * (a.height // 16)
    dense = frame(n, n, a.width, a.height)
    td = sum(dense.values())
    ms = lambda c: c / a.clock_mhz / 1000.0
    print(f"dense frame ({n} tokens): {td/1e6:.2f} M cycles = {ms(td):.1f} ms @ {a.clock_mhz:.0f} MHz, "
          f"{macs(n, n, n_img)/1e9:.2f} GMAC")
    for k, v in sorted(dense.items(), key=lambda kv: -kv[1]):
        print(f"   {k:20s} {v/1e6:7.2f} M  {v/td*100:5.1f}%")
    print()
    print("current kernel: computed tokens run the whole layer, the rest are reused from the cache")
    print(" computed | cycles (M) | latency ms | speedup | GMAC  | MAC saved")
    for r in a.active:
        g = sum(frame(n, r, a.width, a.height, reused=n - r).values())
        m = macs(n, r, n_img, reused=n - r)
        print(f" {r:8d} | {g/1e6:10.2f} | {ms(g):10.1f} | {td/g:6.3f}x | {m/1e9:5.2f} | {(1 - m/macs(n, n, n_img))*100:5.1f}%")


if __name__ == "__main__":
    main()
