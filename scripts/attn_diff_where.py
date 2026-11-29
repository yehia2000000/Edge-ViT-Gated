"""
attn_diff_where.py - locate the RTL/C differences in the attention score buffer that are
NOT in padding lanes.

The scores (qxk_out_t attn[125][497][4] of heads_t = 3 heads stored in 4 x 32-bit lanes)
sit in bundle inout1 from word ATTN_WORD0 on, two heads_t per 256-bit word: lanes 0-3
hold the first, lanes 4-7 the second; lanes 3 and 7 are padding. For every word whose
lanes 0-2 or 4-6 differ, this prints the transaction, the query slot q, the key k and the
three head scores (C vs RTL, as ap_fixed<32,10>). A query slot q >= nq of that frame is
a padding slot of the last block of 4 queries, which nothing reads.

  python scripts\\attn_diff_where.py vitis_hls_project\\solution1\\sim\\tv 497 309
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tv_compare import read_tv, lanes_of

ATTN_WORD0 = 21432            # tmp1 (11,928 words) + images (9,504 words) come first
NUM_PATCHES, P, Q_BLOCKS = 497, 4, 125
FRAC = 22                     # fm_t = ap_fixed<32,10>


def fx(lane_hex):
    if any(ch in lane_hex for ch in "xz"):
        return "    X    "
    u = int(lane_hex, 16)
    s = u - (1 << 32) if u & 0x80000000 else u
    return f"{s / float(1 << FRAC):+.6f}"


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    tv, nqs = sys.argv[1], [int(a) for a in sys.argv[2:]]
    c = read_tv(os.path.join(tv, "cdatafile", "c.ViT_compute.autotvout_inout1.dat"))
    r = read_tv(os.path.join(tv, "rtldatafile", "rtl.ViT_compute.autotvout_inout1.dat"))
    n_words = Q_BLOCKS * NUM_PATCHES * P // 2
    counts, shown = {}, 0
    for t in sorted(c):
        nq = nqs[t] if t < len(nqs) else NUM_PATCHES
        cw, rw = c[t], r.get(t, [])
        for w in range(ATTN_WORD0, min(ATTN_WORD0 + n_words, len(cw), len(rw))):
            if cw[w] == rw[w]:
                continue
            a, b = lanes_of(cw[w]), lanes_of(rw[w])
            for half in (0, 1):
                lanes = range(4 * half, 4 * half + 3)
                if all(a[i] == b[i] for i in lanes):
                    continue
                h = 2 * (w - ATTN_WORD0) + half
                qb, k, off = h // (NUM_PATCHES * P), (h // P) % NUM_PATCHES, h % P
                q = qb * P + off
                pad = q >= nq
                tag = "padding slot (q >= nq)" if pad else "REAL query"
                counts[pad] = counts.get(pad, 0) + 1
                if shown < 40 or not pad:
                    print(f"transaction {t} (nq {nq}) word {w}: q {q}, k {k}  {tag}")
                    print("   C   " + "  ".join(fx(a[i]) for i in lanes))
                    print("   RTL " + "  ".join(fx(b[i]) for i in lanes))
                    shown += 1
    print(f"\nhead vectors that differ outside the padding lanes: "
          f"{counts.get(True, 0)} in padding query slots, {counts.get(False, 0)} in real queries")


if __name__ == "__main__":
    main()
