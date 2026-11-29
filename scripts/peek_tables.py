"""
peek_tables.py - steps 1 and 2 on your own data: what parse_mb_info reads for one frame, and
the tables build_tables makes from it with policy A (what the ARM sends to the accelerator).

  python scripts\\peek_tables.py mb_info_foreman.txt 5
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edgevit_io as E

NAMES = {E.TOK_ACTIVE: "ACTIVE", E.TOK_COPIED: "COPIED", E.TOK_MOVED: "MOVED", E.TOK_MISSING: "MISSING"}

path, k = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5
frames = E.parse_mb_info(path)                       # step 1
f = frames[k]
print(f"frame {k}: {'I-frame' if f['is_intra'] else 'P-frame'}, GOP {f['gop']}, {len(frames)} frames in the file\n")

print("step 1 - parse_mb_info: what the decoder tells us about each macroblock (first 12 MBs)")
print(f"{'mb':>4s} {'row':>4s} {'col':>4s} {'type':>6s} {'cbp':>4s} {'mv (px)':>14s}  class")
for mb in range(12):
    r, c = divmod(mb, E.GRID_W)
    typ = "INTRA" if f["intra"][mb] else "inter"
    mv = f"({f['mv'][mb][0] + 0.0:g}, {f['mv'][mb][1] + 0.0:g})"
    print(f"{mb:4d} {r:4d} {c:4d} {typ:>6s} {f['cbp'][mb]:4d} {mv:>14s}  {NAMES[int(f['cls'][mb])]}")
cnt = {n: int((f["cls"] == v).sum()) for v, n in NAMES.items()}
print("all 396 MBs: " + ", ".join(f"{n} {c}" for n, c in cnt.items()))

print("\nstep 2 - build_tables, policy A (reuse only cbp == 0 and mv == 0)")
t = E.build_tables(frames, E.gop_motion(frames), k, "A")
if t is None:
    print("dense frame (frame 0 or I-frame): every token is computed, no tables")
    sys.exit()
act, tok = t["active"], t["tokens"]
n_patch = int(((act >= 1) & (act <= E.NUM_IMAGE_PATCHES)).sum())
print(f"active list: {len(act)} tokens = 1 (CLS) + {n_patch} patches + {E.NUM_DET_TOKENS} detection")
print(f"  first 8: {act[:8].tolist()}   last 3: {act[-3:].tolist()}")
print(f"reuse list: {len(tok)} tokens (take their value from the cache)")
for i in range(min(3, len(tok))):
    print(f"  token {tok[i]} (mb {tok[i] - 1}) <- cache of token {t['src'][i][0]}, weights {t['w'][i].tolist()}")
print(f"check: {len(act)} + {len(tok)} = {len(act) + len(tok)} (must be {E.NUM_TOKENS})")
