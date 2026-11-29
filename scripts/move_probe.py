"""
move_probe.py - when a patch MOVES, how close is its new token to the cached token it came from?
Measured layer by layer on the real YOLOS-Tiny (float), no gating: every frame is run dense, so
"truth" is the exact token and each strategy is a guess built from the previous frame's cache.

  python scripts/move_probe.py --yuv hall_cif.yuv --mb-info mb_info_hall.txt --frames 40 --tag hall
  python scripts/move_probe.py --yuv coastguard_cif.yuv --mb-info mb_info_coastguard.txt --frames 40 --tag coastguard

Strategies for a token t at grid (r, c) whose content came from (sr, sc) in the old frame:
  stay      old cache at t itself (ignore the motion; what policy A does for COPIED blocks)
  move      old cache bilinearly sampled at (sr, sc) (policy B0: "move the token")
  move+dx0  move + (x0_new[t] - x0_old sampled at (sr, sc)): adds the exact change of the patch
            embedding, i.e. the position-embedding difference (+ any content change), to every
            layer (policy_eval --resid-correct)
  stay+dx0  stay + (x0_new[t] - x0_old[t])
Levels: x0 = patch + position embedding, L1..L12 = output of each encoder layer.

Error = unexplained variance, in %:  sum |guess - truth|^2 / sum |truth - mean token|^2 over the
tokens of a group (mean token = average of the 396 patch tokens of the new frame at that level).
  0 %   = the guess is exact
  100 % = no better than guessing the average token (useless)

Part 1, controlled shifts of real frames (every token's content is known exactly):
  global dx,dy  whole frame moves by (dx, dy) px (camera pan); tokens whose source is in the frame
  local  dx,dy  only an 8x8-patch region moves (an object); tokens inside its new position
  dx = 16, 32 are whole-patch moves (the token's pixels are identical, only its position changed)
Part 2, the codec's own motion vectors on consecutive frames (frame k-1 -> k, P-frames only):
  COPIED (cbp 0, mv 0), MOVED (cbp 0, mv != 0) in bins of |mv| = max(|mvx|, |mvy|) in pixels,
  and ACTIVE (inter, cbp != 0) for reference. Source = (r + mvy/16, c + mvx/16) (H.264: current
  block = reference at block + mv).

Output: tables on screen (send them back) and --csv with every number.
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edgevit_io as E
from policy_eval import Runner

GW, GH, NP = E.GRID_W, E.GRID_H, E.NUM_IMAGE_PATCHES
NLEV = 13
LEVEL_NAMES = ["x0"] + [f"L{i}" for i in range(1, 13)]
SHOW = [0, 1, 2, 3, 4, 6, 8, 10, 12]
STRATS = ["stay", "move", "move+dx0", "stay+dx0"]
GLOBAL_SHIFTS = [(1, 0), (2, 0), (4, 0), (8, 0), (16, 0), (32, 0), (0, 16), (16, 16)]
LOCAL_SHIFTS = [(4, 0), (8, 0), (16, 0), (32, 0), (16, 16)]
LOCAL_BOX = (5, 13, 7, 15)          # patch rows 5..12, cols 7..14 (8 x 8 patches) move
MV_BINS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, np.inf]


def levels(R, u8):
    """Dense run -> [13, 497, 192]: patch embedding x0, then the output of every layer."""
    _, cache = R.run(R.pixels(u8), "layer")
    return np.stack([cache[-1].numpy()] + [c.numpy() for c in cache[:-1]]).astype(np.float64)


def tok(r, c):
    return 1 + r * GW + c


def sample(X, sr, sc):
    """X [..., 497, D] sampled on the patch grid at fractional (sr, sc), 4-tap bilinear with
    the same weights as edgevit_io.build_tables (source clamped to the grid)."""
    sr = np.clip(sr, 0.0, GH - 1.0)
    sc = np.clip(sc, 0.0, GW - 1.0)
    r0, c0 = np.floor(sr).astype(int), np.floor(sc).astype(int)
    r1, c1 = np.minimum(r0 + 1, GH - 1), np.minimum(c0 + 1, GW - 1)
    fr, fc = (sr - r0)[:, None], (sc - c0)[:, None]
    return ((1 - fr) * (1 - fc) * X[..., tok(r0, c0), :] + (1 - fr) * fc * X[..., tok(r0, c1), :]
            + fr * (1 - fc) * X[..., tok(r1, c0), :] + fr * fc * X[..., tok(r1, c1), :])


class Acc:
    """Per (group, strategy): squared error and squared spread per level, token count."""

    def __init__(self):
        self.err, self.spread, self.n, self.frames = {}, {}, {}, {}

    def add(self, group, Xold, Xnew, r, c, sr, sc):
        if len(r) == 0:
            return
        t = tok(r, c)
        truth = Xnew[:, t]                                            # [13, n, D]
        mu = Xnew[:, 1:NP + 1].mean(1, keepdims=True)                 # [13, 1, D]
        stay = Xold[:, t]
        move = sample(Xold, sr, sc)
        guesses = {"stay": stay, "move": move,
                   "move+dx0": move + (Xnew[0, t] - move[0])[None],
                   "stay+dx0": stay + (Xnew[0, t] - stay[0])[None]}
        spread = ((truth - mu) ** 2).sum((1, 2))
        for s, g in guesses.items():
            k = (group, s)
            self.err[k] = self.err.get(k, 0) + ((g - truth) ** 2).sum((1, 2))
            self.spread[k] = self.spread.get(k, 0) + spread
            self.n[k] = self.n.get(k, 0) + len(t)
        self.frames[group] = self.frames.get(group, 0) + 1

    def pct(self, group, s):
        k = (group, s)
        return 100.0 * self.err[k] / np.maximum(self.spread[k], 1e-30)

    def groups(self):
        seen = []
        for g, _ in self.err:
            if g not in seen:
                seen.append(g)
        return seen

    def report(self, title, per_frame_of=None):
        print(f"\n=== {title} ===  (unexplained variance %, 0 = exact, 100 = useless)")
        head = f"{'group':27s}{'strategy':10s}" + "".join(f"{LEVEL_NAMES[l]:>6s}" for l in SHOW) + f"{'L1-12':>7s}"
        print(head)
        for g in self.groups():
            n = self.n[(g, "stay")]
            frames = per_frame_of or self.frames[g]
            label = f"{g} ({n / max(frames, 1):.0f}/fr)"
            for i, s in enumerate(STRATS):
                p = self.pct(g, s)
                print(f"{(label if i == 0 else ''):27s}{s:10s}" + "".join(f"{p[l]:6.0f}" for l in SHOW)
                      + f"{p[1:].mean():7.0f}")

    def rows(self, tag, part):
        for g in self.groups():
            for s in STRATS:
                p = self.pct(g, s)
                for l in range(NLEV):
                    yield [tag, part, g, s, LEVEL_NAMES[l], f"{p[l]:.3f}", self.n[(g, s)], self.frames[g]]


def shift_global(u8, dx, dy):
    """Content moves by (dx, dy) px: new[y, x] = old[y - dy, x - dx]; edge pixels fill the band."""
    H, W = u8.shape[1:]
    ax, ay = abs(dx), abs(dy)
    p = np.pad(u8, ((0, 0), (ay, ay), (ax, ax)), mode="edge")
    return p[:, ay - dy:ay - dy + H, ax - dx:ax - dx + W]


def shift_local(u8, dx, dy):
    """Only the LOCAL_BOX region moves by (dx, dy) px (the uncovered part keeps the old pixels)."""
    r0, r1, c0, c1 = LOCAL_BOX
    y0, y1, x0, x1 = 16 * r0, 16 * r1, 16 * c0, 16 * c1
    out = u8.copy()
    out[:, y0 + dy:y1 + dy, x0 + dx:x1 + dx] = u8[:, y0:y1, x0:x1]
    return out


def grid():
    r, c = np.divmod(np.arange(NP), GW)
    return r, c


def part1(R, frames, idx, acc):
    r, c = grid()
    for k in idx:
        y, u, v = frames[k]
        u8 = E.yuv420_to_rgb_u8(y, u, v)
        Xold = levels(R, u8)
        for dx, dy in GLOBAL_SHIFTS:
            Xnew = levels(R, shift_global(u8, dx, dy))
            sr, sc = r - dy / 16.0, c - dx / 16.0
            ok = (sr >= 0) & (sr <= GH - 1) & (sc >= 0) & (sc <= GW - 1)
            acc.add(f"global {dx},{dy}", Xold, Xnew, r[ok], c[ok], sr[ok], sc[ok])
        for dx, dy in LOCAL_SHIFTS:
            Xnew = levels(R, shift_local(u8, dx, dy))
            rr0, rr1, cc0, cc1 = LOCAL_BOX
            y0, y1, x0, x1 = 16 * rr0 + dy, 16 * rr1 + dy, 16 * cc0 + dx, 16 * cc1 + dx
            ok = (16 * r >= y0) & (16 * r + 16 <= y1) & (16 * c >= x0) & (16 * c + 16 <= x1)
            sr, sc = r - dy / 16.0, c - dx / 16.0
            acc.add(f"local {dx},{dy}", Xold, Xnew, r[ok], c[ok], sr[ok], sc[ok])
        print(f"  part 1: frame {k} done", flush=True)


BIN_NAMES = [f"MOVED {lo:g}-{hi:g}px" if np.isfinite(hi) else f"MOVED >{lo:g}px"
             for lo, hi in zip([0.0] + MV_BINS[:-1], MV_BINS)]


def part2(R, frames, meta, start, acc, counts):
    r, c = grid()
    Xold = None
    for k in range(len(frames)):
        y, u, v = frames[k]
        Xnew = levels(R, E.yuv420_to_rgb_u8(y, u, v))
        f = meta[start + k]
        if Xold is not None and not f["is_intra"]:
            mvx, mvy = f["mv"][:, 0], f["mv"][:, 1]
            inter = f["seen"] & ~f["intra"]
            still = (mvx == 0) & (mvy == 0)
            cbp0 = f["cbp"] == 0
            sr, sc = r + mvy / 16.0, c + mvx / 16.0
            groups = {"COPIED": inter & cbp0 & still, "ACTIVE (cbp!=0)": inter & ~cbp0}
            mag = np.maximum(np.abs(mvx), np.abs(mvy))
            moved = inter & cbp0 & ~still
            b = np.searchsorted(MV_BINS, mag, side="left")          # |mv| <= MV_BINS[b]
            for i, name in enumerate(BIN_NAMES):
                if (moved & (b == i)).any():
                    groups[name] = moved & (b == i)
            for g, sel in groups.items():
                acc.add(g, Xold, Xnew, r[sel], c[sel], sr[sel], sc[sel])
                counts[g] = counts.get(g, 0) + int(sel.sum())
            counts["_frames"] = counts.get("_frames", 0) + 1
        Xold = Xnew
        if k % 10 == 9:
            print(f"  part 2: {k + 1}/{len(frames)} frames", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yuv", required=True)
    ap.add_argument("--mb-info", required=True)
    ap.add_argument("--frames", type=int, default=40, help="frames for part 2 (consecutive pairs)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--synth-frames", type=int, default=3, help="frames used for the controlled shifts")
    ap.add_argument("--skip-part1", action="store_true")
    ap.add_argument("--model", default="hustvl/yolos-tiny")
    ap.add_argument("--tag", default="")
    ap.add_argument("--csv", default=None, help="default: move_probe_<tag>.csv")
    a = ap.parse_args()
    tag = a.tag or os.path.splitext(os.path.basename(a.yuv))[0]
    out_csv = a.csv or f"move_probe_{tag}.csv"

    meta = E.parse_mb_info(a.mb_info)
    frames = list(E.read_yuv420_frames(a.yuv, a.start, a.frames))
    frames = frames[:max(0, len(meta) - a.start)]
    print(f"{tag}: {len(frames)} frames from {a.start}")
    R = Runner(a.model)

    rows = []
    if not a.skip_part1:
        acc1 = Acc()
        idx = np.linspace(0, len(frames) - 1, a.synth_frames).round().astype(int)
        part1(R, frames, sorted(set(idx.tolist())), acc1)
        acc1.report(f"PART 1  controlled shifts ({tag}, {len(set(idx.tolist()))} frames; tokens per frame in brackets)")
        rows += list(acc1.rows(tag, "shift"))

    acc2, counts = Acc(), {}
    part2(R, frames, meta, a.start, acc2, counts)
    nf = counts.get("_frames", 0)
    if nf:
        acc2.report(f"PART 2  codec motion vectors ({tag}, {nf} P-frame pairs; tokens per frame in brackets)", nf)
        rows += list(acc2.rows(tag, "codec"))
    else:
        print("part 2: no P-frame pairs")

    with open(out_csv, "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["video", "part", "group", "strategy", "level", "unexplained_pct", "tokens", "frames"])
        w.writerows(rows)
    print(f"\nwrote {out_csv}")


if __name__ == "__main__":
    main()
