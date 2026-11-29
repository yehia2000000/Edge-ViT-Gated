"""
tv_compare.py - compare the RTL outputs of run_rtl_sim.ps1 with the C outputs (the check
Vitis HLS cosim would do). Needs text test vectors (cosim_design -disable_binary_tv).

For every output port, the C file  cdatafile/c.ViT_compute.autotvout_<port>.dat
is compared with the RTL file     rtldatafile/rtl.ViT_compute.autotvout_<port>.dat,
transaction by transaction, word by word.

  python scripts\\tv_compare.py vitis_hls_project\\solution1\\sim\\tv

For every port with differences it also prints which 32-bit lanes of the words differ
(lane 0 = bits 31:0) and the first differing words, so padding lanes (a 3-head vector
stored in 4 lanes, 6 softmax values stored in 8) can be told apart from real errors.
"""
import glob
import os
import sys


def read_tv(path):
    """{transaction index: [words]} from a text test-vector file."""
    trans, cur, words = {}, None, []
    with open(path, errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("[[transaction]]"):
                cur, words = int(s.split()[1]), []
            elif s.startswith("[[/transaction]]"):
                trans[cur] = words
                cur = None
            elif cur is not None and not s.startswith("[["):
                words.append(s.lower())
    return trans


def lanes_of(word):
    """32-bit lanes of a hex word, lane 0 = least significant; X/Z digits kept as text."""
    h = word[2:] if word.startswith("0x") else word
    h = h.rjust((len(h) + 7) // 8 * 8, "0")
    return [h[len(h) - 8 * (i + 1): len(h) - 8 * i] for i in range(len(h) // 8)]


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    tv = sys.argv[1]
    cfiles = sorted(glob.glob(os.path.join(tv, "cdatafile", "c.*.autotvout_*.dat")))
    if not cfiles:
        raise SystemExit("no C output vectors (c.*.autotvout_*.dat) - were they written as text?")
    bad = 0
    for cf in cfiles:
        port = cf.split("autotvout_")[1][:-4]
        rf = os.path.join(tv, "rtldatafile", os.path.basename(cf).replace("c.", "rtl.", 1))
        if not os.path.exists(rf):
            print(f"{port:12s} MISSING RTL file {rf}")
            bad += 1
            continue
        c, r = read_tv(cf), read_tv(rf)
        lanes = {}                     # lane -> number of differing words with that lane
        examples = []
        for t in sorted(c):
            cw, rw = c[t], r.get(t)
            if rw is None:
                print(f"{port:12s} transaction {t}: missing in RTL output")
                bad += 1
                continue
            n = min(len(cw), len(rw))
            diff = [i for i in range(n) if cw[i] != rw[i]]
            for i in diff:
                for ln, (a, b) in enumerate(zip(lanes_of(cw[i]), lanes_of(rw[i]))):
                    if a != b:
                        key = f"{ln}{'(X)' if 'x' in b or 'z' in b else ''}"
                        lanes[key] = lanes.get(key, 0) + 1
                if len(examples) < 3:
                    examples.append((t, i, cw[i], rw[i]))
            status = "OK" if not diff and len(cw) == len(rw) else "MISMATCH"
            if status != "OK":
                bad += 1
            print(f"{port:12s} transaction {t}: {len(cw)} words, {len(diff)} differ"
                  + (f" (first at word {diff[0]})" if diff else "")
                  + ("" if len(cw) == len(rw) else f", length C {len(cw)} RTL {len(rw)}")
                  + f"  {status}")
        if lanes:
            print(f"{'':12s} differing 32-bit lanes (lane: words; (X) = RTL unknown): "
                  + ", ".join(f"{k}: {v}" for k, v in sorted(lanes.items())))
            for t, i, a, b in examples:
                print(f"{'':12s} transaction {t} word {i}\n{'':14s}C   {a}\n{'':14s}RTL {b}")
    print("\nRTL == C on every output word" if bad == 0 else f"\n{bad} mismatch(es)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
