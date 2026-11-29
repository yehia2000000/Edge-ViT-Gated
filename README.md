# Edge-ViT-Gated

Code, data and results for the paper

> **Codec-Guided Multi-Level Gating for a Low-Power Vision Transformer Video Object
> Detection Accelerator on FPGA**
> Yehia Shahin et al., Ain Shams University (submitted).

Edge-ViT-Gated is an FPGA accelerator for the YOLOS-Tiny detector at CIF resolution
(352 x 288). It reads the macroblock metadata of the H.264 decoder and uses it at two levels:
it skips a whole P-frame when few macroblocks really changed, and in a computed frame it
reuses the tokens of the macroblocks that are exact copies of the previous frame. The kernel
is derived from Edge-MoE (Sarkar et al., ICCAD 2023) and is written in C++ for Vitis HLS
2022.2. It is routed on an XCZU9EG (ZCU102) at 275 MHz.

This README shows how to get every table and figure of the paper again, in three levels:

| Level | What you get | Needs | Time |
|---|---|---|---|
| [1](#level-1-tables-and-figures-from-the-saved-outputs) | Tables 7, 8, 9 and 11, Figures 4, 5 and 6, from the outputs we saved | Python | minutes |
| [2](#level-2-run-the-accuracy-experiments-again) | All accuracy numbers again, from the six bitstreams; Figures 1 and 2 | Python, PyTorch, the modified JM decoder | hours |
| [3](#level-3-hardware-c-simulation-synthesis-rtl-simulation-power) | Verification, resources, timing, power and cycles (Section 4, Tables 4 to 6) | Vitis HLS and Vivado 2022.2 | about a day |

A table at the end ([Where each result comes from](#where-each-result-comes-from)) maps every
table and figure of the paper to its command and its file.

---

## What is in this repository

```
include/  src/            HLS kernel (ViT_compute), derived from Edge-MoE
testbench/                C testbench in the role of the ARM host: reads mb_info.txt,
                          builds the gating tables, swaps the layer caches, checks the outputs
scripts/                  Python: weight export, gating policies, accuracy evaluation,
                          cycle / energy models, every figure of the paper
tools/hls_shim/           small hls_* headers, to build the testbench with g++ without Vitis
docs/                     edge-moe-to-vit-gated.patch: every change to the Edge-MoE kernel
jm/ldecod.exe             modified JM 19.0 decoder (Windows): also writes mb_info.txt
videos/                   the six H.264 bitstreams used in the paper (x264, baseline profile)
results/                  the raw outputs behind the tables and figures (what Level 1 reads)
reports/                  HLS, Vivado, RTL simulation and power reports of the paper's runs
vitis_hls.tcl             C simulation, C synthesis, RTL simulation setup (Vitis HLS)
vivado_impl.tcl           out-of-context synthesis and place & route (Vivado)
vivado_saif_power.tcl     power of the routed design with the RTL simulation activity
run_rtl_sim.ps1           RTL simulation with xsim, writes the SAIF file
run_videos.ps1, rerun_hall_coast.ps1   the scripts we used to encode, decode and evaluate
```

Not in the repository, because they are large and the steps below make them again: the
raw videos (`.y4m`, `.yuv`), the decoder outputs (`mb_info_*.txt`, about 70 MB each), the
exported weights (`data/`), and the HLS / Vivado projects, checkpoints and SAIF file.

## Requirements

- Python 3 with `numpy`, `scipy`, `matplotlib` (Level 1), and `torch` and `transformers`
  (Level 2). The YOLOS-Tiny weights (`hustvl/yolos-tiny`) are downloaded from Hugging Face
  the first time.
  ```
  pip install numpy scipy matplotlib torch transformers
  ```
- Level 2: the modified JM decoder in `jm/` (Windows). On another system, build JM 19.0
  with the change described in [The modified decoder](#the-modified-decoder).
- Level 3: Vitis HLS 2022.2 and Vivado 2022.2 (part `xczu9eg-ffvb1156-2-e`).

The commands below are for PowerShell on Windows, from the repository folder. The Python
commands are the same on Linux.

---

## Level 1: tables and figures from the saved outputs

The numbers of Sections 5 and 6 come from the outputs in `results/`.
`results_summary.py` holds the numbers copied from the outputs in `results/`, and the
figure scripts and the energy model take their numbers from it, so the tables and the
figures always agree.

```
python scripts/results_summary.py                         # Table 7 and the envelope of Figure 4
python scripts/energy_model.py                            # Table 9 (energy per P-frame)
python scripts/latency_model.py                           # cycle and MAC model (Section 4.4)
python scripts/plot_fig4.py fig4_ap_vs_saving.pdf         # Figure 4
python scripts/plot_fig5.py fig5_per_clip.pdf             # Figure 5
python scripts/plot_fig6.py results/probe_hall.txt fig6_probe.pdf   # Figure 6
```

What you should see:

- `results_summary.py`, one setting for all six videos (Table 7):

  | Setting | MACs saved | F1 | AP | Worst AP |
  |---|---|---|---|---|
  | token reuse A | 25.6 % | 0.955 | 0.972 | 0.912 |
  | codec skip R1 t.10 | 33.0 % | 0.963 | 0.962 | 0.912 |
  | two-level R1 t.10 +A | 43.5 % | 0.932 | 0.936 | 0.881 |
  | uniform (blind) 1 of 2 | 54.5 % | 0.902 | 0.842 | 0.638 |

- `energy_model.py`: full dense frame 635 ms and 2.06 J at 3.238 W; the row
  `codec skip R1 t.10 + A` saves **44.4 %** of the energy per P-frame (35.7 % with the
  static power always on). The second table, the ideal-memory model, is the cross-check of
  Section 5.5.
- `latency_model.py`: a dense frame is 3.83 GMAC.

Table 8 (Hall Monitor) is read from `results/hall_out.txt`, and the reuse depth of
Section 5.3 from `results/hall_rl_out.txt`.
Table 11 is printed in `results/probe_hall.txt` and `results/probe_foreman.txt` (part 2).
The numbers of Section 6.1 on a motion tolerance of 0.5 pixel are in
`results/<clip>_tol05.txt`, and those with a maximum age of 1 in `results/f_age1_*.txt`.

---

## Level 2: run the accuracy experiments again

### 1. Decode the six bitstreams

The modified decoder writes the decoded frames and, in the current folder, `mb_info.txt`:
for every macroblock its type, coded block pattern, motion vector and residual.

```
foreach ($c in "hall","coastguard","akiyo","news","container","foreman") {
    .\jm\ldecod.exe -i "videos\$c.264" -o "${c}_dec.yuv"
    Move-Item -Force mb_info.txt "mb_info_$c.txt"
}
```

All six bitstreams were made with x264 through ffmpeg, in the baseline profile, with a GOP
of 12 frames, crf 23, one reference frame and no B-frames:

```
ffmpeg -i hall_monitor_cif.y4m -c:v libx264 -profile:v baseline -bf 0 -g 12 -refs 1 -crf 23 hall.264
```

The original clips are the standard CIF test sequences from
<https://media.xiph.org/video/derf/>. You do not need to encode them again: another x264
version can give a slightly different bitstream, so use the files in `videos/` to get the
numbers of the paper. `python scripts/x264_info.py videos/hall.264` prints the x264
settings stored in a bitstream.

### 2. Figures 1 and 2

```
python scripts/plot_fig1.py fig1_mb_classes.pdf                     # Figure 1 (reads mb_info_<clip>.txt)
python scripts/plot_fig2.py mb_info_hall.txt fig2_gating.pdf        # Figure 2
```

`plot_fig2.py` runs the host-side gating (Algorithm 1) on the metadata and prints, among
others: `P-frames 55, skipped 10 (18.2 %), mean reused per computed P-frame 149.8 of 396`.
These are the same numbers the energy model uses for Hall Monitor.

### 3. Accuracy of every method on every video (Tables 7 and 8, Figures 4 and 5)

`policy_eval.py` runs the real YOLOS-Tiny (float) on the first 60 frames: the dense model,
token reuse (policies A, B0 to B3), codec-guided frame skipping for several R and tau,
uniform skipping, and the two-level design. The dense model is the reference (pseudo
ground truth). The gating tables are built by the same code that the hardware testbench
uses.

```
foreach ($c in "hall","coastguard","akiyo","news","container","foreman") {
    python scripts/policy_eval.py --yuv "${c}_dec.yuv" --mb-info "mb_info_$c.txt" --frames 60 `
        --max-age 3 --shift-mode vel --csv "$c.csv" > "${c}_out.txt"
}
# reuse depth on Hall Monitor (Section 5.3): reuse only in the first 4, 8 or 12 layers
python scripts/policy_eval.py --yuv hall_dec.yuv --mb-info mb_info_hall.txt --frames 60 `
    --max-age 3 --shift-mode vel --policies A --reuse-layers 4 8 12 --csv hall_rl.csv > hall_rl_out.txt
```

Compare each `<clip>_out.txt` with `results/<clip>_out.txt`. The first line of each output
prints the settings of the run (max-age, mv-tol, box shift), so two outputs can be checked
against each other.

### 4. Moved tokens (Section 6.1, Table 11, Figure 6)

```
python scripts/move_probe.py --yuv hall_dec.yuv --mb-info mb_info_hall.txt --frames 40 --tag hall > probe_hall.txt
python scripts/move_probe.py --yuv foreman_dec.yuv --mb-info mb_info_foreman.txt --frames 40 --tag foreman > probe_foreman.txt

# reuse of moved blocks with a motion tolerance of 0.5 pixel
foreach ($c in "hall","news","container","foreman") {
    python scripts/policy_eval.py --yuv "${c}_dec.yuv" --mb-info "mb_info_$c.txt" --frames 60 `
        --max-age 3 --shift-mode vel --mv-tol 0.5 --csv "${c}_tol05.csv" > "${c}_tol05.txt"
}
# the same on Foreman with a maximum age of 1
python scripts/policy_eval.py --yuv foreman_dec.yuv --mb-info mb_info_foreman.txt --frames 60 `
    --max-age 1 --shift-mode vel --mv-tol 0   --csv f_age1_tol0.csv  > f_age1_tol0.txt
python scripts/policy_eval.py --yuv foreman_dec.yuv --mb-info mb_info_foreman.txt --frames 60 `
    --max-age 1 --shift-mode vel --mv-tol 0.5 --csv f_age1_tol05.csv > f_age1_tol05.txt
```

---

## Level 3: hardware (C simulation, synthesis, RTL simulation, power)

The paths in the tcl scripts are relative to the repository folder, so run every command
from there. `vitis_hls.tcl` and `vivado_impl.tcl` explain all their options in their first
lines.

### 1. C simulation (Section 4.2)

Quick check with random weights and a synthetic clip (numpy only):

```
python scripts/make_synthetic.py data/synth --frames 6 --gop 3
vitis_hls -f vitis_hls.tcl -tclargs csim data/synth full 6
vitis_hls -f vitis_hls.tcl -tclargs csim data/synth gated 6
```

With the real YOLOS-Tiny weights and frames of Hall Monitor (export first; the script folds
the class token, the detection tokens and the image normalisation into the kernel weights
and rounds every tensor to its kernel type):

```
python scripts/export_yolos.py data/hall --yuv hall_dec.yuv --mb-info mb_info_hall.txt --frames 2 --policy A --check-torch
vitis_hls -f vitis_hls.tcl -tclargs csim data/hall full 2
vitis_hls -f vitis_hls.tcl -tclargs csim data/hall gated 2
```

The testbench prints the relative RMS error of the fixed-point kernel against the float
reference for every frame (Section 4.2: 0.113 % for the I-frame and 0.165 % for the gated
P-frame of our run). The testbench also builds with g++ for faster runs:
`make XILINX_HLS=<path to Vitis_HLS/2022.2>`, then `./vit_csim data/hall gated 2`.

### 2. C synthesis and place & route (Tables 3 and 4)

```
vitis_hls -f vitis_hls.tcl                                     # C synthesis (300 MHz target)
vivado -mode batch -source vivado_impl.tcl -tclargs 275MHz     # out of context, 275 MHz
```

Reports: `vitis_hls_project/solution1/syn/report/` and `vivado_impl/`
(`utilization.rpt`, `timing.rpt`, `power.rpt`). Our reports are in `reports/hls_csynth/`
and `reports/vivado_275MHz/`: timing met at 275 MHz (WNS +0.069 ns), 89,606 LUTs, 125,490
FFs, 457 BRAM tiles and 1,612 DSPs.

### 3. RTL simulation and bit-exact check (Section 4.2, Table 6)

The Vitis HLS 2022.2 cosim launcher crashes on this design after it has written the test
vectors, so `run_rtl_sim.ps1` runs xsim itself (its first lines explain why and how). Two
frames, each stopped after the patch embedding and encoder layer 0:

```
vitis_hls -f vitis_hls.tcl -tclargs cosim_setup data/hall gated 2 12
powershell -ExecutionPolicy Bypass -File run_rtl_sim.ps1 -Vivado <path to Vivado/2022.2> -ClockMHz 275
python scripts/tv_compare.py vitis_hls_project/solution1/sim/tv
```

`tv_compare.py` compares the RTL outputs with the C outputs word by word. In our run they
are equal in every output and cache word; the only differences are in padding lanes that
are never read. `run_rtl_sim.ps1 -NoSaif` runs the same simulation much faster, without the
switching activity. Our logs are in `reports/rtl_sim_*`.

### 4. Power with switching activity (Table 5)

```
vivado -mode batch -source vivado_saif_power.tcl
```

It needs `vivado_impl/post_route.dcp` (step 2) and the SAIF file of step 3, and writes
`vivado_impl/power_saif.rpt`: 3.238 W in total, 2.600 W dynamic and 0.639 W static in our
run. Check the line "Design Nets Matched" in its summary.

### 5. Cycle and energy models (Sections 4.4 and 5.5)

`latency_model.py` rebuilds the frame time from the trip count and the II of every
pipelined loop (Vitis HLS cannot report a total latency, because the loop bounds depend on
the number of computed tokens). `energy_model.py` combines the RTL frame times of step 3
with the SAIF power of step 4; its first lines explain the method and where each constant
comes from.

---

## Where each result comes from

| Paper | How to get it | File |
|---|---|---|
| Figure 1 | `plot_fig1.py` (Level 2) | `mb_info_<clip>.txt` |
| Figure 2 | `plot_fig2.py` (Level 2) | `mb_info_hall.txt` |
| Table 4 | `vivado_impl.tcl -tclargs 275MHz` (Level 3) | `reports/vivado_275MHz/` |
| Table 5 | `vivado_saif_power.tcl` (Level 3) | `reports/vivado_275MHz/power_saif.rpt` |
| Table 6 | `run_rtl_sim.ps1` and `latency_model.py` (Level 3) | `reports/rtl_sim_*` |
| Table 7, Figures 4 and 5 | `results_summary.py`, `plot_fig4.py`, `plot_fig5.py` (Level 1); `policy_eval.py` (Level 2) | `results/<clip>_out.txt` |
| Table 8 | read from the output (Level 1); `policy_eval.py` (Level 2) | `results/hall_out.txt`, `results/hall_rl_out.txt` |
| Table 9 | `energy_model.py` (Level 1) | constants in `scripts/energy_model.py` |
| Table 11, Figure 6 | `plot_fig6.py` (Level 1); `move_probe.py` (Level 2) | `results/probe_hall.txt`, `results/probe_foreman.txt` |
| Section 6.1, motion tolerance | `policy_eval.py --mv-tol 0.5` (Level 2) | `results/<clip>_tol05.txt`, `results/f_age1_*.txt` |

---

## The modified decoder

`jm/ldecod.exe` is the JM 19.0 reference decoder (<https://iphome.hhi.de/suehring/tml/>)
with one addition: after each macroblock is decoded, it appends one line to `mb_info.txt`
with the frame number, the macroblock number, intra or inter, the coded block pattern, the
motion vector and the residual. `scripts/edgevit_io.py` (`parse_mb_info`) reads this file;
its comments describe the format.

## Notes

- **Encoding.** The gating assumes P-frames that refer only to the previous frame: no
  B-frames and one reference frame (`-bf 0 -refs 1`). With more reference frames, a block
  with cbp = 0 and mv = 0 can be a copy of an older frame.
- **Reference.** Accuracy is measured against the dense model on the same frame (pseudo
  ground truth), not against human labels. F1 uses a score threshold of 0.5 and IoU 0.5; AP
  is COCO-style (IoU 0.5 to 0.95).
- **Power** is a Vivado estimate of the routed design with the switching activity of the
  RTL simulation, not a board measurement.
- **Edge-MoE.** The kernel is derived from Edge-MoE (<https://github.com/sharc-lab/Edge-MoE>);
  `docs/edge-moe-to-vit-gated.patch` lists every change.
