"""
energy_model.py - energy per frame of ViT_compute at 275 MHz, two ways:

1. Measured (main result): frame time from the RTL simulation (run_rtl_sim.ps1, xsim, 275 MHz
   clock) and power from the routed design annotated with that simulation's switching
   activity (vivado_saif_power.tcl -> vivado_impl/power_saif.rpt, 3.238 W total, 0.639 W
   static, 32 % of nets matched, confidence High). The simulation ran a dense frame (497
   tokens) and a gated frame (309 tokens), each patch embedding + encoder layer 0; a full
   frame is the patch embedding plus 12 identical layers, the layer time linear in the number
   of computed tokens through those two points. The SAIF power is the average over both
   simulated frames and is applied to every frame.
2. Ideal-memory model (reference): the cycle model of latency_model.py (every loop at its
   scheduled II, AXI without stalls) and the vectorless per-module power of power.rpt,
   described below. In RTL the two attention products take ~4.5x their scheduled cycles
   (memory-bound), so this model underestimates the frame time ~3.6x.

Activity-weighted: each module group is charged its reported power only for the cycles it
runs (the modules of ViT_compute run one after another); device static power, the AXI
masters, the control interface and the top-level glue are charged for the whole busy time.
A skipped frame costs nothing here (the accelerator is idle and assumed clock-gated); the
column "static always on" adds the device static power over a fixed frame period equal to
the dense frame time instead. Vectorless power assumes default switching activity, so
the absolute values are first-order; SAIF from simulation would replace them.

  python3 scripts/energy_model.py
"""
import numpy as np
import latency_model as LM

F_MHZ = 275.0
N = 497                       # CLS + 396 patches + 100 detection tokens

# --- measured: RTL simulation + SAIF (Nov 21 2026) -------------------------------------
CLK_PS = 3636                                     # testbench clock period at 275 MHz
RTL_DENSE = (55405443000 - 122000) / CLK_PS       # cycles, transaction 0: 497 tokens
RTL_GATED = (91866716000 - 55405443000) / CLK_PS  # cycles, transaction 1: 309 tokens
RTL_GATED_TOKENS = 309
RTL_EMBED = 2.7e-3 * F_MHZ * 1e6                  # patch embedding, 0-2.7 ms in the probe run
P_SAIF, P_SAIF_STATIC = 3.238, 0.639              # W, power_saif.rpt
_L_DENSE, _L_GATED = RTL_DENSE - RTL_EMBED, RTL_GATED - RTL_EMBED   # one layer
_B = (_L_DENSE - _L_GATED) / (N - RTL_GATED_TOKENS)                 # cycles per computed token
_A = _L_DENSE - N * _B


def rtl_frame_time(rows):
    """Seconds for a full frame (patch embedding + 12 layers) with `rows` computed tokens."""
    return (RTL_EMBED + 12 * (_A + _B * rows)) / (F_MHZ * 1e6)


def rtl_frame_energy(rows):
    t = rtl_frame_time(rows)
    return P_SAIF * t, t

# Power by hierarchy (W), routed design at 275 MHz with the final weight types
# (vivado_impl/power.rpt of Nov 20 2026, section 3.1; total 6.260 W, dynamic 5.601 W)
P = {
    "linear":     1.423 + 0.214 + 0.233 + 0.023 + 0.024,   # compute_linear + weight/bias ping-pong
    "wload":      0.337 + 0.004 + 0.025,                    # load_linear_weights / bias
    "qk":         0.593,                                    # compute_q_matmul_k
    "av":         1.042,                                    # compute_attn_matmul_v
    "norm":       0.333 + 4 * 0.008,                        # compute_norm + norm parameters
    "add":        0.025,                                    # compute_add
    "embed":      0.248 + 0.048 + 0.007,                    # compute_patch_embed + its weights
    "reuse":      0.088 + 0.003,                            # apply_reuse + copy_patches
    "tables":     0.012 + 0.009 + 0.004 + 0.001 + 0.004,    # set_reuse_table, set_active_tokens, tables
}
P_STATIC = 0.659
# always on while busy: static, the five AXI masters, control, load_norms, one-time weight
# loader and top-level glue (5.601 W minus the sum of the listed children)
P_ALWAYS = P_STATIC + (0.159 + 0.160 + 0.149 + 0.130 + 0.074) + 0.023 + 0.026 + 0.060 + 0.088
PART2GROUP = {
    "layernorm x2": "norm", "Q,proj linears": "linear", "K,V linears": "linear",
    "weight loads": "wload", "q x k^T": "qk", "attn x V": "av", "residual adds": "add",
    "FFN fc1+fc2": "linear", "reuse + cache copy": "reuse", "patch embedding": "embed",
    "load token tables": "tables",
}


def frame_energy(rows):
    """(energy J, busy time s) of one computed frame with `rows` computed tokens."""
    parts = LM.frame(N, rows, 352, 288, reused=N - rows)
    t = sum(parts.values()) / (F_MHZ * 1e6)
    e = sum(P[PART2GROUP[k]] * c / (F_MHZ * 1e6) for k, c in parts.items()) + P_ALWAYS * t
    return e, t


E_DENSE, T_DENSE = frame_energy(N)

VIDEOS = ["Hall", "Coastguard", "Akiyo", "News", "Container", "Foreman"]
# per setting: (fraction of P-frames computed, tokens per computed frame) for each video
# (Hall Monitor and Coastguard: re-encoded with one reference frame, Nov 28 2026),
# and the mean AP over the six videos (results_summary.py)
SETTINGS = {
    "dense": ([(1, 497)] * 6, 1.000),
    "token reuse A": ([(1, 327), (1, 495), (1, 228), (1, 246), (1, 331), (1, 476)], 0.972),
    "codec skip R1 t.10": ([(.818, 497), (1, 497), (.109, 497), (.364, 497), (.782, 497), (.945, 497)], 0.962),
    "codec skip R1 t.10 + A": ([(.818, 347), (1, 495), (.109, 250), (.364, 281), (.782, 352), (.945, 481)], 0.936),
    "codec skip R2 t.05": ([(.818, 497), (1, 497), (.018, 497), (.491, 497), (.291, 497), (.909, 497)], 0.930),
    "codec skip R2 t.05 + A": ([(.818, 346), (1, 495), (.018, 270), (.491, 277), (.291, 383), (.909, 482)], 0.907),
    "blind skip 1 of 2": ([(.455, 497)] * 6, 0.842),
}


def table(title, energy, e_dense, t_dense, p_static):
    print(f"\n{title}")
    print(f"{'setting':24s}" + "".join(f"{v:>11s}" for v in VIDEOS) + f"{'mean':>9s}{'saved':>8s}"
          f"{'static on':>11s}{'mean AP':>9s}")
    for name, (rows, ap) in SETTINGS.items():
        es = [f * energy(r)[0] for f, r in rows]
        ts = [f * energy(r)[1] for f, r in rows]
        m = np.mean(es)
        m_on = np.mean([e + p_static * (t_dense - t) for e, t in zip(es, ts)])
        print(f"{name:24s}" + "".join(f"{e:11.3f}" for e in es) + f"{m:9.3f}{(1 - m/e_dense)*100:7.1f}%"
              f"{(1 - m_on/e_dense)*100:10.1f}%{ap:9.3f}")


def main():
    e_d, t_d = rtl_frame_energy(N)
    print("MEASURED (RTL simulation + SAIF power)")
    print(f"simulated: dense layer-0 frame {RTL_DENSE/1e6:.2f} M cycles, {RTL_GATED_TOKENS}-token "
          f"frame {RTL_GATED/1e6:.2f} M cycles ({RTL_DENSE/RTL_GATED:.2f}x)")
    print(f"full dense frame: {t_d*1e3:.0f} ms, {e_d:.2f} J at {P_SAIF} W")
    for r in (497, 426, 380, 330, 309, 273, 213, 122):
        e, t = rtl_frame_energy(r)
        print(f"  {r:4d} tokens: {t*1e3:6.0f} ms  {e:.3f} J  ({(1 - e/e_d)*100:5.1f}% less)")
    table("mean energy per P-frame (J), measured", rtl_frame_energy, e_d, t_d, P_SAIF_STATIC)

    print("\n\nIDEAL-MEMORY MODEL (cycle model + vectorless power), for reference")
    print(f"dense frame at {F_MHZ:.0f} MHz: {T_DENSE*1e3:.1f} ms, {E_DENSE:.3f} J busy energy "
          f"(average {E_DENSE/T_DENSE:.2f} W while busy; vectorless total 6.260 W)")
    print("\nbusy energy per computed frame vs tokens computed:")
    for r in (497, 426, 380, 330, 273, 213, 122):
        e, t = frame_energy(r)
        print(f"  {r:4d} tokens: {t*1e3:6.1f} ms  {e:.3f} J  ({(1 - e/E_DENSE)*100:5.1f}% less)")

    table("mean energy per P-frame (J), ideal-memory model", frame_energy, E_DENSE, T_DENSE, P_STATIC)


if __name__ == "__main__":
    main()
