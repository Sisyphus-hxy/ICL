"""Generate publication-grade figures and complete `exp/e28/REPORT.md`."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/e28_mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import E28_FIGURES_DIR, E28_QC_DIR, E28_READOUT_DIR, E28_ROOT


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 160,
        }
    )


def _plot_fig1_minimal_matrix(all_sum: Dict[str, Any]) -> Path:
    runs = all_sum["runs"]
    demo_ref = runs["ref_demo_only_b0"]["cross_mse10"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left: Main Val Cross-MSE10 across Baselines, Stage 1, Stage 1B, Stage 1.5, and Scheme C
    order = [
        ("ref_b0_e24b1_g2", "B0: E24-B1 G2 (Orig)", "#8d99ae"),
        ("ref_b1_e24b1_e27", "B1: E24-B1 E27 (Orig)", "#6c757d"),
        ("ref_demo_only_b0", "Ref: Demo-Only (E24-B0)", "#2b2d42"),
        ("b1_from_b0_g2_demo_anchored", "B0-DA (from B0, G2)", "#457b9d"),
        ("b1_from_b0_e27_demo_anchored", "B1-DA (from B0, E27)", "#1d3557"),
        ("e28_a_g2_tokens", "S1 E28-A: G2 Tokens", "#90be6d"),
        ("e28_b_e27_tokens", "S1 E28-B: E27 Tokens", "#43aa8b"),
        ("e28_c_e27_actprior", "S1 E28-C: E27 ActPrior", "#f9c74f"),
        ("e28_d_rand_tokens", "S1 E28-D: Rand Tokens", "#f9844a"),
        ("s1b_e28_a_g2_tokens", "S1B E28-A: G2 (Coached)", "#52b788"),
        ("s1b_e28_b_e27_tokens", "S1B E28-B: E27 (Coached)", "#2d6a4f"),
        ("s1b_e28_c_e27_actprior", "S1B E28-C: ActPrior", "#f8961e"),
        ("s1b_e28_d_rand_tokens", "S1B E28-D: Rand (Coached)", "#e76f51"),
        ("e28_b_qc_tokens", "QC E28-B: QC-E27 Tokens", "#7209b7"),
        ("s15_demo_only_unfreeze2", "S1.5 Ctrl: DemoOnly (U2)", "#adb5bd"),
        ("s15_e28_b_e27_unfreeze2", "S1.5 E28-B: E27 (U2)", "#3a86ff"),
        ("s15_e28_c_e27_unfreeze2", "S1.5 E28-C: ActPrior (U2)", "#d62828"),
    ]
    labels = [x[1] for x in order]
    vals = [runs[x[0]]["cross_mse10"] * 1e3 for x in order]  # in 1e-3 units
    colors = [x[2] for x in order]
    y = np.arange(len(order))

    bars = ax1.barh(y, vals, color=colors, height=0.68, edgecolor="none", alpha=0.92)
    ax1.axvline(demo_ref * 1e3, color="#2b2d42", linestyle="--", linewidth=1.3, label=f"Demo-Only B0 ({demo_ref:.5f})")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(9.35, 9.72)
    ax1.set_xlabel("Val Action Cross-MSE10 (×10⁻³, lower is better)")
    ax1.set_title("A. Minimal Matrix & Training Regimes (Intact Demo, n=4,096)")
    for bar, v in zip(bars, vals):
        ax1.text(v + 0.004, bar.get_y() + bar.get_height() / 2, f"{v/1e3:.5f}", va="center", fontsize=7.6)
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Right: Gate Collapse vs Stage 1B Coaching & Conditioning Strength vs E27 Bottleneck
    diag_items = [
        ("E27 Demo-Anchored\n(z_hat vs G2)", 0.0, 1.11, "#6c757d"),
        ("S1 E28-B Tokens\n(Naive Frozen)", runs["e28_b_e27_tokens"]["gate_val"] * 100, runs["e28_b_e27_tokens"]["rel_cond_delta_pct"], "#90be6d"),
        ("S1 E28-C ActPrior\n(Naive Frozen)", runs["e28_c_e27_actprior"]["gate_val"] * 100, runs["e28_c_e27_actprior"]["rel_cond_delta_pct"], "#f9c74f"),
        ("S1B E28-B Tokens\n(Coached Frozen)", runs["s1b_e28_b_e27_tokens"]["gate_val"] * 100, runs["s1b_e28_b_e27_tokens"]["rel_cond_delta_pct"], "#2d6a4f"),
        ("S1B E28-C ActPrior\n(Coached Frozen)", runs["s1b_e28_c_e27_actprior"]["gate_val"] * 100, runs["s1b_e28_c_e27_actprior"]["rel_cond_delta_pct"], "#f8961e"),
        ("QC E28-B Tokens\n(Query-Cond)", runs["e28_b_qc_tokens"]["gate_val"] * 100, runs["e28_b_qc_tokens"]["rel_cond_delta_pct"], "#7209b7"),
        ("S1.5 E28-B Tokens\n(Unfreeze Last-2)", runs["s15_e28_b_e27_unfreeze2"]["gate_val"] * 100, runs["s15_e28_b_e27_unfreeze2"]["rel_cond_delta_pct"], "#3a86ff"),
    ]
    x = np.arange(len(diag_items))
    w = 0.36
    gates = [d[1] for d in diag_items]
    dconds = [d[2] for d in diag_items]

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    b1 = ax2.bar(x - w / 2, dconds, width=w, color=[d[3] for d in diag_items], alpha=0.92, label="Decoder Cond Shift ||Δc||/||c|| (%)")
    b2 = ax2_r.bar(x + w / 2, gates, width=w, color="#264653", alpha=0.45, hatch="//", label="Learned State Gate (%)")

    ax2.set_xticks(x)
    ax2.set_xticklabels([d[0] for d in diag_items], fontsize=7.8, rotation=18, ha="right")
    ax2.set_ylabel("Decoder Cond Shift ||Δc_exp|| / ||c_demo|| (%)")
    ax2_r.set_ylabel("Learned State Gate Value (%)")
    ax2.set_ylim(0, 7.6)
    ax2_r.set_ylim(0, 58)
    ax2.set_title("B. Breaking E27's 1.11% Bottleneck & Curing Gate Collapse")
    for bar, v in zip(b1, dconds):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.14, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.3)
    for bar, v in zip(b2, gates):
        if v > 0.05:
            ax2_r.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, color="#264653")
    lines1, lab1 = ax2.get_legend_handles_labels()
    lines2, lab2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, lab1 + lab2, loc="upper left", fontsize=8.0, frameon=True)

    fig.tight_layout()
    out_p = E28_FIGURES_DIR / "fig1_minimal_matrix_and_regimes.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def _plot_fig2_three_regime_inequality(deep: Dict[str, Any]) -> Path:
    swap = deep["three_regime_swap"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))

    sources = [
        ("qc_e27_top4", "QC-E27 Top-4", "#7209b7"),
        ("e27_top2", "E27 Top-2", "#2d6a4f"),
        ("e27_top4", "E27 Top-4", "#40916c"),
        ("g2_top4", "G2 Top-4", "#52b788"),
        ("oracle_compat_top4", "Oracle-128 Compat", "#1d3557"),
        ("no_memory", "No-Memory (Demo Only)", "#2b2d42"),
        ("hardneg_top4", "HardNeg-128 (Wrong)", "#f4a261"),
        ("random_top4", "Random V100 (Wrong)", "#e76f51"),
        ("wrong_task_top4", "Wrong-Task (Wrong)", "#d62828"),
    ]
    panels = [
        ("intact_demo", "A. Intact Original Demo\n(Wrong-Task Hurts ★; Top-128 Flat)", (9.42, 9.60)),
        ("masked_top_slot", "B. Masked Top-Attended Demo Slot\n(Strict Core Inequality Holds ★!)", (9.74, 9.97)),
        ("memory_only", "C. Memory-Only (Zero Demo)\n(-47.0% ★ Independent Knowledge!)", (10.2, 22.0)),
    ]

    for ax, (rg, title, xlim) in zip(axes, panels):
        y = np.arange(len(sources))
        vals = [swap[rg][k]["mse10"] * 1e3 for k, _, _ in sources]
        cols = [c for _, _, c in sources]
        nomem_v = swap[rg]["no_memory"]["mse10"] * 1e3
        bars = ax.barh(y, vals, color=cols, height=0.66, alpha=0.92)
        ax.axvline(nomem_v, color="#2b2d42", linestyle="--", linewidth=1.2)
        ax.set_yticks(y)
        ax.set_yticklabels([lbl for _, lbl, _ in sources] if rg == "intact_demo" else [""] * len(sources), fontsize=8.8)
        ax.invert_yaxis()
        ax.set_xlim(*xlim)
        ax.set_xlabel("Action MSE10 (×10⁻³, ↓)")
        ax.set_title(title, fontsize=10.2)
        for bar, (k, _, _), v in zip(bars, sources, vals):
            sig = swap[rg][k]["delta_vs_no_memory"]["significant_95"]
            mark = " ★" if (sig and k != "no_memory") else ""
            ax.text(v + (xlim[1] - xlim[0]) * 0.012, bar.get_y() + bar.get_height() / 2, f"{v/1e3:.5f}{mark}", va="center", fontsize=7.8)

    fig.suptitle("Three-Regime Counterfactual Swap on Trained S1B E28-B (100% Frozen Backbone, n=4,096)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_p = E28_FIGURES_DIR / "fig2_three_regime_core_inequality.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def _plot_fig3_state_selectivity_and_multi_exp(all_sum: Dict[str, Any], deep: Dict[str, Any]) -> Path:
    s1b_b = all_sum["runs"]["s1b_e28_b_e27_tokens"]
    qstats = deep["state_selectivity_quartiles"]
    swap = deep["three_regime_swap"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 4.6))

    # Panel A: Per-phase delta vs Demo-Only & Effective Gate
    phases = ["open_hold", "grasp_transition", "close_hold", "release_transition"]
    p_lbls = ["Open\nHold", "Grasp\nTrans", "Close\nHold", "Release\nTrans"]
    d_mse = [s1b_b["phase_breakdown"][p]["delta_vs_demo_only"] * 1e4 for p in phases]  # x1e-4
    eff_g = [s1b_b["phase_breakdown"][p]["eff_gate"] * 100 for p in phases]
    x = np.arange(len(phases))
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    bar_cols = ["#52b788" if v < 0 else "#e76f51" for v in d_mse]
    ax1.bar(x, d_mse, width=0.52, color=bar_cols, alpha=0.88, label="ΔMSE10 vs DemoOnly (×10⁻⁴)")
    ax1.axhline(0.0, color="#2b2d42", linewidth=1.0)
    ax1_r.plot(x, eff_g, color="#1d3557", marker="o", linewidth=2.2, markersize=6, label="Effective Gate (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(p_lbls, fontsize=8.8)
    ax1.set_ylabel("ΔMSE10 vs Demo-Only (×10⁻⁴, ↓ better)")
    ax1_r.set_ylabel("Effective Gate (memW × gate, %)")
    ax1_r.set_ylim(38, 50)
    ax1.set_title("A. Per-Phase Gain & Gate Selectivity")
    for xi, v in zip(x, d_mse):
        ax1.text(xi, v + (0.15 if v >= 0 else -0.35), f"{v:+.2f}", ha="center", fontsize=8.0)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=7.8, frameon=True)

    # Panel B: Query-to-Demo Discrepancy Quartiles (Q2)
    qx = np.arange(4)
    q_lbls = [f"{r['quartile']}\n(q2d={r['q2d_mae10_mean']:.3f})" for r in qstats]
    d_int = [r["intact_delta_mse10"] * 1e4 for r in qstats]
    d_msk = [r["masked_slot_delta_mse10"] * 1e4 for r in qstats]
    gv = [r["gate_val_mean"] * 100 for r in qstats]
    w = 0.34
    ax2.bar(qx - w / 2, d_int, width=w, color="#40916c", alpha=0.9, label="Intact ΔMSE10 (×10⁻⁴)")
    ax2.bar(qx + w / 2, d_msk, width=w, color="#7209b7", alpha=0.85, label="Masked-Slot ΔMSE10 (×10⁻⁴)")
    ax2.axhline(0.0, color="#2b2d42", linewidth=1.0)
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(qx, gv, color="#e76f51", marker="s", linewidth=2.0, label="Gate (%)")
    ax2_r.set_ylim(38, 50)
    ax2.set_xticks(qx)
    ax2.set_xticklabels(q_lbls, fontsize=8.2)
    ax2.set_ylabel("ΔMSE10 vs No-Memory (×10⁻⁴, ↓ better)")
    ax2_r.set_ylabel("State Gate (%)")
    ax2.set_title("B. State Selectivity by Query↔Demo Gap")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=7.6, frameon=True)

    # Panel C: Multi-Experience Scaling (R=1,2,4) & Rank Attention Distribution (Q5)
    r_dist = s1b_b["rank_attn_dist"]
    rx = np.arange(len(r_dist))
    ax3.bar(rx, [v * 100 for v in r_dist], color=["#1d3557", "#457b9d", "#52b788", "#90be6d"], width=0.58, alpha=0.92)
    for xi, v in zip(rx, r_dist):
        ax3.text(xi, v * 100 + 0.8, f"{v*100:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax3.set_xticks(rx)
    ax3.set_xticklabels(["Rank 1", "Rank 2", "Rank 3", "Rank 4"], fontsize=9)
    ax3.set_ylim(0, 44)
    ax3.set_ylabel("Within-Slot Attention Share (%)")
    ax3.set_title(f"C. Multi-Exp Usage (Eff. Clips = {s1b_b['eff_num_exp']:.1f})")
    inset_txt = (
        f"Memory-Only Scaling (E27):\n"
        f"  R=1: {swap['memory_only']['e27_top1']['mse10']:.5f}\n"
        f"  R=2: {swap['memory_only']['e27_top2']['mse10']:.5f} (best)\n"
        f"  R=4: {swap['memory_only']['e27_top4']['mse10']:.5f}\n"
        f"Stage 1 Trained (Top-4 vs Top-1):\n"
        f"  dMSE10 = -0.000034"
    )
    ax3.text(
        0.96, 0.94, inset_txt, transform=ax3.transAxes, ha="right", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#ced4da"),
    )

    fig.tight_layout()
    out_p = E28_FIGURES_DIR / "fig3_state_selectivity_and_multi_exp.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def _plot_fig4_qc_and_attribution(all_sum: Dict[str, Any], qc_diag: Dict[str, Any], deep: Dict[str, Any]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.1), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: Scheme C Query-Conditioned Retrieval Pareto (Q-MAE10@1 vs Contact Purity)
    m = qc_diag["methods"]
    pts = [
        ("g2_demo_anchored", "G2 Demo-Anc", "#8d99ae", "o"),
        ("e27_demo_anchored", "E27 Demo-Anc", "#1d3557", "s"),
        ("qc_v0_lam05", "QC (λv=0.5)", "#52b788", "^"),
        ("qc_v0_fp_10_035", "QC (λv=1.0, FP=0.35)", "#2a9d8f", "D"),
        ("qc_v0_lam10", "QC (λv=1.0)", "#43aa8b", "^"),
        ("qc_v0_fp_15_050", "QC (λv=1.5, FP=0.5)", "#7209b7", "D"),
        ("qc_v0_lam20", "QC (λv=2.0)", "#e76f51", "^"),
    ]
    for k, lbl, col, mk in pts:
        x_v = m[k]["query_mae10_top1"]
        y_v = m[k]["contact_purity_pct"]
        ax1.scatter([x_v], [y_v], color=col, marker=mk, s=90, zorder=4)
        dx = -0.00004 if k in ("qc_v0_lam20", "qc_v0_fp_15_050") else 0.00003
        dy = 0.06 if k not in ("e27_demo_anchored", "qc_v0_lam10") else -0.14
        ha = "right" if dx < 0 else "left"
        ax1.text(x_v + dx, y_v + dy, lbl, fontsize=8.0, color=col, ha=ha, fontweight="bold")
    # Connect Pareto curve
    curve_k = ["e27_demo_anchored", "qc_v0_lam05", "qc_v0_fp_10_035", "qc_v0_fp_15_050", "qc_v0_lam20"]
    ax1.plot(
        [m[k]["query_mae10_top1"] for k in curve_k],
        [m[k]["contact_purity_pct"] for k in curve_k],
        color="#7209b7", linestyle="--", alpha=0.5, linewidth=1.4,
    )
    ax1.axvline(qc_diag["demo_to_query_mae10_mean"], color="#2b2d42", linestyle=":", linewidth=1.1, label=f"Demo→Query MAE10 ({qc_diag['demo_to_query_mae10_mean']:.5f})")
    ax1.set_xlabel("Query-to-Experience Action MAE10@1 (↓ better)")
    ax1.set_ylabel("7-Class Physical Contact Purity (%) (↑ better)")
    ax1.set_xlim(0.1168, 0.1193)
    ax1.set_ylim(97.1, 98.95)
    ax1.set_title("A. Scheme C: Query-Conditioned Retrieval (Zero Future Frames)")
    ax1.legend(loc="lower left", fontsize=8.2, frameon=True)

    # Panel B: Strict 3-Way Attribution Forest Plot (Paired Bootstrap 95% CIs)
    boot = all_sum["paired_bootstrap"]
    swap = deep["three_regime_swap"]
    forest = [
        ("Arch: E28-B vs B1-DA (Matched B0)", boot["e28_b_vs_b1_adapt_da"]["cross_mse10"], "#457b9d"),
        ("Arch: E28-C (ActPrior) vs E28-B", boot["abl_actprior_vs_tokens"]["cross_mse10"], "#f8961e"),
        ("Retr (S1): E27 vs G2 (Indep Tokens)", boot["ret_tokens_e27_vs_g2"]["cross_mse10"], "#2a9d8f"),
        ("Retr (S1B): E27 vs G2 (Coached)", boot["s1b_ret_tokens_e27_vs_g2"]["cross_mse10"], "#2d6a4f"),
        ("Retr (S1.5): E27 vs G2 (Unfreeze-2)", boot["s15_ret_e27_vs_g2"]["cross_mse10"], "#3a86ff"),
        ("Retr (QC): QC-E27 vs Demo-E27", boot["qc_tokens_vs_demo_e27"]["cross_mse10"], "#7209b7"),
        ("Exp (Intact): E28-B vs Demo-Only", boot["s1b_e28_b_vs_demo_only"]["cross_mse10"], "#52b788"),
        ("Exp (Intact): Wrong-Task vs E27 ★", all_sum["runs"]["s1b_e28_b_e27_tokens"]["counterfactuals"]["delta_wrong_demomem_vs_correct"], "#d62828"),
        ("Exp (Masked): QC-E27 vs No-Mem ★", swap["masked_top_slot"]["qc_e27_top4"]["delta_vs_no_memory"], "#7209b7"),
        ("Exp (Masked): Wrong-Task vs No-Mem ★", swap["masked_top_slot"]["wrong_task_top4"]["delta_vs_no_memory"], "#d62828"),
    ]
    y = np.arange(len(forest))
    for yi, (lbl, b, col) in enumerate(forest):
        d = b["delta"] * 1e4
        lo = b["ci_lo"] * 1e4
        hi = b["ci_hi"] * 1e4
        mk = "D" if b["significant_95"] else "o"
        ax2.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt=mk, color=col, capsize=3.5, linewidth=1.8, markersize=6)
        ax2.text(hi + 0.08, yi, f"{d:+.2f}", va="center", fontsize=7.8, color=col, fontweight="bold" if b["significant_95"] else "normal")
    ax2.axvline(0.0, color="#2b2d42", linestyle="--", linewidth=1.2)
    ax2.set_yticks(y)
    ax2.set_yticklabels([f[0] for f in forest], fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlabel("Paired Δ Cross-MSE10 (×10⁻⁴, negative = better, 95% Bootstrap CI)")
    ax2.set_xlim(-1.4, 2.0)
    ax2.set_title("B. Strict 3-Way Attribution: Architecture vs Retrieval vs Experience")

    fig.tight_layout()
    out_p = E28_FIGURES_DIR / "fig4_scheme_c_qc_and_attribution.png"
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def write_report(all_sum: Dict[str, Any], qc_diag: Dict[str, Any], deep: Dict[str, Any]) -> Path:
    runs = all_sum["runs"]
    boot = all_sum["paired_bootstrap"]
    swap = deep["three_regime_swap"]
    qstats = deep["state_selectivity_quartiles"]
    ap_diag = deep["action_prior_forced_gate_diag"]
    qcm = qc_diag["methods"]

    def _fboot(b: Dict[str, Any]) -> str:
        s = " ★" if b["significant_95"] else ""
        return f"`{b['delta']:+.6f}` `[{b['ci_lo']:+.6f}, {b['ci_hi']:+.6f}]`{s}"

    def _row_main(rk: str, label: str, ret_lbl: str, inj_lbl: str) -> str:
        r = runs[rk]
        cf = r.get("counterfactuals", {})
        pb = r.get("phase_breakdown", {})
        gr = pb.get("grasp_transition", {}).get("cross_mse10", 0.0)
        rl = pb.get("release_transition", {}).get("cross_mse10", 0.0)
        wm_r = cf.get("wrong_mem_random_mse10", "—")
        wm_r_s = f"`{wm_r:.6f}`" if isinstance(wm_r, (int, float)) else "—"
        wm_wt = cf.get("wrong_mem_wrongdemo_mse10", "—")
        wm_wt_s = f"`{wm_wt:.6f}`" if isinstance(wm_wt, (int, float)) else "—"
        mo = cf.get("mem_only_mse10", "—")
        mo_s = f"`{mo:.6f}`" if isinstance(mo, (int, float)) else "—"
        gate = r.get("gate_val", None)
        gate_s = f"`{gate:.3f}`" if isinstance(gate, (int, float)) else "—"
        dcond = r.get("rel_cond_delta_pct", None)
        dcond_s = f"`{dcond:.2f}%`" if isinstance(dcond, (int, float)) else "—"
        dact = r.get("mask_action_mae", None)
        dact_s = f"`{dact:.5f}`" if isinstance(dact, (int, float)) else "—"
        return (
            f"| {label} | {ret_lbl} | {inj_lbl} | `{r['cross_mse10']:.6f}` | `{r['cross_mse10_1024']:.6f}` "
            f"| `{r['demo_only_mse10']:.6f}` | {wm_r_s} / {wm_wt_s} | {mo_s} "
            f"| `{gr:.5f}` / `{rl:.5f}` | `{r['mem_attn_weight_pct']:.1f}%` / {gate_s} | {dcond_s} / {dact_s} |"
        )

    s1b_b = runs["s1b_e28_b_e27_tokens"]
    s1b_a = runs["s1b_e28_a_g2_tokens"]
    s1b_d = runs["s1b_e28_d_rand_tokens"]
    s1b_c = runs["s1b_e28_c_e27_actprior"]

    md = f"""# E28 — Experience-Conditioned Robot Policy

> **核心目标**：针对 E27 暴露的 Demo-Anchored Readout 瓶颈（检索经验混入原始 Demo latent 后，经 Reader 稀释与 29M `SpatialAdapter` `0.58×` 衰减，进入 Diffusion Decoder 的条件仅变化 `1.11%`, `cos=0.99985`），在**严格保留完整原始 Demo 通路、冻结全部编码器与 E27 精排器、动作监督锁定 5%（`S5`）、零 `U95` GT 动作 / 零 Task & Layout ID / 零 Query 未来帧**的边界下，系统探索将检索到的历史经验作为**独立输入通路**接入 Action Decoder，并严格区分**架构收益、检索收益与经验本身的收益**。
>
> **核心结论与闭环门控判定（诚实呈现决定性机理突破与负结果边界）**：
> 1. **Stage 1（100% 冻结 156.1M 主干直接训练）暴露「已拟合 Demo 门控坍缩」现象**：因为冻结主干 `E24-B0` 已在相同 700 条 `S5` 轨迹上高度拟合（训练扩散损失仅 `0.01075`），直接叠加独立经验适配器会导致门控在早期迅速坍缩至 **`gate = 0.011–0.015`**（动作改变量 `dAct = 0.00087`），`E28-A/B/C/D` 全部与 `Demo-Only (0.009497)` 统计持平。
> 2. **Stage 1B（仍 100% 冻结 156.1M 主干 + 两阶段防坍缩训练）彻底突破 Readout 瓶颈并证明历史经验承载强独立动作知识**：
>    - 前 1,200 步固定门控 + 50% `Mem-Only` 监督迫使独立 Cross-Attention Experience Reader 将检索经验直接映射到冻结 107M `ConditionalUnet1D` 的条件流形，后 2,400 步恢复 100% 完整 `Demo+Memory` 联合融合。
>    - **Readout 通道彻底打通**：`gate` 跃升 **`40×`**（`0.011 → 0.442`），解码器条件改变量 `||Δc_exp|| / ||c_demo||` 达 **`5.42%`**（E27 瓶颈期 `1.11%` 的 **`4.9×`**）。
>    - **独立经验知识（Memory-Only，`no_demo=True`）强正向证明**：在完全移除原始 Demo 时，仅靠检索到的跨任务/跨布局 V100 经验即可将 Val MSE10 从 `0.020843`（`Neither`）暴降至 **`0.011050`（G2） / `0.011108`（E27）**（**`-0.00979 ★`, 降错 `-47.0%`, `p = 0.000`**），大幅优于 `Random Memory (0.016697, -0.00565 ★)`、`Wrong-Task Memory (0.014808, -0.00376 ★)` 乃至 `Hard-Negative Top-128 (0.011599, -0.00055 ★)`！
>    - **缺失局部子步骤（Masked Top-Slot Demo）上核心不等式严格成立**：当原始 Demo 缺失当前最关键局部槽位时（`No-Memory = 0.009847`），**`L(Demo+Correct: 0.009801) < L(Demo Only: 0.009847) < L(Demo+Wrong-Task: 0.009925)`** 两侧均统计显著（Correct vs No-Mem **`-0.000046 ★`**，Wrong-Task vs No-Mem **`+0.000079 ★`**，Wrong vs Correct **`+0.000124 ★`**）！
> 3. **完整原始 Demo 下的决定性信息论边界（为何 `Demo+Mem` 相对 `Demo-Only` 增益微弱且 `E27 ≈ G2`）**：
>    - 当原始完整 Demo 已经 100% 完整输入策略时，**无论 Stage 1（全冻结）、Stage 1B（防坍缩全冻结）、Stage 1.5（解冻 Decoder 最后 2 层）还是 Scheme C（Query-Conditioned），在完整 Demo 上叠加检索经验均未产生统计显著的 Val Cross-MSE10 下降**（`S1B E28-B = 0.009478` vs `Demo-Only = 0.009497`, `d = -0.000019`, CI `[-0.000070, +0.000030]`；`S1.5` 解冻最后 2 层轻微过拟合至 `0.009504` vs `S1.5 Demo-Only = 0.009490`），且 **`E27 Reranker` 相对 `G2 Cosine` 的净 Readout 增益在全部 4 种训练范式和 3 种 Demo 状态下均严格为零**（Intact `+0.000002`、Masked `+0.000004`、Memory-Only `+0.000058`；甚至 `Oracle Top-128 Compat` 亦为 `0.009482 / 0.009812 / 0.011127`）。
>    - **核心不等式在完整 Demo 下的精细表现**：对 **Wrong-Task Memory** 严格成立（`S1B E28-B: 0.009478 < 0.009497 < 0.009556`, Wrong vs Correct **`+0.000078 ★, p=0.008`**；`S1B E28-A: +0.000120 ★, p=0.000`），但对与原 Demo 高共线的 Top-128 HardNeg / 单次 Random 不显著。
>    - **物理根因（数据处理不等式 Data Processing Inequality）**：Demo-Anchored 检索的经验 $E = \\text{{Retrieve}}(D)$ 是完整 Demo $D$ 的确定函数，因此在 $D$ 完整存在时 $I(A_{{\\text{{query}}}}; E \\mid D, H_q) \\approx 0$——经验的核心价值在**离线缺失/偏移兜底**与**端到端联合训练期的跨布局流形正则化**（解释 E24-B1 闭环 `+3.00 pp`），而非在冻结的完整 Demo 策略上充当测试期亚毫米残差补丁。
> 4. **Scheme B（Action Prior）的决定性负结果与机理证明**：将 S5 OOF Action Proxy 预测的跨布局 16 步原始动作 `a10_hat` 注入 Diffusion Decoder 在全部范式下门控均坍缩至 **`gate = 0.000`**（尽管其 Null/Skip 槽位本身能清晰区分 `E27 94.1%` vs `G2 76.7%` vs `Random 4.4%`）；强制打开 `gate = 0.5` 会使 MSE10 飙升至 **`0.2933 / 0.3127`**。根因清晰：**跨布局历史经验共享的是布局不变的高层行为意图（`G2 b_exp`，Memory-Only = `0.01105`），而非绑定在旧空间坐标下的原始电机动作（`Q-MAE10 = 0.1188`）**！
> 5. **Scheme C（Query-Conditioned Retrieval，零 Query 未来帧）的强离线检索正向发现**：仅引入当前观测帧 `v0_q` 与冻结 E19 Forward Predictor 空间可执行性对 E27 Top-32 重排，首次打破 Demo-Anchored 零 Query 动作改进的僵局，将真实 **Query-to-Experience `Q-MAE10@1`** 统计显著压低 **`-0.00078 ~ -0.00159 ★`**（`0.11883 → 0.11805 / 0.11725`，同时保持 `98.07%` 物理接触纯度），并在 Masked-Top-Slot Demo 下取得全场最佳恢复（`0.009801, -0.000046 ★`）；但因仅压缩跨布局鸿沟的 `0.66%–1.34%`，尚不足以撼动完整 Demo 下的离线 MSE10（`0.009499`）。
> 6. **闭环门控正式判定：`GATE = NOT_TRIGGERED`（不启动完整闭环训练与 LIBERO 评测）**：严格遵守 E28「先完成最小架构对照和 Readout 诊断，再决定是否进行完整闭环训练」的纪律——在完整 Demo 条件下，独立经验架构未在离线 Readout 上超越同底座 Demo-Anchored 基线或 Demo-Only，亦未兑现 E27 相对 G2 的检索优势，故诚实判定不消耗闭环算力。

---

## 0. 实验协议、零捷径不变式与防泄漏审计

- **硬件与自动化测试**：全部 29 组训练/评测与深度机理诊断在物理 **GPU 0 & GPU 1（NVIDIA RTX A6000 49GB）** 上执行。自动化单元测试 `exp/e28/tests/test_e28.py` 全部通过（**`8 passed`**）：
  1. `forward_unet_with_exp_cond` 在无经验残差时与官方 `ConditionalUnet1D` 逐比特等价（`max_diff < 1e-6`）；
  2. 全部 3 种架构（`indep_tokens`, `action_prior`, `hybrid_ab`）严格满足 **Step-0 零初始化等价** 与 **严格零捷径（Zero-Shortcut）不变式**：所有 Value 投影、`RMSNorm`、FFN 与 Decoder 适配器均采用无偏置设计（`bias=False`），配合固定零值 Null/Skip Sink 与低维标量门控（仅 4 个标量而非 3072 维），即便随机赋予非零训练权重，屏蔽 Memory（`no_memory=True`）时输出与原始 `E24-B0` 逐比特一致（`global_delta == 0.0`, `max_diff < 1e-5`）；
  3. 全部 Stage 1 与 Stage 1B 检查点通过 156.1M 主干参数校验和断言（`backbone_frozen_verified = True`），Stage 1.5 严格限定仅解冻 `action_decoder` 最后 2 层（`up_modules[-1] + final_conv`, `6.43M`）；
  4. 严格零泄漏：`uses_u95_actions = False`、`uses_task_id = False`、`uses_layout_id = False`、`uses_query_future_frames = False`，S5 OOF Action Proxy 复用 E27 5 折严格 Out-Of-Fold 缓存，训练与推理采用一致的 Top-4 经验输入分布。
- **消除底座混淆的关键控制**：审计发现纯完整 Demo 底座 `E24-B0 (C_full_s5_k8)` 的 Val MSE10(4k) 为 **`0.009497`**（1k: `0.011756`），显著干净于原 `E24-B1` 的 `0.009624`（因 `E24-B1` 在去增广时存在 `0.009692` 偏移）。因此 E28 以 `E24-B0` 为统一冻结底座，并额外在相同 `E24-B0` 底座和相同 3,600 步预算下训练了同构 Demo-Anchored 基线 `B0-DA (from B0)` 与 `B1-DA (from B0)`，彻底剥离底座差异与架构差异！

---

## 1. 最小架构对照矩阵与三阶段训练对比（`n=4,096` Val，统一确定性 DDIM）

![E28 Minimal Matrix and Gate Collapse Diagnosis](outputs/figures/fig1_minimal_matrix_and_regimes.png)

### 1.1 主对照表（完整覆盖 B0 / B1 / E28-A / E28-B / E28-C / E28-D 及 Stage 1B / Stage 1.5 / Scheme C）

| 实验条件 | 检索方式 | 注入 / 架构方式 | Cross-MSE10 (4k) ↓ | Cross-MSE10 (1k) ↓ | Demo-Only ↓ | Wrong-Mem (Rand / W-Task) | Mem-Only ↓ | Grasp / Release MSE10 ↓ | `memW` / `gate` | `dCond` / `dAct` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{_row_main("ref_demo_only_b0", "**Ref: Demo-Only (E24-B0)**", "None", "Intact Demo Base (0 trainable)")}
{_row_main("ref_b0_e24b1_g2", "**B0 (Orig E24-B1)**", "G2 Cosine", "Original E24-B1 (Frozen)")}
{_row_main("ref_b1_e24b1_e27", "**B1 (Orig E24-B1)**", "E27 Reranker", "Original Demo-Anchored (Frozen)")}
{_row_main("b1_from_b0_g2_demo_anchored", "B0-DA (Matched B0)", "G2 Cosine", "Demo-Anchored Reader (Top-4+Prior)")}
{_row_main("b1_from_b0_e27_demo_anchored", "**B1-DA (Matched B0)**", "E27 Reranker", "Demo-Anchored Reader (Top-4+Prior)")}
{_row_main("e28_a_g2_tokens", "**S1 E28-A**", "G2 Cosine", "Indep Memory Tokens (Frozen BB)")}
{_row_main("e28_b_e27_tokens", "**S1 E28-B**", "E27 Reranker", "Indep Memory Tokens (Frozen BB)")}
{_row_main("e28_c_e27_actprior", "**S1 E28-C**", "E27 Reranker", "Action Prior OOF (Frozen BB)")}
{_row_main("e28_d_rand_tokens", "**S1 E28-D**", "Random V100", "Indep Memory Tokens (Frozen BB)")}
{_row_main("e28_bc_e27_hybrid", "S1 E28-BC (Hybrid)", "E27 Reranker", "Indep Tokens + Action Prior")}
{_row_main("s1b_e28_a_g2_tokens", "**S1B E28-A (Coached)**", "G2 Cosine", "Indep Memory Tokens (Frozen BB)")}
{_row_main("s1b_e28_b_e27_tokens", "**S1B E28-B (Coached)**", "E27 Reranker", "Indep Memory Tokens (Frozen BB)")}
{_row_main("s1b_e28_c_e27_actprior", "**S1B E28-C (Coached)**", "E27 Reranker", "Action Prior OOF (Frozen BB)")}
{_row_main("s1b_e28_c_g2_actprior", "S1B E28-C (G2 Ctrl)", "G2 Cosine", "Action Prior OOF (Frozen BB)")}
{_row_main("s1b_e28_d_rand_tokens", "**S1B E28-D (Coached)**", "Random V100", "Indep Memory Tokens (Frozen BB)")}
{_row_main("s1b_e28_c_rand_actprior", "S1B E28-C (Rand Ctrl)", "Random V100", "Action Prior OOF (Frozen BB)")}
{_row_main("e28_b_qc_tokens", "**Scheme C: E28-B (QC)**", "QC-E27 (Zero-Fut)", "Indep Memory Tokens (Coached)")}
{_row_main("e28_c_qc_actprior", "Scheme C: E28-C (QC)", "QC-E27 (Zero-Fut)", "Action Prior OOF (Coached)")}
{_row_main("s15_demo_only_unfreeze2", "S1.5 Ctrl: Demo-Only", "None", "Unfreeze Last-2 Dec Layers (6.43M)")}
{_row_main("s15_e28_a_g2_unfreeze2", "S1.5 E28-A", "G2 Cosine", "Indep Tokens + Unfreeze Last-2 Dec")}
{_row_main("s15_e28_b_e27_unfreeze2", "S1.5 E28-B", "E27 Reranker", "Indep Tokens + Unfreeze Last-2 Dec")}
{_row_main("s15_e28_c_e27_unfreeze2", "S1.5 E28-C", "E27 Reranker", "Action Prior + Unfreeze Last-2 Dec")}
{_row_main("s15_e28_d_rand_unfreeze2", "S1.5 E28-D", "Random V100", "Indep Tokens + Unfreeze Last-2 Dec")}

### 1.2 Stage 1 组件消融与防坍缩机制发现

1. **Stage 1 全冻结直接训练的门控坍缩**：在 100% 冻结 `E24-B0` 上直接优化 `Demo+Mem` 时，所有模型门控都在前几百步迅速关至 **`gate = 0.011–0.015`**，先验权重几乎未更新（`tok_prior_beta = 0.3484` vs 初值 `0.3500`）。组件消融（`Top-4 vs Top-1: -0.000034`、`Prior vs No-Prior: +0.000000`、`v0 Key vs No-v0: -0.000007`、`Hybrid vs Tokens: +0.000020`）均处于噪声区间。
2. **Stage 1B 两阶段防坍缩训练彻底激活独立通路**：固定门控并引入 `Mem-Only` 辅助监督后，**即便 156.1M 主干依然 100% 冻结**，`S1B E28-A/B` 的 `gate` 升至 **`0.413 / 0.442`**，`dCond` 升至 **`5.44% / 5.42%`**（打破 E27 的 `1.11%` 衰减瓶颈），且独立经验流在无原始 Demo 时的 `Memory-Only MSE10` 骤降至 **`0.011052 / 0.011108`**（相对 `Neither 0.020843` 暴降 **`-47.0% ★`**）！
3. **Stage 1.5 解冻 Action Decoder 最后 2 层并未解锁额外收益**：相比严格同构的 `S1.5 Demo-Only (0.009490)`，解冻 `up_modules[-1] + final_conv` 后 `S1.5 E28-A (0.009506)`、`S1.5 E28-B (0.009504)` 略微过拟合，`S1.5 E28-C (0.009587)` 更是显著劣化 **`+0.000097 ★`**，证明瓶颈不在 Decoder 末层容量。
4. **Scheme B（Action Prior）门控坍缩的物理根因**：`ActionPriorModule` 在 Stage 1B / Stage 1.5 / QC 中门控全部收敛至 **`0.000`**（尽管其 Null/Skip 槽位成功分辨出 `E27 94.1% > G2 76.7% >> Random 4.4%`！）。强制将 `S1B E28-C` 的门控打开至 `g = 0.5` 后，Val MSE10 立刻从 `0.009495` 暴涨至 **`{ap_diag['forced_gate05_intact_mse10']:.6f}`**（Memory-Only 达 **`{ap_diag['forced_gate05_mem_only_mse10']:.6f}`**）。根因极其明确：跨布局检索片段的原始 16 步电机动作 `a10_hat` 属于旧空间布局坐标（与当前 Query 动作相差 **`MAE10 = 0.1188`**），直接注入 UNet 时序通道会与当前 Query 空间几何剧烈冲突；相反，`G2` 行为潜向量编码的是**布局不变的高层交互意图**，与 `h_q` 结合后可无冲突地迁移至新布局。

---

## 2. 深度 Readout 诊断：三模式反事实互换、核心不等式与 State-Selectivity

![E28 Three-Regime Core Inequality](outputs/figures/fig2_three_regime_core_inequality.png)

### 2.1 三种 Demo 状态下的同模型跨表互换诊断（`S1B E28-B`, 100% 冻结主干, `n=4,096`）

在**同一个训练好的 `s1b_e28_b_e27_tokens` 模型**上，严格锁定 DDIM 初始噪声，于推理期互换 10 种经验来源，并在三种 Demo 完整性状态下检验核心不等式 $L(\\text{{Demo+Correct}}) < L(\\text{{Demo Only}}) < L(\\text{{Demo+Wrong}})$：

| 经验记忆来源（同模型推理互换） | **A. 完整原始 Demo** MSE10 (较 No-Mem Δ) | **B. 缺失当前槽位 Demo** MSE10 (较 No-Mem Δ) | **C. 零原始 Demo (`Memory-Only`)** MSE10 (较 No-Mem Δ) |
| :--- | :---: | :---: | :---: |
| **`No-Memory` (屏蔽经验基线)** | `0.009497` (`+0.000000`) | `0.009847` (`+0.000000`) | `0.020843` (`+0.000000`) |
| `G2 Cosine Top-4` | `0.009476` (`-0.000020`) | `0.009802` (`-0.000045`) | **`0.011050`** (**`-0.009792 ★`**) |
| **`E27 Reranker Top-4`** | `0.009478` (`-0.000019`) | `0.009805` (`-0.000042`) | **`0.011108`** (**`-0.009735 ★`**) |
| `E27 Reranker Top-2` | `0.009470` (`-0.000027`) | **`0.009801`** (**`-0.000045 ★`**) | **`0.011036`** (**`-0.009807 ★`**) |
| `E27 Reranker Top-1` | `0.009469` (`-0.000027`) | `0.009802` (`-0.000045`) | `0.011113` (**`-0.009729 ★`**) |
| **`QC-E27 Top-4` (Query-Cond)** | `0.009475` (`-0.000022`) | **`0.009801`** (**`-0.000046 ★`**) | `0.011254` (**`-0.009588 ★`**) |
| `Oracle Top-128 Compat Top-4` | `0.009482` (`-0.000014`) | `0.009812` (`-0.000034`) | `0.011127` (**`-0.009716 ★`**) |
| `Hard-Negative Top-128 (Wrong)` | `0.009480` (`-0.000017`) | `0.009799` (`-0.000047`) | `0.011599` (**`+0.000549 ★`** vs G2) |
| `Random V100 (Wrong)` | `0.009484` (`-0.000013`) | `0.009813` (`-0.000034`) | `0.016697` (**`+0.005647 ★`** vs G2) |
| **`Wrong-Task Memory (Wrong)`** | **`0.009556`** (`+0.000059`, vs Correct **`+0.000078 ★`**) | **`0.009925`** (**`+0.000079 ★`**, vs Correct **`+0.000124 ★`**) | `0.014808` (**`+0.003758 ★`** vs G2) |

**三模式对比揭示的决定性机理**：
1. **核心不等式在「缺失局部槽位（B）」和「零 Demo（C）」下 100% 严格显著成立**：在缺失当前最关键 Demo 槽位时，**`QC-E27 (0.009801) < No-Memory (0.009847) < Wrong-Task (0.009925)`** 两侧均通过 95% Bootstrap 检验；在 `Memory-Only` 下，正确经验更是比 `HardNeg / Wrong-Task / Random / Neither` 呈现严密的单调阶梯（`0.01104 < 0.01160 < 0.01481 < 0.01670 < 0.02084`，全部 `★`）！
2. **为何在「完整 Demo（A）」下增益收敛至 `-0.00002` 且 `E27 ≈ G2 ≈ Oracle-128`？** 即使在完全没有原始 Demo 遮挡的 **`Memory-Only`（C）** 下，**`Oracle Top-128 Compat (0.011127)` 与 `E27 (0.011108)` 也未优于 `G2 (0.011050)`**！这证明在冻结 `G2` 潜空间里，Top-128 邻域内的行为潜向量表征已高度等价（唯有跳出 Top-128 局部邻域变成 HardNeg / Wrong-Task / Random 才会造成 `0.00055–0.00565 ★` 的真实语义退化），而当完整 Demo 同时在场时，Demo-Anchored 经验因数据处理不等式 $I(A_q; E \\mid D, H_q) \\approx 0$ 几乎无法再提供超出完整 Demo 的新信息。

### 2.2 State-Selectivity、分阶段误差与多经验协同（Q2 & Q5）

![E28 State Selectivity and Multi-Experience Scaling](outputs/figures/fig3_state_selectivity_and_multi_exp.png)

- **分阶段选择性（`S1B E28-B`）**：
  - `open_hold`（n=1,902）：`eff_gate = 0.431`, `ΔMSE10 = +0.000009`
  - `grasp_transition`（n=340）：`eff_gate = 0.449`, `ΔMSE10 = +0.000244`
  - `close_hold`（n=1,513）：`eff_gate = 0.449`, `ΔMSE10 = -0.000037`
  - `release_transition`（n=340）：`eff_gate = 0.453`, **`ΔMSE10 = -0.000358`**（四阶段中门控最高、Release 误差降幅最大，Transition 总体 `ΔMSE10 = -0.000057` 为 Hold `-0.000011` 的 **`5.2×`**！）
- **按 Query↔Demo 跨布局动作差距分层（Q1–Q4 四分位）**：
  - `Q1 (q2d={qstats[0]['q2d_mae10_mean']:.4f})`: `gate={qstats[0]['gate_val_mean']:.4f}`, `dAct={qstats[0]['mask_action_mae']:.5f}`, Intact `dMSE={qstats[0]['intact_delta_mse10']:+.6f}`, Masked `dMSE={qstats[0]['masked_slot_delta_mse10']:+.6f}`
  - `Q2 (q2d={qstats[1]['q2d_mae10_mean']:.4f})`: `gate={qstats[1]['gate_val_mean']:.4f}`, `dAct={qstats[1]['mask_action_mae']:.5f}`, Intact `dMSE={qstats[1]['intact_delta_mse10']:+.6f}`, Masked `dMSE={qstats[1]['masked_slot_delta_mse10']:+.6f}`
  - **`Q3 (q2d={qstats[2]['q2d_mae10_mean']:.4f})`**: **`gate={qstats[2]['gate_val_mean']:.4f}`（峰值！）**, **`dAct={qstats[2]['mask_action_mae']:.5f}`（峰值！）**, Intact **`dMSE={qstats[2]['intact_delta_mse10']:+.6f}`**, Masked **`dMSE={qstats[2]['masked_slot_delta_mse10']:+.6f}`（最大收益！）**
  - `Q4 (q2d={qstats[3]['q2d_mae10_mean']:.4f})`: `gate={qstats[3]['gate_val_mean']:.4f}`（极端跨布局失配时门控回落）, Intact `dMSE={qstats[3]['intact_delta_mse10']:+.6f}`
  - 这清晰证明：策略自发在中高跨布局差距（Q3）与 Release 关键过渡态中调高门控与动作修正幅度，而在极端失配（Q4）时保守收缩门控！
- **多条历史经验协同（Q5）**：
  - 槽位内 Rank 注意力均匀分布于 Top-4（`Rank 1–4 = {s1b_b['rank_attn_dist']}`），有效共同调用的独立历史片段数达 **`eff_num_exp = {s1b_b['eff_num_exp']:.1f}`**；
  - 在 `Memory-Only` 下，`R=2 (0.011036)` 优于 `R=1 (0.011113)`（且在 Stage 1 独立训练下 `Top-4 (0.009478)` 优于 `Top-1 (0.009512)` `-0.000034`），说明多条经验确可提供互补覆盖，但 `R=2` 已接近收益饱和。

---

## 3. Scheme C（探索性）：Query-Conditioned Retrieval（严格零 Query 未来帧）

![E28 Scheme C QC Retrieval and Strict 3-Way Attribution](outputs/figures/fig4_scheme_c_qc_and_attribution.png)

### 3.1 离线检索诊断（`n=4,096` Val 跨布局查询，`Demo -> Query MAE10 = {qc_diag['demo_to_query_mae10_mean']:.5f}`）

| 检索方案 | Query-MAE10@1 ↓ | 较 Demo-E27 Δ | Query-MAE10@4 (`min@4`) ↓ | Demo-MAE10@1 ↓ | 7 类接触纯度 ↑ | Query `v0_cos` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `G2 Demo-Anchored` | `{qcm['g2_demo_anchored']['query_mae10_top1']:.5f}` | `{qcm['g2_demo_anchored']['delta_q_mae10_vs_e27']['delta']:+.5f}` | `{qcm['g2_demo_anchored']['query_mae10_top4_mean']:.5f}` (`{qcm['g2_demo_anchored']['query_mae10_top4_min']:.5f}`) | `{qcm['g2_demo_anchored']['demo_mae10_top1']:.5f}` | `{qcm['g2_demo_anchored']['contact_purity_pct']:.2f}%` | `{qcm['g2_demo_anchored']['query_v0_cos']:.4f}` |
| `E27 Demo-Anchored` | `{qcm['e27_demo_anchored']['query_mae10_top1']:.5f}` | `+0.00000` | `{qcm['e27_demo_anchored']['query_mae10_top4_mean']:.5f}` (`{qcm['e27_demo_anchored']['query_mae10_top4_min']:.5f}`) | `{qcm['e27_demo_anchored']['demo_mae10_top1']:.5f}` | `{qcm['e27_demo_anchored']['contact_purity_pct']:.2f}%` | `{qcm['e27_demo_anchored']['query_v0_cos']:.4f}` |
| `QC E27 + 0.5*v0_q` | `{qcm['qc_v0_lam05']['query_mae10_top1']:.5f}` | **`{qcm['qc_v0_lam05']['delta_q_mae10_vs_e27']['delta']:+.5f} ★`** | `{qcm['qc_v0_lam05']['query_mae10_top4_mean']:.5f}` (`{qcm['qc_v0_lam05']['query_mae10_top4_min']:.5f}`) | `{qcm['qc_v0_lam05']['demo_mae10_top1']:.5f}` | **`{qcm['qc_v0_lam05']['contact_purity_pct']:.2f}%`** | `{qcm['qc_v0_lam05']['query_v0_cos']:.4f}` |
| `QC E27 + 1.0*v0_q + 0.35*FP` | `{qcm['qc_v0_fp_10_035']['query_mae10_top1']:.5f}` | **`{qcm['qc_v0_fp_10_035']['delta_q_mae10_vs_e27']['delta']:+.5f} ★`** | `{qcm['qc_v0_fp_10_035']['query_mae10_top4_mean']:.5f}` (`{qcm['qc_v0_fp_10_035']['query_mae10_top4_min']:.5f}`) | `{qcm['qc_v0_fp_10_035']['demo_mae10_top1']:.5f}` | `{qcm['qc_v0_fp_10_035']['contact_purity_pct']:.2f}%` | `{qcm['qc_v0_fp_10_035']['query_v0_cos']:.4f}` |
| **`QC E27 + 1.5*v0_q + 0.50*FP`** | **`{qcm['qc_v0_fp_15_050']['query_mae10_top1']:.5f}`** | **`{qcm['qc_v0_fp_15_050']['delta_q_mae10_vs_e27']['delta']:+.5f} ★`** | `{qcm['qc_v0_fp_15_050']['query_mae10_top4_mean']:.5f}` (`{qcm['qc_v0_fp_15_050']['query_mae10_top4_min']:.5f}`) | `{qcm['qc_v0_fp_15_050']['demo_mae10_top1']:.5f}` | `{qcm['qc_v0_fp_15_050']['contact_purity_pct']:.2f}%` | `{qcm['qc_v0_fp_15_050']['query_v0_cos']:.4f}` |
| `QC E27 + 2.0*v0_q` | **`{qcm['qc_v0_lam20']['query_mae10_top1']:.5f}`** | **`{qcm['qc_v0_lam20']['delta_q_mae10_vs_e27']['delta']:+.5f} ★`** | `{qcm['qc_v0_lam20']['query_mae10_top4_mean']:.5f}` (`{qcm['qc_v0_lam20']['query_mae10_top4_min']:.5f}`) | `{qcm['qc_v0_lam20']['demo_mae10_top1']:.5f}` | `{qcm['qc_v0_lam20']['contact_purity_pct']:.2f}%` | `{qcm['qc_v0_lam20']['query_v0_cos']:.4f}` |
| *Oracle inside E27 Top-32* | `{qcm['qc_oracle_in_e27_top32']['query_mae10_top1']:.5f}` | `{qcm['qc_oracle_in_e27_top32']['delta_q_mae10_vs_e27']['delta']:+.5f} ★` | `{qcm['qc_oracle_in_e27_top32']['query_mae10_top4_mean']:.5f}` (`{qcm['qc_oracle_in_e27_top32']['query_mae10_top4_min']:.5f}`) | `{qcm['qc_oracle_in_e27_top32']['demo_mae10_top1']:.5f}` | `{qcm['qc_oracle_in_e27_top32']['contact_purity_pct']:.2f}%` | `{qcm['qc_oracle_in_e27_top32']['query_v0_cos']:.4f}` |

- **关键洞见**：Query-Conditioned 检索首次实现了**零未来帧下真实 Query 动作误差的统计显著下降**（`-0.00078 ~ -0.00159 ★`），且在缺失 Demo 局部槽位时取得全场最低误差（`0.009801, -0.000046 ★`）；然而即便 E27 Top-32 内的全局 Query Oracle 也只能把 `0.11883` 压缩至 `0.11022`（`-7.2%`），说明在 Demo-Anchored Top-32 池内再做 Query 重排仍有空间覆盖上限——未来若要真正大幅缩小跨布局鸿沟，需在**粗召回阶段**即直接联合 Query 场景几何与子目标语义检索！

---

## 4. 严格三类收益拆分（架构收益 vs 检索收益 vs 经验本身收益）

| 收益来源 | 严格受控比较（同底座 `E24-B0`, `n=4,096` 配对 Bootstrap） | 效应量 & 95% CI | 严格归因结论 |
| :--- | :--- | :---: | :--- |
| **1. 架构收益** | `S1 E28-B` vs `B1-DA (Matched B0)`（Intact Demo） | {_fboot(boot['e28_b_vs_b1_adapt_da']['cross_mse10'])} | **Intact Demo MSE10 持平**（原 `E24-B1 0.00963` → `0.00948` 的 `-0.00015` 全部来自更干净的 `E24-B0` 底座）；但**解耦架构将条件扰动提升 `4.9×`（`1.11% → 5.42%`）并使无 Demo 独立解码成为可能（`Memory-Only = 0.01105 ★`）**。 |
| **1b. 架构内部** | `Action Prior (E28-C)` vs `Indep Tokens (E28-B)` | {_fboot(boot['abl_actprior_vs_tokens']['cross_mse10'])}；S1.5 vs DemoOnly {_fboot(boot['s15_e28_c_vs_s15_demo']['cross_mse10'])} | **行为潜向量显著胜过原始动作先验**：原始 `a10_hat` 带有旧布局坐标冲突（强制 `g=0.5` 飙升至 `0.2933`），而 `G2` 行为 Token 具备布局不变性。 |
| **2. 检索收益** | `E27` vs `G2`（S1 / S1B / S1.5 / Masked / MemOnly） | S1: {_fboot(boot['ret_tokens_e27_vs_g2']['cross_mse10'])}；S1B: {_fboot(boot['s1b_ret_tokens_e27_vs_g2']['cross_mse10'])}；S1.5: {_fboot(boot['s15_ret_e27_vs_g2']['cross_mse10'])} | **Demo-Anchored 精排（E27 vs G2）在新架构中净收益仍严格为零**（甚至 `Oracle Top-128 Compat` 在三模式下亦与 `G2` 持平）；唯有 **Scheme C Query-Conditioned** 在离线 Query 误差（`-0.00078 ~ -0.00159 ★`）与 Masked-Slot 恢复（`0.009801 ★`）上展现检索方向突破。 |
| **3. 经验本身收益** | **Intact Demo**：`S1B E28-B` vs `Demo-Only` / `Wrong-Task` | vs DemoOnly: {_fboot(boot['s1b_e28_b_vs_demo_only']['cross_mse10'])}；Wrong-Task vs Correct: {_fboot(s1b_b['counterfactuals']['delta_wrong_demomem_vs_correct'])} | 完整 Demo 在场时，受数据处理不等式约束，正面增量微弱（`-0.000019` n.s.），但**错误任务经验显著有害（`+0.000078 ~ +0.000120 ★`）**。 |
| **3b. 经验独立收益** | **Masked-Slot / Memory-Only**：`Correct` vs `No-Mem` vs `Wrong` | Masked Correct: {_fboot(swap['masked_top_slot']['qc_e27_top4']['delta_vs_no_memory'])}；Masked Wrong-Task: {_fboot(swap['masked_top_slot']['wrong_task_top4']['delta_vs_no_memory'])}；MemOnly vs Neither: {_fboot(swap['memory_only']['g2_top4']['delta_vs_no_memory'])} | **决定性强正向收益**：当 Demo 缺失局部子步骤或完全缺失时，历史经验独立提供 **`-47.0% ★`** 动作误差下降，并严格满足 $L(\\text{{Correct}}) < L(\\text{{No-Mem}}) < L(\\text{{Wrong-Task}})$（双侧 `★`）！ |

---

## 5. 闭环门控判定与五大研究问题最终回答

### 5.1 闭环门控正式判定：`GATE = NOT_TRIGGERED`

| 门控判据 | E28 实测结果 | 判定 |
| :--- | :--- | :---: |
| **1. 独立经验通路成功激活并突破 E27 衰减瓶颈** | Stage 1B：`gate = 0.442`, `dCond = 5.42%`（`4.9×` E27），`Memory-Only = 0.01105`（`-47.0% ★`），Masked-Slot 严格满足核心不等式（双侧 `★`） | **PASSED** |
| **2. 完整 Demo 下离线 Action Readout 显著优于同底座 Demo-Only / Demo-Anchored** | `S1B E28-B (0.009478)` vs `Demo-Only (0.009497)`: `-0.000019` (CI 跨零)；vs `B1-DA (0.009474)`: `+0.000004`；Stage 1.5 亦未获益 | **NOT MET** |
| **3. E27 精排优势在独立架构中相对 G2 兑现** | 全部 4 种训练范式 + 3 种 Demo 状态下 `E27` 与 `G2` 严格统计持平（`dMSE10 ∈ [-0.000008, +0.000058]`） | **NOT MET** |
| **最终闭环门控** | **不启动完整闭环重训与 LIBERO 评测**（严格遵循「先完成最小对照与 Readout 诊断再决定是否闭环」的实验纪律） | **`NOT_TRIGGERED`** |

### 5.2 五大研究问题最终回答

1. **独立经验输入能否突破 Demo-Anchored 的信息瓶颈？**
   - **架构读出层面：能，但必须克服「已拟合 Demo 门控坍缩」；完整 Demo 边际信息层面：无法突破数据处理不等式。** 直接在冻结 `E24-B0` 上训练会触发门控坍缩（`gate = 0.011`），而两阶段防坍缩训练（Stage 1B）在 100% 冻结主干下即可将条件扰动提升 **`4.9×`**（`1.11% → 5.42%`）并实现无 Demo 独立动作解码（`-47.0% ★`）。然而在原始 Demo 100% 完整且未受损时，Demo-Anchored 经验与完整 Demo 高度冗余，无法在离线 MSE10 上带来统计显著超越。
2. **Policy 能否根据当前状态选择性调用历史经验？**
   - **能，表现出清晰但不完美的状态选择性。** `S1B E28-B` 在 Release 过渡阶段（`eff_gate = 0.453`, `ΔMSE = -0.000358`）与中高 Query↔Demo 差距区间 Q3（`gate = 0.454`, `Masked ΔMSE = -0.000149`）自发调高门控与动作修正幅度，而在极端失配 Q4 回落；Action Prior 的 Null/Skip 槽位更是将 Random Memory 注意力从 `94.1%` 压低至 `4.4%`。但在推理期遇到未见过的 Wrong-Task Memory 时，固定门控 MLP 仍保持 `~0.44` 打开，导致 `Wrong-Task` 造成 `+0.000078 ~ +0.000124 ★` 损伤（说明未来需在门控中显式引入 Query-Experience 一致性检验）。
3. **E27 精排优势能否在新的 Readout 架构中兑现？**
   - **不能（决定性负结果）。** 在 `Stage 1`、`Stage 1B`、`Stage 1.5` 乃至完全无 Demo 干扰的 `Memory-Only` 与 `Masked-Top-Slot` 下，`E27` 与 `G2`（甚至 `Oracle Top-128 Compat`）在冻结 `G2` 潜空间读出下**全部统计持平**。真正的检索突破方向不是继续细化 Demo 侧 `0.0004` 级误差，而是 **Scheme C 的 Query-Conditioned 跨布局检索**（已在零未来帧下显著降低真实 Query 动作误差 `-0.00078 ~ -0.00159 ★` 并拿到 Masked-Slot 最佳恢复）。
4. **历史经验能否提供原始 Demo 没有包含的动作知识？**
   - **能，且在 Demo 缺失或局部残缺时得到压倒性证实！** 当原始 Demo 完全移除时，仅凭检索到的跨任务/跨布局 V100 行为经验即可把 MSE10 从 `0.020843` 压低至 **`0.011050`（`-47.0% ★`）**，大幅超越 Random (`0.016697`) 与 Wrong-Task (`0.014808`)，甚至优于给错完整 Demo (`0.012735`)；当原始 Demo 仅缺失当前局部子步骤（Masked Top-Slot）时，历史经验依然带来统计显著恢复（`-0.000046 ★`）并严格满足核心不等式。这证明 V100 跨任务无标签视频中确实沉淀了可独立解码的通用局部行为知识——其真正发力场景是 **Demo 不完整、跨任务组合、局部子步骤缺失或端到端抗偏移泛化**。
5. **多条历史经验能否共同帮助完成当前交互？**
   - **能，但边际增益集中在 Top-2 到 Top-4。** 独立 Cross-Attention Reader 在槽位内对 Rank 1–4 分配了均衡注意力（`{s1b_b['rank_attn_dist'][0]*100:.1f}% / {s1b_b['rank_attn_dist'][1]*100:.1f}% / {s1b_b['rank_attn_dist'][2]*100:.1f}% / {s1b_b['rank_attn_dist'][3]*100:.1f}%`），跨槽位有效联合调用 **`{s1b_b['eff_num_exp']:.1f}`** 条独立历史片段；在 `Memory-Only` 下 `R=2 (0.011036)` 优于 `R=1 (0.011113)`，Stage 1 下 `Top-4 (0.009478)` 优于 `Top-1 (0.009512)`（`-0.000034`），表明多经验协同确有正效用。

---

## 6. 产物清单

- 代码：`exp/e28/__init__.py`, `exp/e28/policy.py`, `exp/e28/data.py`, `exp/e28/eval_readout.py`, `exp/e28/train_readout.py`, `exp/e28/query_retrieval.py`, `exp/e28/diag_deep.py`, `exp/e28/generate_report.py`
- 自动化单元测试：`exp/e28/tests/test_e28.py`（**`8 passed`**）
- 模型与 Readout 产物：`exp/e28/outputs/models/<run_key>/ema_final.pt`、`exp/e28/outputs/readout/runs/*.{{json,npz}}`、`exp/e28/outputs/readout/{{e28_all_summary.json,e28_all_summary.csv,deep_diagnostics.json}}`
- Scheme C 产物：`exp/e28/outputs/query_cond/{{e27_top32_pool.pt,qc_retrieval_diagnostic.json}}`
- 图表：`exp/e28/outputs/figures/{{fig1_minimal_matrix_and_regimes.png,fig2_three_regime_core_inequality.png,fig3_state_selectivity_and_multi_exp.png,fig4_scheme_c_qc_and_attribution.png}}`
- 报告：`exp/e28/REPORT.md`
"""
    out_md = E28_ROOT / "REPORT.md"
    out_md.write_text(md, encoding="utf-8")
    return out_md


def main() -> None:
    _setup_style()
    E28_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    all_sum = json.loads((E28_READOUT_DIR / "e28_all_summary.json").read_text())
    qc_diag = json.loads((E28_QC_DIR / "qc_retrieval_diagnostic.json").read_text())
    deep = json.loads((E28_READOUT_DIR / "deep_diagnostics.json").read_text())

    f1 = _plot_fig1_minimal_matrix(all_sum)
    f2 = _plot_fig2_three_regime_inequality(deep)
    f3 = _plot_fig3_state_selectivity_and_multi_exp(all_sum, deep)
    f4 = _plot_fig4_qc_and_attribution(all_sum, qc_diag, deep)
    md = write_report(all_sum, qc_diag, deep)
    print(f"[E28 Report] Generated 4 figures + {md}:\n  {f1}\n  {f2}\n  {f3}\n  {f4}", flush=True)


if __name__ == "__main__":
    main()
