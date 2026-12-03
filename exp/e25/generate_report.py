"""E25 Publication-Grade Figures & Final Scientific Report Generator.

Reads verified outputs from:
  - `exp/e25/outputs/diagnostics/checkpoint_and_code_audit.json`
  - `exp/e25/outputs/phase_a/phase_a_tables_summary.json`
  - `exp/e25/outputs/phase_b/phase_b_diagnostics.json`

Generates:
  - `exp/e25/outputs/figures/fig1_phase_a_retrieval_quality.png`
  - `exp/e25/outputs/figures/fig2_spearman_transfer_prediction.png`
  - `exp/e25/outputs/figures/fig3_directional_compatibility.png`
  - `exp/e25/outputs/figures/fig4_geometry_subspace_and_gate.png`
  - `exp/e25/REPORT.md`
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/e25_mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import (
    E25_DIAG_DIR,
    E25_FIGURES_DIR,
    E25_PHASE_A_DIR,
    E25_PHASE_B_DIR,
    E25_ROOT,
)


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def plot_fig1_retrieval_quality(pb: Dict[str, Any], out_path: Path) -> None:
    """Fig 1: Core + Diagnostic Retrieval Quality (Norm-MAE7, Grasp/Release F1, Frozen E19 PredMSE)."""
    val = pb["val_retrieval_metrics"]
    methods = [
        ("oracle_action", "Oracle Action\n(Upper Bound)", "#2e7d32"),
        ("g2_full_cos", "G2 Full\nCosine", "#1565c0"),
        ("g2_zop_cos", "G2 Full z_op\nCosine", "#1e88e5"),
        ("noreuse_zop_cos", "G2-NoReuse\nz_op Cosine", "#5e35b1"),
        ("e19_reuse_qq", "E19 Reuse\nQ-Q (Diag)", "#00897b"),
        ("clip_4f_cos", "CLIP-4f\n(Diag)", "#fb8c00"),
        ("e19_reuse_qk", "E19 Reuse\nQ/K (A<-B)", "#c62828"),
        ("clip_16f_cos", "CLIP-16f\nCosine", "#ef6c00"),
        ("e19_reuse_kq_rev", "E19 Reuse\nK->Q (B<-A)", "#6d4c41"),
    ]
    labels = [m[1] for m in methods]
    colors = [m[2] for m in methods]
    x = np.arange(len(methods))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # Panel A: Normalized Action MAE7 (Top-1 & Top-8 Mean)
    ax = axes[0]
    nmae1 = [val[m[0]]["norm_mae7_top1"] for m in methods]
    nmae8 = [val[m[0]]["norm_mae7_top8_mean"] for m in methods]
    w = 0.38
    b1 = ax.bar(x - w / 2, nmae1, width=w, color=colors, alpha=0.92, label="Top-1")
    b2 = ax.bar(x + w / 2, nmae8, width=w, color=colors, alpha=0.42, edgecolor=colors, linewidth=1.0, label="Top-8 Mean")
    for rect, v in zip(b1, nmae1):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=28, ha="right")
    ax.set_ylabel("Normalized 7D Action MAE (lower is better)")
    ax.set_title("(a) Action Retrieval Error (Val -> V100)")
    ax.set_ylim(0, max(nmae8) * 1.18)
    ax.legend(frameon=False, fontsize=8.5)

    # Panel B: Grasp & Release Phase F1 (Top-1)
    ax = axes[1]
    gf1 = [val[m[0]]["grasp_phase"]["top1_f1_pct"] for m in methods]
    rf1 = [val[m[0]]["release_phase"]["top1_f1_pct"] for m in methods]
    b1 = ax.bar(x - w / 2, gf1, width=w, color="#1976d2", alpha=0.9, label="Grasp F1 (%)")
    b2 = ax.bar(x + w / 2, rf1, width=w, color="#d81b60", alpha=0.85, label="Release F1 (%)")
    for rect, v in zip(b2, rf1):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=28, ha="right")
    ax.set_ylabel("Top-1 Transition F1 (%) (higher is better)")
    ax.set_title("(b) Grasp & Release Phase Consistency")
    ax.set_ylim(82, 102.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")

    # Panel C: Frozen E19 Predictor Cross-Demo Excess MSE
    ax = axes[2]
    exc1 = [val[m[0]]["e19_predictor"]["excess_pred_mse_top1"] * 1000.0 for m in methods]
    exc8 = [val[m[0]]["e19_predictor"]["excess_pred_mse_top8_mean"] * 1000.0 for m in methods]
    b1 = ax.bar(x - w / 2, exc1, width=w, color=colors, alpha=0.92, label="Top-1 Excess MSE")
    ax.bar(x + w / 2, exc8, width=w, color=colors, alpha=0.40, edgecolor=colors, linewidth=1.0, label="Top-8 Excess MSE")
    for rect, v in zip(b1, exc1):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=28, ha="right")
    ax.set_ylabel("Excess Pred MSE x 1e-3 (lower is better)")
    ax.set_title("(c) Frozen E19 Predictor Transfer Penalty")
    ax.set_ylim(0, max(exc8) * 1.18)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.suptitle("E25 Phase A/B: Zero-Metadata Retrieval on Identical V100 Bank (210,701 Clips, 23,390 Val Queries)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig2_spearman_dissociation(pb: Dict[str, Any], out_path: Path) -> None:
    """Fig 2: Within-Query Spearman & Top-1 Calibration — Visual-Delta Transfer vs Motor-Action Dissociation."""
    sp = pb["within_query_spearman"]["methods"]
    val = pb["val_retrieval_metrics"]
    keys = [
        ("g2_full_cos", "G2 Full Cos"),
        ("g2_zop_cos", "G2 z_op Cos"),
        ("noreuse_zop_cos", "NoReuse z_op"),
        ("e19_reuse_qk", "E19 Reuse Q/K"),
        ("e19_reuse_kk", "E19 Reuse K-K"),
        ("e19_reuse_qq", "E19 Reuse Q-Q"),
        ("e19_reuse_kq_rev", "Reuse K->Q Rev"),
        ("clip_16f_cos", "CLIP-16f Cos"),
        ("oracle_action", "Oracle Action"),
    ]
    labels = [k[1] for k in keys]
    x = np.arange(len(keys))
    w = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

    # Panel A: Full M=256 Shared Candidate Pool (Action vs PredMSE vs Partial PredMSE|v0)
    ax = axes[0]
    r_dact = [sp[k[0]]["full_m256"]["rho_neg_d_act"] for k in keys]
    r_pred = [sp[k[0]]["full_m256"]["rho_neg_pred_mse"] for k in keys]
    r_part_d = [sp[k[0]]["full_m256"]["partial_rho_neg_d_act_given_v0"] for k in keys]
    r_part_p = [sp[k[0]]["full_m256"]["partial_rho_neg_pred_mse_given_v0"] for k in keys]

    ax.bar(x - w, r_dact, width=w, color="#1565c0", label="rho(Score, -D_act)")
    ax.bar(x, r_part_d, width=w, color="#64b5f6", label="Partial rho(-D_act | v0)")
    ax.bar(x + w, r_pred, width=w, color="#c62828", label="rho(Score, -E19 PredMSE)")
    ax.plot(x + w, r_part_p, "ko--", markersize=4.5, linewidth=1.2, label="Partial rho(-PredMSE | v0)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5, rotation=28, ha="right")
    ax.set_ylabel("Mean Within-Query Spearman rho")
    ax.set_title("(a) Shared Candidate Pool (2,000 Q x 256 V100 Clips)")
    ax.set_ylim(-0.05, 1.08)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    # Panel B: Hard Top-Pool Fine-Grained Ranking + Across-Query Top-1 Calibration
    ax = axes[1]
    h_dact = [sp[k[0]]["hard_top_pool"]["rho_neg_d_act"] for k in keys]
    h_pred = [sp[k[0]]["hard_top_pool"]["rho_neg_pred_mse"] for k in keys]
    c_dact = [val[k[0]]["top1_calibration_spearman"].get("score_vs_neg_d_act", 0.0) for k in keys]
    c_exc = [val[k[0]]["top1_calibration_spearman"].get("score_vs_neg_excess_pred_mse", 0.0) for k in keys]

    ax.bar(x - 1.5 * w * 0.85, h_dact, width=w * 0.85, color="#1565c0", label="Hard Pool: rho(-D_act)")
    ax.bar(x - 0.5 * w * 0.85, h_pred, width=w * 0.85, color="#c62828", label="Hard Pool: rho(-PredMSE)")
    ax.bar(x + 0.5 * w * 0.85, c_dact, width=w * 0.85, color="#2e7d32", label="Top-1 Calib: rho(-D_act)")
    ax.bar(x + 1.5 * w * 0.85, c_exc, width=w * 0.85, color="#f9a825", label="Top-1 Calib: rho(-ExcessPred)")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5, rotation=28, ha="right")
    ax.set_ylabel("Spearman rho")
    ax.set_title("(b) Hard Top-Pool Discrimination & Top-1 Confidence Calibration")
    ax.set_ylim(-0.28, 1.08)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    fig.suptitle("E25 Phase B: Dissociation Between Visual-Delta Transfer Ranking and Motor-Action Retrieval", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig3_directional_compatibility(pb: Dict[str, Any], out_path: Path) -> None:
    """Fig 3: Directional Compatibility (A<-B vs B<-A) & Marginal vs Pairwise Decomposition."""
    val = pb["val_retrieval_metrics"]
    dc = pb["directional_compatibility"]
    sl = dc["slices"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel A: Forward A<-B vs Reversed B<-A vs Symmetric
    ax = axes[0]
    m_keys = ["e19_reuse_qk", "e19_reuse_qk_sym", "e19_reuse_kq_rev"]
    m_lbls = ["Forward Q->K\n(A <- B)", "Symmetric\n0.5(Q->K+K->Q)", "Reversed K->Q\n(B <- A)"]
    x = np.arange(3)
    mae_vals = [val[k]["mae10_top1"] * 100.0 for k in m_keys]
    exc_vals = [val[k]["e19_predictor"]["excess_pred_mse_top1"] * 100.0 for k in m_keys]
    w = 0.35
    b1 = ax.bar(x - w / 2, mae_vals, width=w, color="#1565c0", label="Top-1 MAE10 (x100)")
    b2 = ax.bar(x + w / 2, exc_vals, width=w, color="#c62828", label="Excess PredMSE (x100)")
    for rect, v in zip(b1, mae_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    for rect, v in zip(b2, exc_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=9)
    ax.set_ylabel("Error x 100 (lower is better)")
    ax.set_title("(a) Trained Direction (A<-B) vs Reversed (B<-A)")
    ax.set_ylim(0, max(mae_vals) * 1.22)
    ax.legend(frameon=False, fontsize=8.5)

    # Panel B: Direction Sign Accuracy vs Chance (50%)
    ax = axes[1]
    s_keys = ["all_pairs", "cross_scene_v0_lt_085", "e19_reuse_qk_top1_pairs", "high_compat_s_sym_ge_070"]
    s_lbls = ["All Pairs\n(128k)", "Cross-Scene\n(103k)", "Reuse Q/K\nTop-1 (2k)", "High-Compat\nS>=0.7 (5.5k)"]
    xs = np.arange(len(s_keys))
    acc_all = [sl[k]["sign_acc_all_excess_pct"] for k in s_keys]
    acc_q75 = [sl[k]["sign_acc_top25_abs_ds_excess_pct"] for k in s_keys]
    b1 = ax.bar(xs - w / 2, acc_all, width=w, color="#5c6bc0", label="All Pairs Sign Acc")
    b2 = ax.bar(xs + w / 2, acc_q75, width=w, color="#2e7d32", label="Top-25% |DeltaS| Sign Acc")
    ax.axhline(50.0, color="gray", linestyle="--", linewidth=1.0, label="Random Chance (50%)")
    for rect, v in zip(b2, acc_q75):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(s_lbls, fontsize=8.5)
    ax.set_ylabel("Direction Sign Accuracy (%)")
    ax.set_title("(b) Predicting Which Direction Transfers Better")
    ax.set_ylim(45, 88)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    # Panel C: Marginal Node Bias vs Pure Pairwise Interaction Decomposition
    ax = axes[2]
    r_tot = [sl[k]["spearman_delta_s_vs_delta_err_excess"] for k in s_keys]
    r_mar = [sl[k]["spearman_marginal_vs_delta_err_excess"] for k in s_keys]
    r_pw = [sl[k]["spearman_pairwise_vs_delta_err_excess"] for k in s_keys]
    w3 = 0.26
    ax.bar(xs - w3, r_tot, width=w3, color="#263238", label="Total DeltaS")
    ax.bar(xs, r_mar, width=w3, color="#ef6c00", label="Marginal Node Bias (67.7% var)")
    ax.bar(xs + w3, r_pw, width=w3, color="#00897b", label="Pure Pairwise Interaction")
    ax.axhline(0.0, color="black", linewidth=0.8)
    for idx_i, v in enumerate(r_pw):
        ax.text(xs[idx_i] + w3, v + (0.015 if v >= 0 else -0.04), f"{v:+.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels(s_lbls, fontsize=8.5)
    ax.set_ylabel("Spearman rho with DeltaE_excess")
    ax.set_title("(c) Marginal Bias vs True Pairwise Asymmetry")
    ax.set_ylim(-0.12, 0.54)
    ax.legend(frameon=False, fontsize=7.8, loc="upper left")

    fig.suptitle("E25 Phase B: Directional Compatibility (A<-B vs B<-A) Audit of E19 Reuse Q/K", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4_geometry_and_gate(audit: Dict[str, Any], pb: Dict[str, Any], out_path: Path) -> None:
    """Fig 4: Latent Geometry, Preserve-Res Subspace Control & Frozen E24-B1 Phase C Gate."""
    geom = pb["latent_geometry_audit"]
    bos = pb["supplementary_behavior_over_scene_500k"]["reps"]
    pr = pb["supplementary_preserve_res_subspace_3k"]
    fb1 = pb["frozen_b1_policy_counterfactual_val"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel A: Subspace Retrieval (G2 Full vs G2 Preserve-Res on 3,000 Val->Val)
    ax = axes[0]
    cats = ["Full (3072D)", "z_op (1536D)", "z_res (1536D)"]
    x = np.arange(3)
    w = 0.34
    g2_v = [pr["g2_full_val3k"]["mae10_top1"], pr["g2_zop_val3k"]["mae10_top1"], pr["g2_zres_val3k"]["mae10_top1"]]
    pr_v = [pr["preserve_res_full"]["mae10_top1"], pr["preserve_res_zop"]["mae10_top1"], pr["preserve_res_zres"]["mae10_top1"]]
    b1 = ax.bar(x - w / 2, g2_v, width=w, color="#1565c0", label="G2 Full (z_op=98.9% energy)")
    b2 = ax.bar(x + w / 2, pr_v, width=w, color="#00897b", label="G2 Preserve-Res (z_op=27.6% energy)")
    for rect, v in zip(b1, g2_v):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.0005, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    for rect, v in zip(b2, pr_v):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.0005, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylabel("Val-3k Top-1 MAE10 (lower is better)")
    ax.set_title("(a) Why z_op == Full on G2 Full vs Preserve-Res")
    ax.set_ylim(0.024, 0.041)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    # Panel B: Effective Rank & Behavior-over-Scene AUROC
    ax = axes[1]
    r_keys = ["e19_reuse_qk", "e19_reuse_qq", "g2_zop_cos", "g2_full_cos", "noreuse_zop_cos", "g2_zres_cos", "noreuse_zres_cos"]
    r_lbls = ["Reuse Q/K\n(K er=32)", "Reuse Q-Q\n(Q er=95)", "G2 z_op\n(er=118)", "G2 Full\n(er=123)", "NoReuse z_op\n(er=118)", "G2 z_res\n(er=253)", "NR z_res\n(er=235)"]
    aucs = [bos[k]["auroc"] for k in r_keys]
    c_bars = ["#c62828", "#00897b", "#1e88e5", "#1565c0", "#5e35b1", "#90a4ae", "#b0bec5"]
    xr = np.arange(len(r_keys))
    bars = ax.bar(xr, aucs, color=c_bars, alpha=0.9)
    ax.axhline(0.50, color="gray", linestyle="--", linewidth=1.0, label="Chance (0.50)")
    for rect, v in zip(bars, aucs):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbls, fontsize=7.8, rotation=24, ha="right")
    ax.set_ylabel("Behavior-over-Scene AUROC (higher is better)")
    ax.set_title("(b) Cross-Scene Same-Beh vs Same-Scene Diff-Beh")
    ax.set_ylim(0.15, 0.72)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    # Panel C: Frozen E24-B1 Policy Counterfactual Val DDIM MSE10 (Phase C Gate)
    ax = axes[2]
    f_keys = [
        ("oracle_action", "Oracle Action", "#2e7d32"),
        ("noreuse_zop_cos", "NoReuse z_op", "#5e35b1"),
        ("g2_zop_cos", "G2 z_op Cos", "#1e88e5"),
        ("g2_full_cos", "G2 Full Cos (B1)", "#1565c0"),
        ("e19_reuse_qk", "E19 Reuse Q/K", "#c62828"),
        ("e19_reuse_qk_sym", "Reuse Q/K Sym", "#ad1457"),
        ("clip_16f_cos", "CLIP-16f Cos", "#ef6c00"),
        ("e19_reuse_kq_rev", "Reuse K->Q Rev", "#6d4c41"),
        ("random_v100", "Random V100", "#757575"),
    ]
    xf = np.arange(len(f_keys))
    mses = [fb1[k[0]]["cross_mse10"] * 1000.0 for k in f_keys]
    bars = ax.barh(xf, mses, color=[k[2] for k in f_keys], alpha=0.9)
    ax.axvline(fb1["g2_full_cos"]["cross_mse10"] * 1000.0, color="#1565c0", linestyle="--", linewidth=1.0)
    for rect, v in zip(bars, mses):
        ax.text(v + 0.006, rect.get_y() + rect.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=8)
    ax.set_yticks(xf)
    ax.set_yticklabels([k[1] for k in f_keys], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Frozen E24-B1 Val DDIM MSE10 x 1e-3 (lower is better)")
    ax.set_title("(c) Frozen B1 Policy Readout -> Phase C Gate: SKIP")
    ax.set_xlim(11.70, 12.30)

    fig.suptitle("E25 Latent Geometry, Subspace Energy Mechanism & Zero-Training Phase C Gate Verification", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_markdown_report(audit: Dict[str, Any], pa: Dict[str, Any], pb: Dict[str, Any]) -> str:
    val = pb["val_retrieval_metrics"]
    s5 = pb["s5_retrieval_metrics"]
    boot = pb["val_paired_bootstrap"]
    sp = pb["within_query_spearman"]
    dc = pb["directional_compatibility"]
    geom = pb["latent_geometry_audit"]
    bos = pb["supplementary_behavior_over_scene_500k"]
    pr = pb["supplementary_preserve_res_subspace_3k"]
    fb1 = pb["frozen_b1_policy_counterfactual_val"]
    pref = pb["e19_predictor_val_references"]

    ck_g2 = audit["checkpoints"]["g2_full"]
    ck_nr = audit["checkpoints"]["g2_no_reuse"]
    se_g2 = audit["subspace_energy_audit"]["e19_g2"]
    se_nr = audit["subspace_energy_audit"]["g2_no_reuse"]

    def _row_val(mk: str, bold: bool = False) -> str:
        r = val[mk]
        p = r["e19_predictor"]
        h = r["hubness"]
        xs = r["scene_regimes"]["cross_layout_cross_task"]
        name = f"**{r['display_name']}**" if bold else r["display_name"]
        return (
            f"| {name} | `{r['mae10_top1']:.5f}` | `{r['mae10_top8_mean']:.5f}` | "
            f"`{r['norm_mae7_top1']:.5f}` | `{r['norm_mae7_top8_mean']:.5f}` | "
            f"`{r['d_act_top1']:.4f}` | {r['same_grip_phase_top1_pct']:.1f}% | "
            f"{r['grasp_phase']['top1_f1_pct']:.1f}% / {r['release_phase']['top1_f1_pct']:.1f}% | "
            f"{r['compat_hit_at_1_pct']:.1f}% / {r['compat_hit_at_8_pct']:.1f}% | "
            f"`{p['pred_mse_top1']:.5f}` (`+{p['excess_pred_mse_top1']:.5f}`) | "
            f"`{xs['mae10_top1']:.5f}` ({xs['frac_pct']:.1f}%) | {h['gini_top1']:.3f} |"
        )

    def _boot_row(label: str, key: str) -> str:
        b = boot[key]
        def _fmt(m: str, scale: float = 1.0, fmt: str = "+.5f") -> str:
            v = b[m]
            st = " ★" if v["significant_95"] else ""
            return f"`{v['delta']*scale:{fmt}}` `[{v['ci_lo']*scale:{fmt}}, {v['ci_hi']*scale:{fmt}}]`{st}"
        return (
            f"| {label} | {_fmt('mae10_top1')} | {_fmt('norm_mae7_top1', 1.0, '+.4f')} | "
            f"{_fmt('d_act_top1', 1.0, '+.4f')} | {_fmt('mae10_top8_mean')} | "
            f"{_fmt('pred_mse_top1')} | {_fmt('compat_top1', 100.0, '+.2f')} pp |"
        )

    def _sp_row(mk: str, bold: bool = False) -> str:
        m = sp["methods"][mk]
        f = m["full_m256"]
        h = m["hard_top_pool"]
        xs = m["cross_scene_pool"]
        cal = val[mk]["top1_calibration_spearman"]
        name = f"**{m['display_name']}**" if bold else m["display_name"]
        return (
            f"| {name} | `{f['rho_neg_d_act']:.4f}` | `{f['partial_rho_neg_d_act_given_v0']:.4f}` | "
            f"`{f['rho_neg_pred_mse']:.4f}` | `{f['partial_rho_neg_pred_mse_given_v0']:.4f}` | "
            f"`{h['rho_neg_d_act']:.4f}` | `{h['rho_neg_pred_mse']:.4f}` | "
            f"`{xs['rho_neg_d_act']:.4f}` | `{xs['rho_neg_pred_mse']:.4f}` | "
            f"`{cal.get('score_vs_neg_d_act', 0.0):.4f}` / `{cal.get('score_vs_neg_excess_pred_mse', 0.0):.4f}` |"
        )

    sl = dc["slices"]
    mb = dc["marginal_bias_decomposition"]
    rec = dc["val2000_mutual_reciprocity"]
    er = geom["effective_ranks_10k_val"]

    lines: List[str] = [
        "# E25 — Reuse-Induced Behavioral Retrieval",
        "",
        "> **核心研究问题**：**Cross-Demo Reuse 是否能够塑造更适合跨场景行为检索的 Latent Space？** 冻结现有编码器、零重训、零 Task ID / Layout ID / Query 未来帧，检验 E19 Reuse 学到的投影与关系评分机制（`Reuse Q/K`）以及操作子空间（`z_op`）能否比普通 Cosine Similarity 更准确地检索到可迁移的局部行为。",
        ">",
        "> **核心结论与 Phase C 门控判定（诚实保留负结果）**：",
        "> 1. **负结果（`E19 Reuse Q/K` 劣于普通 Cosine）**：在 210,701 片段 `V100` 库上，直接将 `E19 Reuse Q/K (A←B)` 用于零训练局部检索，其 Top-1 动作误差显著劣于普通 `z_op / Full Cosine`（**`MAE10`: `0.00865` vs `0.00545`, `+58.7%` ★**；**`Norm-MAE7`: `0.04728` vs `0.03083`, `+53.4%` ★**；**`Compat Hit@1`: `94.7%` vs `97.8%`, `-3.04 pp` ★**），在 Frozen E24-B1 策略验证集上亦略劣（`0.011963` vs `0.011947`）。根因已精确定位为三点：(a) `k_proj` 发生 `3.6×` 秩压缩（`erank=32.4` vs `z_op 118.2`），(b) `q/k` 存在强全局边际偏置（占 `ΔS` 方差 `67.7%`）并加剧 Hubness（`Gini=0.932`），(c) `forward_pred` 监督的是 CLIP 视觉状态变化而非精确关节动作。",
        "> 2. **正向机制发现（Reuse 真实改变了跨场景迁移几何与方向兼容性）**：(a) 在全局共享候选排序上，`E19 Reuse Q/K` 预测 Frozen E19 Predictor 跨场景视觉状态变化误差的 Spearman 相关性大幅领先所有 Cosine 方法（**`ρ = 0.7798`** vs `G2 z_op 0.6119` vs `NoReuse z_op 0.4430`；控制 `v0` 后 **`0.7385`** vs `0.5203` vs `0.3281`），且在「跨场景同行为 vs 同场景异行为」分离度上居全场第一（**`AUROC = 0.6257, d = +0.487`** vs `G2 z_op 0.5580` vs `NoReuse z_op 0.5086`）；(b) **方向兼容性（`A←B` vs `B←A`）高度真实**：正向 `A←B` 较反向 `B←A` 动作误差低 **`3.08×`**（`0.00865` vs `0.02661` ★），高兼容对（`S≥0.70`）中纯成对交互不对称项预测哪一方向迁移更优的符号准确率达 **`79.3%`**（`ρ_pairwise = +0.441`）。",
        "> 3. **`z_op` vs `Full` 与 `G2 Full` vs `G2-NoReuse`**：在 `G2 Full` 上 `z_op` 已占据 `98.92%` 总能量，故 `z_op Cosine` 与 `Full Cosine` 几乎完全等价（Top-1 重合率 `94.01%`，`MAE10 0.00545 vs 0.00545, p=0.715`），但在未压缩 `z_res` 的 `G2 Preserve-Res` 控制实验上 `z_op` 显著优于 `Full`（`-8.6%` MAE10）；`G2 Full z_op` 与 `G2-NoReuse z_op` 在动作检索上统计持平（`MAE10 0.00545 vs 0.00547, p=0.555`）。",
        "> 4. **Phase C 闭环门控判定 = `SKIP`（不进入闭环重训）**：因 Phase A/B 中既不存在优于 E24-B1 既有 `G2 Full Cosine` 的 Reuse 检索器（`E19 Reuse Q/K` 显著变差，`G2 z_op` 与 `Full` 重合 `94.0%` 且无 Top-1 优势），严格执行「只有结果支持时才进入闭环验证」原则，保留完整离线正负结果，不强行开展无收益闭环重训。",
        "",
        "---",
        "",
        "## 0. 代码与 Checkpoint 审计（Phase A 前置核查）",
        "",
        "- **执行硬件与零泄漏测试**：全部离线编码、检索与诊断在物理 **GPU 0（NVIDIA RTX A6000, `GPU-e0914423-1b44-589b-fdb3-0360e8f79b43`）** 上执行；3 项自动化防泄漏与不变式单元测试（`exp/e25/tests/test_e25_offline.py`）全部通过（`3 passed`）。",
        "- **核心 Checkpoint 与模块审计结论（`outputs/diagnostics/checkpoint_and_code_audit.json`）**：",
        f"  1. **`G2 Full` (`e19_g2`)**：`{ck_g2['path']}`（step `{ck_g2['step']}`, `seed={ck_g2['seed']}`, `uses_task_metadata={ck_g2['uses_task_metadata']}`, `action_supervision={ck_g2['action_supervision']}`, `lambda_vid={ck_g2['lambda_vid']}`, `lambda_reuse={ck_g2['lambda_reuse']}`）。",
        f"     - **Reuse Q/K 可直接用于零训练检索**：Checkpoint 内完整保存 `reuse_module`（与 `model['reuse_module.*']` 及 E23 缓存 `reuse_qk` 逐比特一致），包含 `q_proj: LayerNorm(1536)→Linear(1536,256)`、`k_proj: LayerNorm(1536)→Linear(1536,256)`、`log_temp={ck_g2['log_temp']:.4f}`（`temp={ck_g2['temp_clamped']:.5f}`）与 `forward_pred: ConditionalStateChangePredictor(z_dim=1536, scene_dim=1536, hidden=1024)`。",
        f"     - **Q/K 权重真实非对称**：`cos(W_q, W_k) = {ck_g2['q_k_weight_cosine']:.4f}`，`||W_q - W_k|| / ||W_q|| = {ck_g2['q_k_weight_rel_l2_diff']:.4f}`，`cos(b_q, b_k) = {ck_g2['q_k_bias_cosine']:.4f}`。训练期输入为**未中心化的 `z_op = b_t[:, :, :384].reshape(B, 1536)`**，有向评分公式为 `score(A ← B) = normalize(q_proj(z_op_A)) · normalize(k_proj(z_op_B))`。",
        f"  2. **`G2-NoReuse` (`g2_no_reuse`)**：`{ck_nr['path']}`（step `{ck_nr['step']}`, `seed={ck_nr['seed']}`, `lambda_reuse=0.0`, `op_dim={ck_nr['op_dim']}`, `has_reuse_module=False`），为单变量因果对照。",
        f"  3. **潜空间缓存一致性与子空间能量审计**：512 条 Val 片段实时前向编码与缓存 `mem_b` 一致性达 **`cos = {audit['cache_verification_512_val']['e19_g2']['mean_cos']:.6f}`**（`G2 Full`）与 **`{audit['cache_verification_512_val']['g2_no_reuse']['mean_cos']:.6f}`**（`G2-NoReuse`）。由于 Compact Manifold 对 `z_res` 施加了 `0.015·||z_res||²` 惩罚，**`z_op` 在 `G2 Full` 中占 `{se_g2['z_op_energy_frac_pct']:.2f}%` 总能量（`z_res/z_op RMS = {se_g2['z_res_to_z_op_rms_ratio']:.4f}`），在 `G2-NoReuse` 中占 `{se_nr['z_op_energy_frac_pct']:.2f}%`**。",
        f"  4. **V100 候选库纯净度**：共 **`{audit['v100_pool_audit']['num_train_bank_segments']:,}`** 个 16 帧片段（100% `fold=='train'`，0 条 val/test 片段，相邻步距 `<16` 的轨迹数为 `0 / 15,550`）。检索全程严格禁用 `task_id`、`layout_id` 与 Query 未来帧，排除同轨迹与重叠窗口。",
        f"  5. **Frozen E19 Predictor 基线核验（全部 23,390 Val 片段）**：`dv_gt` 均方能量 `={pref['dv_gt_mean_square']:.5f}`；自身 `z_op` 重建 `self_mse={pref['self_pred_mse']:.5f}`（**`R² = {pref['self_pred_r2']:.4f}`**）；零潜向量 `zero_mse={pref['zero_donor_mse']:.5f}`（`R² = {pref['zero_donor_r2']:.4f}`）；随机 Donor `random_mse={val['random_v100']['e19_predictor']['pred_mse_top1']:.5f}`（较自身高 `3.07×`）。",
        "",
        "---",
        "",
        "## 1. Phase A & B：零元数据 V100 离线检索主结果（Val 23,390 片段 → V100 210,701 片段）",
        "",
        "![E25 Phase A/B Retrieval Quality](outputs/figures/fig1_phase_a_retrieval_quality.png)",
        "",
        "### 1.1 六大核心方法 + 关键诊断对照总表（相同候选池、相同 Query、相同 Top-8）",
        "",
        "| 检索方法 | Top-1 MAE10 ↓ | Top-8 MAE10 ↓ | Top-1 Norm-MAE7 ↓ | Top-8 Norm-MAE7 ↓ | Top-1 `D_act` ↓ | 夹爪一致 ↑ | Grasp / Release F1 ↑ | Compat Hit@1 / @8 ↑ | Frozen E19 PredMSE (Excess) ↓ | 跨任务+跨布局 MAE10 (占比) | Hub Gini ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        _row_val("g2_full_cos", bold=True),
        _row_val("g2_zop_cos", bold=True),
        _row_val("e19_reuse_qk", bold=True),
        _row_val("noreuse_zop_cos", bold=True),
        _row_val("clip_16f_cos", bold=True),
        _row_val("oracle_action", bold=True),
        _row_val("noreuse_full_cos"),
        _row_val("g2_zres_cos"),
        _row_val("e19_reuse_kq_rev"),
        _row_val("e19_reuse_qk_sym"),
        _row_val("e19_reuse_qq"),
        _row_val("e19_reuse_kk"),
        _row_val("clip_4f_cos"),
        _row_val("clip_v0_cos"),
        _row_val("random_v100"),
        "",
        "### 1.2 关键配对差值显著性检验（2,000 次逐片段配对 Bootstrap 95% CI, `n=23,390`）",
        "",
        "| 配对比较 (`B - A`) | Top-1 MAE10 Δ | Top-1 Norm-MAE7 Δ | Top-1 `D_act` Δ | Top-8 MAE10 Δ | Top-1 E19 PredMSE Δ | Compat Hit@1 Δ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        _boot_row("`G2 z_op` vs `G2 Full`", "g2_zop_vs_g2_full"),
        _boot_row("`E19 Reuse Q/K` vs `G2 z_op`", "reuse_qk_vs_g2_zop"),
        _boot_row("`E19 Reuse Q/K` vs `G2 Full`", "reuse_qk_vs_g2_full"),
        _boot_row("`G2 z_op` vs `NoReuse z_op`", "g2_zop_vs_noreuse_zop"),
        _boot_row("`G2 Full` vs `NoReuse Full`", "g2_full_vs_noreuse_full"),
        _boot_row("`Reuse Q->K (A←B)` vs `K->Q (B←A)`", "reuse_qk_vs_reuse_kq_rev"),
        _boot_row("`Reuse Q/K Sym` vs `Reuse Q/K`", "reuse_qk_sym_vs_reuse_qk"),
        _boot_row("`G2 z_op` vs `CLIP-16f`", "g2_zop_vs_clip16f"),
        _boot_row("`E19 Reuse Q/K` vs `CLIP-16f`", "reuse_qk_vs_clip16f"),
        "",
        "### 1.3 分夹爪阶段一致性与 S5 训练集验证",
        "",
        "- **Grasp / Release 细粒度表现（Val `n=23,390`，其中 `grasp_transition=1,978`, `release_transition=2,006`）**：",
        f"  - `G2 Full Cosine` & `G2 z_op Cosine` 几乎重合（Top-1 重合率 **`94.01%`**）：`open_hold` MAE10=`{val['g2_zop_cos']['by_grip_phase']['open_hold']['mae10_top1']:.5f}`、`grasp_transition` MAE10=`{val['g2_zop_cos']['by_grip_phase']['grasp_transition']['mae10_top1']:.5f}`（F1 **`{val['g2_zop_cos']['grasp_phase']['top1_f1_pct']:.1f}%`**）、`release_transition` MAE10=`{val['g2_zop_cos']['by_grip_phase']['release_transition']['mae10_top1']:.5f}`（F1 **`{val['g2_zop_cos']['release_phase']['top1_f1_pct']:.1f}%`**）。",
        f"  - `E19 Reuse Q/K` 在全部阶段均劣于 `G2 z_op Cosine`（`grasp_transition` MAE10=`{val['e19_reuse_qk']['by_grip_phase']['grasp_transition']['mae10_top1']:.5f}`, F1 `{val['e19_reuse_qk']['grasp_phase']['top1_f1_pct']:.1f}%`；`release_transition` MAE10=`{val['e19_reuse_qk']['by_grip_phase']['release_transition']['mae10_top1']:.5f}`, F1 `{val['e19_reuse_qk']['release_phase']['top1_f1_pct']:.1f}%`），但在 Release F1 上仍明显优于 `CLIP-16f`（`93.9%` vs `90.6%`）。",
        f"  - `E19 Reuse Q-Q`（`MAE10=0.00608`, **`PredMSE=0.07945` 全场最低**）与 `K-K`（`MAE10=0.00599`, `PredMSE=0.07955`）均大幅优于交叉 `Q-K`（`MAE10=0.00865`, `PredMSE=0.08025`），说明 `Q-K` 检索退化的主因之一是跨投影不对称边际偏置与 `K` 空间秩压缩。",
        "- **S5 → V100（10,499 查询片段，严格去自身轨迹、零元数据）复核**：结论与 Val 完全一致——`G2 z_op` (`MAE10=0.00519`, `NMAE7=0.02972`, `D_act=0.0599`, `Hit@1=98.1%`) ≈ `G2 Full` (`0.00520`) ≈ `NoReuse z_op` (`0.00533`) ≫ `E19 Reuse Q/K` (`0.00836`, `Hit@1=95.1%`) ≈ `CLIP-16f` (`0.00886`, `Hit@1=94.2%`) ≫ `Reuse K->Q Rev` (`0.02621`, `Hit@1=80.1%`)，上界 `Oracle Action` (`0.00179`)。",
        "- **重要机制洞见——为何 `Oracle Action` 的 Frozen E19 PredMSE 反而是 `0.09034`（Excess `0.01581`, 高出 `G2 Full` 3.1×）？**：因为 E19 `forward_pred` 预测的是双视角 **CLIP 视觉特征变化 `Δv`**，不仅取决于机械臂末端位姿动作，还取决于场景中受操控物体的视觉变化特征。纯动作最近邻可能把“抓蓝色碗”的动作匹配给“抓红色奶油盒”，动作完全一致（`MAE10=0.00181`），但注入冻结视觉预测器后会产生视觉物体外观失配！这也从根本上解释了为什么由视觉预测损失 `L_reuse` 训练的 `Reuse Q/K` 排序偏好**视觉状态变化等价性**而非纯关节动作等价性。",
        "",
        "---",
        "",
        "## 2. 检索分数与实际迁移误差的 Spearman 相关性（视觉迁移 vs 动作迁移双面分离）",
        "",
        "![E25 Spearman Dissociation](outputs/figures/fig2_spearman_transfer_prediction.png)",
        "",
        f"在 `2,000` 条 Val Query × `256` 条完全相同的共享 V100 候选（含各方法 Top-8 并集构成的 Hard Plausible Pool，均值 `{sp['hard_pool_mean_size']}` 条，加随机候选补齐至 `256` 条；总计 `512,000` 对）上计算逐 Query 平均 Spearman 相关系数 `ρ(Score, -Error)`（越高表示高分越准确预测低迁移误差），并在全部 `23,390` 条 Val Query 上计算 Top-1 置信度校准 Spearman：",
        "",
        "| 检索方法 | Full `ρ(-D_act)` | Partial `ρ(-D_act\|v0)` | Full `ρ(-PredMSE)` | Partial `ρ(-PredMSE\|v0)` | Hard `ρ(-D_act)` | Hard `ρ(-PredMSE)` | CrossScene `ρ(-D_act)` | CrossScene `ρ(-PredMSE)` | Top-1 校准 `D_act / ExcessPred` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        _sp_row("g2_full_cos", bold=True),
        _sp_row("g2_zop_cos", bold=True),
        _sp_row("e19_reuse_qk", bold=True),
        _sp_row("noreuse_zop_cos", bold=True),
        _sp_row("clip_16f_cos", bold=True),
        _sp_row("oracle_action", bold=True),
        _sp_row("e19_reuse_kk"),
        _sp_row("e19_reuse_qq"),
        _sp_row("e19_reuse_qk_sym"),
        _sp_row("e19_reuse_kq_rev"),
        _sp_row("clip_4f_cos"),
        _sp_row("g2_zres_cos"),
        "",
        "- **核心发现（极其清晰的双面分离）**：",
        "  1. **预测 Frozen E19 Predictor 视觉迁移误差：`E19 Reuse Q/K`（及 `K-K`）以压倒性优势夺冠**：在 Full M=256 上 `E19 Reuse Q/K` 达到 **`ρ = 0.7798`**（控制 `v0` 后 **`0.7385`**，Cross-Scene **`0.7417`**），大幅超越 `G2 z_op Cosine`（`0.6119` / `0.5203` / `0.5471`）、`NoReuse z_op`（`0.4430` / `0.3281` / `0.3513`）和 `Oracle Action`（`0.2800` / `0.0981` / `0.1678`），而 `E19 Reuse K-K` 更是高达 **`0.8447`**（控制 `v0` 后 **`0.8127`**）。注意 `G2 z_op` 相比 `NoReuse z_op` 亦高出 **`+0.1689`**（Partial `+0.1922`），表明 Reuse 确实强塑了潜空间的前向视觉状态变化几何（其中包含编码器与同训预测器的协同适配）。",
        "  2. **预测真实动作误差与 Top-1 校准：`z_op / Full Cosine` 全面碾压 `E19 Reuse Q/K`**：对动作距离 `-D_act`，`G2 z_op Cosine` 在 Full（`0.4460` vs `0.2900`）、Hard Plausible Top-Pool（**`0.3948` vs `0.1698`**，高 `2.3×`！）和 Top-1 置信度校准（**`0.7828` vs `0.2381`**，Excess PredMSE 校准 **`0.8849` vs `0.1776`**！）上全面胜出。`E19 Reuse Q/K` 在 Hard Pool 上分辨动作细微差异的能力严重不足，且全局边际偏置破坏了跨 Query 置信度校准。",
        "  3. **`CLIP` 暴露强静态场景捷径**：`CLIP-16f` 表面 `Full ρ(-D_act) = 0.4219`，但一旦控制初始场景相似度 `v0`，其 Partial Spearman 立即崩塌至 **`0.0559`**（`CLIP-4f` 仅 `0.0404`），而 `G2 z_op`（`0.2523`）与 `NoReuse z_op`（`0.2593`）高出 **`4.5×`**！",
        "",
        "---",
        "",
        "## 3. Directional Compatibility 深度诊断（`A ← B` vs `B ← A`）",
        "",
        "![E25 Directional Compatibility](outputs/figures/fig3_directional_compatibility.png)",
        "",
        f"针对 `E19 Reuse Q/K` 的非对称评分 `S(A ← B) = q_A · k_B` vs `S(B ← A) = q_B · k_A`，我们在 **`{dc['n_ordered_pairs']:,}`** 组有序跨轨迹对 `(A, B)` 上精确计算双向 Frozen E19 Predictor 误差 `E(A←B), E(B←A)` 与扣除自身难度后的净迁移惩罚 `Excess(A←B), Excess(B←A)`，并将评分不对称量 `ΔS(A,B) = S(A←B) - S(B←A)` 精确正交分解为 **边际节点偏置 `ΔS_marginal = (b_q(A)-b_k(A)) - (b_q(B)-b_k(B))`** 与 **纯成对交互不对称项 `ΔS_pairwise = ΔS - ΔS_marginal`**：",
        "",
        "| 样本切片 | 样本对数 | `mean(\|ΔS\|)` | `corr(S_AB, S_BA)` | `ρ(ΔS, ΔE_raw)` | `ρ(ΔS, ΔE_excess)` | `ρ(ΔS_marginal, ΔE_exc)` | `ρ(ΔS_pairwise, ΔE_exc)` | 方向准确率 (全量) | 方向准确率 (Top-25% `\|ΔS\|`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| 全部有序对 | {sl['all_pairs']['count']:,} | `{sl['all_pairs']['abs_delta_s_mean']:.4f}` | `{sl['all_pairs']['corr_s_ab_vs_s_ba']:.4f}` | `+{sl['all_pairs']['spearman_delta_s_vs_delta_err_raw']:.4f}` | `+{sl['all_pairs']['spearman_delta_s_vs_delta_err_excess']:.4f}` | `+{sl['all_pairs']['spearman_marginal_vs_delta_err_excess']:.4f}` | `+{sl['all_pairs']['spearman_pairwise_vs_delta_err_excess']:.4f}` | {sl['all_pairs']['sign_acc_all_excess_pct']:.1f}% | **{sl['all_pairs']['sign_acc_top25_abs_ds_excess_pct']:.1f}%** (raw {sl['all_pairs']['sign_acc_top25_abs_ds_raw_pct']:.1f}%) |",
        f"| 跨场景 (`v0<0.85`) | {sl['cross_scene_v0_lt_085']['count']:,} | `{sl['cross_scene_v0_lt_085']['abs_delta_s_mean']:.4f}` | `{sl['cross_scene_v0_lt_085']['corr_s_ab_vs_s_ba']:.4f}` | `+{sl['cross_scene_v0_lt_085']['spearman_delta_s_vs_delta_err_raw']:.4f}` | `+{sl['cross_scene_v0_lt_085']['spearman_delta_s_vs_delta_err_excess']:.4f}` | `+{sl['cross_scene_v0_lt_085']['spearman_marginal_vs_delta_err_excess']:.4f}` | `+{sl['cross_scene_v0_lt_085']['spearman_pairwise_vs_delta_err_excess']:.4f}` | {sl['cross_scene_v0_lt_085']['sign_acc_all_excess_pct']:.1f}% | **{sl['cross_scene_v0_lt_085']['sign_acc_top25_abs_ds_excess_pct']:.1f}%** |",
        f"| **Reuse Q/K Top-1 对** | {sl['e19_reuse_qk_top1_pairs']['count']:,} | `{sl['e19_reuse_qk_top1_pairs']['abs_delta_s_mean']:.4f}` | `{sl['e19_reuse_qk_top1_pairs']['corr_s_ab_vs_s_ba']:.4f}` | `+{sl['e19_reuse_qk_top1_pairs']['spearman_delta_s_vs_delta_err_raw']:.4f}` | **`+{sl['e19_reuse_qk_top1_pairs']['spearman_delta_s_vs_delta_err_excess']:.4f}`** | `+{sl['e19_reuse_qk_top1_pairs']['spearman_marginal_vs_delta_err_excess']:.4f}` | **`+{sl['e19_reuse_qk_top1_pairs']['spearman_pairwise_vs_delta_err_excess']:.4f}`** | {sl['e19_reuse_qk_top1_pairs']['sign_acc_all_excess_pct']:.1f}% | **{sl['e19_reuse_qk_top1_pairs']['sign_acc_top25_abs_ds_excess_pct']:.1f}%** |",
        f"| **高兼容对 (`S_sym≥0.70`)** | {sl['high_compat_s_sym_ge_070']['count']:,} | `{sl['high_compat_s_sym_ge_070']['abs_delta_s_mean']:.4f}` | `{sl['high_compat_s_sym_ge_070']['corr_s_ab_vs_s_ba']:.4f}` | `+{sl['high_compat_s_sym_ge_070']['spearman_delta_s_vs_delta_err_raw']:.4f}` | **`+{sl['high_compat_s_sym_ge_070']['spearman_delta_s_vs_delta_err_excess']:.4f}`** | `{sl['high_compat_s_sym_ge_070']['spearman_marginal_vs_delta_err_excess']:+.4f}` | **`+{sl['high_compat_s_sym_ge_070']['spearman_pairwise_vs_delta_err_excess']:.4f}`** | {sl['high_compat_s_sym_ge_070']['sign_acc_all_excess_pct']:.1f}% | **{sl['high_compat_s_sym_ge_070']['sign_acc_top25_abs_ds_excess_pct']:.1f}%** (raw {sl['high_compat_s_sym_ge_070']['sign_acc_top25_abs_ds_raw_pct']:.1f}%) |",
        "",
        "- **方向兼容性核心洞见（双重结构）**：",
        f"  1. **训练方向绝不可互换**：用训练方向 `A←B`（`q_A · k_B`）检索时 Top-1 MAE10=`0.00865`、Compat Hit@1=`94.7%`；一旦反转为 `B←A`（`k_A · q_B`），MAE10 暴涨 `3.08×` 至 `0.02661`、Compat Hit@1 暴跌 `-15.28 pp` 至 `79.5%`、Hard Pool 动作 Spearman 甚至跌成负值（`-0.1894`）！同时在 2,000 Val 内部互检中，`E19 Reuse Q/K` 的互为 Top-1 互惠率仅 **`{rec['e19_reuse_qk']['mutual_top1_pct']:.1f}%`**（vs 对称 `G2 z_op Cosine` **`{rec['g2_zop_cos']['mutual_top1_pct']:.1f}%`**）。",
        f"  2. **全局由边际 Hub 偏置主导，高兼容区内由真实成对方向性主导**：在全部 128k 随机/混合对中，边际节点偏置 `ΔS_marginal` 解释了 **`{100.0*mb['r2_marginal_linear']:.1f}%`** 的 `ΔS` 方差（且 Key 边际吸引力 `b_k` 与 `self_pred_mse` 强相关 `ρ = +{mb['corr_bk_with_self_pred_mse']:.4f}`，说明某些通用 Donor 片段充当“万金油 Key Hub”，这正是大库 Top-1 精度退化的根因）；**但在真正行为接近的高兼容对（`S_sym ≥ 0.70`）中，边际偏置的相关性归零（`-0.0431`），而纯成对交互项 `ΔS_pairwise` 跃升至 `ρ = +0.4410`，Top-25% 方向判定准确率高达 `79.3%`（vs 50% 随机）**！",
        "",
        "---",
        "",
        "## 4. 潜空间几何审计、Preserve-Res 子空间控制与 Phase C 门控验证",
        "",
        "![E25 Geometry, Subspace and Phase C Gate](outputs/figures/fig4_geometry_subspace_and_gate.png)",
        "",
        "### 4.1 有效秩（`erank`）与跨场景行为分离度（500k Val 跨轨迹对）",
        "",
        f"- **有效秩（10,000 Val 片段）**：`G2 Full` (`3072D` `erank={er['g2_full_3072d']}`, `z_op` `{er['g2_zop_1536d']}`, `z_res` `{er['g2_zres_1536d']}`) 与 `G2-NoReuse` (`Full {er['noreuse_full_3072d']}`, `z_op {er['noreuse_zop_1536d']}`, `z_res {er['noreuse_zres_1536d']}`) 的主干秩结构几乎一致；而 `E19 Reuse` 的 256D 投影呈现强烈非对称压缩：**`Q` 保持 `erank = {er['g2_reuse_q_256d']}`，而 `K` 被剧烈压扁至 `erank = {er['g2_reuse_k_256d']}`（压缩 `3.6×`）**。",
        f"- **跨场景同行为（`cross-layout, v0<0.85, D_act≤0.50, same_gp`, `n={bos['n_xscene_same_beh']:,}`）vs 同场景异行为（`v0≥0.85, D_act≥0.65`, `n={bos['n_sscene_diff_beh']}`）分离度**：",
        f"  - `E19 Reuse Q/K`: **`AUROC = {bos['reps']['e19_reuse_qk']['auroc']:.4f}`, Cohen's `d = {bos['reps']['e19_reuse_qk']['cohen_d']:+.4f}`**（全场最高抗场景干扰能力）",
        f"  - `G2 Full z_op Cosine`: **`AUROC = {bos['reps']['g2_zop_cos']['auroc']:.4f}`, `d = {bos['reps']['g2_zop_cos']['cohen_d']:+.4f}`**（明显优于 `G2-NoReuse z_op` 的 `AUROC = {bos['reps']['noreuse_zop_cos']['auroc']:.4f}`, `d = {bos['reps']['noreuse_zop_cos']['cohen_d']:+.4f}`）",
        f"  - `z_res` 均强烈偏向静态场景（`G2 z_res AUROC = {bos['reps']['g2_zres_cos']['auroc']:.4f}`, `NoReuse z_res {bos['reps']['noreuse_zres_cos']['auroc']:.4f}`；原始 `CLIP v0` 为 `0.0000`）。",
        "",
        "### 4.2 `G2 Preserve-Res` 子空间控制（解释为何 `z_op` 在 `G2 Full` 上与 `Full` 几乎相等）",
        "",
        f"在 `G2 Full` 中 `z_op` 占 `{se_g2['z_op_energy_frac_pct']:.2f}%` 能量，因此 `Full Cosine` 天然等同于 `z_op Cosine`（3k Val 内部自检：`Full MAE10={pr['g2_full_val3k']['mae10_top1']:.5f}` vs `z_op {pr['g2_zop_val3k']['mae10_top1']:.5f}`）。但在 E19 未压缩 `z_res` 的 **`G2 Preserve-Res`**（`z_op` 仅占 `{pr['z_op_energy_frac_pct']:.1f}%` 能量、`z_res` 占 `{100.0-pr['z_op_energy_frac_pct']:.1f}%`）上：**`z_op` 检索（`MAE10={pr['preserve_res_zop']['mae10_top1']:.5f}, D_act={pr['preserve_res_zop']['d_act_top1']:.4f}`）显著优于 `Full`（`{pr['preserve_res_full']['mae10_top1']:.5f}, {pr['preserve_res_full']['d_act_top1']:.4f}`, 降错 `-8.6%`）与 `z_res`（`{pr['preserve_res_zres']['mae10_top1']:.5f}`）**。这证明行为检索信号本质上集中于 `z_op`，`G2 Full` 上二者持平仅因 `z_res` 已被范数压扁。",
        "",
        "### 4.3 零训练 Frozen E24-B1 策略反事实验证与 Phase C 门控判定",
        "",
        "不重新训练策略，直接将各方法检索到的零元数据 Top-8 局部片段接入冻结的 `E24 B1` 策略（`n=1,024`, `val_seed=12345`）：",
        "",
        "| 替换检索方法 | Frozen B1 `cross_mse10` ↓ | 较 `G2 Full Cosine` Δ | Grip Acc ↑ | Reader `aug_w` | Wrong / NoDemo Ratio ↑ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    ref_mse = fb1["g2_full_cos"]["cross_mse10"]
    for mk in (
        "oracle_action",
        "noreuse_zop_cos",
        "noreuse_full_cos",
        "g2_zop_cos",
        "g2_full_cos",
        "e19_reuse_qk",
        "e19_reuse_qk_sym",
        "clip_16f_cos",
        "e19_reuse_kq_rev",
        "random_v100",
    ):
        r = fb1[mk]
        dm = r["cross_mse10"] - ref_mse
        lines.append(
            f"| {r['display_name']} | `{r['cross_mse10']:.6f}` | `{dm:+.6f}` | {r['cross_grip_acc_pct']:.2f}% | "
            f"{r['aug_attn_mass_pct']:.2f}% | {r['wrong_demo_ratio']:.3f}x / {r['no_demo_ratio']:.3f}x |"
        )

    lines.extend(
        [
            "",
            "> **Phase C 门控正式判定：不执行 Phase C 闭环重训（`GATE = NOT TRIGGERED`）**。",
            "> 依据：(1) `E19 Reuse Q/K` 在离线动作检索全部指标（`MAE10 +58.7%`, `Norm-MAE7 +53.4%`, `Compat Hit@1 -3.04 pp`）、Top-1 Predictor 误差（`+0.00064`）与冻结 B1 策略验证集（`0.011963` vs `0.011949`）上均**显著劣于**既有 E24-B1 所用的 `G2 Full Cosine`；(2) `G2 Full z_op Cosine` 与 `G2 Full Cosine` 的 Top-1 重合率高达 `94.01%`（`ΔMAE10 = -0.000002, p=0.715`, Frozen B1 Val MSE 仅差 `-0.000002`），不存在可望转化为显著闭环差异的实质优势；(3) `G2 Full` vs `G2-NoReuse` 检索对照已在 E24-C 中以完整闭环验证（`63.24%` vs `62.53%`, `p=0.5615`）。按 E25 实验纪律，此处明确停止于 Phase A/B 并诚实保留上述正负结果。",
            "",
            "---",
            "",
            "## 5. 五大核心问题最终回答",
            "",
            "1. **Reuse 是否改变了 Latent Space 的行为几何结构？**",
            "   - **是，但改变主要发生在「跨场景视觉状态变化迁移几何与抗场景干扰分离度」上，而非「大规模库 Top-1 局部动作近邻几何」上。** 对比严格单变量消融 `G2 Full` vs `G2-NoReuse`：Reuse 将「跨场景同行为 vs 同场景异行为」分离度从 `AUROC=0.5086 (d=+0.037)` 提升至 `0.5580 (d=+0.209)`（`Reuse Q/K` 更达 `0.6257, d=+0.487`），并将与 Frozen E19 前向预测误差的排序相关性从 `ρ=0.4430` 大幅推升至 `0.6119`（Partial `0.3281 → 0.5203`）。然而，在 210,701 片段稠密库上做 Top-1/Top-8 局部动作最近邻检索时，`CV-Geo + CompactLAM` 已主导局部动作度量，使 `G2 Full z_op` 与 `G2-NoReuse z_op` 统计持平（`MAE10 0.00545 vs 0.00547, p=0.555`；Top-1 重合 `80.51%`）。",
            "2. **`z_op` 是否比完整 latent 更适合检索？**",
            "   - **本质上是的（行为信息集中于 `z_op`，`z_res` 偏向场景且 MAE 差 `+17.1%`），但在 Compact Manifold `G2 Full` 上二者几乎等价。** 原因在于 `G2 Full` 已通过 L2 正则将 `z_res` 压至仅占总能量的 `1.08%`，故 `Full Cosine` 实际上已是 `98.9%` 的 `z_op Cosine`（Top-1 重合 `94.01%`，Top-1 MAE10 无差异 `p=0.715`，Top-8 仅微弱改善 `-0.19%`）。在未压缩 `z_res` 的 `G2 Preserve-Res` 对照中（`z_op` 仅占 `27.6%` 能量），仅用 `z_op` 检索比完整 latent 显著降错 **`-8.6%`**。实务上，仅用 `z_op` 可在零精度损失下将检索索引显存与计算量直接减半（`1536D` vs `3072D`）。",
            "3. **Learned Reuse Score (`E19 Reuse Q/K`) 是否优于普通 Cosine？**",
            "   - **明确为「否」（关键负结果）。** 在全部动作检索与阶段一致指标上，`E19 Reuse Q/K` 显著劣于普通 `G2 z_op / Full Cosine`（Top-1 MAE10 `0.00865` vs `0.00545` 差 `+58.7% ★`，Norm-MAE7 差 `+53.4% ★`，Compat Hit@1 低 `-3.04 pp ★`，Top-1 E19 PredMSE 亦略差 `0.08025 vs 0.07961`）。机理诊断证明其退化源于：(a) `k_proj` 发生 `3.6×` 低秩压缩（`erank=32.4`），(b) `B=256` 软混合训练 + 列均衡正则引入了强全局边际节点偏置（解释 `67.7%` 的 `ΔS` 方差）和更高 Hubness（`Gini=0.932`），在放大 `823×` 至 `210,701` 库时损害精细 Top-1 动作分辨率。",
            "4. **Reuse 是否能更准确预测真实行为迁移收益？**",
            "   - **取决于「迁移收益」的定义，呈现尖锐的双面分离：**",
            "     - 若指 **Frozen E19 Forward Predictor 的视觉状态变化跨场景迁移误差**：**是**——`E19 Reuse Q/K` 全局排序 `ρ = 0.7798`（控制 `v0` 后 `0.7385`）大幅领先 `G2 z_op Cosine` (`0.6119`) 与 `NoReuse z_op` (`0.4430`)，且其非对称方向性高度真实（正向 `A←B` 胜反向 `B←A` `3.08×`，高兼容对纯成对交互项方向判定准确率 **`79.3%`**）。",
            "     - 若指 **机器人实际动作迁移误差（`D_act / MAE10`）与下游策略动作预测收益**：**否**——`G2 z_op / Full Cosine` 在 Hard Plausible Top-Pool 动作排序（`ρ=0.3948 vs 0.1698`）、Top-1 置信度校准（`0.7828 vs 0.2381`）及 Frozen B1 策略 DDIM MSE（`0.011947 vs 0.011963`）上均显著优于 `E19 Reuse Q/K`；同时 `Oracle Action`（`0.011834`）显示唯有进一步贴近真实动作空间（而非视觉 delta 空间）才能进一步压低策略误差。",
            "5. **检索优势能否转化为闭环 ICL 收益？**",
            "   - **在现有冻结 E19 Reuse Q/K 与 `z_op` 设定下，离线阶段未形成可转化为闭环增益的新优势，故 Phase C 闭环验证未触发。** 结合 E24-C 既有闭环证据与本实验冻结 B1 验证：从纯视觉 `CLIP` 跨越到行为潜空间 `Cosine` 确实带来显著闭环跃升（E24-C: `58.66% → 63.24%, +4.59 pp ★`），但 `G2 Full Cosine` vs `G2-NoReuse Cosine` 闭环无显著差异（`63.24% vs 62.53%, p=0.56`），而 `E19 Reuse Q/K` 在离线动作匹配和冻结 B1 读出上均弱于 `G2 Full Cosine`。若未来希望将 Reuse 关系头真正用于大规模零训练行为检索，必须消除 `K` 端秩坍缩与全局边际 Hub 偏置，并将训练目标从大温度软混合视觉 delta 改为适配大库的尖锐 Top-1/度量校准目标（例如结合极少量动作锚定，如 E23 所示）。",
            "",
            "---",
            "",
            "## 6. 产物清单",
            "",
            "- 代码：`exp/e25/__init__.py`, `exp/e25/audit.py`, `exp/e25/phase_a_retrieval.py`, `exp/e25/phase_b_eval.py`, `exp/e25/generate_report.py`",
            "- 单元测试：`exp/e25/tests/test_e25_offline.py`（`3 passed`）",
            "- 审计与数据产物：`exp/e25/outputs/diagnostics/checkpoint_and_code_audit.json`, `exp/e25/outputs/phase_a/phase_a_tables_summary.json`, `exp/e25/outputs/phase_a/tables/*.pt`, `exp/e25/outputs/phase_b/phase_b_diagnostics.json`, `exp/e25/outputs/phase_b/phase_b_val_summary.csv`",
            "- 图表：`exp/e25/outputs/figures/fig1_phase_a_retrieval_quality.png`, `fig2_spearman_transfer_prediction.png`, `fig3_directional_compatibility.png`, `fig4_geometry_subspace_and_gate.png`",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    _setup_style()
    E25_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    audit = json.loads((E25_DIAG_DIR / "checkpoint_and_code_audit.json").read_text())
    pa = json.loads((E25_PHASE_A_DIR / "phase_a_tables_summary.json").read_text())
    pb = json.loads((E25_PHASE_B_DIR / "phase_b_diagnostics.json").read_text())

    plot_fig1_retrieval_quality(pb, E25_FIGURES_DIR / "fig1_phase_a_retrieval_quality.png")
    plot_fig2_spearman_dissociation(pb, E25_FIGURES_DIR / "fig2_spearman_transfer_prediction.png")
    plot_fig3_directional_compatibility(pb, E25_FIGURES_DIR / "fig3_directional_compatibility.png")
    plot_fig4_geometry_and_gate(audit, pb, E25_FIGURES_DIR / "fig4_geometry_subspace_and_gate.png")

    report_md = generate_markdown_report(audit, pa, pb)
    report_path = E25_ROOT / "REPORT.md"
    report_path.write_text(report_md)
    (E25_PHASE_B_DIR.parent / "REPORT.md").write_text(report_md)
    print(f"[E25 Report] Generated 4 figures and {report_path} ({len(report_md)} chars)", flush=True)


if __name__ == "__main__":
    main()
