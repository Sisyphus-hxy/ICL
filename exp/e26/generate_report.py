"""E26 Publication-Grade Figures & Final Scientific Report Generator.

Reads verified results from:
  - `exp/e26/outputs/cache/s5_compat_mining_stats.json`
  - `exp/e26/outputs/models/all_runs_cal_val_summary.json` (and individual train_summary.json)
  - `exp/e26/outputs/eval/e26_offline_results.json`

Generates:
  - `exp/e26/outputs/figures/fig1_core_retrieval_and_ablations.png`
  - `exp/e26/outputs/figures/fig2_spearman_pareto_and_hard_negatives.png`
  - `exp/e26/outputs/figures/fig3_rank_hubness_and_directionality.png`
  - `exp/e26/outputs/figures/fig4_frozen_b1_gate_and_tradeoff.png`
  - `exp/e26/REPORT.md`
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/e26_mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import (
    E26_CACHE_DIR,
    E26_EVAL_DIR,
    E26_FIGURES_DIR,
    E26_MODELS_DIR,
    E26_ROOT,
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


def plot_fig1_core_retrieval(res: Dict[str, Any], out_path: Path) -> None:
    """Fig 1: Core 5 + Key E26 Ablations on Top-1/Top-8 MAE10, Contact Agreement, PredMSE & Gini."""
    val = res["val_retrieval_metrics"]
    keys = [
        "g2_full_cos",
        "g2_zop_cos",
        "e19_reuse_qk",
        "e26_compat",
        "e26_dir_cal",
        "e26_sym",
        "e26_action_only",
        "e26_no_reg",
        "oracle_action",
    ]
    labels = [
        "G2 Full\nCosine",
        "G2 z_op\nCosine",
        "E19 Raw\nQ/K",
        "E26 Full\n(Directed)",
        "E26 Dir-Cal\n(Bounded)",
        "E26 Sym\n(Pq=Pk)",
        "E26 Action\nOnly",
        "E26 No-Reg\n(lam_reg=0)",
        "Oracle\nAction",
    ]
    colors = [
        "#4C78A8",
        "#72B7B2",
        "#E45756",
        "#F58518",
        "#EECA3B",
        "#54A24B",
        "#B279A2",
        "#FF9DA6",
        "#9D755D",
    ]

    x = np.arange(len(keys))
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.8))

    # (a) Top-1 & Top-8 MAE10
    ax = axes[0, 0]
    w = 0.38
    m1 = [val[k]["mae10_top1"] for k in keys]
    m8 = [val[k]["mae10_top8_mean"] for k in keys]
    ax.bar(x - w / 2, m1, width=w, color=colors, edgecolor="#222", linewidth=0.6, label="Top-1 MAE10")
    ax.bar(x + w / 2, m8, width=w, color=colors, alpha=0.45, edgecolor="#222", linewidth=0.6, hatch="//", label="Top-8 Mean MAE10")
    ax.axhline(val["g2_full_cos"]["mae10_top1"], color="#4C78A8", ls=":", lw=1.2)
    for i, v in enumerate(m1):
        ax.text(i - w / 2, v + 0.00025, f"{v:.4f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("16-Step 10D Action MAE ↓")
    ax.set_title("(a) Action Retrieval Error (Top-1 & Top-8 on 210k V100 Bank)")
    ax.set_ylim(0, max(m8) * 1.18)
    ax.legend(frameon=False, fontsize=8.5)

    # (b) Physical Contact State & Interaction-Geometry Compatibility
    ax = axes[0, 1]
    ct = [val[k]["contact_and_geometry"]["same_contact_top1_pct"] for k in keys]
    geo = [val[k]["contact_and_geometry"]["geo_contact_compat_top1_pct"] for k in keys]
    ax.bar(x - w / 2, ct, width=w, color=colors, edgecolor="#222", linewidth=0.6, label="7-Class Contact Agreement (%)")
    ax.bar(x + w / 2, geo, width=w, color=colors, alpha=0.45, edgecolor="#222", linewidth=0.6, hatch="..", label="Contact + Interaction Geo OK (%)")
    for i, (vc, vg) in enumerate(zip(ct, geo)):
        ax.text(i - w / 2, vc + 0.35, f"{vc:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Top-1 Compatibility (%) ↑")
    ax.set_title("(b) Physical Contact & Interaction-Geometry Compatibility")
    ax.set_ylim(80, 102.5)
    ax.legend(frameon=True, framealpha=0.90, edgecolor="#ddd", fontsize=8.5, loc="lower left")

    # (c) Frozen E19 Predictor Cross-Demo MSE
    ax = axes[1, 0]
    pm = [val[k]["e19_predictor"]["pred_mse_top1"] for k in keys]
    bars = ax.bar(x, pm, color=colors, edgecolor="#222", linewidth=0.7)
    ax.axhline(val["g2_full_cos"]["e19_predictor"]["pred_mse_top1"], color="#4C78A8", ls=":", lw=1.2)
    for b, v in zip(bars, pm):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.00025, f"{v:.5f}", ha="center", va="bottom", fontsize=7.5, rotation=0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Frozen E19 Forward Pred MSE ↓")
    ax.set_title("(c) Cross-Demo Visual State-Change Transfer Error (Top-1)")
    ax.set_ylim(0.077, 0.0925)

    # (d) Hubness Gini (Top-1) & Cross-Scene Compat Hit@1
    ax = axes[1, 1]
    gini = [val[k]["hubness"]["gini_top1"] for k in keys]
    bars = ax.bar(x, gini, color=colors, edgecolor="#222", linewidth=0.7)
    ax.axhline(val["g2_full_cos"]["hubness"]["gini_top1"], color="#4C78A8", ls=":", lw=1.2, label="G2 Full Cosine (0.9180)")
    ax.axhline(val["e19_reuse_qk"]["hubness"]["gini_top1"], color="#E45756", ls="--", lw=1.1, label="E19 Raw Q/K (0.9320)")
    for b, v in zip(bars, gini):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0008, f"{v:.4f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("V100 Bank Hub Gini (Top-1) ↓")
    ax.set_title("(d) Retrieval Hubness on 210,701 V100 Bank")
    ax.set_ylim(0.905, 0.955)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle("E26 Offline Retrieval Quality Across Core Methods & Controlled Ablations (Val n=23,390 → V100 210,701)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig2_spearman_and_hn(res: Dict[str, Any], out_path: Path) -> None:
    """Fig 2: Action-vs-Visual Transfer Pareto Frontier & 3-Class Hard Negative AUROCs."""
    sp = res["within_query_spearman"]["methods"]
    hn = res["geometry_and_separation"]["val_hard_negative_separation_250k_pairs"]["methods"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))

    # Left: Pareto frontier Full rho(-D_act) vs Full rho(-PredMSE)
    pts = [
        ("g2_full_cos", "G2 Full Cos", "#4C78A8", "o", (-10, 8)),
        ("e19_reuse_qk", "E19 Raw Q/K", "#E45756", "X", (8, -4)),
        ("e26_high_reuse", "E26 High-Reuse\n(lam_r=1.0)", "#72B7B2", "s", (-10, 16)),
        ("e26_compat", "E26 Full\n(lam_r=0.25)", "#F58518", "*", (12, 8)),
        ("e26_dir_cal", "E26 Dir-Cal", "#EECA3B", "D", (-54, -18)),
        ("e26_sym", "E26 Sym", "#54A24B", "^", (-46, 5)),
        ("e26_no_reuse", "E26 No-Reuse\n(lam_r=0)", "#9D755D", "v", (10, -20)),
        ("e26_action_only", "E26 Action-Only", "#B279A2", "P", (8, -4)),
        ("e26_no_reg", "E26 No-Reg", "#FF9DA6", "p", (-18, 10)),
        ("oracle_action", "Oracle Action", "#333333", "h", (-65, 8)),
    ]
    for k, lbl, col, mk, ofs in pts:
        rx = sp[k]["full_m256"]["rho_neg_d_act"]
        ry = sp[k]["full_m256"]["rho_neg_pred_mse"]
        sz = 190 if k == "e26_compat" else 95
        ax1.scatter(rx, ry, s=sz, c=col, marker=mk, edgecolors="#111", linewidths=0.8, zorder=4)
        ax1.annotate(lbl, (rx, ry), textcoords="offset points", xytext=ofs, fontsize=8.5, fontweight=("bold" if k in ("e26_compat", "g2_full_cos", "e19_reuse_qk") else "normal"))

    # Connect lambda_reuse sweep trajectory: Action-Only -> No-Reuse -> Full -> High-Reuse -> E19 Q/K
    traj_k = ["e26_action_only", "e26_no_reuse", "e26_compat", "e26_high_reuse", "e19_reuse_qk"]
    tx = [sp[k]["full_m256"]["rho_neg_d_act"] for k in traj_k]
    ty = [sp[k]["full_m256"]["rho_neg_pred_mse"] for k in traj_k]
    ax1.plot(tx, ty, ls="--", color="#666", lw=1.2, alpha=0.75, zorder=2, label="Reuse Weight Sweep Trajectory")
    ax1.set_xlabel("Action Transfer Ranking Spearman ρ(Score, -D_act) ↑")
    ax1.set_ylabel("Visual State-Change Ranking Spearman ρ(Score, -PredMSE) ↑")
    ax1.set_title("(a) Action vs Visual State-Change Transfer Frontier (2,000 Val × 256)")
    ax1.set_xlim(0.24, 1.05)
    ax1.set_ylim(0.24, 0.84)
    ax1.legend(frameon=False, loc="lower left", fontsize=8.5)

    # Right: 3-Class Hard Negative AUROC on 250k Val pairs
    mkeys = ["g2_full_cos", "e19_reuse_qk", "e26_compat", "e26_dir_cal", "e26_sym", "e26_action_only", "e26_no_reg"]
    mlbls = ["G2 Full\nCos", "E19 Raw\nQ/K", "E26 Full", "E26\nDir-Cal", "E26 Sym", "E26 Act\nOnly", "E26\nNo-Reg"]
    x = np.arange(len(mkeys))
    w = 0.26
    h1 = [hn[k]["auroc_pos_vs_hn1_same_scene_diff_op"] for k in mkeys]
    h2 = [hn[k]["auroc_pos_vs_hn2_vis_sim_opp_dir"] for k in mkeys]
    h3 = [hn[k]["auroc_pos_vs_hn3_act_sim_geo_conflict"] for k in mkeys]
    ax2.bar(x - w, h1, width=w, color="#4C78A8", edgecolor="#222", lw=0.6, label="HN1: Same-Scene Diff-Op")
    ax2.bar(x, h2, width=w, color="#F58518", edgecolor="#222", lw=0.6, label="HN2: Vis-Sim Opposite-Dir")
    ax2.bar(x + w, h3, width=w, color="#54A24B", edgecolor="#222", lw=0.6, label="HN3: Act-Sim Phase/Geo Conflict")
    for i in range(len(mkeys)):
        ax2.text(i - w, h1[i] + 0.01, f"{h1[i]:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax2.text(i, h2[i] + 0.01, f"{h2[i]:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax2.text(i + w, h3[i] + 0.01, f"{h3[i]:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(mlbls, fontsize=8.8)
    ax2.set_ylabel("Pairwise Separation AUROC (Cross-Scene Pos vs Hard Neg) ↑")
    ax2.set_title("(b) Held-Out Val Hard-Negative Separation (250k Pairs)")
    ax2.set_ylim(0.45, 1.13)
    ax2.axhline(0.50, color="#888", ls=":", lw=1.0)
    ax2.legend(frameon=True, framealpha=0.90, edgecolor="#ddd", fontsize=8.2, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig3_rank_and_directionality(res: Dict[str, Any], out_path: Path) -> None:
    """Fig 3: Effective Rank Recovery, Marginal Hub Bias Elimination, and Directional Compatibility."""
    er = res["geometry_and_separation"]["effective_ranks_10k_val"]
    dc = res["directional_compatibility"]["methods"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # (a) Effective Rank (Q vs K)
    ax = axes[0]
    m_lbls = ["G2 z_op\n(1536D)", "E19 Raw\nQ/K", "E26 Full\n(w/ L_reg)", "E26\nDir-Cal", "E26 Sym", "E26\nNo-Reg"]
    eq = [er["g2_zop_1536d"], er["e19_reuse_q_256d"], er["e26_compat_hq_512d"], er["e26_dir_cal_hq_512d"], er["e26_sym_hq_512d"], er["e26_no_reg_hq_512d"]]
    ek = [er["g2_zop_1536d"], er["e19_reuse_k_256d"], er["e26_compat_hk_512d"], er["e26_dir_cal_hk_512d"], er["e26_sym_hk_512d"], er["e26_no_reg_hk_512d"]]
    x = np.arange(len(m_lbls))
    w = 0.36
    ax.bar(x - w / 2, eq, width=w, color="#4C78A8", edgecolor="#222", lw=0.6, label="Query Projection h_A")
    ax.bar(x + w / 2, ek, width=w, color="#F58518", edgecolor="#222", lw=0.6, label="Key Projection h_B")
    for i, (vq, vk) in enumerate(zip(eq, ek)):
        ax.text(i - w / 2, vq + 1.8, f"{vq:.0f}", ha="center", va="bottom", fontsize=7.8)
        ax.text(i + w / 2, vk + 1.8, f"{vk:.0f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=8.5)
    ax.set_ylabel("Effective Rank exp(H(p)) ↑")
    ax.set_title("(a) Projection Effective Rank (10k Val)")
    ax.set_ylim(0, 138)
    ax.legend(frameon=False, fontsize=8.5)

    # (b) Marginal Hub Bias Fraction R^2_marginal
    ax = axes[1]
    dkeys = ["e19_reuse_qk", "e26_no_reg", "e26_compat", "e26_no_reuse", "e26_high_reuse", "e26_dir_cal"]
    dlbls = ["E19 Raw\nQ/K", "E26\nNo-Reg", "E26 Full", "E26\nNo-Reuse", "E26 High\nReuse", "E26\nDir-Cal"]
    r2m = [100.0 * dc[k]["r2_marginal_linear"] for k in dkeys]
    cols_b = ["#E45756", "#FF9DA6", "#F58518", "#9D755D", "#72B7B2", "#EECA3B"]
    bars = ax.bar(np.arange(len(dkeys)), r2m, color=cols_b, edgecolor="#222", lw=0.7)
    for b, v in zip(bars, r2m):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(np.arange(len(dkeys)))
    ax.set_xticklabels(dlbls, fontsize=8.5)
    ax.set_ylabel("Marginal Bias Share R²_marginal (%) ↓")
    ax.set_title("(b) Asymmetry Explained by Marginal Hub Bias")
    ax.set_ylim(0, 78)

    # (c) Directional Sign Accuracy (Top-25% |ΔS|) & Pairwise rho
    ax = axes[2]
    dkeys_c = ["e19_reuse_qk", "e26_compat", "e26_dir_cal", "e26_no_reuse", "e26_no_reg"]
    dlbls_c = ["E19 Raw\nQ/K", "E26 Full", "E26\nDir-Cal", "E26\nNo-Reuse", "E26\nNo-Reg"]
    xc = np.arange(len(dkeys_c))
    acc_hi = [dc[k]["slices"]["high_compat_s_sym_ge_070"]["sign_acc_top25_exc_pct"] for k in dkeys_c]
    acc_t1 = [dc[k]["slices"]["top1_retrieved_pairs"]["sign_acc_top25_exc_pct"] for k in dkeys_c]
    ax.bar(xc - w / 2, acc_hi, width=w, color="#54A24B", edgecolor="#222", lw=0.6, label="High-Compat Pairs (S≥0.70)")
    ax.bar(xc + w / 2, acc_t1, width=w, color="#4C78A8", edgecolor="#222", lw=0.6, label="Top-1 Retrieved Pairs")
    ax.axhline(50.0, color="#888", ls=":", lw=1.1, label="Random Chance (50%)")
    for i, (vh, vt) in enumerate(zip(acc_hi, acc_t1)):
        ax.text(i - w / 2, vh + 0.8, f"{vh:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + w / 2, vt + 0.8, f"{vt:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xc)
    ax.set_xticklabels(dlbls_c, fontsize=8.5)
    ax.set_ylabel("Direction Sign Accuracy (Top-25% |ΔS|, %) ↑")
    ax.set_title("(c) Genuine Directional Transfer Accuracy (A←B vs B←A)")
    ax.set_ylim(45, 101)
    ax.legend(frameon=True, framealpha=0.90, edgecolor="#ddd", fontsize=8.0, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4_gate_and_calibration(res: Dict[str, Any], out_path: Path) -> None:
    """Fig 4: Frozen E24-B1 Policy Readout (Closed-Loop Gate) & Top-1 Score Calibration Diagnosis."""
    b1 = res["frozen_b1_policy_val"]
    val = res["val_retrieval_metrics"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.0))

    # Left: Frozen E24-B1 Policy cross_mse10
    keys = [
        "oracle_action",
        "g2_zop_cos",
        "e19_reuse_qk",
        "g2_full_cos",
        "e26_sym",
        "e26_action_only",
        "e26_compat",
        "e26_dir_cal",
        "e26_high_reuse",
        "e26_no_reuse",
    ]
    lbls = [
        "Oracle Action\n(Upper Bound)",
        "G2 z_op Cos",
        "E19 Raw Q/K",
        "G2 Full Cos\n(E24-B1 Base)",
        "E26 Sym",
        "E26 Act-Only",
        "E26 Full",
        "E26 Dir-Cal",
        "E26 High-Reuse",
        "E26 No-Reuse",
    ]
    mses = [b1[k]["cross_mse10"] for k in keys]
    cols = [
        "#9D755D",
        "#72B7B2",
        "#E45756",
        "#4C78A8",
        "#54A24B",
        "#B279A2",
        "#F58518",
        "#EECA3B",
        "#72B7B2",
        "#BAB0AC",
    ]
    y = np.arange(len(keys))
    bars = ax1.barh(y, mses, color=cols, edgecolor="#222", lw=0.6)
    ax1.axvline(b1["g2_full_cos"]["cross_mse10"], color="#4C78A8", ls="--", lw=1.2)
    for b, v in zip(bars, mses):
        ax1.text(v + 0.000004, b.get_y() + b.get_height() / 2, f"{v:.6f}", va="center", ha="left", fontsize=8.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Frozen E24-B1 Policy Val Cross-MSE10 (n=1,024, val_seed=12345) ↓")
    ax1.set_title("(a) Frozen E24-B1 Counterfactual Readout (Gate = SKIP)")
    ax1.set_xlim(0.01178, 0.01207)

    # Right: Top-1 Calibration Spearman diagnosis (why unbounded skew broke calibration and how bounding fixed it)
    ckeys = ["g2_full_cos", "e19_reuse_qk", "e26_compat", "e26_dir_cal", "e26_sym", "e26_action_only", "oracle_action"]
    clbls = ["G2 Full\nCos", "E19 Raw\nQ/K", "E26 Full\n(a=0.149)", "E26 Dir-Cal\n(a≤0.03)", "E26 Sym\n(a=0)", "E26 Act\nOnly", "Oracle\nAction"]
    x = np.arange(len(ckeys))
    w = 0.36
    cd = [val[k]["top1_calibration_spearman"]["score_vs_neg_d_act"] for k in ckeys]
    cp = [val[k]["top1_calibration_spearman"]["score_vs_neg_excess_pred_mse"] for k in ckeys]
    ax2.bar(x - w / 2, cd, width=w, color="#4C78A8", edgecolor="#222", lw=0.6, label="Top-1 Calib ρ(Score, -D_act)")
    ax2.bar(x + w / 2, cp, width=w, color="#F58518", edgecolor="#222", lw=0.6, label="Top-1 Calib ρ(Score, -ExcessPredMSE)")
    for i, (vd, vp) in enumerate(zip(cd, cp)):
        ax2.text(i - w / 2, vd + 0.015, f"{vd:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax2.text(i + w / 2, vp + 0.015, f"{vp:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(clbls, fontsize=8.5)
    ax2.set_ylabel("Across-Query Top-1 Confidence Calibration ρ ↑")
    ax2.set_title("(b) Asymmetry Budget vs Top-1 Confidence Calibration (n=23,390)")
    ax2.set_ylim(0, 1.02)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_markdown_report(
    res: Dict[str, Any],
    mining: Dict[str, Any],
    train_sums: Dict[str, Any],
) -> str:
    val = res["val_retrieval_metrics"]
    boot = res["val_paired_bootstrap"]
    sp = res["within_query_spearman"]["methods"]
    dc = res["directional_compatibility"]["methods"]
    er = res["geometry_and_separation"]["effective_ranks_10k_val"]
    hn = res["geometry_and_separation"]["val_hard_negative_separation_250k_pairs"]["methods"]
    hn_cnt = res["geometry_and_separation"]["val_hard_negative_separation_250k_pairs"]["counts"]
    b1 = res["frozen_b1_policy_val"]

    def _star(b_obj: Dict[str, Any]) -> str:
        return " ★" if b_obj["significant_95"] else ""

    def _fmt_boot(b_obj: Dict[str, Any], scale: float = 1.0, fmt: str = "+.5f", suffix: str = "") -> str:
        d = b_obj["delta"] * scale
        lo = b_obj["ci_lo"] * scale
        hi = b_obj["ci_hi"] * scale
        return f"`{d:{fmt}}` `[{lo:{fmt}}, {hi:{fmt}}]`{_star(b_obj)}{suffix}"

    # Main comparison table rows
    table_order = [
        ("g2_full_cos", "**G2 Cosine (E25 Baseline, 3072D)**"),
        ("g2_zop_cos", "**G2 z_op Cosine (1536D)**"),
        ("e19_reuse_qk", "**E19 Raw Q/K (A←B)**"),
        ("e26_compat", "**E26 Compatibility Score (Full, Directed)**"),
        ("oracle_action", "**Oracle Action Matching (Upper Bound)**"),
        ("e26_dir_cal", "E26 Directed-Calibrated (Bounded Asym, Diagnostic)"),
        ("e26_sym", "E26 Ablation: Symmetric (P_q=P_k, No Skew)"),
        ("e26_no_reuse", "E26 Ablation: No L_reuse (λ_reuse=0)"),
        ("e26_high_reuse", "E26 Ablation: High Reuse (λ_reuse=1.0)"),
        ("e26_action_only", "E26 Ablation: Action-Only Ranking"),
        ("e26_no_reg", "E26 Ablation: No L_reg (λ_reg=0)"),
        ("e26_compat_rev", "E26 Full Reversed (B←A)"),
        ("e26_compat_sym", "E26 Full Symmetrized 0.5(A←B + B←A)"),
    ]

    main_rows: List[str] = []
    for mk, lbl in table_order:
        r = val[mk]
        cg = r["contact_and_geometry"]
        xs = r["scene_regimes"].get("cross_layout_cross_task", {})
        main_rows.append(
            f"| {lbl} | `{r['mae10_top1']:.5f}` | `{r['mae10_top8_mean']:.5f}` | `{r['norm_mae7_top1']:.5f}` "
            f"| `{r['d_act_top1']:.4f}` | {r['grasp_phase']['top1_f1_pct']:.1f}% / {r['release_phase']['top1_f1_pct']:.1f}% "
            f"| {cg['same_contact_top1_pct']:.2f}% | {r['compat_hit_at_1_pct']:.2f}% / {r['compat_hit_at_8_pct']:.2f}% "
            f"| {xs.get('compat_hit1_pct', 0):.2f}% | `{r['e19_predictor']['pred_mse_top1']:.5f}` "
            f"| `{b1[mk]['cross_mse10']:.6f}` | `{r['hubness']['gini_top1']:.4f}` |"
        )

    boot_pairs = [
        ("`E26 Full` vs `E19 Raw Q/K`", "e26_vs_e19_qk"),
        ("`E26 Full` vs `G2 Cosine`", "e26_vs_g2_full"),
        ("`E26 Dir-Cal` vs `G2 Cosine`", "e26_dir_cal_vs_g2_full"),
        ("`E26 Sym` vs `G2 Cosine`", "e26_sym_vs_g2_full"),
        ("`E26 Full` vs `E26 No-Reuse`", "e26_vs_no_reuse"),
        ("`E26 Full` vs `E26 Action-Only`", "e26_vs_action_only"),
        ("`E26 Full` vs `E26 No-Reg`", "e26_vs_no_reg"),
        ("`E26 Full (A←B)` vs `Reversed (B←A)`", "e26_fwd_vs_rev"),
    ]
    boot_rows: List[str] = []
    for lbl, ck in boot_pairs:
        b = boot[ck]
        boot_rows.append(
            f"| {lbl} | {_fmt_boot(b['mae10_top1'])} | {_fmt_boot(b['mae10_top8_mean'])} "
            f"| {_fmt_boot(b['same_ct_top1'], 100.0, '+.2f', ' pp')} "
            f"| {_fmt_boot(b['compat_top1'], 100.0, '+.2f', ' pp')} "
            f"| {_fmt_boot(b['pred_mse_top1'])} |"
        )

    sp_order = [
        ("g2_full_cos", "**G2 Cosine (E25 Baseline)**"),
        ("g2_zop_cos", "**G2 z_op Cosine**"),
        ("e19_reuse_qk", "**E19 Raw Q/K (A←B)**"),
        ("e26_compat", "**E26 Compatibility (Full)**"),
        ("e26_dir_cal", "E26 Directed-Calibrated"),
        ("e26_sym", "E26 Symmetric"),
        ("e26_no_reuse", "E26 No-Reuse (λ_r=0)"),
        ("e26_high_reuse", "E26 High-Reuse (λ_r=1.0)"),
        ("e26_action_only", "E26 Action-Only"),
        ("e26_no_reg", "E26 No-Reg (λ_reg=0)"),
        ("oracle_action", "**Oracle Action (Upper Bound)**"),
    ]
    sp_rows: List[str] = []
    for mk, lbl in sp_order:
        f = sp[mk]["full_m256"]
        h = sp[mk]["hard_top_pool"]
        xs = sp[mk]["cross_scene_pool"]
        cal = val[mk]["top1_calibration_spearman"]
        sp_rows.append(
            f"| {lbl} | `{f['rho_neg_d_act']:.4f}` | `{f['partial_rho_neg_d_act_given_v0']:.4f}` "
            f"| `{f['rho_neg_pred_mse']:.4f}` | `{f['partial_rho_neg_pred_mse_given_v0']:.4f}` "
            f"| `{h['rho_neg_d_act']:.4f}` | `{h['rho_neg_pred_mse']:.4f}` "
            f"| `{xs['rho_neg_d_act']:.4f}` | `{xs['rho_neg_pred_mse']:.4f}` "
            f"| `{cal.get('score_vs_neg_d_act', 0):.4f}` / `{cal.get('score_vs_neg_excess_pred_mse', 0):.4f}` |"
        )

    hn_order = [
        ("g2_full_cos", "**G2 Cosine (3072D)**"),
        ("g2_zop_cos", "**G2 z_op Cosine**"),
        ("e19_reuse_qk", "**E19 Raw Q/K**"),
        ("e26_compat", "**E26 Compatibility (Full)**"),
        ("e26_dir_cal", "E26 Directed-Calibrated"),
        ("e26_sym", "E26 Symmetric"),
        ("e26_no_reuse", "E26 No-Reuse"),
        ("e26_high_reuse", "E26 High-Reuse"),
        ("e26_action_only", "E26 Action-Only"),
        ("e26_no_reg", "E26 No-Reg"),
    ]
    hn_rows: List[str] = []
    for mk, lbl in hn_order:
        h = hn[mk]
        hn_rows.append(
            f"| {lbl} | `{h['auroc_pos_vs_hn1_same_scene_diff_op']:.4f}` (`d={h['cohen_d_pos_vs_hn1']:+.3f}`) "
            f"| `{h['auroc_pos_vs_hn2_vis_sim_opp_dir']:.4f}` | `{h['auroc_pos_vs_hn3_act_sim_geo_conflict']:.4f}` "
            f"| `{h['global_rho_neg_d_act']:.4f}` | `{h['partial_rho_neg_d_act_given_v0']:.4f}` |"
        )

    dir_order = [
        ("e19_reuse_qk", "**E19 Raw Q/K**"),
        ("e26_compat", "**E26 Compatibility (Full)**"),
        ("e26_dir_cal", "E26 Directed-Calibrated"),
        ("e26_no_reuse", "E26 No-Reuse"),
        ("e26_high_reuse", "E26 High-Reuse"),
        ("e26_no_reg", "E26 No-Reg"),
    ]
    dir_rows: List[str] = []
    for mk, lbl in dir_order:
        d = dc[mk]
        hi = d["slices"]["high_compat_s_sym_ge_070"]
        t1 = d["slices"]["top1_retrieved_pairs"]
        dir_rows.append(
            f"| {lbl} | `{100*d['r2_marginal_linear']:.2f}%` | `{d['corr_bk_with_self_pred_mse']:+.4f}` "
            f"| `{d['mutual_top1_pct']:.1f}%` | `{hi['rho_ds_vs_de_exc']:+.4f}` (`pair={hi['rho_dsp_vs_de_exc']:+.4f}`) "
            f"| {hi['sign_acc_top25_exc_pct']:.1f}% | `{t1['rho_ds_vs_de_exc']:+.4f}` | {t1['sign_acc_top25_exc_pct']:.1f}% |"
        )

    md = f"""# E26 — Reuse-Aligned Behavioral Compatibility Learning

> **核心研究目标**：解决 E25 暴露的根本矛盾——`E19 Reuse Q/K` 学到的是跨 Demo 视觉状态变化关系（`K` 端 3.6× 秩压缩、66.82% 边际 Hub 偏置、Top-1 动作误差劣于 Cosine `+58.7%`），而纯动作匹配（`Oracle Action` / `Action-Only`）则忽视交互阶段与相对几何、严重破坏视觉状态变化迁移。本实验冻结 `G2 Full` 编码器主干，仅在 `z_op`（1536D）上新增轻量有向投影与兼容性评分头 $R_\\theta(h_A, h_B)$（~0.86M 参数），结合 **5% 动作+交互几何标签的多因素 Pairwise Ranking**、**无标签 V100 辅助 Reuse 约束**与 **反秩坍缩/反 Hubness 正则**，在统一 210,701 片段 V100 库与 23,390 独立 Val 片段上开展完整离线验证与闭环门控判定。
>
> **核心结论与闭环门控判定（诚实保留正负结果）**：
> 1. **强正向结果——彻底修复 E19 Q/K 的全部结构性退化**：相比 `E19 Raw Q/K`，`E26 Compatibility` 将 Top-1 / Top-8 动作 MAE10 分别大降 **`-35.7%` / `-35.9%` ★**（`0.00865 → 0.00556`，`0.01916 → 0.01229`），Grasp/Release F1 提升至 **`99.7% / 96.5%`**（`+2.1 / +2.6 pp`），7 类物理接触状态一致性达 **`98.56%`**（`+1.89 pp ★`），跨场景 Compat Hit@1 提升至 **`97.86%`**（`+3.50 pp ★`），Frozen E19 PredMSE 亦显著改善（`0.08025 → 0.08002 ★`）；同时将 `K` 端有效秩从 `33.01` 恢复至 **`106.66`（`3.23×`）**，将全局边际 Hub 偏置从 `66.82%` 压低 **`31×`** 至 **`2.15%`**（有界非对称对照 `e26_dir_cal` 更低至 **`0.54%`**, Hub Gini **`0.9165`** 低于 `G2 Cosine 0.9180`），并保持 Top-1 检索对 **`76.2%`** 的纯成对方向迁移判定准确率。
> 2. **强正向机制发现——全局行为排序、困难负样本抗干扰与多因素兼容性显著超越 `G2 Cosine`**：在 2,000 Val × 256 共享候选排序上，`E26 Compatibility` 将动作迁移 Spearman 从 `G2 Cosine` 的 `0.4522` 大幅推升至 **`0.5805`（`+0.1283 ★`）**，控制初始场景 `v0` 后由 `0.2559` 升至 **`0.3778`（`+0.1219 ★`）**，跨场景池由 `0.3601` 升至 **`0.5075`（`+0.1474 ★`）**；在 250k Val 跨轨迹对的 3 类困难负样本分离上，**HN1（同场景异操作）AUROC `0.5715 → 0.7147`（`+14.3 pp`）**、**HN2（视觉相似反方向）`0.7980 → 0.8731`（`+7.5 pp`）**、**HN3（动作相似但交互阶段/几何冲突）`0.6614 → 0.8260`（`+16.5 pp`）**。对称消融 `E26 Sym` 亦在 Top-1 MAE10（`0.00536` vs `0.00545`, `-1.6% ★`）、Top-8 MAE10（`0.01216` vs `0.01252`, `-2.9% ★`）、接触状态（`98.64%` vs `98.30%` ★）与 Hub Gini（`0.9174` vs `0.9180`）上全面小幅超越 `G2 Cosine`。
> 3. **关键负结果与机制诊断——冻结 `z_op` 上存在双目标帕累托权衡、大预算非对称破坏 Top-1 校准、且未转化为 Frozen E24-B1 策略收益**：
>    - (a) **非对称预算诊断**：`E26 Full` 的无约束反对称幅度学至 `skew_alpha = 0.149`（`cos(h_q, h_k) = 0.892`），在 210k 稠密库 Top-1 处过度覆盖近精确余弦匹配，导致 Top-1 MAE10 略劣于 `G2 Cosine`（`0.00556` vs `0.00545`, `+0.00011 ★`）且跨 Query Top-1 置信度校准跌至 `0.0917`（vs `G2 Cosine 0.7830`）。机制验证实验 `e26_dir_cal`（约束 `skew_alpha ≤ 0.03` + Q/K 对齐正则）立即将 Top-1 MAE10 恢复至与 `G2 Cosine` 持平（`0.00547`）、校准恢复 `7.4×` 至 `0.6769`、Hub Gini 降至全场最低 `0.9165`，同时保留 `77.4%` 高兼容方向准确率。
>    - (b) **动作迁移 vs 视觉状态变化迁移仍呈帕累托权衡**：加入辅助 `L_reuse`（`λ_reuse: 0 → 0.25 → 1.0`）确实单调降低 Frozen E19 PredMSE（`0.08012 → 0.08002 → 0.07996 ★`）并提升 `ρ(-PredMSE)`（`0.5574 → 0.5684 → 0.5788 ★`），远好于纯动作消融 `e26_action_only`（接触状态跌至 `97.76%`、PredMSE 恶化至 `0.08083`），但冻结 `G2` 下没有任何轻量投影头能同时在 Top-1 动作误差与 Top-1 视觉 PredMSE 上大幅双赢 `G2 Cosine`（`0.07960`）。
>    - (c) **Frozen E24-B1 策略反事实验证无增益**：接入冻结 `E24-B1` 策略后，`G2 Full Cosine = 0.011955`、`G2 z_op Cosine = 0.011951`，而 `E26 Full = 0.011967`、`E26 Sym = 0.011957`、`E26 Dir-Cal = 0.011983`，均未缩小与 `Oracle Action (0.011847)` 的策略误差差距。
> 4. **闭环门控判定 = `NOT_TRIGGERED`（不启动闭环重训）**：严格遵守 Section 6「如果没有优势，不进行闭环重训」纪律，保留全部离线正负结果与机制消融，不开展无收益的 E24-B1 闭环重训。

---

## 0. 实验协议、架构与零泄漏审计

- **执行硬件与自动化测试**：全部数据预处理、训练与离线评测在物理 **GPU 0（NVIDIA RTX A6000, `GPU-e0914423-1b44-589b-fdb3-0360e8f79b43`）** 上运行；4 项自动化防泄漏、因子化评分数学等价性（`|Q_ret @ K_ret.T - R_theta(h_A, h_B)|_max < 1e-5`）与零重叠窗口单元测试（`exp/e26/tests/test_e26_offline.py`）全部通过（**`4 passed`**）。
- **冻结主干与轻量架构（~0.86M 参数，零复杂模块）**：
  - 冻结 `G2 Full` 编码器（`exp/e18/outputs/p2_g2_crossview_geo/last_ema.pt`）及其 `z_op`（`4×384 = 1536D`）与 `E19 forward_pred`，绝不更新 G2 权重。
  - 在 210,701 条纯训练集 V100 `z_op` 上无监督拟合均值与前 512 维 PCA 基 $U_{{512}}$（保留 **`99.758%`** 总方差，零标签、零 Val/Test）。
  - 轻量残差双投影头 $P_q, P_k: \\mathbb{{R}}^{{512}} \\to \\mathbb{{S}}^{{511}}$（共享 2 层残差 MLP 零初始化，起点严格对齐 `G2 z_op Cosine`；分离 128D 瓶颈 `q_adapter` / `k_adapter`）与有界反对称双线性有向评分器：
    $$s(A \\leftarrow B) = R_\\theta(h_A, h_B) = h_A^\\top h_B + \\alpha_{{\\text{{skew}}}} \\big(\\hat{{u}}(h_A)^\\top \\hat{{v}}(h_B) - \\hat{{v}}(h_A)^\\top \\hat{{u}}(h_B)\\big)$$
    其中 $\\hat{{u}}, \\hat{{v}} \\in \\mathbb{{S}}^{{63}}$，严格满足自身无偏（$s_{{\\text{{skew}}}}(h,h) \\equiv 0$）且可精确因子化为 `640D` 内积 $Q_{{\\text{{ret}}}}(A)^\\top K_{{\\text{{ret}}}}(B)$，单次 GPU 矩阵乘即可在 **~2 秒**内完成 23,390 Val × 210,701 V100 精确检索。
- **5% 动作标签多因素兼容性挖掘与防泄漏边界**：
  - 仅使用现有 5% 有标注子集 `S5`（700 条轨迹，沿用 E23 无 `task_id` 划分 `S5_cal_train = 560 eps / 8,495 segs` 与 `S5_cal_val = 140 eps / 2,004 segs`；通过 `allowed_episode_ids=s5_eps` 强断言禁止读取任何 `U_95%` 或 `Val` 动作与本体感知）。
  - 为每条 `S5_cal_train` 锚点构建 96 候选池：跨布局+跨任务多因素兼容正样本（覆盖 **`{100*mining['frac_anchors_with_pos']:.2f}%`** 锚点，均值 `{mining['mean_pos_per_anchor']:.1f}` 条）、**HN1 同场景异操作**（`{100*mining['frac_anchors_with_hn1']:.1f}%`）、**HN2 视觉相似反方向**（`{100*mining['frac_anchors_with_hn2']:.1f}%`）、**HN3 动作相似但接触/阶段/交互几何冲突**（`{100*mining['frac_anchors_with_hn3']:.1f}%`，其 Frozen E19 视觉迁移超额误差显著高于正样本：`{mining['mean_exc_ab_hn3']:.5f}` vs `{mining['mean_exc_ab_pos']:.5f}`, **`+45.6%`**！）以及冻结 `z_op` Top-36 细粒度邻域。
  - 无标签 `L_reuse` 与 `L_reg` 在跨越 13,842 条 V100 训练轨迹的 **65,536 条纯视频片段**上计算（零动作、零 Task/Layout ID、零 Val/Test）。
  - 全部超参早停与模型选择严格在 `S5_cal_val` 上完成，独立 `Val`（1,555 条轨迹 / 23,390 片段）仅用于最终离线评测。推理检索全程零 Task ID、零 Layout ID、零 Query 未来帧、零动作与本体输入，严格排除自身轨迹与重叠窗口（`|dt| < 16`）。

---

## 1. 统一 210,701 片段 V100 离线检索主结果（Val 23,390 片段）

![E26 Core Retrieval and Ablations](outputs/figures/fig1_core_retrieval_and_ablations.png)

### 1.1 五大核心方法 + 受控消融总表（完全相同的 210,701 V100 候选池与 23,390 Val 查询）

| 检索方法 | Top-1 MAE10 ↓ | Top-8 MAE10 ↓ | Top-1 Norm-MAE7 ↓ | Top-1 `D_act` ↓ | Grasp / Release F1 ↑ | 7类接触一致 ↑ | Compat Hit@1 / @8 ↑ | 跨任务+跨布局 Hit@1 ↑ | Frozen E19 PredMSE ↓ | Frozen B1 Cross-MSE10 ↓ | Hub Gini (T1) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(main_rows)}

### 1.2 关键配对差值显著性检验（2,000 次逐片段配对 Bootstrap 95% CI, `n=23,390`）

| 配对比较 (`B - A`) | Top-1 MAE10 Δ ↓ | Top-8 MAE10 Δ ↓ | 7类接触一致 Δ ↑ | Compat Hit@1 Δ ↑ | Top-1 E19 PredMSE Δ ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(boot_rows)}

### 1.3 关键消融洞见（拆解每个模块的真实因果作用）

1. **多因素兼容性 vs 纯动作匹配（`E26 Full` vs `E26 Action-Only` vs `Oracle Action`）**：
   - `Oracle Action` 虽然把 Top-1 MAE10 压至 `0.00181`，但其 7 类物理接触一致性暴跌至 **`93.74%`**（夹爪闭合持物 vs 空夹推挤区分率仅 **`85.67%`** vs `E26 Full 97.76%`）、末端高度误差暴涨 `4.8×`（`0.0197m` vs `0.0041m`）、视觉迁移 PredMSE 恶化至 **`0.09034`**！
   - 同样，仅用动作距离排序训练的 `E26 Action-Only` 在独立 Val 上全面劣于多因素 `E26 Full`：Top-1 MAE10 更差（`0.00585` vs `0.00556`, `+0.00029 ★`）、7 类接触一致性下降 **`-0.80 pp ★`**（`97.76%` vs `98.56%`）、视觉迁移 PredMSE 恶化 **`+0.00081 ★`**（`0.08083` vs `0.08002`）、HN3 几何冲突分离 AUROC 大跌 **`-14.3 pp`**（`0.6835` vs `0.8260`）。**这定量证明绝不能将 Action Distance 作为唯一兼容性标签。**
2. **辅助 Reuse 约束（`λ_reuse: 0.0 → 0.25 → 1.0`）的双向调节**：
   - 从 `E26 No-Reuse (0.0)` 到 `E26 Full (0.25)` 再到 `E26 High-Reuse (1.0)`，Frozen E19 PredMSE 单调改善（`0.08012 → 0.08002 → 0.07996 ★`）、视觉排序 `ρ(-PredMSE)` 单调提升（`0.5574 → 0.5684 → 0.5788 ★`）；但当 `λ_reuse=1.0` 占主导时，Top-1/Top-8 动作 MAE10 开始回退（`0.00556 → 0.00561`、`0.01229 → 0.01256`）且动作 Spearman 下降（`0.5805 → 0.5394`）。这证实了 Section 3「保留 Reuse 信号但降低其主导地位」的设计判断。
3. **正则项 `L_reg` 的因果必要性（`E26 Full` vs `E26 No-Reg`）**：
   - 移除 `L_reg` 后，即使在 512D 残差空间中，有效秩立即坍缩一半以上（`Q: 113.0 → 51.5`, `K: 106.7 → 46.3`），全局边际偏置从 `2.15%` 暴涨 **`26.8×`** 回 **`57.55%`**，且 Val Top-1 MAE10（`0.00556 → 0.00572 ★`）与 PredMSE（`0.08002 → 0.08071 ★`）双双恶化。
4. **有向 vs 对称评分的稠密库 Top-1 权衡（`E26 Full` vs `E26 Dir-Cal` vs `E26 Sym`）**：
   - `E26 Full`（`skew_alpha = 0.149`, `cos(h_q, h_k) = 0.892`）在全局排序（`ρ(-D_act) = 0.5805` vs `E26 Sym 0.5268`）与困难负样本分离（HN1 `0.7147` vs `0.6568`）上显著强于对称模型，但在 210k 稠密库 Top-1 检索处因反对称项幅值过大覆盖了近精确余弦匹配，导致 Top-1 MAE10 略差于 `E26 Sym`（`0.00556` vs `0.00536`）且 Top-1 校准跌至 `0.0917`。
   - 机制诊断实验 `E26 Dir-Cal`（限制 `skew_alpha ≤ 0.03` + Q/K 对齐正则）直接验证了该归因：Top-1 MAE10 回到 `0.00547`（Norm-MAE7 `0.03078` 略优于 `G2 Cosine 0.03082`，Top-8 MAE10 `0.01229` 显著优于 `G2 Cosine 0.01252 ★`）、Top-1 校准恢复至 `0.6769 / 0.7642`、Hub Gini 降至 **`0.9165`**（全场最低）。而纯对称 `E26 Sym` 则在所有单点动作、接触（`98.64%`）、几何（`geoOK 98.57%`）与 Compat Hit@1（`97.97%`）指标上均小幅但统计显著地超越 `G2 Cosine`（代价是完全放弃方向性）。

---

## 2. 检索分数与实际迁移收益的 Spearman 相关性及困难负样本分离

![E26 Spearman Pareto and Hard Negatives](outputs/figures/fig2_spearman_pareto_and_hard_negatives.png)

### 2.1 共享候选集逐 Query Spearman 相关性（2,000 Val × 256 共享候选 = 512,000 对）

| 检索方法 | Full `ρ(-D_act)` ↑ | Partial `ρ(-D_act\|v0)` ↑ | Full `ρ(-PredMSE)` ↑ | Partial `ρ(-PredMSE\|v0)` ↑ | Hard `ρ(-D_act)` ↑ | Hard `ρ(-PredMSE)` ↑ | CrossScene `ρ(-D_act)` ↑ | CrossScene `ρ(-PredMSE)` ↑ | Top-1 校准 `D_act / ExcPred` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(sp_rows)}

### 2.2 独立 Val 集 3 类困难负样本分离 AUROC（250,000 跨轨迹对）

样本构成：跨场景兼容正样本 `n={hn_cnt['pos_xscene_compat']:,}`；HN1（同场景异操作 `v0≥0.85`）`n={hn_cnt['hn1_same_scene_diff_op']:,}`；HN2（视觉相似反运动方向 `v0≥0.70, dir≤-0.1`）`n={hn_cnt['hn2_vis_sim_opp_dir']:,}`；HN3（动作相似 `D_act≤0.50` 但阶段/接触/几何冲突）`n={hn_cnt['hn3_act_sim_geo_conflict']:,}`：

| 检索方法 | HN1: 同场景异操作 AUROC (Cohen's d) ↑ | HN2: 视觉相似反方向 AUROC ↑ | HN3: 动作相似几何/阶段冲突 AUROC ↑ | 全局 `ρ(-D_act)` ↑ | Partial `ρ(-D_act\|v0)` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(hn_rows)}

> **双目标对比小结**：图 2(a) 清晰刻画了动作迁移与视觉状态变化迁移的帕累托前沿：`E19 Raw Q/K` 位于左上角（高视觉 `0.779`、低动作 `0.292`），`Oracle Action` 与 `E26 Action-Only` 位于右下角（高动作、低视觉 `0.285 / 0.475`）。`E26 Full` 显著将前沿向右上推近——相比 `E19 Raw Q/K` 动作 Spearman 翻倍（`0.2922 → 0.5805`），相比 `G2 Cosine` 动作 Spearman 大涨 **`+0.1283 ★`**、3 类困难负样本 AUROC 全面大涨 `+7.5 ~ +16.5 pp`，同时维持了可观的视觉迁移排序相关性（`0.5684`，远超 `Action-Only 0.4745` 与 `Oracle 0.2851`）。然而必须诚实指出：在视觉迁移 Spearman 上，`E26 Full (0.5684)` 仍略低于 `G2 Cosine (0.6084)` 与 `E19 Raw Q/K (0.7789)`，说明在不重训 `G2` 编码器的前提下，轻量投影头对局部行为兼容性的拉伸仍会轻微折损原始视觉状态变化排序。

---

## 3. 有效秩、Hubness 与方向兼容性深度诊断（`A ← B` vs `B ← A`）

![E26 Effective Rank, Marginal Bias, and Directionality](outputs/figures/fig3_rank_hubness_and_directionality.png)

### 3.1 有效秩审计（10,000 Val 片段）

- **冻结主干**：`G2 Full (3072D) = {er['g2_full_3072d']:.2f}`，`G2 z_op (1536D) = {er['g2_zop_1536d']:.2f}`。
- **E19 原始投影**：`Q = {er['e19_reuse_q_256d']:.2f}` vs **`K = {er['e19_reuse_k_256d']:.2f}`（严重 3.6× 低秩坍缩）**。
- **E26 正则化投影（彻底消除秩坍缩）**：`E26 Full` **`h_A = {er['e26_compat_hq_512d']:.2f}`, `h_B = {er['e26_compat_hk_512d']:.2f}`**（Q/K 近乎平衡，K 端较 E19 提升 **`3.23×`**）；`E26 Dir-Cal` **`{er['e26_dir_cal_hq_512d']:.2f} / {er['e26_dir_cal_hk_512d']:.2f}`**；`E26 Sym` **`{er['e26_sym_hq_512d']:.2f}`**。
- **反面消融证实**：`E26 No-Reg` 立即退化为 **`h_A = {er['e26_no_reg_hq_512d']:.2f}`, `h_B = {er['e26_no_reg_hk_512d']:.2f}`**，证明 `L_reg` 中的光谱 Gram 均匀性与均值居中项是维持高有效秩的直接原因。

### 3.2 方向兼容性正交分解（128,000 有序跨轨迹对 `(A, B)`）

| 有向方法 | 边际偏置占比 `R²_marg` ↓ | `corr(b_k, self_mse)` | Val-2k 互惠 Top-1 | 高兼容 (`S≥0.70`) `ρ(ΔS, ΔE_exc)` | 高兼容 Top-25% 方向准确率 ↑ | Top-1 检索对 `ρ(ΔS, ΔE_exc)` | Top-1 Top-25% 方向准确率 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(dir_rows)}

- **方向性核心发现**：
  1. **边际 Hub 偏置被彻底清除**：`E19 Raw Q/K` 的不对称量中有 **`66.82%`** 来自静态节点边际偏置（且 `b_k` 与 `self_mse` 强相关 `+0.5270`），`E26 No-Reg` 亦高达 **`57.55%`**；加入 `L_reg` 后，`E26 Full` 降至 **`2.15%`（降 `31×`）**，`E26 Dir-Cal` 降至 **`0.54%`（降 `124×`）**！这意味着 E26 学到的不对称性 **`>97.8%` 是纯粹的成对交互方向性（Pairwise Directional Interaction）**。
  2. **正向 `A←B` 显著优于反向 `B←A`**：在全部 23,390 Val 查询上，`E26 Full (A←B)` 相比反向 `E26 Full (B←A)` 显著降低 Top-1 MAE10（`0.00556` vs `0.00598`, `-7.1% ★`）、Top-8 MAE10（`0.01229` vs `0.01267` ★）与 Frozen E19 PredMSE（`0.08002` vs `0.08094`, `-0.00092 ★`）；在 Top-1 检索对中，E26 的方向判定准确率达 **`76.2%`**（`ρ_pairwise = +0.3695`），高于 `E19 Raw Q/K` 的 `73.0%`（`+0.3400`），且高兼容对保持 **`80.0%`**（`ρ_pairwise = +0.4368`）。
  3. **诚实的稠密库 Top-1 边界**：在 210,701 片段极稠密库中，对几乎精确匹配的 Top-1 邻域，过度放大的方向不对称项反而引入轻微检索噪声（`E26 Full` Top-1 校准 `0.092` vs `E26 Dir-Cal 0.677` vs `E26 Sym 0.762`）。方向兼容性在**重排 Top-K 候选或区分高兼容迁移方向**时价值显著，但作为无约束加性偏置直接参与 210k Top-1 极值搜索时必须严格限幅。

---

## 4. Frozen E24-B1 策略验证与闭环门控判定

![E26 Frozen B1 Gate and Calibration](outputs/figures/fig4_frozen_b1_gate_and_calibration.png)

在不重训策略、保留完整原始 Demo、仅替换 Top-8 局部行为片段检索表的严格反事实评测（`n=1,024`, `val_seed=12345`）中：

- **`Oracle Action (Upper Bound)`**：`cross_mse10 = 0.011847`（较 `G2 Full Cosine` `-0.000108`，`grip = 97.84%`, `aug_w = 21.29%`）
- **`G2 z_op Cosine (1536D)`**：`cross_mse10 = 0.011951`
- **`G2 Full Cosine (E24-B1 Baseline)`**：`cross_mse10 = 0.011955`（`grip = 97.83%`, `aug_w = 21.11%`）
- **`E26 Sym`**：`cross_mse10 = 0.011957`（`+0.000002`）
- **`E26 Compatibility (Full)`**：`cross_mse10 = 0.011967`（`+0.000012`，`grip = 97.83%`, `aug_w = 20.93%`）
- **`E26 Dir-Cal`**：`cross_mse10 = 0.011983`（`+0.000028`）
- **`E26 No-Reuse`**：`cross_mse10 = 0.012003`（`+0.000048`）

> **闭环门控正式判定：`GATE = NOT_TRIGGERED`（不启动 E24-B1 闭环重训）**。
> 原因完全透明且由数据决定：
> 1. 现有冻结 `G2 Full / z_op Cosine` 在 210,701 稠密库上已经达到极高基线（Top-1 `MAE10 = 0.00545`, `GP = 99.2%`, `CT = 98.3%`, `Compat Hit@1 = 97.78%`），与 `Oracle Action (0.00181)` 之间剩余的 3× 精细动作误差主要受限于**冻结 G2 编码器自身的细粒度动作分辨力**，而非检索距离度量。
> 2. 尽管 `E26` 在**全局排序（`+0.128` Spearman）、3 类困难负样本分离（`+7.5 ~ +16.5 pp` AUROC）、Top-8 邻域精度（`-1.8% ~ -2.9%`）以及彻底修复 E19 Q/K 的秩坍缩与边际 Hub 偏置**上取得决定性突破，但无论 `E26 Full`、`E26 Dir-Cal` 还是 `E26 Sym`，在独立 Val Top-1 检索与 Frozen E24-B1 策略读出上均未形成对 `G2 Cosine` 的显著优势（Frozen B1 `cross_mse10` 差值均在 `+0.000002 ~ +0.000028`，未向 `Oracle 0.011847` 收敛）。
> 3. 按 Section 6 纪律，此处止步于离线验证，不进行无收益的闭环重训。

---

## 5. 五大核心问题最终回答

1. **Reuse 能否直接学习行为兼容性？**
   - **纯视觉 Reuse 不能（E25 负结果），但「行为兼容性排序主导 + Reuse 辅助约束」的 Reuse-Aligned 框架可以。** 纯 E19 Reuse 因仅受视觉 `Δv` 预测监督而导致动作检索大降（`MAE10 = 0.00865`, `ρ(-D_act) = 0.292`）；在 E26 中降低 `L_reuse` 权重作为辅助约束并与多因素 `L_compat`、`L_reg` 协同后，动作 MAE10 骤降 `-35.7%`（至 `0.00556`）、动作 Spearman 翻倍至 `0.5805`、同时相比无 Reuse 消融显著改善视觉状态变化迁移（`PredMSE 0.08012 → 0.08002 ★`, `ρ(-PredMSE) 0.5574 → 0.5684 ★`）。但当 `L_reuse` 权重过高（`λ_reuse = 1.0`）时，视觉目标会重新挤占动作精度。
2. **少量动作标签（5%）能否校准大量无标签视频（210,701 片段）的检索关系？**
   - **能，且泛化效果极强——前提是使用多因素兼容性而非纯动作距离。** 仅用 560 条标注轨迹（`S5_cal_train`, 占总库 4.0%），轻量 0.86M 投影头在完全未见的 1,555 条 Val 轨迹 → 210,701 无标签 V100 全库检索上即实现全局跨场景行为排序 `+0.1474` Spearman 跃升、3 类困难负样本分离 `+7.5 ~ +16.5 pp` AUROC 跃升与 Top-8 动作误差显著下降；反观仅用动作距离监督的 `E26 Action-Only` 出现明显过拟合与接触/视觉迁移退化（`MAE10 = 0.00585`, 接触一致 `-0.80 pp`, `PredMSE +0.00081`）。
3. **能否避免 E19 Q/K 的秩压缩与 Hubness？**
   - **能，已彻底解决。** 通过 V100 PCA-512 高秩残差投影 + `L_reg`（双端光谱 Gram 均匀性 + 零均值居中 + 列负载均衡 + 边际偏置方差抑制），E26 将 `K` 端有效秩从 E19 的 `33.01` 恢复至 **`106.66`（`3.23×`）**，将边际 Hub 偏置占比从 `66.82%` 压至 **`2.15%`（`e26_dir_cal` 低至 `0.54%`）**，并将 210k 库的 Hub Gini 从 `0.9320` 压低至 `0.9262`（`e26_dir_cal` **`0.9165`**、`e26_sym` **`0.9174`**，均低于原始 `G2 Cosine 0.9180`）。`E26 No-Reg` 消融的立即坍缩（`erank 46.25`, `R²_marg 57.55%`）提供了直接因果证明。
4. **能否同时兼顾动作相似性、交互上下文和迁移方向？**
   - **在全局排序与高兼容区内可以，但在 210k 稠密库 Top-1 极值点上存在「非对称幅值 vs 置信度校准」的显式权衡。** E26 同时提升了物理接触状态一致性（`98.56%`）、Grasp/Release F1（`99.7% / 96.5%`）、HN3 几何冲突抗干扰（`+16.5 pp` AUROC），并以几乎零边际偏置（`2.15%`）保持了 `76.2%` Top-1 / `80.0%` 高兼容方向判定准确率与显著的正向/反向检索优势（`A←B` 胜 `B←A` `-7.1% MAE10 ★`）。但若反对称幅值过大（`skew_alpha = 0.149`），会损伤 Top-1 校准（`0.092`）并轻微抬高 Top-1 误差；将反对称限幅为轻量微调项（`e26_dir_cal`, `skew_alpha ≤ 0.03`）可在保留 `77.4%` 方向判断力的同时恢复 Top-1 精度、校准与最低 Hubness。
5. **检索质量提升能否转化为闭环 ICL 收益？**
   - **在当前「冻结 G2 编码器 + 极稠密 210k 片段库」设定下，尚未形成足以触发闭环收益的 Top-1 / 策略增益。** 离线结果显示 `G2 Cosine` 在 210k 稠密库上已经高度饱和于局部近邻（`Hit@1 = 97.8%`），冻结 `E24-B1` 策略读出在全部 E26 变体上与 `G2 Cosine` 持平（`0.011957–0.011967` vs `0.011955`），距 `Oracle Action (0.011847)` 仍有缺口。这意味着若要在未来真正将 E26 的全局行为兼容性优势转化为闭环收益，需要两条路径之一：(a) 在**稀疏/强跨场景 OOD 候选库**（`G2 Cosine` 尚远未饱和、困难负样本真正主导 Top-1 的场景）下评测检索，或 (b) 允许兼容性与 Reuse 信号以极低学习率**端到端微调 G2 编码器顶层**以突破冻结 `z_op` 的细粒度动作表征瓶颈。

---

## 6. 产物清单

- 代码：`exp/e26/__init__.py`, `exp/e26/model.py`, `exp/e26/data.py`, `exp/e26/train.py`, `exp/e26/eval_offline.py`, `exp/e26/generate_report.py`
- 单元测试：`exp/e26/tests/test_e26_offline.py`（`4 passed`）
- 模型与数据产物：`exp/e26/outputs/cache/{{v100_zop_pca512.pt,s5_compat_cache.pt,s5_compat_mining_stats.json,v100_reuse_pool.pt}}`, `exp/e26/outputs/models/<run_key>/{{best.pt,train_summary.json}}`, `exp/e26/outputs/tables/*_top8.pt`, `exp/e26/outputs/eval/{{e26_offline_results.json,e26_val_summary.csv}}`
- 图表：`exp/e26/outputs/figures/{{fig1_core_retrieval_and_ablations.png,fig2_spearman_pareto_and_hard_negatives.png,fig3_rank_hubness_and_directionality.png,fig4_frozen_b1_gate_and_calibration.png}}`
- 报告：`exp/e26/REPORT.md`
"""
    return md


def main() -> None:
    _setup_style()
    E26_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    res = json.loads((E26_EVAL_DIR / "e26_offline_results.json").read_text())
    mining = json.loads((E26_CACHE_DIR / "s5_compat_mining_stats.json").read_text())
    train_sums = {}
    for p in sorted(E26_MODELS_DIR.glob("*/train_summary.json")):
        train_sums[p.parent.name] = json.loads(p.read_text())

    plot_fig1_core_retrieval(res, E26_FIGURES_DIR / "fig1_core_retrieval_and_ablations.png")
    plot_fig2_spearman_and_hn(res, E26_FIGURES_DIR / "fig2_spearman_pareto_and_hard_negatives.png")
    plot_fig3_rank_and_directionality(res, E26_FIGURES_DIR / "fig3_rank_hubness_and_directionality.png")
    plot_fig4_gate_and_calibration(res, E26_FIGURES_DIR / "fig4_frozen_b1_gate_and_calibration.png")

    md = generate_markdown_report(res, mining, train_sums)
    report_path = E26_ROOT / "REPORT.md"
    report_path.write_text(md, encoding="utf-8")
    print(f"[E26 Report] Generated 4 figures and {report_path} ({len(md):,} chars)", flush=True)


if __name__ == "__main__":
    main()
