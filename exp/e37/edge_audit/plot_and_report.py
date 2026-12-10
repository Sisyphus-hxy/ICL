#!/usr/bin/env python3
"""Generate 6 Publication-Grade Figures for E37 Reuse Graph Semantic Audit."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_e37_edge_audit")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_EXP = Path(__file__).resolve().parent.parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e37.edge_audit import FIGURES_DIR, MODEL_ORDER, MODEL_SPECS, RESULTS_DIR, ensure_audit_dirs
from e37.edge_audit.pairwise_features import FACTOR_ORDER

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 180,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

MODEL_COLORS = {"0x": "#2b5c8f", "M10": "#2e9f6b", "M20": "#e08e26", "M50": "#c73e3a"}
MODEL_SHORT = [MODEL_SPECS[m]["short"] for m in MODEL_ORDER]


def load_all_results():
    a = json.loads((RESULTS_DIR / "exp_a_attribution.json").read_text())
    mech = json.loads((RESULTS_DIR / "exp_a_anchor_mechanism.json").read_text())
    b = json.loads((RESULTS_DIR / "exp_b_counterfactual.json").read_text())
    c = json.loads((RESULTS_DIR / "exp_c_mutual_hub.json").read_text())
    cases = json.loads((RESULTS_DIR / "exp_c_case_studies.json").read_text())
    return a, mech, b, c, cases


def plot_fig1(a):
    """Fig 1: 6-Factor Semantic Attribution — Spearman Heatmap, Partial r, and CV Unique/Shared R²."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), gridspec_kw={"width_ratios": [1.25, 1.0, 1.15]})

    # Panel A: Query-wise Spearman heatmap (within_ds) across 6 factors x (U, S, C) x 4 models
    ax = axes[0]
    f_labels = ["F1 CurMot", "F2 Inter", "F3 Phase", "F4 FutDyn", "F5 AncΔz⁰", "F6 Vis/Dom"]
    cols = []
    col_labels = []
    for tn, tshort in [("U_mat", "U"), ("S_scaled", "S"), ("C_raw", "C")]:
        for mk in MODEL_ORDER:
            sc = a["models"][mk]["targets"][tn]["scopes"]["within_ds"]["spearman_composites"]
            sf = a["models"][mk]["targets"][tn]["scopes"]["within_ds"]["spearman_features"]
            vec = [
                sc["F1_cur_motion"]["mean"],
                sc["F2_interaction"]["mean"],
                sc["F3_phase"]["mean"],
                sc["F4_fut_dynamics"]["mean"],
                sf["anchor_dz_cos"]["mean"],
                sc["F6_visual_domain"]["mean"],
            ]
            cols.append(vec)
            col_labels.append(f"{tshort}:{MODEL_SPECS[mk]['short']}")
    mat = np.array(cols).T  # (6, 12)
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.10, vmax=0.40, aspect="auto")
    ax.set_yticks(range(6))
    ax.set_yticklabels(f_labels)
    ax.set_xticks(range(12))
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=8)
    for r in range(6):
        for c_i in range(12):
            v = mat[r, c_i]
            txt_c = "white" if abs(v) > 0.24 else "black"
            ax.text(c_i, r, f"{v:+.2f}", ha="center", va="center", fontsize=6.8, color=txt_c)
    ax.axvline(3.5, color="black", lw=1.2)
    ax.axvline(7.5, color="black", lw=1.2)
    ax.set_title("A. Query-wise Spearman ρ (Within-Dataset)")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    # Panel B: Partial Spearman r (controlling other 5 factors, All pairs) for 0x vs M10
    ax = axes[1]
    x = np.arange(6)
    w = 0.20
    bars_spec = [
        ("0x", "C_raw", "0× RawCos (Enc)", "#2b5c8f", -1.5),
        ("0x", "U_mat", "0× Utility (U)", "#7fb3d5", -0.5),
        ("M10", "C_raw", "M10 RawCos (Enc)", "#2e9f6b", 0.5),
        ("M10", "U_mat", "M10 Utility (U)", "#e08e26", 1.5),
    ]
    for mk, tn, lbl, col, shift in bars_spec:
        p6 = a["models"][mk]["targets"][tn]["scopes"]["all"]["partial_spearman_6factor"]
        vals = [p6[f]["mean"] for f in FACTOR_ORDER]
        ax.bar(x + shift * w, vals, width=w, label=lbl, color=col, edgecolor="white", lw=0.4)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(f_labels, rotation=28, ha="right")
    ax.set_ylabel("Partial Spearman r (| other 5 factors)")
    ax.set_title("B. Independent Partial r: Encoder (C) vs Utility (U)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: 6-Factor CV Variance Decomposition (All pairs) stacked unique + shared
    ax = axes[2]
    groups_x = []
    u_phys, u_anc, u_vis, shared = [], [], [], []
    for tn, tshort in [("U_mat", "U"), ("S_scaled", "S"), ("C_raw", "C")]:
        for mk in ("0x", "M10", "M50"):
            vd = a["models"][mk]["targets"][tn]["scopes"]["all"]["cv_var_decomp_6factor"]
            pg = vd["per_group"]
            groups_x.append(f"{tshort}\n{MODEL_SPECS[mk]['short']}")
            u_phys.append(
                pg["F1_cur_motion"]["unique_r2"]
                + pg["F2_interaction"]["unique_r2"]
                + pg["F3_phase"]["unique_r2"]
                + pg["F4_fut_dynamics"]["unique_r2"]
            )
            u_anc.append(pg["F5_anchor_dyn"]["unique_r2"])
            u_vis.append(pg["F6_visual_domain"]["unique_r2"])
            shared.append(max(0.0, vd["total_shared_r2"]))

    xi = np.arange(len(groups_x))
    u_phys = np.array(u_phys)
    u_anc = np.array(u_anc)
    u_vis = np.array(u_vis)
    shared = np.array(shared)
    ax.bar(xi, u_phys, label="Unique Physical (F1–F4)", color="#2e9f6b")
    ax.bar(xi, u_anc, bottom=u_phys, label="Unique Anchor Δz⁰ (F5)", color="#c73e3a")
    ax.bar(xi, u_vis, bottom=u_phys + u_anc, label="Unique Visual/Dom (F6)", color="#2b5c8f")
    ax.bar(xi, shared, bottom=u_phys + u_anc + u_vis, label="Shared Variance", color="#b0b0b0")
    for idx_i, tot in enumerate(u_phys + u_anc + u_vis + shared):
        ax.text(idx_i, tot + 0.008, f"{tot*100:.1f}%", ha="center", va="bottom", fontsize=7.2)
    ax.axvline(2.5, color="black", ls="--", lw=0.8, alpha=0.6)
    ax.axvline(5.5, color="black", ls="--", lw=0.8, alpha=0.6)
    ax.set_xticks(xi)
    ax.set_xticklabels(groups_x, fontsize=7.8)
    ax.set_ylabel("5-Fold CV R² (Within-Query Variance)")
    ax.set_title("C. CV Variance Decomposition: Unique vs Shared")
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)
    ax.set_ylim(0, 0.44)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Experiment A: Edge Semantic Attribution Across 6 Factors (1536×1536 Held-Out Matrix)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_semantic_attribution_6factors.png")
    plt.close(fig)


def plot_fig2(a, mech):
    """Fig 2: 3-Way Current/Future/Visual Venn Decomposition & Anchor Δz⁰ Root-Cause X-Ray."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), gridspec_kw={"width_ratios": [1.05, 1.05, 1.25]})

    # Panel A: 3-Way Current / Future / Visual (Within-DS) for C_raw across 0x -> M50
    ax = axes[0]
    x = np.arange(4)
    uC, uF, uV, sh = [], [], [], []
    for mk in MODEL_ORDER:
        vp = a["models"][mk]["targets"]["C_raw"]["scopes"]["within_ds"]["cv_venn_Current_Future_Visual"]["partitions"]
        uC.append(vp["unique_Current"])
        uF.append(vp["unique_Future"])
        uV.append(vp["unique_Visual"])
        sh.append(max(0.0, vp["total_shared"]))
    uC, uF, uV, sh = map(np.array, (uC, uF, uV, sh))
    ax.bar(x, uC, label="Unique Current (F1–F3)", color="#2e9f6b")
    ax.bar(x, uF, bottom=uC, label="Unique Future (F4)", color="#e08e26")
    ax.bar(x, uV, bottom=uC + uF, label="Unique Visual (F6)", color="#2b5c8f")
    ax.bar(x, sh, bottom=uC + uF + uV, label="Shared (C∩F∩V)", color="#b0b0b0")
    for i in range(4):
        tot = uC[i] + uF[i] + uV[i] + sh[i]
        ax.text(i, tot + 0.006, f"Full={tot*100:.1f}%\n(Vis={uV[i]*100:.1f}%)", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_SHORT)
    ax.set_ylabel("5-Fold CV R² (Within-Dataset)")
    ax.set_title("A. Encoder (RawCos): Current / Future / Visual")
    ax.set_ylim(0, 0.29)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: 3-Way WITH Anchor (Current / Future+Anchor / Visual, Within-DS) for U vs S vs C (M10 & 0x)
    ax = axes[1]
    labels_b = ["0× U", "M10 U", "M20 U", "M50 U", "0× S", "M10 S", "0× C", "M10 C"]
    pairs_b = [("0x", "U_mat"), ("M10", "U_mat"), ("M20", "U_mat"), ("M50", "U_mat"),
               ("0x", "S_scaled"), ("M10", "S_scaled"), ("0x", "C_raw"), ("M10", "C_raw")]
    bC, bFA, bV, bSh = [], [], [], []
    for mk, tn in pairs_b:
        va = a["models"][mk]["targets"][tn]["scopes"]["within_ds"]["cv_venn_Current_FutureAnchor_Visual"]["partitions"]
        bC.append(max(0.0, va["unique_Current"]))
        bFA.append(max(0.0, va["unique_Future+Anchor"]))
        bV.append(max(0.0, va["unique_Visual"]))
        bSh.append(max(0.0, va["total_shared"]))
    bC, bFA, bV, bSh = map(np.array, (bC, bFA, bV, bSh))
    xi = np.arange(len(labels_b))
    ax.bar(xi, bC, label="Unique Current", color="#2e9f6b")
    ax.bar(xi, bFA, bottom=bC, label="Unique Future+Anchor Δz⁰", color="#c73e3a")
    ax.bar(xi, bV, bottom=bC + bFA, label="Unique Visual", color="#2b5c8f")
    ax.bar(xi, bSh, bottom=bC + bFA + bV, label="Shared", color="#b0b0b0")
    ax.axvline(3.5, color="black", ls="--", lw=0.8, alpha=0.5)
    ax.axvline(5.5, color="black", ls="--", lw=0.8, alpha=0.5)
    ax.set_xticks(xi)
    ax.set_xticklabels(labels_b, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("5-Fold CV R² (Within-Dataset)")
    ax.set_title("B. Adding Anchor Δz⁰ Explains >95% of U & S")
    ax.legend(frameon=False, loc="upper left", fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Root-Cause X-Ray of what Anchor Δz⁰ and Utility U actually correlate with!
    ax = axes[2]
    keys_m = [
        ("cross_dz0Q_z0D", "cos(Δzᵢ⁰, zⱼ⁰)\n[Mean-Reversion]"),
        ("anchor_dz_cos", "cos(Δzᵢ⁰, Δzⱼ⁰)\n[Anchor Target]"),
        ("anchor_z0_cos", "cos(zᵢ⁰, zⱼ⁰)\n[Anchor State]"),
        ("dv_vis_wrist_cos", "Δv Wrist CLIP\n[Wrist Change]"),
        ("dv_vis_ext_cos", "Δv Ext CLIP\n[Ext Change]"),
        ("vis_both_cos", "Static CLIP\n[Scene+Wrist]"),
        ("fut_traj_cos", "Future 3D EEF\n[Physical Fut]"),
        ("cur_traj_cos", "Current 3D EEF\n[Physical Cur]"),
    ]
    y = np.arange(len(keys_m))
    h = 0.26
    drv_anc = [mech["anchor_dz0_cosine_drivers"]["all"][k]["mean"] if k != "anchor_dz_cos" else np.nan for k, _ in keys_m]
    drv_u10 = [mech["models"]["M10"]["targets"]["U_mat"]["all"][k]["mean"] for k, _ in keys_m]
    drv_c0 = [mech["models"]["0x"]["targets"]["C_raw"]["all"][k]["mean"] for k, _ in keys_m]

    ax.barh(y + h, [0 if np.isnan(v) else v for v in drv_anc], height=h, label="cos(Δzᵢ⁰, Δzⱼ⁰) itself", color="#8c564b", alpha=0.85)
    ax.barh(y, drv_u10, height=h, label="M10 Utility U(i←j)", color="#c73e3a")
    ax.barh(y - h, drv_c0, height=h, label="0× RawCos C(i,j)", color="#2b5c8f", alpha=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in keys_m], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Query-wise Spearman ρ (All 1,536 Queries)")
    ax.set_title("C. Mechanism X-Ray: Mean-Reversion & Δv_wrist")
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(r"Current / Future / Visual Partitioning & Root-Cause Decomposition of Anchor $\Delta z^0 = E_0(I_{t+16}) - E_0(I_t)$", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_venn_and_anchor_mechanism.png")
    plt.close(fig)


def plot_fig3(b):
    """Fig 3: Experiment B Counterfactual Donor Tests & Wrist-Camera Removal."""
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0, 1.15]})

    # Panel A: Forest plot of paired ΔU with 95% Bootstrap CIs
    ax = axes[0]
    c_specs = [
        ("B1a_beh_vs_vis", "B1a: xScene SameBeh\nvs SameSc DiffBeh (76%)"),
        ("B1b_pure_visual_fixed_beh", "B1b: SameSc vs xScene\n[Fixed Beh] (62%)"),
        ("B1c_pure_beh_fixed_vis", "B1c: SameBeh vs DiffBeh\n[Fixed Vis] (96%)"),
        ("B2a_cur_vs_fut", "B2a: SameCur/DiffFut\nvs DiffCur/SameFut (50%)"),
        ("B2b_cur_vs_anchor_dz0", "B2b: HiCur/LoAncΔz⁰\nvs LoCur/HiAncΔz⁰ (34%)"),
        ("B3a1_same_ds_vs_xds_same_robot", "B3a1: SameDS vs xDS\n[Chain↔Combo] (93%)"),
        ("B3a2_same_dom_vs_xemb_same_beh", "B3a2: SameDom vs xEmb\n[LIBERO↔RLB] (93%)"),
        ("B3a3_xdom_same_beh_vs_samedom_diff_beh", "B3a3: xEmb SameBeh\nvs SameDom DiffBeh (97%)"),
    ]
    y = np.arange(len(c_specs))
    offsets = [-0.24, -0.08, 0.08, 0.24]
    for mk, off_y in zip(MODEL_ORDER, offsets):
        means, lo, hi = [], [], []
        for ck, _ in c_specs:
            u = b["models"][mk]["contrasts"][ck]["utility_a_vs_b"]
            means.append(u["delta_mean"])
            lo.append(u["delta_mean"] - u["ci95_lo"])
            hi.append(u["ci95_hi"] - u["delta_mean"])
        ax.errorbar(
            means, y + off_y, xerr=[lo, hi], fmt="o", markersize=4.5, capsize=2.5,
            color=MODEL_COLORS[mk], label=MODEL_SPECS[mk]["short"], elinewidth=1.2
        )
    ax.axvline(0, color="black", ls="--", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in c_specs], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Paired ΔUtility = U(A) − U(B)  [95% Bootstrap CI]")
    ax.set_title("A. Counterfactual Utility ΔU (Frozen Predictor)")
    ax.legend(frameon=False, loc="lower left", ncol=2)
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Router Rank ΔS_pct vs Encoder Raw Cosine Rank ΔC_pct (M10 & 0x)
    ax = axes[1]
    key_c = [
        ("B1a_beh_vs_vis", "B1a\nBeh vs Vis"),
        ("B1b_pure_visual_fixed_beh", "B1b\nPure Vis"),
        ("B2a_cur_vs_fut", "B2a\nCur vs Fut"),
        ("B2b_cur_vs_anchor_dz0", "B2b\nCur vs Δz⁰"),
        ("B3a2_same_dom_vs_xemb_same_beh", "B3a2\nDom vs xEmb"),
    ]
    xi = np.arange(len(key_c))
    w = 0.20
    s0 = [b["models"]["0x"]["contrasts"][k]["router_pct_rank_a_vs_b"]["delta_mean"] for k, _ in key_c]
    c0 = [b["models"]["0x"]["contrasts"][k]["raw_cos_pct_rank_a_vs_b"]["delta_mean"] for k, _ in key_c]
    s1 = [b["models"]["M10"]["contrasts"][k]["router_pct_rank_a_vs_b"]["delta_mean"] for k, _ in key_c]
    c1 = [b["models"]["M10"]["contrasts"][k]["raw_cos_pct_rank_a_vs_b"]["delta_mean"] for k, _ in key_c]
    ax.bar(xi - 1.5 * w, c0, width=w, label="0× RawCos ΔRank", color="#2b5c8f")
    ax.bar(xi - 0.5 * w, s0, width=w, label="0× Router ΔRank", color="#7fb3d5")
    ax.bar(xi + 0.5 * w, c1, width=w, label="M10 RawCos ΔRank", color="#2e9f6b")
    ax.bar(xi + 1.5 * w, s1, width=w, label="M10 Router ΔRank", color="#e08e26")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xi)
    ax.set_xticklabels([l for _, l in key_c], fontsize=8)
    ax.set_ylabel("Δ Percentile Rank (A − B)")
    ax.set_title("B. Encoder (C) vs Router (S) Rank Shifts")
    ax.legend(frameon=False, loc="lower left", fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Wrist-Camera Removal Intervention (1536 Pool + DROID 400-ep)
    ax = axes[2]
    xi = np.arange(4)
    w = 0.24
    u_std = [b["models"][m]["wrist_camera_interventions_1536"]["top1_router_donor_utility_std_vs_masked_wrist"]["mean_a"] for m in MODEL_ORDER]
    u_msk = [b["models"][m]["wrist_camera_interventions_1536"]["top1_router_donor_utility_std_vs_masked_wrist"]["mean_b"] for m in MODEL_ORDER]
    u_shf = [b["models"][m]["wrist_camera_interventions_1536"]["top1_router_donor_utility_std_vs_shuf_wrist"]["mean_b"] for m in MODEL_ORDER]
    ax.bar(xi - w, u_std, width=w, label="Standard (Ext+Wrist)", color="#2e9f6b")
    ax.bar(xi, u_msk, width=w, label="Donor Masked-Wrist", color="#e08e26")
    ax.bar(xi + w, u_shf, width=w, label="Donor Shuffled-Wrist", color="#c73e3a")
    ax.axhline(0, color="black", lw=0.9)
    for i in range(4):
        ax.text(i - w, u_std[i] + 0.005, f"+{u_std[i]:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax.text(i, u_msk[i] - 0.008, f"{u_msk[i]:.2f}", ha="center", va="top", fontsize=7.2)
        ax.text(i + w, u_shf[i] - 0.008, f"{u_shf[i]:.2f}", ha="center", va="top", fontsize=7.2)
    ax.set_xticks(xi)
    ax.set_xticklabels(MODEL_SHORT)
    ax.set_ylabel("Top-1 Router Donor Utility U(i←j)")
    ax.set_ylim(-0.195, 0.215)
    ax.set_title("C. Removing Wrist Camera Destroys Reuse U")
    ax.legend(frameon=False, loc="upper left", fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    # Inset annotation for DROID shared-wrist vs non-shared-wrist
    ax.text(
        0.50, 0.02,
        "DROID 400-ep Same-Ep L↔R:\nShared Wrist: S R@1=48–63%, ΔU=+0.06\nMasked Wrist: S R@1=0.8–1.8%, ΔU≈0.00",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.28", fc="#f8f9fa", ec="#999999", alpha=0.95),
    )

    fig.suptitle("Experiment B: Confounder-Controlled Counterfactual Donor Tests & Wrist-Camera Removal", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_counterfactual_donor_tests.png")
    plt.close(fig)


def plot_fig4(c):
    """Fig 4: Experiment C — Mutual Edge Purity, Margin Sweep, and Hub Audit."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), gridspec_kw={"width_ratios": [1.2, 1.0, 1.15]})

    # Panel A: Independent Physical Current Match Rate across Edge Types (All 4 models)
    ax = axes[0]
    etypes = [
        ("Random_CrossEp", "Random"),
        ("OneWay_HighU", "One-Way\nHigh-U"),
        ("Mutual_HighU", "Mutual\nHigh-U"),
        ("Router_Top16", "Router\nTop-16"),
        ("RawCos_Top16", "RawCos\nTop-16"),
        ("VisualBoth_Matched", "Visual\nMatched"),
    ]
    xi = np.arange(len(etypes))
    w = 0.20
    for idx_m, mk in enumerate(MODEL_ORDER):
        pa = c["models"][mk]["purity_by_scope"]["all"]
        vals = [pa[ek]["phys_cur_match_pct"] for ek, _ in etypes]
        ax.bar(xi + (idx_m - 1.5) * w, vals, width=w, label=MODEL_SPECS[mk]["short"], color=MODEL_COLORS[mk])
    ax.set_xticks(xi)
    ax.set_xticklabels([l for _, l in etypes], fontsize=8)
    ax.set_ylabel("Physical Current Behavior Match Rate (%)")
    ax.set_title("A. Physical Behavior Purity by Edge Type")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Margin & Quantile Sensitivity Trade-off (M10 & 0x)
    ax = axes[1]
    tags = ["q80_u_gt_0", "q85_m02_r03", "q90_m04_r05", "q95_m06_r08"]
    tlbls = ["q≥0.80\nU>0", "q≥0.85\nm≥0.02", "q≥0.90\nm≥0.04", "q≥0.95\nm≥0.06"]
    xi = np.arange(len(tags))
    cur_m10 = [c["models"]["M10"]["margin_sensitivity_sweep"][t]["phys_cur_match_pct"] for t in tags]
    fut_m10 = [c["models"]["M10"]["margin_sensitivity_sweep"][t]["phys_fut_match_pct"] for t in tags]
    gini_m10 = [c["models"]["M10"]["margin_sensitivity_sweep"][t]["hub_gini"] * 100.0 for t in tags]
    rec_m10 = [c["models"]["M10"]["margin_sensitivity_sweep"][t]["recip_rate_pct"] for t in tags]

    ax.plot(xi, cur_m10, "-o", color="#2e9f6b", lw=2, label="CurMatch% (M10)")
    ax.plot(xi, fut_m10, "-s", color="#e08e26", lw=2, label="FutMatch% (M10)")
    ax.plot(xi, rec_m10, "--^", color="#2b5c8f", lw=1.8, label="Reciprocity%")
    ax.plot(xi, gini_m10, "-D", color="#c73e3a", lw=2, label="Mutual Hub Gini ×100")
    ax.axhline(39.3, color="#2b5c8f", ls=":", lw=1.2, label="0× RawCos Top-16 (39.3%)")
    ax.set_xticks(xi)
    ax.set_xticklabels(tlbls, fontsize=8)
    ax.set_ylabel("Percentage / Gini ×100")
    ax.set_title("B. Margin Sweep: Purity vs Hub Collapse")
    ax.legend(frameon=False, loc="upper left", fontsize=7.4)
    ax.grid(alpha=0.25)

    # Panel C: Hub Audit — Static Ratio & Hub Gini across Graphs & Models
    ax = axes[2]
    metrics_hub = [
        ("0× U-Hub", "0x", "Utility_Ehi"),
        ("0× R16-Hub", "0x", "Router_Top16"),
        ("0× C16-Hub", "0x", "RawCos_Top16"),
        ("M10 R16-Hub", "M10", "Router_Top16"),
        ("M10 C16-Hub", "M10", "RawCos_Top16"),
        ("M50 C16-Hub", "M50", "RawCos_Top16"),
    ]
    y = np.arange(len(metrics_hub))
    h = 0.34
    hub_stat = [c["models"][m]["hub_audits"][g]["profiles"]["top5_hubs"]["static_ratio_pct"] for _, m, g in metrics_hub]
    mid_stat = [c["models"][m]["hub_audits"][g]["profiles"]["mid_25_75"]["static_ratio_pct"] for _, m, g in metrics_hub]
    ginis = [c["models"][m]["hub_audits"][g]["gini"] for _, m, g in metrics_hub]
    ax.barh(y - h / 2, hub_stat, height=h, label="Top-5% Hubs Static%", color="#c73e3a")
    ax.barh(y + h / 2, mid_stat, height=h, label="Mid Donors Static%", color="#7fb3d5")
    for i, gn in enumerate(ginis):
        ax.text(max(hub_stat[i], mid_stat[i]) + 1.2, i, f"Gini={gn:.2f}", va="center", fontsize=7.6, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([l for l, _, _ in metrics_hub], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Static Clip Ratio (%)")
    ax.set_xlim(0, 72)
    ax.set_title("C. Hub Profile: Enriched for Static Clips & Gini")
    ax.legend(frameon=False, loc="lower right", fontsize=7.6)
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle("Experiment C: Mutual Edge Physical Purity, Margin Trade-off, and High In-Degree Hub Audit", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_mutual_edges_and_hub_audit.png")
    plt.close(fig)


def plot_fig5(a, c):
    """Fig 5: Reuse vs Raw Cosine Graph & Exact Mechanistic Diagnosis of Metric Degradation (Q4)."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # Panel A: Evolution 0x -> M10 -> M20 -> M50 (The Trade-off Curve!)
    ax = axes[0]
    xi = np.arange(4)
    c16_cur = [c["models"][m]["purity_by_scope"]["all"]["RawCos_Top16"]["phys_cur_match_pct"] for m in MODEL_ORDER]
    c16_xsc = [c["models"][m]["purity_by_scope"]["cross_scene"]["RawCos_Top16"]["phys_cur_match_pct"] for m in MODEL_ORDER]
    mut_cur = [c["models"][m]["purity_by_scope"]["all"]["Mutual_HighU"]["phys_cur_match_pct"] for m in MODEL_ORDER]
    c16_sds = [c["models"][m]["purity_by_scope"]["all"]["RawCos_Top16"]["same_dataset_pct"] for m in MODEL_ORDER]
    ax.plot(xi, c16_cur, "-o", lw=2.3, color="#2b5c8f", label="RawCos Top-16 CurMatch% (All)")
    ax.plot(xi, c16_xsc, "--o", lw=1.8, color="#2e9f6b", label="RawCos Top-16 CurMatch% (xScene)")
    ax.plot(xi, mut_cur, "-s", lw=2.2, color="#c73e3a", label="Mutual High-U CurMatch% [Metric Target!]")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xi, c16_sds, ":D", lw=2.0, color="#e08e26", label="RawCos Top-16 Same-Dataset% (right)")
    ax2.set_ylabel("Same-Dataset % (RawCos Top-16)", color="#e08e26")
    ax2.set_ylim(40, 100)
    ax.set_xticks(xi)
    ax.set_xticklabels(MODEL_SHORT)
    ax.set_ylabel("Physical Current Behavior Match (%)")
    ax.set_ylim(8, 52)
    ax.set_title("A. Why Metric Degrades Physical Retrieval (Q4)")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper right", fontsize=7.2)
    ax.grid(alpha=0.25)

    # Panel B: Edge Partition — Both (R∩C) vs Only Router vs Only RawCos
    ax = axes[1]
    xi = np.arange(4)
    w = 0.25
    b_cur = [c["models"][m]["reuse_vs_cosine_graph"]["edge_partition_Router_vs_RawCos"]["both_Router_and_RawCos"]["phys_cur_match_pct"] for m in MODEL_ORDER]
    r_cur = [c["models"][m]["reuse_vs_cosine_graph"]["edge_partition_Router_vs_RawCos"]["only_Router_not_RawCos"]["phys_cur_match_pct"] for m in MODEL_ORDER]
    c_cur = [c["models"][m]["reuse_vs_cosine_graph"]["edge_partition_Router_vs_RawCos"]["only_RawCos_not_Router"]["phys_cur_match_pct"] for m in MODEL_ORDER]
    ax.bar(xi - w, b_cur, width=w, label="Both Router ∩ RawCos", color="#2e9f6b")
    ax.bar(xi, c_cur, width=w, label="Only RawCos (not Router)", color="#2b5c8f")
    ax.bar(xi + w, r_cur, width=w, label="Only Router (not RawCos)", color="#c73e3a")
    for i in range(4):
        ax.text(i - w, b_cur[i] + 0.8, f"{b_cur[i]:.1f}", ha="center", fontsize=7.2)
        ax.text(i, c_cur[i] + 0.8, f"{c_cur[i]:.1f}", ha="center", fontsize=7.2)
        ax.text(i + w, r_cur[i] + 0.8, f"{r_cur[i]:.1f}", ha="center", fontsize=7.2)
    ax.set_xticks(xi)
    ax.set_xticklabels(MODEL_SHORT)
    ax.set_ylabel("Physical Current Match Rate (%)")
    ax.set_ylim(0, 62)
    ax.set_title("B. Reuse Graph vs RawCos Graph Edge Partition")
    ax.legend(frameon=False, loc="upper right", fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Graph Asymmetry, Reciprocity, and Alignment
    ax = axes[2]
    xi = np.arange(4)
    c_s = [a["models"][m]["cross_target_spearman"]["C_vs_S"]["mean"] for m in MODEL_ORDER]
    c_u = [a["models"][m]["cross_target_spearman"]["C_vs_U"]["mean"] for m in MODEL_ORDER]
    s_u = [a["models"][m]["cross_target_spearman"]["S_vs_U"]["mean"] for m in MODEL_ORDER]
    u_ut = [a["models"][m]["cross_target_spearman"]["U_vs_UT_symmetry"]["mean"] for m in MODEL_ORDER]
    j_rc = [c["models"][m]["reuse_vs_cosine_graph"]["top16_overlap_Router_vs_RawCos"]["jaccard_mean"] for m in MODEL_ORDER]
    ax.plot(xi, s_u, "-o", lw=2, color="#e08e26", label="Spearman(Router S, Utility U)")
    ax.plot(xi, c_s, "-s", lw=2, color="#2b5c8f", label="Spearman(RawCos C, Router S)")
    ax.plot(xi, c_u, "-^", lw=2, color="#2e9f6b", label="Spearman(RawCos C, Utility U)")
    ax.plot(xi, u_ut, "--D", lw=2, color="#c73e3a", label="Utility Symmetry ρ(U, Uᵀ)")
    ax.plot(xi, j_rc, ":v", lw=2, color="#7d3c98", label="Top-16 Jaccard(Router, RawCos)")
    ax.set_xticks(xi)
    ax.set_xticklabels(MODEL_SHORT)
    ax.set_ylabel("Rank Correlation / Jaccard")
    ax.set_ylim(0, 0.86)
    ax.set_title("C. Graph Alignment & Intrinsic Directionality")
    ax.legend(frameon=False, loc="upper left", fontsize=7.3)
    ax.grid(alpha=0.25)

    fig.suptitle("Reuse Graph vs Raw Cosine Graph & Why Stronger Metric Degrades Fine-Grained Physical Retrieval", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_reuse_vs_cosine_and_metric_degradation.png")
    plt.close(fig)


def plot_fig6(cases):
    """Fig 6: Concrete Qualitative Case Studies (Correct, Spurious, Strictly One-Way)."""
    # Pick 6 telling concrete cases from M10 and 0x
    chosen = [
        ("Correct xDataset (M10)", cases["M10"]["correct_high_utility"][1], "#2e9f6b"),
        ("Correct xScene (M10)", cases["M10"]["correct_high_utility"][0], "#1e8449"),
        ("Spurious Antipodal (M10)\nplace_down ↔ lift_up!", cases["M10"]["spurious_high_utility"][1], "#c73e3a"),
        ("Spurious Opposing (0×)\nplace_down ← lift_up", cases["0x"]["spurious_high_utility"][0], "#a93226"),
        ("Strict One-Way (M10)\nRLB approach ← Chain transp", cases["M10"]["strictly_oneway_utility"][0], "#e08e26"),
        ("Strict One-Way (0×)\nChain transp ← Chain appr", cases["0x"]["strictly_oneway_utility"][1], "#d68910"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 7.2))
    axes = axes.ravel()
    for ax, (title, ex, accent) in zip(axes, chosen):
        e = ex["edge_scores"]
        p = ex["physical_and_visual"]
        q = ex["query"]
        d = ex["donor"]

        keys = ["cur_traj", "fut_traj", "anc_Δz⁰", "vis_ext", "vis_wri", "RawCos", "U(i←j)/2", "U(j←i)/2"]
        vals = [
            p["cur_traj_cos"],
            p["fut_traj_cos"],
            p["anchor_dz_cos"],
            p["vis_ext_cos"],
            p["vis_wrist_cos"],
            e["C_raw_ij"],
            np.clip(e["U_i_from_j"] / 2.0, -1.2, 1.5),
            np.clip(e["U_j_from_i"] / 2.0, -1.2, 1.5),
        ]
        cols = [
            "#2e9f6b" if vals[0] > 0.3 else "#c73e3a",
            "#2e9f6b" if vals[1] > 0.3 else "#c73e3a",
            "#8c564b",
            "#2b5c8f",
            "#5dade2",
            "#7d3c98",
            accent,
            "#7f8c8d",
        ]
        xi = np.arange(len(keys))
        ax.bar(xi, vals, color=cols, edgecolor="white", lw=0.5)
        ax.axhline(0, color="black", lw=0.8)
        for i, v in enumerate(vals):
            raw_v = e["U_i_from_j"] if i == 6 else (e["U_j_from_i"] if i == 7 else v)
            va = "bottom" if v >= 0 else "top"
            dy = 0.04 if v >= 0 else -0.04
            ax.text(i, v + dy, f"{raw_v:+.2f}", ha="center", va=va, fontsize=6.9, fontweight="bold")
        ax.set_xticks(xi)
        ax.set_xticklabels(keys, rotation=32, ha="right", fontsize=7.5)
        ax.set_ylim(-1.35, 1.75)
        ax.set_title(title, color=accent, fontsize=9.8)
        subtitle = (
            f"Q: {q['dataset']} {q['cur_stage']}→{q['fut_stage']} (spd={q['cur_speed']:.2f})\n"
            f"D: {d['dataset']} {d['cur_stage']}→{d['fut_stage']} (inDeg={d['donor_in_deg_Ehi']})\n"
            f"qR=({e['q_rank_ij']:.3f},{e['q_rank_ji']:.3f}), W16={e['W_topk16_ij']:.3f}"
        )
        ax.text(
            0.02, 0.97, subtitle, transform=ax.transAxes, ha="left", va="top", fontsize=6.8,
            bbox=dict(boxstyle="round,pad=0.25", fc="#fafafa", ec="#cccccc", alpha=0.92),
        )
        ax.grid(axis="y", alpha=0.22)

    fig.suptitle("Concrete Edge Case Studies: Correct High-U, Spurious Antipodal High-U, and Strictly One-Way Edges", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_case_studies_edge_examples.png")
    plt.close(fig)


def main() -> None:
    ensure_audit_dirs()
    a, mech, b, c, cases = load_all_results()
    plot_fig1(a)
    plot_fig2(a, mech)
    plot_fig3(b)
    plot_fig4(c)
    plot_fig5(a, c)
    plot_fig6(cases)
    print(f"[Plot DONE] Generated 6 figures in {FIGURES_DIR}", flush=True)


if __name__ == "__main__":
    main()
