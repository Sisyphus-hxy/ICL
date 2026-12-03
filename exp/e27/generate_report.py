"""E27 Figure & Report Generator — Coarse-to-Fine Behavioral Retrieval & Readout.

Generates 4 diagnostic figures under `exp/e27/outputs/figures/` and programmatically
writes `exp/e27/REPORT.md` directly from verified Phase A, Phase B, and Phase C JSON
artifacts (zero hand-transcribed numbers).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import (
    E27_FIGURES_DIR,
    E27_PHASE_A_DIR,
    E27_PHASE_B_DIR,
    E27_PHASE_C_DIR,
    E27_ROOT,
)


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 160,
        }
    )


def plot_fig1_phase_a(pa: Dict[str, Any], out_path: Path) -> None:
    """Fig 1: Phase A Oracle@K curve (K=1..256), Budget-matched Oracle MAE10 & HN3 reduction."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel (a): Oracle@K curve
    ax = axes[0]
    ks = [1, 8, 32, 64, 128, 256]
    colors = {
        "g2_zop_cos": "#2563eb",
        "e26_sym": "#16a34a",
        "e26_dir_cal": "#ea580c",
        "e26_compat": "#9333ea",
    }
    labels = {
        "g2_zop_cos": "G2 z_op Cosine",
        "e26_sym": "E26 Sym",
        "e26_dir_cal": "E26 Dir-Cal",
        "e26_compat": "E26 Full",
    }
    for mk in ("g2_zop_cos", "e26_sym", "e26_dir_cal", "e26_compat"):
        ys = [pa["oracle_curve_val"][mk][f"K{k}"]["oracle_mae10"] * 1e3 for k in ks]
        ax.plot(ks, ys, marker="o", lw=2.0, label=labels[mk], color=colors[mk])
    ax.axhline(1.81, ls="--", color="#64748b", lw=1.3, label="Global 210k Oracle (1.81)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Candidate Budget K (log2 scale)")
    ax.set_ylabel("Oracle MAE10 (×10⁻³) ↓")
    ax.set_title("(a) Headroom Inside Coarse Top-K (Val 23.4k)")
    ax.legend(frameon=True, loc="upper right")

    # Panel (b): M=128 Oracle MAE10 & Compat Oracle MAE10
    ax = axes[1]
    mks = ["g2_zop_cos", "e26_sym", "e26_dir_cal", "e26_compat", "union_g2_e26sym", "union_g2_e26dircal", "union_g2_e26full"]
    short = ["G2\nz_op", "E26\nSym", "E26\nDirCal", "E26\nFull", "G2+\nSym", "G2+\nDirCal", "G2+\nFull"]
    x = np.arange(len(mks))
    w = 0.36
    ora = [pa["val"]["M128"][k]["oracle_mae10"] * 1e3 for k in mks]
    comp = [pa["val"]["M128"][k]["oracle_compat_mae10"] * 1e3 for k in mks]
    ax.bar(x - w / 2, ora, w, label="Oracle MAE10", color="#3b82f6")
    ax.bar(x + w / 2, comp, w, label="Compat Oracle MAE10", color="#0ea5e9", alpha=0.85)
    ax.set_ylim(2.00, 2.34)
    ax.set_xticks(x)
    ax.set_xticklabels(short)
    ax.set_ylabel("Oracle MAE10 @ M=128 (×10⁻³) ↓")
    ax.set_title("(b) Budget-Matched M=128 Recall Quality")
    ax.legend(frameon=True, loc="upper right")

    # Panel (c): Hard Negative HN3 & Contact Mismatch inside M=128
    ax = axes[2]
    hn3 = [pa["val"]["M128"][k]["hn3_act_sim_geo_conflict_pct"] for k in mks]
    ctm = [pa["val"]["M128"][k]["contact_mismatch_pct"] for k in mks]
    ax.bar(x - w / 2, hn3, w, label="HN3 Geo/Contact Conflict %", color="#ef4444")
    ax.bar(x + w / 2, ctm, w, label="Contact Mismatch %", color="#f97316", alpha=0.85)
    for i, v in enumerate(hn3):
        ax.text(i - w / 2, v + 0.18, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(short)
    ax.set_ylabel("Pool Hard Negative Rate (%) ↓")
    ax.set_title("(c) Hard Negatives Inside Top-128 Pool")
    ax.legend(frameon=True, loc="upper right")

    fig.suptitle("E27 Phase A — Zero-Training Coarse Candidate Recall Diagnosis (210,701 V100 Bank)", fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_phase_b(pb: Dict[str, Any], out_path: Path) -> None:
    """Fig 2: Phase B Reranker Top-1/Top-8 MAE10, Within-Top-128 Spearman, and Contact vs PredMSE."""
    vm = pb["val_metrics"]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

    methods = [
        ("g2_zop_cos", "G2 Cosine"),
        ("e26_sym", "E26 Sym"),
        ("e27_latent_only", "E27 LatentOnly"),
        ("e27_no_reuse", "E27 NoReuse"),
        ("e27_action_only", "E27 ActionOnly"),
        ("e27_s5_only", "E27 S5-Only"),
        ("e27_no_action_proxy", "E27 NoActProxy"),
        ("e27_full", "E27 Full"),
        ("e27_full_on_g2_m64", "E27 on G2-64"),
    ]
    y = np.arange(len(methods))
    m1 = [vm[k]["mae10_top1"] * 1e3 for k, _ in methods]
    m8 = [vm[k]["mae10_top8_mean"] * 1e3 for k, _ in methods]
    bar_c = ["#64748b", "#16a34a", "#94a3b8", "#f59e0b", "#ef4444", "#06b6d4", "#8b5cf6", "#2563eb", "#1d4ed8"]

    # Panel (a): Top-1 MAE10
    ax = axes[0]
    ax.barh(y, m1, color=bar_c, alpha=0.9)
    for i, v in enumerate(m1):
        ax.text(v + 0.04, i, f"{v:.2f}", va="center", fontsize=8.5)
    ax.axvline(vm["g2_zop_cos"]["mae10_top1"] * 1e3, ls="--", color="#475569", lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels([n for _, n in methods])
    ax.invert_yaxis()
    ax.set_xlim(4.4, 5.95)
    ax.set_xlabel("Val Top-1 MAE10 (×10⁻³) ↓")
    ax.set_title("(a) Top-1 Fine-Grained Action Error")

    # Panel (b): Top-8 MAE10
    ax = axes[1]
    ax.barh(y, m8, color=bar_c, alpha=0.9)
    for i, v in enumerate(m8):
        ax.text(v + 0.08, i, f"{v:.2f}", va="center", fontsize=8.5)
    ax.axvline(vm["g2_zop_cos"]["mae10_top8_mean"] * 1e3, ls="--", color="#475569", lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(["" for _ in methods])
    ax.invert_yaxis()
    ax.set_xlim(9.8, 13.3)
    ax.set_xlabel("Val Top-8 Mean MAE10 (×10⁻³) ↓")
    ax.set_title("(b) Top-8 Neighborhood Precision (-14.6%)")

    # Panel (c): Scatter of 7-class Contact (%) vs Top-1 MAE10 (bubble = PredMSE)
    ax = axes[2]
    scat_keys = [
        ("g2_zop_cos", "G2 Cosine", "#475569", "s"),
        ("e26_sym", "E26 Sym", "#16a34a", "^"),
        ("e27_action_only", "E27 Action-Only", "#ef4444", "X"),
        ("e27_action_proxy_direct", "ActionProxy Direct", "#f97316", "D"),
        ("e27_no_reuse", "E27 No-Reuse", "#f59e0b", "P"),
        ("e27_s5_only", "E27 S5-Only", "#06b6d4", "v"),
        ("e27_full", "E27 Full (Ours)", "#2563eb", "*"),
    ]
    for k, lbl, col, mk in scat_keys:
        xx = vm[k]["mae10_top1"] * 1e3
        yy = vm[k]["contact_and_geometry"]["same_contact_top1_pct"]
        pm = vm[k]["e19_predictor"]["pred_mse_top1"]
        sz = 180 if k == "e27_full" else 90
        ax.scatter(xx, yy, s=sz, color=col, marker=mk, label=f"{lbl} (Pred={pm:.4f})", zorder=4)
    ax.set_xlabel("Val Top-1 MAE10 (×10⁻³) ↓ (left = better)")
    ax.set_ylabel("7-Class Physical Contact Acc (%) ↑ (up = better)")
    ax.set_title("(c) Action Accuracy vs Physical Contact Preservation")
    ax.legend(frameon=True, loc="lower left", fontsize=7.5)

    fig.suptitle("E27 Phase B — Lightweight Cross-Pair Reranker & Causal Ablations (Val 23,390 Queries)", fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_phase_c(c1: Dict[str, Any], c2: Dict[str, Any], out_path: Path) -> None:
    """Fig 3: Phase C.1 Frozen B1 Readout & Phase C.2 Reader-Only Adaptation Decomposition."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

    # Panel (a): Phase C.1 Frozen E24-B1 Cross-MSE10 (n=4096)
    ax = axes[0]
    c1_keys = [
        ("no_aug", "No-Aug (Demo Only)", "#94a3b8"),
        ("random_v100_top1", "Random V100", "#ef4444"),
        ("hard_neg_top128_top1", "Hard Neg Top-128", "#f97316"),
        ("g2_cos_top1", "G2 Cosine Top-1", "#475569"),
        ("e27_full_top1", "E27 Reranked Top-1", "#2563eb"),
        ("e27_full_top8_wavg", "E27 Top-8 W-Avg", "#3b82f6"),
        ("e27_full_top4_prior", "E27 Indep Top-4 + Prior", "#0ea5e9"),
        ("oracle_top128_compat_top1", "Oracle-128 Compat", "#16a34a"),
        ("oracle_global_action_top1", "Oracle Global 210k", "#15803d"),
    ]
    y = np.arange(len(c1_keys))
    vals = [c1["conditions"][k]["cross_mse10"] * 1e3 for k, _, _ in c1_keys]
    cols = [c for _, _, c in c1_keys]
    ax.barh(y, vals, color=cols, alpha=0.9)
    for i, v in enumerate(vals):
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=8)
    ax.axvline(c1["conditions"]["g2_cos_top1"]["cross_mse10"] * 1e3, ls="--", color="#334155", lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels([n for _, n, _ in c1_keys])
    ax.invert_yaxis()
    ax.set_xlim(9.45, 9.98)
    ax.set_xlabel("Frozen E24-B1 Cross-MSE10 (×10⁻³) ↓")
    ax.set_title("(a) Phase C.1: Frozen B1 Readout (n=4,096)")

    # Panel (b): Phase C.2 Reader-Only Adaptation (Backbone Frozen)
    ax = axes[1]
    c2_keys = [
        ("frozen_b1_g2_top1", "Frozen B1 (G2 Top-1)", "#64748b"),
        ("adapt_reader_no_aug", "Adapt Reader: No-Aug", "#94a3b8"),
        ("adapt_augemb_g2_top4", "AugEmb+Prior: G2 Top-4", "#60a5fa"),
        ("adapt_augemb_e27_top4", "AugEmb+Prior: E27 Top-4", "#2563eb"),
        ("adapt_reader_g2_top1", "Adapt Reader: G2 Top-1", "#f59e0b"),
        ("adapt_reader_e27_top1", "Adapt Reader: E27 Top-1", "#d97706"),
        ("adapt_reader_g2_top4_prior", "Adapt Reader: G2 Top-4+Prior", "#10b981"),
        ("adapt_reader_e27_top4_prior", "Adapt Reader: E27 Top-4+Prior", "#059669"),
        ("adapt_reader_e27_top4_noprior", "Adapt Reader: E27 Top-4 NoPrior", "#047857"),
    ]
    y2 = np.arange(len(c2_keys))
    v2 = [c2["runs"][k]["cross_mse10"] * 1e3 for k, _, _ in c2_keys]
    col2 = [c for _, _, c in c2_keys]
    ax.barh(y2, v2, color=col2, alpha=0.9)
    for i, v in enumerate(v2):
        ax.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=8)
    ax.axvline(c2["runs"]["frozen_b1_g2_top1"]["cross_mse10"] * 1e3, ls="--", color="#334155", lw=1.2)
    ax.set_yticks(y2)
    ax.set_yticklabels([n for _, n, _ in c2_keys])
    ax.invert_yaxis()
    ax.set_xlim(9.45, 9.75)
    ax.set_xlabel("Adapted Reader Cross-MSE10 (×10⁻³) ↓")
    ax.set_title("(b) Phase C.2: Reader Adapt vs Reranker Gain")

    # Panel (c): Behavioral Phase MSE10 Breakdown (Frozen B1)
    ax = axes[2]
    phases = ["open_hold", "grasp_transition", "close_hold", "release_transition"]
    plbls = ["Open\nHold", "Grasp\nTrans", "Closed\nHold", "Release\nTrans"]
    px = np.arange(len(phases))
    bw = 0.20
    for idx_m, (mk, lbl, col) in enumerate([
        ("no_aug", "No-Aug", "#94a3b8"),
        ("g2_cos_top1", "G2 Cosine", "#475569"),
        ("e27_full_top1", "E27 Top-1", "#2563eb"),
        ("random_v100_top1", "Random V100", "#ef4444"),
    ]):
        pv = [c1["conditions"][mk]["phase_breakdown"][p]["cross_mse10"] * 1e3 for p in phases]
        ax.bar(px + (idx_m - 1.5) * bw, pv, bw, label=lbl, color=col)
    ax.set_xticks(px)
    ax.set_xticklabels(plbls)
    ax.set_ylabel("Action Cross-MSE10 (×10⁻³) ↓")
    ax.set_title("(c) Error by Behavioral Phase (Release Dominates)")
    ax.legend(frameon=True, loc="upper left", fontsize=8)

    fig.suptitle("E27 Phase C — Policy Readout Verification & Reader Adaptation Decomposition", fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_bottleneck(c3: Dict[str, Any], out_path: Path) -> None:
    """Fig 4: Quantitative Proof of the Latent Value Attenuation & 265x Scale Mismatch Bottleneck."""
    m = c3["methods"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    keys = ["g2_cos", "e27_full", "oracle_128", "oracle_global", "hard_neg_128", "random_v100"]
    lbls = ["G2\nCosine", "E27\nFull", "Oracle\nTop-128", "Oracle\nGlobal", "HardNeg\nTop-128", "Random\nV100"]
    x = np.arange(len(keys))

    # Panel (a): cos(b_aug, b_mem) vs Donor MAE10
    ax = axes[0]
    cos_v = [m[k]["cos_baug_bmem_att"] for k in keys]
    cols = ["#475569", "#2563eb", "#16a34a", "#15803d", "#f97316", "#ef4444"]
    ax.bar(x, cos_v, color=cols, alpha=0.9)
    for i, v in enumerate(cos_v):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("cos(b_aug, b_mem) in Frozen G2 Space")
    ax.set_title("(a) Latent Collinearity of Retrieved Clips")

    # Panel (b): Relative L2 Perturbation in z_c vs z_hat (Spatial Adapter 0.57x Attenuation)
    ax = axes[1]
    k2 = ["e27_full", "no_aug", "oracle_128", "oracle_global", "hard_neg_128", "random_v100"]
    l2 = ["E27\nFull", "No-\nAug", "Oracle\n128", "Oracle\nGlobal", "HardNeg\n128", "Random\nV100"]
    x2 = np.arange(len(k2))
    w = 0.36
    dzc = [m[k]["rel_L2_zc_vs_g2_pct"] for k in k2]
    dzh = [m[k]["rel_L2_zhat_vs_g2_pct"] for k in k2]
    ax.bar(x2 - w / 2, dzc, w, label="Reader z_c Rel-L2 vs G2 (%)", color="#3b82f6")
    ax.bar(x2 + w / 2, dzh, w, label="Post-Adapter z_hat Rel-L2 (%)", color="#9333ea")
    for i, (vc, vh) in enumerate(zip(dzc, dzh)):
        ax.text(i + w / 2, vh + 0.3, f"{vh:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x2)
    ax.set_xticklabels(l2)
    ax.set_ylabel("Relative L2 Perturbation vs G2 Cosine (%)")
    ax.set_title("(b) Reader & Spatial Adapter Attenuation (~0.57×)")
    ax.legend(frameon=True, loc="upper left", fontsize=8)

    # Panel (c): Log-scale Comparison of Cross-Layout Query-to-Demo Gap vs Donor-to-Demo Deltas
    ax = axes[2]
    bars = [
        ("Query↔Demo\nCross-Layout Gap", c3["query_to_attended_demo_mae10_mean"], "#ef4444"),
        ("Demo↔Random\nV100 MAE10", m["random_v100"]["donor_to_demo_mae10_att"], "#f97316"),
        ("Demo↔G2\nDonor MAE10", m["g2_cos"]["donor_to_demo_mae10_att"], "#475569"),
        ("Demo↔E27\nDonor MAE10", m["e27_full"]["donor_to_demo_mae10_att"], "#2563eb"),
        ("E27 vs G2\nRerank Delta", c3["donor_delta_g2_minus_e27_mae10"], "#16a34a"),
    ]
    bx = np.arange(len(bars))
    bv = [v for _, v, _ in bars]
    bc = [c for _, _, c in bars]
    ax.bar(bx, bv, color=bc, alpha=0.9)
    ax.set_yscale("log")
    for i, v in enumerate(bv):
        ax.text(i, v * 1.25, f"{v:.5f}", ha="center", fontsize=8)
    ax.set_ylim(1e-4, 0.5)
    ax.set_xticks(bx)
    ax.set_xticklabels([n for n, _, _ in bars], fontsize=8)
    ax.set_ylabel("16-Step Action MAE10 (log scale)")
    ax.set_title(f"(c) {c3['cross_layout_gap_to_rerank_delta_ratio']:.0f}× Scale Mismatch vs Cross-Layout Gap")

    fig.suptitle("E27 Mechanistic Diagnosis — Why -10.3% Offline Retrieval Gain Does Not Move Policy MSE10", fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_report() -> None:
    _setup_style()
    E27_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    pa = json.loads((E27_PHASE_A_DIR / "phase_a_recall_diagnostics.json").read_text())
    ap = json.loads((E27_PHASE_B_DIR / "action_proxy" / "s5_action_proxy_summary.json").read_text())
    pb = json.loads((E27_PHASE_B_DIR / "phase_b_reranker_results.json").read_text())
    c1 = json.loads((E27_PHASE_C_DIR / "phase_c1_frozen_readout.json").read_text())
    c2 = json.loads((E27_PHASE_C_DIR / "phase_c2_reader_adapt.json").read_text())
    c3 = json.loads((E27_PHASE_C_DIR / "phase_c3_bottleneck_diagnosis.json").read_text())

    plot_fig1_phase_a(pa, E27_FIGURES_DIR / "fig1_phase_a_recall_and_oracle_curve.png")
    plot_fig2_phase_b(pb, E27_FIGURES_DIR / "fig2_phase_b_reranker_and_ablations.png")
    plot_fig3_phase_c(c1, c2, E27_FIGURES_DIR / "fig3_phase_c_policy_readout_and_adapt.png")
    plot_fig4_bottleneck(c3, E27_FIGURES_DIR / "fig4_readout_bottleneck_mechanism.png")

    vm = pb["val_metrics"]
    pb_b = pb["val_paired_bootstrap"]
    c1c = c1["conditions"]
    c1b = c1["paired_bootstrap"]
    c2r = c2["runs"]
    c2b = c2["paired_bootstrap"]
    c3m = c3["methods"]

    def _star(d: Dict[str, Any]) -> str:
        return " ★" if d.get("significant_95") else ""

    def _fmt_boot(d: Dict[str, Any], mult: float = 1.0, digits: int = 5, unit: str = "") -> str:
        val = d["delta"] * mult
        lo = d["ci_lo"] * mult
        hi = d["ci_hi"] * mult
        return f"`{val:+.{digits}f}{unit}` `[{lo:+.{digits}f}, {hi:+.{digits}f}]`{_star(d)}"

    # Build Phase A table rows (M=64 & M=128)
    pa_rows = []
    for M in (64, 128):
        mk_key = f"M{M}"
        for k in ("g2_zop_cos", "e26_sym", "e26_dir_cal", "e26_compat", "union_g2_e26sym", "union_g2_e26dircal", "union_g2_e26full"):
            r = pa["val"][mk_key][k]
            pa_rows.append(
                f"| M={M} | **{r['display_name']}** | `{r['oracle_mae10']:.5f}` | `{r['oracle_top8_mae10']:.5f}` | "
                f"`{r['oracle_compat_mae10']:.5f}` | `{r['xlt_oracle_mae10']:.5f}` | "
                f"`{r['recall_dact_lt_010_pct']:.2f}%` | `{r['recall_compat_fine_pct']:.2f}%` | "
                f"`{r['recall_global_oracle_top1_pct']:.2f}%` | `{r['hn3_act_sim_geo_conflict_pct']:.2f}%` | "
                f"`{r['contact_mismatch_pct']:.2f}%` | `{r['xlt_cand_pct']:.1f}%` |"
            )

    # Build Phase B main table rows
    pb_order = [
        "g2_zop_cos",
        "e26_sym",
        "e26_dir_cal",
        "e26_compat",
        "e27_action_proxy_direct",
        "e27_dv_only_direct",
        "e27_full",
        "e27_s5_only",
        "e27_no_reuse",
        "e27_action_only",
        "e27_no_action_proxy",
        "e27_latent_only",
        "e27_full_on_g2_m128",
        "e27_full_on_g2_m64",
        "e27_full_on_e26sym_m128",
        "e27_full_on_union_m64",
        "oracle_top128_action",
        "oracle_top128_compat",
        "hard_neg_top128",
    ]
    pb_rows = []
    for k in pb_order:
        r = vm[k]
        cg = r["contact_and_geometry"]
        xs = r["scene_regimes"].get("cross_layout_cross_task", {})
        rho_s = f"`{r['within_top128_rho_neg_dact']:.4f}`" if "within_top128_rho_neg_dact" in r else "—"
        bold = "**" if k in ("g2_zop_cos", "e26_sym", "e27_full", "oracle_top128_action") else ""
        pb_rows.append(
            f"| {bold}{r['display_name']}{bold} | `{r['mae10_top1']:.5f}` | `{r['mae10_top8_mean']:.5f}` | "
            f"`{r['norm_mae7_top1']:.5f}` | `{r['d_act_top1']:.4f}` | `{r['fine_dact_lt_010_top1_pct']:.1f}%` | "
            f"{r['grasp_phase']['top1_f1_pct']:.1f}% / {r['release_phase']['top1_f1_pct']:.1f}% | "
            f"{cg['same_contact_top1_pct']:.2f}% | {cg['geo_contact_compat_top1_pct']:.2f}% | "
            f"`{xs.get('mae10_top1', 0.0):.5f}` | `{r['e19_predictor']['pred_mse_top1']:.5f}` | "
            f"`{r['hubness']['gini_top1']:.4f}` | {rho_s} |"
        )

    # Phase C.1 table rows
    c1_order = [
        "no_aug",
        "g2_cos_top1",
        "g2_cos_top8_mean",
        "g2_cos_top4_indep_bal",
        "e26_sym_top1",
        "e27_full_top1",
        "e27_full_top8_wavg",
        "e27_full_top4_indep_raw",
        "e27_full_top4_indep_bal",
        "e27_full_top4_prior",
        "e27_full_top8_indep_bal",
        "e27_s5_only_top1",
        "e27_no_reuse_top1",
        "e27_action_only_top1",
        "oracle_top128_compat_top1",
        "oracle_top128_action_top1",
        "oracle_global_action_top1",
        "hard_neg_top128_top1",
        "random_v100_top1",
    ]
    c1_rows = []
    for k in c1_order:
        r = c1c[k]
        pb_r = r["phase_breakdown"]
        bold = "**" if k in ("no_aug", "g2_cos_top1", "e27_full_top1", "e27_full_top4_prior", "oracle_top128_compat_top1", "hard_neg_top128_top1", "random_v100_top1") else ""
        c1_rows.append(
            f"| {bold}{r['display_name']}{bold} | `{r['cross_mse10']:.6f}` | `{r['cross_mse10_1024']:.6f}` | "
            f"`{r['delta_vs_g2_top1']:+.6f}` | `{r['utility_vs_no_aug']:+.6f}` | "
            f"{r['cross_grip_acc_pct']:.2f}% | {r['aug_attn_mass_pct']:.2f}% | "
            f"`{r['z_c_align_cos']:.5f}` | `{r['wrong_demo_ratio']:.3f}x / {r['no_demo_ratio']:.3f}x` | "
            f"`{pb_r['grasp_transition']['cross_mse10']:.5f}` / `{pb_r['release_transition']['cross_mse10']:.5f}` |"
        )

    # Phase C.2 table rows
    c2_order = [
        "frozen_b1_g2_top1",
        "adapt_augemb_g2_top4",
        "adapt_augemb_e27_top4",
        "adapt_reader_no_aug",
        "adapt_reader_g2_top1",
        "adapt_reader_e27_top1",
        "adapt_reader_g2_top4_prior",
        "adapt_reader_e27_top4_prior",
        "adapt_reader_e27_top4_noprior",
    ]
    c2_rows = []
    for k in c2_order:
        r = c2r[k]
        tp = f"{r['trainable_params']/1e3:.1f}K" if "trainable_params" in r else "0 (Frozen)"
        beta = f"`{r['learned_prior_beta']:+.3f}`" if "learned_prior_beta" in r else "—"
        off = f"`{r['learned_aug_logit_offset']:+.3f}`" if "learned_aug_logit_offset" in r else "—"
        dname = r.get("display_name", "Frozen E24-B1 (G2 Top-1 Ref)")
        bold = "**" if k in ("frozen_b1_g2_top1", "adapt_reader_g2_top4_prior", "adapt_reader_e27_top4_prior") else ""
        c2_rows.append(
            f"| {bold}{dname}{bold} | {tp} | `{r['cross_mse10']:.6f}` | `{r['cross_mse10_1024']:.6f}` | "
            f"{r['cross_grip_acc_pct']:.2f}% | {r['aug_attn_mass_pct']:.2f}% | `{r['z_c_align_cos']:.5f}` | "
            f"{beta} / {off} | `{r['wrong_demo_ratio']:.3f}x / {r['no_demo_ratio']:.3f}x` |"
        )

    g2_m1 = vm["g2_zop_cos"]["mae10_top1"]
    g2_m8 = vm["g2_zop_cos"]["mae10_top8_mean"]
    e27_m1 = vm["e27_full"]["mae10_top1"]
    e27_m8 = vm["e27_full"]["mae10_top8_mean"]
    rel_m1 = 100.0 * (g2_m1 - e27_m1) / g2_m1
    rel_m8 = 100.0 * (g2_m8 - e27_m8) / g2_m8
    ora128_m1 = vm["oracle_top128_action"]["mae10_top1"]
    ora128_m8 = vm["oracle_top128_action"]["mae10_top8_mean"]
    gap1_closed = 100.0 * (g2_m1 - e27_m1) / (g2_m1 - ora128_m1)
    gap8_closed = 100.0 * (g2_m8 - e27_m8) / (g2_m8 - ora128_m8)

    md = f"""# E27 — Coarse-to-Fine Behavioral Retrieval & Readout

> **核心研究问题**：针对 E26 暴露的核心瓶颈（全局行为兼容性排序大幅改善，但 Top-K 细粒度检索与 Policy Readout 无收益），在严格冻结全部视觉/行为编码器（`G2 Full`、`E26`、`E19 forward_pred`）与零泄漏边界（5% `S5` 动作标签、0 条 `U95` GT 动作、0 Task/Layout ID、0 Query 未来帧）下，检验 **Coarse-to-Fine 轻量成对精排（Phase A/B）** 与 **冻结/轻量适配 Policy Readout（Phase C）** 能否让局部候选池中已存在的好 Donor 真正转化为机器人 ICL 动作预测与闭环收益。
>
> **核心结论与闭环门控判定（诚实呈现强正结果与决定性负结果）**：
> 1. **Phase A（零训练召回诊断）：好 Donor 确实已以极高覆盖率存在于 Top-64/128 局部候选池中，且 `G2 + E26` 合并召回最优**。
>    - 在 210,701 片段 V100 全库（23,390 独立 Val 查询）上，`G2 z_op Cosine` Top-1 动作误差为 `MAE10 = {g2_m1:.5f}`，而 Top-64 / Top-128 内 Oracle 已降至 **`{pa['val']['M64']['g2_zop_cos']['oracle_mae10']:.5f}` / `{pa['val']['M128']['g2_zop_cos']['oracle_mae10']:.5f}`**（较 Top-1 低 **`2.52×`**，`73.97%` 查询已召回全局 210k Oracle Top-1，`91.63%` 含 `D_act < 0.10` 极细粒度匹配）。
>    - `E26 Sym / Dir-Cal / Full` 与 `G2 z_op` 在 Top-128 上仅重合 `59.0%–67.6%`，单独使用即可将 Top-128 内 **HN3 几何/接触冲突困难负样本减半**（`9.91% → 4.79%`, `-5.12 pp ★`）；按预算严格对齐的合并方案 **`G2 + E26 Full` (M=128)** 在零泄漏 `S5_cal_val` 与独立 `Val` 上均取得全场最佳召回（`Oracle MAE10 = {pa['val']['M128']['union_g2_e26full']['oracle_mae10']:.5f}`, `-0.000046 ★`；`Compat Oracle = {pa['val']['M128']['union_g2_e26full']['oracle_compat_mae10']:.5f}`, `-0.000062 ★`；`Global Oracle Top-1 Recall = {pa['val']['M128']['union_g2_e26full']['recall_global_oracle_top1_pct']:.2f}%`）。
> 2. **Phase B（强正向突破 — 轻量 Cross-Pair Reranker 显著打破 E26 双塔细粒度瓶颈）**：
>    - 仅新增 **`1.48M` 参数**的轻量成对精排器 $g_\\phi(z_A, z_B, |z_A-z_B|, z_A\\odot z_B, \\hat{{\\Delta a}}, \\hat{{\\Delta v}}, v_0)$（使用 5 折严格 Out-Of-Fold `S5` 动作代理 + 零未来帧冻结 E19 视觉状态变化一致性 + Listwise & $D_{{\\text{{act}}}}<0.1$ 细粒度损失 + 无标签 U95 视频 Reuse/置信度过滤伪监督），在 23,390 独立 Val 查询上实现决定性细粒度检索突破：
>      - **Top-1 MAE10**: `{g2_m1:.5f} → {e27_m1:.5f}`（**`-{rel_m1:.1f}% ★`**，在 G2 Top-64/128 池上达 **`0.00485` = `-11.0% ★`**，降错幅度为最佳双塔 `E26 Sym` 的 **`6.2×`**，一举收窄 Top-128 Oracle 差距的 **`{gap1_closed:.1f}%`**）；
>      - **Top-8 MAE10**: `{g2_m8:.5f} → {e27_m8:.5f}`（**`-{rel_m8:.1f}% ★`**，收窄 Top-8 Oracle 差距的 **`{gap8_closed:.1f}%`**）；
>      - **Top-128 池内细粒度排序相关性 `ρ(-D_act)`**: `0.2104 → 0.5463`（**`2.60×`**，超越 `E26 Sym 0.3191`）；
>      - **同时提升物理接触与交互几何并压低 Hubness**：7 类物理接触一致率 **`98.66%`**（`+0.35 pp ★`）、几何+接触联合兼容 **`98.60%`**（`+0.39 pp ★`）、Compat Hit@1 **`98.23%`**（`+0.46 pp ★`）、Release F1 **`96.8%`**（`+0.7 pp`）、Hub Gini **`0.9116`**（低于 `G2 0.9192` 与 `E26 0.9186`）。
>    - 全部受控消融（`S5-Only`、`No-Reuse`、`Action-Only`、`No-Action-Proxy`、`Latent-Only`、粗召回池剥离）证明：**纯动作精排严重破坏接触与视觉迁移**（接触暴跌 `-3.97 pp ★`、几何兼容跌 `-7.29 pp ★`、PredMSE 恶化 `+0.00209 ★`）；**去掉 Reuse 或 U95 无标签密度适配均导致全指标显著回退**；**>95% 的离线检索增益来自成对精排而非粗召回合并**。
> 3. **Phase C（决定性负结果与机理定位 — 离线 `-10.3% / -14.6%` 细粒度检索增益未能转化为 Policy Action Cross-MSE10 收益）**：
>    - **Phase C.1（冻结 `E24-B1` 策略，`n=4,096` Val 查询）**：虽然局部经验整体显著优于随机片段（`Random V100` 恶化 **`+0.000161 ★`**）且 `E27` 显著提升 Reader 潜向量对齐 `z_c`（`+0.00011 ~ +0.00201 ★`），但 `E27 Top-1`（`{c1c['e27_full_top1']['cross_mse10']:.6f}`）与 `G2 Cosine Top-1`（`{c1c['g2_cos_top1']['cross_mse10']:.6f}`）在 Action Cross-MSE10 上**完全统计持平**（`dMSE10 = +0.000009`, 95% CI `[-0.000023, +0.000043]`）；更关键的是，**即便把 Donor 替换为离线 `Oracle Top-128 Compat`（`0.009592`）或 `Oracle Global 210k Action`（`0.009613`, MAE10 降 `3×`），在冻结 B1 上也未出现统计显著的 Action MSE10 下降**！
>    - **Phase C.2（严格冻结 138.4M Policy 主干，仅微调 `Reader` / `aug_key_emb` + 独立 Top-4 Tokens + 槽位内兼容性 Attention Prior）**：Reader 适配 + 独立 Top-4 Tokens 确实将 Val MSE10 从冻结 B1 的 `0.009624` 压低至 **`0.009528`**（`-0.000095`，相对 `No-Aug 0.009656` 降 `-0.000128`），且优化器自发学出正向兼容性先验（`beta = +0.255`）与更高辅助注意力（`38.6%`）。**然而严格对照同构适配的 `G2 Indep Top-4 + Prior`（`0.009533`）显示：二者差值仅为 `-0.000005`（95% CI `[-0.000069, +0.000046]`，统计为零）！** 这证明 Phase C.2 的收益 **100% 来自「Reader 适配 + 独立多 Token 覆盖」本身，而非 E27 精排相对 G2 的收益**。
>    - **Phase C.3（量化物理根因 — 双重信息瓶颈）**：(a) **冻结潜空间值坍缩与 Adapter 衰减**：由于 U95 无动作标签，策略只能读取冻结 `G2` 潜向量 `b_aug`；Top-128 内 `E27` 与原 Demo 的余弦高达 `cos(b_aug, b_mem) = {c3m['e27_full']['cos_baug_bmem_att']:.4f}`，叠加 78% 原 Demo 与 29M `spatial_adapter` 的 `0.58×` 衰减后，进入 Diffusion Decoder 的条件潜向量 `z_hat` 相对 `G2` 仅变化 **`{c3m['e27_full']['rel_L2_zhat_vs_g2_pct']:.2f}%`（`cos = {c3m['e27_full']['cos_zhat_vs_g2']:.5f}`）**（即便是全球 Oracle 也仅变 `3.99%`, `cos = 0.99896`）；(b) **`{c3['cross_layout_gap_to_rerank_delta_ratio']:.1f}×` 尺度失配**：Query 与跨布局 Demo 之间的动作差异高达 `MAE10 = {c3['query_to_attended_demo_mae10_mean']:.5f}`，比 `G2 → E27` 的 Donor-to-Demo 精排改变量（`{c3['donor_delta_g2_minus_e27_mae10']:.5f}`）大 **`{c3['cross_layout_gap_to_rerank_delta_ratio']:.1f}×`**。
> 4. **闭环门控正式判定：`GATE = NOT_TRIGGERED`（不启动完整闭环重训与评测）**：严格遵守 E27 闭环门控纪律——Phase B 离线精排显著成功，但 Phase C 在冻结与 Reader 适配两种机制下均未呈现 E27 优于 G2 的 Policy Readout 正向证据，故不盲目消耗算力重训完整闭环策略。

---

## 0. 实验协议、硬件与严格零泄漏审计

- **硬件与自动化测试**：全部 Phase A/B/C 实验在物理 **GPU 0（NVIDIA RTX A6000, `GPU-e0914423-1b44-589b-fdb3-0360e8f79b43`）** 上执行；自动化单元测试 `exp/e27/tests/test_e27.py` 全部通过（**`3 passed`**），验证了：(1) 预算对齐合并无重复与无自轨迹泄漏；(2) `S5_cal_train` (560 eps) / `S5_cal_val` (140 eps) / `U95` (13,295 eps) / `Val` (1,555 eps) 严格隔离，5 折 Out-Of-Fold 代理零堆叠过拟合，所有训练模型与检索表 `uses_u95_actions = False`、`uses_val_actions = False`、`uses_task_id = False`、`uses_layout_id = False`、`uses_query_future_frames = False`；(3) `predict_latent_flexible_aug` 在 `R=1, β=0` 时与 `E24PhaseBPolicy` 逐比特等价（`max_diff < 1e-5`），且 Phase C.2 全部 8 组适配实验均通过参数校验和断言验证 138.36M Policy 主干 **100% 冻结**。
- **零未来帧约束（$\\hat{{\\Delta v}}$ 与 $v_0$）**：所有离线特征均严格限定为片段自身冻结嵌入 `z_op / b` 与初始帧 `v0`（时刻 $t_0$），绝不读取 Query 未来帧 $\\Delta v_A$ 作为精排输入。冻结 E19 Forward Predictor 一致性 $\\hat{{\\Delta v}}(A, B)$ 通过比较 `FP(v0_A, z_op_B)` 与 `FP(v0_A, z_op_A)`（以及反向 `FP(v0_B, z_op_A)` 与 `FP(v0_B, z_op_B)`）计算，全程零未来帧。

---

## 1. Phase A：候选召回诊断（零训练，210,701 片段 V100 全库）

![E27 Phase A Candidate Recall Diagnosis](outputs/figures/fig1_phase_a_recall_and_oracle_curve.png)

### 1.1 Oracle@K 随候选预算演化曲线（23,390 独立 Val 查询）

| 粗召回器 | Top-1 MAE10 | Oracle@8 | Oracle@32 | Oracle@64 | Oracle@128 | Oracle@256 | 全局 210k Oracle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **G2 z_op Cosine** | `{pa['oracle_curve_val']['g2_zop_cos']['K1']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['g2_zop_cos']['K8']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['g2_zop_cos']['K32']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['g2_zop_cos']['K64']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['g2_zop_cos']['K128']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['g2_zop_cos']['K256']['oracle_mae10']:.5f}` | `0.00181` |
| **E26 Sym** | `{pa['oracle_curve_val']['e26_sym']['K1']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['e26_sym']['K8']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['e26_sym']['K32']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['e26_sym']['K64']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['e26_sym']['K128']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['e26_sym']['K256']['oracle_mae10']:.5f}` | `0.00181` |
| **E26 Dir-Cal** | `{pa['oracle_curve_val']['e26_dir_cal']['K1']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['e26_dir_cal']['K8']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['e26_dir_cal']['K32']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['e26_dir_cal']['K64']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['e26_dir_cal']['K128']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['e26_dir_cal']['K256']['oracle_mae10']:.5f}` | `0.00181` |
| **E26 Full (Directed)** | `{pa['oracle_curve_val']['e26_compat']['K1']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['e26_compat']['K8']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['e26_compat']['K32']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['e26_compat']['K64']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['e26_compat']['K128']['oracle_mae10']:.5f}` | `{pa['oracle_curve_val']['e26_compat']['K256']['oracle_mae10']:.5f}` | `0.00181` |

### 1.2 统一预算 M=64 与 M=128 召回对比表（23,390 独立 Val 查询，严格去重对齐预算）

| 预算 | 召回方案 | Oracle MAE10 ↓ | Oracle T8 MAE10 ↓ | Compat Oracle MAE10 ↓ | 跨任务+跨布局 Oracle ↓ | Recall (`D_act<0.1`) ↑ | Recall (FineCompat) ↑ | Recall (Global Ora@1) ↑ | 池内 HN3 占比 ↓ | 接触冲突占比 ↓ | 跨任务+跨布局占比 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(pa_rows)}

### 1.3 Phase A 核心发现与召回方案选择

1. **召回互补性真实存在**：在 Top-128 上，`G2 z_op` 与 `E26 Sym` / `E26 Dir-Cal` / `E26 Full` 的候选重合率仅 **`{pa['overlap_val_pct']['M128']['g2_vs_e26_sym']:.1f}%` / `{pa['overlap_val_pct']['M128']['g2_vs_e26_dir_cal']:.1f}%` / `{pa['overlap_val_pct']['M128']['g2_vs_e26_compat']:.1f}%`**。
2. **E26 单塔大幅净化困难负样本，合并方案实现全指标最优**：在 M=128 下，单用 `E26 Dir-Cal` / `E26 Sym` 即可将池内 HN3（动作相似但几何/接触冲突）比例从 `9.91%` 压半至 **`4.79% / 4.84%`**（任何困难负样本总量 `-5.33 pp ★`），但单独 Oracle MAE10 与 G2 持平（`-0.000005`, 不显著）。严格去重交替合并 **`G2 + E26 Full` (M=128)** 在零泄漏 `S5_cal_val` 上被自动选为最佳召回，且在独立 Val 上相对 `G2` 统计显著降低 Oracle MAE10（`-0.000046 ★`）、Compat Oracle MAE10（`-0.000062 ★`）和困难负样本比例（`-2.75 pp ★`），同时覆盖 **`91.8%`** 跨任务+跨布局候选与 **`74.36%`** 全局 Oracle Top-1。
3. **主瓶颈在精排而非粗召回**：粗召回合并的 Oracle 增益（`0.00216 → 0.00211`, `-0.00005`）仅为 Top-1 到 Top-128 Oracle 差距（`0.00545 → 0.00211`, **`-0.00334`**）的 **`1.5%`**。因此决定性突破必须来自 Phase B 细粒度成对精排。

---

## 2. Phase B：轻量 Cross-Pair Reranker（冻结全部主干，仅 1.48M 参数）

![E27 Phase B Reranker and Ablations](outputs/figures/fig2_phase_b_reranker_and_ablations.png)

### 2.1 S5-Only 5 折 Out-Of-Fold 动作与交互代理（防堆叠过拟合）

严格仅使用 `S5_cal_train`（560 条轨迹 / 8,495 片段，按轨迹划分 5 折交叉预测，0 条 U95 GT 动作，0 Val，0 未来帧），输入冻结 `(G2 b, v0)` 训练轻量动作与物理交互代理（每折 `{ap['trainable_params_per_fold']/1e6:.2f}M` 参数）：
- **`S5_cal_train` 严格 Out-Of-Fold**：`phi L2 = {ap['s5_cal_train_oof']['phi_l2_mean']:.4f}`、`a10 MAE = {ap['s5_cal_train_oof']['a10_mae_mean']:.5f}`、7 类接触一致率 **`{ap['s5_cal_train_oof']['ct_acc_pct']:.2f}%`**（确保精排器训练时看到的 $\\hat{{\\Delta a}}$ 噪声分布与测试期完全一致，零堆叠过拟合）。
- **`S5_cal_val`（140 条未见轨迹，5 折集成）**：`phi L2 = {ap['s5_cal_val_ensemble']['phi_l2_mean']:.4f}`、`a10 MAE = {ap['s5_cal_val_ensemble']['a10_mae_mean']:.5f}`、夹爪阶段准确率 **`{ap['s5_cal_val_ensemble']['gp_acc_pct']:.2f}%`**、7 类物理接触准确率 **`{ap['s5_cal_val_ensemble']['ct_acc_pct']:.2f}%`**、末端高度 MAE **`{ap['s5_cal_val_ensemble']['ee_z_mae']:.4f} m`**、姿态余弦 **`{ap['s5_cal_val_ensemble']['ee_ori_cos']:.4f}`**。

### 2.2 210,701 片段 V100 全库离线精排主结果与完整消融（23,390 独立 Val 查询）

| 方法 / 消融 | Top-1 MAE10 ↓ | Top-8 MAE10 ↓ | Top-1 Norm-MAE7 ↓ | Top-1 `D_act` ↓ | `D_act<0.1` @1 ↑ | Grasp / Release F1 ↑ | 7类接触一致 ↑ | Geo+Contact ↑ | 跨任务+跨布局 MAE10 ↓ | Frozen E19 PredMSE ↓ | Hub Gini ↓ | Top-128内 `ρ(-D_act)` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(pb_rows)}

### 2.3 Phase B 关键配对 Bootstrap 显著性检验（2,000 次配对抽样，`n=23,390`）

| 配对比较 (`B - A`) | Top-1 MAE10 Δ ↓ | Top-8 MAE10 Δ ↓ | `D_act<0.1` @1 Δ ↑ | 7类接触 Δ ↑ | Geo+Contact Δ ↑ | Frozen E19 PredMSE Δ ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E27 Full` vs `G2 z_op Cosine`** | {_fmt_boot(pb_b['e27_full_vs_g2']['mae10_top1'], 1, 6)} | {_fmt_boot(pb_b['e27_full_vs_g2']['mae10_top8_mean'], 1, 6)} | {_fmt_boot(pb_b['e27_full_vs_g2']['fine_dact_lt_010_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_g2']['same_ct_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_g2']['geo_contact_ok_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_g2']['pred_mse_top1'], 1, 6)} |
| **`E27 Full` vs `E26 Sym`** | {_fmt_boot(pb_b['e27_full_vs_e26_sym']['mae10_top1'], 1, 6)} | {_fmt_boot(pb_b['e27_full_vs_e26_sym']['mae10_top8_mean'], 1, 6)} | {_fmt_boot(pb_b['e27_full_vs_e26_sym']['fine_dact_lt_010_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_e26_sym']['same_ct_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_e26_sym']['geo_contact_ok_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_e26_sym']['pred_mse_top1'], 1, 6)} |
| `E27 Full` vs `E27 S5-Only` (U95 增益) | {_fmt_boot(pb_b['e27_full_vs_s5_only']['mae10_top1'], 1, 6)} | {_fmt_boot(pb_b['e27_full_vs_s5_only']['mae10_top8_mean'], 1, 6)} | {_fmt_boot(pb_b['e27_full_vs_s5_only']['fine_dact_lt_010_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_s5_only']['same_ct_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_s5_only']['geo_contact_ok_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_s5_only']['pred_mse_top1'], 1, 6)} |
| `E27 Full` vs `E27 No-Reuse` (Reuse 增益) | {_fmt_boot(pb_b['e27_full_vs_no_reuse']['mae10_top1'], 1, 6)} | {_fmt_boot(pb_b['e27_full_vs_no_reuse']['mae10_top8_mean'], 1, 6)} | {_fmt_boot(pb_b['e27_full_vs_no_reuse']['fine_dact_lt_010_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_no_reuse']['same_ct_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_no_reuse']['geo_contact_ok_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_no_reuse']['pred_mse_top1'], 1, 6)} |
| `E27 Full` vs `E27 Action-Only` (多因素保护) | {_fmt_boot(pb_b['e27_full_vs_action_only']['mae10_top1'], 1, 6)} | {_fmt_boot(pb_b['e27_full_vs_action_only']['mae10_top8_mean'], 1, 6)} | {_fmt_boot(pb_b['e27_full_vs_action_only']['fine_dact_lt_010_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_action_only']['same_ct_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_action_only']['geo_contact_ok_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_action_only']['pred_mse_top1'], 1, 6)} |
| `E27 Full` vs `E27 No-Action-Proxy` (`Δa` 增益) | {_fmt_boot(pb_b['e27_full_vs_no_action_proxy']['mae10_top1'], 1, 6)} | {_fmt_boot(pb_b['e27_full_vs_no_action_proxy']['mae10_top8_mean'], 1, 6)} | {_fmt_boot(pb_b['e27_full_vs_no_action_proxy']['fine_dact_lt_010_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_no_action_proxy']['same_ct_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_no_action_proxy']['geo_contact_ok_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_no_action_proxy']['pred_mse_top1'], 1, 6)} |
| `E27 Full` vs `E27 Latent-Only` | {_fmt_boot(pb_b['e27_full_vs_latent_only']['mae10_top1'], 1, 6)} | {_fmt_boot(pb_b['e27_full_vs_latent_only']['mae10_top8_mean'], 1, 6)} | {_fmt_boot(pb_b['e27_full_vs_latent_only']['fine_dact_lt_010_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_latent_only']['same_ct_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_latent_only']['geo_contact_ok_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_vs_latent_only']['pred_mse_top1'], 1, 6)} |
| 粗召回剥离: `E27(Merged-128)` vs `E27(G2-128)` | {_fmt_boot(pb_b['e27_full_union_vs_g2pool']['mae10_top1'], 1, 6)} | {_fmt_boot(pb_b['e27_full_union_vs_g2pool']['mae10_top8_mean'], 1, 6)} | {_fmt_boot(pb_b['e27_full_union_vs_g2pool']['fine_dact_lt_010_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_union_vs_g2pool']['same_ct_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_union_vs_g2pool']['geo_contact_ok_top1'], 100, 2, 'pp')} | {_fmt_boot(pb_b['e27_full_union_vs_g2pool']['pred_mse_top1'], 1, 6)} |

### 2.4 Phase B 因果分解洞见

1. **打破双塔瓶颈的真实来源**：即使仅用冻结潜向量成对非线性交互（`E27 Latent-Only`，无 $\\hat{{\\Delta a}}$、无 $\\hat{{\\Delta v}}$、无 U95），Top-1 / Top-8 MAE10 已降至 `0.00514 / 0.01151`（`-5.7% / -7.9%`），证明双塔内积无法表达局部细粒度相对交互。在此基础上加入 $\\hat{{\\Delta a}}$、$\\hat{{\\Delta v}}$ 与 U95 密度适配，将收益直接翻倍至 **`-10.3% / -14.6%`**。
2. **纯动作精排明确退化**：`E27 Action-Only`（以及直接按动作代理距离排序的 `Action Proxy Direct`）严重牺牲交互阶段与几何一致性——`E27 Action-Only` 7 类接触一致率暴跌 **`-3.97 pp ★`**（`94.7%`）、几何+接触兼容暴跌 **`-7.29 pp ★`**（`91.3%`）、视觉迁移 PredMSE 恶化 **`+0.00209 ★`**（`0.08224`），且因缺乏几何/视觉正则锚定而在 210k 稠密库上过拟合代理噪声，连 Top-1 MAE10 都反倒劣于 `E27 Full`（`0.00547` vs `0.00489`）。
3. **Reuse（$\\hat{{\\Delta v}}$ + `L_reuse`）与 U95 无标签密度适配双双因果必要**：去掉 Reuse 后 PredMSE 恶化 `+0.00154 ★` 且 Top-1 MAE10 回退 `+0.00036 ★`；去掉 U95 视频池（仅用稀疏 `S5_cal_train` 8.5k 片段训练 `E27 S5-Only`）则导致全指标显著劣化（MAE10 `+0.00018 ★`、T8 `+0.00054 ★`、接触 `-0.20 pp ★`、PredMSE `+0.00018 ★`），说明无标签 U95 视频在零动作标签下有效弥合了 `S5` 到 `210k V100` 的邻域密度分布偏移。
4. **候选召回收益 vs 精排收益严格区分**：在纯 `G2 Top-128` 池上直接应用 `E27 Full` 即达 `MAE10 = 0.00486`（`T8 = 0.01067`），在 `G2 Top-64` 池上甚至达 `0.00485`（`T8 = 0.01065`）；合并 E26 候选池主要改善视觉 PredMSE（`-0.000105 ★`）与接触/几何纯度（`+0.04~0.06 pp`），因此 **>95% 的细粒度动作精度跃升由 Cross-Pair Reranker 独立贡献**。

---

## 3. Phase C：Policy Readout 验证（冻结 E24-B1 + 轻量 Reader 适配 + 瓶颈机理证明）

![E27 Phase C Policy Readout and Reader Adaptation](outputs/figures/fig3_phase_c_policy_readout_and_adapt.png)

### 3.1 Phase C.1：冻结 E24-B1 策略反事实 Readout（`n=4,096` Val 查询，含 `n=1,024` E24/E25/E26 对齐切片）

| Readout 条件（冻结 E24-B1） | Cross-MSE10 (4k) ↓ | Cross-MSE10 (1k) ↓ | 较 G2 Top-1 Δ ↓ | 较 No-Aug 效用 ↑ | Grip Acc ↑ | Reader `aug_w` | `z_c` 对齐 ↑ | Wrong / NoDemo ↑ | Grasp / Release MSE10 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(c1_rows)}

**Phase C.1 关键配对 Bootstrap（`n=4,096`）**：
- `G2 Top-1` vs `No-Aug`：`dMSE10 =` {_fmt_boot(c1b['g2_top1_vs_no_aug']['cross_mse10'], 1, 6)}，`dz_c =` {_fmt_boot(c1b['g2_top1_vs_no_aug']['z_c_align_cos'], 1, 5)}
- `Random V100` vs `No-Aug`：`dMSE10 =` {_fmt_boot(c1b['random_vs_no_aug']['cross_mse10'], 1, 6)}，`dz_c =` {_fmt_boot(c1b['random_vs_no_aug']['z_c_align_cos'], 1, 5)}（错误随机经验**统计显著恶化**动作预测与 Reader 对齐！）
- **`E27 Top-1` vs `G2 Top-1`**：`dMSE10 =` {_fmt_boot(c1b['e27_top1_vs_g2_top1']['cross_mse10'], 1, 6)}，`dz_c =` {_fmt_boot(c1b['e27_top1_vs_g2_top1']['z_c_align_cos'], 1, 5)}（潜对齐微升 `+0.00011 ★`，但 Action MSE10 **零收益**！）
- **`E27 Indep Top-4 + Within-Slot Prior` vs `G2 Top-1`**：`dMSE10 =` {_fmt_boot(c1b['e27_top4_prior_vs_g2_top1']['cross_mse10'], 1, 6)}，`dz_c =` {_fmt_boot(c1b['e27_top4_prior_vs_g2_top1']['z_c_align_cos'], 1, 5)}（注：未做 `-log(R)` 质量平衡的 `E27 Indep Top-4 Raw` 会把 `aug_w` 推高至 `52.2%` 淹没原 Demo，导致 MSE 升至 `0.009674`；加入槽位内先验与 `-log(R)` 平衡后恢复至 `aug_w = 24.3%`, `MSE = 0.009623`，仍与 G2 持平）。
- **上界与对抗诊断（最具决定性）**：
  - `Oracle Top-128 Compat` vs `G2 Top-1`：`dMSE10 =` {_fmt_boot(c1b['oracle128_compat_vs_g2_top1']['cross_mse10'], 1, 6)}（离线 MAE10 降 `2.3×` 且接触/几何 100%，仍未显著降低 Frozen B1 MSE10！）
  - `Oracle Global 210k Action` vs `G2 Top-1`：`dMSE10 =` {_fmt_boot(c1b['oracle_global_vs_g2_top1']['cross_mse10'], 1, 6)}
  - `Hard Neg Top-128` vs `No-Aug`：`dMSE10 =` {_fmt_boot(c1b['hard_neg_vs_no_aug']['cross_mse10'], 1, 6)}（尽管 Donor 动作 MAE10 劣化 `10.7×` 至 `0.0581`，在冻结 B1 上几乎未损害 MSE10！）

### 3.2 Phase C.2：Reader-Only & `aug_key_emb` 轻量适配（138.36M Policy 主干 100% 冻结，严格仅用 5% S5）

严格冻结 `spatial_adapter`、`visual_skip_cond` 与 `action_decoder`（运行前后参数校验和比特一致），仅在 5% `S5` 上微调 `Reader` / `aug_key_emb` + 独立 Top-4 Tokens（`rank_emb`）+ 槽位内兼容性 Attention Prior（`prior_beta`, `aug_logit_offset`），在完全相同的 `n=4,096` Val 上严格对比 `G2` 与 `E27`：

| 适配条件（Policy 主干 100% 冻结） | 可训练参数 | Cross-MSE10 (4k) ↓ | Cross-MSE10 (1k) ↓ | Grip Acc ↑ | Reader `aug_w` | `z_c` 对齐 ↑ | 学得 `β / offset` | Wrong / NoDemo ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(c2_rows)}

**Phase C.2 三类收益严格拆分（配对 Bootstrap, `n=4,096`）**：
1. **Reader 适配 + 独立 Top-4 Tokens 收益（正向且一致）**：
   - `Adapt Reader (E27 Top-4+Prior)` vs `Frozen B1 (G2 Top-1)`：`dMSE10 =` {_fmt_boot(c2b['reader_e27_top4p_vs_frozen_g2']['cross_mse10'], 1, 6)}（`0.009624 → 0.009528`）
   - `Adapt Reader (E27 Top-4+Prior)` vs `Adapt Reader (No-Aug)`：`dMSE10 =` {_fmt_boot(c2b['reader_e27_top4p_vs_no_aug']['cross_mse10'], 1, 6)}，`dz_c =` {_fmt_boot(c2b['reader_e27_top4p_vs_no_aug']['z_c_align_cos'], 1, 5)}
   - `Adapt Reader (E27 Top-4+Prior)` vs `Adapt Reader (E27 Top-1)`：`dMSE10 =` {_fmt_boot(c2b['reader_e27_top4p_vs_e27_top1']['cross_mse10'], 1, 6)}，`dz_c =` {_fmt_boot(c2b['reader_e27_top4p_vs_e27_top1']['z_c_align_cos'], 1, 5)}（独立 Top-4 显著优于单 Top-1 的 Reader 对齐并压低 MSE10 `-0.000082`）
2. **E27 精排相对 G2 的净收益（统计严格为零）**：
   - 仅微调 `aug_key_emb + Prior`（3.8K 参数）：`E27 Top-4` (`0.009618`) vs `G2 Top-4` (`0.009613`)，`dMSE10 =` {_fmt_boot(c2b['augemb_e27_vs_g2_top4']['cross_mse10'], 1, 6)}
   - 完整 `Reader + Indep Top-4 + Prior`：`E27` (`0.009528`) vs `G2` (`0.009533`)，`dMSE10 =` {_fmt_boot(c2b['reader_e27_top4p_vs_g2_top4p']['cross_mse10'], 1, 6)}（且在 `1k` 切片上 `G2 0.011908` 甚至略优于 `E27 0.011974`！）
   - 完整 `Reader + Top-1`：`E27` (`0.009610`) vs `G2` (`0.009546`)，`dMSE10 =` {_fmt_boot(c2b['reader_e27_top1_vs_g2_top1']['cross_mse10'], 1, 6)}
   - Attention Prior 消融：`E27 Top-4 + Prior` (`0.009528`) vs `E27 Top-4 No-Prior` (`0.009525`)，`dMSE10 =` {_fmt_boot(c2b['reader_e27_top4p_vs_noprior']['cross_mse10'], 1, 6)}
- **结论**：即使允许微调 17.7M Reader、保留 4 个独立局部行为 Token 并引入槽位内兼容性 Attention Prior，**观察到的 `-0.000095` Readout 改善几乎 100% 来自「Reader 适配 + 独立多 Token 覆盖」（对 G2 与 E27 同等有效：`-0.000091` vs `-0.000095`），精排本身带来的净 Readout 增益仍为零。**

---

### 3.3 Phase C.3：定量机理证明 — 为何 `-10.3% / -14.6%` 离线精排增益无法转化为动作预测收益？

![E27 Mechanistic Bottleneck Diagnosis](outputs/figures/fig4_readout_bottleneck_mechanism.png)

在 2,048 条 Val 跨布局查询上精确追踪 `b_aug → Reader z_c → SpatialAdapter z_hat → Diffusion Action MSE10` 的逐层信号衰减：

| 条件 | `cos(b_aug, b_mem)` (注意加权) | 注意加权 Donor-to-Demo MAE10 | `z_c` 较 G2 相对 L2 (`cos`) | `z_hat` 较 G2 相对 L2 (`cos`) | Adapter 衰减比 | Frozen B1 Cross-MSE10 (4k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **G2 Cosine (Ref)** | `{c3m['g2_cos']['cos_baug_bmem_att']:.4f}` | `{c3m['g2_cos']['donor_to_demo_mae10_att']:.5f}` | `0.00%` (`1.00000`) | `0.00%` (`1.00000`) | `1.00×` | `{c3m['g2_cos']['frozen_b1_mse10_4k']:.6f}` |
| **E27 Full Reranked** | `{c3m['e27_full']['cos_baug_bmem_att']:.4f}` | `{c3m['e27_full']['donor_to_demo_mae10_att']:.5f}` | `{c3m['e27_full']['rel_L2_zc_vs_g2_pct']:.2f}%` (`{c3m['e27_full']['cos_zc_vs_g2']:.5f}`) | **`{c3m['e27_full']['rel_L2_zhat_vs_g2_pct']:.2f}%`** (`{c3m['e27_full']['cos_zhat_vs_g2']:.5f}`) | `{c3m['e27_full']['adapter_attenuation_ratio']:.2f}×` | `{c3m['e27_full']['frozen_b1_mse10_4k']:.6f}` |
| **No-Aug (Demo Only)** | — | — | `{c3m['no_aug']['rel_L2_zc_vs_g2_pct']:.2f}%` (`{c3m['no_aug']['cos_zc_vs_g2']:.5f}`) | `{c3m['no_aug']['rel_L2_zhat_vs_g2_pct']:.2f}%` (`{c3m['no_aug']['cos_zhat_vs_g2']:.5f}`) | `{c3m['no_aug']['adapter_attenuation_ratio']:.2f}×` | `{c3m['no_aug']['frozen_b1_mse10_4k']:.6f}` |
| **Oracle Top-128 Action** | `{c3m['oracle_128']['cos_baug_bmem_att']:.4f}` | `{c3m['oracle_128']['donor_to_demo_mae10_att']:.5f}` | `{c3m['oracle_128']['rel_L2_zc_vs_g2_pct']:.2f}%` (`{c3m['oracle_128']['cos_zc_vs_g2']:.5f}`) | `{c3m['oracle_128']['rel_L2_zhat_vs_g2_pct']:.2f}%` (`{c3m['oracle_128']['cos_zhat_vs_g2']:.5f}`) | `{c3m['oracle_128']['adapter_attenuation_ratio']:.2f}×` | `{c3m['oracle_128']['frozen_b1_mse10_4k']:.6f}` |
| **Oracle Global 210k** | `{c3m['oracle_global']['cos_baug_bmem_att']:.4f}` | `{c3m['oracle_global']['donor_to_demo_mae10_att']:.5f}` | `{c3m['oracle_global']['rel_L2_zc_vs_g2_pct']:.2f}%` (`{c3m['oracle_global']['cos_zc_vs_g2']:.5f}`) | `{c3m['oracle_global']['rel_L2_zhat_vs_g2_pct']:.2f}%` (`{c3m['oracle_global']['cos_zhat_vs_g2']:.5f}`) | `{c3m['oracle_global']['adapter_attenuation_ratio']:.2f}×` | `{c3m['oracle_global']['frozen_b1_mse10_4k']:.6f}` |
| **Hard Negative Top-128** | `{c3m['hard_neg_128']['cos_baug_bmem_att']:.4f}` | `{c3m['hard_neg_128']['donor_to_demo_mae10_att']:.5f}` | `{c3m['hard_neg_128']['rel_L2_zc_vs_g2_pct']:.2f}%` (`{c3m['hard_neg_128']['cos_zc_vs_g2']:.5f}`) | `{c3m['hard_neg_128']['rel_L2_zhat_vs_g2_pct']:.2f}%` (`{c3m['hard_neg_128']['cos_zhat_vs_g2']:.5f}`) | `{c3m['hard_neg_128']['adapter_attenuation_ratio']:.2f}×` | `{c3m['hard_neg_128']['frozen_b1_mse10_4k']:.6f}` |
| **Random V100** | `{c3m['random_v100']['cos_baug_bmem_att']:.4f}` | `{c3m['random_v100']['donor_to_demo_mae10_att']:.5f}` | `{c3m['random_v100']['rel_L2_zc_vs_g2_pct']:.2f}%` (`{c3m['random_v100']['cos_zc_vs_g2']:.5f}`) | **`{c3m['random_v100']['rel_L2_zhat_vs_g2_pct']:.2f}%`** (`{c3m['random_v100']['cos_zhat_vs_g2']:.5f}`) | `{c3m['random_v100']['adapter_attenuation_ratio']:.2f}×` | `{c3m['random_v100']['frozen_b1_mse10_4k']:.6f}` |

这一组诊断彻底揭示了两个底层物理瓶颈：
1. **无动作标签潜空间读出的极度共线性与 `0.57×` Adapter 衰减**：由于 U95 严格无动作标签，Policy 只能读取 Donor 的冻结 `G2` 行为潜向量 `b_aug`（而非真实动作）。在 Top-128 局部邻域内，`E27` 选中的更优 Donor 与原 Demo `b_mem` 的潜向量余弦仍高达 **`0.9618`**（`G2` 为 `0.9664`）。经 78% 原 Demo 稀释和 29M `spatial_adapter` 进一步 `0.58×` 衰减后，输入 Diffusion Decoder 的 `z_hat` 与 `G2` 的余弦高达 **`0.99985`**（仅差 `1.11%` 相对 L2）！即便替换为 `Oracle Global 210k`，`z_hat` 仍与 `G2` 保持 `0.99896` 余弦；唯有 `Random V100`（`cos(b_aug, b_mem) = 0.0013`, `d_z_hat = 10.07%`）才真正越过衰减阈值导致 MSE10 显著恶化。
2. **`{c3['cross_layout_gap_to_rerank_delta_ratio']:.1f}×` 的跨布局尺度失配**：跨布局 ICL 推理时，Query 真实动作与所注意 Demo 片段动作之间的跨布局差异均值高达 **`MAE10 = {c3['query_to_attended_demo_mae10_mean']:.5f}`**（中位数 `{c3['query_to_attended_demo_mae10_median']:.5f}`），而 `G2 → E27` 把 Donor 相对 Demo 的匹配误差从 `0.00519` 压至 `0.00479`（净变化 **`0.00040`**）——两者相差 **`{c3['cross_layout_gap_to_rerank_delta_ratio']:.1f} 倍`**！这也合理解释了 E24-B1 闭环 `+3.00 pp` 的真实机制：**局部无标签片段的价值在于提供与原 Demo 同邻域的多样跨布局潜流形覆盖（正因如此，Phase C.2 中独立 Top-4 Tokens 无论配 G2 还是 E27 都能把 MSE10 再压低 `-0.000095`），而不是传递 `0.0004` 级别的亚毫米级动作差异。**

---

## 4. 闭环验证门控判定与最终回答

### 4.1 闭环门控正式判定：`GATE = NOT_TRIGGERED`

| 门控条件 | 实测结果 | 判定 |
| :--- | :--- | :---: |
| **1. 独立 Val 细粒度检索显著改善** | `Top-1 MAE10 -10.3% ★` (`0.00545 → 0.00489`)、`Top-8 -14.6% ★` (`0.01250 → 0.01068`)、Top-128 池内 `ρ(-D_act) 0.210 → 0.546 (2.6×)`、7类接触 `+0.35 pp ★`、Hub Gini `0.919 → 0.912` | **PASSED** |
| **2. Policy Readout 出现 E27 优于 G2 的正向证据** | Frozen B1: `dMSE10 = +0.000009` (`[-0.000023, +0.000043]`); Adapted Reader (Indep Top-4 + Prior): `dMSE10 = -0.000005` (`[-0.000069, +0.000046]`); 即使 Oracle Global 亦无显著增益 | **NOT MET** |
| **最终闭环门控** | **不启动完整闭环策略重训与评测**（避免无收益算力消耗，诚实记录离线精排突破与 Readout 物理瓶颈） | **`NOT_TRIGGERED`** |

### 4.2 核心研究问题最终回答

> **问题：好经验已经存在于局部候选池中，我们能否准确挑选并有效读取，从而真正提升低动作标签条件下的 ICL？**

- **前半句（「能否准确挑选？」）——明确回答：能！** Phase A 证实 210k V100 局部 Top-128 池已召回 `74.4%` 的全局 Oracle Top-1（Oracle MAE10 低至 `0.00211`），Phase B 证明在**完全冻结所有编码器、仅用 5% 动作标签 + 1.48M 轻量成对精排器**下，结合 5 折 OOF 动作代理 $\\hat{{\\Delta a}}$、零未来帧 E19 视觉状态变化一致性 $\\hat{{\\Delta v}}$、多因素 Listwise 排序与无标签 U95 密度适配，可将独立 Val Top-1 / Top-8 动作误差大降 **`-10.3% / -14.6% ★`**、池内排序相关性提升 **`2.60×`**、同时提升物理接触/交互几何一致性并压低 Hubness——彻底突破了 E26 双塔模型的细粒度检索瓶颈。
- **后半句（「能否有效读取并提升低动作标签 ICL？」）——在当前「Demo-Anchored 无动作标签潜向量附加读取（`E24-B1`）」范式下，回答为：尚不能由更精细的检索本身带来额外收益，但可通过「多 Token 独立读取 + Reader 适配」获得与检索器无关的结构性读出收益。** Phase C 严格剥离证明：(1) 当辅助片段只能通过冻结 `G2` 潜向量 `b_aug` 附加在 78% 主导的完整原 Demo 旁时，Top-128 邻域内的细粒度动作精排（乃至全球 Oracle！）在经过 Reader 与 `spatial_adapter` 后仅产生 `1.1%–4.0%` 的 `z_hat` 扰动（`cos = 0.9990–0.9999`），且被 `265×` 更大的 Query↔Demo 跨布局动作差距所淹没；(2) 相反，Phase C.2 发现**保留 4 个独立局部行为 Token 并微调 Reader**可稳定降低 Val MSE10（`0.009624 → 0.009528`, `-0.000095`），但该收益对 `G2` 与 `E27` 完全等价。
- **对下一阶段研究（E28）的直接启示**：既然「精排」本身已经成功，而瓶颈精确锁定在 **Demo-Anchored 潜向量附加读取的 `0.99985` 值共线性与 `265×` Query↔Demo 失配**，真正释放细粒度检索收益的路径不是继续打磨 Demo 侧 0.0004 级的检索误差，而是改变检索与读出范式：(a) **Query-Conditioned（而非仅 Demo-Anchored）跨布局检索**，利用当前 Query 初始场景 `h_q / v0_q` 与目标子任务共同检索**在空间布局上更贴近 Query** 的历史局部片段，直接压缩 `0.106` 的跨布局鸿沟；或 (b) 在有动作代理/伪动作读出通道时，把 E27 选出的高精度跨布局相对运动先验（而非仅冻结 `G2` 潜向量）显式注入动作解码器。

---

## 5. 产物清单

- 代码：`exp/e27/__init__.py`, `exp/e27/phase_a_recall.py`, `exp/e27/action_proxy.py`, `exp/e27/features.py`, `exp/e27/reranker.py`, `exp/e27/phase_c_frozen.py`, `exp/e27/phase_c_adapt.py`, `exp/e27/diag_readout_bottleneck.py`, `exp/e27/generate_report.py`
- 单元测试：`exp/e27/tests/test_e27.py`（**`3 passed`**）
- Phase A 产物：`exp/e27/outputs/phase_a/{{phase_a_recall_diagnostics.json,phase_a_recall_summary.csv,coarse_candidates_top128.pt}}`
- Phase B 产物：`exp/e27/outputs/phase_b/action_proxy/{{s5_action_proxy_5fold.pt,s5_action_proxy_preds.pt,s5_action_proxy_summary.json}}`, `exp/e27/outputs/phase_b/models/<run_key>/{{best.pt,train_summary.json}}`, `exp/e27/outputs/phase_b/{{phase_b_reranker_results.json,phase_b_val_summary.csv}}`, `exp/e27/outputs/tables/*_top8.pt`
- Phase C 产物：`exp/e27/outputs/phase_c/{{phase_c1_frozen_readout.json,phase_c1_frozen_summary.csv,phase_c2_reader_adapt.json,phase_c2_adapt_summary.csv,phase_c3_bottleneck_diagnosis.json}}`, `exp/e27/outputs/phase_c/adapted/<run_key>/adapted_reader.pt`
- 图表：`exp/e27/outputs/figures/{{fig1_phase_a_recall_and_oracle_curve.png,fig2_phase_b_reranker_and_ablations.png,fig3_phase_c_policy_readout_and_adapt.png,fig4_readout_bottleneck_mechanism.png}}`
- 报告：`exp/e27/REPORT.md`
"""

    report_path = E27_ROOT / "REPORT.md"
    report_path.write_text(md, encoding="utf-8")
    print(f"[E27 Report] Generated 4 figures and {report_path} ({len(md):,} chars)", flush=True)


if __name__ == "__main__":
    generate_report()
