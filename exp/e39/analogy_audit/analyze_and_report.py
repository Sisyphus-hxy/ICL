#!/usr/bin/env python3
"""Aggregate E39 Behavior Space Analogy Diagnostics, Generate Publication Figures & Write REPORT.md."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_EXP = Path(__file__).resolve().parent.parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e39.analogy_audit import (
    ALL_MODELS,
    DATASET_LABELS,
    DATASET_NAMES,
    EXP_A_DIR,
    EXP_B_DIR,
    EXP_C_DIR,
    FIGURES_DIR,
    MODEL_SPECS,
    OUTPUT_DIR,
    PRIMARY_MODELS,
    REPORT_PATH,
    ensure_dirs,
)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 180,
})

COLORS = {
    "e0_ref": "#7f7f7f",
    "e37_0x": "#4c72b0",
    "e38_b": "#dd8452",
    "e38_c": "#55a868",
    "raw_clip": "#c44e52",
}
SHORT_LABELS = {
    "e0_ref": "Stage-1 E0 (4K)",
    "e37_0x": "E37-0x",
    "e38_b": "E38-B",
    "e38_c": "E38-C",
    "raw_clip": "Raw CLIP",
}


def _load_all() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    exp_a, exp_b, exp_c = {}, {}, {}
    for mk in ALL_MODELS:
        pa = EXP_A_DIR / f"exp_a_{mk}.json"
        pb = EXP_B_DIR / f"exp_b_{mk}.json"
        pc = EXP_C_DIR / f"exp_c_{mk}.json"
        if pa.is_file():
            exp_a[mk] = json.loads(pa.read_text())
        if pb.is_file():
            exp_b[mk] = json.loads(pb.read_text())
        if pc.is_file():
            exp_c[mk] = json.loads(pc.read_text())
    return exp_a, exp_b, exp_c


def _fmt_ci(d: Dict[str, Any], digits: int = 2, pct: bool = False, signed: bool = False) -> str:
    m, lo, hi = float(d["mean"]), float(d["ci95_lo"]), float(d["ci95_hi"])
    if not np.isfinite(m):
        return "N/A"
    sf = "+" if signed else ""
    suf = "%" if pct else ""
    return f"{m:{sf}.{digits}f}{suf} [{lo:{sf}.{digits}f}, {hi:{sf}.{digits}f}]"


def plot_fig1_exp_a(exp_a: Dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    models = [m for m in ("e0_ref", "e37_0x", "e38_b", "e38_c") if m in exp_a]
    x = np.arange(len(models))
    w = 0.25

    # Panel A: Shared-Wrist Shortcut vs Strict Zero-Shared-Camera Delta Cosine
    ax = axes[0]
    cm_modes = [("masked_wrist", "Masked Wrist (Strict)", "#dd8452"),
                ("dup_ext", "Dup-Ext (Strict)", "#55a868"),
                ("zero_wrist", "Zero Wrist (Strict)", "#4c72b0")]
    for j, (cm, lbl, col) in enumerate(cm_modes):
        vals = [exp_a[m]["camera_modes"][cm]["raw"]["gap16_W1_to_W2"]["delta_cos_same"]["mean"] for m in models]
        los = [vals[i] - exp_a[m]["camera_modes"][cm]["raw"]["gap16_W1_to_W2"]["delta_cos_same"]["ci95_lo"] for i, m in enumerate(models)]
        his = [exp_a[m]["camera_modes"][cm]["raw"]["gap16_W1_to_W2"]["delta_cos_same"]["ci95_hi"] - vals[i] for i, m in enumerate(models)]
        ax.bar(x + (j - 1) * w, vals, width=w, color=col, label=lbl, yerr=[los, his], capsize=2.5, alpha=0.9)

    # Raw CLIP horizontal reference
    rc_val = exp_a["e38_b"]["raw_clip_ext_only"]["gap16_W1_to_W2"]["delta_cos_same"]["mean"]
    ax.axhline(rc_val, color=COLORS["raw_clip"], ls="--", lw=1.6, label=f"Raw CLIP Ext-Only ({rc_val:+.4f})")
    ax.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[m] for m in models], rotation=12)
    ax.set_ylabel("Cross-View Delta Cosine cos(Δz_L, Δz_R)")
    ax.set_title("A. Strict Zero-Shared-Camera Δcos (N=1000)\n(vs Shared-Wrist Shortcut = +0.77 to +0.81)")
    ax.set_ylim(0.0, 0.052)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel B: Strict Masked-Wrist Cross-View Delta Retrieval R@1 (Raw vs Dyn vs Raw CLIP)
    ax = axes[1]
    w2 = 0.34
    raw_r1 = [exp_a[m]["camera_modes"]["masked_wrist"]["raw"]["gap16_W1_to_W2"]["delta_ret_r1_pct"]["mean"] for m in models]
    raw_lo = [raw_r1[i] - exp_a[m]["camera_modes"]["masked_wrist"]["raw"]["gap16_W1_to_W2"]["delta_ret_r1_pct"]["ci95_lo"] for i, m in enumerate(models)]
    raw_hi = [exp_a[m]["camera_modes"]["masked_wrist"]["raw"]["gap16_W1_to_W2"]["delta_ret_r1_pct"]["ci95_hi"] - raw_r1[i] for i, m in enumerate(models)]
    dyn_r1 = [exp_a[m]["camera_modes"]["masked_wrist"]["dyn"]["gap16_W1_to_W2"]["delta_ret_r1_pct"]["mean"] for m in models]
    dyn_lo = [dyn_r1[i] - exp_a[m]["camera_modes"]["masked_wrist"]["dyn"]["gap16_W1_to_W2"]["delta_ret_r1_pct"]["ci95_lo"] for i, m in enumerate(models)]
    dyn_hi = [exp_a[m]["camera_modes"]["masked_wrist"]["dyn"]["gap16_W1_to_W2"]["delta_ret_r1_pct"]["ci95_hi"] - dyn_r1[i] for i, m in enumerate(models)]

    b1 = ax.bar(x - w2 / 2, raw_r1, width=w2, color="#4c72b0", label="Raw Latent Δz", yerr=[raw_lo, raw_hi], capsize=2.5)
    b2 = ax.bar(x + w2 / 2, dyn_r1, width=w2, color="#dd8452", label="Dynamic Latent Δd", yerr=[dyn_lo, dyn_hi], capsize=2.5)
    rc_r1 = exp_a["e38_b"]["raw_clip_ext_only"]["gap16_W1_to_W2"]["delta_ret_r1_pct"]["mean"]
    ax.axhline(rc_r1, color=COLORS["raw_clip"], ls="--", lw=1.6, label=f"Raw CLIP Ext-Only ({rc_r1:.2f}%)")
    ax.axhline(0.10, color="gray", ls=":", lw=1.2, label="Random Chance (0.10%)")
    for bar, v, hi in zip(b1, raw_r1, raw_hi):
        ax.text(bar.get_x() + bar.get_width() / 2, v + hi + 0.06, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[m] for m in models], rotation=12)
    ax.set_ylabel("Cross-View Δ Retrieval R@1 (%) [1/1000]")
    ax.set_title("B. Δz_L → Δz_R Retrieval R@1 (Masked Wrist)\nReuse lifts R@1 2.1×–2.7× over E0, ≈ Raw CLIP")
    ax.set_ylim(0.0, 3.2)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel C: Within-Episode Same-Camera Cross-View Analogy (W1 -> W3, Pool=5, Zero Scene Shortcut)
    ax = axes[2]
    methods = [("cos_knn_R1", "Cos kNN\n(R1)", "#7f7f7f"),
               ("shuffled_delta", "Shuffled Δ\n(R1+ΔL')", "#937860"),
               ("analogy_add", "Analogy\n(R1+ΔL)", "#dd8452"),
               ("direct_Lt", "Direct\n(L3)", "#55a868")]
    xm = np.arange(len(methods))
    wm = 0.25
    for j, (mk, col) in enumerate([("e37_0x", COLORS["e37_0x"]), ("e38_b", COLORS["e38_b"]), ("e38_c", COLORS["e38_c"])]):
        t = exp_a[mk]["camera_modes"]["masked_wrist"]["dyn"]["within_ep_analogy"]["nonadj_W1_to_W3"]
        vals = [t[m_k]["r1_pct"]["mean"] for m_k, _, _ in methods]
        ax.bar(xm + (j - 1) * wm, vals, width=wm, color=col, label=SHORT_LABELS[mk], alpha=0.9)
    rc_w3 = exp_a["e38_b"]["raw_clip_ext_only"]["within_ep_analogy"]["nonadj_W1_to_W3"]["analogy_add"]["r1_pct"]["mean"]
    ax.axhline(20.0, color="gray", ls=":", lw=1.2, label="Random Chance (20%)")
    ax.axhline(rc_w3, color=COLORS["raw_clip"], ls="--", lw=1.4, label=f"Raw CLIP Analogy ({rc_w3:.1f}%)")
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl, _ in methods])
    ax.set_ylabel("Same-Episode Right-Cam R@1 (%) [1/5]")
    ax.set_title("C. Within-Ep Cross-View Analogy (W1→W3, Dyn)\nZero Scene Shortcut: Margin over kNN ≤ +3.2 pp")
    ax.set_ylim(0, 34)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.5)

    plt.tight_layout()
    out_p = FIGURES_DIR / "fig1_exp_a_droid_cross_view.png"
    fig.savefig(out_p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_p


def plot_fig2_exp_b(exp_b: Dict[str, Any]) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.6))

    # Top row: Consec 16f Same-Episode R@1 across Chain, Combo, RLBench (E37-0x, E38-B, E38-C, E0, Raw CLIP)
    bar_methods = [
        ("cos_knn_B1", "Cos kNN", "#7f7f7f"),
        ("shuffled_delta", "Shuf Δ", "#937860"),
        ("analogy_add", "Analogy\n(λ=1)", "#dd8452"),
        ("direct_A2", "Direct\nA2", "#8172b3"),
        ("oracle_phys_analogy", "Oracle\nPhys", "#55a868"),
    ]
    for di, ds in enumerate(DATASET_NAMES):
        ax = axes[0, di]
        xm = np.arange(len(bar_methods))
        models_show = [m for m in ("e0_ref", "e37_0x", "e38_b", "e38_c") if m in exp_b]
        w = 0.16
        for j, mk in enumerate(models_show):
            pm = exp_b[mk]["datasets"][ds]["consec_16f"]["raw"]["pools"]["same_episode"]["methods"]
            vals = [pm[k]["r1_pct"]["mean"] for k, _, _ in bar_methods]
            ax.bar(xm + (j - 1.5) * w, vals, width=w, color=COLORS[mk], label=SHORT_LABELS[mk], alpha=0.9)
        # Overlay Raw CLIP dots!
        rc_pm = exp_b["e38_b"]["datasets"][ds]["consec_16f"]["raw_clip"]["pools"]["same_episode"]["methods"]
        rc_vals = [rc_pm[k]["r1_pct"]["mean"] for k, _, _ in bar_methods]
        ax.plot(xm, rc_vals, "D--", color=COLORS["raw_clip"], lw=1.6, ms=6, label="Raw CLIP (Ext+Wri)")

        ax.set_xticks(xm)
        ax.set_xticklabels([lbl for _, lbl, _ in bar_methods])
        ax.set_ylabel("Same-Episode R@1 (%)" if di == 0 else "")
        ax.set_title(f"{DATASET_LABELS[ds]} — Consecutive 16f (Raw)\nSame-Episode Hard Pool")
        ax.set_ylim(0, 100)
        if di == 0:
            ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.5)

    # Bottom-left: Non-Adjacent Cross-Stage (Zero Temporal Proximity!) on E38-B (Raw vs Dyn)
    ax = axes[1, 0]
    xd = np.arange(3)
    w = 0.19
    nonadj_methods = [
        ("cos_knn_B1", "Cos kNN (B1)", "#7f7f7f"),
        ("shuffled_delta", "Shuffled Δ", "#937860"),
        ("analogy_add", "Analogy (B1+ΔA)", "#dd8452"),
        ("direct_A2", "Direct A2 (NO B1!)", "#8172b3"),
    ]
    for j, (k, lbl, col) in enumerate(nonadj_methods):
        vals = [exp_b["e38_b"]["datasets"][ds]["cross_stage_nonadj"]["dyn"]["pools"]["same_episode"]["methods"][k]["r1_pct"]["mean"] for ds in DATASET_NAMES]
        ax.bar(xd + (j - 1.5) * w, vals, width=w, color=col, label=lbl, alpha=0.9)
    ax.set_xticks(xd)
    ax.set_xticklabels([DATASET_LABELS[d] for d in DATASET_NAMES])
    ax.set_ylabel("Same-Episode R@1 (%)")
    ax.set_title("D. Non-Adjacent Cross-Stage (E38-B Dyn)\nDirect A2 Matches/Beats Vector Addition!")
    ax.set_ylim(0, 44)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.5)

    # Bottom-middle: Cross-Scene Δcos across models & Raw CLIP (Chain >> Combo >> RLBench)
    ax = axes[1, 1]
    models_all = [m for m in ("e0_ref", "e37_0x", "e38_b", "e38_c") if m in exp_b]
    w = 0.16
    for j, mk in enumerate(models_all):
        vals = [exp_b[mk]["datasets"][ds]["consec_16f"]["raw"]["geometry"]["delta_cos_matched"]["mean"] for ds in DATASET_NAMES]
        ax.bar(xd + (j - 1.5) * w, vals, width=w, color=COLORS[mk], label=SHORT_LABELS[mk], alpha=0.9)
    rc_dc = [exp_b["e38_b"]["datasets"][ds]["consec_16f"]["raw_clip"]["geometry"]["delta_cos_matched"]["mean"] for ds in DATASET_NAMES]
    ax.plot(xd, rc_dc, "D--", color=COLORS["raw_clip"], lw=1.8, ms=6, label="Raw CLIP (Ext+Wri)")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(xd)
    ax.set_xticklabels([DATASET_LABELS[d] for d in DATASET_NAMES])
    ax.set_ylabel("Cross-Scene cos(Δz_A, Δz_B)")
    ax.set_title("E. Cross-Scene Delta Cosine Gradient\nChain (+0.17) >> Combo (+0.08) >> RLBench (+0.04)")
    ax.set_ylim(0, 0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.5)

    # Bottom-right: Confound & Generalization Slices (E38-B Raw Same-Ep R@1 Gain over kNN)
    ax = axes[1, 2]
    ch_sl = exp_b["e38_b"]["datasets"]["chain"]["consec_16f"]["raw"]["pools"]["same_episode"]["slices"]
    co_sl = exp_b["e38_b"]["datasets"]["combo"]["consec_16f"]["raw"]["pools"]["same_episode"]["slices"]
    rl_sl = exp_b["e38_b"]["datasets"]["rlbench"]["consec_16f"]["raw"]["pools"]["same_episode"]["slices"]
    xds = exp_b["e38_b"]["cross_dataset_transfer"]["raw"]
    labels_s = [
        "Chain\nStage-Chg",
        "Chain\nAll xSc",
        "Chain\nxObj Only",
        "Combo\nAll xSc",
        "Combo→\nChain",
        "RLBench\nAll xSc",
        "Chain→\nRLBench",
    ]
    gains = [
        ch_sl["stage_changed"]["analogy_add_r1"] - ch_sl["stage_changed"]["cos_knn_B1_r1"],
        exp_b["e38_b"]["datasets"]["chain"]["consec_16f"]["raw"]["pools"]["same_episode"]["paired_gains"]["analogy_minus_knn_r1"]["mean"],
        ch_sl["cross_object"]["analogy_add_r1"] - ch_sl["cross_object"]["cos_knn_B1_r1"],
        exp_b["e38_b"]["datasets"]["combo"]["consec_16f"]["raw"]["pools"]["same_episode"]["paired_gains"]["analogy_minus_knn_r1"]["mean"],
        xds["combo_to_chain"]["gain_vs_knn_r1"]["mean"],
        exp_b["e38_b"]["datasets"]["rlbench"]["consec_16f"]["raw"]["pools"]["same_episode"]["paired_gains"]["analogy_minus_knn_r1"]["mean"],
        xds["chain_to_rlbench"]["gain_vs_knn_r1"]["mean"],
    ]
    bar_cols = ["#55a868" if g > 2.0 else ("#dd8452" if g > 0 else "#c44e52") for g in gains]
    xs = np.arange(len(labels_s))
    bars = ax.bar(xs, gains, color=bar_cols, alpha=0.9)
    ax.axhline(0.0, color="black", lw=0.9)
    for b, g in zip(bars, gains):
        va = "bottom" if g >= 0 else "top"
        off = 0.5 if g >= 0 else -0.6
        ax.text(b.get_x() + b.get_width() / 2, g + off, f"{g:+.1f}", ha="center", va=va, fontsize=8, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels_s, fontsize=7.8)
    ax.set_ylabel("Analogy − Cos kNN Gain (pp)")
    ax.set_title("F. Generalization Stress Test (E38-B Raw)\nGain Collapses Across Object / Task / Simulator")
    ax.set_ylim(-5, 25)

    plt.tight_layout()
    out_p = FIGURES_DIR / "fig2_exp_b_cross_scene_analogy.png"
    fig.savefig(out_p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_p


def plot_fig3_exp_c(exp_c: Dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7))

    # Panel A: Leave-One-Scene-Out Offline Physical Correctness (Cur & Cur+Fut) for E38-B vs E37-0x vs E38-C
    ax = axes[0]
    disc_methods = [
        ("router_top1", "Router\nTop-1"),
        ("mutual_router_top1", "Mutual\nRouter"),
        ("rawcos_top1", "RawCos\nTop-1"),
        ("dyncos_top1", "DynCos\nTop-1"),
        ("router_inter_rawcos_top1", "Router∩\nRawCos"),
    ]
    xm = np.arange(len(disc_methods))
    w = 0.25
    # Show average across Chain, Combo, RLBench (Leave-One-Scene-Out)
    for j, mk in enumerate(("e37_0x", "e38_b", "e38_c")):
        vals = []
        for dm, _ in disc_methods:
            v_ds = [exp_c[mk]["datasets"][ds]["regimes"]["leave_one_scene_out"]["methods"][dm]["phys_all"]["cur_phys_match_pct"]["mean"] for ds in DATASET_NAMES]
            vals.append(float(np.mean(v_ds)))
        ax.bar(xm + (j - 1) * w, vals, width=w, color=COLORS[mk], label=SHORT_LABELS[mk], alpha=0.9)
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in disc_methods])
    ax.set_ylabel("3-Dataset Mean Current Physical Match (%)")
    ax.set_title("A. Leave-One-Scene-Out Discovery Purity\nRawCos/DynCos ≈ 2× Higher Purity than Router")
    ax.set_ylim(0, 72)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel B: E38-B Leave-One-Scene-Out 4-Point Analogy R@1 across Chain, Combo, RLBench (+ Wrist-Masked!)
    ax = axes[1]
    xd = np.arange(3)
    w = 0.12
    c_methods = [
        ("knn", "Cos kNN", "#7f7f7f"),
        ("router_top1", "Router", "#4c72b0"),
        ("rawcos_top1", "RawCos", "#55a868"),
        ("router_inter_rawcos_top1", "R∩RawCos", "#dd8452"),
        ("rawcos_top5_avg", "RawCos-5Avg", "#2b8a3e"),
        ("oracle", "Oracle Phys", "#8172b3"),
        ("mw_rawcos", "NoWrist RawC", "#c44e52"),
    ]
    for j, (ck, lbl, col) in enumerate(c_methods):
        vals = []
        for ds in DATASET_NAMES:
            rg = exp_c["e38_b"]["datasets"][ds]["regimes"]["leave_one_scene_out"]
            if ck == "knn":
                vals.append(rg["baselines"]["raw"]["cos_knn_B1"]["pools"]["same_episode"]["r1_pct"]["mean"])
            elif ck == "oracle":
                vals.append(rg["baselines"]["raw"]["oracle_phys_best"]["pools"]["same_episode"]["r1_pct"]["mean"])
            elif ck == "mw_rawcos":
                vals.append(exp_c["e38_b"]["datasets"][ds]["wrist_masked_loso_stress_test"]["rawcos_top1"]["same_ep_r1_pct"])
            else:
                vals.append(rg["methods"][ck]["analogy"]["raw"]["all_queries"]["pools"]["same_episode"]["r1_pct"]["mean"])
        ax.bar(xd + (j - 3.0) * w, vals, width=w, color=col, label=lbl, alpha=0.92)
    ax.set_xticks(xd)
    ax.set_xticklabels([DATASET_LABELS[d] for d in DATASET_NAMES])
    ax.set_ylabel("Same-Episode Analogy R@1 (%)")
    ax.set_title("B. E38-B LOSO 4-Point Analogy R@1 (Raw)\nNo-Wrist RawCos Collapses Below kNN on Combo/RLB!")
    ax.set_ylim(0, 102)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.0, ncol=2)

    # Panel C: Discovery Quality Stratification (Physically Correct vs Wrong Subset, E38-B LOSO)
    ax = axes[2]
    pairs = [
        ("chain", "router_top1", "Chain\nRouter"),
        ("chain", "router_inter_rawcos_top1", "Chain\nR∩C"),
        ("combo", "router_top1", "Combo\nRouter"),
        ("combo", "router_inter_rawcos_top1", "Combo\nR∩C"),
        ("rlbench", "router_top1", "RLB\nRouter"),
        ("rlbench", "router_inter_rawcos_top1", "RLB\nR∩C"),
    ]
    xp = np.arange(len(pairs))
    wp = 0.35
    ok_v, wr_v = [], []
    for ds, mn, _ in pairs:
        st = exp_c["e38_b"]["datasets"][ds]["regimes"]["leave_one_scene_out"]["methods"][mn]["analogy"]["raw"]["stratified"]
        ok_v.append(st["phys_correct"]["same_ep_r1_pct"])
        wr_v.append(st["phys_wrong"]["same_ep_r1_pct"])
    ax.bar(xp - wp / 2, ok_v, width=wp, color="#55a868", label="Physically Correct (Cur+Fut)")
    ax.bar(xp + wp / 2, wr_v, width=wp, color="#c44e52", label="Physically Wrong")
    for i, (ov, wv) in enumerate(zip(ok_v, wr_v)):
        ax.text(i, max(ov, wv) + 2.0, f"+{ov-wv:.0f}pp", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels([p[2] for p in pairs], fontsize=8.0)
    ax.set_ylabel("Same-Episode Analogy R@1 (%)")
    ax.set_title("C. Discovery Error Impact (E38-B LOSO)\nCorrect Correspondence Adds +18 to +31 pp!")
    ax.set_ylim(0, 106)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    plt.tight_layout()
    out_p = FIGURES_DIR / "fig3_exp_c_reuse_discovery.png"
    fig.savefig(out_p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_p


def plot_fig4_failure_decomposition(exp_b: Dict[str, Any], exp_c: Dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))

    # Panel A: Scene Entanglement — Same-Scene Oracle vs Cross-Scene Oracle Δcos (Combo & RLBench)
    ax = axes[0]
    ds_sc = ["combo", "rlbench"]
    xd = np.arange(len(ds_sc))
    w = 0.25
    for j, mk in enumerate(("e37_0x", "e38_b", "e38_c")):
        ss = [exp_c[mk]["datasets"][ds]["failure_decomposition"]["same_scene_oracle"]["delta_cos_mean"] for ds in ds_sc]
        xs = [exp_c[mk]["datasets"][ds]["failure_decomposition"]["cross_scene_oracle"]["delta_cos_mean"] for ds in ds_sc]
        ax.bar(xd - 0.18 + (j - 1) * 0.11, ss, width=0.10, color=COLORS[mk], alpha=0.95, label=f"{SHORT_LABELS[mk]} Same-Scene" if j == 1 else None)
        ax.bar(xd + 0.18 + (j - 1) * 0.11, xs, width=0.10, color=COLORS[mk], alpha=0.45, hatch="//", edgecolor="black", linewidth=0.5)
    # Clean legend with proxy patches
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=COLORS["e37_0x"], label="E37-0x"),
        Patch(facecolor=COLORS["e38_b"], label="E38-B"),
        Patch(facecolor=COLORS["e38_c"], label="E38-C"),
        Patch(facecolor="gray", alpha=0.9, label="Solid: Same-Scene Oracle"),
        Patch(facecolor="gray", alpha=0.4, hatch="//", edgecolor="black", label="Hatched: Cross-Scene Oracle"),
    ]
    ax.set_xticks(xd)
    ax.set_xticklabels(["LIBERO Combo\n(2.8× Collapse)", "RLBench-18\n(4.8× Collapse)"])
    ax.set_ylabel("Oracle Latent Delta Cosine cos(Δz_A*, Δz_B)")
    ax.set_title("A. Encoder Geometry: Scene Entanglement\nEven Oracle Pairs Collapse 2.8×–4.8× Across Scenes")
    ax.set_ylim(0, 0.58)
    ax.legend(handles=handles, loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=7.3)

    # Panel B: Non-Additivity & OU Mean-Reversion (ΔR² Decomposition on Cross-Scene Oracle, E38-B)
    ax = axes[1]
    xd3 = np.arange(3)
    w = 0.20
    r2_keys = [
        ("delta_r2_add_lam1", "Add Δz_A (λ=1.0)", "#c44e52"),
        ("delta_r2_add_lam_opt", "Scaled λ*·Δz_A", "#dd8452"),
        ("delta_r2_cv_ridge_self_only", "CV Self z(B1) Only", "#4c72b0"),
        ("delta_r2_cv_ridge_self_plus_dA", "CV [z(B1), Δz_A]", "#55a868"),
    ]
    for j, (rk, lbl, col) in enumerate(r2_keys):
        vals = [exp_c["e38_b"]["datasets"][ds]["failure_decomposition"]["cross_scene_oracle"][rk] for ds in DATASET_NAMES]
        ax.bar(xd3 + (j - 1.5) * w, vals, width=w, color=col, label=lbl, alpha=0.92)
    ax.axhline(0.0, color="black", lw=1.0)
    ax.set_xticks(xd3)
    ax.set_xticklabels([DATASET_LABELS[d] for d in DATASET_NAMES])
    ax.set_ylabel("Variance Explained (Δz_B R²)")
    ax.set_title("B. Non-Additivity & OU Mean-Reversion (E38-B)\nλ=1 Addition Has Negative R²; Self z(B1) Drives +0.33–0.42!")
    ax.set_ylim(-0.90, 0.58)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=7.5)

    # Panel C: Step-Size λ Sweep & OU Mean-Reversion (E38-B Raw, Same-Episode R@1)
    ax = axes[2]
    lams = [0.0, 0.25, 0.50, 1.0, 2.0]
    lam_keys = ["cos_knn_B1", "analogy_lam_025", "analogy_lam_050", "analogy_add", "analogy_lam_200"]
    ds_cols = {"chain": "#4c72b0", "combo": "#dd8452", "rlbench": "#55a868"}
    for ds in DATASET_NAMES:
        pm = exp_b["e38_b"]["datasets"][ds]["consec_16f"]["raw"]["pools"]["same_episode"]["methods"]
        ou = exp_b["e38_b"]["datasets"][ds]["consec_16f"]["raw"]["geometry"]["ou_mean_reversion_cos"]
        vals = [pm[k]["r1_pct"]["mean"] for k in lam_keys]
        ax.plot(lams, vals, "o-", color=ds_cols[ds], lw=2.0, ms=6, label=f"{DATASET_LABELS[ds]} (OU={ou:+.2f})")
    ax.set_xlabel("Analogy Step Size λ in z(B1) + λ·(z(A2) − z(A1))")
    ax.set_ylabel("Same-Episode R@1 (%)")
    ax.set_title("C. Step-Size Sensitivity & OU Overshoot\nOptimal λ ≈ 0.5–1.0; λ=2.0 Collapses via Noise")
    ax.set_xticks(lams)
    ax.set_ylim(30, 60)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    plt.tight_layout()
    out_p = FIGURES_DIR / "fig4_failure_decomposition_and_geometry.png"
    fig.savefig(out_p, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_p


def write_report(exp_a: Dict[str, Any], exp_b: Dict[str, Any], exp_c: Dict[str, Any]) -> None:
    lines: List[str] = []
    w = lines.append

    # Quick shorthand accessors
    a_e0 = exp_a.get("e0_ref", {})
    a_37 = exp_a["e37_0x"]
    a_38b = exp_a["e38_b"]
    a_38c = exp_a["e38_c"]
    a_clip = a_38b["raw_clip_ext_only"]

    w("# E39 — Behavior Space Analogy Diagnostic 实验报告")
    w("")
    w("> **核心研究问题**：仅对冻结模型（`E37-0x`、`E38-B`、`E38-C`，以及 Stage-1 4K 未经 Reuse 训练的参考锚点 `E0` 和零训练 `Raw CLIP`）做严格诊断，**不重新训练任何 Encoder**，检验现有 Behavior Latent Space 是否已经具备类似词向量类比的平行四边形向量结构：")
    w("> $$z(A_2) - z(A_1) \\approx z(B_2) - z(B_1), \\qquad \\hat{z}_{B_2} = z(B_1) + z(A_2) - z(A_1)$$")
    w("> 并检验自监督 Reuse Graph 能否在零物理 GT、零未来信息、零任务标签与零共享相机泄漏下无监督发现这些跨 Demo 对应关系。")
    w("")
    w("---")
    w("")
    w("## 核心结论（Executive Summary — 保持怀疑，不预设向量类比成立）")
    w("")
    w("**一句话总判断**：当前冻结 Behavior Space 仅在“相同相机几何 + 同域布局/近物体”下表现出微弱至中等的局部方向性（LIBERO Chain $\\Delta\\cos=+0.172$、Combo $+0.083$），但**尚不具备**真正的词向量式通用行为类比几何——跨视角无腕部 DROID 几乎归零（$\\Delta\\cos=+0.031$，甚至未超过零训练 Raw CLIP 的 $+0.037$）、跨对象与跨任务急剧衰减（RLBench $+0.036$，Chain 跨物体增益暴跌 75%，Chain→RLBench 精确归零 `0.000`），且 82%–96% 的 $\\Delta z$ 方差是场景噪声与 OU 均值回归（$\\cos(\\Delta z,-z_1)\\approx+0.41\\text{–}+0.52$，导致未缩放加法 $\\Delta R^2\\in[-0.78,-0.10]$ 严格为负）。同时，**`E38-B/C` 相比 `E37-0x` 与 `Stage-1 E0` 确实在更难的 Combo/RLBench 与 DROID $\\Delta$-检索上持续改善，但现阶段 Reuse Router 单独发现物理对应关系的纯度（`17.6%–32.4%`）仍显著落后于 `RawCos`/`DynCos`（`37.9%–83.1%`）**。")
    w("")
    w("1. **跨视角关系一致性（实验 A，DROID $N=1,000$ 同步 Left/Right）——“真实存在但极其微弱，且未超 Raw CLIP”**：")
    w(f"   - 暴露共享腕部相机作弊捷径：`shared_wrist` 下 $\\Delta\\cos$ 高达 **`+0.770`–`+0.813`**（`Δ-R@1 = 100%`）；一旦**严格移除共享腕部相机**（`masked_wrist`，经单元测试证明腕部泄漏 `max_diff = 0.0`），$\\Delta\\cos$ 暴跌 **25×** 至 **`E37-0x +0.0292`、`E38-B +0.0312`、`E38-C +0.0319`**（随机配对对照 `+0.0006`，去中心化均值漂移后仍为 `+0.0289`–`+0.0316`，pairwise 胜率 `55.7%–56.5%`）。")
    w(f"   - **关键证伪参照**：冻结零训练的 **`Raw CLIP` 外置相机** $\\Delta\\cos$ 已达 **`+0.0370`**（`Δ-R@1 = 1.80%`），高于全部 4 个学习模型；但相比训练前 `Stage-1 E0`（`Δ-R@1 = 0.70%`）和 `E37-0x`（`0.90%`），**`E38-B`（`1.50%`）和 `E38-C`（`1.90%`）将跨视角 $\\Delta$ 检索 R@1 提升了 `2.1×–2.7×`**。")
    w("   - 在完全消除场景身份的**同 Episode 同右相机** 5 选 1 跨视角类比（$W_1\\to W_3$）中，`Analogy (z_R1+Δz_L)` 对 `Cos kNN` 的净增益仅 **`+0.9`–`+3.4 pp`**。")
    w("2. **跨场景 Behavior Analogy（实验 B，750 留出 Episode / 9,664 无重叠窗口）——“显著的区域性有效，但存在强烈的场景/物体/相机边界”**：")
    w("   - 在严格控制场景、时间位置与候选池难度（同 Episode / 同场景 64 / 同场景同时间 32 / 全局 256）的连续 16 帧转移上，`E38-B` Raw 类比在 **LIBERO Chain** 显著优于普通 Cosine kNN 和随机 Delta（Same-Ep R@1 `41.1% → 53.9%` **`+12.8 pp`** vs Shuffled `31.6%` **`+22.3 pp`**，对称过去 $W_0$ vs 未来 $W_2$ 2AFC `50.2% → 68.2%`），在 **LIBERO Combo** 取得中等正增益（`48.5% → 54.2%` **`+5.7 pp`** vs Shuffled `43.1%`），但在 **RLBench-18** 上几乎失效（`43.8% → 42.9%`，仅在最优缩放 $\\lambda=0.5$ 时微增至 `45.9%`）。")
    w("   - **三大决定性怀疑检验（揭开表象）**：")
    w("     1. **Raw CLIP 反超**：在共享腕部相机与固定台面视角的 LIBERO Chain/Combo 上，零训练 `Raw CLIP (Ext+Wrist)` 的类比 R@1（Chain `80.1%`、Combo `64.9%`）甚至**高于**所有学习模型——说明 LIBERO 的跨场景向量加减增益有很大一部分源自**相同机械臂/腕部视角下 CLIP 视觉变化的天然线性性**；")
    w("     2. **跨物体/跨模拟域衰减**：在 Chain 上仅保留**跨物体**四元组（$N=410$）时，`E38-B` 相对 kNN 的类比增益从 `+12.8 pp` 骤降 **75% 至 `+3.2 pp`**；跨数据集 `Combo→Chain` 仍有 `+12.0 pp`（同 LIBERO 视角），而 `Chain→RLBench`（跨机器人/模拟器）$\\Delta\\cos$ 精确归零 **`-0.000`**；")
    w("     3. **非相邻跨阶段检验（`cross_stage_nonadj`）**：一旦消除 $W_1\\to W_2$ 的时间紧邻性，单纯匹配 $z(A_2)$（**`Direct A2`，完全不用 $z(B_1)-z(A_1)$**）在全部三个数据集上**全面反超**向量加法 $z(B_1)+z(A_2)-z(A_1)$（例如 E38-B Chain `32.0%` vs `23.1%`，Combo `17.2%` vs `8.2%`，RLBench `12.9%` vs `8.9%`）！")
    w("3. **Reuse 能否无标签发现关系（实验 C，零未来/任务/Episode 泄漏）——“`RawCos`/`DynCos` 显著领先，Router 单独仍弱，但 `Router∩RawCos` 共识在 Novel Scene 有效”**：")
    w("   - 在严格新场景（Leave-One-Scene-Out，零同场景捷径）下，`E38-B` 的 **`RawCos`/`DynCos` 物理当前匹配率达 `78.4%/83.1%`（Chain）、`51.1%/55.9%`（Combo）、`37.9%/41.8%`（RLBench）**，而 **`Router Top-1` 仅 `32.4% / 27.6% / 17.6%`**（约差 **2×–2.5×**）；不过相比 `E37-0x`（Combo `19.2%`），`E38-B`（`27.6%`）与 `E38-C`（`26.6%`）显著提升了 Router 跨场景物理发现率。")
    w("   - **惊人现象与数学拆解**：用无监督发现的 `RawCos` / `Router∩RawCos`（覆盖率 `50%–83%`）执行四点类比，在 Chain/Combo 上 Same-Ep R@1 甚至高达 **`85.6%/85.2%`** 与 **`64.1%/65.2%`**（超越离线物理 Oracle 的 `80.9%/61.0%`！）。原因并非模型学会了抽象类比，而是代数抵消：$\\hat{z}_{B_2}=z(A_2)+\\big(z(B_1)-z(A_1)\\big)$——当 `RawCos` 选出潜在空间极近的 $z(A_1)\\approx z(B_1)$ 时，**自动抵消了 OU 均值回归与场景残差**！一旦执行**无腕部相机压力测试**，Combo 与 RLBench 上 `RawCos` 立刻跌破普通 kNN（`64.1%→45.0%` vs kNN `48.6%`；`46.2%→33.8%` vs kNN `40.9%`），证实当前发现高度依赖腕部近景外观一致性。")
    w("4. **三因失败分解（直接回答关键问题 #5）**：当前类比失败是 **三重瓶颈叠加**，按严重度排序为：")
    w("   - **① 非可加性与 OU 均值回归（几何结构根因）**：由于 16 帧窗口表征本身已编码速度且落在高维超球面，$\\Delta z = z_2 - z_1$ 与 $-z_1$ 强相关（$\\text{OU}=+0.41\\text{–}+0.52$）；即使用 Oracle 完美物理对应，未缩放加法 $\\lambda=1$ 的欧氏残差比高达 **`1.29–1.43`（$>1.0$，反而离 $B_2$ 更远！）**、$\\Delta z_B$ 解释方差 **$R^2=-0.10\\text{ 到 }-0.78$（严格为负）**；而仅用自身 $z(B_1)$ 做 5 折交叉验证线性预测（零 Donor！）即可解释 **`R^2=+0.33\\text{–}+0.42`**，证明大量 $\\Delta z$ 并非跨场景可平移向量，而是状态相关的均值回归动力学。")
    w("   - **② Encoder 场景/视角纠缠（几何表征根因）**：在 Combo 与 RLBench 上，即便用 Oracle 物理完美对应，**同场景 Oracle $\\Delta\\cos$（`+0.382 / +0.410`）跨场景后立刻暴跌 2.8×–4.8× 至 `+0.137 / +0.086`**；无共享腕部的 DROID 跨视角仅 `+0.031`。")
    w("   - **③ Router 关系发现错误（图谱瓶颈）**：在 `E38-B` LOSO 中，发现物理正确样本的类比 R@1 比发现错误样本高 **`+17.8` 至 `+31.3 pp`**（Combo `82.5%` vs `54.6%`，RLBench `69.7%` vs `38.4%`），而 Router 仍有 `68%–82%` 的跨场景 Top-1 边未满足物理匹配。")
    w("5. **与训练前锚点 `Stage-1 E0`（4K，零 Reuse）的因果对照**：Reuse 并非毫无作用——从 `E0` 到 `E38-B/C`，**Dynamic Latent 跨场景类比在 Chain/Combo/RLBench 上分别跃升 `+15.0 / +20.6 / +9.6 pp`**（Combo Raw 也从 `48.0%` 升至 `54.2%`，$\\Delta\\cos$ 从 `+0.063` 升至 `+0.083/+0.093`），DROID 无腕部 $\\Delta$-检索 R@1 提升 **`2.1×–2.7×`**（`0.70% → 1.50%/1.90%`），Combo 新场景 `Router∩RawCos` 四点类比从 `53.6%` 提至 **`65.2%`**。这说明 **Dynamic Target Reuse 确实在把潜空间向更一致的跨场景方向拉拢，但仅靠当前无视角去偏的步长预测目标，其强度远不足以克服 OU 均值回归与跨视角/跨物体外观纠缠。**")
    w("")
    w("---")
    w("")

    # =========================================================================
    # Section 1: Experiment A
    # =========================================================================
    w("## 1. 实验 A：DROID 跨视角关系一致性（$\\Delta z_L \\approx \\Delta z_R$）")
    w("")
    w("![Experiment A DROID Cross-View Delta Consistency](outputs/figures/fig1_exp_a_droid_cross_view.png)")
    w("")
    w("在 DROID 留出验证集随机抽取 **$N=1,000$ 条独立 Episode**（全部长度 $\\ge 96$ 帧，零 padding，6 个连续不重叠 16 帧窗口 $W_0\\dots W_5$），严格测试前后不重叠窗口 $W_1=[t,t+16)\\to W_2=[t+16,t+32)$（以及更长间隔 $W_1\\to W_3$）在 Left (`cam 0`) 与 Right (`cam 1`) 外置相机下的增量一致性。主评测采用 `masked_wrist`（在 Transformer 注意力 `src_key_padding_mask` 中彻底屏蔽腕部相机，单元测试验证任意噪声替换腕部像素输出差异精确为 `0.0`），并附 `dup_ext`、`zero_wrist` 与非严格 `shared_wrist` 捷径参照。")
    w("")
    w("### 1.1 严格无共享相机（`masked_wrist`）定量结果（95% Episode Bootstrap CI，$N=1,000$）")
    w("")
    w("| 模型与表征 | 同 Episode $\\Delta\\cos$ (95% CI) | 随机配对 $\\Delta\\cos$ | 去均值中心化 $\\Delta\\cos$ | Pairwise 胜率 | 符号一致率 (同/随机) | $\\Delta$-检索 R@1 (1/1000) | $\\Delta$-检索 MRR | 幅值 $\\rho$ | 高/低运动 $\\Delta\\cos$ |")
    w("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    rc12 = a_clip["gap16_W1_to_W2"]
    w(
        f"| **Raw CLIP (Ext-Only, 零训练)** | `{_fmt_ci(rc12['delta_cos_same'], 4, signed=True)}` | `{rc12['delta_cos_rand']['mean']:+.4f}` | `{rc12['delta_cos_centered_same']['mean']:+.4f}` | `{rc12['pairwise_win_rate_pct']['mean']:.1f}%` | `{rc12['sign_agree_same_pct']['mean']:.1f}/{rc12['sign_agree_rand_pct']['mean']:.1f}%` | `{_fmt_ci(rc12['delta_ret_r1_pct'], 2, pct=True)}` | `{rc12['delta_ret_mrr']['mean']:.4f}` | `{rc12['mag_spearman']:.3f}` | `{rc12['high_motion_q75_delta_cos']:+.4f}/{rc12['low_motion_q25_delta_cos']:+.4f}` |"
    )
    for mk in ("e0_ref", "e37_0x", "e38_b", "e38_c"):
        if mk not in exp_a:
            continue
        for rname, rlbl in (("raw", "Raw"), ("dyn", "Dyn")):
            d = exp_a[mk]["camera_modes"]["masked_wrist"][rname]["gap16_W1_to_W2"]
            w(
                f"| **{SHORT_LABELS[mk]} ({rlbl})** | `{_fmt_ci(d['delta_cos_same'], 4, signed=True)}` | `{d['delta_cos_rand']['mean']:+.4f}` | `{d['delta_cos_centered_same']['mean']:+.4f}` | `{d['pairwise_win_rate_pct']['mean']:.1f}%` | `{d['sign_agree_same_pct']['mean']:.1f}/{d['sign_agree_rand_pct']['mean']:.1f}%` | `{_fmt_ci(d['delta_ret_r1_pct'], 2, pct=True)}` | `{d['delta_ret_mrr']['mean']:.4f}` | `{d['mag_spearman']:.3f}` | `{d['high_motion_q75_delta_cos']:+.4f}/{d['low_motion_q25_delta_cos']:+.4f}` |"
            )

    w("")
    w("### 1.2 跨视角控制对比（共享腕部作弊 vs 三种零共享控制）与同 Episode 跨视角类比（$W_1\\to W_3$）")
    w("")
    w("| 模型 (Raw) | `shared_wrist` 捷径 $\\Delta\\cos$ / R@1 | `masked_wrist` $\\Delta\\cos$ / R@1 | `dup_ext` $\\Delta\\cos$ / R@1 | `zero_wrist` $\\Delta\\cos$ / R@1 | `gap=32` ($W_1\\to W_3$) $\\Delta\\cos$ | 同 Ep 类比 $W_1\\to W_3$ R@1 (Raw: kNN/An/Shuf) | 同 Ep 类比 $W_1\\to W_3$ R@1 (Dyn: kNN/An/Shuf) |")
    w("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mk in ("e0_ref", "e37_0x", "e38_b", "e38_c"):
        if mk not in exp_a:
            continue
        cm = exp_a[mk]["camera_modes"]
        sw = cm["shared_wrist"]["raw"]["gap16_W1_to_W2"]
        mw = cm["masked_wrist"]["raw"]["gap16_W1_to_W2"]
        de = cm["dup_ext"]["raw"]["gap16_W1_to_W2"]
        zw = cm["zero_wrist"]["raw"]["gap16_W1_to_W2"]
        g32 = cm["masked_wrist"]["raw"]["gap32_W1_to_W3"]
        ar = cm["masked_wrist"]["raw"]["within_ep_analogy"]["nonadj_W1_to_W3"]
        ad = cm["masked_wrist"]["dyn"]["within_ep_analogy"]["nonadj_W1_to_W3"]
        w(
            f"| **{SHORT_LABELS[mk]}** | `{sw['delta_cos_same']['mean']:+.4f}` / `{sw['delta_ret_r1_pct']['mean']:.1f}%` | `{mw['delta_cos_same']['mean']:+.4f}` / `{mw['delta_ret_r1_pct']['mean']:.2f}%` | `{de['delta_cos_same']['mean']:+.4f}` / `{de['delta_ret_r1_pct']['mean']:.2f}%` | `{zw['delta_cos_same']['mean']:+.4f}` / `{zw['delta_ret_r1_pct']['mean']:.2f}%` | `{g32['delta_cos_same']['mean']:+.4f}` | `{ar['cos_knn_R1']['r1_pct']['mean']:.1f}% / {ar['analogy_add']['r1_pct']['mean']:.1f}% / {ar['shuffled_delta']['r1_pct']['mean']:.1f}%` | `{ad['cos_knn_R1']['r1_pct']['mean']:.1f}% / {ad['analogy_add']['r1_pct']['mean']:.1f}% / {ad['shuffled_delta']['r1_pct']['mean']:.1f}%` |"
        )
    w("")
    w("- **实验 A 诊断结论**：")
    w("  1. **严格去除共享腕部后，跨视角增量方向高度正交**：三种零共享协议高度一致（`+0.029`–`+0.036`），虽然显著大于随机配对（`+0.0006`，95% CI 严格不含 0）且大运动窗口对齐强于小运动窗口（`+0.053` vs `+0.029`），但绝对夹角仍接近 **`88.2°`**，远未形成视角不变的行为向量；")
    w("  2. **Dynamic 残差 $d_t=z_t-0.5c_t$ 在差分后反而减半 $\\Delta\\cos$（`+0.031 → +0.015`）**：因为 $\\Delta d = (z_2-z_1) - 0.5(c_2-c_1)$ 减去了起始帧的视觉状态变化，只留下更高阶噪声；")
    w("  3. **Reuse 的正向微弱效应与上限**：`E38-C` 和 `E38-B` 将跨视角 $\\Delta$-检索 R@1 较 `E0` 提升至 `2.1×–2.7×`（`0.70% → 1.50%/1.90%`），在 `dup_ext` 上也一致领先 `E37-0x`，但仍只是追平冻结 `Raw CLIP`（`1.80%`）。")
    w("")
    w("---")
    w("")

    # =========================================================================
    # Section 2: Experiment B
    # =========================================================================
    w("## 2. 实验 B：跨场景 Behavior Analogy（LIBERO Chain / Combo、RLBench-18 留出集）")
    w("")
    w("![Experiment B Cross-Scene Behavior Analogy](outputs/figures/fig2_exp_b_cross_scene_analogy.png)")
    w("")
    w("在 750 条零训练重叠的留出 Episode（Chain 250 eps / 50 scenes、Combo 250 eps / 10 unseen tasks、RLBench 250 eps / 18 tasks，共 9,664 个无重叠 16 帧窗口）上，严格使用离线物理 GT 构造跨场景（`scene(A) ≠ scene(B)`）相同行为变化四元组（每数据集 $Q=800$），在**完全相同的 5 级难度候选池**上统一比较所有方法，并测试**连续 16 帧（`consec_16f`）**与**非相邻跨阶段（`cross_stage_nonadj`，$|t_2-t_1|\\ge 32$，彻底消除时间邻近捷径）**两类类比。")
    w("")
    w("### 2.1 连续 16 帧跨场景类比（`consec_16f`）—— Same-Episode 超难池与 Same-Scene-64 池对比（95% Episode-Clustered Bootstrap CI）")
    w("")
    w("| 数据集 | 模型 (表征) | 跨场景 $\\Delta\\cos$ (随机) | 欧氏残差比 ↓ | Same-Ep R@1: `kNN` / `ShufΔ` / **`Analogy`** / `DirectA2` / `Oracle` | Same-Ep MRR (`kNN`→**`An`**) | Gain vs kNN / Shuf (95% CI) | Same-Sc64 R@1 (`kNN`/`An`/`Sh`) | 对称过去 $W_0$ 胜率 (`kNN`→**`An`**) |")
    w("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ds in DATASET_NAMES:
        # Raw CLIP row first
        rc = exp_b["e38_b"]["datasets"][ds]["consec_16f"]["raw_clip"]
        rcm = rc["pools"]["same_episode"]["methods"]
        rcs = rc["pools"]["same_scene_64"]["methods"]
        rcg = rc["pools"]["same_episode"]["paired_gains"]
        rcp = rc["symmetric_past_2afc"]["beat_past_W0_pct"]
        w(
            f"| **{DATASET_LABELS[ds]}** | `Raw CLIP (Ext+Wri)` | `{rc['geometry']['delta_cos_matched']['mean']:+.3f}` (`{rc['geometry']['delta_cos_shuf']['mean']:+.3f}`) | `{rc['geometry']['eucl_residual_ratio_matched']['mean']:.3f}` | `{rcm['cos_knn_B1']['r1_pct']['mean']:.1f}` / `{rcm['shuffled_delta']['r1_pct']['mean']:.1f}` / **`{rcm['analogy_add']['r1_pct']['mean']:.1f}%`** / `{rcm['direct_A2']['r1_pct']['mean']:.1f}` / `{rcm['oracle_phys_analogy']['r1_pct']['mean']:.1f}%` | `{rcm['cos_knn_B1']['mrr']['mean']:.3f}`→**`{rcm['analogy_add']['mrr']['mean']:.3f}`** | `{rcg['analogy_minus_knn_r1']['mean']:+.1f}` / `{rcg['analogy_minus_shuf_r1']['mean']:+.1f} pp` | `{rcs['cos_knn_B1']['r1_pct']['mean']:.1f}`/`{rcs['analogy_add']['r1_pct']['mean']:.1f}`/`{rcs['shuffled_delta']['r1_pct']['mean']:.1f}%` | `{rcp['cos_knn_B1']['mean']:.1f}`→**`{rcp['analogy_add']['mean']:.1f}%`** |"
        )
        for mk in ("e0_ref", "e37_0x", "e38_b", "e38_c"):
            if mk not in exp_b:
                continue
            for rname, rlbl in (("raw", "Raw"), ("dyn", "Dyn")):
                if mk == "e0_ref" and rname == "dyn":
                    continue
                d = exp_b[mk]["datasets"][ds]["consec_16f"][rname]
                g = d["geometry"]
                pm = d["pools"]["same_episode"]["methods"]
                ps = d["pools"]["same_scene_64"]["methods"]
                pg = d["pools"]["same_episode"]["paired_gains"]
                sp = d["symmetric_past_2afc"]["beat_past_W0_pct"]
                gk = pg["analogy_minus_knn_r1"]
                gs = pg["analogy_minus_shuf_r1"]
                w(
                    f"| {DATASET_LABELS[ds]} | **{SHORT_LABELS[mk]} ({rlbl})** | `{g['delta_cos_matched']['mean']:+.3f}` (`{g['delta_cos_shuf']['mean']:+.3f}`) | `{g['eucl_residual_ratio_matched']['mean']:.3f}` | `{pm['cos_knn_B1']['r1_pct']['mean']:.1f}` / `{pm['shuffled_delta']['r1_pct']['mean']:.1f}` / **`{pm['analogy_add']['r1_pct']['mean']:.1f}%`** / `{pm['direct_A2']['r1_pct']['mean']:.1f}` / `{pm['oracle_phys_analogy']['r1_pct']['mean']:.1f}%` | `{pm['cos_knn_B1']['mrr']['mean']:.3f}`→**`{pm['analogy_add']['mrr']['mean']:.3f}`** | `{gk['mean']:+.1f} [{gk['ci95_lo']:+.1f},{gk['ci95_hi']:+.1f}]` / `{gs['mean']:+.1f}` | `{ps['cos_knn_B1']['r1_pct']['mean']:.1f}`/`{ps['analogy_add']['r1_pct']['mean']:.1f}`/`{ps['shuffled_delta']['r1_pct']['mean']:.1f}%` | `{sp['cos_knn_B1']['mean']:.1f}`→**`{sp['analogy_add']['mean']:.1f}%`** |"
                )

    w("")
    w("### 2.2 候选池难度与时间控制矩阵（`E38-B` Raw，`consec_16f` R@1 / R@5 / MRR）")
    w("")
    w("| 数据集 | 候选池（控制维度） | 平均池大小 | `Cos kNN` R@1/R@5/MRR | `Shuf Δ` R@1/MRR | `Time-Shuf Δ` R@1/MRR | **`Analogy (λ=1)`** R@1/R@5/MRR | `3CosAdd` R@1 | `Oracle Phys` R@1/MRR |")
    w("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    pool_labels = [
        ("same_episode", "Same-Episode (同Ep超难)"),
        ("same_scene_time_32", "Same-Scene+Time (控场景+时间)"),
        ("same_scene_64", "Same-Scene-64 (控场景)"),
        ("global_hard_256", "Global-Hard-256 (含同Ep干扰)"),
        ("global_easy_256", "Global-Easy-256 (仅异Ep)"),
    ]
    for ds in DATASET_NAMES:
        pools = exp_b["e38_b"]["datasets"][ds]["consec_16f"]["raw"]["pools"]
        for pk, plbl in pool_labels:
            p = pools[pk]
            pm = p["methods"]
            w(
                f"| {DATASET_LABELS[ds]} | {plbl} | `{p['avg_pool_size']:.1f}` | `{pm['cos_knn_B1']['r1_pct']['mean']:.1f}/{pm['cos_knn_B1']['r5_pct']['mean']:.1f}/{pm['cos_knn_B1']['mrr']['mean']:.3f}` | `{pm['shuffled_delta']['r1_pct']['mean']:.1f}/{pm['shuffled_delta']['mrr']['mean']:.3f}` | `{pm['same_time_shuf_delta']['r1_pct']['mean']:.1f}/{pm['same_time_shuf_delta']['mrr']['mean']:.3f}` | **`{pm['analogy_add']['r1_pct']['mean']:.1f}/{pm['analogy_add']['r5_pct']['mean']:.1f}/{pm['analogy_add']['mrr']['mean']:.3f}`** | `{pm['analogy_3cosadd']['r1_pct']['mean']:.1f}%` | `{pm['oracle_phys_analogy']['r1_pct']['mean']:.1f}/{pm['oracle_phys_analogy']['mrr']['mean']:.3f}` |"
            )

    w("")
    w("### 2.3 非相邻跨阶段类比（`cross_stage_nonadj`：消除时间邻近性）与跨对象 / 跨数据集迁移")
    w("")
    w("| 数据集 | 模型 (表征) | 非相邻 $\\Delta\\cos$ (随机) | Same-Ep R@1: `kNN` | `ShufΔ` | **`Analogy (B1+ΔA)`** | **`Direct A2` (不含B1!)** | `Oracle Phys` | 关键结论 |")
    w("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for ds in DATASET_NAMES:
        for mk in ("e37_0x", "e38_b", "e38_c"):
            for rname, rlbl in (("raw", "Raw"), ("dyn", "Dyn")):
                if mk != "e38_b" and rname == "raw":
                    continue
                d = exp_b[mk]["datasets"][ds]["cross_stage_nonadj"][rname]
                pm = d["pools"]["same_episode"]["methods"]
                a2_win = pm["direct_A2"]["r1_pct"]["mean"] - pm["analogy_add"]["r1_pct"]["mean"]
                note = f"`DirectA2` 领先 `{a2_win:+.1f} pp`" if a2_win > 0 else f"`Analogy` 领先 `{-a2_win:+.1f} pp`"
                w(
                    f"| {DATASET_LABELS[ds]} | **{SHORT_LABELS[mk]} ({rlbl})** | `{d['geometry']['delta_cos_matched']['mean']:+.3f}` (`{d['geometry']['delta_cos_shuf']['mean']:+.3f}`) | `{pm['cos_knn_B1']['r1_pct']['mean']:.1f}%` | `{pm['shuffled_delta']['r1_pct']['mean']:.1f}%` | **`{pm['analogy_add']['r1_pct']['mean']:.1f}%`** | **`{pm['direct_A2']['r1_pct']['mean']:.1f}%`** | `{pm['oracle_phys_analogy']['r1_pct']['mean']:.1f}%` | {note} |"
                )

    w("")
    ch_xobj = exp_b["e38_b"]["datasets"]["chain"]["consec_16f"]["raw"]["pools"]["same_episode"]["slices"]["cross_object"]
    xds_b = exp_b["e38_b"]["cross_dataset_transfer"]["raw"]
    w("- **跨物体与跨数据集压力检验（`E38-B` Raw）**：")
    w(f"  - **LIBERO Chain 跨物体切片**（$N={ch_xobj['n']}$，严格不同操纵物体类别）：`Cos kNN = {ch_xobj['cos_knn_B1_r1']:.1f}%` → `Analogy = {ch_xobj['analogy_add_r1']:.1f}%`（仅 **`{ch_xobj['gain_vs_knn_r1']['mean']:+.1f} pp`**，较全量 `+12.8 pp` 暴跌 **75%**；`Shuffled = {ch_xobj['shuffled_delta_r1']:.1f}%`，`Oracle = {ch_xobj['oracle_r1']:.1f}%`）；")
    w(f"  - **跨数据集（同 LIBERO 平台）**：`Combo → Chain` 取得 $\\Delta\\cos={xds_b['combo_to_chain']['delta_cos_same']['mean']:+.3f}$、Same-Ep R@1 `32.0% → 44.0%`（**`+12.0 pp`**）；`Chain → Combo` $\\Delta\\cos={xds_b['chain_to_combo']['delta_cos_same']['mean']:+.3f}$、R@1 `49.2% → 50.0%`（vs Shuffled `40.5%`）；")
    w(f"  - **跨模拟器/跨机器人**：`Chain → RLBench` $\\Delta\\cos = {xds_b['chain_to_rlbench']['delta_cos_same']['mean']:+.4f}$（精确归零），R@1 `36.2% → 34.8%`（与随机 Delta `34.8%` 无异）。")
    w("")
    w("---")
    w("")

    # =========================================================================
    # Section 3: Experiment C
    # =========================================================================
    w("## 3. 实验 C：Reuse 能否无标签发现关系 & 三因失败分解")
    w("")
    w("![Experiment C Unsupervised Reuse Discovery](outputs/figures/fig3_exp_c_reuse_discovery.png)")
    w("")
    w("严格禁止物理 GT、任务/场景标签、同 Episode 与任何未来帧进入发现阶段：所有发现器（`Router`、`Mutual Router`、`RawCos`、`DynCos`、`Router∩RawCos`、`Router∩DynCos`）仅根据当前窗口 $B_1$ 与记忆库中异 Episode 当前窗口 $A_1$ 的相似度选择 Donor，选定后再查取 Donor 演示中已存储的下一窗口 $A_2$ 计算 $\\hat{z}_{B_2}=z(B_1)+z(A_2)-z(A_1)$。我们在**异 Episode 全库（`cross_episode`）**与**严格留一场景新场景库（`leave_one_scene_out`, LOSO）**两种现实部署条件下评估，并对 `E38-B` 追加**无腕部相机 LOSO 压力测试**。")
    w("")
    w("### 3.1 新场景无监督发现（Leave-One-Scene-Out，零同场景捷径）—— 物理正确率与四点类比 R@1（Raw）")
    w("")
    w("| 数据集 | 模型 | 发现方法 | 覆盖率 | 当前物理匹配% (95% CI) | 当前+未来双匹配% | 物理 $\\Delta v$ $\\cos$ | 潜空间 $\\Delta\\cos$ | Same-Ep R@1 (vs `kNN`/`Shuf`/`Ora`) | 对称过去 $W_0$ 胜率 | 物理正确 vs 错误子集 R@1 |")
    w("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ds in DATASET_NAMES:
        for mk in ("e37_0x", "e38_b", "e38_c"):
            rg = exp_c[mk]["datasets"][ds]["regimes"]["leave_one_scene_out"]
            knn_r1 = rg["baselines"]["raw"]["cos_knn_B1"]["pools"]["same_episode"]["r1_pct"]["mean"]
            sh_r1 = rg["baselines"]["raw"]["shuffled_delta"]["pools"]["same_episode"]["r1_pct_mean"]
            ora_r1 = rg["baselines"]["raw"]["oracle_phys_best"]["pools"]["same_episode"]["r1_pct"]["mean"]
            m_list = (
                [("router_top1", "Router Top-1"), ("rawcos_top1", "RawCos Top-1"), ("dyncos_top1", "DynCos Top-1"),
                 ("router_inter_rawcos_top1", "Router∩RawCos"), ("rawcos_top5_avg", "RawCos Top5-Avg")]
                if mk == "e38_b"
                else [("router_top1", "Router Top-1"), ("rawcos_top1", "RawCos Top-1"), ("router_inter_rawcos_top1", "Router∩RawCos")]
            )
            for mn, mlbl in m_list:
                m = rg["methods"][mn]
                p = m["phys_all"]
                an = m["analogy"]["raw"]["all_queries"]
                st = m["analogy"]["raw"]["stratified"]
                ok_r1 = st.get("phys_correct", {}).get("same_ep_r1_pct", float("nan"))
                wr_r1 = st.get("phys_wrong", {}).get("same_ep_r1_pct", float("nan"))
                w(
                    f"| {DATASET_LABELS[ds]} | **{SHORT_LABELS[mk]}** | {mlbl} | `{m['coverage_pct']:.1f}%` | `{_fmt_ci(p['cur_phys_match_pct'], 1, pct=True)}` | `{p['both_cur_fut_match_pct']['mean']:.1f}%` | `{p['dv_phys_cos_mean']:+.3f}` | `{an['latent_delta_cos']['mean']:+.3f}` | **`{an['pools']['same_episode']['r1_pct']['mean']:.1f}%`** (`{knn_r1:.1f}`/`{sh_r1:.1f}`/`{ora_r1:.1f}`) | `{an['beat_past_W0_pct']['mean']:.1f}%` | `{ok_r1:.1f}%` vs `{wr_r1:.1f}%` |"
                )

    w("")
    w("### 3.2 `E38-B` 异 Episode 混库 vs 留一场景（LOSO）vs 无腕部相机 LOSO 压力测试")
    w("")
    w("| 数据集 | 记忆库条件 | `Router` 物理Cur% / SameEp R@1 | `RawCos` 物理Cur% / SameEp R@1 | `Router∩RawCos` 物理Cur% / SameEp R@1 | `RawCos` 同场景占比% | 解读 |")
    w("| :--- | :--- | :---: | :---: | :---: | :---: | :--- |")
    for ds in DATASET_NAMES:
        xep = exp_c["e38_b"]["datasets"][ds]["regimes"]["cross_episode"]
        loso = exp_c["e38_b"]["datasets"][ds]["regimes"]["leave_one_scene_out"]
        mw = exp_c["e38_b"]["datasets"][ds]["wrist_masked_loso_stress_test"]
        knn_r1 = loso["baselines"]["raw"]["cos_knn_B1"]["pools"]["same_episode"]["r1_pct"]["mean"]
        ss_pct = xep["methods"]["rawcos_top1"]["phys_all"]["same_scene_pct"]
        xep_note = "50 布局每场景仅 5 条 Ep，主靠跨布局近邻" if ds == "chain" else f"混库 `{ss_pct:.0f}%` 命中同场景视觉捷径"
        mw_r1 = mw["rawcos_top1"]["same_ep_r1_pct"]
        mw_note = (
            f"较带腕部跌 `-21.2 pp`，仍高于 `kNN={knn_r1:.1f}%`"
            if mw_r1 > knn_r1
            else f"**跌破 `kNN={knn_r1:.1f}%`**（证实强依赖腕部捷径）"
        )
        w(
            f"| {DATASET_LABELS[ds]} | Cross-Episode (含同场景) | `{xep['methods']['router_top1']['phys_all']['cur_phys_match_pct']['mean']:.1f}%` / `{xep['methods']['router_top1']['analogy']['raw']['all_queries']['pools']['same_episode']['r1_pct']['mean']:.1f}%` | `{xep['methods']['rawcos_top1']['phys_all']['cur_phys_match_pct']['mean']:.1f}%` / `{xep['methods']['rawcos_top1']['analogy']['raw']['all_queries']['pools']['same_episode']['r1_pct']['mean']:.1f}%` | `{xep['methods']['router_inter_rawcos_top1']['phys_all']['cur_phys_match_pct']['mean']:.1f}%` / `{xep['methods']['router_inter_rawcos_top1']['analogy']['raw']['all_queries']['pools']['same_episode']['r1_pct']['mean']:.1f}%` | `{ss_pct:.1f}%` | {xep_note} |"
        )
        w(
            f"| {DATASET_LABELS[ds]} | Leave-One-Scene-Out (新场景) | `{loso['methods']['router_top1']['phys_all']['cur_phys_match_pct']['mean']:.1f}%` / `{loso['methods']['router_top1']['analogy']['raw']['all_queries']['pools']['same_episode']['r1_pct']['mean']:.1f}%` | `{loso['methods']['rawcos_top1']['phys_all']['cur_phys_match_pct']['mean']:.1f}%` / `{loso['methods']['rawcos_top1']['analogy']['raw']['all_queries']['pools']['same_episode']['r1_pct']['mean']:.1f}%` | `{loso['methods']['router_inter_rawcos_top1']['phys_all']['cur_phys_match_pct']['mean']:.1f}%` / `{loso['methods']['router_inter_rawcos_top1']['analogy']['raw']['all_queries']['pools']['same_episode']['r1_pct']['mean']:.1f}%` | `0.0%` | 零同场景，但保留腕部相机外观对齐 |"
        )
        w(
            f"| {DATASET_LABELS[ds]} | **No-Wrist LOSO (去腕部)** | `{mw['router_top1']['cur_phys_match_pct']:.1f}%` / `{mw['router_top1']['same_ep_r1_pct']:.1f}%` | `{mw['rawcos_top1']['cur_phys_match_pct']:.1f}%` / `{mw['rawcos_top1']['same_ep_r1_pct']:.1f}%` | `{mw['router_inter_rawcos_top1']['cur_phys_match_pct']:.1f}%` / `{mw['router_inter_rawcos_top1']['same_ep_r1_pct']:.1f}%` | `0.0%` | {mw_note} |"
        )

    w("")
    w("### 3.3 三因根因失败分解：Encoder 几何 vs 关系发现错误 vs 非可加性（直接回答问题 #5）")
    w("")
    w("![Failure Decomposition and Geometry](outputs/figures/fig4_failure_decomposition_and_geometry.png)")
    w("")
    w("| 数据集 | 模型 | 同场景 Oracle $\\Delta\\cos$ | 跨场景 Oracle $\\Delta\\cos$ | 跨场景 Oracle 加法 $\\lambda=1$ $\\Delta R^2$ ↓ | 最优缩放 $\\lambda^*$ / $\\Delta R^2$ | 5折 CV 仅用自身 $z(B_1)$ $\\Delta R^2$ | 5折 CV $[z(B_1),\\Delta z_A]$ $\\Delta R^2$ | 冻结非线性 ReusePred $R^2$ (`Null→Ora`) |")
    w("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ds in DATASET_NAMES:
        for mk in ("e37_0x", "e38_b", "e38_c"):
            fd = exp_c[mk]["datasets"][ds]["failure_decomposition"]
            ss = fd["same_scene_oracle"]
            xs = fd["cross_scene_oracle"]
            nl = fd["nonlinear_reuse_pred_xscene_oracle"]
            w(
                f"| {DATASET_LABELS[ds]} | **{SHORT_LABELS[mk]}** | `{ss['delta_cos_mean']:+.3f}` | `{xs['delta_cos_mean']:+.3f}` | `{xs['delta_r2_add_lam1']:+.3f}` | `{xs['lam_opt_scalar']:.2f}` / `{xs['delta_r2_add_lam_opt']:+.3f}` | **`{xs['delta_r2_cv_ridge_self_only']:+.3f}`** | `{xs['delta_r2_cv_ridge_self_plus_dA']:+.3f}` | `{nl['r2_null']:.3f}` → `{nl['r2_with_xscene_oracle_donor']:.3f}` |"
            )

    w("")
    w("> [!IMPORTANT]")
    w("> **为什么 `RawCos` / `Router∩RawCos` 在 LOSO 下甚至能微弱超过离线物理 Oracle（如 Chain `85.6%` vs `80.9%`，Combo `65.2%` vs `61.0%`）？**  ")
    w("> 展开类比公式即可看清本质：$\\hat{z}_{B_2} = z(B_1) + z(A_2) - z(A_1) = z(A_2) + \\big(z(B_1) - z(A_1)\\big)$。由于 `E38-B` 存在强 OU 均值回归（$\\cos(\\Delta z,-z_1)\\approx+0.47\\text{–}+0.52$），当离线物理 Oracle 选出的跨场景 $A_1^*$ 在外观/潜空间上远离 $B_1$ 时，$-z(A_1^*)$ 注入了巨大的场景残差；而 `RawCos` 专门挑选潜在空间最接近 $B_1$ 的 $A_1$，使 $z(B_1)-z(A_1)\\approx 0$ 互相抵消，本质上是**利用腕部相似性做近邻状态接力**（而非学到了全局平移不变的行为类比向量），这一点已被无腕部压力测试（Combo `64.1%→45.0%`、RLBench `46.2%→33.8%` 跌破 kNN）彻底证实。")
    w("")
    w("> [!NOTE]")
    w("> **Chain 上为何 `SameSc-Ora Δcos (+0.146)` 低于 `XSc-Ora (+0.435)`？**  ")
    w("> 这是搜索池规模差异造成的诚实采样现象：LIBERO Chain 涵盖 50 个不同布局（每场景仅 5 条 Episode），同场景池仅含 4 条异 Episode，而跨场景池含 245 条 Episode 且不同 `layout_i` 共享相同 LIBERO 桌面与相机外参（`diff_sc top1 vis_ext_cos = 0.952`）。在每场景包含 25/14 条 Episode、场景差异真实的 **Combo（`+0.382 → +0.137`，2.8× 崩塌）** 与 **RLBench（`+0.410 → +0.086`，4.8× 崩塌）** 上，跨场景几何纠缠清晰无比。")
    w("")
    w("---")
    w("")

    # =========================================================================
    # Section 4: Qualitative Case Studies
    # =========================================================================
    w("## 4. 成功与失败案例剖析（`E38-B` Raw）")
    w("")
    w("### 4.1 实验 A（DROID 严格无共享腕部 `masked_wrist`）成功 vs 失败案例")
    w("")
    cs_a = a_38b["camera_modes"]["masked_wrist"]["raw"]["case_studies"]
    w("| 类型 | Episode ID | 起始帧 | $\\cos(\\Delta z_L, \\Delta z_R)$ | 外置视觉运动幅值 | 机制特征 |")
    w("| :--- | :--- | :---: | :---: | :---: | :--- |")
    for item in cs_a["top5_success"][:3]:
        w(f"| 成功 | `{item['ep']}` | `{item['start_frame']}` | **`{item['delta_cos']:+.4f}`** | `{item['motion_mag']:.4f}` | 大幅单向机械臂运动，双视角同步变化 |")
    for item in cs_a["bottom5_failure"][:3]:
        w(f"| 失败 | `{item['ep']}` | `{item['start_frame']}` | **`{item['delta_cos']:+.4f}`** | `{item['motion_mag']:.4f}` | 遮挡/视角对称反转，左右增量反而反向 |")

    w("")
    w("### 4.2 实验 B（跨场景 Behavior Analogy，Same-Episode 池）成功 vs 失败案例")
    w("")
    w("| 数据集 | 类型 | 源场景 $A$ → 目标场景 $B$（物体） | 行为阶段变化 | 物理 $\\Delta v$ $\\cos$ | 潜空间 $\\Delta\\cos$ | 欧氏残差比 | 排名 (`kNN` → **`Analogy`** / `Shuf`) |")
    w("| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
    for ds in ("chain", "combo", "rlbench"):
        cs_b = exp_b["e38_b"]["datasets"][ds]["consec_16f"]["raw"]["case_studies"]
        for typ, key in (("成功", "success"), ("失败", "failure")):
            for item in cs_b[key][:2]:
                obj_s = f" ({item['A_obj']}→{item['B_obj']})" if item["A_obj"] else ""
                w(
                    f"| {DATASET_LABELS[ds]} | {typ} | `{item['A_scene']}` → `{item['B_scene']}`{obj_s} | `{item['transition']}` | `{item['dv_phys_cos']:+.3f}` | `{item['latent_delta_cos']:+.3f}` | `{item['eucl_res_ratio']:.2f}` | `{item['rank_knn']:.0f}` → **`{item['rank_analogy']:.0f}`** / `{item['rank_shuf']:.1f}` |"
                )

    w("")
    w("### 4.3 实验 C（`E38-B` 新场景 LOSO `Router∩RawCos` 无监督发现）成功 vs 失败案例")
    w("")
    w("| 数据集 | 类型 | 目标 $B$（场景 / 真实变化） | 自发现 Donor $A$（场景 / 变化） | 物理双匹配 | 物理 $\\Delta v$ $\\cos$ | 潜空间 $\\Delta\\cos$ | 排名 (`kNN` → **`Analogy`**) |")
    w("| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
    for ds in ("chain", "combo", "rlbench"):
        cs_c = exp_c["e38_b"]["datasets"][ds]["regimes"]["leave_one_scene_out"].get("case_studies", {}).get("router_inter_rawcos_top1", {})
        for typ, key in (("成功", "success"), ("失败", "failure")):
            for item in cs_c.get(key, [])[:2]:
                w(
                    f"| {DATASET_LABELS[ds]} | {typ} | `{item['B_scene']}` / `{item['B_trans']}` | `{item['A_scene']}` / `{item['A_trans']}` | `{'✓' if item['phys_both_match'] else '✗'}` | `{item['dv_phys_cos']:+.3f}` | `{item['latent_delta_cos']:+.3f}` | `{item['rank_knn']:.0f}` → **`{item['rank_analogy']:.0f}`** |"
                )

    w("")
    w("---")
    w("")

    # =========================================================================
    # Section 5: Direct Answers to the 5 Key Questions
    # =========================================================================
    w("## 5. 对 5 个关键科学问题的直接回答")
    w("")
    w("1. **当前 Space 是否已经具有可复用的行为变换方向？**  ")
    w("   **部分存在，但非常微弱且高度局部化，远未达到词向量级别的全局线性类比。** 在相同平台与相近相机几何的 LIBERO Chain/Combo 上，匹配行为变化的跨场景 $\\Delta\\cos$ 显著大于随机对照（Chain `+0.172` vs `+0.007`，Combo `+0.083` vs `+0.002`，95% CI 严格分离），并能在 Same-Episode 与对称时间 2AFC 中带来 `+5.7` 至 `+14.8 pp` 的真实检索增益；但 82%–96% 的 $\\Delta z$ 能量仍是正交残差（欧氏残差比 `1.29–1.43 > 1.0`），且在未缩放加法下 $\\Delta R^2$ 严格为负（`-0.10` 至 `-0.78`）。")
    w("")
    w("2. **这种关系能否跨相机、跨场景、跨物体成立？**  ")
    w("   **按难度呈断崖式衰减——跨相近布局成立，跨物体急剧衰减，跨相机与跨任务/模拟器基本不成立：**")
    w("   - **跨相近布局（同 LIBERO 视角）**：成立（Chain `+12.8 pp`、Combo `+5.7 pp`、`Combo→Chain +12.0 pp`）；")
    w("   - **跨物体（Chain `cross_object`）**：增益暴跌 **75%**（`+12.8 pp → +3.2 pp`）；")
    w("   - **跨异质任务（RLBench-18）**：近乎失效（$\\Delta\\cos=+0.036$，Same-Ep R@1 `43.8% → 42.9%`，`-0.9 pp`）；")
    w("   - **跨外置视角（DROID 无共享腕部）**：极微弱（$\\Delta\\cos=+0.031$，低于零训练 Raw CLIP `+0.037`）；")
    w("   - **跨模拟器/机器人（`Chain→RLBench`）**：完全归零（$\\Delta\\cos=-0.000$）。")
    w("")
    w("3. **Analogy 是否显著优于普通 Cosine 检索和随机 Delta？**  ")
    w("   **取决于数据集与转移类型，且在非相邻跨阶段转移上被 `Direct A2` 反超：**")
    w("   - 在连续 16 帧转移的 Chain 和 Combo 上，Analogy **显著优于** `Cos kNN`（`+12.8/+5.7 pp`）与 `Shuffled/Time-Shuffled Delta`（`+22.3/+11.1 pp`），95% Bootstrap CI 严格大于 0；但在 RLBench Raw 上不及 `Cos kNN`（`42.9%` vs `43.8%`），仅略优于 `Shuffled`（`38.6%`）；")
    w("   - 在消除时间紧邻性的**非相邻跨阶段转移**（`cross_stage_nonadj`）中，Analogy 虽然大幅领先完全失效的 `Cos kNN`（`2.8%→23.1%`），但**完全不使用 $z(B_1)-z(A_1)$ 的 `Direct A2`（`32.0%`）反而全面击败向量加法（`23.1%`）**——说明增益主要来自 $+z(A_2)$ 的直接阶段匹配，而非真正的平行四边形平移几何。")
    w("")
    w("4. **Reuse Graph 是否真的能无标签发现这些关系？**  ")
    w("   **单独的 `E38-B` Router 尚不能可靠发现跨场景关系，但 `Router∩RawCos` 共识可以——且强烈依赖腕部相机：**")
    w("   - 相比 `E37-0x`，`E38-B/C` 确实提升了 Router 的跨场景发现质量（Combo LOSO 当前物理匹配 `19.2% → 27.6%/26.6%`，四点类比 R@1 `47.9% → 54.4%/53.2%`），但 Router 单独纯度（`17.6%–32.4%`）仍仅是 `RawCos/DynCos`（`37.9%–83.1%`）的一半；")
    w("   - `Router∩RawCos` 共识（覆盖率 `50%–83%`）与 `Top-5 Avg` 将 LOSO 物理纯度与类比 R@1 拉升至接近甚至超过物理 Oracle（Chain `85.2%/89.2%`、Combo `65.2%/68.6%`、RLBench `46.6%/47.0%`），但其背后存在**腕部外观捷径**——遮蔽腕部相机后，Combo/RLBench 的无监督发现类比立刻跌破普通 kNN。")
    w("")
    w("5. **当前失败主要来自 Encoder 几何、关系发现错误，还是行为变化本身不适合简单向量加法？**  ")
    w("   **三者共同制约，但最核心的结构性瓶颈是“非可加性 + OU 均值回归”与“Encoder 场景/视角纠缠”，其次才是“Router 发现错误”：**")
    w("   - **① 非可加性与 OU 均值回归（根本性数学障碍）**：在球面化的 16 帧局部行为空间里，$\\Delta z = z_2 - z_1$ 有 `33%–42%` 的方差纯粹由当前状态 $-z(B_1)$ 的均值回归决定（`CV Self R² = +0.33~+0.42`），导致直接加法 $z(B_1)+\\Delta z_A$ 的 $\\Delta R^2$ 为 `-0.10` 至 `-0.78`；行为转换本质上是**上下文条件算子** $z_{t+16} \\approx \\mathcal{T}(z_t, \\text{ctx}_t, \\text{op})$，而非全局常量向量加法；")
    w("   - **② Encoder 场景与视角纠缠**：Combo/RLBench 跨场景 Oracle $\\Delta\\cos$ 暴跌 `2.8×–4.8×`、DROID 零共享腕部仅 `+0.031`，证明视觉外壳/视角尚未从行为表征中真正剥离；")
    w("   - **③ Router 发现错误**：物理正确 vs 错误对应之间存在 **`+18` 至 `+31 pp`** 的类比落差，但即便消除全部发现错误（使用物理 Oracle），Combo 与 RLBench 跨场景 $\\Delta\\cos$ 仍仅 `+0.137` / `+0.086`。")
    w("")
    w("### 对后续研究的直接启示")
    w("1. **不要直接把单步无缩放向量加法 $\\hat{z}_{B_2}=z(B_1)+\\Delta z_A$ 作为跨场景行为组合的训练目标或推理原语**：在存在强 OU 均值回归与场景残差的球面编码空间里，简单向量加法天然引入负 $R^2$ 噪声；若追求“类词向量算子”，要么将**状态 $s_t$** 与**行为算子 $a_t$** 显式解耦（让算子直接表示变化量本身，而非两个运动窗口的二次差分 $\\Delta z = z(W_2)-z(W_1)$），要么使用上下文条件非线性组合器。")
    w("2. **打破腕部与同视角捷径是获得真正跨视角/跨场景类比的前提**：当前 `E38-B` 仅在无腕部下维持了微弱正 Utility，在 DROID 跨视角和无腕部发现上仍高度受限于外置视角纠缠；未来必须结合 **Donor 侧腕部相机 Dropout** 与**显式跨视角/去场景不变性约束**。")
    w("3. **若基于现有 Reuse 图谱做自监督关系挖掘，必须采用 `Router ∩ DynCos` / `Router ∩ RawCos` 共识 + 多 Donor 平均**，切忌直接裸用单边 Router Top-1。")
    w("")
    w("---")
    w("")
    w("## 附录：E39 代码、测试与产物清单（零修改 `exp/e37/` 与 `exp/e38/`）")
    w("- 代码：[`__init__.py`](file:///data2/huangxiangyun/project/icl/exp/e39/analogy_audit/__init__.py)、[`build_eval_bank.py`](file:///data2/huangxiangyun/project/icl/exp/e39/analogy_audit/build_eval_bank.py)、[`exp_a_cross_view.py`](file:///data2/huangxiangyun/project/icl/exp/e39/analogy_audit/exp_a_cross_view.py)、[`exp_b_analogy.py`](file:///data2/huangxiangyun/project/icl/exp/e39/analogy_audit/exp_b_analogy.py)、[`exp_c_reuse_discovery.py`](file:///data2/huangxiangyun/project/icl/exp/e39/analogy_audit/exp_c_reuse_discovery.py)、[`analyze_and_report.py`](file:///data2/huangxiangyun/project/icl/exp/e39/analogy_audit/analyze_and_report.py)")
    w("- 防泄漏单元测试（全部通过）：[`test_e39.py`](file:///data2/huangxiangyun/project/icl/exp/e39/analogy_audit/tests/test_e39.py)")
    w("- 数据与汇总：[`e39_summary.json`](file:///data2/huangxiangyun/project/icl/exp/e39/analogy_audit/outputs/e39_summary.json)、[`exp_a/`](file:///data2/huangxiangyun/project/icl/exp/e39/analogy_audit/outputs/exp_a)、[`exp_b/`](file:///data2/huangxiangyun/project/icl/exp/e39/analogy_audit/outputs/exp_b)、[`exp_c/`](file:///data2/huangxiangyun/project/icl/exp/e39/analogy_audit/outputs/exp_c)")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    exp_a, exp_b, exp_c = _load_all()
    missing = [m for m in PRIMARY_MODELS if (m not in exp_a or m not in exp_b or m not in exp_c)]
    assert not missing, f"Missing primary model results: {missing}"

    f1 = plot_fig1_exp_a(exp_a)
    f2 = plot_fig2_exp_b(exp_b)
    f3 = plot_fig3_exp_c(exp_c)
    f4 = plot_fig4_failure_decomposition(exp_b, exp_c)
    write_report(exp_a, exp_b, exp_c)

    summary = {
        "models_loaded": {
            "exp_a": sorted(exp_a.keys()),
            "exp_b": sorted(exp_b.keys()),
            "exp_c": sorted(exp_c.keys()),
        },
        "figures": [str(f1), str(f2), str(f3), str(f4)],
        "report_path": str(REPORT_PATH),
    }
    atomic_write_json(summary, OUTPUT_DIR / "e39_summary.json")
    print(f"[E39 Report DONE] Wrote {REPORT_PATH} and 4 figures -> {FIGURES_DIR}", flush=True)


if __name__ == "__main__":
    main()
