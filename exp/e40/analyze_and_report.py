#!/usr/bin/env python3
"""E40 — Cross-View Behavior Reuse: Analysis, Summary JSON & Publication Figures.

Generates 4 publication-quality figures in `exp/e40/outputs/figures/` and unified
`exp/e40/outputs/e40_summary.json` covering:
  - Fig 1: Training Dynamics & Iterative Diagnostic Evolution (Round 1 -> Round 2 -> Round 3
           -> 24K curves: DROID L↔R R@1, SameEp TimeMatch 2AFC, Δcos, CVR R², eRank, Grad Cos)
  - Fig 2: DROID Strict Zero-Wrist Alignment, Motion-vs-Background TimeMatch (High vs Low Motion),
           and Cross-View Reuse Donor Ablation (True vs Null vs Random vs Time-Shuffled)
  - Fig 3: Cross-Domain Transfer to LIBERO (Chain / Unseen / Combo) & RLBench-18
           (Retrieval mAP, HN AUROC, Action/Obj/Stage Probes, eRank vs Anisotropy)
  - Fig 4: E39 Analogy Benchmark Geometry & Downstream 5% BC + Combination Unseen-10 Closed-Loop SR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e40 import (
    E40_CLOSED_LOOP_DIR,
    E40_DIAG_EVAL_DIR,
    E40_ENCODERS_DIR,
    E40_FIGURES_DIR,
    E40_FULL_EVAL_DIR,
    E40_OUTPUT_DIR,
    E40_POLICIES_DIR,
    ensure_dirs,
)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 180,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

MODEL_ORDER = ("raw_clip", "e37_0x", "e38_b", "e40_base", "e40_a", "e40_b", "e40_c")
MODEL_LABELS = {
    "raw_clip": "Raw CLIP",
    "e37_0x": "E37-0x",
    "e38_b": "E38-B",
    "e40_base": "E40-Base",
    "e40_a": "E40-A\n(+CVC)",
    "e40_b": "E40-B\n(+CVC+CVR)",
    "e40_c": "E40-C\n(+CVR)",
}
MODEL_COLORS = {
    "raw_clip": "#7f7f7f",
    "e37_0x": "#8c564b",
    "e38_b": "#9467bd",
    "e40_base": "#aec7e8",
    "e40_a": "#1f77b4",
    "e40_b": "#d62728",
    "e40_c": "#2ca02c",
}


def _load_eval_set(eval_dir: Path, step_tag: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for mk in MODEL_ORDER:
        tag = "ref" if mk == "raw_clip" else ("last_ema" if mk in ("e37_0x", "e38_b") else step_tag)
        p = eval_dir / f"eval_{mk}_{tag}.json"
        if p.is_file():
            out[mk] = json.loads(p.read_text())
    return out


def _load_training_metrics() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for v in ("e40_base", "e40_a", "e40_b", "e40_c"):
        p = E40_ENCODERS_DIR / v / "seed_42" / "metrics.json"
        if p.is_file():
            out[v] = json.loads(p.read_text())
    return out


def _load_downstream_and_closed_loop() -> Dict[str, Any]:
    res: Dict[str, Any] = {"bc_5pct": {}, "closed_loop": {}}
    # Reference E37-0x & E38-B closed-loop numbers from E38 REPORT.md (strictly same protocol!)
    res["references"] = {
        "e37_0x": {"bc_mse10": 0.03049, "bc_grip": 94.17, "default": 20.20, "shifted": 18.40, "def_shf": 19.30, "cf": 0.50, "no_demo": 4.00},
        "e38_b": {"bc_mse10": 0.03059, "bc_grip": 94.15, "default": 25.00, "shifted": 22.80, "def_shf": 23.90, "cf": 0.50, "no_demo": 1.00},
    }
    for v in ("e40_base", "e40_a", "e40_b", "e40_c"):
        mp = E40_POLICIES_DIR / "combination" / "5pct" / v / "seed_42" / "metrics.json"
        if mp.is_file():
            m = json.loads(mp.read_text())
            bv = m.get("best_val", {})
            dd_cross = bv.get("ddim", {}).get("cross", {})
            res["bc_5pct"][v] = {
                "best_step": int(m.get("best_step", -1)),
                "best_val_mse10": round(float(dd_cross.get("action10_mse", m.get("best_val_cross_ddim_mse10", float("nan")))), 5),
                "action7_mae": round(float(dd_cross.get("action7_mae", float("nan"))), 5),
                "grip_acc_pct": round(100.0 * float(dd_cross.get("grip_sign_acc", 0.0)), 2),
                "align_cos_sim": round(float(bv.get("losses", {}).get("align_cos_sim", float("nan"))), 4),
                "wrong_demo_ratio": round(float(bv.get("wrong_demo_ratio", float("nan"))), 3),
                "no_demo_ratio": round(float(bv.get("no_demo_ratio", float("nan"))), 3),
            }
        cl_dir = E40_CLOSED_LOOP_DIR / f"combination_{v}"
        if cl_dir.is_dir():
            cl_v: Dict[str, Any] = {}
            for proto in ("default", "shifted", "counterfactual", "no_demo"):
                sp = cl_dir / proto / "test_summary.json"
                if sp.is_file():
                    s = json.loads(sp.read_text())
                    cl_v[proto] = {
                        "trials": int(s["trials"]),
                        "successes": int(s["successes"]),
                        "sr_pct": round(100.0 * float(s["success_rate"]), 2),
                        "fails": s.get("failure_types", {}),
                    }
            if "default" in cl_v and "shifted" in cl_v:
                tot_s = cl_v["default"]["successes"] + cl_v["shifted"]["successes"]
                tot_n = cl_v["default"]["trials"] + cl_v["shifted"]["trials"]
                cl_v["def_shf_pct"] = round(100.0 * tot_s / max(tot_n, 1), 2)
            if cl_v:
                res["closed_loop"][v] = cl_v
    return res


def make_fig1_training_and_rounds(
    train_m: Dict[str, Dict[str, Any]],
    r1_eval: Dict[str, Dict[str, Any]],
    r2_eval: Dict[str, Dict[str, Any]],
    r3_eval: Dict[str, Dict[str, Any]],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))

    # Panel A: 24K DROID Zero-Wrist Δcos & TimeMatch 2AFC Curves
    ax = axes[0, 0]
    for v, lbl in (("e40_base", "Baseline"), ("e40_a", "E40-A (+CVC)"), ("e40_b", "E40-B (+CVC+CVR)"), ("e40_c", "E40-C (+CVR)")):
        if v not in train_m:
            continue
        hist = train_m[v]["history"]
        steps = [h["step"] / 1000.0 for h in hist]
        dcos = [h["val"]["droid_zero_wrist"]["delta_cos"] for h in hist]
        ax.plot(steps, dcos, label=lbl, color=MODEL_COLORS[v], lw=2.0, marker="o", ms=3)
    ax.axhline(0.0370, color=MODEL_COLORS["raw_clip"], ls="--", lw=1.3, label="Raw CLIP (+0.037)")
    ax.axhline(0.0312, color=MODEL_COLORS["e38_b"], ls=":", lw=1.3, label="E38-B (+0.031)")
    ax.set_title("(a) Held-Out DROID Zero-Wrist Δz Cosine (4K → 24K)")
    ax.set_xlabel("Training Step (K)")
    ax.set_ylabel("cos(Δz_L, Δz_R)")
    ax.legend(loc="center right", frameon=True)

    # Panel B: 24K DROID Zero-Wrist Within-Ep TimeMatch 2AFC & L↔R R@1
    ax = axes[0, 1]
    for v, lbl in (("e40_base", "Baseline"), ("e40_a", "E40-A"), ("e40_b", "E40-B"), ("e40_c", "E40-C")):
        if v not in train_m:
            continue
        hist = train_m[v]["history"]
        steps = [h["step"] / 1000.0 for h in hist]
        t2afc = [h["val"]["droid_zero_wrist"]["temp_2afc_pct"] for h in hist]
        ax.plot(steps, t2afc, label=lbl, color=MODEL_COLORS[v], lw=2.0, marker="s", ms=3)
    ax.axhline(53.1, color=MODEL_COLORS["raw_clip"], ls="--", lw=1.3, label="Raw CLIP (53.1%)")
    ax.axhline(50.0, color="#333333", ls=":", lw=1.0, label="Chance (50.0%)")
    ax.set_title("(b) Same-Episode Correct vs Mismatched Time 2AFC")
    ax.set_xlabel("Training Step (K)")
    ax.set_ylabel("Within-Episode 2AFC Accuracy (%)")
    ax.legend(loc="lower right", frameon=True)

    # Panel C: 24K Cross-View Reuse R² & Effective Rank Evolution
    ax = axes[1, 0]
    for v, lbl in (("e40_b", "E40-B CVR True R²"), ("e40_c", "E40-C CVR True R²")):
        if v not in train_m:
            continue
        hist = train_m[v]["history"]
        steps = [h["step"] / 1000.0 for h in hist]
        r2t = [h["val"]["cvr_val"]["r2_true"] for h in hist]
        r2n = [h["val"]["cvr_val"]["r2_null"] for h in hist]
        r2ts = [h["val"]["cvr_val"]["r2_timeshuf"] for h in hist]
        ax.plot(steps, r2t, label=lbl, color=MODEL_COLORS[v], lw=2.2)
        ax.plot(steps, r2ts, label=f"{lbl[:5]} Time-Shuf", color=MODEL_COLORS[v], ls="--", lw=1.3, alpha=0.8)
        if v == "e40_b":
            ax.plot(steps, r2n, label="Null Donor Baseline", color="#555555", ls=":", lw=1.5)
    ax.set_title("(c) Cross-View Reuse Validation R² (True vs Time-Shuf vs Null)")
    ax.set_xlabel("Training Step (K)")
    ax.set_ylabel("Visual Residual Prediction R²")
    ax.legend(loc="lower right", frameon=True)

    # Panel D: Short-Run 8K Iterative Diagnostic Trajectory (Round 1 -> Round 2 -> Round 3)
    ax = axes[1, 1]
    rounds = [("R1: Cross-Ep NCE", r1_eval), ("R2: Zero-Repulsion", r2_eval), ("R3: Uniformity+Anchor", r3_eval)]
    x = np.arange(len(rounds))
    w = 0.25
    for idx_m, (mk, lbl) in enumerate((("e40_base", "Baseline"), ("e40_b", "E40-B"), ("e40_c", "E40-C"))):
        ch_vals = [
            ev[mk]["libero_rlbench"]["raw"]["chain_val_v100"]["geom_ret"]["xsc_mAP"]
            if mk in ev else np.nan
            for _, ev in rounds
        ]
        bars = ax.bar(x + (idx_m - 1) * w, ch_vals, width=w, label=lbl, color=MODEL_COLORS[mk], alpha=0.9)
        for b, val in zip(bars, ch_vals):
            if np.isfinite(val):
                ax.text(b.get_x() + b.get_width() / 2, val + 0.18, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rounds])
    ax.set_ylim(9.0, 17.2)
    ax.set_ylabel("LIBERO Chain Cross-Scene mAP (%)")
    ax.set_title("(d) 8K Diagnostic Iteration: Fixing Cross-Scene Transfer")
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(E40_FIGURES_DIR / "fig1_training_dynamics_and_diag_iteration.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_droid_and_cvr(full_eval: Dict[str, Dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
    mkeys = [m for m in MODEL_ORDER if m in full_eval]
    x = np.arange(len(mkeys))
    labels = [MODEL_LABELS[m] for m in mkeys]
    colors = [MODEL_COLORS[m] for m in mkeys]

    # Panel A: DROID Zero-Wrist L↔R R@1 & Δ-R@1
    ax = axes[0]
    w = 0.36
    lr_r1 = [full_eval[m]["droid_cross_view"]["modes"]["masked_wrist"]["lr_retrieval_1000"]["lr_retrieval_r1_pct"] for m in mkeys]
    dr_r1 = [full_eval[m]["droid_cross_view"]["modes"]["masked_wrist"]["delta_gap16"]["delta_ret_r1_pct"]["mean"] for m in mkeys]
    b1 = ax.bar(x - w / 2, lr_r1, width=w, label="State L↔R R@1 (%)", color=colors, alpha=0.92)
    b2 = ax.bar(x + w / 2, dr_r1, width=w, label="Delta Δz R@1 (%)", color=colors, alpha=0.45, hatch="//", edgecolor="#222222")
    for b, v in zip(b1, lr_r1):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    for b, v in zip(b2, dr_r1):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 72)
    ax.set_ylabel("Retrieval R@1 on N=1,000 (%)")
    ax.set_title("(a) DROID Strict Zero-Wrist L↔R & Δz Retrieval")
    ax.legend(loc="upper left")

    # Panel B: Same-Episode Correct-Time vs Mismatched-Time (High vs Low Motion Margin + 2AFC)
    ax = axes[1]
    tm_r1 = [full_eval[m]["droid_cross_view"]["modes"]["masked_wrist"]["within_ep_time_match"]["time_match_r1_pct"]["mean"] for m in mkeys]
    tm_hi = [full_eval[m]["droid_cross_view"]["modes"]["masked_wrist"]["within_ep_time_match"]["high_motion_r1_pct"] for m in mkeys]
    tm_lo = [full_eval[m]["droid_cross_view"]["modes"]["masked_wrist"]["within_ep_time_match"]["low_motion_r1_pct"] for m in mkeys]
    ax.bar(x - w / 2, tm_hi, width=w, label="High-Motion Eps R@1", color=colors, alpha=0.95)
    ax.bar(x + w / 2, tm_lo, width=w, label="Low-Motion Eps R@1", color=colors, alpha=0.45, edgecolor="#222222")
    ax.axhline(16.67, color="#333333", ls="--", lw=1.1, label="Chance (16.7%)")
    for xi, v in zip(x, tm_r1):
        ax.text(xi, max(tm_hi[xi], tm_lo[xi]) + 1.2, f"All:{v:.1f}%", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 66)
    ax.set_ylabel("Same-Episode 1-of-6 Time-Match R@1 (%)")
    ax.set_title("(b) Motion vs Background: Same-Ep Time-Match")
    ax.legend(loc="upper left")

    # Panel C: Cross-View Reuse Donor Ablation (Frozen Probe + Native)
    ax = axes[2]
    donor_keys = ("true_donor", "timeshuf_same_ep_donor", "null_donor", "random_donor")
    donor_lbls = ("True Donor", "Time-Shuf (Same Ep)", "Null Donor", "Random Donor")
    donor_cols = ("#d62728", "#ff7f0e", "#7f7f7f", "#9467bd")
    sub_models = ["raw_clip", "e38_b", "e40_base", "e40_a", "e40_b", "e40_c"]
    sub_models = [m for m in sub_models if m in full_eval]
    xs = np.arange(len(sub_models))
    wb = 0.19
    for di, (dk, dl, dc) in enumerate(zip(donor_keys, donor_lbls, donor_cols)):
        vals = [full_eval[m]["cvr_donor_eval"]["frozen_probe"][dk]["r2_mean"] for m in sub_models]
        ax.bar(xs + (di - 1.5) * wb, vals, width=wb, label=dl, color=dc, alpha=0.88)
    ax.axhline(0.0, color="#222222", lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([MODEL_LABELS[m] for m in sub_models], fontsize=7.5)
    ax.set_ylabel("Standardized Frozen CVR Probe R²")
    ax.set_title("(c) Cross-View Reuse: True vs Control Donors")
    ax.legend(loc="lower left", fontsize=7.2)

    fig.tight_layout()
    fig.savefig(E40_FIGURES_DIR / "fig2_droid_alignment_timematch_cvr.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_transfer_and_geometry(full_eval: Dict[str, Dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
    mkeys = [m for m in MODEL_ORDER if m in full_eval]
    x = np.arange(len(mkeys))
    labels = [MODEL_LABELS[m] for m in mkeys]
    colors = [MODEL_COLORS[m] for m in mkeys]

    # Panel A: LIBERO Chain xSc mAP & xObj mAP & RLBench xTask mAP
    ax = axes[0]
    w = 0.26
    ch_xsc = [full_eval[m]["libero_rlbench"]["raw"]["chain_val_v100"]["geom_ret"]["xsc_mAP"] for m in mkeys]
    ch_xob = [full_eval[m]["libero_rlbench"]["raw"]["chain_val_v100"]["geom_ret"]["xobj_mAP"] for m in mkeys]
    rl_map = [full_eval[m]["libero_rlbench"]["raw"]["rlbench_eval"]["geom_ret"]["xgroup_stage_mAP"] for m in mkeys]
    ax.bar(x - w, ch_xsc, width=w, label="Chain xScene mAP", color="#1f77b4", alpha=0.9)
    ax.bar(x, ch_xob, width=w, label="Chain xObject mAP", color="#ff7f0e", alpha=0.9)
    ax.bar(x + w, rl_map, width=w, label="RLBench xTask mAP", color="#2ca02c", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 45.5)
    ax.set_ylabel("Retrieval mAP (%)")
    ax.set_title("(a) Cross-Scene / Cross-Object / Cross-Task Retrieval")
    ax.legend(loc="upper right", fontsize=7.5, ncol=1, frameon=True)

    # Panel B: Combo Interaction (Obj R²) & Phase (Stage F1) + RLBench Phase (Stage F1)
    ax = axes[1]
    co_obj = [100.0 * full_eval[m]["libero_rlbench"]["raw"]["combination_test"]["probes"]["obj_r2"] for m in mkeys]
    co_stg = [full_eval[m]["libero_rlbench"]["raw"]["combination_test"]["probes"]["stage_f1_pct"] for m in mkeys]
    rl_stg = [full_eval[m]["libero_rlbench"]["raw"]["rlbench_eval"]["probes"]["stage_f1_pct"] for m in mkeys]
    ax.bar(x - w, co_obj, width=w, label="Combo 3D Obj R² (×100)", color="#9467bd", alpha=0.9)
    ax.bar(x, co_stg, width=w, label="Combo Phase F1 (%)", color="#d62728", alpha=0.9)
    ax.bar(x + w, rl_stg, width=w, label="RLBench Phase F1 (%)", color="#17becf", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(45, 86)
    ax.set_ylabel("Probe Score")
    ax.set_title("(b) Interaction (Obj R²) & Phase (Stage F1) Probes")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)

    # Panel C: Geometry Map (Pooled eRank vs Pooled Anisotropy, + DROID zero-wrist markers)
    ax = axes[2]
    for m in mkeys:
        p3 = full_eval[m]["libero_rlbench"]["raw"]["pooled_3ds"]
        dr = full_eval[m]["droid_cross_view"]["modes"]["masked_wrist"]["geom"]
        ax.scatter(p3["pooled_aniso"], p3["pooled_erank"], s=110, color=MODEL_COLORS[m], edgecolors="black", lw=0.8, label=MODEL_LABELS[m].replace("\n", " "), zorder=4)
        ax.scatter(dr["anisotropy_raw"], dr["effective_rank"], s=55, marker="^", color=MODEL_COLORS[m], alpha=0.65, zorder=3)
    ax.set_xlabel("Anisotropy (Mean Pairwise Cos ↓)")
    ax.set_ylabel("Effective Rank (eRank ↑)")
    ax.set_title("(c) Collapse Audit: Pooled (●) & DROID Zero-Wrist (▲)")
    ax.legend(loc="upper right", fontsize=7.0, ncol=2)

    fig.tight_layout()
    fig.savefig(E40_FIGURES_DIR / "fig3_transfer_probes_and_geometry.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_analogy_and_closed_loop(full_eval: Dict[str, Dict[str, Any]], ds_cl: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    mkeys = [m for m in MODEL_ORDER if m in full_eval]
    x = np.arange(len(mkeys))
    labels = [MODEL_LABELS[m] for m in mkeys]

    # Panel A: E39 Analogy Benchmark Same-Ep R@1 across Chain, Combo, RLBench
    ax = axes[0]
    w = 0.26
    ch_an = [full_eval[m]["e39_analogy"]["datasets"]["chain"]["consec_16f"]["raw"]["pools"]["same_episode"]["methods"]["analogy_add"]["r1_pct"]["mean"] for m in mkeys]
    co_an = [full_eval[m]["e39_analogy"]["datasets"]["combo"]["consec_16f"]["raw"]["pools"]["same_episode"]["methods"]["analogy_add"]["r1_pct"]["mean"] for m in mkeys]
    rl_an = [full_eval[m]["e39_analogy"]["datasets"]["rlbench"]["consec_16f"]["raw"]["pools"]["same_episode"]["methods"]["analogy_add"]["r1_pct"]["mean"] for m in mkeys]
    ax.bar(x - w, ch_an, width=w, label="LIBERO Chain", color="#1f77b4", alpha=0.9)
    ax.bar(x, co_an, width=w, label="LIBERO Combo", color="#ff7f0e", alpha=0.9)
    ax.bar(x + w, rl_an, width=w, label="RLBench-18", color="#2ca02c", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(25, 88)
    ax.set_ylabel("E39 Analogy Same-Ep R@1 (%)")
    ax.set_title("(a) E39 Behavior Analogy Benchmark (24K)")
    ax.legend(loc="upper right")

    # Panel B: Combination Unseen-10 Closed-Loop SR (Default, Shifted, Def+Shf)
    ax = axes[1]
    cl_entries = [
        ("E37-0x\n(Ref)", ds_cl["references"]["e37_0x"]["default"], ds_cl["references"]["e37_0x"]["shifted"], ds_cl["references"]["e37_0x"]["def_shf"], MODEL_COLORS["e37_0x"]),
        ("E38-B\n(Ref)", ds_cl["references"]["e38_b"]["default"], ds_cl["references"]["e38_b"]["shifted"], ds_cl["references"]["e38_b"]["def_shf"], MODEL_COLORS["e38_b"]),
    ]
    for v in ("e40_base", "e40_a", "e40_b", "e40_c"):
        if v in ds_cl["closed_loop"] and "def_shf_pct" in ds_cl["closed_loop"][v]:
            cv = ds_cl["closed_loop"][v]
            cl_entries.append((MODEL_LABELS[v], cv["default"]["sr_pct"], cv["shifted"]["sr_pct"], cv["def_shf_pct"], MODEL_COLORS[v]))

    xc = np.arange(len(cl_entries))
    wb = 0.25
    b_def = ax.bar(xc - wb, [e[1] for e in cl_entries], width=wb, label="Default (500)", color="#4c72b0", alpha=0.9)
    b_shf = ax.bar(xc, [e[2] for e in cl_entries], width=wb, label="Shifted (500)", color="#dd8452", alpha=0.9)
    b_avg = ax.bar(xc + wb, [e[3] for e in cl_entries], width=wb, label="Def+Shf (1,000)", color="#c44e52", alpha=0.95)
    for b, e in zip(b_avg, cl_entries):
        ax.text(b.get_x() + b.get_width() / 2, e[3] + 0.4, f"{e[3]:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([e[0] for e in cl_entries], fontsize=8.0)
    ax.set_ylim(0, 30)
    ax.set_ylabel("Closed-Loop Success Rate (%)")
    ax.set_title("(b) Combination Unseen-10 Closed-Loop SR (5% Frozen BC)")
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(E40_FIGURES_DIR / "fig4_analogy_and_closed_loop.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    r1_eval = _load_eval_set(E40_OUTPUT_DIR / "eval" / "diag_8k_v1_nce", "step_8000_ema")
    r2_eval = _load_eval_set(E40_OUTPUT_DIR / "eval" / "diag_8k_v2_nocontrast", "step_8000_ema")
    r3_eval = _load_eval_set(E40_DIAG_EVAL_DIR, "step_8000_ema")
    full_eval = _load_eval_set(E40_FULL_EVAL_DIR, "last_ema")
    train_m = _load_training_metrics()
    ds_cl = _load_downstream_and_closed_loop()

    make_fig1_training_and_rounds(train_m, r1_eval, r2_eval, r3_eval)
    make_fig2_droid_and_cvr(full_eval)
    make_fig3_transfer_and_geometry(full_eval)
    make_fig4_analogy_and_closed_loop(full_eval, ds_cl)

    summary = {
        "experiment": "e40_cross_view_behavior_reuse",
        "diag_8k_rounds": {
            "round1_cross_ep_nce": list(r1_eval.keys()),
            "round2_zero_repulsion": list(r2_eval.keys()),
            "round3_balanced_v3": list(r3_eval.keys()),
        },
        "full_24k_models": list(full_eval.keys()),
        "downstream_and_closed_loop": ds_cl,
    }
    atomic_write_json(summary, E40_OUTPUT_DIR / "e40_summary.json")
    print(f"[E40 Analysis DONE] Generated 4 figures in {E40_FIGURES_DIR} and e40_summary.json", flush=True)


if __name__ == "__main__":
    main()
