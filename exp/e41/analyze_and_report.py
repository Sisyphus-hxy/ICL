#!/usr/bin/env python3
"""E41 Statistical Aggregation, Paired McNemar/Bootstrap Tests & Publication Figures."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e41 import (
    E41_AUDIT_DIR,
    E41_CLOSED_LOOP_DIR,
    E41_ENCODERS_DIR,
    E41_EVAL_DIR,
    E41_FIGURES_DIR,
    E41_OUTPUT_DIR,
    E41_POLICIES_DIR,
    VARIANT_ORDER,
    VARIANT_SPECS,
    ensure_dirs,
)

SHORT_LABELS = {
    "no_reuse": "No-Reuse\n(Base LAM)",
    "global_router": "Global-Router\n(3DS E38-B)",
    "group_random": "Group-Random",
    "group_router": "Group-Router\n(Core)",
    "group_cos": "Group-Cos\n(Top-K)",
}
COLORS = {
    "no_reuse": "#7f7f7f",
    "global_router": "#1f77b4",
    "group_random": "#ff7f0e",
    "group_router": "#d62728",
    "group_cos": "#2ca02c",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.is_file() else None


def _exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n * 2
    p_tail = 0.0
    log_half = -n * math.log(2.0)
    for i in range(k + 1):
        p_tail += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half)
    return float(min(1.0, 2.0 * p_tail))


def _load_rollout_outcomes(eval_root: Path, proto: str) -> Dict[Tuple[str, int], int]:
    csv_p = eval_root / proto / "rollout_results.csv"
    if not csv_p.is_file():
        return {}
    out: Dict[Tuple[str, int], int] = {}
    with open(csv_p, "r", newline="") as f:
        for row in csv.DictReader(f):
            out[(row["task"], int(row["layout"]))] = 1 if str(row["success"]).lower() in ("true", "1") else 0
    return out


def _paired_comparison(
    eval_a: Path, eval_b: Path, protos: Tuple[str, ...], seed: int = 4142
) -> Dict[str, Any]:
    """Compare A minus B on paired `(task, layout)` trials across `protos`."""
    va: List[int] = []
    vb: List[int] = []
    for pr in protos:
        oa = _load_rollout_outcomes(eval_a, pr)
        ob = _load_rollout_outcomes(eval_b, pr)
        keys = sorted(set(oa.keys()) & set(ob.keys()))
        for k in keys:
            va.append(oa[k])
            vb.append(ob[k])
    arr_a = np.asarray(va, dtype=np.int64)
    arr_b = np.asarray(vb, dtype=np.int64)
    n = len(arr_a)
    if n == 0:
        return {"n": 0}
    wins = int(((arr_a == 1) & (arr_b == 0)).sum())
    losses = int(((arr_a == 0) & (arr_b == 1)).sum())
    ties = n - wins - losses
    diff = float((arr_a.mean() - arr_b.mean()) * 100.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(2000, n))
    boot = (arr_a[idx].mean(axis=1) - arr_b[idx].mean(axis=1)) * 100.0
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n": n,
        "sr_a_pct": round(100.0 * float(arr_a.mean()), 2),
        "sr_b_pct": round(100.0 * float(arr_b.mean()), 2),
        "delta_pp": round(diff, 2),
        "ci95_pp": [round(float(ci_lo), 2), round(float(ci_hi), 2)],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mcnemar_p": float(_exact_mcnemar_p(wins, losses)),
    }


def aggregate_all() -> Dict[str, Any]:
    ensure_dirs()
    audit = _load_json(E41_AUDIT_DIR / "task_grouping_audit.json")

    eval_8k: Dict[str, Any] = {}
    eval_24k: Dict[str, Any] = {}
    bc_combo: Dict[str, Any] = {}
    bc_rlb: Dict[str, Any] = {}
    cl_combo: Dict[str, Any] = {}
    train_hist: Dict[str, Any] = {}

    for v in VARIANT_ORDER:
        eval_8k[v] = {
            "reuse": _load_json(E41_EVAL_DIR / f"reuse_audit_{v}_step_8000_ema.json"),
            "repr": _load_json(E41_EVAL_DIR / f"repr_eval_{v}_step_8000_ema.json"),
        }
        eval_24k[v] = {
            "reuse": _load_json(E41_EVAL_DIR / f"reuse_audit_{v}_last_ema.json"),
            "repr": _load_json(E41_EVAL_DIR / f"repr_eval_{v}_last_ema.json"),
        }
        m_tr = _load_json(E41_ENCODERS_DIR / v / "seed_42" / "metrics.json")
        if m_tr is not None:
            train_hist[v] = m_tr["history"]

        c_m = _load_json(E41_POLICIES_DIR / "combination" / "5pct" / v / "seed_42" / "metrics.json")
        if c_m is not None:
            bc_combo[v] = {
                "best_step": c_m["best_step"],
                "best_val_mse10": round(float(c_m["best_val_cross_mse10"]), 5),
                "grip_acc_pct": round(100.0 * float(c_m["best_val"]["ddim"]["cross"]["grip_sign_acc"]), 2),
                "wrong_demo_ratio": round(float(c_m["best_val"]["wrong_demo_ratio"]), 3),
                "no_demo_ratio": round(float(c_m["best_val"]["no_demo_ratio"]), 3),
            }

        r_m = _load_json(E41_POLICIES_DIR / "rlbench" / "5pct" / f"rlbench_bc_eval_{v}_s42.json")
        if r_m is not None and v in r_m:
            rv = r_m[v]
            bc_rlb[v] = {
                "best_step": rv["best_step"],
                "val_mse10": round(float(rv["val"]["ddim"]["cross"]["action10_mse"]), 5),
                "val_grip_pct": round(100.0 * float(rv["val"]["ddim"]["cross"]["grip_sign_acc"]), 2),
                "val_wrong_ratio": round(float(rv["val"]["wrong_demo_ratio"]), 3),
                "test_mse10": round(float(rv["test"]["ddim"]["cross"]["action10_mse"]), 5),
                "test_grip_pct": round(100.0 * float(rv["test"]["ddim"]["cross"]["grip_sign_acc"]), 2),
                "test_wrong_ratio": round(float(rv["test"]["wrong_demo_ratio"]), 3),
                "test_nodemo_ratio": round(float(rv["test"]["no_demo_ratio"]), 3),
            }

        cl_root = E41_CLOSED_LOOP_DIR / f"combination_{v}"
        cl_v: Dict[str, Any] = {}
        for pr in ("default", "shifted", "counterfactual", "no_demo"):
            s = _load_json(cl_root / pr / "test_summary.json")
            if s is not None:
                cl_v[pr] = s
        if "default" in cl_v and "shifted" in cl_v:
            n_d, s_d = cl_v["default"]["trials"], cl_v["default"]["successes"]
            n_s, s_s = cl_v["shifted"]["trials"], cl_v["shifted"]["successes"]
            cl_v["def_shf_pooled"] = {
                "trials": n_d + n_s,
                "successes": s_d + s_s,
                "success_rate": (s_d + s_s) / max(n_d + n_s, 1),
            }
        cl_combo[v] = cl_v

    # Historical E38-B (60K with DROID) reference
    e38_ref_root = REPO_EXP / "e38" / "outputs"
    e38_ref = {
        "edge_24k": _load_json(e38_ref_root / "edge_audit" / "edge_audit_e38_b_last_ema.json"),
        "repr_24k": _load_json(e38_ref_root / "repr_eval" / "repr_e38_b_last_ema.json"),
        "closed_loop": {
            pr: _load_json(e38_ref_root / "closed_loop" / "combination_e38_b" / pr / "test_summary.json")
            for pr in ("default", "shifted", "counterfactual", "no_demo")
        },
        "bc_combo_5pct_mse10": 0.03059,
        "bc_combo_5pct_grip_pct": 94.15,
        "bc_rlb_5pct_val_mse10": 0.01731,
        "bc_rlb_5pct_test_mse10": 0.02113,
    }

    # Paired statistical comparisons on LIBERO Combination Unseen-10 Closed-Loop
    pairs_to_test = [
        ("group_router", "global_router"),
        ("group_router", "group_random"),
        ("group_router", "no_reuse"),
        ("group_router", "group_cos"),
        ("global_router", "no_reuse"),
        ("global_router", "group_random"),
        ("group_random", "no_reuse"),
        ("group_cos", "no_reuse"),
    ]
    paired_stats: Dict[str, Any] = {}
    for a, b in pairs_to_test:
        key = f"{a}_vs_{b}"
        ea = E41_CLOSED_LOOP_DIR / f"combination_{a}"
        eb = E41_CLOSED_LOOP_DIR / f"combination_{b}"
        paired_stats[key] = {
            "default": _paired_comparison(ea, eb, ("default",)),
            "shifted": _paired_comparison(ea, eb, ("shifted",)),
            "def_shf_pooled": _paired_comparison(ea, eb, ("default", "shifted")),
        }

    summary = {
        "experiment": "e41_task_constrained_cross_demo_reuse",
        "variants": list(VARIANT_ORDER),
        "task_audit": audit,
        "eval_8k": eval_8k,
        "eval_24k": eval_24k,
        "bc_combo_5pct": bc_combo,
        "bc_rlbench_5pct": bc_rlb,
        "closed_loop_combo": cl_combo,
        "paired_closed_loop_stats": paired_stats,
        "historical_e38_b_ref": {
            "bc_combo_5pct_mse10": e38_ref["bc_combo_5pct_mse10"],
            "bc_combo_5pct_grip_pct": e38_ref["bc_combo_5pct_grip_pct"],
            "bc_rlb_5pct_val_mse10": e38_ref["bc_rlb_5pct_val_mse10"],
            "bc_rlb_5pct_test_mse10": e38_ref["bc_rlb_5pct_test_mse10"],
            "closed_loop_default_pct": round(100.0 * e38_ref["closed_loop"]["default"]["success_rate"], 2),
            "closed_loop_shifted_pct": round(100.0 * e38_ref["closed_loop"]["shifted"]["success_rate"], 2),
            "closed_loop_def_shf_pct": round(
                100.0
                * (e38_ref["closed_loop"]["default"]["successes"] + e38_ref["closed_loop"]["shifted"]["successes"])
                / (e38_ref["closed_loop"]["default"]["trials"] + e38_ref["closed_loop"]["shifted"]["trials"]),
                2,
            ),
            "closed_loop_cf_pct": round(100.0 * e38_ref["closed_loop"]["counterfactual"]["success_rate"], 2),
            "closed_loop_nodemo_pct": round(100.0 * e38_ref["closed_loop"]["no_demo"]["success_rate"], 2),
        },
    }
    atomic_write_json(summary, E41_OUTPUT_DIR / "e41_summary.json")
    return summary, train_hist


def make_figures(summary: Dict[str, Any], train_hist: Dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    vs = list(VARIANT_ORDER)
    x = np.arange(len(vs))

    # ---- Fig 1: Training Dynamics & Reuse Pair Quality (24K) ----
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax = axes[0, 0]
    for v in vs:
        if v in train_hist:
            st = [h["step"] / 1000.0 for h in train_hist[v]]
            er = [h["val"]["pooled_erank_raw"] for h in train_hist[v]]
            ax.plot(st, er, marker="o", ms=3, lw=2, color=COLORS[v], label=VARIANT_SPECS[v]["label"])
    ax.set_title("Pooled Effective Rank (4K -> 24K)")
    ax.set_xlabel("Training Step (K)")
    ax.set_ylabel("Effective Rank (eRank)")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for v in vs:
        if v in train_hist:
            st = [h["step"] / 1000.0 for h in train_hist[v]]
            an = [h["val"]["pooled_aniso_raw"] for h in train_hist[v]]
            ax.plot(st, an, marker="o", ms=3, lw=2, color=COLORS[v], label=VARIANT_SPECS[v]["label"])
    ax.set_title("Pooled Anisotropy (Lower = More Isotropic)")
    ax.set_xlabel("Training Step (K)")
    ax.set_ylabel("Anisotropy (mean cos)")
    ax.legend(fontsize=8)

    # Panel C: Within-Task vs Global Reuse Match Rate (24K)
    ax = axes[1, 0]
    w = 0.25
    wt_rtr = [summary["eval_24k"][v]["reuse"]["within_task_reuse"]["within_task_router"]["overall"]["topK_cur_match_pct"] for v in vs]
    wt_cos = [summary["eval_24k"][v]["reuse"]["within_task_reuse"]["within_task_cos"]["overall"]["topK_cur_match_pct"] for v in vs]
    glb_r8 = [summary["eval_24k"][v]["reuse"]["purity_all"]["Router_Top8"]["phys_cur_match_pct"] for v in vs]
    ax.bar(x - w, glb_r8, w, label="Global Router Top-8 CurM%", color="#4c72b0")
    ax.bar(x, wt_rtr, w, label="Within-Task Router Top-8 CurM%", color="#dd8452")
    ax.bar(x + w, wt_cos, w, label="Within-Task Cos Top-8 CurM%", color="#55a868")
    ax.axhline(20.9, ls="--", color="black", lw=1.2, label="Within-Task Random (20.9%)")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[v] for v in vs], fontsize=8)
    ax.set_ylabel("Current Motion Match Rate (%)")
    ax.set_title("24K Reuse Pair Behavior Match Rate (1,536 Held-Out Bank)")
    ax.legend(fontsize=8)

    # Panel D: Hub Gini & Static Hub % (Router Top-8, 24K)
    ax = axes[1, 1]
    reuse_vs = ["global_router", "group_router", "group_cos", "group_random"]
    xr = np.arange(len(reuse_vs))
    cov_vals = [summary["eval_24k"][v]["reuse"]["hubs_and_coverage"]["Router_Top8"]["donor_coverage_pct"] for v in reuse_vs]
    st_vals = [summary["eval_24k"][v]["reuse"]["hubs_and_coverage"]["Router_Top8"]["hub_static_pct"] for v in reuse_vs]
    gini_vals = [100.0 * summary["eval_24k"][v]["reuse"]["hubs_and_coverage"]["Router_Top8"]["gini"] for v in reuse_vs]
    ax.bar(xr - 0.25, cov_vals, 0.25, label="Donor Coverage % ↑", color="#2ca02c")
    ax.bar(xr, gini_vals, 0.25, label="Hub Gini (x100) ↓", color="#1f77b4")
    ax.bar(xr + 0.25, st_vals, 0.25, label="Top-5% Static Hub % ↓", color="#d62728")
    ax.set_xticks(xr)
    ax.set_xticklabels([SHORT_LABELS[v] for v in reuse_vs], fontsize=8)
    ax.set_ylabel("Percentage / Score")
    ax.set_title("24K Donor Coverage & Hub Distribution (Global Router Top-8)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(E41_FIGURES_DIR / "fig1_dynamics_and_reuse_pairs.png", dpi=180)
    plt.close(fig)

    # ---- Fig 2: 24K Representation Probes & Cross-Scene Retrieval ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    ax = axes[0]
    w = 0.25
    ch_act = [summary["eval_24k"][v]["repr"]["chain_val_v100"]["probes"]["raw"]["act_r2"] for v in vs]
    ch_obj = [summary["eval_24k"][v]["repr"]["chain_val_v100"]["probes"]["raw"]["obj_r2"] for v in vs]
    ch_stg = [summary["eval_24k"][v]["repr"]["chain_val_v100"]["probes"]["raw"]["stage_f1_pct"] / 100.0 for v in vs]
    ax.bar(x - w, ch_act, w, label="Action R²")
    ax.bar(x, ch_obj, w, label="3D Obj Motion R²")
    ax.bar(x + w, ch_stg, w, label="Stage F1 / 100")
    ax.set_ylim(0.65, 0.90)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[v] for v in vs], fontsize=8)
    ax.set_title("LIBERO Chain val_v100 Probes (24K Raw)")
    ax.legend(fontsize=8)

    ax = axes[1]
    co_act = [summary["eval_24k"][v]["repr"]["combination_test"]["probes"]["raw"]["act_r2"] for v in vs]
    co_obj = [summary["eval_24k"][v]["repr"]["combination_test"]["probes"]["raw"]["obj_r2"] for v in vs]
    rl_vel = [summary["eval_24k"][v]["repr"]["rlbench_eval"]["probes"]["raw"]["act_r2"] for v in vs]
    rl_stg = [summary["eval_24k"][v]["repr"]["rlbench_eval"]["probes"]["raw"]["stage_f1_pct"] / 100.0 for v in vs]
    w4 = 0.20
    ax.bar(x - 1.5 * w4, co_act, w4, label="Combo Act R²")
    ax.bar(x - 0.5 * w4, co_obj, w4, label="Combo 3D Obj R²")
    ax.bar(x + 0.5 * w4, rl_vel, w4, label="RLBench Vel R²")
    ax.bar(x + 1.5 * w4, rl_stg, w4, label="RLBench Stg F1/100")
    ax.set_ylim(0.55, 0.90)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[v] for v in vs], fontsize=8)
    ax.set_title("Combo Unseen-10 & RLBench-18 Probes (24K Raw)")
    ax.legend(fontsize=8)

    ax = axes[2]
    ch_xsc_r = [summary["eval_24k"][v]["repr"]["chain_val_v100"]["geom_ret"]["raw"]["xsc_mAP"] for v in vs]
    ch_xsc_d = [summary["eval_24k"][v]["repr"]["chain_val_v100"]["geom_ret"]["dyn_only"]["xsc_mAP"] for v in vs]
    ax.bar(x - 0.18, ch_xsc_r, 0.36, label="Chain xSc mAP (raw)")
    ax.bar(x + 0.18, ch_xsc_d, 0.36, label="Chain xSc mAP (dyn)")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[v] for v in vs], fontsize=8)
    ax.set_ylabel("mAP (%)")
    ax.set_title("Cross-Scene / Cross-Layout Behavior Retrieval")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(E41_FIGURES_DIR / "fig2_repr_probes_and_retrieval_24k.png", dpi=180)
    plt.close(fig)

    # ---- Fig 3: Downstream 5% BC & Combination Unseen-10 Closed-Loop SR ----
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))
    ax = axes[0]
    cmse = [summary["bc_combo_5pct"][v]["best_val_mse10"] for v in vs]
    bars = ax.bar(x, cmse, color=[COLORS[v] for v in vs], width=0.58)
    ax.axhline(summary["historical_e38_b_ref"]["bc_combo_5pct_mse10"], ls="--", color="black", lw=1.2, label="E38-B 60K Ref (0.03059)")
    for b, val in zip(bars, cmse):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.00015, f"{val:.5f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0.025, 0.032)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[v] for v in vs], fontsize=8)
    ax.set_ylabel("Val Cross Action10 MSE ↓")
    ax.set_title("Combination 5% BC (369 eps, Frozen Enc)")
    ax.legend(fontsize=8)

    ax = axes[1]
    rv = [summary["bc_rlbench_5pct"][v]["val_mse10"] for v in vs]
    rt = [summary["bc_rlbench_5pct"][v]["test_mse10"] for v in vs]
    ax.bar(x - 0.18, rv, 0.36, label="RLBench Val (2048 DDIM)", color="#4c72b0")
    ax.bar(x + 0.18, rt, 0.36, label="RLBench Test (2048 DDIM)", color="#dd8452")
    ax.axhline(summary["historical_e38_b_ref"]["bc_rlb_5pct_test_mse10"], ls="--", color="black", lw=1.2, label="E38-B 60K Test Ref (0.02113)")
    ax.set_ylim(0.013, 0.023)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[v] for v in vs], fontsize=8)
    ax.set_ylabel("Cross Action10 MSE ↓")
    ax.set_title("RLBench-18 5% Offline BC (Val & Isolated Test)")
    ax.legend(fontsize=8)

    ax = axes[2]
    d_sr = [100.0 * summary["closed_loop_combo"][v]["default"]["success_rate"] for v in vs]
    s_sr = [100.0 * summary["closed_loop_combo"][v]["shifted"]["success_rate"] for v in vs]
    p_sr = [100.0 * summary["closed_loop_combo"][v]["def_shf_pooled"]["success_rate"] for v in vs]
    w3 = 0.25
    ax.bar(x - w3, d_sr, w3, label="Default (500)", color="#4c72b0")
    ax.bar(x, s_sr, w3, label="Shifted (500)", color="#55a868")
    bars_p = ax.bar(x + w3, p_sr, w3, label="Def+Shf Pooled (1,000)", color="#d62728")
    for b, val in zip(bars_p, p_sr):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.axhline(summary["historical_e38_b_ref"]["closed_loop_def_shf_pct"], ls="--", color="black", lw=1.2, label=f"E38-B 60K Ref ({summary['historical_e38_b_ref']['closed_loop_def_shf_pct']:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[v] for v in vs], fontsize=8)
    ax.set_ylabel("Closed-Loop Success Rate (%) ↑")
    ax.set_title("LIBERO Combination Unseen-10 Closed-Loop SR")
    ax.set_ylim(0, max(max(d_sr), max(s_sr), 36) + 6)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(E41_FIGURES_DIR / "fig3_downstream_bc_and_closed_loop.png", dpi=180)
    plt.close(fig)

    # ---- Fig 4: Per-Task SR (Group-Router vs Global-Router vs Group-Random vs No-Reuse) ----
    tasks = sorted(summary["closed_loop_combo"]["group_router"]["default"]["per_task"].keys())
    short_t = [t.replace("pick_up_the_black_bowl_", "").replace("_and_place_it_", "\n-> ") for t in tasks]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.0), gridspec_kw={"width_ratios": [1.7, 1.0]})

    ax = axes[0]
    y = np.arange(len(tasks))
    h = 0.20
    for idx_v, v in enumerate(("no_reuse", "group_random", "global_router", "group_router")):
        vals = [
            50.0 * (
                summary["closed_loop_combo"][v]["default"]["per_task"][t]["success_rate"]
                + summary["closed_loop_combo"][v]["shifted"]["per_task"][t]["success_rate"]
            )
            for t in tasks
        ]
        ax.barh(y + (idx_v - 1.5) * h, vals, h, label=VARIANT_SPECS[v]["label"], color=COLORS[v])
    ax.set_yticks(y)
    ax.set_yticklabels(short_t, fontsize=7.5)
    ax.set_xlabel("Pooled Default+Shifted Closed-Loop SR (%)")
    ax.set_title("Per-Task Unseen-10 SR (100 trials/task/arm)")
    ax.legend(fontsize=8)

    ax = axes[1]
    ft_keys = ["success", "grasped_wrong_place_or_drop", "never_grasped_approach_fail", "wrong_bowl_grasped"]
    ft_labels = ["Success", "Grasped -> Wrong Place/Drop", "Never Grasped / Approach", "Wrong Bowl"]
    ft_cols = ["#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
    bottom = np.zeros(len(vs))
    for fk, fl, fc in zip(ft_keys, ft_labels, ft_cols):
        pcts = []
        for v in vs:
            c_def = summary["closed_loop_combo"][v]["default"]["failure_types"].get(fk, 0)
            c_shf = summary["closed_loop_combo"][v]["shifted"]["failure_types"].get(fk, 0)
            pcts.append(100.0 * (c_def + c_shf) / 1000.0)
        ax.bar(x, pcts, bottom=bottom, label=fl, color=fc, width=0.58)
        bottom += np.array(pcts)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[v] for v in vs], fontsize=8)
    ax.set_ylabel("Share of 1,000 Pooled Trials (%)")
    ax.set_title("Closed-Loop Outcome & Failure Taxonomy")
    ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(E41_FIGURES_DIR / "fig4_per_task_and_failure_taxonomy.png", dpi=180)
    plt.close(fig)


def main() -> None:
    summary, train_hist = aggregate_all()
    make_figures(summary, train_hist)
    print("=== E41 CLOSED-LOOP SUMMARY (LIBERO Combination Unseen-10) ===")
    for v in VARIANT_ORDER:
        cl = summary["closed_loop_combo"][v]
        d = 100.0 * cl["default"]["success_rate"]
        s = 100.0 * cl["shifted"]["success_rate"]
        p = 100.0 * cl["def_shf_pooled"]["success_rate"]
        cf = 100.0 * cl["counterfactual"]["success_rate"]
        nd = 100.0 * cl["no_demo"]["success_rate"]
        print(f"  {v:15s}: Default={d:5.2f}% | Shifted={s:5.2f}% | Def+Shf={p:5.2f}% | CF={cf:4.2f}% | NoDemo={nd:4.2f}% | ComboBC={summary['bc_combo_5pct'][v]['best_val_mse10']:.5f} | RLB_Test={summary['bc_rlbench_5pct'][v]['test_mse10']:.5f}")
    print("\n=== PAIRED MCNEMAR & BOOTSTRAP (Def+Shf 1,000 Trials) ===")
    for k, st in summary["paired_closed_loop_stats"].items():
        p = st["def_shf_pooled"]
        print(f"  {k:34s}: delta={p['delta_pp']:+5.2f} pp CI={p['ci95_pp']} W/L={p['wins']}/{p['losses']} p={p['mcnemar_p']:.4g}")
    print(f"\nSaved summary -> {E41_OUTPUT_DIR / 'e41_summary.json'}")
    print(f"Saved figures -> {E41_FIGURES_DIR}")


if __name__ == "__main__":
    main()
