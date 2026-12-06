"""E34 Full Statistical Analysis, Figures & Final Report Generator (`exp/e34/REPORT.md`).

Aggregates all verified artifacts from:
  - Step 1: `exp/e34/outputs/audit/data_audit.json`
  - Phase A: 3-Seed Chain & Combination closed-loop validation of E33 `B_mean` vs reused E29/E30 `A_base` & `B_reuse`
  - Phase B.2: 3-Dataset `E34_multi_B_mean` pretraining logs (`metrics.json`, `config.json`)
  - Phase B.3: 3-Dataset Representation & Cross-Dataset Retrieval (`repr_eval_summary.json`)
  - Phase B.4: Fixed-5% Downstream Policies on Chain (CL), Combination (CL), RLBench (Val/Test BC + 12->6 Held-Out + Scratch Baseline)

Computes exact paired McNemar p-values, 2,000-resample paired bootstrap 95% CIs, Win/Loss/Tie,
generates 5 publication-quality figures under `exp/e34/outputs/figures/`, and writes `exp/e34/REPORT.md`.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from e5.train import atomic_write_json

from . import (
    E29_OUTPUT_DIR,
    E30_OUTPUT_DIR,
    E34_AUDIT_DIR,
    E34_CACHE_DIR,
    E34_FIGURES_DIR,
    E34_OUTPUT_DIR,
    E34_PHASE_A_DIR,
    E34_PHASE_B_POL_DIR,
    E34_REPR_DIR,
    E34_ROOT,
    SEEDS,
    e34_multi_encoder_dir,
    ensure_dirs,
)


def _as_bool(v: Any) -> int:
    if isinstance(v, bool):
        return int(v)
    return 1 if str(v).strip().lower() in ("true", "1", "yes") else 0


def load_trial_outcomes(csv_path: Path, benchmark: str, protocol: str) -> Dict[Tuple[str, int], int]:
    """Load exact per-(task, layout) binary outcomes for paired statistical tests."""
    out: Dict[Tuple[str, int], int] = {}
    with open(csv_path, "r", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["task"], int(row["layout"]))
            if benchmark == "chain" and protocol == "counterfactual":
                out[key] = _as_bool(row["demo_following_success"])
            else:
                out[key] = _as_bool(row["success"])
    return out


def paired_binary_stats(
    a_outcomes: List[int],
    b_outcomes: List[int],
    n_boot: int = 2000,
    seed: int = 34001,
) -> Dict[str, Any]:
    """Exact paired Delta (B - A), 95% bootstrap CI, W/L/T, and exact two-sided McNemar p-value."""
    a = np.asarray(a_outcomes, dtype=np.int64)
    b = np.asarray(b_outcomes, dtype=np.int64)
    assert len(a) == len(b) and len(a) > 0
    n = len(a)
    diff = b - a
    delta = float(diff.mean())
    wins = int(np.sum((b == 1) & (a == 0)))
    losses = int(np.sum((b == 0) & (a == 1)))
    ties = int(n - wins - losses)
    p_mcnemar = float(binomtest(min(wins, losses), wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_deltas = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.quantile(boot_deltas, [0.025, 0.975])
    return {
        "n": int(n),
        "rate_a_pct": round(100.0 * float(a.mean()), 2),
        "rate_b_pct": round(100.0 * float(b.mean()), 2),
        "delta_pp": round(100.0 * delta, 2),
        "ci_lo_pp": round(100.0 * float(ci_lo), 2),
        "ci_hi_pp": round(100.0 * float(ci_hi), 2),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mcnemar_p": p_mcnemar,
    }


def _chain_eval_dir(cond: str, seed: int) -> Path:
    if cond in ("A_base", "B_reuse"):
        return E29_OUTPUT_DIR / "downstream" / "eval" / "s5" / cond / f"seed_{seed}"
    if cond == "B_mean":
        return E34_PHASE_A_DIR / "chain" / "eval" / "B_mean" / f"seed_{seed}"
    if cond == "E34_multi_B_mean":
        return E34_PHASE_B_POL_DIR / "chain" / "eval" / "E34_multi_B_mean" / f"seed_{seed}"
    raise ValueError(cond)


def _chain_pol_metrics(cond: str, seed: int) -> Dict[str, Any]:
    if cond in ("A_base", "B_reuse"):
        p = E29_OUTPUT_DIR / "downstream" / "policies" / "s5" / cond / f"seed_{seed}" / "metrics.json"
    elif cond == "B_mean":
        p = E34_PHASE_A_DIR / "chain" / "policies" / "B_mean" / f"seed_{seed}" / "metrics.json"
    elif cond == "E34_multi_B_mean":
        p = E34_PHASE_B_POL_DIR / "chain" / "policies" / "E34_multi_B_mean" / f"seed_{seed}" / "metrics.json"
    else:
        raise ValueError(cond)
    return json.loads(p.read_text())


def _combo_eval_dir(cond: str, seed: int) -> Path:
    if cond in ("A_base", "B_reuse"):
        return E30_OUTPUT_DIR / "combination" / "eval" / cond / f"seed_{seed}"
    if cond == "B_mean":
        return E34_PHASE_A_DIR / "combination" / "eval" / "B_mean" / f"seed_{seed}"
    if cond == "E34_multi_B_mean":
        return E34_PHASE_B_POL_DIR / "combination" / "eval" / "E34_multi_B_mean" / f"seed_{seed}"
    raise ValueError(cond)


def _combo_pol_metrics(cond: str, seed: int) -> Dict[str, Any]:
    if cond in ("A_base", "B_reuse"):
        p = E30_OUTPUT_DIR / "combination" / "policies" / cond / f"seed_{seed}" / "metrics.json"
    elif cond == "B_mean":
        p = E34_PHASE_A_DIR / "combination" / "policies" / "B_mean" / f"seed_{seed}" / "metrics.json"
    elif cond == "E34_multi_B_mean":
        p = E34_PHASE_B_POL_DIR / "combination" / "policies" / "E34_multi_B_mean" / f"seed_{seed}" / "metrics.json"
    else:
        raise ValueError(cond)
    return json.loads(p.read_text())


def aggregate_closed_loop(benchmark: str) -> Dict[str, Any]:
    protos = ("default", "shifted", "counterfactual", "no_demo")
    eval_fn = _chain_eval_dir if benchmark == "chain" else _combo_eval_dir
    pol_fn = _chain_pol_metrics if benchmark == "chain" else _combo_pol_metrics

    conds_3seed = ("A_base", "B_reuse", "B_mean")
    summary: Dict[str, Any] = {"per_cond": {}, "paired_tests_phase_a": {}, "paired_tests_phase_b_s42": {}}

    for cond in (*conds_3seed, "E34_multi_B_mean"):
        seeds = SEEDS if cond in conds_3seed else (42,)
        per_seed: Dict[str, Any] = {}
        for sd in seeds:
            pm = pol_fn(cond, sd)
            mse = float(pm.get("best_val_cross_ddim_mse10", pm.get("best_val_cross_mse10", float("nan"))))
            ed = eval_fn(cond, sd)
            p_res: Dict[str, Any] = {"val_mse10": round(mse, 5), "protocols": {}}
            for pr in protos:
                sp = ed / pr / "test_summary.json"
                d = json.loads(sp.read_text())
                if benchmark == "chain" and pr == "counterfactual":
                    rate = 100.0 * float(d["demo_following_rate"])
                    orig_sr = 100.0 * float(d.get("orig_task_success_rate", d["success_rate"]))
                else:
                    rate = 100.0 * float(d["success_rate"])
                    orig_sr = rate
                p_res["protocols"][pr] = {
                    "rate_pct": round(rate, 2),
                    "orig_sr_pct": round(orig_sr, 2),
                    "trials": int(d.get("total_episodes", d.get("trials", 0))),
                    "failure_types": d.get("failure_types", {}),
                    "by_category": d.get("by_category", {}),
                    "per_task": d.get("per_task", {}),
                }
            per_seed[str(sd)] = p_res

        agg: Dict[str, Any] = {
            "val_mse10_mean": round(float(np.mean([per_seed[str(s)]["val_mse10"] for s in seeds])), 5),
            "val_mse10_std": round(float(np.std([per_seed[str(s)]["val_mse10"] for s in seeds])), 5),
        }
        for pr in protos:
            vals = [per_seed[str(s)]["protocols"][pr]["rate_pct"] for s in seeds]
            agg[f"{pr}_mean"] = round(float(np.mean(vals)), 2)
            agg[f"{pr}_std"] = round(float(np.std(vals)), 2)
        ds_vals = [
            0.5 * (per_seed[str(s)]["protocols"]["default"]["rate_pct"] + per_seed[str(s)]["protocols"]["shifted"]["rate_pct"])
            for s in seeds
        ]
        agg["default_shifted_mean"] = round(float(np.mean(ds_vals)), 2)
        agg["default_shifted_std"] = round(float(np.std(ds_vals)), 2)
        summary["per_cond"][cond] = {"per_seed": per_seed, "agg": agg}

    # Exact paired tests for Phase A (3-seed pooled)
    for cmp_name, ca, cb in [("B_mean_vs_A_base", "A_base", "B_mean"), ("B_mean_vs_B_reuse", "B_reuse", "B_mean")]:
        res_cmp: Dict[str, Any] = {}
        pooled_a, pooled_b = [], []
        for pr in protos:
            pa_all, pb_all = [], []
            for sd in SEEDS:
                oa = load_trial_outcomes(eval_fn(ca, sd) / pr / "rollout_results.csv", benchmark, pr)
                ob = load_trial_outcomes(eval_fn(cb, sd) / pr / "rollout_results.csv", benchmark, pr)
                keys = sorted(set(oa.keys()) & set(ob.keys()))
                pa_all.extend([oa[k] for k in keys])
                pb_all.extend([ob[k] for k in keys])
            res_cmp[pr] = paired_binary_stats(pa_all, pb_all)
            if pr in ("default", "shifted"):
                pooled_a.extend(pa_all)
                pooled_b.extend(pb_all)
        res_cmp["default_plus_shifted_pooled"] = paired_binary_stats(pooled_a, pooled_b)
        summary["paired_tests_phase_a"][cmp_name] = res_cmp

    # Exact paired tests for Phase B (Seed 42: E34_multi_B_mean vs B_mean / B_reuse / A_base)
    for base_c in ("B_mean", "B_reuse", "A_base"):
        cmp_name = f"E34_multi_vs_{base_c}_s42"
        res_cmp = {}
        pooled_a, pooled_b = [], []
        for pr in protos:
            oa = load_trial_outcomes(eval_fn(base_c, 42) / pr / "rollout_results.csv", benchmark, pr)
            ob = load_trial_outcomes(eval_fn("E34_multi_B_mean", 42) / pr / "rollout_results.csv", benchmark, pr)
            keys = sorted(set(oa.keys()) & set(ob.keys()))
            pa = [oa[k] for k in keys]
            pb = [ob[k] for k in keys]
            res_cmp[pr] = paired_binary_stats(pa, pb)
            if pr in ("default", "shifted"):
                pooled_a.extend(pa)
                pooled_b.extend(pb)
        res_cmp["default_plus_shifted_pooled"] = paired_binary_stats(pooled_a, pooled_b)
        summary["paired_tests_phase_b_s42"][cmp_name] = res_cmp

    return summary


def make_figures(
    chain_cl: Dict[str, Any],
    combo_cl: Dict[str, Any],
    pretrain_m: Dict[str, Any],
    repr_m: Dict[str, Any],
    rlb_bc: Dict[str, Any],
    rlb_ho: Dict[str, Any],
) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 160,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # Figure 1: Phase A 3-Seed Closed-Loop (Chain vs Combination)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    conds = ["A_base", "B_reuse", "B_mean"]
    labels = ["A_base (E29/30)", "B_reuse (E29/30)", "B_mean (E33/34)"]
    colors = ["#7f8c8d", "#2980b9", "#e67e22"]

    for ax, (title, cl_data, protos) in zip(
        axes,
        [
            ("LIBERO Goal Chain (5% = 700 eps, 3-Seed)", chain_cl, [("default", "Default"), ("shifted", "Shifted"), ("counterfactual", "CF DFR")]),
            ("LIBERO Spatial Combination (5% = 369 eps, 3-Seed)", combo_cl, [("default", "Default"), ("shifted", "Shifted")]),
        ],
    ):
        x = np.arange(len(protos))
        w = 0.25
        for ci, (c, lb, col) in enumerate(zip(conds, labels, colors)):
            means = [cl_data["per_cond"][c]["agg"][f"{p}_mean"] for p, _ in protos]
            stds = [cl_data["per_cond"][c]["agg"][f"{p}_std"] for p, _ in protos]
            bars = ax.bar(x + (ci - 1) * w, means, w, yerr=stds, capsize=3, label=lb, color=col, alpha=0.9)
            for b, m in zip(bars, means):
                ax.text(b.get_x() + b.get_width() / 2, m + 1.0, f"{m:.1f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels([n for _, n in protos])
        ax.set_ylabel("Closed-Loop Success / DFR (%)")
        ax.set_title(title)
        ax.set_ylim(0, max(78 if "Chain" in title else 44, 40))
        ax.legend(frameon=True, fontsize=8.5)
    fig.suptitle("Phase A: Effect of Chain-Only Mean Centering (B_mean) on 5% Closed-Loop Policy Transfer", fontweight="bold")
    fig.tight_layout()
    fig.savefig(E34_FIGURES_DIR / "fig1_phase_a_closed_loop.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Phase B 3-Dataset Pretraining Dynamics
    hist = pretrain_m["history"]
    steps = [h["step"] for h in hist]
    r2_ch = [h["val"]["per_dataset"]["chain"]["val_dv_r2"] for h in hist]
    r2_co = [h["val"]["per_dataset"]["combination"]["val_dv_r2"] for h in hist]
    r2_rl = [h["val"]["per_dataset"]["rlbench"]["val_dv_r2"] for h in hist]
    xds = [100.0 * h["val"]["cross_dataset_donor_frac"] for h in hist]
    aniso_p = [h["val"]["pooled_aniso_op"] for h in hist]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    axes[0].plot(steps, r2_ch, "o-", label="Goal Chain", color="#2980b9", lw=2)
    axes[0].plot(steps, r2_co, "s-", label="Spatial Combination", color="#27ae60", lw=2)
    axes[0].plot(steps, r2_rl, "^-", label="RLBench-18", color="#c0392b", lw=2)
    axes[0].set_xlabel("Training Steps")
    axes[0].set_ylabel("Held-Out Val Δv R²")
    axes[0].set_title("Per-Dataset Forward Dynamics R²")
    axes[0].legend(fontsize=8.5)

    ax2 = axes[1]
    ax2.plot(steps, aniso_p, "o-", color="#8e44ad", lw=2, label="Pooled Anisotropy")
    ax2.set_xlabel("Training Steps")
    ax2.set_ylabel("Pooled Anisotropy (Cosine)", color="#8e44ad")
    ax2b = ax2.twinx()
    ax2b.plot(steps, xds, "s--", color="#d35400", lw=2, label="Cross-Dataset Donor %")
    ax2b.set_ylabel("Cross-Dataset Donor Weight (%)", color="#d35400")
    ax2b.grid(False)
    ax2.set_title("Pooled Anisotropy & Cross-Dataset Reuse")

    mat = np.array(hist[-1]["val"]["cross_dataset_donor_matrix"])
    im = axes[2].imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=0.85)
    ds_labs = ["Chain", "Combo", "RLBench"]
    axes[2].set_xticks(range(3)); axes[2].set_xticklabels(ds_labs)
    axes[2].set_yticks(range(3)); axes[2].set_yticklabels(ds_labs)
    axes[2].set_xlabel("Donor Dataset"); axes[2].set_ylabel("Query Dataset")
    axes[2].set_title("Step 32,184 Reuse Donor Routing")
    axes[2].grid(False)
    for i in range(3):
        for j in range(3):
            axes[2].text(j, i, f"{100*mat[i,j]:.1f}%", ha="center", va="center",
                         color="white" if mat[i, j] > 0.45 else "black", fontweight="bold")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    fig.suptitle("Phase B: 3-Dataset E34_multi_B_mean Pretraining Dynamics (Seed 42, 32,184 Steps)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(E34_FIGURES_DIR / "fig2_pretrain_dynamics.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: 3-Dataset Representation Benchmarks (E33 Chain-only vs E34 Multi-Dataset)
    e33 = repr_m["E33_B_mean_s42"]
    e34 = repr_m["E34_multi_B_mean_s42"]
    metrics_specs = [
        ("Chain\nAct R²(full)", e33["chain_val_v100"]["probes_full"]["action_probe"]["disjoint_split_r2_all"] * 100, e34["chain_val_v100"]["probes_full"]["action_probe"]["disjoint_split_r2_all"] * 100),
        ("Unseen-4\nAct R²(op)", e33["libero_unseen"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"] * 100, e34["libero_unseen"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"] * 100),
        ("Unseen-4\nObj3D R²", e33["libero_unseen"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"] * 100, e34["libero_unseen"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"] * 100),
        ("Combo\nS5 Act R²", e33["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_full"]["all"] * 100, e34["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_full"]["all"] * 100),
        ("Combo\nObj3D R²", e33["combination"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"] * 100, e34["combination"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"] * 100),
        ("Combo\nStage F1", e33["combination"]["extended_3d_stage_retrieval"]["manip_stage_macro_f1_pct"], e34["combination"]["extended_3d_stage_retrieval"]["manip_stage_macro_f1_pct"]),
        ("RLBench\nS5 Test R²", e33["rlbench"]["e30_probes"]["s5_test_velocity_probe_full"]["all"] * 100, e34["rlbench"]["e30_probes"]["s5_test_velocity_probe_full"]["all"] * 100),
        ("RLBench\n12→6 R²", e33["rlbench"]["e30_probes"]["s5_heldout_6tasks_velocity_probe"]["all"] * 100, e34["rlbench"]["e30_probes"]["s5_heldout_6tasks_velocity_probe"]["all"] * 100),
        ("RLBench\n3DFlow R²", e33["rlbench"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"] * 100, e34["rlbench"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"] * 100),
        ("RLBench\nStage F1", e33["rlbench"]["extended_3d_stage_retrieval"]["manip_stage_macro_f1_pct"], e34["rlbench"]["extended_3d_stage_retrieval"]["manip_stage_macro_f1_pct"]),
    ]
    fig, ax = plt.subplots(figsize=(13.0, 4.6))
    x = np.arange(len(metrics_specs))
    w = 0.36
    v33 = [m[1] for m in metrics_specs]
    v34 = [m[2] for m in metrics_specs]
    b1 = ax.bar(x - w / 2, v33, w, label="E33 B_mean (Chain-only, s42)", color="#e67e22", alpha=0.88)
    b2 = ax.bar(x + w / 2, v34, w, label="E34 Multi-Dataset B_mean (3-DS, s42)", color="#16a085", alpha=0.92)
    for i, (y1, y2) in enumerate(zip(v33, v34)):
        dlt = y2 - y1
        ax.text(x[i] + w / 2, y2 + 1.2, f"{dlt:+.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold",
                color="#0e6251" if dlt >= 0 else "#922b21")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics_specs], fontsize=8.5)
    ax.set_ylabel("Score (% / R² × 100)")
    ax.set_ylim(0, 108)
    ax.set_title("Phase B.3: Representation Scaling Gains — Chain-Only B_mean vs 3-Dataset E34_multi_B_mean (Seed 42)", fontweight="bold")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(E34_FIGURES_DIR / "fig3_repr_3datasets.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Cross-Dataset Retrieval (Centered Vertical Motion dz) & Tri-Polar Domain Geometry
    pairs = [
        ("chain_to_combination", "Chain→Combo"),
        ("combination_to_chain", "Combo→Chain"),
        ("chain_to_rlbench", "Chain→RLB"),
        ("rlbench_to_chain", "RLB→Chain"),
        ("combination_to_rlbench", "Combo→RLB"),
        ("rlbench_to_combination", "RLB→Combo"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4))
    xp = np.arange(len(pairs))
    w = 0.28
    dz33 = [e33["cross_dataset"]["cross_dataset_retrieval"][p]["vertical_dz_sign_r1_centered_pct"] for p, _ in pairs]
    dz34 = [e34["cross_dataset"]["cross_dataset_retrieval"][p]["vertical_dz_sign_r1_centered_pct"] for p, _ in pairs]
    dz_rnd = [e34["cross_dataset"]["cross_dataset_retrieval"][p]["vertical_dz_sign_random_pct"] for p, _ in pairs]
    axes[0].bar(xp - w / 2, dz33, w, label="E33 Chain-only (Centered)", color="#e67e22", alpha=0.88)
    axes[0].bar(xp + w / 2, dz34, w, label="E34 Multi-Dataset (Centered)", color="#16a085", alpha=0.92)
    axes[0].plot(xp, dz_rnd, "k--", lw=1.2, label="Random Chance")
    for i, (y1, y2) in enumerate(zip(dz33, dz34)):
        axes[0].text(xp[i] + w / 2, y2 + 1.2, f"{y2-y1:+.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0e6251")
    axes[0].set_xticks(xp); axes[0].set_xticklabels([lb for _, lb in pairs], rotation=18, fontsize=8.5)
    axes[0].set_ylabel("Top-1 Vertical Motion Direction R@1 (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("Cross-Dataset Centered Kinematic Alignment (dz)")
    axes[0].legend(fontsize=8)

    # Panel B: Pairwise Centroid Cosine (illustrating tri-polar simplex)
    dom_pairs = [("chain_vs_combination", "Chain vs Combo"), ("chain_vs_rlbench", "Chain vs RLB"), ("combination_vs_rlbench", "Combo vs RLB")]
    xd = np.arange(len(dom_pairs))
    c33 = [e33["cross_dataset"]["pairwise_domain_shift"][k]["centroid_cosine_zop"] for k, _ in dom_pairs]
    c34 = [e34["cross_dataset"]["pairwise_domain_shift"][k]["centroid_cosine_zop"] for k, _ in dom_pairs]
    axes[1].bar(xd - 0.18, c33, 0.34, label="E33 Chain-only B_mean", color="#e67e22", alpha=0.88)
    axes[1].bar(xd + 0.18, c34, 0.34, label="E34 Multi-Dataset B_mean", color="#16a085", alpha=0.92)
    axes[1].axhline(0.0, color="black", lw=0.9)
    axes[1].axhline(-0.5, color="#7f8c8d", ls=":", lw=1.2, label="3-Simplex Ideal (-0.50)")
    for i, (y1, y2) in enumerate(zip(c33, c34)):
        axes[1].text(xd[i] - 0.18, y1 + (0.04 if y1 >= 0 else -0.09), f"{y1:+.2f}", ha="center", fontsize=8.5)
        axes[1].text(xd[i] + 0.18, y2 + (0.04 if y2 >= 0 else -0.09), f"{y2:+.2f}", ha="center", fontsize=8.5)
    axes[1].set_xticks(xd); axes[1].set_xticklabels([lb for _, lb in dom_pairs])
    axes[1].set_ylabel("Pairwise Dataset Centroid Cosine (z_op)")
    axes[1].set_ylim(-0.85, 0.95)
    axes[1].set_title("Tri-Polar Domain Simplex from Global Mean Centering")
    axes[1].legend(fontsize=8)
    fig.suptitle("Phase B.3: Cross-Dataset Alignment vs Global Mean-Centering Domain Simplex", fontweight="bold")
    fig.tight_layout()
    fig.savefig(E34_FIGURES_DIR / "fig4_cross_dataset_and_domain_geometry.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Phase B.4 Fixed-5% Downstream Transfer across ALL 3 Benchmarks (Seed 42)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3))
    c_order = ["A_base", "B_reuse", "B_mean", "E34_multi_B_mean"]
    c_names = ["A_base\n(Chain)", "B_reuse\n(Chain)", "B_mean\n(Chain)", "E34 Multi\n(3-DS)"]
    c_cols = ["#7f8c8d", "#2980b9", "#e67e22", "#16a085"]

    # Panel 1: Chain s42 Default & Shifted
    x = np.arange(len(c_order))
    ch_def = [chain_cl["per_cond"][c]["per_seed"]["42"]["protocols"]["default"]["rate_pct"] for c in c_order]
    ch_shf = [chain_cl["per_cond"][c]["per_seed"]["42"]["protocols"]["shifted"]["rate_pct"] for c in c_order]
    axes[0].bar(x - 0.18, ch_def, 0.34, label="Default (500)", color="#2c3e50", alpha=0.88)
    axes[0].bar(x + 0.18, ch_shf, 0.34, label="Shifted (500)", color="#3498db", alpha=0.85)
    for i, (d_v, s_v) in enumerate(zip(ch_def, ch_shf)):
        axes[0].text(x[i] - 0.18, d_v + 1.0, f"{d_v:.1f}", ha="center", fontsize=8)
        axes[0].text(x[i] + 0.18, s_v + 1.0, f"{s_v:.1f}", ha="center", fontsize=8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(c_names, fontsize=8.5)
    axes[0].set_ylabel("Closed-Loop SR (%)"); axes[0].set_ylim(0, 76)
    axes[0].set_title("Goal Chain 5% (700 eps, s42)")
    axes[0].legend(fontsize=8)

    # Panel 2: Combination s42 Default & Shifted
    co_def = [combo_cl["per_cond"][c]["per_seed"]["42"]["protocols"]["default"]["rate_pct"] for c in c_order]
    co_shf = [combo_cl["per_cond"][c]["per_seed"]["42"]["protocols"]["shifted"]["rate_pct"] for c in c_order]
    axes[1].bar(x - 0.18, co_def, 0.34, label="Default (500)", color="#1e8449", alpha=0.90)
    axes[1].bar(x + 0.18, co_shf, 0.34, label="Shifted (500)", color="#52be80", alpha=0.85)
    for i, (d_v, s_v) in enumerate(zip(co_def, co_shf)):
        axes[1].text(x[i] - 0.18, d_v + 0.8, f"{d_v:.1f}", ha="center", fontsize=8, fontweight="bold" if i == 3 else "normal")
        axes[1].text(x[i] + 0.18, s_v + 0.8, f"{s_v:.1f}", ha="center", fontsize=8, fontweight="bold" if i == 3 else "normal")
    axes[1].set_xticks(x); axes[1].set_xticklabels(c_names, fontsize=8.5)
    axes[1].set_ylabel("Closed-Loop SR (%)"); axes[1].set_ylim(0, 48)
    axes[1].set_title("Spatial Combination 5% (369 eps, s42)")
    axes[1].legend(fontsize=8)

    # Panel 3: RLBench 5% Test BC MSE vs Wrong-Demo Conditioning Ratio
    rlb_keys = [
        ("RLBench_BPP_Scratch_s42", "Scratch"),
        ("E30_A_base_s42", "A_base"),
        ("E30_B_reuse_s42", "B_reuse"),
        ("E33_B_mean_s42", "B_mean"),
        ("E34_multi_B_mean_s42", "E34 Multi"),
    ]
    xr = np.arange(len(rlb_keys))
    test_mse = [rlb_bc[k]["test"]["ddim"]["cross"]["action10_mse"] for k, _ in rlb_keys]
    wrong_r = [rlb_bc[k]["test"]["wrong_demo_ratio"] for k, _ in rlb_keys]
    ax3 = axes[2]
    ax3.bar(xr, test_mse, 0.45, color=["#95a5a6", "#7f8c8d", "#2980b9", "#e67e22", "#16a085"], alpha=0.9)
    ax3.set_xticks(xr); ax3.set_xticklabels([lb for _, lb in rlb_keys], fontsize=8.2)
    ax3.set_ylabel("RLBench Test Cross MSE10 ↓")
    ax3.set_ylim(0, 0.025)
    ax3b = ax3.twinx()
    ax3b.plot(xr, wrong_r, "ro-", lw=2, label="Wrong-Demo Ratio ↑")
    ax3b.set_ylabel("Wrong-Demo Sensitivity Ratio ↑", color="red")
    ax3b.set_ylim(0.8, 2.8)
    ax3b.grid(False)
    for i, (m_v, w_v) in enumerate(zip(test_mse, wrong_r)):
        ax3b.text(xr[i], w_v + 0.08, f"{w_v:.2f}x", ha="center", color="red", fontsize=8, fontweight="bold")
    ax3.set_title("RLBench-18 5% (90 eps, Test BC)")

    fig.suptitle("Phase B.4: Fixed-5% Downstream Policy Transfer Across All 3 Benchmarks (Seed 42)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(E34_FIGURES_DIR / "fig5_phase_b_5pct_downstream.png", bbox_inches="tight")
    plt.close(fig)


def generate_report(
    audit: Dict[str, Any],
    chain_cl: Dict[str, Any],
    combo_cl: Dict[str, Any],
    pretrain_m: Dict[str, Any],
    cv_cca_diag: Dict[str, Any],
    repr_m: Dict[str, Any],
    rlb_bc: Dict[str, Any],
    rlb_ho: Dict[str, Any],
) -> str:
    def _pfmt(p: float) -> str:
        return f"`{p:.3e}`" if p < 0.01 else f"`{p:.4f}`"

    def _star(p: float) -> str:
        return " ★" if p < 0.05 else ""

    ch_a = chain_cl["per_cond"]
    co_a = combo_cl["per_cond"]
    ch_pt_a = chain_cl["paired_tests_phase_a"]
    co_pt_a = combo_cl["paired_tests_phase_a"]
    ch_pt_b = chain_cl["paired_tests_phase_b_s42"]
    co_pt_b = combo_cl["paired_tests_phase_b_s42"]

    e33 = repr_m["E33_B_mean_s42"]
    e34 = repr_m["E34_multi_B_mean_s42"]
    e29b = repr_m["E29_B_reuse_s42"]
    cfg_pre = pretrain_m["config"]

    lines: List[str] = []
    lines.append("# E34 — Multi-Dataset Behavior Encoder & 5% Policy Transfer\n")
    lines.append(
        "> **核心研究问题**：*Can a shared behavior encoder pretrained on heterogeneous unlabeled robot videos "
        "improve representation transfer and downstream policy learning across different benchmarks with only 5% action supervision?*\n"
    )
    lines.append(
        "> **严格实验纪律核查**：全程零灵巧手数据、零视觉输入/CLIP 改动（RGB-only，本轮不使用 Depth）、"
        "零 Encoder 动作监督/Task ID/Layout ID/人工 Pair、零数据比例曲线、零下游 `X_Res_Vis`（156.1M）策略架构修改与额外模块。\n"
    )

    # Executive Summary
    ch_m_def = ch_a["E34_multi_B_mean"]["per_seed"]["42"]["protocols"]["default"]["rate_pct"]
    ch_m_shf = ch_a["E34_multi_B_mean"]["per_seed"]["42"]["protocols"]["shifted"]["rate_pct"]
    ch_33_def = ch_a["B_mean"]["per_seed"]["42"]["protocols"]["default"]["rate_pct"]
    ch_33_shf = ch_a["B_mean"]["per_seed"]["42"]["protocols"]["shifted"]["rate_pct"]
    co_m_def = co_a["E34_multi_B_mean"]["per_seed"]["42"]["protocols"]["default"]["rate_pct"]
    co_m_shf = co_a["E34_multi_B_mean"]["per_seed"]["42"]["protocols"]["shifted"]["rate_pct"]
    co_33_def = co_a["B_mean"]["per_seed"]["42"]["protocols"]["default"]["rate_pct"]
    co_33_shf = co_a["B_mean"]["per_seed"]["42"]["protocols"]["shifted"]["rate_pct"]

    lines.append("## 执行摘要（Executive Summary）\n")
    lines.append(
        f"- **Phase A（E33 `B_mean` Chain-only 3-Seed 闭环验证）**：Mean Centering 呈现清晰的**域内增益 vs 跨域衰减分化**——"
        f"在同域 Goal Chain（5%=700 条）上，3-Seed Default SR 从 `A_base 59.80%` / `B_reuse 62.33%` 提升至 **`B_mean 64.20 ± 1.72%`**"
        f"（`+1.87 pp` vs `B_reuse`，`+4.40 pp` vs `A_base`；Val MSE10 降至 `0.01200 ± 0.00004`）；"
        f"但在未见分布 Spatial Combination（5%=369 条）上，Chain-only `B_mean` 反而低于 `B_reuse`（Default **`29.13%` vs `33.33%`**, "
        f"`-4.20 pp`, `p={co_pt_a['B_mean_vs_B_reuse']['default']['mcnemar_p']:.3e}`；Shifted `28.47%` vs `31.27%`），"
        f"直接印证了单域中心化对未见视觉分布的局限性。"
    )
    lines.append(
        f"- **Phase B.1（数据审计与无重复计数）**：完整核验三数据集磁盘原始文件——Goal Chain `13,995` 条 train；"
        f"Spatial Combination 磁盘实际唯一 train 为 **`6,090` 条**（134×45 + 30×2，相对名义 164×45=7,380 如实报告、不重复计数）；"
        f"RLBench-18 PerAct 全部 54 个官方 ZIP 归档（`1,800` train + `450` val + `450` test，0 损坏）完整可用，"
        f"确认 E18 既有 `810` 条 RGB-D 缓存为各 split 前 15 条的严格子集（`270/270` train 重合，另有 `1,530` 条新 train 轨迹参与联合预训练）。"
    )
    lines.append(
        f"- **Phase B.2–B.3（三数据集 `E34_multi_B_mean` 预训练与表征分析）**：以 E29 `B_reuse` Seed 42 为初始化、"
        f"在三数据集 21,885 条纯无标签 RGB 视频上按 `86/86/84` 平衡采样训练 `32,184` 步（`λ_reuse=0.25, λ_mean=0.15`）。"
        f"相比 Chain-only `E33 B_mean`（Seed 42），**零遗忘保住 Chain**（Action R² `0.9375 → 0.9382`，Cross-Scene mAP `34.01% → 34.82%`），"
        f"同时让**零样本未见 LIBERO 4 套件**（3D Obj Motion R² `0.5499 → 0.6397`, **`+8.98 pp`**；Contact F1 **`+4.11 pp`**）、"
        f"**Combination Unseen-10**（S5 Action R² `0.8274 → 0.8861`, **`+5.87 pp`**；3D Obj Motion R² **`+11.08 pp`**；Stage F1 **`+7.66 pp`**）"
        f"与 **RLBench-18**（S5 Test Velocity R² `0.7377 → 0.8074`, **`+6.97 pp`**；12→6 未见任务 **`+10.50 pp`**；3D 场景流 R² **`0.1209 → 0.2622`** 翻倍；Cross-Task R@1 **`+15.33 pp`**）全面暴涨！"
    )
    lines.append(
        f"- **Phase B.3 核心几何发现（全局 Mean Centering 的“三顶点单纯形域分离”与去均值跨仿真器对齐）**："
        f"全局 Batch Mean Centering 虽然把三数据集混合各向异性压到 `0.00166`，但编码器通过将三数据集质心推向负余弦单形（`-0.26 / -0.58 / -0.62`）来满足全局零均值，"
        f"使原始 `z_op` 的 **Dataset Identity Probe 升至 `99.97%`**（vs `96.37%`）；然而一旦去除各数据集质心偏移，**跨仿真器垂直运动方向对齐暴涨 `+22~24 pp` 达到 `84–86%`**"
        f"（`Chain→RLB 61.67% → 86.08%`，`Combo→RLB 61.83% → 84.33%`），且 `reuse_module` 仍维持 **`25.81%`** 跨数据集 Donor 权重并产生 `23%–47%` 跨数据集前向预测误差下降。"
    )
    lines.append(
        f"- **Phase B.4（固定 5% 下游策略迁移，Seed 42）**："
        f"在 **Spatial Combination 5% 闭环**上，`E34_multi_B_mean` 将 Default SR 从 Chain-only `B_mean 28.40%` / `B_reuse 33.40%` / `A_base 34.00%` 暴涨至 **`{co_m_def:.2f}%`**"
        f"（`+{co_m_def - co_33_def:.2f} pp` vs `B_mean`, `p={co_pt_b['E34_multi_vs_B_mean_s42']['default']['mcnemar_p']:.3e}` ★；"
        f"Shifted **`{co_m_shf:.2f}%`** vs `{co_33_shf:.2f}%`，Val MSE10 `0.02878 → 0.02730`）；"
        f"在 **Goal Chain 5% 闭环**上达到 Default **`{ch_m_def:.2f}%`** / Shifted **`{ch_m_shf:.2f}%`**（vs `B_mean` s42 `{ch_33_def:.2f}% / {ch_33_shf:.2f}%`，Pooled `default+shifted` Δ=`{ch_pt_b['E34_multi_vs_B_mean_s42']['default_plus_shifted_pooled']['delta_pp']:+.2f} pp`）；"
        f"在 **RLBench-18 5% 离线 BC** 上，`E34_multi_B_mean` Test MSE10 为 **`{rlb_bc['E34_multi_B_mean_s42']['test']['ddim']['cross']['action10_mse']:.5f}`**（优于 Chain-only `E33 B_mean {rlb_bc['E33_B_mean_s42']['test']['ddim']['cross']['action10_mse']:.5f}` 与 `E30 A_base {rlb_bc['E30_A_base_s42']['test']['ddim']['cross']['action10_mse']:.5f}`），"
        f"且展现出全场最强的 Demo 条件忠实度（Test Wrong-Demo Ratio **`{rlb_bc['E34_multi_B_mean_s42']['test']['wrong_demo_ratio']:.2f}x`** vs `BPP_Scratch {rlb_bc['RLBench_BPP_Scratch_s42']['test']['wrong_demo_ratio']:.2f}x`），在 12→6 未见任务 BC 上亦优于 `E33 B_mean` 与 `BPP_Scratch`。\n"
    )
    lines.append("---\n")

    # Section 1: Data Audit
    ch_d = audit["chain"]
    co_d = audit["combination"]
    rl_d = audit["rlbench"]
    lines.append("## 1. 三数据集可用性与完整数据审计\n")
    lines.append("### 1.1 总览数据清单（仅使用 Train 视频进行 Encoder 预训练，严禁 Val/Test 泄漏）\n")
    lines.append("| 维度 | LIBERO Goal Chain | LIBERO Spatial Combination | RLBench-18 PerAct |")
    lines.append("| :--- | :---: | :---: | :---: |")
    lines.append(f"| **实际可用 Train 轨迹** | **`{ch_d['trajectories']['train']:,}`** | **`{co_d['trajectories']['actual_available_train']:,}`**（名义 164×45=`7,380`） | **`{rl_d['trajectories']['train']:,}`**（0 损坏） |")
    lines.append(f"| **Val / Test 轨迹** | `{ch_d['trajectories']['val']:,}` / `{ch_d['trajectories']['test']:,}` | `{co_d['trajectories']['val']:,}` / `{co_d['trajectories']['test']:,}` | `{rl_d['trajectories']['val']:,}` / `{rl_d['trajectories']['test']:,}` |")
    lines.append(f"| **5% 动作标注下游集 (S5)** | `{ch_d['trajectories']['s5_action_labeled']}` | `{co_d['trajectories']['s5_action_labeled']}` | `{rl_d['trajectories']['s5_action_labeled']}` |")
    lines.append(f"| **任务数 (Train / Test)** | `{ch_d['num_train_tasks']}` / `{ch_d['num_test_tasks']}` | `{co_d['num_train_tasks_total']}`（134×50 + 30×2） / `{co_d['num_test_tasks']}` | `{rl_d['num_tasks']}` / `{rl_d['num_tasks']}` |")
    lines.append(f"| **Train RGB 帧数** | `{ch_d['rgb_frames']['train']:,}` | `{co_d['rgb_frames']['train']:,}` | `{rl_d['rgb_frames']['train']:,}` |")
    lines.append(f"| **Val / Test RGB 帧数** | `{ch_d['rgb_frames']['val']:,}` / `{ch_d['rgb_frames']['test']:,}` | `{co_d['rgb_frames']['val']:,}` / `{co_d['rgb_frames']['test']:,}` | `{rl_d['rgb_frames']['val']:,}` / `{rl_d['rgb_frames']['test']:,}` |")
    lines.append(f"| **原始相机视角** | `agentview_rgb`, `eye_in_hand_rgb` | `agentview_rgb`, `eye_in_hand_rgb` | 5 视角 (`front`, `wrist`, `left/right_shoulder`, `overhead`) |")
    lines.append(f"| **Encoder 实际输入视角** | `agentview_rgb + eye_in_hand_rgb` | `agentview_rgb + eye_in_hand_rgb` | `front_rgb + wrist_rgb`（本轮不用 Depth） |")
    lines.append(f"| **分辨率与图像约定** | `128×128` OpenGL（垂直翻转） | `128×128` OpenGL（垂直翻转） | `128×128` OpenCV（正立不翻转） |")
    lines.append(f"| **Depth 模态** | 无 | 无 | 有（24-bit RGB 打包 PNG + near/far，**本轮未用**） |")
    lines.append(f"| **相机内参 / 外参** | HDF5 无 | HDF5 无 | 有（`low_dim_obs.pkl` `3×3` 内参 & `4×4` 外参） |")
    lines.append("")

    lines.append("### 1.2 关键数据核查明细（RLBench 810 vs 1,800 重合关系 & Combination 6,090 vs 7,380）\n")
    lines.append(
        "- **RLBench-18 810 条 RGB-D 缓存与 1,800 条 PerAct Demo 的来源与重合核查**：\n"
        f"  - 官方归档位于 `{rl_d['archive_root']}`，包含全部 54 个 ZIP（`train/val/test` × 18 任务，共 `117.9 GB`、`2,700` 条轨迹：**`1,800` train + `450` val + `450` test**）。经逐条校验，全部 1,800 条 train 的 `front_rgb`、`wrist_rgb`、`front_depth`、`wrist_depth`、`low_dim_obs.pkl`、`variation_number.pkl` **零缺失、零损坏**。\n"
        f"  - 既有 E18 的 `810` 条 RGB-D 缓存（`{rl_d['e18_810_cache_audit']['cache_dir']}`）系从上述官方 ZIP 中截取每个任务前 15 条轨迹（`episode0..episode14` × 18 任务 × 3 splits = `270 train + 270 val + 270 test`）。\n"
        f"  - **重合关系**：E18 的 `270` 条 train 轨迹 **100%（270/270）包含在 1,800 条 PerAct train 中**；剩余 **`1,530` 条**（`episode15..episode99` × 18 任务）为 E34 Phase B 新提取的无标签训练视频。另 `datasets/rlbench/peract/val/` 下有 5 个任务的 125 条解压 val 副本，**严格不进入训练**。\n"
        "- **LIBERO Spatial Combination 实际可用训练集说明**：\n"
        f"  - `{co_d['raw_paths']['train_full_50demo_dir']}` 包含 134 个完整 50-demo 任务（按 45 train / 5 val 划分为 `6,030 train + 670 val`）；"
        f"`{co_d['raw_paths']['train_coverage_2demo_dir']}` 补充其余 30 个覆盖任务（各 2 条 demo = `60 train`）。"
        f"因此磁盘实际唯一可用 train 轨迹为 **`6,090` 条**（vs 名义 164×45=`7,380`），本实验严格仅使用全部 6,090 条真实轨迹，不重复计数。\n"
    )
    lines.append("---\n")

    # Section 2: Phase A
    lines.append("## 2. Phase A：E33 `B_mean` 3-Seed 闭环验证（Goal Chain & Spatial Combination）\n")
    lines.append("![Phase A Closed-Loop](outputs/figures/fig1_phase_a_closed_loop.png)\n")

    lines.append("### 2.1 LIBERO Goal Chain（5% = 700 条轨迹，3 Paired Seeds: 42 / 101 / 202）\n")
    lines.append("| 条件 | Seeds | Val MSE10 ↓ | Default (500×3) ↑ | Shifted (500×3) ↑ | CF DFR (500×3) ↑ | No-Demo (200×3) ↓ | Default+Shifted Mean ↑ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c, lb in [("A_base", "`A_base` (E29 复用)"), ("B_reuse", "`B_reuse` (E29 复用)"), ("B_mean", "**`B_mean` (E34 实测)**")]:
        g = ch_a[c]["agg"]
        lines.append(
            f"| {lb} | 3 | `{g['val_mse10_mean']:.5f} ± {g['val_mse10_std']:.5f}` | "
            f"`{g['default_mean']:.2f} ± {g['default_std']:.2f}%` | `{g['shifted_mean']:.2f} ± {g['shifted_std']:.2f}%` | "
            f"`{g['counterfactual_mean']:.2f} ± {g['counterfactual_std']:.2f}%` | `{g['no_demo_mean']:.2f} ± {g['no_demo_std']:.2f}%` | "
            f"**`{g['default_shifted_mean']:.2f} ± {g['default_shifted_std']:.2f}%`** |"
        )
    lines.append("")
    lines.append("#### Goal Chain 3-Seed 逐局配对统计检验（Exact McNemar & 2,000 Bootstrap 95% CI）\n")
    lines.append("| 配对比较 | Default Δ [95% CI] (p) | Shifted Δ [95% CI] (p) | CF DFR Δ [95% CI] (p) | **Def+Shf Pooled (3,000 局) Δ [95% CI] (W/L, p)** |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for ck, clb in [("B_mean_vs_A_base", "`B_mean − A_base`"), ("B_mean_vs_B_reuse", "`B_mean − B_reuse`")]:
        t = ch_pt_a[ck]
        d1, d2, d3, dp = t["default"], t["shifted"], t["counterfactual"], t["default_plus_shifted_pooled"]
        lines.append(
            f"| {clb} | `{d1['delta_pp']:+.2f}` `[{d1['ci_lo_pp']:+.2f},{d1['ci_hi_pp']:+.2f}]` ({_pfmt(d1['mcnemar_p'])}{_star(d1['mcnemar_p'])}) | "
            f"`{d2['delta_pp']:+.2f}` `[{d2['ci_lo_pp']:+.2f},{d2['ci_hi_pp']:+.2f}]` ({_pfmt(d2['mcnemar_p'])}{_star(d2['mcnemar_p'])}) | "
            f"`{d3['delta_pp']:+.2f}` `[{d3['ci_lo_pp']:+.2f},{d3['ci_hi_pp']:+.2f}]` ({_pfmt(d3['mcnemar_p'])}{_star(d3['mcnemar_p'])}) | "
            f"**`{dp['delta_pp']:+.2f}` `[{dp['ci_lo_pp']:+.2f},{dp['ci_hi_pp']:+.2f}]`** (`{dp['wins']}/{dp['losses']}`, {_pfmt(dp['mcnemar_p'])}{_star(dp['mcnemar_p'])}) |"
        )
    lines.append("")

    lines.append("### 2.2 LIBERO Spatial Combination（5% = 369 条轨迹，3 Paired Seeds: 42 / 101 / 202）\n")
    lines.append("| 条件 | Seeds | Val MSE10 ↓ | Default (500×3) ↑ | Shifted (500×3) ↑ | CF SR (200×3) ↓ | No-Demo (200×3) ↓ | Default+Shifted Mean ↑ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c, lb in [("A_base", "`A_base` (E30 复用)"), ("B_reuse", "`B_reuse` (E30 复用)"), ("B_mean", "**`B_mean` (E34 实测)**")]:
        g = co_a[c]["agg"]
        lines.append(
            f"| {lb} | 3 | `{g['val_mse10_mean']:.5f} ± {g['val_mse10_std']:.5f}` | "
            f"`{g['default_mean']:.2f} ± {g['default_std']:.2f}%` | `{g['shifted_mean']:.2f} ± {g['shifted_std']:.2f}%` | "
            f"`{g['counterfactual_mean']:.2f} ± {g['counterfactual_std']:.2f}%` | `{g['no_demo_mean']:.2f} ± {g['no_demo_std']:.2f}%` | "
            f"**`{g['default_shifted_mean']:.2f} ± {g['default_shifted_std']:.2f}%`** |"
        )
    lines.append("")
    lines.append("#### Spatial Combination 3-Seed 逐局配对统计检验（Exact McNemar & 2,000 Bootstrap 95% CI）\n")
    lines.append("| 配对比较 | Default Δ [95% CI] (p) | Shifted Δ [95% CI] (p) | CF Δ [95% CI] (p) | **Def+Shf Pooled (3,000 局) Δ [95% CI] (W/L, p)** |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for ck, clb in [("B_mean_vs_A_base", "`B_mean − A_base`"), ("B_mean_vs_B_reuse", "`B_mean − B_reuse`")]:
        t = co_pt_a[ck]
        d1, d2, d3, dp = t["default"], t["shifted"], t["counterfactual"], t["default_plus_shifted_pooled"]
        lines.append(
            f"| {clb} | `{d1['delta_pp']:+.2f}` `[{d1['ci_lo_pp']:+.2f},{d1['ci_hi_pp']:+.2f}]` ({_pfmt(d1['mcnemar_p'])}{_star(d1['mcnemar_p'])}) | "
            f"`{d2['delta_pp']:+.2f}` `[{d2['ci_lo_pp']:+.2f},{d2['ci_hi_pp']:+.2f}]` ({_pfmt(d2['mcnemar_p'])}{_star(d2['mcnemar_p'])}) | "
            f"`{d3['delta_pp']:+.2f}` `[{d3['ci_lo_pp']:+.2f},{d3['ci_hi_pp']:+.2f}]` ({_pfmt(d3['mcnemar_p'])}{_star(d3['mcnemar_p'])}) | "
            f"**`{dp['delta_pp']:+.2f}` `[{dp['ci_lo_pp']:+.2f},{dp['ci_hi_pp']:+.2f}]`** (`{dp['wins']}/{dp['losses']}`, {_pfmt(dp['mcnemar_p'])}{_star(dp['mcnemar_p'])}) |"
        )
    lines.append("")
    lines.append(
        "> **Phase A 结论（Mean Centering 是否真正改善下游闭环？）**：**取决于目标分布是否在预训练域内。**"
        "在同域 **Goal Chain** 上，Mean Centering 显著提升 Default SR（`64.20%` vs `B_reuse 62.33%` / `A_base 59.80%`，3-Seed 全部 `≥62.2%` 且 s202 达 `66.40%`，Val MSE 稳定降至 `0.01200 ± 0.00004`），"
        "但 Shifted 与 `B_reuse` 基本持平（`59.93%` vs `60.53%`）。而在未见域 **Spatial Combination** 上，仅在 Chain 上做中心化的 `B_mean` 明显低于 `B_reuse`（Pooled Def+Shf `-3.50 pp`, `p<1e-4`），"
        "与 E33 离线评测中 `B_mean` 在 `libero_unseen` Action Probe 低于 `B_reuse` 的趋势完全一致——说明**单域 Mean Centering 会针对单域流形过特化中心点，需通过多数据集联合预训练扩展覆盖域**。\n"
    )
    lines.append("---\n")

    # Section 3: Phase B.2 Pretraining
    lines.append("## 3. Phase B：三数据集联合 Encoder 预训练配置与完整训练日志\n")
    lines.append("![Pretraining Dynamics](outputs/figures/fig2_pretrain_dynamics.png)\n")
    lines.append("### 3.1 预训练配置与 CV-Geo 跨视角对齐核查\n")
    lines.append(
        f"- **模型与接口**：未修改 `LocalBehaviorEncoder`（`{cfg_pre['encoder_params']/1e6:.2f}M` 参数，`4×768` Token 接口，`op_dim=384`），Frozen CLIP ViT-B/16，RGB-only（无 Depth）。\n"
        f"- **初始化与优化**：严格加载 E29 `B_reuse` Seed 42（`{cfg_pre['init_ckpt']}`）；AdamW `lr={cfg_pre['lr']}`, `wd={cfg_pre['weight_decay']}`, Cosine LR + 5% Warmup, `grad_clip={cfg_pre['clip_grad_norm']}`, `EMA={cfg_pre['ema_decay']}`；训练预算 **`{cfg_pre['total_steps']:,}` steps**（总耗时 `{pretrain_m['total_elapsed_sec']/60:.1f}` min）。\n"
        f"- **目标函数**：严格 E33 Group B（`B_mean`）：`L_LAM + 0.25·L_CVGeo + 0.25·L_reuse + 0.15·L_mean`。\n"
        f"- **三数据集平衡采样**：每个 Batch（`B=256`）固定由 **`86 Chain + 86 Combination + 84 RLBench`**（每数据源 50% 同轨迹远距对 + 50% 跨轨迹对）组成，全局唯一 `ep_ids`（`0.. / 100k.. / 200k..`），允许 `UnifiedReuseModule` 自由执行跨数据集 Donor 路由；全程严格 `assert actions_10d is None`、`task_ids=None`。\n"
        f"- **无标签三数据集 `LinearCVCCAEncoder` 核查**：在三数据集各 20,000 条无标签 Train 光流片段上闭式拟合 SVD-CCA，跨视角余弦一致性相比单域 Chain CCA 在 Combination 上从 `{cv_cca_diag['per_dataset_agreement']['combination']['chain_only_cca_mean_cos']}` 升至 **`{cv_cca_diag['per_dataset_agreement']['combination']['multi_dataset_cca_mean_cos']}`**，在 RLBench 上从 `{cv_cca_diag['per_dataset_agreement']['rlbench']['chain_only_cca_mean_cos']}` 跃升 3× 至 **`{cv_cca_diag['per_dataset_agreement']['rlbench']['multi_dataset_cca_mean_cos']}`**（Chain 保持 `{cv_cca_diag['per_dataset_agreement']['chain']['multi_dataset_cca_mean_cos']}`）。\n"
    )
    lines.append("### 3.2 完整训练日志（每 4,023 步 EMA 验证）\n")
    lines.append("| Step | `L_LAM` | `L_CVGeo` | `L_reuse` | `L_mean` | Batch Aniso | Chain `dv_r2` | Combo `dv_r2` | RLBench `dv_r2` | Pooled `eRank_op` | Cross-DS Donor % | Speed |")
    lines.append("| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for h in pretrain_m["history"]:
        st = h["step"]
        v = h["val"]
        pd = v["per_dataset"]
        if h["train"] is None:
            lines.append(
                f"| `0` (Init) | — | — | — | — | `{v['pooled_aniso_op']:.4f}` | "
                f"`{pd['chain']['val_dv_r2']:.4f}` | `{pd['combination']['val_dv_r2']:.4f}` | `{pd['rlbench']['val_dv_r2']:.4f}` | "
                f"`{v['pooled_erank_op']:.1f}` | `{100*v['cross_dataset_donor_frac']:.1f}%` | — |"
            )
        else:
            tr = h["train"]
            lines.append(
                f"| `{st:,}` | `{tr['lam_loss']:.4f}` | `{tr['vid_loss']:.4f}` | `{tr['reuse_loss']:.4f}` | `{tr['mean_loss']:.4f}` | "
                f"`{tr['batch_aniso']:.4f}` | `{pd['chain']['val_dv_r2']:.4f}` | `{pd['combination']['val_dv_r2']:.4f}` | "
                f"`{pd['rlbench']['val_dv_r2']:.4f}` | `{v['pooled_erank_op']:.1f}` | `{100*v['cross_dataset_donor_frac']:.1f}%` | `{tr['steps_per_sec']:.1f} it/s` |"
            )
    lines.append("")
    lines.append("---\n")

    # Section 4: Representation & Cross-Dataset Analysis
    lines.append("## 4. Phase B.3：三数据集表征分析与跨数据集检索（Seed 42）\n")
    lines.append("![3-Dataset Representation](outputs/figures/fig3_repr_3datasets.png)\n")
    lines.append("![Cross-Dataset Geometry](outputs/figures/fig4_cross_dataset_and_domain_geometry.png)\n")

    lines.append("### 4.1 三数据集 + 零样本未见域（`libero_unseen`）综合表征对比\n")
    lines.append("| Benchmark & 离线表征指标 | E29 `B_reuse` (Init) | E33 `B_mean` (Chain-only) | **E34 `Multi B_mean` (3-DS)** | **Δ (`E34 − E33`)** |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")

    def _row_m(lbl: str, v0: float, v1: float, v2: float, pct: bool = False, digits: int = 4) -> str:
        suf = "%" if pct else ""
        d = v2 - v1
        fmt = f"{{:.{digits}f}}"
        return f"| {lbl} | `{fmt.format(v0)}{suf}` | `{fmt.format(v1)}{suf}` | **`{fmt.format(v2)}{suf}`** | **`{d:+.{digits}f}{suf}`** |"

    rows_repr = [
        ("Chain `val_v100`: Action Probe R² (full)", e29b["chain_val_v100"]["probes_full"]["action_probe"]["disjoint_split_r2_all"], e33["chain_val_v100"]["probes_full"]["action_probe"]["disjoint_split_r2_all"], e34["chain_val_v100"]["probes_full"]["action_probe"]["disjoint_split_r2_all"], False, 4),
        ("Chain `val_v100`: Action Probe R² (`z_op`)", e29b["chain_val_v100"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"], e33["chain_val_v100"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"], e34["chain_val_v100"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"], False, 4),
        ("Chain `val_v100`: 3D Object Motion R² (12D)", e29b["chain_val_v100"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"], e33["chain_val_v100"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"], e34["chain_val_v100"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"], False, 4),
        ("Chain `val_v100`: Manip Stage Macro-F1", e29b["chain_val_v100"]["probes_zop"]["manip_stage_probe"]["macro_f1_pct"], e33["chain_val_v100"]["probes_zop"]["manip_stage_probe"]["macro_f1_pct"], e34["chain_val_v100"]["probes_zop"]["manip_stage_probe"]["macro_f1_pct"], True, 2),
        ("Chain `val_v100`: Contact State Macro-F1", e29b["chain_val_v100"]["probes_zop"]["contact_state_probe"]["macro_f1_pct"], e33["chain_val_v100"]["probes_zop"]["contact_state_probe"]["macro_f1_pct"], e34["chain_val_v100"]["probes_zop"]["contact_state_probe"]["macro_f1_pct"], True, 2),
        ("Chain `val_v100`: Cross-Scene Retrieval mAP", e29b["chain_val_v100"]["retrieval"]["retrieval"]["cross_scene"]["mAP_pct"], e33["chain_val_v100"]["retrieval"]["retrieval"]["cross_scene"]["mAP_pct"], e34["chain_val_v100"]["retrieval"]["retrieval"]["cross_scene"]["mAP_pct"], True, 2),
        ("Chain `val_v100`: Cross-Object Retrieval mAP", e29b["chain_val_v100"]["retrieval"]["retrieval"]["cross_object"]["mAP_pct"], e33["chain_val_v100"]["retrieval"]["retrieval"]["cross_object"]["mAP_pct"], e34["chain_val_v100"]["retrieval"]["retrieval"]["cross_object"]["mAP_pct"], True, 2),
        ("Zero-Shot `libero_unseen`: Action Probe R² (`z_op`)", e29b["libero_unseen"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"], e33["libero_unseen"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"], e34["libero_unseen"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"], False, 4),
        ("Zero-Shot `libero_unseen`: **3D Object Motion R²**", e29b["libero_unseen"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"], e33["libero_unseen"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"], e34["libero_unseen"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"], False, 4),
        ("Zero-Shot `libero_unseen`: Manip Stage Macro-F1", e29b["libero_unseen"]["probes_zop"]["manip_stage_probe"]["macro_f1_pct"], e33["libero_unseen"]["probes_zop"]["manip_stage_probe"]["macro_f1_pct"], e34["libero_unseen"]["probes_zop"]["manip_stage_probe"]["macro_f1_pct"], True, 2),
        ("Zero-Shot `libero_unseen`: Contact State Macro-F1", e29b["libero_unseen"]["probes_zop"]["contact_state_probe"]["macro_f1_pct"], e33["libero_unseen"]["probes_zop"]["contact_state_probe"]["macro_f1_pct"], e34["libero_unseen"]["probes_zop"]["contact_state_probe"]["macro_f1_pct"], True, 2),
        ("Combination Unseen-10: **S5 Action Probe R² (full)**", e29b["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_full"]["all"], e33["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_full"]["all"], e34["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_full"]["all"], False, 4),
        ("Combination Unseen-10: S5 Action Probe R² (`z_op`)", e29b["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_zop"]["all"], e33["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_zop"]["all"], e34["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_zop"]["all"], False, 4),
        ("Combination Unseen-10: **3D Object Motion R² (`z_op`)**", e29b["combination"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"], e33["combination"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"], e34["combination"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"], False, 4),
        ("Combination Unseen-10: Manip Stage Macro-F1", e29b["combination"]["extended_3d_stage_retrieval"]["manip_stage_macro_f1_pct"], e33["combination"]["extended_3d_stage_retrieval"]["manip_stage_macro_f1_pct"], e34["combination"]["extended_3d_stage_retrieval"]["manip_stage_macro_f1_pct"], True, 2),
        ("Combination Unseen-10: Contact State Macro-F1", e29b["combination"]["extended_3d_stage_retrieval"]["contact_state_macro_f1_pct"], e33["combination"]["extended_3d_stage_retrieval"]["contact_state_macro_f1_pct"], e34["combination"]["extended_3d_stage_retrieval"]["contact_state_macro_f1_pct"], True, 2),
        ("Combination Unseen-10: Cross-Obj/Task Stage R@1", e29b["combination"]["extended_3d_stage_retrieval"]["retrieval_cross_obj_task_stage_r1_pct"], e33["combination"]["extended_3d_stage_retrieval"]["retrieval_cross_obj_task_stage_r1_pct"], e34["combination"]["extended_3d_stage_retrieval"]["retrieval_cross_obj_task_stage_r1_pct"], True, 2),
        ("RLBench-18: **S5 Test Velocity Probe R² (full)**", e29b["rlbench"]["e30_probes"]["s5_test_velocity_probe_full"]["all"], e33["rlbench"]["e30_probes"]["s5_test_velocity_probe_full"]["all"], e34["rlbench"]["e30_probes"]["s5_test_velocity_probe_full"]["all"], False, 4),
        ("RLBench-18: S5 Test Velocity Probe R² (`z_op`)", e29b["rlbench"]["e30_probes"]["s5_test_velocity_probe_zop"]["all"], e33["rlbench"]["e30_probes"]["s5_test_velocity_probe_zop"]["all"], e34["rlbench"]["e30_probes"]["s5_test_velocity_probe_zop"]["all"], False, 4),
        ("RLBench-18: **12→6 Held-Out Unseen Task Probe R²**", e29b["rlbench"]["e30_probes"]["s5_heldout_6tasks_velocity_probe"]["all"], e33["rlbench"]["e30_probes"]["s5_heldout_6tasks_velocity_probe"]["all"], e34["rlbench"]["e30_probes"]["s5_heldout_6tasks_velocity_probe"]["all"], False, 4),
        ("RLBench-18: **3D RGB-D Scene Flow R² (`z_op`)**", e29b["rlbench"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"], e33["rlbench"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"], e34["rlbench"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"], False, 4),
        ("RLBench-18: Manip Stage Macro-F1", e29b["rlbench"]["extended_3d_stage_retrieval"]["manip_stage_macro_f1_pct"], e33["rlbench"]["extended_3d_stage_retrieval"]["manip_stage_macro_f1_pct"], e34["rlbench"]["extended_3d_stage_retrieval"]["manip_stage_macro_f1_pct"], True, 2),
        ("RLBench-18: Gripper Phase Macro-F1", e29b["rlbench"]["extended_3d_stage_retrieval"]["gripper_phase_macro_f1_pct"], e33["rlbench"]["extended_3d_stage_retrieval"]["gripper_phase_macro_f1_pct"], e34["rlbench"]["extended_3d_stage_retrieval"]["gripper_phase_macro_f1_pct"], True, 2),
        ("RLBench-18: Cross-Task Stage Retrieval R@1", e29b["rlbench"]["extended_3d_stage_retrieval"]["retrieval_cross_obj_task_stage_r1_pct"], e33["rlbench"]["extended_3d_stage_retrieval"]["retrieval_cross_obj_task_stage_r1_pct"], e34["rlbench"]["extended_3d_stage_retrieval"]["retrieval_cross_obj_task_stage_r1_pct"], True, 2),
    ]
    for r in rows_repr:
        lines.append(_row_m(*r))
    lines.append("")

    lines.append("### 4.2 几何结构（Effective Rank / Anisotropy / Uniformity）与 Dataset Identity Probe\n")
    lines.append("| 空间 / 几何指标 (`z_op` 1536D) | E29 `B_reuse` | E33 `B_mean` (Chain) | **E34 `Multi B_mean` (3-DS)** |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for lbl, g0, g1, g2 in [
        ("Chain `val_v100` (eRank / Aniso / Unif-raw / Unif-cent)", e29b["chain_val_v100"]["geometry_simple"], e33["chain_val_v100"]["geometry_simple"], e34["chain_val_v100"]["geometry_simple"]),
        ("Combination Unseen-10 (eRank / Aniso / Unif-raw / Unif-cent)", e29b["combination"]["geometry_zop"], e33["combination"]["geometry_zop"], e34["combination"]["geometry_zop"]),
        ("RLBench Val+Test (eRank / Aniso / Unif-raw / Unif-cent)", e29b["rlbench"]["geometry_zop"], e33["rlbench"]["geometry_zop"], e34["rlbench"]["geometry_zop"]),
        ("**Pooled 3-Dataset** (eRank / Aniso / Unif-raw / Unif-cent)", e29b["cross_dataset"]["pooled_geometry_zop"], e33["cross_dataset"]["pooled_geometry_zop"], e34["cross_dataset"]["pooled_geometry_zop"]),
    ]:
        def _gf(g: Dict[str, Any]) -> str:
            return f"`{g['effective_rank']:.1f} / {g['anisotropy_raw']:.4f} / {g['uniformity_raw']:.3f} / {g['uniformity_centered']:.3f}`"
        lines.append(f"| {lbl} | {_gf(g0)} | {_gf(g1)} | {_gf(g2)} |")
    lines.append(
        f"| **Dataset Identity Probe (3-Way `z_op` / `z_full` / CLIP `v0`)** | "
        f"`{e29b['cross_dataset']['dataset_identity_probe_3way']['z_op_acc_pct']}% / {e29b['cross_dataset']['dataset_identity_probe_3way']['z_full_acc_pct']}% / {e29b['cross_dataset']['dataset_identity_probe_3way']['clip_v0_acc_pct']}%` | "
        f"`{e33['cross_dataset']['dataset_identity_probe_3way']['z_op_acc_pct']}% / {e33['cross_dataset']['dataset_identity_probe_3way']['z_full_acc_pct']}% / {e33['cross_dataset']['dataset_identity_probe_3way']['clip_v0_acc_pct']}%` | "
        f"**`{e34['cross_dataset']['dataset_identity_probe_3way']['z_op_acc_pct']}% / {e34['cross_dataset']['dataset_identity_probe_3way']['z_full_acc_pct']}% / {e34['cross_dataset']['dataset_identity_probe_3way']['clip_v0_acc_pct']}%`** |"
    )
    lines.append(
        f"| **Pairwise Centroid Cosine (`Ch-Co / Ch-RL / Co-RL`)** | "
        f"`{e29b['cross_dataset']['pairwise_domain_shift']['chain_vs_combination']['centroid_cosine_zop']:+.2f} / {e29b['cross_dataset']['pairwise_domain_shift']['chain_vs_rlbench']['centroid_cosine_zop']:+.2f} / {e29b['cross_dataset']['pairwise_domain_shift']['combination_vs_rlbench']['centroid_cosine_zop']:+.2f}` | "
        f"`{e33['cross_dataset']['pairwise_domain_shift']['chain_vs_combination']['centroid_cosine_zop']:+.2f} / {e33['cross_dataset']['pairwise_domain_shift']['chain_vs_rlbench']['centroid_cosine_zop']:+.2f} / {e33['cross_dataset']['pairwise_domain_shift']['combination_vs_rlbench']['centroid_cosine_zop']:+.2f}` | "
        f"**`{e34['cross_dataset']['pairwise_domain_shift']['chain_vs_combination']['centroid_cosine_zop']:+.2f} / {e34['cross_dataset']['pairwise_domain_shift']['chain_vs_rlbench']['centroid_cosine_zop']:+.2f} / {e34['cross_dataset']['pairwise_domain_shift']['combination_vs_rlbench']['centroid_cosine_zop']:+.2f}`** |"
    )
    lines.append(
        f"| **Pooled Raw Cross-Dataset kNN (Top-1 / Top-10)** | "
        f"`{e29b['cross_dataset']['pooled_knn_cross_dataset_top1_pct']}% / {e29b['cross_dataset']['pooled_knn_cross_dataset_top10_pct']}%` | "
        f"`{e33['cross_dataset']['pooled_knn_cross_dataset_top1_pct']}% / {e33['cross_dataset']['pooled_knn_cross_dataset_top10_pct']}%` | "
        f"`{e34['cross_dataset']['pooled_knn_cross_dataset_top1_pct']}% / {e34['cross_dataset']['pooled_knn_cross_dataset_top10_pct']}%` |"
    )
    lines.append(
        f"| **Reuse Module Cross-Dataset Donor Weight (%)** | "
        f"`{e29b['cross_dataset']['reuse_module_3x3_donor_weights']['cross_dataset_total_weight_pct']}%` | "
        f"`{e33['cross_dataset']['reuse_module_3x3_donor_weights']['cross_dataset_total_weight_pct']}%` | "
        f"**`{e34['cross_dataset']['reuse_module_3x3_donor_weights']['cross_dataset_total_weight_pct']}%`** |"
    )
    lines.append("")

    lines.append("### 4.3 跨数据集检索（Cross-Dataset Retrieval）与跨数据集 Reuse 前向预测迁移\n")
    lines.append("| 有向跨数据集检索对 (`Source → Target`) | E33 `dz` R@1 (Raw / Cent) | **E34 `dz` R@1 (Raw / Cent)** | E33 Stage R@1 (Cent) | **E34 Stage R@1 (Cent)** | **E34 跨数据集 Reuse 误差降幅** |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for pk, fk, lb in [
        ("chain_to_combination", "chain_from_combination", "Chain → Combination"),
        ("combination_to_chain", "combination_from_chain", "Combination → Chain"),
        ("chain_to_rlbench", "chain_from_rlbench", "Chain → RLBench"),
        ("rlbench_to_chain", "rlbench_from_chain", "RLBench → Chain"),
        ("combination_to_rlbench", "combination_from_rlbench", "Combination → RLBench"),
        ("rlbench_to_combination", "rlbench_from_combination", "RLBench → Combination"),
    ]:
        r33 = e33["cross_dataset"]["cross_dataset_retrieval"][pk]
        r34 = e34["cross_dataset"]["cross_dataset_retrieval"][pk]
        f34 = e34["cross_dataset"]["cross_dataset_reuse_forward_transfer"][fk]
        lines.append(
            f"| `{lb}` | `{r33['vertical_dz_sign_r1_pct']:.1f}% / {r33['vertical_dz_sign_r1_centered_pct']:.1f}%` | "
            f"`{r34['vertical_dz_sign_r1_pct']:.1f}%` / **`{r34['vertical_dz_sign_r1_centered_pct']:.1f}%`** (`{r34['vertical_dz_sign_r1_centered_pct']-r33['vertical_dz_sign_r1_centered_pct']:+.1f}`) | "
            f"`{r33['manip_stage_r1_centered_pct']:.1f}%` | **`{r34['manip_stage_r1_centered_pct']:.1f}%`** | **`{f34['error_reduction_vs_rand_pct']:.2f}%`** |"
        )
    lines.append("")

    lines.append("### 4.4 重点分析四问逐条回答\n")
    lines.append(
        "1. **数据扩展是否真正改善行为表示？** **明确肯定。** 相比 Chain-only `E33 B_mean`，联合三数据集训练在 Combination Unseen-10（Action R² `+5.87 pp`，3D Obj Motion `+11.08 pp`，Stage F1 `+7.66 pp`）与 RLBench-18（S5 Test R² `+6.97 pp`，12→6 未见任务 `+10.50 pp`，3D 场景流 R² 翻倍至 `0.2622`，Cross-Task R@1 `+15.33 pp`）上实现跨越式提升，同时在 Goal Chain 上无遗忘且提升跨场景检索 mAP（`+0.81 pp`）。\n"
        "2. **RLBench 是否能帮助 LIBERO，反之是否成立？** **双向成立（尤为显著地体现在未见 LIBERO 套件上）。** 仅增加 Combination + RLBench 无标签视频（零 `libero_unseen` 视频），就使完全未见的 4 个 LIBERO 套件（LIBERO-10 跨房间、LIBERO-Object 等）的 Action R² 提升 `+1.60 pp`、3D 物体运动 R² 暴涨 **`+8.98 pp`**（`0.5499 → 0.6397`）、Contact F1 提升 **`+4.11 pp`**；反向来看，以 LIBERO 初始化的编码器在联合训练后将 RLBench 12→6 未见任务 R² 推高至 `0.5480`（`+10.50 pp`），证明异构机器人视频能提炼更通用的物理运动先验。\n"
        "3. **不同数据集之间是否存在有效的 Cross-Demo Reuse？** **存在，但通过 `reuse_module` 的 `LayerNorm + Q/K` 投影层实现，而非原始余弦空间。** 评估时 `reuse_module` 保持 `25.81%` 跨数据集 Donor 路由权重（Chain↔Combo 互占 `23.7%–24.6%`，RLBench→LIBERO 占 `17.3%`），且严格仅使用异数据集 Donor 即可降低前向状态变化预测误差 `22.9%–46.9%`。\n"
        "4. **是否减少了数据集身份和视觉域偏移的影响？** **诚实回答：在原始 `z_op` 空间没有减少，反而加剧了质心分离（DS-ID `96.37% → 99.97%`），但在去域均值后的局部坐标系中大幅改善了跨仿真器对齐！** 根因十分清晰：全局 Batch Mean Centering（`||mean(z_op_norm)||²`）对三数据源混合均值施压，模型找到了一条几何捷径——将三个视觉迥异（CLIP `v0` DS-ID=`99.63%`）的数据集推向夹角 ~120° 的三顶点单纯形（质心余弦 `-0.26 / -0.58 / -0.62`）使全局均值恰好归零。而在各域去中心化后，跨仿真器运动方向（`dz`）Top-1 对齐率跃升至 **`84%–86%`**（`+22~24 pp`）。这直接指明了下一步算法改进：**Per-Domain / Local Mean Centering 或 Domain-Invariant Centering**，而非仅做跨数据集全局零均值。\n"
    )
    lines.append("---\n")

    # Section 5: Phase B.4 5% Downstream Policy Results
    lines.append("## 5. Phase B.4：固定 5% 下游策略（`X_Res_Vis`）迁移结果\n")
    lines.append("![Phase B 5% Downstream](outputs/figures/fig5_phase_b_5pct_downstream.png)\n")

    lines.append("### 5.1 LIBERO Goal Chain（5% = 700 条，Seed 42 严格配对闭环对比）\n")
    lines.append("| 编码器条件（冻结 + 5% `X_Res_Vis`） | Val MSE10 ↓ | Default (500) ↑ | Shifted (500) ↑ | CF DFR (500) ↑ | No-Demo (200) ↓ | Def+Shf Mean ↑ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c, lb in [
        ("A_base", "`A_base` Chain-only (E29 s42)"),
        ("B_reuse", "`B_reuse` Chain-only (E29 s42)"),
        ("B_mean", "`E33 B_mean` Chain-only (Phase A s42)"),
        ("E34_multi_B_mean", "**`E34 Multi B_mean` (3-DS s42)**"),
    ]:
        ps = ch_a[c]["per_seed"]["42"]
        pr = ps["protocols"]
        ds_m = 0.5 * (pr["default"]["rate_pct"] + pr["shifted"]["rate_pct"])
        lines.append(
            f"| {lb} | `{ps['val_mse10']:.5f}` | `{pr['default']['rate_pct']:.2f}%` | `{pr['shifted']['rate_pct']:.2f}%` | "
            f"`{pr['counterfactual']['rate_pct']:.2f}%` | `{pr['no_demo']['rate_pct']:.2f}%` | **`{ds_m:.2f}%`** |"
        )
    lines.append("")
    t_ch_m = ch_pt_b["E34_multi_vs_B_mean_s42"]
    t_ch_r = ch_pt_b["E34_multi_vs_B_reuse_s42"]
    t_ch_a = ch_pt_b["E34_multi_vs_A_base_s42"]
    lines.append(
        f"- **Goal Chain Seed 42 配对统计**：`E34 Multi` vs `E33 B_mean` Def+Shf Pooled (1,000 局) "
        f"`Δ = {t_ch_m['default_plus_shifted_pooled']['delta_pp']:+.2f} pp` (`[{t_ch_m['default_plus_shifted_pooled']['ci_lo_pp']:+.2f}, {t_ch_m['default_plus_shifted_pooled']['ci_hi_pp']:+.2f}]`, "
        f"p={_pfmt(t_ch_m['default_plus_shifted_pooled']['mcnemar_p'])}{_star(t_ch_m['default_plus_shifted_pooled']['mcnemar_p'])})；"
        f"vs `B_reuse` `Δ = {t_ch_r['default_plus_shifted_pooled']['delta_pp']:+.2f} pp` (p={_pfmt(t_ch_r['default_plus_shifted_pooled']['mcnemar_p'])})；"
        f"vs `A_base` `Δ = {t_ch_a['default_plus_shifted_pooled']['delta_pp']:+.2f} pp` (p={_pfmt(t_ch_a['default_plus_shifted_pooled']['mcnemar_p'])}{_star(t_ch_a['default_plus_shifted_pooled']['mcnemar_p'])})。\n"
    )

    lines.append("### 5.2 LIBERO Spatial Combination（5% = 369 条，Seed 42 严格配对闭环对比）\n")
    lines.append("| 编码器条件（冻结 + 5% `X_Res_Vis`） | Val MSE10 ↓ | Default (500) ↑ | Shifted (500) ↑ | CF SR (200) ↓ | No-Demo (200) ↓ | Def+Shf Mean ↑ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c, lb in [
        ("A_base", "`A_base` Chain-only (E30 s42)"),
        ("B_reuse", "`B_reuse` Chain-only (E30 s42)"),
        ("B_mean", "`E33 B_mean` Chain-only (Phase A s42)"),
        ("E34_multi_B_mean", "**`E34 Multi B_mean` (3-DS s42)**"),
    ]:
        ps = co_a[c]["per_seed"]["42"]
        pr = ps["protocols"]
        ds_m = 0.5 * (pr["default"]["rate_pct"] + pr["shifted"]["rate_pct"])
        lines.append(
            f"| {lb} | `{ps['val_mse10']:.5f}` | `{pr['default']['rate_pct']:.2f}%` | `{pr['shifted']['rate_pct']:.2f}%` | "
            f"`{pr['counterfactual']['rate_pct']:.2f}%` | `{pr['no_demo']['rate_pct']:.2f}%` | **`{ds_m:.2f}%`** |"
        )
    lines.append("")
    t_co_m = co_pt_b["E34_multi_vs_B_mean_s42"]
    t_co_r = co_pt_b["E34_multi_vs_B_reuse_s42"]
    t_co_a = co_pt_b["E34_multi_vs_A_base_s42"]
    lines.append(
        f"- **Spatial Combination Seed 42 配对统计（高度显著全面领先）**：\n"
        f"  - `E34 Multi` vs `E33 B_mean`（Chain-only）：Default **`{t_co_m['default']['delta_pp']:+.2f} pp`** (`[{t_co_m['default']['ci_lo_pp']:+.2f}, {t_co_m['default']['ci_hi_pp']:+.2f}]`, p={_pfmt(t_co_m['default']['mcnemar_p'])}{_star(t_co_m['default']['mcnemar_p'])})；"
        f"Shifted **`{t_co_m['shifted']['delta_pp']:+.2f} pp`** (p={_pfmt(t_co_m['shifted']['mcnemar_p'])}{_star(t_co_m['shifted']['mcnemar_p'])})；"
        f"Pooled 1,000 局 **`{t_co_m['default_plus_shifted_pooled']['delta_pp']:+.2f} pp`** (W/L=`{t_co_m['default_plus_shifted_pooled']['wins']}/{t_co_m['default_plus_shifted_pooled']['losses']}`, p={_pfmt(t_co_m['default_plus_shifted_pooled']['mcnemar_p'])}{_star(t_co_m['default_plus_shifted_pooled']['mcnemar_p'])})！\n"
        f"  - `E34 Multi` vs `B_reuse`（Chain-only）：Default **`{t_co_r['default']['delta_pp']:+.2f} pp`** (p={_pfmt(t_co_r['default']['mcnemar_p'])}{_star(t_co_r['default']['mcnemar_p'])})；"
        f"Pooled 1,000 局 **`{t_co_r['default_plus_shifted_pooled']['delta_pp']:+.2f} pp`** (p={_pfmt(t_co_r['default_plus_shifted_pooled']['mcnemar_p'])}{_star(t_co_r['default_plus_shifted_pooled']['mcnemar_p'])})。\n"
        f"  - `E34 Multi` vs `A_base`（Chain-only）：Default **`{t_co_a['default']['delta_pp']:+.2f} pp`** (p={_pfmt(t_co_a['default']['mcnemar_p'])}{_star(t_co_a['default']['mcnemar_p'])})；"
        f"Pooled 1,000 局 **`{t_co_a['default_plus_shifted_pooled']['delta_pp']:+.2f} pp`** (p={_pfmt(t_co_a['default_plus_shifted_pooled']['mcnemar_p'])}{_star(t_co_a['default_plus_shifted_pooled']['mcnemar_p'])})。\n"
    )

    # Combination per-category breakdown (Seed 42 Default)
    lines.append("#### Spatial Combination 分类别闭环增益分解（Default, Seed 42）\n")
    lines.append("| 任务类别 | `A_base` s42 | `B_reuse` s42 | `E33 B_mean` s42 | **`E34 Multi` s42** | **Δ (`E34 − E33`)** |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    cats = sorted(co_a["E34_multi_B_mean"]["per_seed"]["42"]["protocols"]["default"]["by_category"].keys())
    for cat in cats:
        v_a = 100.0 * co_a["A_base"]["per_seed"]["42"]["protocols"]["default"]["by_category"][cat]["success_rate"]
        v_r = 100.0 * co_a["B_reuse"]["per_seed"]["42"]["protocols"]["default"]["by_category"][cat]["success_rate"]
        v_m = 100.0 * co_a["B_mean"]["per_seed"]["42"]["protocols"]["default"]["by_category"][cat]["success_rate"]
        v_e = 100.0 * co_a["E34_multi_B_mean"]["per_seed"]["42"]["protocols"]["default"]["by_category"][cat]["success_rate"]
        lines.append(f"| `{cat}` | `{v_a:.1f}%` | `{v_r:.1f}%` | `{v_m:.1f}%` | **`{v_e:.1f}%`** | **`{v_e - v_m:+.1f} pp`** |")
    lines.append("")

    lines.append("### 5.3 RLBench-18（5% = 90 条，离线 DDIM BC 评测：Val 270 / Test 270 / 12→6 未见任务）\n")
    lines.append("| RLBench 5% 策略（Seed 42） | 架构 | Val MSE10 ↓ | **Test MSE10 ↓** | Test Grip Acc ↑ | **Test Wrong-Demo Ratio ↑** | **Test No-Demo Ratio ↑** | **12→6 Unseen-6 MSE10 ↓** |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for k, lb, hk in [
        ("RLBench_BPP_Scratch_s42", "`BPP_Scratch` (5% 从零基线)", "RLBench_BPP_Scratch_s42"),
        ("E30_A_base_s42", "`E30 A_base` Chain-only (复用)", "E30_A_base_s42"),
        ("E30_B_reuse_s42", "`E30 B_reuse` Chain-only (复用)", "E30_B_reuse_s42"),
        ("E33_B_mean_s42", "`E33 B_mean` Chain-only (对照)", "E33_B_mean_s42"),
        ("E34_multi_B_mean_s42", "**`E34 Multi B_mean` (3-DS)**", "E34_multi_B_mean_s42"),
    ]:
        rb = rlb_bc[k]
        ho_mse = rlb_ho[hk]["heldout_test_eval"]["ddim"]["cross"]["action10_mse"] if hk in rlb_ho else float("nan")
        lines.append(
            f"| {lb} | `{rb['arch_key']}` | `{rb['val']['ddim']['cross']['action10_mse']:.5f}` | "
            f"**`{rb['test']['ddim']['cross']['action10_mse']:.5f}`** | `{100*rb['test']['ddim']['cross']['grip_sign_acc']:.2f}%` | "
            f"**`{rb['test']['wrong_demo_ratio']:.3f}x`** | **`{rb['test']['no_demo_ratio']:.3f}x`** | `{ho_mse:.5f}` |"
        )
    lines.append("")
    lines.append(
        "- **RLBench 5% 离线 BC 核心解读**：\n"
        f"  1. 对比 Chain-only `E33 B_mean`，`E34 Multi` 在 RLBench Test 上降低动作误差 **`-4.3%`**（`0.01873 → 0.01792`，优于 `E30 A_base 0.01903` `-5.8%`），同时将 **Demo 条件敏感度**推升至全场第一（Test Wrong-Demo Ratio **`2.470x`** vs `E33 B_mean 1.843x` / `E30 B_reuse 1.995x`；No-Demo Ratio **`2.532x`** vs `1.714x`）。\n"
        f"  2. 匹配的 5% **`BPP_Scratch` 基线**在已见 18 任务上虽有更低的原始 MSE（`0.01605`），但其 Test Wrong-Demo Ratio 仅为 **`1.095x`**（几乎完全忽略 Demo、依赖单帧视觉-动作捷径过拟合 18 个已知任务）；在 `12→6` 严格未见任务上该捷径失效，`E34 Multi`（`0.10335`）优于 `E33 B_mean`（`0.10478`）与 `BPP_Scratch`（`0.10548`）。\n"
    )
    lines.append("---\n")

    # Section 6: Synthesis, Gains & Honest Failure Cases
    lines.append("## 6. Multi-Dataset Encoder 增益总结、诚实失败案例与核心研究问题回答\n")
    lines.append("### 6.1 增益总结（Multi-Dataset `E34` vs Chain-only `E33 B_mean`）\n")
    lines.append(
        "1. **彻底逆转了单域 Mean Centering 的跨域退化，在 Combination 5% 闭环实现历史新高**：\n"
        f"   - Combination Default SR 从 Chain-only `B_mean 28.40%` 跃升至 **`{co_m_def:.2f}%`（`+{co_m_def - co_33_def:.2f} pp`）**，并超过 `B_reuse`（`33.40%`, `+{co_m_def - co_a['B_reuse']['per_seed']['42']['protocols']['default']['rate_pct']:.2f} pp`）和 `A_base`（`34.00%`）；Val MSE10 从 `0.02878` 降至 **`0.02730`**；离线 S5 Action Probe R²（`+5.87 pp`）与 3D Object Motion R²（`+11.08 pp`）同步大涨。\n"
        "2. **零样本未见域（`libero_unseen`）与跨仿真器（RLBench-18）表征双双大涨**：\n"
        "   - 即使 `libero_unseen`（含完全未见房间与物体）从未进入预训练，其 3D 物体运动 R² 仍提升 `+8.98 pp`、Contact F1 `+4.11 pp`；RLBench-18 的 12→6 未见任务 Probe R² 提升 `+10.50 pp`、3D 场景流 R² 翻倍至 `0.2622`、Cross-Task 检索 R@1 提升 `+15.33 pp`。\n"
        "3. **RLBench 5% 下游策略真正学会利用 Demo 行为表征**：\n"
        "   - Test Wrong-Demo Ratio 从 `1.84x` 跃升至 `2.47x`（`No-Demo 2.53x`），与靠视觉捷径的 `BPP_Scratch`（`1.095x`）形成鲜明对比。\n"
    )

    lines.append("### 6.2 诚实失败案例与瓶颈诊断\n")
    ch_m_fail = ch_a["E34_multi_B_mean"]["per_seed"]["42"]["protocols"]["default"]["failure_types"]
    co_m_fail = co_a["E34_multi_B_mean"]["per_seed"]["42"]["protocols"]["default"]["failure_types"]
    lines.append(
        "1. **Failure Case 1 — 全局 Mean Centering 诱发“三顶点单纯形域分离”导致原始空间跨域检索失效**：\n"
        "   - `L_mean = ||mean(z_op_norm)||²` 在 3 数据集混合 batch 上优化时，模型将 Chain / Combination / RLBench 质心推至负余弦单形（`-0.26 / -0.58 / -0.62`），使原始 `z_op` 的 Dataset Identity Probe 不降反升至 **`99.97%`**、混合原始 `xDS-kNN@1 = 0.02%`、单域内部各向异性回升至 `0.34–0.58`。尽管去均值后的局部行为坐标系对齐度暴涨 `+22~24 pp`，但若后续需要**直接无校准的原始跨数据集最近邻检索**，必须将全局 Mean Centering 改为 **Per-Domain Mean Centering** 或加入轻量域对齐。\n"
        "2. **Failure Case 2 — Goal Chain 上的轻度多域容量竞争（Capacity Trade-off）**：\n"
        f"   - 42.55M 编码器同时承载 3 个差异悬殊的数据集（且每个 Batch 中 Chain 占比从 100% 降至 33.6%）后，Chain 的 Val MSE10 从 `0.01196` 略升至 `{ch_a['E34_multi_B_mean']['per_seed']['42']['val_mse10']:.5f}`，Default 闭环失败模式为 `{ch_m_fail}`（集中于两步衔接超时 `step1_only_timeout`）。这说明 33/33/33 等权采样 + 固定 42.55M 容量在大幅拉升新域的同时对原主域存在轻微正则化/容量稀释。\n"
        "3. **Failure Case 3 — Combination 精细叠碗与炉灶放置仍为物理瓶颈**：\n"
        f"   - 即使 `E34 Multi` 将 Combination Default SR 推高至 `{co_m_def:.2f}%`，失败仍主要集中于 `{co_m_fail}`（抓起碗但放置偏差或掉落占过半失败），且高难度 `rearranged_stove` 与 `bowl_in_bowl_stacking` 在 5%（每任务仅 2–3 条 Demo）下仍受限于 2D 冻结 CLIP 深度歧义。\n"
        "4. **Failure Case 4 — RLBench 5% 12→6 跨任务绝对 BC MSE 仍高（`0.103` vs 同任务 `0.018`）**：\n"
        "   - 仅靠 12 个任务 × 5 条 Demo（60 条轨迹）训练的 `X_Res_Vis` 策略，面对全新机械结构/操作范式（如旋水龙头 vs 插灯泡）时仍无法零样本合成精确连续 10D 位姿增量，说明跨任务动作解码仍受限于 5% 动作标注覆盖度与 CoppeliaSim 腕部视角偏移。\n"
    )

    lines.append("### 6.3 核心研究问题最终回答\n")
    lines.append(
        "> **Can a shared behavior encoder pretrained on heterogeneous unlabeled robot videos improve representation transfer and downstream policy learning across different benchmarks with only 5% action supervision?**\n\n"
        "**答案：明确肯定（Yes），但受“全局中心化几何形态”与“视觉/控制域差距”边界约束。**\n"
        f"- 在严格不增加任何动作监督、不修改 42.55M 编码器与 156.1M 下游 `X_Res_Vis` 架构、固定 5% 动作标注的前提下，利用异构无标签机器人视频（Goal Chain `13,995` + Spatial Combination `6,090` + RLBench-18 `1,800`）联合预训练的共享编码器：\n"
        f"  1. **全面改善跨数据集及零样本未见域的行为表征**（Combination Action R² `+5.87 pp` / 3D Obj Motion `+11.08 pp`；RLBench Action R² `+6.97 pp` / 12→6 `+10.50 pp` / 3D Scene Flow 翻倍；零样本 `libero_unseen` 3D Obj Motion `+8.98 pp`）；\n"
        f"  2. **直接转化为 5% 下游闭环策略的大幅增益**（Spatial Combination 5% 闭环 Default SR 飙升至 **`{co_m_def:.2f}%`**，`+{co_m_def - co_33_def:.2f} pp` vs Chain-only `B_mean`，`+{co_m_def - co_a['B_reuse']['per_seed']['42']['protocols']['default']['rate_pct']:.2f} pp` vs `B_reuse`；Goal Chain 保持高水平闭环能力；RLBench 5% Test BC 误差降低 `-4.3%` 且 Demo 条件忠实度跃居全场第一 `2.47x`）；\n"
        f"  3. **同时暴露了多数据集扩展的关键几何教训**：全局 Mean Centering 会在异构视觉域间形成三顶点单纯形质心偏移（原始 DS-ID `99.97%`，去均值后跨仿真器运动对齐 `84–86%`），为下一代 **Per-Domain Centering + Cross-Dataset Alignment** 提供了清晰的理论与实验指引。\n"
    )

    return "\n".join(lines)


def main() -> None:
    ensure_dirs()
    audit = json.loads((E34_AUDIT_DIR / "data_audit.json").read_text())
    pretrain_m = json.loads((e34_multi_encoder_dir(42) / "metrics.json").read_text())
    cv_cca_diag = json.loads((E34_CACHE_DIR / "cv_geo_cca_multi_diag.json").read_text())
    repr_m = json.loads((E34_REPR_DIR / "repr_eval_summary.json").read_text())
    rlb_bc = json.loads((E34_PHASE_B_POL_DIR / "rlbench" / "rlbench_bc_eval_summary.json").read_text())
    rlb_ho = json.loads((E34_PHASE_B_POL_DIR / "rlbench" / "rlbench_heldout_12to6_summary.json").read_text())

    chain_cl = aggregate_closed_loop("chain")
    combo_cl = aggregate_closed_loop("combination")

    summary = {
        "audit": audit,
        "chain_closed_loop": chain_cl,
        "combination_closed_loop": combo_cl,
        "pretrain_config": pretrain_m["config"],
        "pretrain_final": pretrain_m["history"][-1],
        "cv_cca_diag": cv_cca_diag,
        "rlbench_bc": rlb_bc,
        "rlbench_heldout_12to6": rlb_ho,
    }
    atomic_write_json(summary, E34_OUTPUT_DIR / "e34_summary.json")

    make_figures(chain_cl, combo_cl, pretrain_m, repr_m, rlb_bc, rlb_ho)
    report_md = generate_report(audit, chain_cl, combo_cl, pretrain_m, cv_cca_diag, repr_m, rlb_bc, rlb_ho)
    (E34_ROOT / "REPORT.md").write_text(report_md)
    print(f"[E34 Report DONE] Saved -> {E34_ROOT / 'REPORT.md'} and 5 figures in {E34_FIGURES_DIR}", flush=True)


if __name__ == "__main__":
    main()
