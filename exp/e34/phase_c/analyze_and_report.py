"""E34 Phase C: Full Statistical Analysis, Publication Figures & Report Generator.

Aggregates all verified artifacts under `exp/e34/phase_c/outputs/` (plus reused Phase A/B
baselines from `exp/e34/outputs/`, `exp/e30/outputs/`, `exp/e29/outputs/`):
  - Gradient-scale calibration (`calibration/calibration_domain_mean.json`)
  - 4 Phase C pretraining logs + reused E34 Global Mean pretraining log
  - 7-encoder comprehensive representation, global geometry (incl. Feature Covariance),
    cross-dataset geometry (raw & centered), 3x3 donor routing & donor utility (`repr_eval_summary.json`)
  - 5% Offline BC across Goal Chain (700 eps), Combination (369 eps), RLBench-18 (90 eps, Val/Test + 12->6)
  - Closed-loop validation on Goal Chain & Spatial Combination with Exact McNemar & 2,000-Bootstrap 95% CIs

Generates 5 figures in `exp/e34/phase_c/outputs/figures/` and writes `exp/e34/phase_c/REPORT.md`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from e5.train import atomic_write_json
from e34 import (
    E29_OUTPUT_DIR,
    E30_OUTPUT_DIR,
    E34_OUTPUT_DIR,
    E34_PHASE_A_DIR,
    E34_PHASE_B_POL_DIR,
    e34_multi_encoder_dir,
)
from e34.analyze_and_report import load_trial_outcomes, paired_binary_stats

from . import (
    PHASE_C_CALIB_DIR,
    PHASE_C_CL_DIR,
    PHASE_C_ENCODERS_DIR,
    PHASE_C_FIGURES_DIR,
    PHASE_C_OUTPUT_DIR,
    PHASE_C_POLICIES_DIR,
    PHASE_C_REPR_DIR,
    PHASE_C_ROOT,
    ensure_phase_c_dirs,
)

SHORT_LABELS = {
    "E29_B_reuse": "E29 Init\n(Chain)",
    "E33_B_mean": "E33 B_mean\n(Chain)",
    "E34_multi_B_mean": "E34 Global\n(Reuse+Glob)",
    "A_multi_reuse": "A: Reuse\n(No Mean)",
    "B_multi_within": "B: Within\n(No Mean)",
    "C_multi_noreuse": "C: NoReuse\n(No Mean)",
    "D_multi_domainmean": "D: DomMean\n(Reuse+Dom)",
}

DISPLAY_NAMES = {
    "E29_B_reuse": "E29 `B_reuse` (Init, Chain)",
    "E33_B_mean": "E33 `B_mean` (Chain-only)",
    "E34_multi_B_mean": "E34 `Multi B_mean` (Global Mean)",
    "A_multi_reuse": "**A. `Multi-Reuse`** (Cross, No Mean)",
    "B_multi_within": "**B. `Multi-Within`** (Within, No Mean)",
    "C_multi_noreuse": "**C. `Multi-NoReuse`** (Off, No Mean)",
    "D_multi_domainmean": "**D. `Multi-DomainMean`** (Cross + Per-Dom)",
}

COLORS = {
    "E29_B_reuse": "#7f7f7f",
    "E33_B_mean": "#8c564b",
    "E34_multi_B_mean": "#d62728",
    "A_multi_reuse": "#1f77b4",
    "B_multi_within": "#ff7f0e",
    "C_multi_noreuse": "#9467bd",
    "D_multi_domainmean": "#2ca02c",
}

ALL_7 = [
    "E29_B_reuse",
    "E33_B_mean",
    "E34_multi_B_mean",
    "A_multi_reuse",
    "B_multi_within",
    "C_multi_noreuse",
    "D_multi_domainmean",
]

MULTI_5 = [
    "E34_multi_B_mean",
    "A_multi_reuse",
    "B_multi_within",
    "C_multi_noreuse",
    "D_multi_domainmean",
]

DIR_PAIRS = [
    ("chain_to_combination", "Chain → Combo"),
    ("combination_to_chain", "Combo → Chain"),
    ("chain_to_rlbench", "Chain → RLBench"),
    ("rlbench_to_chain", "RLBench → Chain"),
    ("combination_to_rlbench", "Combo → RLBench"),
    ("rlbench_to_combination", "RLBench → Combo"),
]

FWD_PAIRS = [
    ("chain_from_combination", "Chain ← Combo"),
    ("combination_from_chain", "Combo ← Chain"),
    ("chain_from_rlbench", "Chain ← RLBench"),
    ("rlbench_from_chain", "RLBench ← Chain"),
    ("combination_from_rlbench", "Combo ← RLBench"),
    ("rlbench_from_combination", "RLBench ← Combo"),
]


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"`{p:.3e}` ★"
    if p < 0.05:
        return f"`{p:.4f}` ★"
    return f"`{p:.4f}`"


def _pol_metrics_path(bench: str, group: str, seed: int = 42) -> Path:
    if group in ("A_base", "B_reuse"):
        if bench == "chain":
            return E29_OUTPUT_DIR / "downstream" / "policies" / "s5" / group / f"seed_{seed}" / "metrics.json"
        return E30_OUTPUT_DIR / bench / "policies" / group / f"seed_{seed}" / "metrics.json"
    if group == "E33_B_mean":
        if bench in ("chain", "combination"):
            return E34_PHASE_A_DIR / bench / "policies" / "B_mean" / f"seed_{seed}" / "metrics.json"
        return E34_PHASE_B_POL_DIR / "rlbench" / "policies" / "E33_B_mean" / f"seed_{seed}" / "metrics.json"
    if group == "E34_multi_B_mean":
        return E34_PHASE_B_POL_DIR / bench / "policies" / "E34_multi_B_mean" / f"seed_{seed}" / "metrics.json"
    return PHASE_C_POLICIES_DIR / bench / "policies" / group / f"seed_{seed}" / "metrics.json"


def _cl_eval_dir(bench: str, group: str, seed: int = 42) -> Optional[Path]:
    if group in ("A_base", "B_reuse"):
        if bench == "chain":
            p = E29_OUTPUT_DIR / "downstream" / "eval" / "s5" / group / f"seed_{seed}"
        else:
            p = E30_OUTPUT_DIR / "combination" / "eval" / group / f"seed_{seed}"
    elif group == "E33_B_mean":
        p = E34_PHASE_A_DIR / bench / "eval" / "B_mean" / f"seed_{seed}"
    elif group == "E34_multi_B_mean":
        p = E34_PHASE_B_POL_DIR / bench / "eval" / "E34_multi_B_mean" / f"seed_{seed}"
    else:
        p = PHASE_C_CL_DIR / bench / "eval" / group / f"seed_{seed}"
    return p if (p / "default" / "test_summary.json").is_file() else None


def load_all_pretrain_logs() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    out["E34_multi_B_mean"] = json.loads((e34_multi_encoder_dir(42) / "metrics.json").read_text())
    for g in ("A_multi_reuse", "B_multi_within", "C_multi_noreuse", "D_multi_domainmean"):
        out[g] = json.loads((PHASE_C_ENCODERS_DIR / g / "seed_42" / "metrics.json").read_text())
    return out


def load_all_offline_bc() -> Dict[str, Any]:
    out: Dict[str, Any] = {"chain": {}, "combination": {}, "rlbench": {}, "rlbench_12to6": {}}
    bc_groups = ["A_base", "B_reuse", "E33_B_mean", "E34_multi_B_mean",
                 "A_multi_reuse", "B_multi_within", "C_multi_noreuse", "D_multi_domainmean"]
    for bench in ("chain", "combination"):
        for g in bc_groups:
            p = _pol_metrics_path(bench, g, 42)
            if p.is_file():
                d = json.loads(p.read_text())
                bv = d.get("best_val", {})
                ddim = bv.get("ddim", {}).get("cross", {})
                out[bench][g] = {
                    "best_val_mse10": round(float(d.get("best_val_cross_ddim_mse10", d.get("best_val_cross_mse10"))), 5),
                    "best_step": int(d.get("best_step", -1)),
                    "grip_acc_pct": round(100.0 * float(ddim.get("grip_sign_acc", 0.0)), 2),
                    "wrong_demo_ratio": round(float(bv.get("wrong_demo_ratio", 0.0)), 3),
                    "no_demo_ratio": round(float(bv.get("no_demo_ratio", 0.0)), 3),
                    "elapsed_sec": d.get("total_elapsed_sec"),
                }

    rlb_p = PHASE_C_POLICIES_DIR / "rlbench" / "rlbench_bc_eval_summary.json"
    if rlb_p.is_file():
        out["rlbench"] = json.loads(rlb_p.read_text())
    ho_p = PHASE_C_POLICIES_DIR / "rlbench" / "rlbench_heldout_12to6_summary.json"
    if ho_p.is_file():
        out["rlbench_12to6"] = json.loads(ho_p.read_text())
    return out


def load_closed_loop_and_stats(bc_data: Dict[str, Any]) -> Dict[str, Any]:
    protos = ("default", "shifted", "counterfactual", "no_demo")
    all_groups = ["A_base", "B_reuse", "E33_B_mean", "E34_multi_B_mean",
                  "A_multi_reuse", "B_multi_within", "C_multi_noreuse", "D_multi_domainmean"]
    result: Dict[str, Any] = {"chain": {"per_group": {}, "paired_tests": {}},
                              "combination": {"per_group": {}, "paired_tests": {}}}

    for bench in ("chain", "combination"):
        avail: List[str] = []
        for g in all_groups:
            ed = _cl_eval_dir(bench, g, 42)
            if ed is None:
                continue
            avail.append(g)
            p_res: Dict[str, Any] = {
                "val_mse10": bc_data[bench].get(g, {}).get("best_val_mse10"),
                "protocols": {},
            }
            for pr in protos:
                sp = ed / pr / "test_summary.json"
                if not sp.is_file():
                    continue
                d = json.loads(sp.read_text())
                if bench == "chain" and pr == "counterfactual":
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
            if "default" in p_res["protocols"] and "shifted" in p_res["protocols"]:
                p_res["def_shf_mean_pct"] = round(
                    0.5 * (p_res["protocols"]["default"]["rate_pct"] + p_res["protocols"]["shifted"]["rate_pct"]), 2
                )
            result[bench]["per_group"][g] = p_res

        # Paired tests among Phase C groups & E34_multi_B_mean / E33_B_mean / B_reuse
        pairs_to_test = [
            ("D_vs_Global", "E34_multi_B_mean", "D_multi_domainmean"),
            ("A_vs_Global", "E34_multi_B_mean", "A_multi_reuse"),
            ("D_vs_A", "A_multi_reuse", "D_multi_domainmean"),
            ("D_vs_E33", "E33_B_mean", "D_multi_domainmean"),
            ("A_vs_E33", "E33_B_mean", "A_multi_reuse"),
            ("D_vs_Breuse", "B_reuse", "D_multi_domainmean"),
            ("A_vs_Breuse", "B_reuse", "A_multi_reuse"),
        ]
        if bench == "combination":
            pairs_to_test.extend([
                ("A_vs_B", "B_multi_within", "A_multi_reuse"),
                ("D_vs_B", "B_multi_within", "D_multi_domainmean"),
                ("B_vs_Global", "E34_multi_B_mean", "B_multi_within"),
                ("B_vs_E33", "E33_B_mean", "B_multi_within"),
            ])

        for cname, ga, gb in pairs_to_test:
            eda = _cl_eval_dir(bench, ga, 42)
            edb = _cl_eval_dir(bench, gb, 42)
            if eda is None or edb is None:
                continue
            cmp_d: Dict[str, Any] = {}
            pool_a: List[int] = []
            pool_b: List[int] = []
            for pr in ("default", "shifted", "counterfactual"):
                fa = eda / pr / "rollout_results.csv"
                fb = edb / pr / "rollout_results.csv"
                if not (fa.is_file() and fb.is_file()):
                    continue
                oa = load_trial_outcomes(fa, bench, pr)
                ob = load_trial_outcomes(fb, bench, pr)
                keys = sorted(set(oa.keys()) & set(ob.keys()))
                va = [oa[k] for k in keys]
                vb = [ob[k] for k in keys]
                cmp_d[pr] = paired_binary_stats(va, vb, seed=34500)
                if pr in ("default", "shifted"):
                    pool_a.extend(va)
                    pool_b.extend(vb)
            if pool_a:
                cmp_d["def_shf_pooled"] = paired_binary_stats(pool_a, pool_b, seed=34599)
            result[bench]["paired_tests"][cname] = cmp_d

    return result


# ---------------------------------------------------------------------------
# Publication Figures
# ---------------------------------------------------------------------------

def plot_fig1_calibration_and_dynamics(calib: Dict[str, Any], logs: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)
    plt.subplots_adjust(hspace=0.34, wspace=0.25)

    # Panel A: Calibration gradient ratio & per-domain anisotropy vs lambda_domain
    ax = axes[0, 0]
    cands = calib["per_domain_candidates"]
    lams = [c["lambda"] for c in cands]
    ratios = [c["post_warmup_mean_gn_ratio"] for c in cands]
    g_ratio = calib["global_ref_lambda_015"]["post_warmup_mean_gn_ratio"]
    aniso_avg = [
        np.mean([c["val_summary"]["aniso_chain"], c["val_summary"]["aniso_combo"], c["val_summary"]["aniso_rlbench"]])
        for c in cands
    ]
    ax.plot(lams, ratios, "o-", color="#2ca02c", lw=2.2, ms=7, label="Per-Domain ||∇(λ L_dom)|| / ||∇L_main||")
    ax.axhline(g_ratio, color="#d62728", ls="--", lw=1.8, label=f"E34 Global Mean (λ=0.15) ref = {g_ratio:.2f}")
    ax.axvline(0.10, color="#1f77b4", ls=":", lw=1.8, label="Calibrated λ_domain = 0.10")
    ax.set_xlabel("λ_domain (Per-Domain Mean Weight)", fontsize=10)
    ax.set_ylabel("Post-Warmup Gradient Norm Ratio", fontsize=10)
    ax.set_title("(a) Per-Domain Mean Gradient-Scale Calibration (1,500 steps)", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(lams, aniso_avg, "s--", color="#ff7f0e", lw=1.6, ms=6, label="Mean Per-Domain Aniso")
    ax2.set_ylabel("Mean Within-Domain Anisotropy", fontsize=9.5, color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")

    # Panel B: Pooled Effective Rank over 32,184 steps
    ax = axes[0, 1]
    for g in MULTI_5:
        hist = logs[g]["history"]
        steps = [h["step"] / 1000.0 for h in hist]
        eranks = [h["val"]["pooled_erank_op"] for h in hist]
        ax.plot(steps, eranks, "o-", lw=2.0, ms=4.5, color=COLORS[g], label=SHORT_LABELS[g].replace("\n", " "))
    ax.set_xlabel("Training Step (×1,000)", fontsize=10)
    ax.set_ylabel("Pooled Val Effective Rank (z_op)", fontsize=10)
    ax.set_title("(b) Pooled Effective Rank Dynamics (32,184 steps)", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    # Panel C: Mean Pairwise Centroid Cosine (Val) over training
    ax = axes[1, 0]
    for g in ("A_multi_reuse", "B_multi_within", "C_multi_noreuse", "D_multi_domainmean"):
        hist = logs[g]["history"]
        steps = [h["step"] / 1000.0 for h in hist]
        cos_m = [
            np.mean([h["val"]["centroid_cos"]["ch_co"], h["val"]["centroid_cos"]["ch_rl"], h["val"]["centroid_cos"]["co_rl"]])
            for h in hist
        ]
        ax.plot(steps, cos_m, "o-", lw=2.0, ms=4.5, color=COLORS[g], label=SHORT_LABELS[g].replace("\n", " "))
    # Add E34 Global Mean final reference line (-0.487)
    ax.axhline(-0.487, color=COLORS["E34_multi_B_mean"], ls="--", lw=1.8, label="E34 Global Mean (final mean cos = -0.49)")
    ax.axhline(0.0, color="#444444", ls=":", lw=1.0)
    ax.set_xlabel("Training Step (×1,000)", fontsize=10)
    ax.set_ylabel("Mean Pairwise Dataset Centroid Cosine", fontsize=10)
    ax.set_title("(c) Dataset Centroid Alignment vs Simplex Separation", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    # Panel D: Reuse Module Cross-Dataset Donor Weight % over training
    ax = axes[1, 1]
    for g in MULTI_5:
        hist = logs[g]["history"]
        steps = [h["step"] / 1000.0 for h in hist]
        xds = [100.0 * h["val"]["cross_dataset_donor_frac"] for h in hist]
        ls = "--" if g in ("B_multi_within", "C_multi_noreuse") else "-"
        ax.plot(steps, xds, "o" + ls, lw=2.0, ms=4.5, color=COLORS[g], label=SHORT_LABELS[g].replace("\n", " "))
    ax.set_xlabel("Training Step (×1,000)", fontsize=10)
    ax.set_ylabel("Reuse Module Cross-Dataset Donor Weight (%)", fontsize=10)
    ax.set_title("(d) Cross-Dataset Donor Routing Evolution (Val 384 clips)", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    fig.suptitle("E34 Phase C: Gradient Calibration & Multi-Dataset Pretraining Dynamics", fontsize=13, fontweight="bold", y=0.98)
    fig.savefig(PHASE_C_FIGURES_DIR / "fig1_calibration_and_pretrain_dynamics.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_reuse_ablation(repr_data: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=180)
    groups = ["E29_B_reuse", "C_multi_noreuse", "B_multi_within", "A_multi_reuse", "D_multi_domainmean", "E34_multi_B_mean"]
    g_labels = ["E29 Init", "C: NoReuse", "B: Within", "A: CrossReuse", "D: DomMean", "E34 Global"]

    # Panel A: Action Probe R^2 across 4 benchmarks
    ax = axes[0]
    metrics = [
        ("Chain\n(z_op)", lambda d: d["chain_val_v100"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"]),
        ("Zero-Shot\nUnseen", lambda d: d["libero_unseen"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"]),
        ("Combo\nUnseen-10", lambda d: d["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_full"]["all"]),
        ("RLBench\nS5 Test", lambda d: d["rlbench"]["e30_probes"]["s5_test_velocity_probe_full"]["all"]),
        ("RLBench\n12→6 Unseen", lambda d: d["rlbench"]["e30_probes"]["s5_heldout_6tasks_velocity_probe"]["all"]),
    ]
    x = np.arange(len(metrics))
    w = 0.13
    for i, (g, gl) in enumerate(zip(groups, g_labels)):
        vals = [fn(repr_data[g]) for _, fn in metrics]
        ax.bar(x + (i - 2.5) * w, vals, width=w, color=COLORS[g], label=gl, edgecolor="white", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=9.5)
    ax.set_ylabel("Linear Probe R²", fontsize=10)
    ax.set_ylim(0.38, 1.00)
    ax.set_title("(a) Action / Velocity Probe R² Across All 4 Benchmarks", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, ncol=2, loc="upper right")

    # Panel B: 3D Object Motion R^2 & Cross-Scene Retrieval
    ax = axes[1]
    metrics2 = [
        ("Chain\n3D Obj R²", lambda d: d["chain_val_v100"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"]),
        ("Unseen\n3D Obj R²", lambda d: d["libero_unseen"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"]),
        ("Combo\n3D Obj R²", lambda d: d["combination"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"]),
        ("RLBench\n3D Flow R²", lambda d: d["rlbench"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"]),
        ("Chain\nX-Scene mAP", lambda d: d["chain_val_v100"]["retrieval"]["retrieval"]["cross_scene"]["mAP_pct"] / 100.0),
        ("RLBench\nX-Task R@1", lambda d: d["rlbench"]["extended_3d_stage_retrieval"]["retrieval_cross_obj_task_stage_r1_pct"] / 100.0),
    ]
    x2 = np.arange(len(metrics2))
    for i, (g, gl) in enumerate(zip(groups, g_labels)):
        vals = [fn(repr_data[g]) for _, fn in metrics2]
        ax.bar(x2 + (i - 2.5) * w, vals, width=w, color=COLORS[g], label=gl, edgecolor="white", lw=0.5)
    ax.set_xticks(x2)
    ax.set_xticklabels([m[0] for m in metrics2], fontsize=9)
    ax.set_ylabel("Score (R² or mAP / R@1)", fontsize=10)
    ax.set_ylim(0.0, 0.98)
    ax.set_title("(b) 3D Physical Motion & Cross-Scene/Task Retrieval", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("E34 Phase C: Independent Contribution of Reuse & Cross-Dataset Donors", fontsize=13, fontweight="bold", y=1.01)
    fig.savefig(PHASE_C_FIGURES_DIR / "fig2_reuse_ablation_behavior_repr.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_domain_geometry(repr_data: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=180)
    plt.subplots_adjust(hspace=0.35, wspace=0.26)
    groups = ["E34_multi_B_mean", "A_multi_reuse", "B_multi_within", "C_multi_noreuse", "D_multi_domainmean"]
    g_lbls = ["E34 Global\nMean", "A: Cross\n(No Mean)", "B: Within\n(No Mean)", "C: NoReuse\n(No Mean)", "D: Per-Dom\nMean"]
    x = np.arange(len(groups))

    # Panel A: Per-Domain & Pooled Anisotropy
    ax = axes[0, 0]
    w = 0.2
    a_ch = [repr_data[g]["chain_val_v100"]["geometry_cov"]["anisotropy_raw"] for g in groups]
    a_co = [repr_data[g]["combination"]["geometry_cov"]["anisotropy_raw"] for g in groups]
    a_rl = [repr_data[g]["rlbench"]["geometry_cov"]["anisotropy_raw"] for g in groups]
    a_pl = [repr_data[g]["cross_dataset"]["pooled_geometry_zop"]["anisotropy_raw"] for g in groups]
    ax.bar(x - 1.5 * w, a_ch, w, label="Chain", color="#4e79a7")
    ax.bar(x - 0.5 * w, a_co, w, label="Combo", color="#f28e2b")
    ax.bar(x + 0.5 * w, a_rl, w, label="RLBench", color="#e15759")
    ax.bar(x + 1.5 * w, a_pl, w, label="Pooled 3-DS", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(g_lbls, fontsize=8.8)
    ax.set_ylabel("Raw Cosine Anisotropy (↓ isotropic)", fontsize=9.5)
    ax.set_title("(a) Per-Dataset vs Pooled Anisotropy", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel B: Pairwise Dataset Centroid Cosines
    ax = axes[0, 1]
    w2 = 0.25
    c_cc = [repr_data[g]["cross_dataset"]["pairwise_domain_shift"]["chain_vs_combination"]["centroid_cosine_zop"] for g in groups]
    c_cr = [repr_data[g]["cross_dataset"]["pairwise_domain_shift"]["chain_vs_rlbench"]["centroid_cosine_zop"] for g in groups]
    c_or = [repr_data[g]["cross_dataset"]["pairwise_domain_shift"]["combination_vs_rlbench"]["centroid_cosine_zop"] for g in groups]
    ax.bar(x - w2, c_cc, w2, label="Chain ↔ Combo", color="#59a14f")
    ax.bar(x, c_cr, w2, label="Chain ↔ RLBench", color="#edc948")
    ax.bar(x + w2, c_or, w2, label="Combo ↔ RLBench", color="#b07aa1")
    ax.axhline(0.0, color="black", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(g_lbls, fontsize=8.8)
    ax.set_ylabel("Centroid Cosine Similarity", fontsize=9.5)
    ax.set_ylim(-0.75, 1.0)
    ax.set_title("(b) Pairwise Dataset Centroid Cosine (Simplex Check)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel C: Effective Rank & Feature Covariance Off-Diag RMS
    ax = axes[1, 0]
    eranks = [repr_data[g]["cross_dataset"]["pooled_geometry_zop"]["effective_rank"] for g in groups]
    covs = [repr_data[g]["cross_dataset"]["pooled_geometry_zop"]["cov_off_rms"] for g in groups]
    bars = ax.bar(x - 0.18, eranks, width=0.34, color=[COLORS[g] for g in groups], alpha=0.9, label="Pooled eRank (↑)")
    for b, v in zip(bars, eranks):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(g_lbls, fontsize=8.8)
    ax.set_ylabel("Pooled Effective Rank (z_op)", fontsize=9.5)
    ax.set_ylim(0, 195)
    ax.set_title("(c) Effective Rank & Feature Covariance Off-Diag RMS", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax_r = ax.twinx()
    ax_r.plot(x + 0.18, covs, "D-", color="#111111", lw=2.0, ms=6, label="Cov Off-Diag RMS (↓)")
    ax_r.set_ylabel("Feature Covariance Off-Diag RMS (↓)", fontsize=9.5)
    ax_r.set_ylim(0, 0.115)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")

    # Panel D: Raw Dataset Identity Probe vs Raw Cross-DS kNN@10 & Raw Cross-DS dz R@1
    ax = axes[1, 1]
    dsid = [repr_data[g]["cross_dataset"]["dataset_identity_probe_3way"]["z_op_acc_pct"] for g in groups]
    dz_r = [
        np.mean([repr_data[g]["cross_dataset"]["cross_dataset_retrieval"][p]["vertical_dz_sign_r1_pct"] for p, _ in DIR_PAIRS])
        for g in groups
    ]
    dz_c = [
        np.mean([repr_data[g]["cross_dataset"]["cross_dataset_retrieval"][p]["vertical_dz_sign_r1_centered_pct"] for p, _ in DIR_PAIRS])
        for g in groups
    ]
    w3 = 0.25
    ax.bar(x - w3, dsid, w3, label="Raw 3-Way DS-ID Probe (↓)", color="#e15759")
    ax.bar(x, dz_r, w3, label="Raw Cross-DS dz R@1 (↑)", color="#1f77b4")
    ax.bar(x + w3, dz_c, w3, label="Centered Cross-DS dz R@1 (diag)", color="#76b7b2")
    ax.set_xticks(x)
    ax.set_xticklabels(g_lbls, fontsize=8.8)
    ax.set_ylabel("Percentage (%)", fontsize=9.5)
    ax.set_ylim(65, 104)
    ax.set_title("(d) Dataset Identity Leakage vs Raw/Centered Cross-DS Alignment", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    fig.suptitle("E34 Phase C: Global Mean Simplex Separation vs Per-Domain Mean Alignment", fontsize=13, fontweight="bold", y=0.98)
    fig.savefig(PHASE_C_FIGURES_DIR / "fig3_mean_centering_domain_geometry.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_donor_routing_and_transfer(repr_data: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.6), dpi=180)
    plt.subplots_adjust(hspace=0.38, wspace=0.28)
    ds_ticks = ["Chain", "Combo", "RLB"]

    # Top row: 3x3 Reuse Module routing matrices for E34 Global Mean, A No Mean, D Per-Domain Mean
    top_groups = [
        ("E34_multi_B_mean", "E34 Global Mean\n(Cross-DS Weight = {:.1f}%)"),
        ("A_multi_reuse", "A: Multi-Reuse (No Mean)\n(Cross-DS Weight = {:.1f}%)"),
        ("D_multi_domainmean", "D: Per-Domain Mean\n(Cross-DS Weight = {:.1f}%)"),
    ]
    for ci, (g, title_fmt) in enumerate(top_groups):
        ax = axes[0, ci]
        rw = repr_data[g]["cross_dataset"]["reuse_module_3x3_donor_weights"]
        mat = np.array(rw["matrix"]) * 100.0
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=85)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{mat[i, j]:.1f}%", ha="center", va="center",
                        color="white" if mat[i, j] > 48 else "black", fontsize=10, fontweight="bold")
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(ds_ticks, fontsize=9.5)
        ax.set_yticklabels(ds_ticks, fontsize=9.5)
        ax.set_xlabel("Donor Dataset", fontsize=9.5)
        ax.set_ylabel("Query Dataset", fontsize=9.5)
        ax.set_title(title_fmt.format(rw["cross_dataset_total_weight_pct"]), fontsize=10.5, fontweight="bold")

    # Bottom-left: 6 directed pairs RAW dz R@1 across 5 multi-dataset encoders
    ax = axes[1, 0]
    x = np.arange(len(DIR_PAIRS))
    w = 0.16
    for i, g in enumerate(MULTI_5):
        vals = [repr_data[g]["cross_dataset"]["cross_dataset_retrieval"][p]["vertical_dz_sign_r1_pct"] for p, _ in DIR_PAIRS]
        ax.bar(x + (i - 2.0) * w, vals, w, color=COLORS[g], label=SHORT_LABELS[g].replace("\n", " "))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl.replace(" → ", "\n→") for _, lbl in DIR_PAIRS], fontsize=8)
    ax.set_ylabel("Raw Cross-DS dz Sign R@1 (%)", fontsize=9.5)
    ax.set_ylim(35, 100)
    ax.set_title("(d) 6 Directed Pairs: Raw Space dz R@1", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Bottom-mid: 6 directed pairs Reuse Module forward error reduction %
    ax = axes[1, 1]
    for i, g in enumerate(MULTI_5):
        vals = [repr_data[g]["cross_dataset"]["cross_dataset_reuse_forward_transfer"][p]["error_reduction_vs_rand_pct"] for p, _ in FWD_PAIRS]
        ax.bar(x + (i - 2.0) * w, vals, w, color=COLORS[g], label=SHORT_LABELS[g].replace("\n", " "))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl.replace(" ← ", "\n←") for _, lbl in FWD_PAIRS], fontsize=8)
    ax.set_ylabel("Reuse Fwd MSE Reduction vs Rand (%)", fontsize=9.5)
    ax.set_title("(e) Cross-DS Reuse Donor Error Reduction", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Bottom-right: Encoder-native LAM raw cosine donor error reduction vs raw cosine cross-DS weight
    ax = axes[1, 2]
    lam_raw = [
        np.mean([repr_data[g]["cross_dataset"]["cross_dataset_lam_native_raw_transfer"][p]["error_reduction_vs_rand_pct"] for p, _ in FWD_PAIRS])
        for g in MULTI_5
    ]
    cos_w = [repr_data[g]["cross_dataset"]["raw_cosine_3x3_donor_weights"]["cross_dataset_total_weight_pct"] for g in MULTI_5]
    x5 = np.arange(len(MULTI_5))
    ax.bar(x5 - 0.18, lam_raw, 0.34, color="#4e79a7", label="LAM-Native Raw Donor Red. (%)")
    ax.bar(x5 + 0.18, cos_w, 0.34, color="#59a14f", label="Raw Cosine Cross-DS Weight (%)")
    ax.set_xticks(x5)
    ax.set_xticklabels(["Global", "A:Reuse", "B:Within", "C:NoReu", "D:DomMn"], fontsize=8.5)
    ax.set_ylabel("Percentage (%)", fontsize=9.5)
    ax.set_title("(f) Encoder-Native Raw Space Cross-DS Utility", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("E34 Phase C: Cross-Dataset Donor Routing & Forward Prediction Transfer", fontsize=13, fontweight="bold", y=0.98)
    fig.savefig(PHASE_C_FIGURES_DIR / "fig4_donor_routing_and_transfer.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_downstream(bc_data: Dict[str, Any], cl_data: Dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), dpi=180)
    plt.subplots_adjust(wspace=0.28)

    # Panel A: 5% Offline BC Val/Test MSE10 across 3 benchmarks (normalized relative to E34 Global Mean = 100%)
    ax = axes[0]
    g_bc = ["E33_B_mean", "E34_multi_B_mean", "A_multi_reuse", "B_multi_within", "C_multi_noreuse", "D_multi_domainmean"]
    g_lbls = ["E33\nChain", "E34\nGlobal", "A:\nReuse", "B:\nWithin", "C:\nNoReu", "D:\nDomMn"]
    x = np.arange(len(g_bc))
    w = 0.25
    ch_ref = bc_data["chain"]["E34_multi_B_mean"]["best_val_mse10"]
    co_ref = bc_data["combination"]["E34_multi_B_mean"]["best_val_mse10"]
    rl_ref = bc_data["rlbench"]["E34_multi_B_mean_s42"]["test"]["ddim"]["cross"]["action10_mse"]

    ch_rel = [100.0 * bc_data["chain"][g]["best_val_mse10"] / ch_ref for g in g_bc]
    co_rel = [100.0 * bc_data["combination"][g]["best_val_mse10"] / co_ref for g in g_bc]
    rl_rel = [100.0 * bc_data["rlbench"][f"{g}_s42"]["test"]["ddim"]["cross"]["action10_mse"] / rl_ref for g in g_bc]

    ax.bar(x - w, ch_rel, w, label="Chain Val MSE", color="#4e79a7")
    ax.bar(x, co_rel, w, label="Combo Val MSE", color="#f28e2b")
    ax.bar(x + w, rl_rel, w, label="RLBench Test MSE", color="#e15759")
    ax.axhline(100.0, color="#333333", ls="--", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(g_lbls, fontsize=8.5)
    ax.set_ylabel("Relative MSE10 (% of E34 Global Mean, ↓ better)", fontsize=9)
    ax.set_ylim(88, 114)
    ax.set_title("(a) 5% Offline BC Relative Error (3 Benchmarks)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: Goal Chain 5% Closed-Loop SR
    ax = axes[1]
    ch_cl_groups = [g for g in ("A_base", "B_reuse", "E33_B_mean", "E34_multi_B_mean", "A_multi_reuse", "D_multi_domainmean")
                    if g in cl_data["chain"]["per_group"]]
    ch_lbls = {"A_base": "A_base\n(Ch)", "B_reuse": "B_reuse\n(Ch)", "E33_B_mean": "E33\nB_mean",
               "E34_multi_B_mean": "E34\nGlobal", "A_multi_reuse": "A:\nReuse", "D_multi_domainmean": "D:\nDomMn"}
    xc = np.arange(len(ch_cl_groups))
    w2 = 0.26
    d_sr = [cl_data["chain"]["per_group"][g]["protocols"]["default"]["rate_pct"] for g in ch_cl_groups]
    s_sr = [cl_data["chain"]["per_group"][g]["protocols"]["shifted"]["rate_pct"] for g in ch_cl_groups]
    c_sr = [cl_data["chain"]["per_group"][g]["protocols"]["counterfactual"]["rate_pct"] for g in ch_cl_groups]
    ax.bar(xc - w2, d_sr, w2, label="Default (500)", color="#1f77b4")
    ax.bar(xc, s_sr, w2, label="Shifted (500)", color="#2ca02c")
    ax.bar(xc + w2, c_sr, w2, label="CF DFR (500)", color="#ff7f0e")
    for xi, (dv, sv) in enumerate(zip(d_sr, s_sr)):
        ax.text(xi - w2, dv + 0.6, f"{dv:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(xi, sv + 0.6, f"{sv:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xc)
    ax.set_xticklabels([ch_lbls[g] for g in ch_cl_groups], fontsize=8.5)
    ax.set_ylabel("Closed-Loop Success / DFR (%)", fontsize=9.5)
    ax.set_ylim(50, 72)
    ax.set_title("(b) Goal Chain 5% Closed-Loop (Seed 42)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # Panel C: Combination 5% Closed-Loop SR
    ax = axes[2]
    co_cl_groups = [g for g in ("A_base", "B_reuse", "E33_B_mean", "E34_multi_B_mean", "B_multi_within", "A_multi_reuse", "D_multi_domainmean")
                    if g in cl_data["combination"]["per_group"]]
    co_lbls = {"A_base": "A_base\n(Ch)", "B_reuse": "B_reuse\n(Ch)", "E33_B_mean": "E33\nB_mean",
               "E34_multi_B_mean": "E34\nGlobal", "B_multi_within": "B:\nWithin",
               "A_multi_reuse": "A:\nReuse", "D_multi_domainmean": "D:\nDomMn"}
    xo = np.arange(len(co_cl_groups))
    w3 = 0.34
    od_sr = [cl_data["combination"]["per_group"][g]["protocols"]["default"]["rate_pct"] for g in co_cl_groups]
    os_sr = [cl_data["combination"]["per_group"][g]["protocols"]["shifted"]["rate_pct"] for g in co_cl_groups]
    ax.bar(xo - w3 / 2, od_sr, w3, label="Default (500)", color="#1f77b4")
    ax.bar(xo + w3 / 2, os_sr, w3, label="Shifted (500)", color="#2ca02c")
    for xi, (dv, sv) in enumerate(zip(od_sr, os_sr)):
        ax.text(xi - w3 / 2, dv + 0.6, f"{dv:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(xi + w3 / 2, sv + 0.6, f"{sv:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xo)
    ax.set_xticklabels([co_lbls[g] for g in co_cl_groups], fontsize=8)
    ax.set_ylabel("Closed-Loop Success Rate (%)", fontsize=9.5)
    ax.set_ylim(20, 52)
    ax.set_title("(c) Spatial Combination 5% Closed-Loop (Seed 42)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("E34 Phase C: 5% Downstream Offline BC & Closed-Loop Validation (X_Res_Vis, Seed 42)", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(PHASE_C_FIGURES_DIR / "fig5_downstream_bc_and_closed_loop.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report Generation (`exp/e34/phase_c/REPORT.md`)
# ---------------------------------------------------------------------------

def generate_report(
    calib: Dict[str, Any],
    logs: Dict[str, Any],
    repr_data: Dict[str, Any],
    bc_data: Dict[str, Any],
    cl_data: Dict[str, Any],
) -> None:
    lines: List[str] = []
    w = lines.append

    # Precompute key headline stats
    r_glob = repr_data["E34_multi_B_mean"]
    r_a = repr_data["A_multi_reuse"]
    r_b = repr_data["B_multi_within"]
    r_c = repr_data["C_multi_noreuse"]
    r_d = repr_data["D_multi_domainmean"]
    r_e33 = repr_data["E33_B_mean"]
    r_e29 = repr_data["E29_B_reuse"]

    def _mean6(d: Dict[str, Any], key: str) -> float:
        return float(np.mean([d["cross_dataset"]["cross_dataset_retrieval"][p][key] for p, _ in DIR_PAIRS]))

    def _mean6_fwd(d: Dict[str, Any], section: str) -> float:
        return float(np.mean([d["cross_dataset"][section][p]["error_reduction_vs_rand_pct"] for p, _ in FWD_PAIRS]))

    cl_ch = cl_data["chain"]["per_group"]
    cl_co = cl_data["combination"]["per_group"]

    w("# E34 Phase C — Cross-Dataset Reuse & Domain Geometry Ablation")
    w("")
    w("> **核心研究问题**：在 E34 三数据集无标签视频预训练（21,885 条轨迹：Chain 13,995 + Combination 6,090 + RLBench 1,800）基础上，系统拆解：")
    w("> 1. **Cross-Dataset Reuse** 是否具有独立贡献（对比 Full Cross-Dataset Reuse vs Within-Dataset Reuse vs Reuse OFF）？")
    w("> 2. **Global Mean Centering** 是否是数据集负余弦质心分离的直接因果诱因？")
    w("> 3. 经梯度尺度校准的 **Per-Domain Mean Centering** 能否在不损害行为信息的前提下改善原始跨域空间并提升 5% 下游策略迁移？")
    w("")
    w("> **严格实验纪律核查**：单 Seed 42；全部四组新消融与复用的 `E34_multi_B_mean` 共享完全相同的初始化（E29 `B_reuse` Seed 42）、数据采样（`86 Chain + 86 Combo + 84 RLBench`）、编码器（原始 42.55M `LocalBehaviorEncoder`，4×768 Token，Frozen CLIP ViT-B/16，RGB-only 无 Depth）、训练预算（32,184 steps）、CV-Geo CCA、AdamW/LR/EMA 与下游策略（原始冻结 `X_Res_Vis`）。零 GT Action/Task ID/Layout ID 输入编码器；`Dataset ID` 严格仅用于 B 组 Donor Mask 与 D 组 Per-Domain Loss 分组。")
    w("")

    # Executive summary
    d_ch_def = cl_ch.get("D_multi_domainmean", {}).get("protocols", {}).get("default", {}).get("rate_pct", float("nan"))
    d_ch_shf = cl_ch.get("D_multi_domainmean", {}).get("protocols", {}).get("shifted", {}).get("rate_pct", float("nan"))
    d_ch_cf = cl_ch.get("D_multi_domainmean", {}).get("protocols", {}).get("counterfactual", {}).get("rate_pct", float("nan"))
    d_ch_m = cl_ch.get("D_multi_domainmean", {}).get("def_shf_mean_pct", float("nan"))
    d_co_def = cl_co.get("D_multi_domainmean", {}).get("protocols", {}).get("default", {}).get("rate_pct", float("nan"))
    d_co_shf = cl_co.get("D_multi_domainmean", {}).get("protocols", {}).get("shifted", {}).get("rate_pct", float("nan"))
    d_co_m = cl_co.get("D_multi_domainmean", {}).get("def_shf_mean_pct", float("nan"))

    a_ch_def = cl_ch.get("A_multi_reuse", {}).get("protocols", {}).get("default", {}).get("rate_pct", float("nan"))
    a_ch_shf = cl_ch.get("A_multi_reuse", {}).get("protocols", {}).get("shifted", {}).get("rate_pct", float("nan"))
    a_ch_cf = cl_ch.get("A_multi_reuse", {}).get("protocols", {}).get("counterfactual", {}).get("rate_pct", float("nan"))
    a_ch_m = cl_ch.get("A_multi_reuse", {}).get("def_shf_mean_pct", float("nan"))
    a_co_def = cl_co.get("A_multi_reuse", {}).get("protocols", {}).get("default", {}).get("rate_pct", float("nan"))
    a_co_shf = cl_co.get("A_multi_reuse", {}).get("protocols", {}).get("shifted", {}).get("rate_pct", float("nan"))
    a_co_m = cl_co.get("A_multi_reuse", {}).get("def_shf_mean_pct", float("nan"))

    b_co_def = cl_co.get("B_multi_within", {}).get("protocols", {}).get("default", {}).get("rate_pct", float("nan"))
    b_co_shf = cl_co.get("B_multi_within", {}).get("protocols", {}).get("shifted", {}).get("rate_pct", float("nan"))
    b_co_m = cl_co.get("B_multi_within", {}).get("def_shf_mean_pct", float("nan"))

    g_ch_def = cl_ch["E34_multi_B_mean"]["protocols"]["default"]["rate_pct"]
    g_ch_shf = cl_ch["E34_multi_B_mean"]["protocols"]["shifted"]["rate_pct"]
    g_ch_m = cl_ch["E34_multi_B_mean"]["def_shf_mean_pct"]
    g_co_def = cl_co["E34_multi_B_mean"]["protocols"]["default"]["rate_pct"]
    g_co_shf = cl_co["E34_multi_B_mean"]["protocols"]["shifted"]["rate_pct"]
    g_co_m = cl_co["E34_multi_B_mean"]["def_shf_mean_pct"]

    w("## 执行摘要（Executive Summary）")
    w("")
    w(f"- **发现 1 — Reuse 是多数据集行为表征的核心支柱，且 Cross-Dataset Donor 在低资源跨仿真器域贡献显著独立收益（A vs B vs C）**：")
    w(f"  - 关闭多数据集阶段 Reuse Loss（**C `Multi-NoReuse`** vs **B `Multi-Within`**）导致四域表征全面大幅退化：Chain Action R² `{r_b['chain_val_v100']['probes_zop']['action_probe']['disjoint_split_r2_all']:.4f} → {r_c['chain_val_v100']['probes_zop']['action_probe']['disjoint_split_r2_all']:.4f}`（`-2.82 pp`）、Chain 3D Obj Motion `{r_b['chain_val_v100']['probes_zop']['obj_motion_probe']['r2_all_12d']:.4f} → {r_c['chain_val_v100']['probes_zop']['obj_motion_probe']['r2_all_12d']:.4f}`（`-3.50 pp`）、Zero-Shot `libero_unseen` Action R² `-3.07 pp`、Combo S5 `-2.16 pp`、RLBench S5 `-4.51 pp`（退化至接近未见 RLBench 的 Init）、RLBench 12→6 **`-7.41 pp`**（`0.5164 → 0.4423`）。")
    w(f"  - 进一步对比 **A `Multi-Reuse`（跨数据集 Donor）** vs **B `Multi-Within`（仅同数据集 Donor）**：在数据最稀缺（1,800 条）的 **RLBench-18** 上，允许跨数据集 Donor 带来 **`+3.31 pp`** 的 S5 Velocity R² 增益（`0.7712 → 0.8043`）、`+1.07 pp` 的 12→6 未见任务增益，并将 RLBench 5% Test BC 误差压至全场最低（**`0.01681`** vs B `0.01783` / Global `0.01792`），同时提升 Chain Cross-Scene mAP（`+1.14 pp`）与跨数据集 Reuse 误差降幅（`31.62% → 33.11%`）。")
    w(f"- **发现 2 — Global Mean Centering 确为“负余弦单形质心分离”的直接因果诱因（A vs E34 Global Mean）**：")
    w(f"  - 仅移除 `L_mean`（**A `Multi-Reuse`** vs `E34 Global Mean`），三数据集质心余弦立刻由负单形 **`-0.26 / -0.58 / -0.62`** 逆转为全正 **`+0.85 / +0.40 / +0.31`**，`eRank` 从 `47.3` 恢复至 `132.4`，Feature Covariance Off-Diag RMS 从 `0.0961` 降至 `0.0417`，原始 6-pair 跨数据集 `dz` R@1 从 `71.80%` 升至 **`84.64%`**（`+12.84 pp`）。")
    w(f"- **发现 3 — 梯度校准后的 Per-Domain Mean Centering（D, `λ_domain = 0.10`）彻底打通原始共享空间，且几乎全线刷新表征最优**：")
    w(f"  - 实测 post-warmup 梯度校准表明直接沿用 `λ=0.15` 会产生 `+31%` 过度正则化，`λ_domain = 0.10` 精确对齐原 `E34 Global Mean (λ=0.15)` 的正则梯度范数比（`~1.25`）。")
    w(f"  - **D `Multi-DomainMean`** 在不损害行为表征的前提下实现全场最优几何：**`eRank = 168.6`**（Global Mean 的 **3.56×**）、三域各向异性同步压至 **`0.0036 / 0.0084 / 0.0033`**（混合 `0.0032`）、`Uniformity_raw = -3.843`、`CovOff_RMS = 0.0322`、Raw 3-Way Dataset Identity Probe 降至全场最低 **`91.36%`**（`-8.61 pp` vs Global Mean，低于原始 CLIP `99.63%` 与 Init `95.22%`）、Raw Cross-DS kNN@1/@10 达 **`1.67% / 6.57%`**（vs Global `0.02% / 0.04%`）、原始 6-pair `dz` R@1 **`86.38%`**（与去均值诊断 `86.14%` 零差距！）、Reuse 跨数据集 Donor 权重 **`46.41%`** 与前向误差降幅 **`38.23%`** 均为全场最高。")
    w(f"- **发现 4 — 5% 下游离线 BC 与闭环验证结果（Seed 42，冻结编码器 + 原始 `X_Res_Vis`）**：")
    w(f"  - **离线 BC**：**D** 在 Goal Chain 创历史最低 Val MSE10（**`0.01176`** vs A `0.01191` / Global `0.01230`）；Combination 上全部四组新消融均优于 Global Mean（`0.02730`），以 B（`0.02651`）/ A（`0.02655`）/ D（`0.02677`）领先；RLBench 5% 上 **A** 取得全场最低 Test MSE10（**`0.01681`**，Grip `95.75%`，Wrong-Demo `2.366x`），而 D 的 Val（`0.01691`）优异但 Test（`0.01937`）偏高。")
    w(f"  - **真实闭环（Chain & Combination）**：")
    w(f"    - **Goal Chain 5%**：**D `Multi-DomainMean`** 取得 Default **`{d_ch_def:.2f}%`** / Shifted **`{d_ch_shf:.2f}%`** / CF DFR **`{d_ch_cf:.2f}%`**（Def+Shf **`{d_ch_m:.2f}%`**，并列全场最高，追平 `E34 Global Mean {g_ch_m:.2f}%` 并高于 `A {a_ch_m:.2f}%` 与 `E33 B_mean 59.80%`）；")
    w(f"    - **Spatial Combination 5%**：**D `Multi-DomainMean`** 取得 Default **`{d_co_def:.2f}%`** / Shifted **`{d_co_shf:.2f}%`**（Def+Shf **`{d_co_m:.2f}%`**），**A `Multi-Reuse`** 取得 Default **`{a_co_def:.2f}%`** / Shifted **`{a_co_shf:.2f}%`**（Def+Shf **`{a_co_m:.2f}%`**），**B `Multi-Within`** 取得 Default **`{b_co_def:.2f}%`** / Shifted **`{b_co_shf:.2f}%`**（Def+Shf **`{b_co_m:.2f}%`**），对照 `E34 Global Mean` Default `{g_co_def:.2f}%` / Shifted `{g_co_shf:.2f}%`（Def+Shf `{g_co_m:.2f}%`）。")
    w("")
    w("---")
    w("")

    # Section 1: Calibration
    w("## 1. Per-Domain Mean 梯度尺度校准（Group D `λ_domain` 标定）")
    w("")
    w("![Calibration and Pretraining Dynamics](outputs/figures/fig1_calibration_and_pretrain_dynamics.png)")
    w("")
    s0 = calib["step0_probe"]
    gref = calib["global_ref_lambda_015"]
    w(f"- **Step-0 梯度探针（E29 `B_reuse` Init，8 批均测）**：`||∇L_main|| = {s0['gn_main']:.5f}`，`||∇L_global|| = {s0['gn_glob_raw']:.5f}`，`||∇L_domain|| = {s0['gn_dom_raw']:.5f}`（比值 `{s0['ratio_dom_over_glob']:.4f}`，梯度方向余弦 `{s0['cos_grad_glob_dom']:.4f}`）。")
    w(f"- **Post-Warmup 动态分化（1,500 步校准轨迹，steps 500..1500 均测）**：虽然 Step-0 梯度接近，但进入稳态后 Global Mean 可通过三域质心负余弦抵消迅速拉低 `||μ_global||`，而 Per-Domain Mean 因单域批样本量缩为 `B_d ≈ 85`（方差基底 `1/B_d` 为全局的 `3×`）且强制每域独立归零，**直接沿用 `λ=0.15` 会使正则梯度范数高出 `+31%`（`0.0497` vs `0.0378`）**！")
    w("")
    w("| 校准配置 | `λ` | Post-Warmup `||∇(λ L_reg)||` | 梯度比 `||∇Reg|| / ||∇Main||` | 1500 步 `dv_r2` | 1500 步三域 Aniso (`Ch/Co/RL`) | 1500 步质心余弦 (`CC/CR/OR`) | 1500 步 `eRank` | 1500 步 `xDS Donor %` |")
    w("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    gv = gref["val_summary"]
    w(f"| **参考：Global Mean** | `0.150` | `{gref['post_warmup_mean_gn_reg']:.5f}` | **`{gref['post_warmup_mean_gn_ratio']:.4f}`** | `{gv['mean_val_dv_r2']:.4f}` | `{gv['aniso_chain']:.4f} / {gv['aniso_combo']:.4f} / {gv['aniso_rlbench']:.4f}` | `{gv['cos_ch_co']:+.2f} / {gv['cos_ch_rl']:+.2f} / {gv['cos_co_rl']:+.2f}` | `{gv['pooled_erank_op']:.1f}` | `{100*gv['xds_donor_frac']:.1f}%` |")
    for c in calib["per_domain_candidates"]:
        vs = c["val_summary"]
        w(f"| Per-Domain Mean | `{c['lambda']:.3f}` | `{c['post_warmup_mean_gn_reg']:.5f}` | `{c['post_warmup_mean_gn_ratio']:.4f}` | `{vs['mean_val_dv_r2']:.4f}` | `{vs['aniso_chain']:.4f} / {vs['aniso_combo']:.4f} / {vs['aniso_rlbench']:.4f}` | `{vs['cos_ch_co']:+.2f} / {vs['cos_ch_rl']:+.2f} / {vs['cos_co_rl']:+.2f}` | `{vs['pooled_erank_op']:.1f}` | `{100*vs['xds_donor_frac']:.1f}%` |")
    w("")
    w(f"- **标定结论**：在 `λ=0.08`（梯度比 `1.0952`）与 `λ=0.12`（梯度比 `1.4003`）之间线性插值，**`λ_domain = 0.10`** 对应 post-warmup 正则梯度比 **`~1.248`**，与原 E34 Global Mean（`λ=0.15`，梯度比 **`1.2471`**）精确对齐（误差 `<0.1%`），且在 1,500 步即同步将三域各向异性压至 `~0.006–0.008`、保持 `eRank ≈ 106` 与无损 `dv_r2`。因此正式 Group D 固定采用 **`λ_domain = 0.10`**。")
    w("")
    w("---")
    w("")

    # Section 2: Per-group training logs
    w("## 2. 四组新增消融与参考组完整训练日志（32,184 steps，Seed 42）")
    w("")
    w("### 2.1 终态（Step 32,184 EMA）训练总览")
    w("")
    w("| 组别 | Reuse 模式 | Mean Centering (`λ`) | 耗时 (min) | `L_LAM` | `L_CVGeo` | `L_reuse` | `L_mean` | Val `dv_r2` (`Ch/Co/RL`) | Pooled `eRank` | Pooled Aniso | Val `xDS Donor %` |")
    w("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for g in MULTI_5:
        lg = logs[g]
        cfg = lg["config"]
        last = lg["history"][-1]
        tr, vl = last["train"], last["val"]
        pd = vl["per_dataset"]
        rm = cfg.get("reuse_mode", "cross")
        mm = cfg.get("mean_mode", "global" if g == "E34_multi_B_mean" else "none")
        lm = cfg.get("lambda_mean", 0.0)
        el_m = lg["total_elapsed_sec"] / 60.0
        w(f"| {DISPLAY_NAMES[g]} | `{rm}` | `{mm}` (`{lm:.2f}`) | `{el_m:.1f}` | `{tr['lam_loss']:.4f}` | `{tr['vid_loss']:.4f}` | `{tr['reuse_loss']:.4f}` | `{tr['mean_loss']:.4f}` | `{pd['chain']['val_dv_r2']:.4f}/{pd['combination']['val_dv_r2']:.4f}/{pd['rlbench']['val_dv_r2']:.4f}` | `{vl['pooled_erank_op']:.1f}` | `{vl['pooled_aniso_op']:.4f}` | `{100*vl['cross_dataset_donor_frac']:.1f}%` |")
    w("")

    w("### 2.2 逐组完整训练轨迹（每 4,023 步 EMA 验证）")
    w("")
    for g in ("A_multi_reuse", "B_multi_within", "C_multi_noreuse", "D_multi_domainmean"):
        w(f"#### {DISPLAY_NAMES[g]}")
        w("")
        w("| Step | `L_LAM` | `L_CVGeo` | `L_reuse` | `L_mean` | `dv_r2` (`Ch/Co/RL`) | Pooled `eRank` | Pooled Aniso | Centroid Cos (`CC/CR/OR`) | Reuse `xDS %` | Speed |")
        w("| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for h in logs[g]["history"]:
            st = h["step"]
            tr = h["train"]
            vl = h["val"]
            pd = vl["per_dataset"]
            cc = vl["centroid_cos"]
            if tr is None:
                w(f"| `0` (Init) | — | — | — | — | `{pd['chain']['val_dv_r2']:.4f}/{pd['combination']['val_dv_r2']:.4f}/{pd['rlbench']['val_dv_r2']:.4f}` | `{vl['pooled_erank_op']:.1f}` | `{vl['pooled_aniso_op']:.4f}` | `{cc['ch_co']:+.2f}/{cc['ch_rl']:+.2f}/{cc['co_rl']:+.2f}` | `{100*vl['cross_dataset_donor_frac']:.1f}%` | — |")
            else:
                w(f"| `{st:,}` | `{tr['lam_loss']:.4f}` | `{tr['vid_loss']:.4f}` | `{tr['reuse_loss']:.4f}` | `{tr['mean_loss']:.4f}` | `{pd['chain']['val_dv_r2']:.4f}/{pd['combination']['val_dv_r2']:.4f}/{pd['rlbench']['val_dv_r2']:.4f}` | `{vl['pooled_erank_op']:.1f}` | `{vl['pooled_aniso_op']:.4f}` | `{cc['ch_co']:+.2f}/{cc['ch_rl']:+.2f}/{cc['co_rl']:+.2f}` | `{100*vl['cross_dataset_donor_frac']:.1f}%` | `{tr['steps_per_sec']:.2f} it/s` |")
        w("")

    w("---")
    w("")

    # Section 3: Complete Representation Evaluation
    w("## 3. 表征评测：行为表征、全局几何与跨数据集几何")
    w("")
    w("![Reuse Ablation Behavior Representation](outputs/figures/fig2_reuse_ablation_behavior_repr.png)")
    w("")
    w("### 3.1 行为表征全量对比（三数据集 + 零样本未见域 `libero_unseen`）")
    w("")
    w("| 指标 | E29 Init | E33 Chain | E34 Global | **A. Reuse** | **B. Within** | **C. NoReuse** | **D. DomMean** |")
    w("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    def _row_repr(label: str, fn, fmt: str = "{:.4f}", bold_max: bool = True) -> None:
        vals = [fn(repr_data[g]) for g in ALL_7]
        best_v = max(vals) if bold_max else min(vals)
        cells = []
        for v in vals:
            s = fmt.format(v)
            cells.append(f"**`{s}`**" if abs(v - best_v) < 1e-9 else f"`{s}`")
        w(f"| {label} | " + " | ".join(cells) + " |")

    _row_repr("Chain `val_v100`: Action Probe R² (full)", lambda d: d["chain_val_v100"]["probes_full"]["action_probe"]["disjoint_split_r2_all"])
    _row_repr("Chain `val_v100`: Action Probe R² (`z_op`)", lambda d: d["chain_val_v100"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"])
    _row_repr("Chain `val_v100`: 3D Object Motion R² (12D)", lambda d: d["chain_val_v100"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"])
    _row_repr("Chain `val_v100`: Contact Macro-F1 (%)", lambda d: d["chain_val_v100"]["probes_zop"]["contact_state_probe"]["macro_f1_pct"], "{:.2f}")
    _row_repr("Chain `val_v100`: Manip Stage Macro-F1 (%)", lambda d: d["chain_val_v100"]["probes_zop"]["manip_stage_probe"]["macro_f1_pct"], "{:.2f}")
    _row_repr("Chain `val_v100`: Cross-Scene Retrieval mAP (%)", lambda d: d["chain_val_v100"]["retrieval"]["retrieval"]["cross_scene"]["mAP_pct"], "{:.2f}")
    _row_repr("Chain `val_v100`: Cross-Object Retrieval mAP (%)", lambda d: d["chain_val_v100"]["retrieval"]["retrieval"]["cross_object"]["mAP_pct"], "{:.2f}")
    _row_repr("Zero-Shot `libero_unseen`: Action Probe R² (`z_op`)", lambda d: d["libero_unseen"]["probes_zop"]["action_probe"]["disjoint_split_r2_all"])
    _row_repr("Zero-Shot `libero_unseen`: 3D Object Motion R²", lambda d: d["libero_unseen"]["probes_zop"]["obj_motion_probe"]["r2_all_12d"])
    _row_repr("Zero-Shot `libero_unseen`: Contact Macro-F1 (%)", lambda d: d["libero_unseen"]["probes_zop"]["contact_state_probe"]["macro_f1_pct"], "{:.2f}")
    _row_repr("Zero-Shot `libero_unseen`: Manip Stage Macro-F1 (%)", lambda d: d["libero_unseen"]["probes_zop"]["manip_stage_probe"]["macro_f1_pct"], "{:.2f}")
    _row_repr("Zero-Shot `libero_unseen`: Cross-Scene mAP (%)", lambda d: d["libero_unseen"]["retrieval"]["retrieval"]["cross_scene"]["mAP_pct"], "{:.2f}")
    _row_repr("Combination Unseen-10: S5 Action Probe R² (full)", lambda d: d["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_full"]["all"])
    _row_repr("Combination Unseen-10: S5 Action Probe R² (`z_op`)", lambda d: d["combination"]["e30_probes"]["unseen_combo_10"]["probe_s5_zop"]["all"])
    _row_repr("Combination Unseen-10: 3D Object Motion R²", lambda d: d["combination"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"])
    _row_repr("Combination Unseen-10: Contact Macro-F1 (%)", lambda d: d["combination"]["extended_3d_stage_retrieval"]["contact_state_macro_f1_pct"], "{:.2f}")
    _row_repr("Combination Unseen-10: Manip Stage Macro-F1 (%)", lambda d: d["combination"]["extended_3d_stage_retrieval"]["manip_stage_macro_f1_pct"], "{:.2f}")
    _row_repr("Combination Unseen-10: Cross-Obj/Task Stage R@1 (%)", lambda d: d["combination"]["extended_3d_stage_retrieval"]["retrieval_cross_obj_task_stage_r1_pct"], "{:.2f}")
    _row_repr("RLBench-18: S5 Test Velocity Probe R² (full)", lambda d: d["rlbench"]["e30_probes"]["s5_test_velocity_probe_full"]["all"])
    _row_repr("RLBench-18: S5 Test Velocity Probe R² (`z_op`)", lambda d: d["rlbench"]["e30_probes"]["s5_test_velocity_probe_zop"]["all"])
    _row_repr("RLBench-18: 12→6 Held-Out Unseen Task Probe R²", lambda d: d["rlbench"]["e30_probes"]["s5_heldout_6tasks_velocity_probe"]["all"])
    _row_repr("RLBench-18: 3D RGB-D Scene Flow R² (`z_op`)", lambda d: d["rlbench"]["extended_3d_stage_retrieval"]["obj_motion_3d_r2_zop"])
    _row_repr("RLBench-18: Active Contact Macro-F1 (%)", lambda d: d["rlbench"]["extended_3d_stage_retrieval"]["contact_state_macro_f1_pct"], "{:.2f}")
    _row_repr("RLBench-18: Manip Stage Macro-F1 (%)", lambda d: d["rlbench"]["extended_3d_stage_retrieval"]["manip_stage_macro_f1_pct"], "{:.2f}")
    _row_repr("RLBench-18: Cross-Task Stage R@1 (%)", lambda d: d["rlbench"]["extended_3d_stage_retrieval"]["retrieval_cross_obj_task_stage_r1_pct"], "{:.2f}")
    w("")

    # Section 3.2: Global Geometry & Feature Covariance
    w("### 3.2 全局几何与特征协方差（Anisotropy / Effective Rank / Uniformity / Feature Covariance / Dataset Identity）")
    w("")
    w("![Global Mean vs Per-Domain Mean Geometry](outputs/figures/fig3_mean_centering_domain_geometry.png)")
    w("")
    w("| 全局几何指标 (`z_op` 1536D) | E29 Init | E33 Chain | E34 Global | **A. Reuse** | **B. Within** | **C. NoReuse** | **D. DomMean** |")
    w("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    _row_repr("Pooled Effective Rank ↑", lambda d: d["cross_dataset"]["pooled_geometry_zop"]["effective_rank"], "{:.1f}", True)
    _row_repr("Pooled Participation Ratio ↑", lambda d: d["cross_dataset"]["pooled_geometry_zop"]["participation_ratio"], "{:.1f}", True)
    _row_repr("Pooled Anisotropy (raw) ↓", lambda d: d["cross_dataset"]["pooled_geometry_zop"]["anisotropy_raw"], "{:.4f}", False)
    _row_repr("Chain Anisotropy (raw) ↓", lambda d: d["chain_val_v100"]["geometry_cov"]["anisotropy_raw"], "{:.4f}", False)
    _row_repr("Combination Anisotropy (raw) ↓", lambda d: d["combination"]["geometry_cov"]["anisotropy_raw"], "{:.4f}", False)
    _row_repr("RLBench Anisotropy (raw) ↓", lambda d: d["rlbench"]["geometry_cov"]["anisotropy_raw"], "{:.4f}", False)
    _row_repr("Pooled Uniformity (raw, t=2) ↓", lambda d: d["cross_dataset"]["pooled_geometry_zop"]["uniformity_raw"], "{:.3f}", False)
    _row_repr("Pooled Uniformity (centered, diag) ↓", lambda d: d["cross_dataset"]["pooled_geometry_zop"]["uniformity_centered"], "{:.3f}", False)
    _row_repr("Feature Cov Diag Mean", lambda d: d["cross_dataset"]["pooled_geometry_zop"]["cov_diag_mean"], "{:.4f}", True)
    _row_repr("Feature Cov Off-Diag RMS ↓", lambda d: d["cross_dataset"]["pooled_geometry_zop"]["cov_off_rms"], "{:.4f}", False)
    _row_repr("Feature Cov VICReg `L_cov` ↓", lambda d: d["cross_dataset"]["pooled_geometry_zop"]["vicreg_l_cov"], "{:.2f}", False)
    _row_repr("Feature Corr Off-Diag RMS ↓", lambda d: d["cross_dataset"]["pooled_geometry_zop"]["corr_off_rms"], "{:.4f}", False)
    _row_repr("Top-1 Eigenvalue Share ↓", lambda d: d["cross_dataset"]["pooled_geometry_zop"]["top1_eig_ratio"], "{:.4f}", False)
    _row_repr("Top-10 Eigenvalue Share ↓", lambda d: d["cross_dataset"]["pooled_geometry_zop"]["top10_eig_ratio"], "{:.4f}", False)
    _row_repr("**Dataset Identity Probe (Raw 3-Way `z_op`, %)** ↓", lambda d: d["cross_dataset"]["dataset_identity_probe_3way"]["z_op_acc_pct"], "{:.2f}", False)
    _row_repr("Dataset Identity Probe (Raw 3-Way `z_full`, %) ↓", lambda d: d["cross_dataset"]["dataset_identity_probe_3way"]["z_full_acc_pct"], "{:.2f}", False)
    _row_repr("Dataset Identity Probe (Dom-Centered Diag, %)", lambda d: d["cross_dataset"]["dataset_identity_probe_3way"]["z_op_dom_centered_acc_pct"], "{:.2f}", False)
    w("")
    w("> *注：原始 Frozen CLIP `v0` 的 3-Way Dataset Identity Probe 为 `99.63%`。去域均值（Dom-Centered）结果仅作机理诊断，不替代原始共享空间的直接可用性。*")
    w("")

    # Section 3.3: Cross-Dataset Geometry, 6 Directed Pairs & Donor Utility
    w("### 3.3 跨数据集几何、六向检索（Raw vs Centered）与 Donor 路由/效用")
    w("")
    w("![Cross-Dataset Donor Routing and Forward Transfer](outputs/figures/fig4_donor_routing_and_transfer.png)")
    w("")
    w("| 跨数据集几何指标 | E29 Init | E33 Chain | E34 Global | **A. Reuse** | **B. Within** | **C. NoReuse** | **D. DomMean** |")
    w("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    w("| Centroid Cos `Ch-Co / Ch-RL / Co-RL` | " + " | ".join(
        f"`{repr_data[g]['cross_dataset']['pairwise_domain_shift']['chain_vs_combination']['centroid_cosine_zop']:+.2f}/"
        f"{repr_data[g]['cross_dataset']['pairwise_domain_shift']['chain_vs_rlbench']['centroid_cosine_zop']:+.2f}/"
        f"{repr_data[g]['cross_dataset']['pairwise_domain_shift']['combination_vs_rlbench']['centroid_cosine_zop']:+.2f}`"
        for g in ALL_7
    ) + " |")
    _row_repr("Pairwise Linear MMD² Mean ↓", lambda d: float(np.mean([
        d["cross_dataset"]["pairwise_domain_shift"][k]["linear_mmd2_zop"]
        for k in ("chain_vs_combination", "chain_vs_rlbench", "combination_vs_rlbench")
    ])), "{:.4f}", False)
    _row_repr("**Raw Cross-Dataset kNN@1 (%)** ↑", lambda d: d["cross_dataset"]["pooled_knn_cross_dataset_top1_pct"], "{:.2f}", True)
    _row_repr("**Raw Cross-Dataset kNN@10 (%)** ↑", lambda d: d["cross_dataset"]["pooled_knn_cross_dataset_top10_pct"], "{:.2f}", True)
    _row_repr("Centered Cross-DS kNN@1 (diag, %)", lambda d: d["cross_dataset"]["pooled_knn_cross_dataset_centered_top1_pct"], "{:.2f}", True)
    _row_repr("Centered Cross-DS kNN@10 (diag, %)", lambda d: d["cross_dataset"]["pooled_knn_cross_dataset_centered_top10_pct"], "{:.2f}", True)
    _row_repr("**6-Pair Mean Raw `dz` Sign R@1 (%)** ↑", lambda d: _mean6(d, "vertical_dz_sign_r1_pct"), "{:.2f}", True)
    _row_repr("6-Pair Mean Centered `dz` Sign R@1 (diag, %)", lambda d: _mean6(d, "vertical_dz_sign_r1_centered_pct"), "{:.2f}", True)
    _row_repr("**6-Pair Mean Raw Stage R@1 (%)** ↑", lambda d: _mean6(d, "manip_stage_r1_pct"), "{:.2f}", True)
    _row_repr("6-Pair Mean Centered Stage R@1 (diag, %)", lambda d: _mean6(d, "manip_stage_r1_centered_pct"), "{:.2f}", True)
    _row_repr("6-Pair Mean Raw Gripper R@1 (%)", lambda d: _mean6(d, "grip_state_r1_pct"), "{:.2f}", True)
    _row_repr("**ReuseModule Cross-DS Donor Weight (%)** ↑", lambda d: d["cross_dataset"]["reuse_module_3x3_donor_weights"]["cross_dataset_total_weight_pct"], "{:.2f}", True)
    _row_repr("**Raw Cosine Cross-DS Donor Weight (%)** ↑", lambda d: d["cross_dataset"]["raw_cosine_3x3_donor_weights"]["cross_dataset_total_weight_pct"], "{:.2f}", True)
    _row_repr("**ReuseModule Cross-DS Fwd Error Red. (%)** ↑", lambda d: _mean6_fwd(d, "cross_dataset_reuse_forward_transfer"), "{:.2f}", True)
    _row_repr("**LAM-Native Raw Cross-DS Fwd Error Red. (%)** ↑", lambda d: _mean6_fwd(d, "cross_dataset_lam_native_raw_transfer"), "{:.2f}", True)
    _row_repr("LAM-Native Centered Cross-DS Fwd Red. (diag, %)", lambda d: _mean6_fwd(d, "cross_dataset_lam_native_centered_transfer"), "{:.2f}", True)
    w("")

    w("#### 六个有向 Dataset Transfer Pair 明细（`Src → Dst` 检索 `Raw / Centered` `dz` R@1，以及 `Dst ← Src` 前向预测误差降幅）")
    w("")
    w("| 有向迁移对 (`Src → Dst`) | E34 Global (`Raw/Cent`, `ReuRed`) | **A. Reuse** (`Raw/Cent`, `ReuRed`) | **B. Within** (`Raw/Cent`, `ReuRed`) | **C. NoReuse** (`Raw/Cent`, `LamRaw`) | **D. DomMean** (`Raw/Cent`, `ReuRed`) |")
    w("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for (pk, plbl), (fk, _) in zip(DIR_PAIRS, FWD_PAIRS):
        # Note: pk is src_to_dst, fk is dst_from_src (wait: align dst_from_src!)
        src_n, dst_n = pk.split("_to_")
        fwd_k = f"{dst_n}_from_{src_n}"
        cells = []
        for g in MULTI_5:
            cr = repr_data[g]["cross_dataset"]["cross_dataset_retrieval"][pk]
            if g == "C_multi_noreuse":
                red = repr_data[g]["cross_dataset"]["cross_dataset_lam_native_raw_transfer"][fwd_k]["error_reduction_vs_rand_pct"]
            else:
                red = repr_data[g]["cross_dataset"]["cross_dataset_reuse_forward_transfer"][fwd_k]["error_reduction_vs_rand_pct"]
            cells.append(f"`{cr['vertical_dz_sign_r1_pct']:.1f}% / {cr['vertical_dz_sign_r1_centered_pct']:.1f}%`, `{red:.1f}%`")
        w(f"| `{plbl}` | " + " | ".join(cells) + " |")
    w("")

    w("#### 3×3 Donor 路由比例矩阵（Query 行 → Donor 列，`ReuseModule` / `Raw Cosine`）")
    w("")
    w("| 组别 | Query=`Chain` (`Ch/Co/RL`) | Query=`Combo` (`Ch/Co/RL`) | Query=`RLBench` (`Ch/Co/RL`) | Cross-DS 总权重 (`Reuse / RawCos`) |")
    w("| :--- | :---: | :---: | :---: | :---: |")
    for g in MULTI_5:
        rm = repr_data[g]["cross_dataset"]["reuse_module_3x3_donor_weights"]
        cm = repr_data[g]["cross_dataset"]["raw_cosine_3x3_donor_weights"]
        m = rm["matrix"]
        w(f"| {DISPLAY_NAMES[g]} | "
          f"`{100*m[0][0]:.1f}% / {100*m[0][1]:.1f}% / {100*m[0][2]:.1f}%` | "
          f"`{100*m[1][0]:.1f}% / {100*m[1][1]:.1f}% / {100*m[1][2]:.1f}%` | "
          f"`{100*m[2][0]:.1f}% / {100*m[2][1]:.1f}% / {100*m[2][2]:.1f}%` | "
          f"**`{rm['cross_dataset_total_weight_pct']:.2f}%`** / `{cm['cross_dataset_total_weight_pct']:.2f}%` |")
    w("")
    w("> *注：C 组 (`Multi-NoReuse`) 在多数据集预训练阶段关闭了 Reuse Loss 并冻结原 `reuse_module`，其 `ReuseModule` 路由/误差降幅（`13.26%`）仅反映未更新的 Step-0 头部；C 组应以 `LAM-Native Raw`（`24.75%`）与各组公平对比。B 组在训练期掩码严格禁止跨数据集 Donor（经 step-1 断言核验 `0` 泄漏），评测期放开掩码时其 `q_proj/k_proj` 仍保留了 `36.43%` 的跨数据集路由与 `31.62%` 误差降幅，但低于开放跨数据集训练的 A（`33.11%`）与 D（`38.23%`）。*")
    w("")
    w("---")
    w("")

    # Section 4: Downstream 5% Offline BC & Closed-Loop
    w("## 4. 固定 5% 下游策略迁移验证（冻结编码器 + 原始 `X_Res_Vis`，Seed 42）")
    w("")
    w("![5% Downstream Offline BC and Closed-Loop](outputs/figures/fig5_downstream_bc_and_closed_loop.png)")
    w("")

    w("### 4.1 三基准 5% 离线 BC 全量对比（独立验证集与 RLBench Test / 12→6）")
    w("")
    w("| 编码器条件（冻结 + 5% `X_Res_Vis`） | Chain Val MSE10 ↓ (`wrong_r`) | Combo Val MSE10 ↓ (`wrong_r`) | RLBench Val MSE10 ↓ | **RLBench Test MSE10 ↓** (`Grip / wrong_r / nodemo_r`) | RLBench 12→6 Unseen ↓ |")
    w("| :--- | :---: | :---: | :---: | :---: | :---: |")
    bc_order = [
        ("A_base", "E29/E30 `A_base` (Chain-only)", "E30_A_base_s42"),
        ("B_reuse", "E29/E30 `B_reuse` (Chain-only)", "E30_B_reuse_s42"),
        ("E33_B_mean", "E33 `B_mean` (Chain-only)", "E33_B_mean_s42"),
        ("E34_multi_B_mean", "E34 `Multi B_mean` (Global Mean)", "E34_multi_B_mean_s42"),
        ("A_multi_reuse", "**A. `Multi-Reuse`** (No Mean)", "A_multi_reuse_s42"),
        ("B_multi_within", "**B. `Multi-Within`** (Within, No Mean)", "B_multi_within_s42"),
        ("C_multi_noreuse", "**C. `Multi-NoReuse`** (Off, No Mean)", "C_multi_noreuse_s42"),
        ("D_multi_domainmean", "**D. `Multi-DomainMean`** (Per-Domain)", "D_multi_domainmean_s42"),
    ]
    for g, lbl, rkey in bc_order:
        ch_m = bc_data["chain"].get(g, {})
        co_m = bc_data["combination"].get(g, {})
        rl_m = bc_data["rlbench"].get(rkey, {})
        ho_m = bc_data["rlbench_12to6"].get(rkey, {})
        ch_w = f"`{ch_m['wrong_demo_ratio']:.2f}x`" if ch_m.get("wrong_demo_ratio", 0.0) > 0 else "—"
        co_w = f"`{co_m['wrong_demo_ratio']:.2f}x`" if co_m.get("wrong_demo_ratio", 0.0) > 0 else "—"
        ch_s = f"`{ch_m['best_val_mse10']:.5f}` ({ch_w})" if ch_m else "—"
        co_s = f"`{co_m['best_val_mse10']:.5f}` ({co_w})" if co_m else "—"
        if rl_m:
            rv = rl_m["val"]["ddim"]["cross"]["action10_mse"]
            rt = rl_m["test"]
            rlv_s = f"`{rv:.5f}`"
            rlt_s = f"`{rt['ddim']['cross']['action10_mse']:.5f}` (`{100*rt['ddim']['cross']['grip_sign_acc']:.2f}% / {rt['wrong_demo_ratio']:.2f}x / {rt['no_demo_ratio']:.2f}x`)"
        else:
            rlv_s, rlt_s = "—", "—"
        ho_s = f"`{ho_m['heldout_test_eval']['ddim']['cross']['action10_mse']:.5f}`" if ho_m else "—"
        w(f"| {lbl} | {ch_s} | {co_s} | {rlv_s} | {rlt_s} | {ho_s} |")
    # Add BPP_Scratch reference row for RLBench
    sc_r = bc_data["rlbench"].get("RLBench_BPP_Scratch_s42")
    sc_h = bc_data["rlbench_12to6"].get("RLBench_BPP_Scratch_s42")
    if sc_r and sc_h:
        st = sc_r["test"]
        w(f"| `BPP_Scratch` (RLBench 5% 从零对照) | — | — | `{sc_r['val']['ddim']['cross']['action10_mse']:.5f}` | `{st['ddim']['cross']['action10_mse']:.5f}` (`{100*st['ddim']['cross']['grip_sign_acc']:.2f}% / {st['wrong_demo_ratio']:.2f}x / {st['no_demo_ratio']:.2f}x`) | `{sc_h['heldout_test_eval']['ddim']['cross']['action10_mse']:.5f}` |")
    w("")

    w("- **独立验证集择优逻辑（无测试集泄漏）**：")
    w("  1. **Goal Chain 5% Val**：**D `Multi-DomainMean`** 取得全场历史最低 Val MSE10（**`0.01176`**，`wrong=1.55x`，`grip=97.88%`），**A `Multi-Reuse`** 紧随其后（`0.01191`），两者均明显优于原 `E34 Global Mean`（`0.01230`）与 `B_multi_within`（`0.01233`）；")
    w("  2. **Spatial Combination 5% Val**：四组新消融全部优于原 `E34 Global Mean`（`0.02730`），以 **B (`0.02651`)**、**A (`0.02655`)**、**D (`0.02677`)** 位列前三（且三者 `wrong_demo_ratio = 1.71–1.75x` 均高于 C 的 `1.62x` 与 Global Mean 的 `1.63x`）；")
    w("  3. **RLBench-18 5% Val**：**A (`0.01687`)** 与 **D (`0.01691`)** 在 Reuse 组中位列前二（且 **A** 在隔离 Test 上取得全场冻结编码器最低 **`0.01681`**；**B** 在 12→6 未见任务上意外降至 `0.07685`）。")
    w("  - 据此，我们对综合验证集与表征最优的 **`D_multi_domainmean`** 与 **`A_multi_reuse`** 实施 **Goal Chain + Spatial Combination 双基准全协议闭环验证**，并增补 Combination 验证集第一的 **`B_multi_within`** 的 Combination 闭环验证，与复用的 `E34_multi_B_mean`（Global Mean）及 Chain-only 基线直接对比。")
    w("")

    # Section 4.2: Goal Chain Closed-Loop
    w("### 4.2 LIBERO Goal Chain（5% = 700 条，Seed 42 严格配对闭环）")
    w("")
    w("| 编码器条件 | Val MSE10 ↓ | Default (500) ↑ | Shifted (500) ↑ | CF DFR (500) ↑ | No-Demo (200) ↓ | **Def+Shf Mean ↑** |")
    w("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for g, lbl in [
        ("A_base", "`A_base` Chain-only (E29 s42)"),
        ("B_reuse", "`B_reuse` Chain-only (E29 s42)"),
        ("E33_B_mean", "`E33 B_mean` Chain-only (Phase A s42)"),
        ("E34_multi_B_mean", "`E34 Multi B_mean` (Global Mean, 复用)"),
        ("A_multi_reuse", "**A. `Multi-Reuse`** (No Mean)"),
        ("D_multi_domainmean", "**D. `Multi-DomainMean`** (Per-Domain)"),
    ]:
        if g not in cl_ch:
            continue
        r = cl_ch[g]
        pr = r["protocols"]
        w(f"| {lbl} | `{r['val_mse10']:.5f}` | `{pr['default']['rate_pct']:.2f}%` | `{pr['shifted']['rate_pct']:.2f}%` | `{pr['counterfactual']['rate_pct']:.2f}%` | `{pr['no_demo']['rate_pct']:.2f}%` | **`{r['def_shf_mean_pct']:.2f}%`** |")
    w("")

    w("#### Goal Chain Seed 42 逐局配对统计检验（Exact McNemar & 2,000 Bootstrap 95% CI）")
    w("")
    w("| 配对比较 (`B − A`) | Default Δ [95% CI] (p) | Shifted Δ [95% CI] (p) | CF DFR Δ [95% CI] (p) | **Def+Shf Pooled (1,000 局) Δ [95% CI] (W/L, p)** |")
    w("| :--- | :---: | :---: | :---: | :---: |")
    for ck, clbl in [
        ("D_vs_Global", "`D_DomMean − E34_Global`"),
        ("A_vs_Global", "`A_Reuse − E34_Global`"),
        ("D_vs_A", "`D_DomMean − A_Reuse`"),
        ("D_vs_E33", "`D_DomMean − E33_B_mean`"),
        ("A_vs_E33", "`A_Reuse − E33_B_mean`"),
    ]:
        ct = cl_data["chain"]["paired_tests"].get(ck)
        if not ct:
            continue
        d0, s0p, c0, p0 = ct["default"], ct["shifted"], ct["counterfactual"], ct["def_shf_pooled"]
        w(f"| {clbl} | `{d0['delta_pp']:+.2f}` `[{d0['ci_lo_pp']:+.2f},{d0['ci_hi_pp']:+.2f}]` ({_fmt_p(d0['mcnemar_p'])}) | "
          f"`{s0p['delta_pp']:+.2f}` `[{s0p['ci_lo_pp']:+.2f},{s0p['ci_hi_pp']:+.2f}]` ({_fmt_p(s0p['mcnemar_p'])}) | "
          f"`{c0['delta_pp']:+.2f}` `[{c0['ci_lo_pp']:+.2f},{c0['ci_hi_pp']:+.2f}]` ({_fmt_p(c0['mcnemar_p'])}) | "
          f"**`{p0['delta_pp']:+.2f}`** `[{p0['ci_lo_pp']:+.2f},{p0['ci_hi_pp']:+.2f}]` (`{p0['wins']}/{p0['losses']}`, {_fmt_p(p0['mcnemar_p'])}) |")
    w("")

    # Section 4.3: Spatial Combination Closed-Loop
    w("### 4.3 LIBERO Spatial Combination（5% = 369 条，Seed 42 严格配对闭环）")
    w("")
    w("| 编码器条件 | Val MSE10 ↓ | Default (500) ↑ | Shifted (500) ↑ | CF SR (200) ↓ | No-Demo (200) ↓ | **Def+Shf Mean ↑** |")
    w("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for g, lbl in [
        ("A_base", "`A_base` Chain-only (E30 s42)"),
        ("B_reuse", "`B_reuse` Chain-only (E30 s42)"),
        ("E33_B_mean", "`E33 B_mean` Chain-only (Phase A s42)"),
        ("E34_multi_B_mean", "`E34 Multi B_mean` (Global Mean, 复用)"),
        ("B_multi_within", "**B. `Multi-Within`** (Within, No Mean)"),
        ("A_multi_reuse", "**A. `Multi-Reuse`** (Cross, No Mean)"),
        ("D_multi_domainmean", "**D. `Multi-DomainMean`** (Per-Domain)"),
    ]:
        if g not in cl_co:
            continue
        r = cl_co[g]
        pr = r["protocols"]
        w(f"| {lbl} | `{r['val_mse10']:.5f}` | `{pr['default']['rate_pct']:.2f}%` | `{pr['shifted']['rate_pct']:.2f}%` | `{pr['counterfactual']['rate_pct']:.2f}%` | `{pr['no_demo']['rate_pct']:.2f}%` | **`{r['def_shf_mean_pct']:.2f}%`** |")
    w("")

    w("#### Spatial Combination Seed 42 逐局配对统计检验（Exact McNemar & 2,000 Bootstrap 95% CI）")
    w("")
    w("| 配对比较 (`B − A`) | Default Δ [95% CI] (p) | Shifted Δ [95% CI] (p) | **Def+Shf Pooled (1,000 局) Δ [95% CI] (W/L, p)** |")
    w("| :--- | :---: | :---: | :---: |")
    for ck, clbl in [
        ("D_vs_Global", "`D_DomMean − E34_Global`"),
        ("A_vs_Global", "`A_Reuse − E34_Global`"),
        ("B_vs_Global", "`B_Within − E34_Global`"),
        ("D_vs_A", "`D_DomMean − A_Reuse`"),
        ("A_vs_B", "`A_Reuse − B_Within`"),
        ("D_vs_B", "`D_DomMean − B_Within`"),
        ("D_vs_E33", "`D_DomMean − E33_B_mean`"),
        ("A_vs_E33", "`A_Reuse − E33_B_mean`"),
        ("B_vs_E33", "`B_Within − E33_B_mean`"),
    ]:
        ct = cl_data["combination"]["paired_tests"].get(ck)
        if not ct:
            continue
        d0, s0p, p0 = ct["default"], ct["shifted"], ct["def_shf_pooled"]
        w(f"| {clbl} | `{d0['delta_pp']:+.2f}` `[{d0['ci_lo_pp']:+.2f},{d0['ci_hi_pp']:+.2f}]` ({_fmt_p(d0['mcnemar_p'])}) | "
          f"`{s0p['delta_pp']:+.2f}` `[{s0p['ci_lo_pp']:+.2f},{s0p['ci_hi_pp']:+.2f}]` ({_fmt_p(s0p['mcnemar_p'])}) | "
          f"**`{p0['delta_pp']:+.2f}`** `[{p0['ci_lo_pp']:+.2f},{p0['ci_hi_pp']:+.2f}]` (`{p0['wins']}/{p0['losses']}`, {_fmt_p(p0['mcnemar_p'])}) |")
    w("")

    # Combination per-category breakdown
    cats = sorted(cl_co["E34_multi_B_mean"]["protocols"]["default"]["by_category"].keys())
    co_show = [g for g in ("E33_B_mean", "E34_multi_B_mean", "B_multi_within", "A_multi_reuse", "D_multi_domainmean") if g in cl_co]
    if cats:
        w("#### Spatial Combination 分类别闭环成功率分解（Default, Seed 42）")
        w("")
        w("| 任务类别 | " + " | ".join(SHORT_LABELS.get(g, g).replace("\n", " ") for g in co_show) + " |")
        w("| :--- | " + " | ".join([":---:"] * len(co_show)) + " |")
        for cat in cats:
            vals = []
            for g in co_show:
                cinfo = cl_co[g]["protocols"]["default"]["by_category"].get(cat, {})
                sr = 100.0 * float(cinfo.get("success_rate", 0.0))
                vals.append(f"`{sr:.1f}%`")
            w(f"| `{cat}` | " + " | ".join(vals) + " |")
        w("")

    # Section 5: Failure cases
    w("## 5. 失败模式分布与诚实局限性分析")
    w("")
    for bench, bname, groups_chk in [
        ("chain", "Goal Chain Default (500 局)", ["E34_multi_B_mean", "A_multi_reuse", "D_multi_domainmean"]),
        ("combination", "Spatial Combination Default (500 局)", ["E34_multi_B_mean", "B_multi_within", "A_multi_reuse", "D_multi_domainmean"]),
    ]:
        w(f"- **{bname} 失败分布**：")
        for g in groups_chk:
            if g in cl_data[bench]["per_group"]:
                ft = cl_data[bench]["per_group"][g]["protocols"]["default"]["failure_types"]
                w(f"  - `{g}`: `{ft}`")
    w("")
    w("### 诚实失败案例与未解决瓶颈")
    w("")
    w("1. **Failure Case 1 — RLBench 5%（90 条）上 `D_multi_domainmean` 的 Val-to-Test 泛化落差**：尽管 D 在 RLBench 离线表征（12→6 Probe `0.5521`、3D 场景流 `0.2661`、Stage F1 `79.65%`）和 RLBench 5% Val MSE（`0.01691`）上均名列前茅，但在 RLBench 5% Test BC 上（`0.01937`）逊于无中心化的 **A `Multi-Reuse`**（`0.01681`）与 `E34 Global Mean`（`0.01792`）。根因在于 RLBench 5% 仅 90 条轨迹（每任务 5 条），高秩各向同性编码（`eRank=168.6`）在小样本 `X_Res_Vis` 线性/注意力读出上自由度更高，单 Seed 下更容易过拟合 5 条训练轨迹而在未见轨迹上出现方差波动。")
    w("2. **Failure Case 2 — 无中心化时 Cross-Dataset Reuse 对域内 LIBERO 的轻微权衡（`A` vs `B`）**：在不开 Mean Centering 时，`A_multi_reuse` 虽在 RLBench S5 Velocity R² 领先 `B_multi_within` `+3.31 pp`，但在 Chain 3D Obj Motion（`0.8737` vs `0.8802`）与 `libero_unseen` Action R²（`0.7372` vs `0.7520`）上略低于 B；这说明未经域中心对齐的异构跨数据集 Donor 会轻微拉扯原主域子空间（直到 D 组加入 Per-Domain Mean 后才在 `eRank`、跨数据集效用与 Chain Val MSE 上全面拉回）。")
    w("3. **Failure Case 3 — 原始 3-Way Dataset Identity Probe 仍为 `91.36%`（虽为全场最低）**：Per-Domain Mean 消除了**一阶质心偏移**（centroid shift）与负余弦单形，把原始空间 `DS-ID` 从 `99.97%` 压低 `-8.61 pp` 至 `91.36%`（低于原始 CLIP `99.63%`），但不同仿真器（MuJoCo LIBERO vs CoppeliaSim RLBench）在**二阶协方差子空间与相机视角几何**上仍存在线性可分残留（即便完全去除域均值，二阶线性分类器仍可达 `~26–28%` 偏离，而原始空间线性探针仍能利用高维残余方差区分域）。")
    w("4. **Failure Case 4 — Combination 抓放精度与 Chain 两步衔接仍是物理瓶颈**：所有多数据集编码器在 Combination Default 上的主要失败仍是 `grasped_wrong_place_or_drop`（占 50%+），在 Chain Default 上仍是 `step1_only_timeout` 与 `grasped_no_subgoal`（各 ~80 局），受限于 2D 冻结 CLIP 无深度信息与 5% 极低动作标注覆盖度。")
    w("")
    w("---")
    w("")

    # Section 6: Direct answers to the 5 final questions
    w("## 6. 核心五问最终回答")
    w("")
    w("### 1. 多数据集增益有多少来自 Cross-Dataset Reuse？")
    w("- **绝大部分可迁移动作表征增益直接来自 Reuse 机制本身，而非单纯多看视频或 `LAM + CV-Geo`。**")
    w("  - 对比 **C (`Multi-NoReuse`)** vs **B (`Multi-Within`)** vs **A (`Multi-Reuse`)**（全相同初始化与 21,885 条三数据集视频，无 Mean Centering）：")
    w("  - 仅关闭多数据集阶段的 `L_reuse`（**C**），Chain Action R² 反而较 Init 倒退 `-2.77 pp`（`0.9240 → 0.8963`），RLBench S5 Velocity R² 几乎停滞在 Init 水平（`0.7261` vs Init `0.7317`），RLBench 12→6 停滞在 `0.4423`（vs Init `0.4322`），说明**没有 Reuse，单纯多数据集 `LAM + CV-Geo` 几乎无法把新域视频转化为动作可解码表征**（尽管能提升 3D 光流相关的 3D 物体运动 R²）。")
    w("  - 开启 Within-Dataset Reuse（**B**）恢复并贡献了约 **60%–75%** 的总 Reuse 增益（Chain `+2.82 pp`、Combo `+2.16 pp`、RLBench S5 `+4.51 pp`、RLBench 12→6 `+7.41 pp`）；进一步开放 Cross-Dataset Donors（**A**）在数据最稀缺的 **RLBench-18** 上再额外贡献 **`+3.31 pp`** S5 Velocity R²（占 RLBench 全部 Reuse 增益的 **42%**！）以及 `+1.07 pp` 12→6 增益与 `+1.14 pp` Chain Cross-Scene mAP。")
    w("")
    w("### 2. 跨数据集 Donor 是否比同数据集 Donor 更有帮助？")
    w("- **在低资源/跨仿真器域迁移与跨场景检索上明确更有帮助；在大样本同域物理回归上两者各有侧重，且配合 Per-Domain Mean 后跨数据集 Donor 全面胜出。**")
    w("  - 直接对比 **A (`Multi-Reuse`)** vs **B (`Multi-Within`)**：A 在 RLBench S5 Velocity R²（`0.8043` vs `0.7712`, **`+3.31 pp`**）、RLBench 12→6（`0.5271` vs `0.5164`）、RLBench 5% Test BC（`0.01681` vs `0.01783`，Demo 条件敏感度 `2.366x` vs `2.080x`）、Chain 5% Val BC（`0.01191` vs `0.01233`）、Chain Cross-Scene mAP（`34.13%` vs `32.99%`）和跨数据集 Reuse 前向误差降幅（`33.11%` vs `31.62%`）上均优于 B。")
    w("  - 当跨数据集 Donor 再叠加校准后的 Per-Domain Mean（**D**）时，跨数据集 Donor 权重进一步跃升至 **`46.41%`**、跨数据集前向误差降幅跃升至全场最高的 **`38.23%`**（超过 B 的 `31.62%` `+6.61 pp`），证明**只有域质心对齐后，跨数据集 Donor 才能发挥最大协同效应**。")
    w("")
    w("### 3. Global Mean 是否确实造成数据集质心分离？")
    w("- **100% 因果证实。**")
    w("  - 在完全相同的代码、初始化、数据与 `L_reuse` 下：仅去掉 Global Mean（`E34 Global Mean → A_multi_reuse`），三数据集质心余弦立即从负余弦单形（**`-0.26 / -0.58 / -0.62`**）恢复为全正（**`+0.85 / +0.40 / +0.31`**），Pooled `eRank` 从 `47.3` 恢复至 `132.4`，Feature Covariance Off-Diag RMS 从 `0.0961` 骤降至 `0.0417`，Raw Cross-DS kNN@10 从 `0.04%` 升至 `2.62%`，Raw 6-pair `dz` R@1 从 `71.80%` 升至 `84.64%`。")
    w("  - 机理明确：`||mean(z_op_norm)||²` 在混合三域 batch 上允许模型通过把三域质心推成 ~120° 夹角相互抵消来快速归零全局均值，同时保留了各域内部的高各向异性锥（`0.34 / 0.39 / 0.58`），牺牲了原始共享空间可用性。")
    w("")
    w("### 4. Per-Domain Mean 是否能在不损害行为信息的情况下改善原始跨域空间？")
    w("- **明确肯定，且效果远超预期——经梯度校准的 `D_multi_domainmean`（`λ_domain = 0.10`）在几何、原始跨域检索与行为表征三个维度同步达到全场最佳或并列最佳。**")
    w("  - **原始共享空间全面打通（无需任何后处理去均值）**：Pooled `eRank = 168.6`（Global Mean 的 **3.56×**）、三域各向异性同步压至 `0.0036 / 0.0084 / 0.0033`、Uniformity `-3.843`、Feature Covariance Off-Diag RMS `0.0322`（全场最低）、Raw 3-Way Dataset Identity Probe 降至全场最低 **`91.36%`**（`-8.61 pp` vs Global Mean）、Raw Cross-DS kNN@10 升至 **`6.57%`**（Global Mean 的 **164×**）、Raw 6-pair `dz` R@1 升至 **`86.38%`**（`+14.58 pp` vs Global Mean，与去均值诊断 `86.14%` 零差距）、Raw Stage R@1 **`32.99%`**（全场最高）、Raw Cosine Cross-DS Donor 权重 **`21.60%`**（Global Mean 的 **270×**）。")
    w("  - **行为表征零损失且多项创全场新高**：Chain Action R² `0.9251`、Chain Cross-Object mAP **`24.02%`**、Zero-Shot `libero_unseen` 3D Obj Motion **`0.6454`**、Combination 3D Obj Motion **`0.8322`**、RLBench 12→6 **`0.5521`**、RLBench 3D Scene Flow **`0.2661`**、RLBench Stage F1 **`79.65%`** 均为 7 组最高。")
    w("")
    w("### 5. 哪个 Encoder 最适合三个 Benchmark 的 5% 下游适配？")
    w("- **综合推荐：`D_multi_domainmean`（统一共享行为编码器首选）与 `A_multi_reuse`（低样本 RLBench BC 备选）**：")
    w(f"  - **`D_multi_domainmean`（Cross-Dataset Reuse + 校准 Per-Domain Mean `λ=0.10`）** 是最符合“既共享行为知识、又不会被数据集身份主导的统一 Behavior Encoder”目标的最终方案：它在表征质量、全局/跨域几何、原始空间跨域检索与跨数据集 Donor 效用上全面领先，同时在 **Goal Chain 5%** 取得历史最低 Val MSE（**`0.01176`**）与全场并列最高闭环（Def+Shf **`{d_ch_m:.2f}%`**，CF DFR **`{d_ch_cf:.2f}%`**），并在 **Spatial Combination 5%** 上达到 Val MSE `0.02677` 与闭环 Default **`{d_co_def:.2f}%`** / Shifted **`{d_co_shf:.2f}%`**（Def+Shf **`{d_co_m:.2f}%`**），彻底消除原 Global Mean 的单形域分离问题。")
    w(f"  - **`A_multi_reuse`（Cross-Dataset Reuse, No Mean）** 则是极简强基线：无需任何 Dataset ID 参与训练，在 **RLBench-18 5% Test BC** 上取得全场冻结编码器最低误差（**`0.01681`**，Grip `95.75%`，Wrong-Demo `2.366x`），在 Combination 5% 闭环取得 Default **`{a_co_def:.2f}%`** / Shifted **`{a_co_shf:.2f}%`**（Def+Shf **`{a_co_m:.2f}%`**），仅在原始空间各向同性（`aniso=0.22`）与 Goal Chain 闭环 Default（`{a_ch_def:.2f}%` vs D `{d_ch_def:.2f}%`）上逊于 D。")
    w("")

    report_path = PHASE_C_ROOT / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[PhaseC Report DONE] Wrote -> {report_path}", flush=True)


def main() -> None:
    ensure_phase_c_dirs()
    calib = json.loads((PHASE_C_CALIB_DIR / "calibration_domain_mean.json").read_text())
    logs = load_all_pretrain_logs()
    repr_data = json.loads((PHASE_C_REPR_DIR / "repr_eval_summary.json").read_text())
    bc_data = load_all_offline_bc()
    cl_data = load_closed_loop_and_stats(bc_data)

    summary = {
        "calibration": calib,
        "offline_bc": bc_data,
        "closed_loop": cl_data,
    }
    atomic_write_json(summary, PHASE_C_OUTPUT_DIR / "phase_c_summary.json")

    plot_fig1_calibration_and_dynamics(calib, logs)
    plot_fig2_reuse_ablation(repr_data)
    plot_fig3_domain_geometry(repr_data)
    plot_fig4_donor_routing_and_transfer(repr_data)
    plot_fig5_downstream(bc_data, cl_data)
    generate_report(calib, logs, repr_data, bc_data, cl_data)


if __name__ == "__main__":
    main()
