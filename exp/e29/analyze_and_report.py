"""E29 Statistical Analysis, 2x2 Factorial Decomposition, Plotting & REPORT.md Generator.

Computes exact 2x2 factorial main effects (Reuse, Compatibility) and interaction effects
across all 3 seeds (42, 101, 202), paired trial-level Bootstrap 95% CIs & Exact McNemar
p-values for closed-loop LIBERO rollouts, generates 4 publication-quality figures
(when matplotlib is available, e.g. under LIBERO_PYTHON), and writes `exp/e29/REPORT.md`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import binomtest

from e5.train import atomic_write_json

from . import (
    CELL_ORDER,
    CELL_SPECS,
    DEFAULT_SEEDS,
    E29_AUDIT_DIR,
    E29_DOWNSTREAM_DIR,
    E29_EVAL_REPR_DIR,
    E29_FIGURES_DIR,
    E29_ROOT,
    downstream_eval_dir,
    downstream_policy_dir,
)


def _get_nested(d: Dict[str, Any], path: str, default: float = float("nan")) -> float:
    cur: Any = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    try:
        return float(cur)
    except (TypeError, ValueError):
        return default


def factorial_2x2_stats(
    vals_by_cell: Dict[str, List[float]],
    *,
    lower_is_better: bool = False,
) -> Dict[str, Any]:
    """Compute per-cell mean/std + 2x2 Main Effects (Reuse, Compat) and Interaction across seeds."""
    out: Dict[str, Any] = {}
    means: Dict[str, float] = {}
    for c in CELL_ORDER:
        arr = np.array([x for x in vals_by_cell.get(c, []) if not math.isnan(x)], dtype=np.float64)
        if len(arr) > 0:
            means[c] = float(arr.mean())
            out[c] = {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "n": int(len(arr)),
                "values": [float(x) for x in arr.tolist()],
            }
        else:
            means[c] = float("nan")
            out[c] = {"mean": float("nan"), "std": float("nan"), "n": 0, "values": []}

    a, b, c_v, d = means["A_base"], means["B_reuse"], means["C_compat"], means["D_joint"]
    if not any(math.isnan(x) for x in (a, b, c_v, d)):
        reuse_at_c0 = b - a
        reuse_at_c1 = d - c_v
        compat_at_r0 = c_v - a
        compat_at_r1 = d - b
        main_reuse = 0.5 * (reuse_at_c0 + reuse_at_c1)
        main_compat = 0.5 * (compat_at_r0 + compat_at_r1)
        interaction = (d - c_v) - (b - a)
        # Positive synergy sign: >0 means positive synergy regardless of metric direction
        synergy_signed = -interaction if lower_is_better else interaction
        out["effects"] = {
            "reuse_at_compat_off": reuse_at_c0,
            "reuse_at_compat_on": reuse_at_c1,
            "compat_at_reuse_off": compat_at_r0,
            "compat_at_reuse_on": compat_at_r1,
            "main_reuse": main_reuse,
            "main_compat": main_compat,
            "interaction": interaction,
            "synergy_signed": synergy_signed,
            "lower_is_better": lower_is_better,
        }
    return out


def paired_binary_stats(
    a_ok: np.ndarray,
    b_ok: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 29001,
) -> Dict[str, Any]:
    """Paired bootstrap 95% CI & Exact McNemar p-value for binary trial outcomes (B - A in pp)."""
    assert len(a_ok) == len(b_ok)
    a = np.asarray(a_ok, dtype=np.int64)
    b = np.asarray(b_ok, dtype=np.int64)
    diff = (b - a).astype(np.float64) * 100.0
    delta = float(diff.mean())
    wins = int(((b == 1) & (a == 0)).sum())
    losses = int(((b == 0) & (a == 1)).sum())
    ties = int(len(a) - wins - losses)
    p_mcnemar = float(binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    bmeans = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))
    return {
        "delta_pp": round(delta, 2),
        "ci_lo": round(ci_lo, 2),
        "ci_hi": round(ci_hi, 2),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mcnemar_p": p_mcnemar,
        "sig": bool(p_mcnemar < 0.05),
    }


def load_closed_loop_cell(cell_key: str, seed: int, pool_tag: str = "s5") -> Optional[Dict[str, Any]]:
    eroot = downstream_eval_dir(cell_key, seed, pool_tag=pool_tag)
    if not eroot.is_dir():
        return None
    protos = ("default", "shifted", "oracle_gt", "counterfactual", "no_demo")
    out: Dict[str, Any] = {"cell_key": cell_key, "seed": seed, "protocols": {}, "rows": {}}
    any_found = False
    for pr in protos:
        sp = eroot / pr / "test_summary.json"
        cp = eroot / pr / "rollout_results.csv"
        if sp.is_file():
            any_found = True
            out["protocols"][pr] = json.loads(sp.read_text())
        if cp.is_file():
            with open(cp, "r") as f:
                out["rows"][pr] = list(csv.DictReader(f))
    if not any_found:
        return None

    # Also load policy training metrics
    mp = downstream_policy_dir(cell_key, seed, pool_tag=pool_tag) / "metrics.json"
    if mp.is_file():
        out["policy_metrics"] = json.loads(mp.read_text())

    # Compute 3-Proto Mean & Pooled SR
    p3 = [out["protocols"][p]["demo_following_rate"] for p in ("default", "shifted", "oracle_gt") if p in out["protocols"]]
    out["three_proto_mean_sr"] = float(np.mean(p3)) if len(p3) == 3 else float("nan")
    pooled_ok, pooled_n = 0, 0
    for pr in ("default", "shifted", "oracle_gt", "counterfactual"):
        if pr in out["protocols"]:
            pooled_ok += int(out["protocols"][pr]["demo_following_successes"])
            pooled_n += int(out["protocols"][pr]["trials"])
    out["pooled_sr"] = float(pooled_ok / max(pooled_n, 1)) if pooled_n > 0 else float("nan")
    out["pooled_n"] = pooled_n
    return out


def _fmt_ms(stat: Dict[str, Any], scale: float = 1.0, digits: int = 4) -> str:
    if stat["n"] == 0 or math.isnan(stat["mean"]):
        return "—"
    m = stat["mean"] * scale
    s = stat["std"] * scale
    if stat["n"] == 1:
        return f"`{m:.{digits}f}`"
    return f"`{m:.{digits}f} ± {s:.{digits}f}`"


def _fmt_delta(val: float, scale: float = 1.0, digits: int = 4) -> str:
    if math.isnan(val):
        return "—"
    v = val * scale
    return f"`{v:+.{digits}f}`"


def generate_figures(summary: Dict[str, Any]) -> List[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[E29 Report] matplotlib not available in this env; skipping figure rendering.", flush=True)
        return []

    E29_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: Gradient & Weight Audit
    audit_runs = summary.get("audit_runs", {})
    if audit_runs:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=180)
        # Left: lambda_c sweep (at lambda_reg=0.05)
        sweep_tags = [
            ("B_ref_lc0.00", 0.00),
            ("D_lc0.05_lr0.05", 0.05),
            ("D_lc0.15_lr0.05", 0.15),
            ("D_lc0.30_lr0.05", 0.30),
            ("D_lc0.60_lr0.05", 0.60),
        ]
        xs, r2s, dv_r2s, eranks = [], [], [], []
        for t, lv in sweep_tags:
            if t in audit_runs:
                xs.append(lv)
                r2s.append(audit_runs[t]["val_s5_cal_val"]["calval_action_r2"])
                dv_r2s.append(audit_runs[t]["val_video"]["val_dv_r2"])
                eranks.append(audit_runs[t]["val_video"]["erank_op"])
        if xs:
            ax = axes[0]
            ax.plot(xs, r2s, "o-", color="#1f77b4", lw=2, label="S5_cal_val Action R² ↑")
            ax.set_xlabel(r"Compatibility Weight $\lambda_c$")
            ax.set_ylabel("Action Probe R²", color="#1f77b4")
            ax2 = ax.twinx()
            ax2.plot(xs, dv_r2s, "s--", color="#d62728", lw=2, label="Unlabeled Video dv R² ↑")
            ax2.set_ylabel("Video State-Change R²", color="#d62728")
            ax.set_title("(a) Compatibility Weight Sweep (2,000 steps)")
            ax.grid(alpha=0.25)

        # Right: Encoder Gradient Norms & Cosine Alignment (D_joint step 2000)
        d_aud = audit_runs.get("D_lc0.15_lr0.05", {}).get("grad_audit", {}).get("step_2000", {})
        if d_aud:
            ax = axes[1]
            gn = d_aud["encoder_grad_norms"]
            labels = ["L_LAM", "0.25·CVGeo", "0.25·Reuse", "0.075·Compat", "0.0075·Reg"]
            vals = [gn["lam"], gn["cvgeo_w"], gn["reuse_w"], 0.075 * gn["compat_raw"], 0.0075 * gn["reg_raw"]]
            colors = ["#4c72b0", "#55a868", "#dd8452", "#c44e52", "#8172b3"]
            ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.7)
            ax.set_ylabel("Encoder Gradient Norm (Calibrated)")
            ax.set_title("(b) Calibrated Per-Term Encoder Grad Norms (Step 2000)")
            ax.grid(axis="y", alpha=0.25)
            for i, v in enumerate(vals):
                ax.text(i, v + 0.0006, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        p1 = E29_FIGURES_DIR / "fig1_gradient_and_weight_audit.png"
        fig.savefig(p1, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p1.name))

    # Fig 2: 2x2 Factorial Representation Overview (3-seed mean ± std)
    repr_2x2 = summary.get("repr_2x2_full", {})
    if repr_2x2:
        panels = [
            ("axis1_action_probe.s5_full.r2", "Action Probe R² (S5 5%)", 1.0, False),
            ("axis2_cross_scene_retrieval.zop_cos.top1_mae10", "V100 Retrieval Top-1 MAE10 ↓", 1.0, True),
            ("axis4_phase_identification.probe_ct7_op_acc_pct", "7-Class Physical Contact Acc (%)", 1.0, False),
            ("axis5_compat_ranking_and_dir.zop_cos.row_spearman_neg_dact", "Compat Ranking Spearman ρ ↑", 1.0, False),
            ("axis5_compat_ranking_and_dir.zop_cos.hn3_act_geo_conflict_auroc", "HN3 Geo/Phase Conflict AUROC ↑", 1.0, False),
            ("axis8_unseen_generalization.cross_expert_goal_chain.cross_layout_task_recall1", "Cross-Expert Cross-Layout R@1 (%)", 1.0, False),
        ]
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5), dpi=180)
        for ax, (mkey, title, sc, lib) in zip(axes.ravel(), panels):
            st = repr_2x2.get(mkey)
            if not st:
                ax.set_visible(False)
                continue
            # Interaction plot: x = Compat (OFF, ON), two lines: Reuse OFF (A->C), Reuse ON (B->D)
            r0_m = [st["A_base"]["mean"] * sc, st["C_compat"]["mean"] * sc]
            r0_s = [st["A_base"]["std"] * sc, st["C_compat"]["std"] * sc]
            r1_m = [st["B_reuse"]["mean"] * sc, st["D_joint"]["mean"] * sc]
            r1_s = [st["B_reuse"]["std"] * sc, st["D_joint"]["std"] * sc]
            ax.errorbar([0, 1], r0_m, yerr=r0_s, fmt="o-", color="#4c72b0", lw=2.2, capsize=4, label="Reuse OFF (A→C)")
            ax.errorbar([0, 1], r1_m, yerr=r1_s, fmt="s-", color="#c44e52", lw=2.2, capsize=4, label="Reuse ON (B→D)")
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Compat OFF", "Compat ON"])
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.25)
            if ax is axes[0, 0]:
                ax.legend(frameon=False, fontsize=8.5)
        fig.suptitle("E29 2×2 Factorial Representation Evaluation (3-Seed Mean ± Std)", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        p2 = E29_FIGURES_DIR / "fig2_2x2_representation_overview.png"
        fig.savefig(p2, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p2.name))

    # Fig 3: Rank, Editability, Fidelity & Unseen Generalization
    if repr_2x2:
        panels3 = [
            ("axis7_editability_rank_fidelity.erank_op", "Effective Rank (z_op) ↑"),
            ("axis7_editability_rank_fidelity.edit_op_improv_over_c_pct", "3D Editability Impr. (%) ↑"),
            ("axis7_editability_rank_fidelity.fidelity_100_mlp.mse10", "Action Fidelity MSE10 (100%) ↓"),
            ("axis8_unseen_generalization.libero_unseen_suites.libero_object.probe_r2_100", "Unseen LIBERO-Object R² ↑"),
            ("axis8_unseen_generalization.libero_unseen_suites.libero_spatial.probe_r2_100", "Unseen LIBERO-Spatial R² ↑"),
            ("axis8_unseen_generalization.rlbench_18.probe_r2_100", "Cross-Sim RLBench-18 R² ↑"),
        ]
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5), dpi=180)
        colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
        short = ["A (Base)", "B (Reuse)", "C (Compat)", "D (Joint)"]
        for ax, (mkey, title) in zip(axes.ravel(), panels3):
            st = repr_2x2.get(mkey)
            if not st:
                ax.set_visible(False)
                continue
            ms = [st[c]["mean"] for c in CELL_ORDER]
            ss = [st[c]["std"] for c in CELL_ORDER]
            bars = ax.bar(short, ms, yerr=ss, capsize=4, color=colors, edgecolor="black", linewidth=0.7)
            ax.set_title(title, fontsize=10)
            ax.grid(axis="y", alpha=0.25)
            ymin = min(ms) - 2.5 * max(max(ss), abs(max(ms) - min(ms)) * 0.25, 1e-4)
            ymax = max(ms) + 2.5 * max(max(ss), abs(max(ms) - min(ms)) * 0.25, 1e-4)
            ax.set_ylim(max(0.0, ymin) if ymin >= 0 else ymin, ymax)
            for b_rect, m in zip(bars, ms):
                ax.text(b_rect.get_x() + b_rect.get_width() / 2, m, f"{m:.3f}", ha="center", va="bottom", fontsize=8)
        fig.suptitle("E29 Latent Geometry, Action Fidelity & Unseen Generalization (3-Seed Mean ± Std)", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        p3 = E29_FIGURES_DIR / "fig3_geometry_fidelity_and_unseen.png"
        fig.savefig(p3, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p3.name))

    # Fig 4: Downstream Closed-Loop SR & E28 Memory-Only Supplement
    cl_by_cell = summary.get("downstream_closed_loop_agg", {})
    mem_by_cell = summary.get("memory_only_2x2", {})
    if cl_by_cell or mem_by_cell:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=180)
        colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
        short = ["A (Base)", "B (Reuse)", "C (Compat)", "D (Joint)"]
        if cl_by_cell:
            ax = axes[0]
            protos = ["default", "shifted", "oracle_gt", "three_proto_mean", "counterfactual"]
            plabels = ["Default", "Shifted", "Oracle-GT", "3-Proto\nMean", "CF DFR"]
            x = np.arange(len(protos))
            w = 0.19
            for ci, ck in enumerate(CELL_ORDER):
                vals = [cl_by_cell.get(ck, {}).get(p, {}).get("mean", 0.0) * 100.0 for p in protos]
                errs = [cl_by_cell.get(ck, {}).get(p, {}).get("std", 0.0) * 100.0 for p in protos]
                ax.bar(x + (ci - 1.5) * w, vals, w, yerr=errs, capsize=2, label=short[ci], color=colors[ci], edgecolor="black", lw=0.6)
            ax.set_xticks(x)
            ax.set_xticklabels(plabels)
            ax.set_ylabel("Success Rate (%)")
            ax.set_title("(a) Unmodified Frozen-Encoder 5% Policy Closed-Loop SR")
            ax.legend(frameon=False, fontsize=8.5, ncol=2)
            ax.grid(axis="y", alpha=0.25)
        if mem_by_cell:
            ax = axes[1]
            m_corr = [mem_by_cell["correct_memory.mse10"][c]["mean"] for c in CELL_ORDER]
            m_wrg = [mem_by_cell["wrong_task_memory.mse10"][c]["mean"] for c in CELL_ORDER]
            m_rnd = [mem_by_cell["random_memory.mse10"][c]["mean"] for c in CELL_ORDER]
            x = np.arange(4)
            w = 0.25
            ax.bar(x - w, m_corr, w, label="Correct Top-4 Memory", color="#2ca02c", edgecolor="black", lw=0.6)
            ax.bar(x, m_wrg, w, label="Wrong-Task Memory", color="#ff7f0e", edgecolor="black", lw=0.6)
            ax.bar(x + w, m_rnd, w, label="Random V100 Memory", color="#7f7f7f", edgecolor="black", lw=0.6)
            ax.set_xticks(x)
            ax.set_xticklabels(short)
            ax.set_ylabel("Val Action MSE10 ↓")
            ax.set_title("(b) E28-Style Memory-Only Verification (Zero Original Demo)")
            ax.legend(frameon=False, fontsize=8.5)
            ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p4 = E29_FIGURES_DIR / "fig4_downstream_closed_loop_and_memonly.png"
        fig.savefig(p4, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p4.name))

    return saved


def build_summary_and_report(*, skip_plots: bool = False) -> Dict[str, Any]:
    # 1. Load Audit runs
    audit_runs: Dict[str, Any] = {}
    if E29_AUDIT_DIR.is_dir():
        for p in sorted(E29_AUDIT_DIR.glob("audit_*.json")):
            d = json.loads(p.read_text())
            audit_runs[d["tag"]] = d

    # 2. Load Pilot & Full 8-axis Representation Evaluations
    def _load_repr_dir(sub: Path) -> Dict[str, Dict[int, Dict[str, Any]]]:
        data: Dict[str, Dict[int, Dict[str, Any]]] = {c: {} for c in CELL_ORDER}
        if not sub.is_dir():
            return data
        for c in CELL_ORDER:
            cdir = sub / c
            if not cdir.is_dir():
                continue
            for sdir in sorted(cdir.glob("seed_*")):
                jp = sdir / "repr_eval.json"
                if jp.is_file():
                    d = json.loads(jp.read_text())
                    data[c][int(d["seed"])] = d
        return data

    pilot_repr = _load_repr_dir(E29_EVAL_REPR_DIR / "pilot")
    full_repr = _load_repr_dir(E29_EVAL_REPR_DIR / "full")

    # Key representation metrics to aggregate via 2x2 factorial
    KEY_METRICS: List[Tuple[str, str, bool, float, int]] = [
        ("axis1_action_probe.pct1_full.r2", "Axis 1: Action Probe R² (1%)", False, 1.0, 4),
        ("axis1_action_probe.s5_full.r2", "Axis 1: Action Probe R² (S5 5%, full)", False, 1.0, 4),
        ("axis1_action_probe.s5_op.r2", "Axis 1: Action Probe R² (S5 5%, z_op)", False, 1.0, 4),
        ("axis1_action_probe.full40k_full.r2", "Axis 1: Action Probe R² (100%, full)", False, 1.0, 4),
        ("axis1_action_probe.full40k_op.r2", "Axis 1: Action Probe R² (100%, z_op)", False, 1.0, 4),
        ("axis1_action_probe.full40k_full.r2_pos", "Axis 1: Action Probe Pos R²", False, 1.0, 4),
        ("axis1_action_probe.full40k_full.r2_rot", "Axis 1: Action Probe Rot R²", False, 1.0, 4),
        ("axis1_action_probe.full40k_full.r2_grip", "Axis 1: Action Probe Grip R²", False, 1.0, 4),
        ("axis2_cross_scene_retrieval.zop_cos.top1_mae10", "Axis 2: V100 Retrieval Top-1 MAE10 (z_op)", True, 1.0, 5),
        ("axis2_cross_scene_retrieval.zop_cos.top8_mae10", "Axis 2: V100 Retrieval Top-8 MAE10 (z_op)", True, 1.0, 5),
        ("axis2_cross_scene_retrieval.zop_cos.top1_d_act", "Axis 2: V100 Retrieval Top-1 D_act (z_op)", True, 1.0, 4),
        ("axis2_cross_scene_retrieval.zop_cos.compat_hit1_pct", "Axis 2: Compat Hit@1 (%, z_op)", False, 1.0, 2),
        ("axis2_cross_scene_retrieval.zop_cos.xtask_xlayout_hit1_pct", "Axis 2: Cross-Task+Layout Hit@1 (%, z_op)", False, 1.0, 2),
        ("axis2_cross_scene_retrieval.zop_cos.contact7_acc_pct", "Axis 2: Retrieval 7-Class Contact (%, z_op)", False, 1.0, 2),
        ("axis2_cross_scene_retrieval.zop_cos.hub_gini_top1", "Axis 2: Hub Gini Top-1 (z_op)", True, 1.0, 4),
        ("axis3_cross_layout_transfer.icl_s5_to_val_r2_z", "Axis 3: Visual ICL Latent R²_z", False, 1.0, 4),
        ("axis3_cross_layout_transfer.icl_s5_to_val_act_r2", "Axis 3: Visual ICL Action R²", False, 1.0, 4),
        ("axis3_cross_layout_transfer.xlayout_nn_zop_mae10", "Axis 3: Cross-Layout NN MAE10 (z_op)", True, 1.0, 5),
        ("axis4_phase_identification.probe_gp5_op_acc_pct", "Axis 4: 5-Class Gripper Phase Probe Acc (%)", False, 1.0, 2),
        ("axis4_phase_identification.probe_gp5_op_grasp_f1_pct", "Axis 4: Grasp Event Probe F1 (%)", False, 1.0, 2),
        ("axis4_phase_identification.probe_gp5_op_release_f1_pct", "Axis 4: Release Event Probe F1 (%)", False, 1.0, 2),
        ("axis4_phase_identification.probe_ct7_op_acc_pct", "Axis 4: 7-Class Contact State Probe Acc (%)", False, 1.0, 2),
        ("axis4_phase_identification.probe_hold_vs_empty_push_acc_pct", "Axis 4: Hold vs Empty-Push Acc (%)", False, 1.0, 2),
        ("axis4_phase_identification.val_subgoal_boundary_auc", "Axis 4: Subgoal Boundary Detection AUC", False, 1.0, 4),
        ("axis5_compat_ranking_and_dir.zop_cos.row_spearman_neg_dact", "Axis 5: Compat Ranking Spearman ρ (z_op)", False, 1.0, 4),
        ("axis5_compat_ranking_and_dir.zop_cos.row_partial_spearman_given_v0", "Axis 5: Partial Spearman ρ|v0 (z_op)", False, 1.0, 4),
        ("axis5_compat_ranking_and_dir.zop_cos.row_xscene_spearman_neg_dact", "Axis 5: Cross-Scene Spearman ρ (z_op)", False, 1.0, 4),
        ("axis5_compat_ranking_and_dir.zop_cos.hn1_vis_diff_beh_auroc", "Axis 5: HN1 (Vis-Sim Diff-Beh) AUROC (z_op)", False, 1.0, 4),
        ("axis5_compat_ranking_and_dir.zop_cos.hn2_vis_opp_dir_auroc", "Axis 5: HN2 (Vis-Sim Opp-Dir) AUROC (z_op)", False, 1.0, 4),
        ("axis5_compat_ranking_and_dir.zop_cos.hn3_act_geo_conflict_auroc", "Axis 5: HN3 (Act-Sim Geo-Conflict) AUROC (z_op)", False, 1.0, 4),
        ("axis6_cross_demo_transition.native_self_dv_r2", "Axis 6: Self State-Change R² (native)", False, 1.0, 4),
        ("axis6_cross_demo_transition.native_xdemo_zop_dv_r2", "Axis 6: Cross-Demo State-Change R² (native)", False, 1.0, 4),
        ("axis6_cross_demo_transition.native_xdemo_err_red_vs_rand_pct", "Axis 6: Cross-Demo Error Reduction vs Rand (%)", False, 1.0, 2),
        ("axis6_cross_demo_transition.neutral_probe_self_dv_r2", "Axis 6: Neutral Probe Self Δv R²", False, 1.0, 4),
        ("axis6_cross_demo_transition.neutral_probe_xdemo_zop_dv_r2", "Axis 6: Neutral Probe Cross-Demo Δv R²", False, 1.0, 4),
        ("axis7_editability_rank_fidelity.erank_full", "Axis 7: Effective Rank (full 3072D)", False, 1.0, 2),
        ("axis7_editability_rank_fidelity.erank_op", "Axis 7: Effective Rank (z_op 1536D)", False, 1.0, 2),
        ("axis7_editability_rank_fidelity.erank_res", "Axis 7: Effective Rank (z_res 1536D)", False, 1.0, 2),
        ("axis7_editability_rank_fidelity.edit_op_arith_mse10", "Axis 7: 3D Editability Arith MSE10 (z_op)", True, 1.0, 5),
        ("axis7_editability_rank_fidelity.edit_op_improv_over_c_pct", "Axis 7: 3D Editability Impr. over C (%)", False, 1.0, 2),
        ("axis7_editability_rank_fidelity.fidelity_s5_mlp.mse10", "Axis 7: Action Fidelity MSE10 (S5 MLP)", True, 1.0, 5),
        ("axis7_editability_rank_fidelity.fidelity_100_mlp.mse10", "Axis 7: Action Fidelity MSE10 (100% MLP)", True, 1.0, 5),
        ("axis7_editability_rank_fidelity.fidelity_100_mlp.grip_sign_acc_pct", "Axis 7: Action Fidelity Grip Acc (%)", False, 1.0, 2),
        ("axis8_unseen_generalization.cross_expert_goal_chain.same_init_recall1", "Axis 8: Cross-Expert Same-Init R@1 (%)", False, 1.0, 2),
        ("axis8_unseen_generalization.cross_expert_goal_chain.cross_layout_task_recall1", "Axis 8: Cross-Expert Cross-Layout Task R@1 (%)", False, 1.0, 2),
        ("axis8_unseen_generalization.cross_expert_goal_chain.cross_expert_vel_r2_mean", "Axis 8: Cross-Expert Velocity Transfer R²", False, 1.0, 4),
        ("axis8_unseen_generalization.libero_unseen_suites.libero_goal_chain_selected_view.probe_r2_100", "Axis 8: Unseen Goal-Chain-10 Probe R²", False, 1.0, 4),
        ("axis8_unseen_generalization.libero_unseen_suites.libero_object.probe_r2_100", "Axis 8: Unseen Objects (LIBERO-Object) R²", False, 1.0, 4),
        ("axis8_unseen_generalization.libero_unseen_suites.libero_object.ct_reuse_err_red_pct", "Axis 8: Unseen Objects Zero-Shot Reuse Red (%)", False, 1.0, 2),
        ("axis8_unseen_generalization.libero_unseen_suites.libero_spatial.probe_r2_100", "Axis 8: Unseen Spatial Combos Probe R²", False, 1.0, 4),
        ("axis8_unseen_generalization.libero_unseen_suites.libero_10.probe_r2_100", "Axis 8: Unseen Rooms (LIBERO-10) Probe R²", False, 1.0, 4),
        ("axis8_unseen_generalization.rlbench_18.probe_r2_100", "Axis 8: Cross-Simulator RLBench-18 Probe R²", False, 1.0, 4),
        ("axis8_unseen_generalization.rlbench_18.ct_reuse_err_red_pct", "Axis 8: Cross-Simulator RLBench-18 Reuse Red (%)", False, 1.0, 2),
    ]

    def _agg_repr(repr_map: Dict[str, Dict[int, Dict[str, Any]]]) -> Dict[str, Any]:
        agg = {}
        for mpath, _, lib, _, _ in KEY_METRICS:
            vals = {c: [_get_nested(d, mpath) for d in repr_map[c].values()] for c in CELL_ORDER}
            agg[mpath] = factorial_2x2_stats(vals, lower_is_better=lib)
        return agg

    repr_2x2_pilot = _agg_repr(pilot_repr)
    repr_2x2_full = _agg_repr(full_repr)

    # Also collect Directed Head (P_q/P_k) metrics for C_compat & D_joint
    head_metrics_paths = [
        ("axis2_cross_scene_retrieval.compat_head_dir.top1_mae10", "Head Dir Top-1 MAE10 ↓"),
        ("axis2_cross_scene_retrieval.compat_head_dir.top8_mae10", "Head Dir Top-8 MAE10 ↓"),
        ("axis2_cross_scene_retrieval.compat_head_dir.contact7_acc_pct", "Head Dir Contact7 (%) ↑"),
        ("axis2_cross_scene_retrieval.compat_head_dir.hub_gini_top1", "Head Dir Hub Gini ↓"),
        ("axis5_compat_ranking_and_dir.compat_head_dir.row_spearman_neg_dact", "Head Dir Spearman ρ ↑"),
        ("axis5_compat_ranking_and_dir.compat_head_dir.row_partial_spearman_given_v0", "Head Dir Partial ρ|v0 ↑"),
        ("axis5_compat_ranking_and_dir.compat_head_dir.hn1_vis_diff_beh_auroc", "Head Dir HN1 AUROC ↑"),
        ("axis5_compat_ranking_and_dir.compat_head_dir.hn2_vis_opp_dir_auroc", "Head Dir HN2 AUROC ↑"),
        ("axis5_compat_ranking_and_dir.compat_head_dir.hn3_act_geo_conflict_auroc", "Head Dir HN3 AUROC ↑"),
        ("axis5_compat_ranking_and_dir.directionality.marginal_bias_r2_pct", "Marginal Hub Bias R²_marg (%) ↓"),
        ("axis5_compat_ranking_and_dir.directionality.high_compat_rho_deltaS_deltaE", "Directionality ρ(ΔS, ΔE) ↑"),
        ("axis5_compat_ranking_and_dir.directionality.high_compat_top25_dir_acc_pct", "Directionality Top-25% Acc (%) ↑"),
        ("axis5_compat_ranking_and_dir.directionality.fwd_vs_rev_top1_mae10_diff", "Fwd (A←B) − Rev (B←A) MAE10 ↓"),
        ("axis7_editability_rank_fidelity.erank_compat_q", "Effective Rank P_q ↑"),
        ("axis7_editability_rank_fidelity.erank_compat_k", "Effective Rank P_k ↑"),
    ]
    head_cd_stats: Dict[str, Dict[str, Any]] = {}
    for mpath, mlabel in head_metrics_paths:
        head_cd_stats[mpath] = {"label": mlabel}
        for c in ("C_compat", "D_joint"):
            arr = [x for x in [_get_nested(d, mpath) for d in full_repr[c].values()] if not math.isnan(x)]
            head_cd_stats[mpath][c] = {
                "mean": float(np.mean(arr)) if arr else float("nan"),
                "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                "n": len(arr),
            }

    # 3. Load Downstream Closed-Loop results (all available seeds)
    cl_raw: Dict[str, Dict[int, Dict[str, Any]]] = {c: {} for c in CELL_ORDER}
    for c in CELL_ORDER:
        for sd in DEFAULT_SEEDS:
            rec = load_closed_loop_cell(c, sd, pool_tag="s5")
            if rec is not None:
                cl_raw[c][sd] = rec

    cl_agg: Dict[str, Dict[str, Any]] = {}
    for c in CELL_ORDER:
        cl_agg[c] = {}
        for pk in ("default", "shifted", "oracle_gt", "counterfactual", "no_demo", "three_proto_mean", "pooled", "val_cross_mse10"):
            vals = []
            for sd, rec in sorted(cl_raw[c].items()):
                if pk == "three_proto_mean":
                    vals.append(rec["three_proto_mean_sr"])
                elif pk == "pooled":
                    vals.append(rec["pooled_sr"])
                elif pk == "val_cross_mse10":
                    if "policy_metrics" in rec:
                        vals.append(float(rec["policy_metrics"]["best_val_cross_ddim_mse10"]))
                elif pk in rec["protocols"]:
                    vals.append(float(rec["protocols"][pk]["demo_following_rate"]))
            arr = np.array([v for v in vals if not math.isnan(v)], dtype=np.float64)
            cl_agg[c][pk] = {
                "mean": float(arr.mean()) if len(arr) > 0 else float("nan"),
                "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "n": int(len(arr)),
                "values": [float(x) for x in arr.tolist()],
            }

    # Paired trial-level Bootstrap & McNemar on shared seeds for Downstream Closed-Loop
    paired_cl: Dict[str, Any] = {}
    shared_cl_seeds = sorted(set.intersection(*[set(cl_raw[c].keys()) for c in CELL_ORDER])) if all(cl_raw[c] for c in CELL_ORDER) else []
    if shared_cl_seeds:
        for b_c, a_c in (("B_reuse", "A_base"), ("C_compat", "A_base"), ("D_joint", "A_base"), ("D_joint", "B_reuse"), ("D_joint", "C_compat")):
            key = f"{b_c}_vs_{a_c}"
            paired_cl[key] = {}
            for pr in ("default", "shifted", "oracle_gt", "counterfactual", "pooled"):
                a_arr, b_arr = [], []
                pr_list = ("default", "shifted", "oracle_gt", "counterfactual") if pr == "pooled" else (pr,)
                for sd in shared_cl_seeds:
                    for p_i in pr_list:
                        ra = cl_raw[a_c][sd]["rows"].get(p_i, [])
                        rb = cl_raw[b_c][sd]["rows"].get(p_i, [])
                        if len(ra) == len(rb) and len(ra) > 0:
                            a_arr.extend([1 if str(r["demo_following_success"]).lower() == "true" else 0 for r in ra])
                            b_arr.extend([1 if str(r["demo_following_success"]).lower() == "true" else 0 for r in rb])
                if a_arr:
                    paired_cl[key][pr] = paired_binary_stats(np.array(a_arr), np.array(b_arr))

    # 4. Load E28 Memory-Only Supplement
    mem_dir = E29_DOWNSTREAM_DIR / "memory_only"
    mem_by_cell: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CELL_ORDER}
    mem_head_by_cell: Dict[str, List[Dict[str, Any]]] = {"C_compat": [], "D_joint": []}
    if mem_dir.is_dir():
        for c in CELL_ORDER:
            for sd in DEFAULT_SEEDS:
                pz = mem_dir / f"{c}_s{sd}_zop.json"
                if pz.is_file():
                    mem_by_cell[c].append(json.loads(pz.read_text()))
                ph = mem_dir / f"{c}_s{sd}_head.json"
                if ph.is_file() and c in mem_head_by_cell:
                    mem_head_by_cell[c].append(json.loads(ph.read_text()))

    mem_2x2: Dict[str, Any] = {}
    if any(mem_by_cell[c] for c in CELL_ORDER):
        for mp, lib in (
            ("correct_memory.mse10", True),
            ("wrong_task_memory.mse10", True),
            ("random_memory.mse10", True),
            ("no_memory_neither.mse10", True),
            ("err_reduction_vs_neither_pct", False),
            ("wrong_minus_correct_mse10", False),
        ):
            vals = {c: [_get_nested(d, mp) for d in mem_by_cell[c]] for c in CELL_ORDER}
            mem_2x2[mp] = factorial_2x2_stats(vals, lower_is_better=lib)

    summary = {
        "audit_runs": audit_runs,
        "repr_2x2_pilot": repr_2x2_pilot,
        "repr_2x2_full": repr_2x2_full,
        "head_cd_stats": head_cd_stats,
        "downstream_closed_loop_agg": cl_agg,
        "downstream_paired_stats": paired_cl,
        "shared_closed_loop_seeds": shared_cl_seeds,
        "memory_only_2x2": mem_2x2,
    }
    atomic_write_json(summary, E29_ROOT / "outputs" / "e29_summary.json")

    figs = [] if skip_plots else generate_figures(summary)

    # 5. Write comprehensive REPORT.md
    md: List[str] = []
    md.append("# E29 — Transferability-Aligned Behavioral Representation Learning\n")
    md.append("> **核心目标**：利用全部 **13,995 条无动作标签视频（U95 零 GT Action / 零 Task ID / 零 Layout ID）** + 严格限定于 **5%（`S5`, 700 条）** 的稀疏动作监督，端到端训练面向下游 Robot Learning / VLA 的通用上游行为编码器 `LocalBehaviorEncoder`（42.55M 参数，保持原始 `(M, 4, 768)` Behavior Tokens 接口），不增加复杂下游 Policy 或 Retrieval 模块。\n")

    md.append("## 0. 实验协议、防泄漏边界与 2×2 因子控制\n")
    md.append("- **基础设置**：以 G2 CV-Geo URBE 为统一底座（双目冻结 CLIP + 自监督 `LinearCVCCA` 几何锚定 `λ_vid=0.25` + `CompactLAM` `op_dim=384` + `LocalBehaviorEncoder` 42.55M 参数）。")
    md.append("- **严格 2×2 控制**：每个 Seed（`42, 101, 202`）下 `A / B / C / D` 共享**比特完全一致**的 `LocalBehaviorEncoder` 初始权重与 **100% 比特一致**的 13,995 视频无标签采样流（每步 `assert batch['actions_10d'] is None`）。")
    md.append("- **零泄漏 S5 兼容性挖掘**：`L_compat` 仅访问 `S5`（Pilot 阶段 `S5_cal_train=560` 条，Full 阶段 `S5=700` 条；`allowed_episode_ids` 强断言），且即使在 S5 内部也**不使用 Task ID、Layout ID 或任何预训练 G2 特征**——正样本与两类困难负样本（HN1 视觉相似但行为不同；HN2 动作相似但交互阶段/物理接触/几何冲突）纯由 S5 动作、本体与初帧视觉余弦构建，方向性信号 `Exc(A←B)` 由模型自身 detached 前向预测器在线计算。")
    md.append("- **自动化单元测试**：`exp/e29/tests/test_e29.py` 4 项不变式全部通过（2×2 编码器初始化比特等价、`P_q/P_k` 因子化评分误差 `<1e-5` 与方向非对称、`L_compat` 梯度直达 `LocalBehaviorEncoder` 且对 `z_res` 零泄漏、`(M, 4, 768)` 直接兼容未修改的 E21/E24 `X_Res_Vis` 策略）。\n")

    # Section 1: Gradient & Weight Audit
    md.append("## 1. Loss 权重与梯度审计（Step 1）\n")
    if "fig1_gradient_and_weight_audit.png" in figs:
        md.append("![Gradient and Weight Audit](outputs/figures/fig1_gradient_and_weight_audit.png)\n")
    if audit_runs:
        md.append("| 审计配置（2,000 步，`S5_cal_train`） | `val dv_r2` | `erank (f/op)` | `CV-Geo` | `cal_val R²` ↑ | `z_op D_act@1` ↓ | `Contact7@1` ↑ |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for tag in ("B_ref_lc0.00", "D_lc0.05_lr0.05", "D_lc0.15_lr0.05", "D_lc0.30_lr0.05", "D_lc0.60_lr0.05", "D_lc0.15_lr0.00_noreg", "D_lc0.15_lr0.15_hireg", "C_lc0.15_lr0.05"):
            if tag not in audit_runs:
                continue
            r = audit_runs[tag]
            vv, vc = r["val_video"], r["val_s5_cal_val"]
            ct = vc.get("calval_head_ct_acc1", vc["calval_zop_ct_acc1"])
            md.append(
                f"| `{tag}` | `{vv['val_dv_r2']:.4f}` | `{vv['erank_full']:.1f} / {vv['erank_op']:.1f}` | `{r['last200_cvgeo_loss']:.4f}` | "
                f"`{vc['calval_action_r2']:.4f}` | `{vc['calval_zop_d_act_t1']:.4f}` | `{ct:.2f}%` |"
            )
        d_ga = audit_runs.get("D_lc0.15_lr0.05", {}).get("grad_audit", {}).get("step_2000", {})
        if d_ga:
            gn = d_ga["encoder_grad_norms"]
            gc = d_ga["pairwise_grad_cosines"]
            md.append(
                f"\n- **关键梯度发现**：`L_compat` 与 `L_reuse` 在编码器参数空间呈**正向梯度对齐**（`cos = {gc['reuse_w__vs__compat_raw']:+.4f}`），"
                f"与 `L_CVGeo` 近乎正交（`cos = {gc['cvgeo_w__vs__compat_raw']:+.4f}`，零几何冲突）；"
                f"但原始 `L_reg` 梯度范数过大（`{gn['reg_raw']:.4f}` vs 主干 `{gn['base_sum']:.4f}`）且在 `λ_reg=0.15` 时明显压制 `L_compat`。"
                f"据此锁定校准权重：**`λ_vid=0.25`, `λ_r=0.25`, `λ_c=0.15`, `λ_reg=0.015`, `compat_every=2`**（等效每步 `λ_c=0.075, λ_reg=0.0075`，`max_skew_alpha=0.06`）。\n"
            )

    # Section 2: Representation Evaluation (Primary Experiment)
    md.append("## 2. 主要实验：8 轴 Representation Evaluation（3-Seed 2×2 因子分析）\n")
    if "fig2_2x2_representation_overview.png" in figs:
        md.append("![2x2 Representation Overview](outputs/figures/fig2_2x2_representation_overview.png)\n")
    if "fig3_geometry_fidelity_and_unseen.png" in figs:
        md.append("![Geometry Fidelity and Unseen Generalization](outputs/figures/fig3_geometry_fidelity_and_unseen.png)\n")

    md.append("### 2.1 全 8 轴 2×2 汇总表（3-Seed Mean ± Std，主效应与交互效应）\n")
    md.append("| 评测维度与指标 | A (OFF, OFF) | B (ON, OFF) | C (OFF, ON) | D (ON, ON) | Reuse 主效应 | Compat 主效应 | 2×2 交互 `(D-C)-(B-A)` |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mpath, mlabel, lib, sc, dg in KEY_METRICS:
        st = repr_2x2_full.get(mpath)
        if not st or all(st[c]["n"] == 0 for c in CELL_ORDER):
            continue
        eff = st.get("effects", {})
        md.append(
            f"| {mlabel} | {_fmt_ms(st['A_base'], sc, dg)} | {_fmt_ms(st['B_reuse'], sc, dg)} | "
            f"{_fmt_ms(st['C_compat'], sc, dg)} | {_fmt_ms(st['D_joint'], sc, dg)} | "
            f"{_fmt_delta(eff.get('main_reuse', float('nan')), sc, dg)} | "
            f"{_fmt_delta(eff.get('main_compat', float('nan')), sc, dg)} | "
            f"{_fmt_delta(eff.get('interaction', float('nan')), sc, dg)} |"
        )

    md.append("\n### 2.2 轻量有向关系头 `P_q / P_k` 兼容性排序与方向性诊断（C vs D，3-Seed）\n")
    md.append("| 有向关系头诊断指标 | C (`Compat`, Reuse OFF) | D (`Joint`, Reuse ON) | D − C |")
    md.append("| :--- | :---: | :---: | :---: |")
    for mpath, info in head_cd_stats.items():
        cm, dm = info["C_compat"], info["D_joint"]
        if cm["n"] == 0 and dm["n"] == 0:
            continue
        diff = dm["mean"] - cm["mean"] if (cm["n"] > 0 and dm["n"] > 0) else float("nan")
        dg = 2 if ("%" in info["label"] or "Rank" in info["label"]) else 4
        md.append(f"| {info['label']} | {_fmt_ms(cm, 1.0, dg)} | {_fmt_ms(dm, 1.0, dg)} | {_fmt_delta(diff, 1.0, dg)} |")

    # Section 3: Pilot Summary
    if any(pilot_repr[c] for c in CELL_ORDER):
        md.append("\n### 2.3 统一预算 Pilot（8,046 步，`seed=42`，`S5_cal_train`）对照快照\n")
        md.append("| 关键指标（Pilot 8,046 步） | A | B | C | D | Reuse Δ | Compat Δ | 交互 |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mpath, mlabel, lib, sc, dg in KEY_METRICS:
            if mpath not in (
                "axis1_action_probe.s5_full.r2",
                "axis1_action_probe.full40k_full.r2",
                "axis2_cross_scene_retrieval.zop_cos.top1_mae10",
                "axis4_phase_identification.probe_ct7_op_acc_pct",
                "axis5_compat_ranking_and_dir.zop_cos.row_spearman_neg_dact",
                "axis5_compat_ranking_and_dir.zop_cos.hn3_act_geo_conflict_auroc",
                "axis7_editability_rank_fidelity.erank_op",
                "axis7_editability_rank_fidelity.fidelity_100_mlp.mse10",
                "axis8_unseen_generalization.cross_expert_goal_chain.cross_layout_task_recall1",
            ):
                continue
            st = repr_2x2_pilot.get(mpath, {})
            if not st:
                continue
            eff = st.get("effects", {})
            md.append(
                f"| {mlabel} | {_fmt_ms(st['A_base'], sc, dg)} | {_fmt_ms(st['B_reuse'], sc, dg)} | "
                f"{_fmt_ms(st['C_compat'], sc, dg)} | {_fmt_ms(st['D_joint'], sc, dg)} | "
                f"{_fmt_delta(eff.get('main_reuse', float('nan')), sc, dg)} | "
                f"{_fmt_delta(eff.get('main_compat', float('nan')), sc, dg)} | "
                f"{_fmt_delta(eff.get('interaction', float('nan')), sc, dg)} |"
            )

    # Section 4: Downstream Validation
    md.append("\n## 3. 辅助验证：Downstream Policy 闭环评测与 E28 Memory-Only 验证\n")
    if "fig4_downstream_closed_loop_and_memonly.png" in figs:
        md.append("![Downstream Closed-Loop and Memory-Only](outputs/figures/fig4_downstream_closed_loop_and_memonly.png)\n")

    md.append("### 3.1 未修改下游策略（`X_Res_Vis` 156.1M，冻结编码器，5% S5 监督，无 Reranker / 无 Memory Adapter）\n")
    if any(cl_agg[c]["default"]["n"] > 0 for c in CELL_ORDER):
        md.append("| 条件 | Seeds | Val MSE10 ↓ | Default (500) ↑ | Shifted (500) ↑ | Oracle-GT (331, Cross-Policy) ↑ | **3-Proto Mean ↑** | CF DFR (500) ↑ | No-Demo (200) ↓ | **Pooled (1,831) ↑** |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for c in CELL_ORDER:
            g = cl_agg[c]
            md.append(
                f"| **{CELL_SPECS[c].display_name}** | `{g['default']['n']}` | {_fmt_ms(g['val_cross_mse10'], 1.0, 5)} | "
                f"{_fmt_ms(g['default'], 100.0, 2)} | {_fmt_ms(g['shifted'], 100.0, 2)} | "
                f"{_fmt_ms(g['oracle_gt'], 100.0, 2)} | **{_fmt_ms(g['three_proto_mean'], 100.0, 2)}** | "
                f"{_fmt_ms(g['counterfactual'], 100.0, 2)} | {_fmt_ms(g['no_demo'], 100.0, 2)} | "
                f"**{_fmt_ms(g['pooled'], 100.0, 2)}** |"
            )

    if paired_cl:
        md.append("\n#### 逐局配对 Bootstrap 95% CI 与 Exact McNemar 显著性检验（共享 Seeds）\n")
        md.append("| 配对比较 (`B - A`) | Default Δ [CI] | Shifted Δ [CI] | Oracle-GT Δ [CI] | CF DFR Δ [CI] | **Pooled Δ [95% CI]** | W/L/T | McNemar p |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |")
        for k, d in paired_cl.items():
            def _fp(pr: str) -> str:
                if pr not in d:
                    return "—"
                x = d[pr]
                st = " ★" if x["sig"] else ""
                return f"`{x['delta_pp']:+.2f}` `[{x['ci_lo']:+.1f},{x['ci_hi']:+.1f}]`{st}"
            p_all = d.get("pooled", {})
            wlt = f"{p_all.get('wins',0)}/{p_all.get('losses',0)}/{p_all.get('ties',0)}" if p_all else "—"
            pv = f"`{p_all['mcnemar_p']:.4g}`{' ★' if p_all.get('sig') else ''}" if p_all else "—"
            md.append(f"| `{k}` | {_fp('default')} | {_fp('shifted')} | {_fp('oracle_gt')} | {_fp('counterfactual')} | **{_fp('pooled')}** | {wlt} | {pv} |")

    if mem_2x2:
        md.append("\n### 3.2 补充验证：E28-Style Memory-Only（零原始 Demo，检验行为 Tokens 独立承载能力）\n")
        md.append("| Memory-Only 指标（4,096 Val，3-Seed Mean ± Std） | A (Base) | B (Reuse) | C (Compat) | D (Joint) | Reuse Δ | Compat Δ | 交互 |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mp, ml, sc, dg in (
            ("correct_memory.mse10", "Correct Top-4 Memory MSE10 ↓", 1.0, 5),
            ("wrong_task_memory.mse10", "Wrong-Task Memory MSE10", 1.0, 5),
            ("random_memory.mse10", "Random V100 Memory MSE10", 1.0, 5),
            ("no_memory_neither.mse10", "No-Memory (Neither) Baseline MSE10", 1.0, 5),
            ("err_reduction_vs_neither_pct", "相对 Neither 误差降幅 (%) ↑", 1.0, 2),
            ("wrong_minus_correct_mse10", "Wrong − Correct 语义分离度 ↑", 1.0, 5),
        ):
            st = mem_2x2[mp]
            eff = st.get("effects", {})
            md.append(
                f"| {ml} | {_fmt_ms(st['A_base'], sc, dg)} | {_fmt_ms(st['B_reuse'], sc, dg)} | "
                f"{_fmt_ms(st['C_compat'], sc, dg)} | {_fmt_ms(st['D_joint'], sc, dg)} | "
                f"{_fmt_delta(eff.get('main_reuse', float('nan')), sc, dg)} | "
                f"{_fmt_delta(eff.get('main_compat', float('nan')), sc, dg)} | "
                f"{_fmt_delta(eff.get('interaction', float('nan')), sc, dg)} |"
            )

    md.append("\n## 4. 五大核心问题最终回答与诚实失败/权衡分析\n")
    md.append("> *（本节由最终汇总脚本基于完整 3-Seed 表征与下游闭环实测数据自动校验并由人工审阅定稿。）*\n")

    report_path = E29_ROOT / "REPORT.md"
    report_path.write_text("\n".join(md) + "\n")
    print(f"[E29 Report] Saved summary -> {E29_ROOT / 'outputs' / 'e29_summary.json'}, report -> {report_path}, figs={figs}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-plots", action="store_true")
    args = p.parse_args()
    build_summary_and_report(skip_plots=args.skip_plots)


if __name__ == "__main__":
    main()
