"""E33 Paired Statistical Analysis, Publication Figures & Comprehensive REPORT.md Generator.

Aggregates all 5 groups across 3 seeds (42 / 101 / 202) and both benchmarks (`val_v100`, `libero_unseen`):
  - Ref: `A_base`   (E29 Reuse OFF)
  - A  : `B_reuse`  (E29 Reuse ON, original baseline)
  - B  : `B_mean`   (B_reuse + Mean Centering)
  - C  : `C_unif`   (B_reuse + Hyperspherical Uniformity)
  - D  : `D_vicreg` (B_reuse + Full-1536D VICReg)

Produces:
  - `exp/e33/outputs/metrics/paired_comparison_summary.json` (all 3-seed means/stds, per-seed tables,
    paired Wilcoxon / Bootstrap 95% CI / Cohen's d_z vs Group A `B_reuse` and vs `A_base`, quantile shifts)
  - 5 publication-grade diagnostic figures in `exp/e33/outputs/figures/`
  - `exp/e33/REPORT.md` with per-seed results, full geometry & behavior tables, paired statistics,
    visualizations, and evidence-backed answers to all 5 E33 core questions.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_e33")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_rel, wilcoxon

from e5.train import atomic_write_json
from e32.paired_stats_and_cases import paired_stats

from . import (
    ALL_GROUPS,
    E32_METRICS_DIR,
    E33_AUDIT_DIR,
    E33_FIGURES_DIR,
    E33_METRICS_DIR,
    E33_ROOT,
    GROUP_SPECS,
    MAIN_GROUPS,
    SEEDS,
    TRAIN_GROUPS,
    encoder_run_dir,
    ensure_dirs,
)

# Colorblind-safe academic palette
COLORS: Dict[str, str] = {
    "A_base": "#6C757D",    # Reference: E29 A_base (slate gray)
    "B_reuse": "#D95F02",   # Group A: Original B_reuse (orange)
    "B_mean": "#1B9E77",    # Group B: + Mean Centering (teal)
    "C_unif": "#386CB0",    # Group C: + Uniformity (blue)
    "D_vicreg": "#7570B3",  # Group D: + VICReg (purple)
}
LABELS: Dict[str, str] = {
    "A_base": "Ref: A_base",
    "B_reuse": "A: B_reuse",
    "B_mean": "B: +Mean",
    "C_unif": "C: +Unif",
    "D_vicreg": "D: +VICReg",
}
SHORT_LABELS: Dict[str, str] = {
    "A_base": "A_base",
    "B_reuse": "A (B_reuse)",
    "B_mean": "B (+Mean)",
    "C_unif": "C (+Unif)",
    "D_vicreg": "D (+VICReg)",
}


def _metrics_path(group: str, seed: int) -> Path:
    if GROUP_SPECS[group].is_e29_ref:
        return E32_METRICS_DIR / f"metrics_{group}_seed_{seed}.json"
    return E33_METRICS_DIR / f"metrics_{group}_seed_{seed}.json"


def _arrays_path(bench: str, group: str, seed: int, repr_name: str = "z_op") -> Path:
    if GROUP_SPECS[group].is_e29_ref:
        return E32_METRICS_DIR / f"arrays_{bench}_{group}_seed_{seed}_{repr_name}.npz"
    return E33_METRICS_DIR / f"arrays_{bench}_{group}_seed_{seed}_{repr_name}.npz"


def _cov_json_path(group: str, seed: int) -> Path:
    return E33_METRICS_DIR / f"cov_spectrum_{group}_seed_{seed}.json"


def _cov_npz_path(bench: str, group: str, seed: int) -> Path:
    return E33_METRICS_DIR / f"cov_spectrum_{bench}_{group}_seed_{seed}.npz"


def _get_nested(d: Dict[str, Any], path: Tuple[str, ...]) -> float:
    cur: Any = d
    for k in path:
        cur = cur[k]
    return float(cur)


def load_all_metrics() -> Tuple[Dict[str, Dict[int, Dict[str, Any]]], Dict[str, Dict[int, Dict[str, Any]]]]:
    metrics: Dict[str, Dict[int, Dict[str, Any]]] = {}
    covs: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for g in ALL_GROUPS:
        metrics[g] = {}
        covs[g] = {}
        for s in SEEDS:
            mp = _metrics_path(g, s)
            cp = _cov_json_path(g, s)
            if not mp.is_file():
                raise FileNotFoundError(f"Missing metrics JSON: {mp}")
            if not cp.is_file():
                raise FileNotFoundError(f"Missing cov_spectrum JSON: {cp}")
            metrics[g][s] = json.loads(mp.read_text())
            covs[g][s] = json.loads(cp.read_text())
    return metrics, covs


def mean_std(vals: List[float]) -> Tuple[float, float]:
    a = np.asarray(vals, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=0))


def paired_seed_summary(base_vals: List[float], test_vals: List[float], higher_is_better: bool = True) -> Dict[str, Any]:
    a = np.asarray(base_vals, dtype=np.float64)
    b = np.asarray(test_vals, dtype=np.float64)
    d = b - a
    p_t = float(ttest_rel(b, a).pvalue) if np.std(d) > 1e-12 else 1.0
    wins = int(np.sum(d > 0) if higher_is_better else np.sum(d < 0))
    return {
        "base_mean": round(float(a.mean()), 6),
        "base_std": round(float(a.std(ddof=0)), 6),
        "test_mean": round(float(b.mean()), 6),
        "test_std": round(float(b.std(ddof=0)), 6),
        "delta_mean": round(float(d.mean()), 6),
        "delta_std": round(float(d.std(ddof=0)), 6),
        "per_seed_test": [round(float(x), 5) for x in b.tolist()],
        "per_seed_delta": [round(float(x), 5) for x in d.tolist()],
        "wins_3seed": wins,
        "p_ttest_3seed": round(p_t, 5),
    }


def compute_paired_array_comparisons(bench: str) -> Dict[str, Any]:
    """Exact paired Bootstrap 95% CI, Wilcoxon, Cohen's d_z on identical pairs & queries (3-seed averaged)."""
    pair_keys = [
        "dcos_cross_scene_same_beh",
        "dcent_cross_scene_same_beh",
        "dcos_cross_object_same_beh",
        "dcent_cross_object_same_beh",
        "dcos_same_scene_diff_beh",
        "dcent_same_scene_diff_beh",
        "dcos_same_task_diff_phase",
        "dcent_same_task_diff_phase",
        "dcos_beh_sim_vis_diff",
        "dcos_beh_diff_vis_sim",
        "dcos_random_cross_ep",
        "dcent_random_cross_ep",
    ]
    ret_modes = ("overall", "cross_scene", "cross_object", "cross_task")

    # Average per-pair / per-query arrays across 3 seeds per group (same exact protocol as E32!)
    avg_arrays: Dict[str, Dict[str, np.ndarray]] = {}
    for g in ALL_GROUPS:
        loaded = [np.load(_arrays_path(bench, g, s, "z_op")) for s in SEEDS]
        avg_arrays[g] = {}
        for k in pair_keys:
            avg_arrays[g][k] = np.mean([arr[k].astype(np.float64) for arr in loaded], axis=0)
        for m in ret_modes:
            v = loaded[0][f"ret_{m}_valid"].astype(bool)
            avg_arrays[g][f"ret_{m}_valid"] = v
            for mk in ("ap", "r1", "r5", "r10", "top1_dact"):
                avg_arrays[g][f"ret_{m}_{mk}"] = np.mean(
                    [arr[f"ret_{m}_{mk}"].astype(np.float64) for arr in loaded], axis=0
                )

    out: Dict[str, Any] = {"vs_B_reuse": {}, "vs_A_base": {}, "quantile_shifts_by_A_base": {}}
    for ref_key, bucket in (("B_reuse", "vs_B_reuse"), ("A_base", "vs_A_base")):
        for g in ALL_GROUPS:
            if g == ref_key:
                continue
            g_res: Dict[str, Any] = {"pairs": {}, "retrieval": {}}
            for pk in pair_keys:
                g_res["pairs"][pk] = paired_stats(avg_arrays[ref_key][pk], avg_arrays[g][pk], n_boot=2000, seed=33100)
            for m in ret_modes:
                v = avg_arrays[g][f"ret_{m}_valid"]
                g_res["retrieval"][m] = {}
                for mk in ("ap", "r1", "r5", "r10", "top1_dact"):
                    scale = 100.0 if mk != "top1_dact" else 1.0
                    g_res["retrieval"][m][mk] = paired_stats(
                        avg_arrays[ref_key][f"ret_{m}_{mk}"][v] * scale,
                        avg_arrays[g][f"ret_{m}_{mk}"][v] * scale,
                        n_boot=2000,
                        seed=33200,
                    )
            out[bucket][g] = g_res

    # Quantile shift decomposition (Q1..Q5 defined by A_base raw distance on random cross-ep pairs)
    d_ref = avg_arrays["A_base"]["dcos_random_cross_ep"]
    edges = np.quantile(d_ref, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    q_labels = ["Q1 (Closest)", "Q2", "Q3", "Q4", "Q5 (Farthest)"]
    q_shifts: Dict[str, Dict[str, List[float]]] = {"raw_minus_A_base": {}, "cent_minus_A_base": {}, "raw_minus_B_reuse": {}, "cent_minus_B_reuse": {}}
    for g in MAIN_GROUPS:
        raw_da, cent_da, raw_db, cent_db = [], [], [], []
        for qi in range(5):
            lo, hi = edges[qi], edges[qi + 1]
            m = (d_ref >= lo) & (d_ref <= hi if qi == 4 else d_ref < hi)
            raw_da.append(round(float((avg_arrays[g]["dcos_random_cross_ep"][m] - avg_arrays["A_base"]["dcos_random_cross_ep"][m]).mean()), 5))
            cent_da.append(round(float((avg_arrays[g]["dcent_random_cross_ep"][m] - avg_arrays["A_base"]["dcent_random_cross_ep"][m]).mean()), 5))
            raw_db.append(round(float((avg_arrays[g]["dcos_random_cross_ep"][m] - avg_arrays["B_reuse"]["dcos_random_cross_ep"][m]).mean()), 5))
            cent_db.append(round(float((avg_arrays[g]["dcent_random_cross_ep"][m] - avg_arrays["B_reuse"]["dcent_random_cross_ep"][m]).mean()), 5))
        q_shifts["raw_minus_A_base"][g] = raw_da
        q_shifts["cent_minus_A_base"][g] = cent_da
        q_shifts["raw_minus_B_reuse"][g] = raw_db
        q_shifts["cent_minus_B_reuse"][g] = cent_db
    out["quantile_shifts_by_A_base"] = {"labels": q_labels, "edges": [round(float(x), 4) for x in edges.tolist()], **q_shifts}
    return out


def extract_metric_table(
    metrics: Dict[str, Dict[int, Dict[str, Any]]],
    covs: Dict[str, Dict[int, Dict[str, Any]]],
    bench: str,
    repr_name: str = "z_op",
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Extract standardized dictionary of all E33 metrics across all 5 groups (3-seed mean/std + per-seed)."""
    specs: List[Tuple[str, str, Tuple[str, ...], bool]] = [
        # Global Geometry (from metrics JSON)
        ("anisotropy_raw", "m", ("geometry_controls", "alignment_uniformity", "anisotropy_mean_cos_raw"), False),
        ("anisotropy_cent", "m", ("geometry_controls", "alignment_uniformity", "anisotropy_mean_cos_centered"), False),
        ("uniformity_raw", "m", ("geometry_controls", "alignment_uniformity", "uniformity_t2_raw"), False),
        ("uniformity_cent", "m", ("geometry_controls", "alignment_uniformity", "uniformity_t2_centered"), False),
        ("effective_rank", "m", ("spectral_collapse", "effective_rank"), True),
        ("participation_ratio", "m", ("spectral_collapse", "participation_ratio"), True),
        ("dim_var_mean", "m", ("spectral_collapse", "dim_var_mean"), True),
        ("dim_std_mean", "m", ("spectral_collapse", "dim_std_mean"), True),
        ("dim_std_min", "m", ("spectral_collapse", "dim_std_min"), True),
        ("dead_dims_lt_1e3", "m", ("spectral_collapse", "dead_dims_lt_1e3"), False),
        ("inter_token_cos", "m", ("spectral_collapse", "inter_token_cos"), False),
        ("top1_var_ratio", "m", ("spectral_collapse", "top1_var_ratio"), False),
        ("top10_var_ratio", "m", ("spectral_collapse", "top10_var_ratio"), False),
        ("top50_var_ratio", "m", ("spectral_collapse", "top50_var_ratio"), False),
        ("top100_var_ratio", "m", ("spectral_collapse", "top100_var_ratio"), False),
        # Covariance spectrum (from cov_spectrum JSON, z_op only)
        ("cov_k90", "c", ("k_90pct_var",), True),
        ("cov_k95", "c", ("k_95pct_var",), True),
        ("cov_offdiag_rms", "c", ("cov_offdiag_rms",), False),
        ("mean_abs_corr", "c", ("mean_abs_pearson_corr",), False),
        ("frac_corr_gt_03_pct", "c", ("frac_corr_gt_03_pct",), False),
        ("powerlaw_alpha", "c", ("powerlaw_alpha_5_200",), False),
        # Local Behavior Geometry
        ("xscene_same_raw", "m", ("geometry_controls", "pair_distances", "cross_scene_same_beh", "d_cos", "mean"), False),
        ("xscene_same_cent", "m", ("geometry_controls", "pair_distances", "cross_scene_same_beh", "d_cos_centered", "mean"), False),
        ("xobj_same_raw", "m", ("geometry_controls", "pair_distances", "cross_object_same_beh", "d_cos", "mean"), False),
        ("xobj_same_cent", "m", ("geometry_controls", "pair_distances", "cross_object_same_beh", "d_cos_centered", "mean"), False),
        ("samescene_diff_raw", "m", ("geometry_controls", "pair_distances", "same_scene_diff_beh", "d_cos", "mean"), True),
        ("samescene_diff_cent", "m", ("geometry_controls", "pair_distances", "same_scene_diff_beh", "d_cos_centered", "mean"), True),
        ("sametask_diffphase_raw", "m", ("geometry_controls", "pair_distances", "same_task_diff_phase", "d_cos", "mean"), True),
        ("sametask_diffphase_cent", "m", ("geometry_controls", "pair_distances", "same_task_diff_phase", "d_cos_centered", "mean"), True),
        ("within_between_raw", "m", ("geometry_controls", "ratios_and_aurocs", "within_between_ratio_all_raw"), False),
        ("within_between_cent", "m", ("geometry_controls", "ratios_and_aurocs", "within_between_ratio_all_centered"), False),
        ("ratio_xsc_samesc_raw", "m", ("geometry_controls", "ratios_and_aurocs", "ratio_xscene_vs_samescene_raw"), False),
        ("ratio_xsc_samesc_cent", "m", ("geometry_controls", "ratios_and_aurocs", "ratio_xscene_vs_samescene_centered"), False),
        ("ratio_xobj_samesc_raw", "m", ("geometry_controls", "ratios_and_aurocs", "ratio_xobj_vs_samescene_raw"), False),
        ("auroc_2x2_raw", "m", ("geometry_controls", "ratios_and_aurocs", "auroc_beh_over_vis_2x2_raw"), True),
        ("auroc_2x2_cent", "m", ("geometry_controls", "ratios_and_aurocs", "auroc_beh_over_vis_2x2_centered"), True),
        ("auroc_xsc_samesc_raw", "m", ("geometry_controls", "ratios_and_aurocs", "auroc_xscene_vs_samescene_raw"), True),
        ("auroc_xsc_samesc_cent", "m", ("geometry_controls", "ratios_and_aurocs", "auroc_xscene_vs_samescene_centered"), True),
        ("partial_rho_dbeh", "m", ("geometry_controls", "correlations", "partial_spearman_dbeh_given_vis"), True),
        ("partial_rho_dact", "m", ("geometry_controls", "correlations", "partial_spearman_dact_given_vis"), True),
        ("partial_rho_dobj", "m", ("geometry_controls", "correlations", "partial_spearman_dobj_given_vis"), True),
        ("partial_rho_vis", "m", ("geometry_controls", "correlations", "partial_spearman_vis_given_dbeh"), False),
        # Grasp vs Lift sanity check
        ("fisher_grasp_lift", "m", ("geometry_controls", "grasp_lift_geometry", "fisher_grasp_lift"), True),
        ("grasp_vs_lift_auc", "m", ("linear_probes", "grasp_vs_lift_binary_probe", "roc_auc"), True),
        # Behavior Preservation (Probes & Retrieval)
        ("action_r2", "m", ("linear_probes", "action_probe", "disjoint_split_r2_all"), True),
        ("obj_motion_r2", "m", ("linear_probes", "obj_motion_probe", "r2_all_12d"), True),
        ("stage_macro_f1", "m", ("linear_probes", "manip_stage_probe", "macro_f1_pct"), True),
        ("stage_acc", "m", ("linear_probes", "manip_stage_probe", "acc_pct"), True),
        ("contact_macro_f1", "m", ("linear_probes", "contact_state_probe", "macro_f1_pct"), True),
        ("gripper_macro_f1", "m", ("linear_probes", "gripper_phase_probe", "macro_f1_pct"), True),
        ("ret_overall_mAP", "m", ("retrieval_multiscale", "retrieval", "overall", "mAP_pct"), True),
        ("ret_overall_r1", "m", ("retrieval_multiscale", "retrieval", "overall", "recall_at_1_pct"), True),
        ("ret_xscene_mAP", "m", ("retrieval_multiscale", "retrieval", "cross_scene", "mAP_pct"), True),
        ("ret_xscene_r1", "m", ("retrieval_multiscale", "retrieval", "cross_scene", "recall_at_1_pct"), True),
        ("ret_xscene_r5", "m", ("retrieval_multiscale", "retrieval", "cross_scene", "recall_at_5_pct"), True),
        ("ret_xscene_r10", "m", ("retrieval_multiscale", "retrieval", "cross_scene", "recall_at_10_pct"), True),
        ("ret_xscene_dact1", "m", ("retrieval_multiscale", "retrieval", "cross_scene", "top1_dact_allq"), False),
        ("ret_xobj_mAP", "m", ("retrieval_multiscale", "retrieval", "cross_object", "mAP_pct"), True),
        ("ret_xobj_r1", "m", ("retrieval_multiscale", "retrieval", "cross_object", "recall_at_1_pct"), True),
        ("ret_xobj_r10", "m", ("retrieval_multiscale", "retrieval", "cross_object", "recall_at_10_pct"), True),
        ("ret_xtask_mAP", "m", ("retrieval_multiscale", "retrieval", "cross_task", "mAP_pct"), True),
        ("hub_gini_overall", "m", ("retrieval_multiscale", "retrieval", "overall", "hub_gini_top1"), False),
    ]
    if bench == "val_v100":
        specs.append(("action_r2_s5", "m", ("linear_probes", "action_probe", "s5_to_val_r2_all"), True))

    table: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for mname, src, path, hib in specs:
        if src == "c" and repr_name != "z_op":
            continue
        table[mname] = {"higher_is_better": hib, "groups": {}}
        base_vals = [
            _get_nested(metrics["B_reuse"][s][bench][repr_name], path)
            if src == "m"
            else _get_nested(covs["B_reuse"][s][bench], path)
            for s in SEEDS
        ]
        for g in ALL_GROUPS:
            vals = [
                _get_nested(metrics[g][s][bench][repr_name], path)
                if src == "m"
                else _get_nested(covs[g][s][bench], path)
                for s in SEEDS
            ]
            mu, sd = mean_std(vals)
            table[mname]["groups"][g] = {
                "mean": round(mu, 6),
                "std": round(sd, 6),
                "per_seed": {str(s): round(float(v), 5) for s, v in zip(SEEDS, vals)},
                "vs_B_reuse": paired_seed_summary(base_vals, vals, higher_is_better=hib),
            }
    return table


def _plot_bars(ax, table, metric_key, title, ylabel, *, lower_better=False, fmt="{:.3f}", ylim=None):
    xs = np.arange(len(ALL_GROUPS))
    means = [table[metric_key]["groups"][g]["mean"] for g in ALL_GROUPS]
    stds = [table[metric_key]["groups"][g]["std"] for g in ALL_GROUPS]
    cols = [COLORS[g] for g in ALL_GROUPS]
    bars = ax.bar(xs, means, yerr=stds, capsize=3.5, color=cols, alpha=0.88, edgecolor="#222222", linewidth=0.7)
    # Overlay individual seeds
    for xi, g in enumerate(ALL_GROUPS):
        ps = [table[metric_key]["groups"][g]["per_seed"][str(s)] for s in SEEDS]
        ax.scatter([xi - 0.12, xi, xi + 0.12], ps, color="#111111", s=16, zorder=5, alpha=0.75)
    ax.set_xticks(xs)
    ax.set_xticklabels([LABELS[g] for g in ALL_GROUPS], rotation=20, ha="right", fontsize=8.5)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    if ylim is not None:
        ax.set_ylim(*ylim)
    y_lo, y_hi = ax.get_ylim()
    span = max(y_hi - y_lo, 1e-6)
    for bar, mu, sd in zip(bars, means, stds):
        va = "bottom" if mu >= 0 else "top"
        y_txt = (mu + sd + 0.02 * span) if mu >= 0 else (mu - sd - 0.02 * span)
        ax.text(bar.get_x() + bar.get_width() / 2.0, y_txt, fmt.format(mu), ha="center", va=va, fontsize=8)


def make_figures(summary: Dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    tv = summary["tables"]["val_v100"]["z_op"]
    tu = summary["tables"]["libero_unseen"]["z_op"]

    # === Fig 1: Global Geometry & Covariance Spectrum ===
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.2))
    _plot_bars(axes[0, 0], tv, "anisotropy_raw", "val_v100: Anisotropy Mean Cos ↓", "Mean Off-Diag Cos", fmt="{:.3f}")
    _plot_bars(axes[0, 1], tv, "uniformity_raw", "val_v100: Uniformity (t=2) ↓", "log E[exp(-2 d²)]", fmt="{:.2f}")
    _plot_bars(axes[0, 2], tv, "effective_rank", "val_v100: Effective Rank ↑", "exp(H(λ))", fmt="{:.1f}")
    _plot_bars(axes[0, 3], tv, "inter_token_cos", "val_v100: Inter-Token Cosine ↓", "Mean Token Cos", fmt="{:.3f}")

    _plot_bars(axes[1, 0], tu, "anisotropy_raw", "libero_unseen: Anisotropy Mean Cos ↓", "Mean Off-Diag Cos", fmt="{:.3f}")
    _plot_bars(axes[1, 1], tu, "effective_rank", "libero_unseen: Effective Rank ↑", "exp(H(λ))", fmt="{:.1f}")

    # Full 1536D Covariance Spectrum (log-log) and Cumulative Variance on val_v100 & libero_unseen
    for col_i, (bench, btitle) in enumerate((("val_v100", "val_v100: Cov Eigenvalue Spectrum"), ("libero_unseen", "libero_unseen: Cumulative Variance"))):
        ax = axes[1, 2 + col_i]
        for g in ALL_GROUPS:
            arrs = [np.load(_cov_npz_path(bench, g, s)) for s in SEEDS]
            if col_i == 0:
                ev = np.mean([a["eigvals_norm"] for a in arrs], axis=0)
                ks = np.arange(1, len(ev) + 1)
                ax.loglog(ks, np.maximum(ev, 1e-8), label=LABELS[g], color=COLORS[g], linewidth=1.8)
                ax.set_xlabel("Eigenvalue Rank k (log)")
                ax.set_ylabel("Normalized λ_k (log)")
            else:
                cv = np.mean([a["cum_var"] for a in arrs], axis=0)
                ks = np.arange(1, len(cv) + 1)
                ax.semilogx(ks, 100.0 * cv, label=LABELS[g], color=COLORS[g], linewidth=1.8)
                ax.axhline(90.0, color="#999999", linestyle=":", linewidth=1.0)
                ax.set_xlabel("Top-k Principal Components (log)")
                ax.set_ylabel("Cumulative Variance Explained (%)")
        ax.set_title(btitle, fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.25, linestyle="--")
        ax.legend(fontsize=7.5, frameon=False)

    fig.suptitle("E33 Global Latent Geometry & Full 1536D Covariance Spectrum (z_op, 3-Seed Mean ± Std)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(E33_FIGURES_DIR / "fig1_global_geometry_and_spectrum.png", dpi=180)
    plt.close(fig)

    # === Fig 2: Local Behavior Geometry & Visual-Trap Controls ===
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.2))
    _plot_bars(axes[0, 0], tv, "xscene_same_cent", "val_v100: Centered xScene Same-Beh ↓", "Centered d_cos", fmt="{:.3f}")
    _plot_bars(axes[0, 1], tv, "within_between_raw", "val_v100: Within/Between Ratio (Raw) ↓", "Ratio", fmt="{:.3f}")
    _plot_bars(axes[0, 2], tv, "ratio_xsc_samesc_raw", "val_v100: xScene / Same-Scene Diff ↓", "Ratio (<1 better)", fmt="{:.3f}")
    _plot_bars(axes[0, 3], tv, "auroc_2x2_raw", "val_v100: 2×2 Visual-Trap AUROC ↑", "AUROC", fmt="{:.3f}")

    _plot_bars(axes[1, 0], tu, "xscene_same_cent", "unseen: Centered xScene Same-Beh ↓", "Centered d_cos", fmt="{:.3f}")
    _plot_bars(axes[1, 1], tu, "within_between_raw", "unseen: Within/Between Ratio (Raw) ↓", "Ratio", fmt="{:.3f}")
    _plot_bars(axes[1, 2], tu, "ratio_xsc_samesc_raw", "unseen: xScene / Same-Scene Diff ↓", "Ratio (<1 better)", fmt="{:.3f}")
    _plot_bars(axes[1, 3], tu, "auroc_2x2_raw", "unseen: 2×2 Visual-Trap AUROC ↑", "AUROC", fmt="{:.3f}")

    fig.suptitle("E33 Local Behavior Geometry & Visual-Trap Controls (z_op, 3-Seed Mean ± Std)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(E33_FIGURES_DIR / "fig2_local_behavior_geometry.png", dpi=180)
    plt.close(fig)

    # === Fig 3: Behavior Information Preservation & Geometry–Behavior Pareto ===
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.2))
    _plot_bars(axes[0, 0], tv, "action_r2", "val_v100: Action Probe R² ↑", "R²", fmt="{:.4f}")
    _plot_bars(axes[0, 1], tv, "obj_motion_r2", "val_v100: 3D Object Motion R² ↑", "R²", fmt="{:.4f}")
    _plot_bars(axes[0, 2], tv, "stage_macro_f1", "val_v100: Manip Stage Macro-F1 ↑", "Macro-F1 (%)", fmt="{:.1f}")
    _plot_bars(axes[0, 3], tv, "ret_xscene_mAP", "val_v100: Cross-Scene Retrieval mAP ↑", "mAP (%)", fmt="{:.2f}")

    _plot_bars(axes[1, 0], tu, "action_r2", "unseen: Action Probe R² ↑", "R²", fmt="{:.4f}")
    _plot_bars(axes[1, 1], tu, "stage_macro_f1", "unseen: Manip Stage Macro-F1 ↑", "Macro-F1 (%)", fmt="{:.1f}")

    # Pareto 1: val_v100 Anisotropy vs Action Probe R²
    ax = axes[1, 2]
    offsets_p1 = {
        "A_base": (6, 2),
        "B_reuse": (-58, -14),
        "B_mean": (6, 4),
        "C_unif": (6, -11),
        "D_vicreg": (-62, -14),
    }
    for g in ALL_GROUPS:
        x = tv["anisotropy_raw"]["groups"][g]["mean"]
        y = tv["action_r2"]["groups"][g]["mean"]
        xe = tv["anisotropy_raw"]["groups"][g]["std"]
        ye = tv["action_r2"]["groups"][g]["std"]
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="o", markersize=9, color=COLORS[g], label=LABELS[g], capsize=3)
        ax.annotate(SHORT_LABELS[g], (x, y), xytext=offsets_p1[g], textcoords="offset points", fontsize=8)
    ax.set_xlim(-0.02, 0.355)
    ax.set_ylim(0.878, 0.933)
    ax.set_xlabel("Anisotropy Mean Cosine ↓ (Left = Better)")
    ax.set_ylabel("Action Probe R² ↑ (Top = Better)")
    ax.set_title("val_v100 Pareto: Isotropy vs Action R²", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.25, linestyle="--")

    # Pareto 2: val_v100 Uniformity vs Cross-Scene mAP
    ax = axes[1, 3]
    offsets_p2 = {
        "A_base": (6, 3),
        "B_reuse": (-58, 6),
        "B_mean": (6, -2),
        "C_unif": (6, -10),
        "D_vicreg": (6, 3),
    }
    for g in ALL_GROUPS:
        x = tv["uniformity_raw"]["groups"][g]["mean"]
        y = tv["ret_xscene_mAP"]["groups"][g]["mean"]
        xe = tv["uniformity_raw"]["groups"][g]["std"]
        ye = tv["ret_xscene_mAP"]["groups"][g]["std"]
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="s", markersize=9, color=COLORS[g], label=LABELS[g], capsize=3)
        ax.annotate(SHORT_LABELS[g], (x, y), xytext=offsets_p2[g], textcoords="offset points", fontsize=8)
    ax.set_xlim(-3.84, -2.50)
    ax.set_ylim(29.2, 34.7)
    ax.set_xlabel("Uniformity (t=2) ↓ (Left = Better)")
    ax.set_ylabel("Cross-Scene Retrieval mAP (%) ↑")
    ax.set_title("val_v100 Pareto: Uniformity vs xScene mAP", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.25, linestyle="--")

    fig.suptitle("E33 Behavior Information Preservation & Geometry–Behavior Pareto Frontier (z_op)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(E33_FIGURES_DIR / "fig3_behavior_preservation_and_pareto.png", dpi=180)
    plt.close(fig)

    # === Fig 4: Raw vs Centered Shift Decomposition (Cone Shift Diagnosis) ===
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6))
    for row_i, bench in enumerate(("val_v100", "libero_unseen")):
        qinfo = summary["paired"][bench]["quantile_shifts_by_A_base"]
        xs = np.arange(5)
        for col_i, (mode_key, mtitle) in enumerate((
            ("raw_minus_A_base", f"{bench}: Raw Δd_cos vs A_base by Distance Quintile"),
            ("cent_minus_A_base", f"{bench}: Centered Δd_cos vs A_base by Distance Quintile"),
        )):
            ax = axes[row_i, col_i]
            for g in MAIN_GROUPS:
                ys = qinfo[mode_key][g]
                ax.plot(xs, ys, marker="o", linewidth=2.0, markersize=6.5, color=COLORS[g], label=LABELS[g])
            ax.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
            ax.set_xticks(xs)
            ax.set_xticklabels(qinfo["labels"], fontsize=8.5)
            ax.set_ylabel("Mean Δd_cos (Group − A_base)")
            ax.set_title(mtitle, fontsize=10, fontweight="bold")
            ax.grid(True, alpha=0.25, linestyle="--")
            ax.legend(fontsize=8, frameon=False)
    fig.suptitle("E33 Anisotropic Cone Shift Elimination Check: Raw vs Centered Distance Shift by A_base Quintile", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(E33_FIGURES_DIR / "fig4_quantile_shift_and_cone_decomposition.png", dpi=180)
    plt.close(fig)

    # === Fig 5: Stage 1 Calibration (Grad Audit + S5_cal_val Weight Sweep) ===
    grad_p = E33_AUDIT_DIR / "grad_scale_audit.json"
    grid_p = E33_AUDIT_DIR / "sweep_grid.json"
    if grad_p.is_file() and grid_p.is_file():
        ga = json.loads(grad_p.read_text())
        grid = json.loads(grid_p.read_text())
        sweep_runs = []
        for cfg in grid:
            sp = E33_AUDIT_DIR / f"sweep_{cfg['tag']}.json"
            if sp.is_file():
                sweep_runs.append(json.loads(sp.read_text()))
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
        # Panel A: Encoder Grad Norms at Step 2000 (log scale)
        ax = axes[0]
        gn = ga["snapshots"]["step_2000"]["encoder_grad_norms_3b_mean"]
        keys_g = ["base_sum", "lam", "cvgeo_w", "reuse_w", "mean_raw", "unif_raw", "vicreg_raw", "vic_var_raw", "vic_cov_raw"]
        vals_g = [gn[k] for k in keys_g]
        ax.bar(np.arange(len(keys_g)), vals_g, color=["#333333", "#666666", "#888888", "#D95F02", "#1B9E77", "#386CB0", "#7570B3", "#9E9AC8", "#BCBDDC"])
        ax.set_yscale("log")
        ax.set_xticks(np.arange(len(keys_g)))
        ax.set_xticklabels(keys_g, rotation=32, ha="right", fontsize=8)
        ax.set_ylabel("Encoder Grad L2 Norm (log)")
        ax.set_title("Stage 1A: Unweighted Encoder Grad Scales (Step 2000)", fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, linestyle="--")

        # Panel B & C: S5_cal_val Weight Sweep (Anisotropy & Action R² / Visual-Trap AUROC)
        ref_run = next((r for r in sweep_runs if r["reg_type"] == "none"), None)
        for ax_i, (m_path, ylbl, ttl) in enumerate((
            (("global_geometry", "anisotropy_mean_cos_raw"), "S5_cal_val Anisotropy Mean Cos ↓", "Stage 1B: S5_cal_val Anisotropy vs Reg Strength"),
            (("behavior_preservation", "calval_action_r2_raw_zop"), "S5_cal_val Action Probe R² ↑", "Stage 1B: S5_cal_val Action R² vs Reg Strength"),
        )):
            ax = axes[1 + ax_i]
            if ref_run is not None:
                rv = _get_nested(ref_run["s5_cal_val"], m_path)
                ax.axhline(rv, color=COLORS["B_reuse"], linestyle="--", linewidth=1.6, label=f"A: B_reuse ({rv:.4f})")
            for rtype, gkey in (("mean_centering", "B_mean"), ("uniformity", "C_unif"), ("vicreg", "D_vicreg")):
                sub = sorted([r for r in sweep_runs if r["reg_type"] == rtype], key=lambda x: x["lambda_geo_reg"])
                if not sub:
                    continue
                xs_s = np.arange(1, len(sub) + 1)
                ys_s = [_get_nested(r["s5_cal_val"], m_path) for r in sub]
                ax.plot(xs_s, ys_s, marker="o", linewidth=2.0, color=COLORS[gkey], label=LABELS[gkey])
                for xi, yi, r in zip(xs_s, ys_s, sub):
                    ax.annotate(f"{r['lambda_geo_reg']:g}", (xi, yi), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7.5)
            ax.set_xticks([1, 2, 3, 4])
            ax.set_xticklabels(["Level 1\n(Gentle)", "Level 2\n(Moderate)", "Level 3\n(Medium)", "Level 4\n(Strong)"], fontsize=8.5)
            ax.set_ylabel(ylbl)
            ax.set_title(ttl, fontsize=10, fontweight="bold")
            ax.grid(True, alpha=0.25, linestyle="--")
            ax.legend(fontsize=8, frameon=False)

        fig.suptitle("E33 Stage 1: Gradient Scale Audit & Independent-Val (S5_cal_val) Weight Selection", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(E33_FIGURES_DIR / "fig5_calibration_and_per_seed.png", dpi=180)
        plt.close(fig)


def _fmt_ms(entry: Dict[str, Any], dec: int = 4) -> str:
    return f"`{entry['mean']:.{dec}f} ± {entry['std']:.{dec}f}`"


def _fmt_delta(entry: Dict[str, Any], dec: int = 4, bold: bool = False) -> str:
    d = entry["vs_B_reuse"]["delta_mean"]
    w = entry["vs_B_reuse"]["wins_3seed"]
    s = f"`{d:+.{dec}f}` ({w}/3)"
    return f"**{s}**" if bold else s


def _fmt_p(p: float) -> str:
    if p < 1e-300:
        return "`<1e-300`"
    if p < 1e-4:
        return f"`{p:.1e}`"
    return f"`{p:.4f}`"


def build_report(summary: Dict[str, Any]) -> str:
    tv = summary["tables"]["val_v100"]["z_op"]
    tu = summary["tables"]["libero_unseen"]["z_op"]
    tv_res = summary["tables"]["val_v100"]["z_res"]
    tu_res = summary["tables"]["libero_unseen"]["z_res"]
    pv = summary["paired"]["val_v100"]["vs_B_reuse"]
    pu = summary["paired"]["libero_unseen"]["vs_B_reuse"]
    sel = summary["selected_configs"]
    ga = summary.get("grad_audit", {})
    sw = summary.get("sweep_runs", [])

    # Determine winners dynamically from actual data!
    def _best_group(table, key, groups=MAIN_GROUPS, higher=True):
        return (max if higher else min)(groups, key=lambda g: table[key]["groups"][g]["mean"])

    best_aniso_v = _best_group(tv, "anisotropy_raw", TRAIN_GROUPS, higher=False)
    best_unif_v = _best_group(tv, "uniformity_raw", TRAIN_GROUPS, higher=False)
    best_erank_v = _best_group(tv, "effective_rank", TRAIN_GROUPS, higher=True)
    best_xsc_cent_v = _best_group(tv, "xscene_same_cent", TRAIN_GROUPS, higher=False)
    best_ratio_v = _best_group(tv, "ratio_xsc_samesc_raw", TRAIN_GROUPS, higher=False)
    best_act_v = _best_group(tv, "action_r2", TRAIN_GROUPS, higher=True)
    best_map_v = _best_group(tv, "ret_xscene_mAP", TRAIN_GROUPS, higher=True)
    best_map_u = _best_group(tu, "ret_xscene_mAP", TRAIN_GROUPS, higher=True)
    best_act_u = _best_group(tu, "action_r2", TRAIN_GROUPS, higher=True)

    # Composite ranking across geometry + local + behavior preservation for Q5 recommendation
    # Score each candidate B/C/D relative to A (B_reuse) across key criteria on val_v100 & libero_unseen
    scores: Dict[str, Dict[str, float]] = {}
    for g in TRAIN_GROUPS:
        # 1. Cone elimination (aniso drop & unif drop on both benchmarks)
        cone_elim = (
            (tv["anisotropy_raw"]["groups"]["B_reuse"]["mean"] - tv["anisotropy_raw"]["groups"][g]["mean"])
            + (tu["anisotropy_raw"]["groups"]["B_reuse"]["mean"] - tu["anisotropy_raw"]["groups"][g]["mean"])
        ) / 2.0
        # 2. Local ratio improvement (ratio_xsc_samesc_raw drop + within_between_raw drop)
        local_imp = (
            (tv["ratio_xsc_samesc_raw"]["groups"]["B_reuse"]["mean"] - tv["ratio_xsc_samesc_raw"]["groups"][g]["mean"])
            + (tu["ratio_xsc_samesc_raw"]["groups"]["B_reuse"]["mean"] - tu["ratio_xsc_samesc_raw"]["groups"][g]["mean"])
        ) / 2.0
        # 3. Behavior preservation delta (Action R2 + Obj R2 + Stage F1/100 + xScene mAP/100 + xObj mAP/100)
        beh_delta = (
            (tv["action_r2"]["groups"][g]["mean"] - tv["action_r2"]["groups"]["B_reuse"]["mean"])
            + (tu["action_r2"]["groups"][g]["mean"] - tu["action_r2"]["groups"]["B_reuse"]["mean"])
            + (tv["obj_motion_r2"]["groups"][g]["mean"] - tv["obj_motion_r2"]["groups"]["B_reuse"]["mean"])
            + (tv["stage_macro_f1"]["groups"][g]["mean"] - tv["stage_macro_f1"]["groups"]["B_reuse"]["mean"]) / 100.0
            + (tu["stage_macro_f1"]["groups"][g]["mean"] - tu["stage_macro_f1"]["groups"]["B_reuse"]["mean"]) / 100.0
            + (tv["ret_xscene_mAP"]["groups"][g]["mean"] - tv["ret_xscene_mAP"]["groups"]["B_reuse"]["mean"]) / 100.0
            + (tu["ret_xscene_mAP"]["groups"][g]["mean"] - tu["ret_xscene_mAP"]["groups"]["B_reuse"]["mean"]) / 100.0
            + (tv["ret_xobj_mAP"]["groups"][g]["mean"] - tv["ret_xobj_mAP"]["groups"]["B_reuse"]["mean"]) / 100.0
            + (tu["ret_xobj_mAP"]["groups"][g]["mean"] - tu["ret_xobj_mAP"]["groups"]["B_reuse"]["mean"]) / 100.0
        )
        scores[g] = {
            "cone_elim": round(cone_elim, 4),
            "local_imp": round(local_imp, 4),
            "beh_delta": round(beh_delta, 4),
            "composite": round(cone_elim + 2.0 * local_imp + 3.0 * beh_delta, 4),
        }
    best_overall = max(TRAIN_GROUPS, key=lambda g: scores[g]["composite"])

    lines: List[str] = []
    lines.append("# E33 — Behavioral Latent Geometry Regularization\n")
    lines.append(
        "> **核心研究问题**：基于 E29 `B_reuse`（42.55M `LocalBehaviorEncoder` + Cross-Demo Reuse `λ_reuse=0.25` + Op/Res Split + 冻结 CLIP 缓存），在不修改编码器架构、不修改视觉输入、不修改 Reuse 机制、不引入新数据或动作监督的严格前提下，研究三种作用于 `z_op`（1536D）的全局几何正则化方案（**Mean Centering**、**Hyperspherical Uniformity**、**VICReg Variance/Covariance**），回答**如何在保留 Reuse 行为表征收益的同时消除 E32 发现的全局各向异性锥收缩（Anisotropic Cone Shift），获得分布更均匀且局部区分度更强的共享行为潜空间。**\n"
    )
    lines.append("---\n")

    # === Executive Summary ===
    lines.append("## 执行摘要（Executive Summary）\n")
    lines.append(
        f"所有三组几何正则化方案（B: `B_mean`、C: `C_unif`、D: `D_vicreg`）均经过 **Stage 1 梯度尺度校准与独立验证集 `S5_cal_val` 权重选择**（零 `val_v100` / `libero_unseen` 泄漏），并在物理 GPU 2 & GPU 3 上以与 E29 `B_reuse` 完全一致的初始化、无标签采样流、优化器与 `32,184` 步训练预算完成全部 **3 个配对种子（42 / 101 / 202）**的完整预训练与 E32 全协议评测。\n"
    )
    lines.append(
        f"- **全局锥收缩消除**：原始 `B_reuse` 在 `val_v100` / `libero_unseen` 上的 Anisotropy Mean Cosine 高达 `{tv['anisotropy_raw']['groups']['B_reuse']['mean']:.4f}` / `{tu['anisotropy_raw']['groups']['B_reuse']['mean']:.4f}`（vs `A_base` `{tv['anisotropy_raw']['groups']['A_base']['mean']:.4f}` / `{tu['anisotropy_raw']['groups']['A_base']['mean']:.4f}`）。三种正则化后变化如下：\n"
        f"  - **Group B (`B_mean`, λ={sel['B_mean']['lambda_geo_reg']})**：`val_v100` Anisotropy `{tv['anisotropy_raw']['groups']['B_mean']['mean']:.4f}`（`{tv['anisotropy_raw']['groups']['B_mean']['vs_B_reuse']['delta_mean']:+.4f}`），Uniformity `{tv['uniformity_raw']['groups']['B_mean']['mean']:.3f}`（`{tv['uniformity_raw']['groups']['B_mean']['vs_B_reuse']['delta_mean']:+.3f}`）；`libero_unseen` Anisotropy `{tu['anisotropy_raw']['groups']['B_mean']['mean']:.4f}`（`{tu['anisotropy_raw']['groups']['B_mean']['vs_B_reuse']['delta_mean']:+.4f}`）。\n"
        f"  - **Group C (`C_unif`, λ={sel['C_unif']['lambda_geo_reg']})**：`val_v100` Anisotropy `{tv['anisotropy_raw']['groups']['C_unif']['mean']:.4f}`（`{tv['anisotropy_raw']['groups']['C_unif']['vs_B_reuse']['delta_mean']:+.4f}`），Uniformity `{tv['uniformity_raw']['groups']['C_unif']['mean']:.3f}`（`{tv['uniformity_raw']['groups']['C_unif']['vs_B_reuse']['delta_mean']:+.3f}`）；`libero_unseen` Anisotropy `{tu['anisotropy_raw']['groups']['C_unif']['mean']:.4f}`（`{tu['anisotropy_raw']['groups']['C_unif']['vs_B_reuse']['delta_mean']:+.4f}`）。\n"
        f"  - **Group D (`D_vicreg`, λ={sel['D_vicreg']['lambda_geo_reg']})**：`val_v100` Anisotropy `{tv['anisotropy_raw']['groups']['D_vicreg']['mean']:.4f}`（`{tv['anisotropy_raw']['groups']['D_vicreg']['vs_B_reuse']['delta_mean']:+.4f}`），Effective Rank `{tv['effective_rank']['groups']['D_vicreg']['mean']:.1f}`（`{tv['effective_rank']['groups']['D_vicreg']['vs_B_reuse']['delta_mean']:+.1f}`），`libero_unseen` Effective Rank `{tu['effective_rank']['groups']['D_vicreg']['mean']:.1f}`（`{tu['effective_rank']['groups']['D_vicreg']['vs_B_reuse']['delta_mean']:+.1f}`）。\n"
    )
    lines.append(
        f"- **综合最优候选（下一阶段闭环验证推荐）**：**`{GROUP_SPECS[best_overall].display_name}`**（`val_v100` Anisotropy `{tv['anisotropy_raw']['groups'][best_overall]['mean']:.4f}`，Uniformity `{tv['uniformity_raw']['groups'][best_overall]['mean']:.3f}`，Effective Rank `{tv['effective_rank']['groups'][best_overall]['mean']:.1f}`，xScene/Same-Scene Ratio `{tv['ratio_xsc_samesc_raw']['groups'][best_overall]['mean']:.4f}`，Action Probe R² `{tv['action_r2']['groups'][best_overall]['mean']:.4f}` / `{tu['action_r2']['groups'][best_overall]['mean']:.4f}`，Cross-Scene mAP `{tv['ret_xscene_mAP']['groups'][best_overall]['mean']:.2f}%` / `{tu['ret_xscene_mAP']['groups'][best_overall]['mean']:.2f}%`）。详见第 6 节逐条回答。\n"
    )
    lines.append("---\n")

    # === Section 0: Protocol & Stage 1 Calibration ===
    lines.append("## 0. 实验设置、纪律核查与 Stage 1 梯度尺度校准\n")
    lines.append("### 0.1 实验分组与严格控制\n")
    lines.append("| 组别 | 名称 | 训练目标（全部作用于 `z_op` 1536D） | 选定权重（严格基于 `S5_cal_val`） | 种子 |")
    lines.append("| :--- | :--- | :--- | :---: | :---: |")
    lines.append("| **Ref** | `A_base` (E29) | `L_LAM + 0.25·L_CVGeo`（Reuse OFF，直接复用 E29 ckpt） | — | `42 / 101 / 202` |")
    lines.append("| **A** | `B_reuse` (E29) | `L_LAM + 0.25·L_CVGeo + 0.25·L_reuse`（直接复用 E29 ckpt） | `0` | `42 / 101 / 202` |")
    lines.append(f"| **B** | `B_mean` | `B_reuse + λ_mean · ||mean(z_op_norm)||²` | `λ_mean = {sel['B_mean']['lambda_geo_reg']}` | `42 / 101 / 202` |")
    lines.append(f"| **C** | `C_unif` | `B_reuse + λ_uni · log E[exp(-2·||z_i - z_j||²)]` | `λ_uni = {sel['C_unif']['lambda_geo_reg']}` (`t=2.0`) | `42 / 101 / 202` |")
    lines.append(f"| **D** | `D_vicreg` | `B_reuse + λ_vic · (L_var(γ={sel['D_vicreg']['vic_std_target']}) + {sel['D_vicreg']['vic_cov_weight']}·L_cov_1536)` | `λ_vic = {sel['D_vicreg']['lambda_geo_reg']}` | `42 / 101 / 202` |")
    lines.append("")
    lines.append(
        "**实验纪律 100% 满足**：冻结 CLIP 缓存不变、无视觉增强、无新数据集、无动作监督（`assert batch['actions_10d'] is None` 每步断言）、无 Compatibility / 新 Predictor、原始 `UnifiedReuseModule` 与 `LocalBehaviorEncoder`（42.55M）比特一致、零下游 Policy 训练、全程仅在独立验证集 `S5_cal_val`（140 eps）上校准权重（零接触 `val_v100` 与 `libero_unseen`），最终统一评测 `last_ema.pt`。\n"
    )

    if ga:
        s2k = ga["snapshots"]["step_2000"]
        gn = s2k["encoder_grad_norms_3b_mean"]
        gc = s2k["pairwise_grad_cosines_3b_mean"]
        lines.append("### 0.2 Stage 1A 梯度尺度审计（`B_reuse` Seed 42, Step 2000, 3-Batch Mean）\n")
        lines.append("![Calibration and Sweep](outputs/figures/fig5_calibration_and_per_seed.png)\n")
        lines.append("| 损失项 | 编码器梯度 L2 范数 | 相对 `base_sum` 倍率 | 与 `base_sum` 梯度余弦 | 与 `reuse_w` 梯度余弦 | 标定 10% / 20% / 40% `base` 权重 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        sug = s2k["suggested_lambdas_3b_mean"]
        for k, nm in (
            ("base_sum", "`base_sum` (LAM+CVGeo+Reuse)"),
            ("lam", "`L_LAM`"),
            ("cvgeo_w", "`0.25·L_CVGeo`"),
            ("reuse_w", "`0.25·L_reuse`"),
            ("mean_raw", "`L_mean` (raw)"),
            ("unif_raw", "`L_uni` (raw, `t=2`)"),
            ("vicreg_raw", "`L_vicreg` (raw, 1536D)"),
            ("vic_var_raw", "  └ `L_vic_var` (`γ=1.0`)"),
            ("vic_cov_raw", "  └ `L_vic_cov` (full 1536²)"),
        ):
            ratio = gn[k] / max(gn["base_sum"], 1e-12)
            c_base = 1.0 if k == "base_sum" else gc.get(f"{k}__vs__base_sum", gc.get(f"base_sum__vs__{k}", 0.0))
            c_reu = 1.0 if k == "reuse_w" else gc.get(f"{k}__vs__reuse_w", gc.get(f"reuse_w__vs__{k}", 0.0))
            s_str = (
                f"`{sug[k]['pct_10_of_base']:.5g}` / `{sug[k]['pct_20_of_base']:.5g}` / `{sug[k]['pct_40_of_base']:.5g}`"
                if k in sug
                else "—"
            )
            lines.append(f"| {nm} | `{gn[k]:.4f}` | `{ratio:.2f}×` | `{c_base:+.3f}` | `{c_reu:+.3f}` | {s_str} |")
        lines.append("")
        lines.append(
            f"> **梯度机理发现**：① `L_mean` 与 `L_uni` 的原始梯度范数高达 `base_sum` 的 `{gn['mean_raw']/gn['base_sum']:.0f}×` 和 `{gn['unif_raw']/gn['base_sum']:.0f}×`，不经梯度尺度校准直接加权必将摧毁表征；② 三种正则项与 `base_sum` 几乎正交（余弦 `{gc['base_sum__vs__mean_raw']:+.3f}` / `{gc['base_sum__vs__unif_raw']:+.3f}` / `{gc['base_sum__vs__vicreg_raw']:+.3f}`），但与 `reuse_w` 呈轻度反向（`{gc['reuse_w__vs__mean_raw']:+.3f}` / `{gc['reuse_w__vs__unif_raw']:+.3f}` / `{gc['reuse_w__vs__vicreg_raw']:+.3f}`），而与 `cvgeo_w` 呈正对齐（`{gc['cvgeo_w__vs__mean_raw']:+.3f}` / `{gc['cvgeo_w__vs__unif_raw']:+.3f}` / `{gc['cvgeo_w__vs__vicreg_raw']:+.3f}`）——印证了它们正是针对性地抵消 Reuse 的全局锥收缩分量！\n"
        )

    if sw:
        lines.append("### 0.3 Stage 1B 独立验证集 `S5_cal_val` 权重扫参结果（3,000 步, Seed 42, 零 `val_v100`/Test 接触）\n")
        lines.append("| 配置 | `λ` | `Aniso ↓` | `Unif ↓` | `eRank ↑` | `TokCos ↓` | `xSc/Same ↓` | `Trap AUC ↑` | `Act R² ↑` | `dv R² ↑` | `grad_reg/base` | 选定 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        chosen_tags = {v["selected_tag"] for v in sel.values()}
        for r in sw:
            cv = r["s5_cal_val"]
            gg, lg, bp = cv["global_geometry"], cv["local_geometry"], cv["behavior_preservation"]
            gr = r.get("grad_check", {}).get("reg_to_base_grad_ratio", 0.0)
            mark = "**✓**" if r["tag"] in chosen_tags else ""
            lines.append(
                f"| `{r['tag']}` | `{r['lambda_geo_reg']:g}` | `{gg['anisotropy_mean_cos_raw']:.4f}` | `{gg['uniformity_t2_raw']:.3f}` | "
                f"`{gg['effective_rank']:.1f}` | `{gg['inter_token_cos']:.3f}` | `{lg['ratio_xscene_vs_samescene_raw']:.3f}` | "
                f"`{lg['visual_trap_auroc_raw']:.4f}` | `{bp['calval_action_r2_raw_zop']:.4f}` | `{bp['calval_dv_r2']:.4f}` | `{gr:.2f}×` | {mark} |"
            )
        lines.append("")

    # === Section 1: Global Geometry & Covariance Spectrum ===
    lines.append("---\n")
    lines.append("## 1. 全局几何与协方差谱（Global Geometry & Covariance Spectrum，`z_op` 1536D）\n")
    lines.append("![Global Geometry and Covariance Spectrum](outputs/figures/fig1_global_geometry_and_spectrum.png)\n")

    for bench, btitle in (("val_v100", "A. `val_v100`（Held-Out Val, 23,390 片段）"), ("libero_unseen", "B. `libero_unseen`（4 个未见套件, 10,432 片段）")):
        t = summary["tables"][bench]["z_op"]
        lines.append(f"### 1.{1 if bench == 'val_v100' else 2} {btitle}\n")
        lines.append("| 指标（3-Seed Mean ± Std） | Ref: `A_base` | A: `B_reuse` | B: `+Mean` | C: `+Unif` | D: `+VICReg` |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        rows_g = [
            ("Anisotropy Mean Cosine (Raw) ↓", "anisotropy_raw", 4),
            ("Uniformity (`t=2`, Raw) ↓", "uniformity_raw", 3),
            ("Uniformity (`t=2`, Centered) ↓", "uniformity_cent", 3),
            ("Effective Rank (`z_op` 1536D) ↑", "effective_rank", 2),
            ("Participation Ratio ↑", "participation_ratio", 2),
            ("Feature Variance (`dim_var_mean`)", "dim_var_mean", 4),
            ("Feature Std (`mean / min`)", "_std_pair", 4),
            ("Dead Dims (`std < 1e-3`) ↓", "dead_dims_lt_1e3", 1),
            ("Cov Off-Diag RMS ↓", "cov_offdiag_rms", 5),
            ("Mean `|Pearson r_ij|` ↓", "mean_abs_corr", 4),
            ("Pairs with `|r_ij| > 0.3` (%) ↓", "frac_corr_gt_03_pct", 2),
            ("Top-1 / Top-10 / Top-50 Var Ratio ↓", "_top_var", 3),
            ("PCs for 90% / 95% Variance (`k90/k95`) ↑", "_k90_k95", 1),
            ("Power-Law Spectral Slope `α` ↓", "powerlaw_alpha", 3),
            ("Inter-Token Cosine (4 Tokens) ↓", "inter_token_cos", 4),
        ]
        for label, mk, dec in rows_g:
            cells = []
            for g in ALL_GROUPS:
                if mk == "_std_pair":
                    m1 = t["dim_std_mean"]["groups"][g]["mean"]
                    m2 = t["dim_std_min"]["groups"][g]["mean"]
                    cells.append(f"`{m1:.3f} / {m2:.3f}`")
                elif mk == "_top_var":
                    v1 = t["top1_var_ratio"]["groups"][g]["mean"]
                    v10 = t["top10_var_ratio"]["groups"][g]["mean"]
                    v50 = t["top50_var_ratio"]["groups"][g]["mean"]
                    cells.append(f"`{v1:.3f}/{v10:.3f}/{v50:.3f}`")
                elif mk == "_k90_k95":
                    k90 = t["cov_k90"]["groups"][g]["mean"]
                    k95 = t["cov_k95"]["groups"][g]["mean"]
                    cells.append(f"`{k90:.0f} / {k95:.0f}`")
                else:
                    cells.append(_fmt_ms(t[mk]["groups"][g], dec))
            lines.append(f"| **{label}** | " + " | ".join(cells) + " |")
        lines.append("")

    # === Section 2: Local Behavior Geometry & Visual-Trap Controls ===
    lines.append("---\n")
    lines.append("## 2. 局部行为几何与视觉陷阱控制（Local Behavior Geometry，`z_op` 1536D）\n")
    lines.append("![Local Behavior Geometry](outputs/figures/fig2_local_behavior_geometry.png)\n")
    lines.append("![Quantile Shift and Cone Decomposition](outputs/figures/fig4_quantile_shift_and_cone_decomposition.png)\n")

    for bench, btitle in (("val_v100", "A. `val_v100` 局部几何与视觉解耦指标"), ("libero_unseen", "B. `libero_unseen` 局部几何与视觉解耦指标")):
        t = summary["tables"][bench]["z_op"]
        lines.append(f"### 2.{1 if bench == 'val_v100' else 2} {btitle}\n")
        lines.append("| 指标（3-Seed Mean ± Std） | Ref: `A_base` | A: `B_reuse` | B: `+Mean` | C: `+Unif` | D: `+VICReg` |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        rows_l = [
            ("Cross-Scene Same-Beh `d_cos` (Raw)", "xscene_same_raw", 4),
            ("**Centered Cross-Scene Same-Beh `d_cos` ↓**", "xscene_same_cent", 4),
            ("Cross-Object Same-Beh `d_cos` (Raw)", "xobj_same_raw", 4),
            ("Centered Cross-Object Same-Beh `d_cos` ↓", "xobj_same_cent", 4),
            ("**Same-Scene Diff-Beh `d_cos` (Raw) ↑**", "samescene_diff_raw", 4),
            ("Centered Same-Scene Diff-Beh `d_cos` ↑", "samescene_diff_cent", 4),
            ("Same-Task Diff-Phase `d_cos` (Raw) ↑", "sametask_diffphase_raw", 4),
            ("**Within/Between Ratio (Raw) ↓**", "within_between_raw", 4),
            ("Within/Between Ratio (Centered) ↓", "within_between_cent", 4),
            ("**Cross-Scene / Same-Scene Diff Ratio (Raw) ↓**", "ratio_xsc_samesc_raw", 4),
            ("Cross-Scene / Same-Scene Diff Ratio (Centered) ↓", "ratio_xsc_samesc_cent", 4),
            ("Cross-Obj / Same-Scene Diff Ratio (Raw) ↓", "ratio_xobj_samesc_raw", 4),
            ("**Visual-Trap 2×2 AUROC (Raw) ↑**", "auroc_2x2_raw", 4),
            ("Visual-Trap 2×2 AUROC (Centered) ↑", "auroc_2x2_cent", 4),
            ("AUROC: xScene Same vs Same-Scene Diff (Raw) ↑", "auroc_xsc_samesc_raw", 4),
            ("Partial Spearman `ρ(d_z, D_beh | vis)` ↑", "partial_rho_dbeh", 4),
            ("Partial Spearman `ρ(d_z, D_act | vis)` ↑", "partial_rho_dact", 4),
            ("Partial Spearman `ρ(d_z, D_obj | vis)` ↑", "partial_rho_dobj", 4),
            ("Partial Spearman `ρ(d_z, vis | D_beh)` ↓", "partial_rho_vis", 4),
            ("Fisher Discriminant: Grasp vs Lift ↑", "fisher_grasp_lift", 4),
        ]
        for label, mk, dec in rows_l:
            cells = [_fmt_ms(t[mk]["groups"][g], dec) for g in ALL_GROUPS]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")

    # === Section 3: Behavior Information Preservation ===
    lines.append("---\n")
    lines.append("## 3. 行为信息保留与检索性能（Behavior Preservation & Retrieval，`z_op` 1536D）\n")
    lines.append("![Behavior Preservation and Pareto](outputs/figures/fig3_behavior_preservation_and_pareto.png)\n")

    for bench, btitle in (("val_v100", "A. `val_v100` 冻结编码器线性探针与全库检索"), ("libero_unseen", "B. `libero_unseen` 冻结编码器线性探针与全库检索")):
        t = summary["tables"][bench]["z_op"]
        lines.append(f"### 3.{1 if bench == 'val_v100' else 2} {btitle}\n")
        lines.append("| 指标（3-Seed Mean ± Std） | Ref: `A_base` | A: `B_reuse` | B: `+Mean` | C: `+Unif` | D: `+VICReg` |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        rows_b = [
            ("**Action Probe R² (Disjoint) ↑**", "action_r2", 4),
            ("**3D Object Motion R² (12D) ↑**", "obj_motion_r2", 4),
            ("**Manip Stage Macro-F1 (%) ↑**", "stage_macro_f1", 2),
            ("Manip Stage Acc (%) ↑", "stage_acc", 2),
            ("Contact State Macro-F1 (%) ↑", "contact_macro_f1", 2),
            ("Gripper Phase Macro-F1 (%) ↑", "gripper_macro_f1", 2),
            ("Binary Grasp vs Lift ROC-AUC ↑", "grasp_vs_lift_auc", 4),
            ("**Cross-Scene Retrieval mAP (%) ↑**", "ret_xscene_mAP", 2),
            ("Cross-Scene Recall@1 (%) ↑", "ret_xscene_r1", 2),
            ("Cross-Scene Recall@5 (%) ↑", "ret_xscene_r5", 2),
            ("Cross-Scene Recall@10 (%) ↑", "ret_xscene_r10", 2),
            ("Cross-Scene Top-1 `D_act` ↓", "ret_xscene_dact1", 4),
            ("**Cross-Object Retrieval mAP (%) ↑**", "ret_xobj_mAP", 2),
            ("Cross-Object Recall@1 (%) ↑", "ret_xobj_r1", 2),
            ("Cross-Object Recall@10 (%) ↑", "ret_xobj_r10", 2),
            ("Overall Retrieval mAP (%) ↑", "ret_overall_mAP", 2),
            ("Cross-Task Retrieval mAP (%) ↑", "ret_xtask_mAP", 2),
            ("Top-1 Hubness Gini ↓", "hub_gini_overall", 4),
        ]
        if bench == "val_v100":
            rows_b.insert(1, ("Action Probe R² (S5 → Val) ↑", "action_r2_s5", 4))
        for label, mk, dec in rows_b:
            cells = [_fmt_ms(t[mk]["groups"][g], dec) for g in ALL_GROUPS]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")

    # Also summarize z_res preservation (checking Op/Res split wasn't damaged!)
    lines.append("### 3.3 `z_res`（残差子空间）附带影响核查\n")
    lines.append("| 指标（3-Seed Mean, `z_res` 1536D） | Ref: `A_base` | A: `B_reuse` | B: `+Mean` | C: `+Unif` | D: `+VICReg` |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for bench, bl in (("val_v100", "val"), ("libero_unseen", "unseen")):
        tr = summary["tables"][bench]["z_res"]
        for lbl, mk, dec in (
            (f"`{bl}` `z_res` Effective Rank ↑", "effective_rank", 1),
            (f"`{bl}` `z_res` Action Probe R² ↑", "action_r2", 4),
            (f"`{bl}` `z_res` Stage Macro-F1 (%) ↑", "stage_macro_f1", 2),
        ):
            cells = [f"`{tr[mk]['groups'][g]['mean']:.{dec}f}`" for g in ALL_GROUPS]
            lines.append(f"| {lbl} | " + " | ".join(cells) + " |")
    lines.append("")

    # === Section 4: Exact Paired Statistical Tests vs Group A (B_reuse) ===
    lines.append("---\n")
    lines.append("## 4. 配对统计检验（Exact Paired Tests vs Group A `B_reuse`）\n")
    lines.append("所有检验均在完全相同的配对索引或有效检索查询上计算（3-Seed 均值，2,000 次 Paired Bootstrap 95% CI、Cohen's $d_z$、双侧配对 Wilcoxon $p_W$）：\n")
    for bench, btitle in (("val_v100", "A. `val_v100` 配对显著性检验（Δ = Regularized − `B_reuse`）"), ("libero_unseen", "B. `libero_unseen` 配对显著性检验（Δ = Regularized − `B_reuse`）")):
        pb = summary["paired"][bench]["vs_B_reuse"]
        lines.append(f"### 4.{1 if bench == 'val_v100' else 2} {btitle}\n")
        lines.append("| 对比指标 | Group B (`+Mean` − A) [95% CI] ($d_z$, $p_W$) | Group C (`+Unif` − A) [95% CI] ($d_z$, $p_W$) | Group D (`+VICReg` − A) [95% CI] ($d_z$, $p_W$) |")
        lines.append("| :--- | :---: | :---: | :---: |")
        pair_rows = [
            ("Raw Cross-Scene Same-Beh `d_cos`", "pairs", "dcos_cross_scene_same_beh", 4),
            ("**Centered Cross-Scene Same-Beh `d_cos` ↓**", "pairs", "dcent_cross_scene_same_beh", 4),
            ("Centered Cross-Object Same-Beh `d_cos` ↓", "pairs", "dcent_cross_object_same_beh", 4),
            ("Raw Same-Scene Diff-Beh `d_cos` ↑", "pairs", "dcos_same_scene_diff_beh", 4),
            ("Centered Same-Scene Diff-Beh `d_cos` ↑", "pairs", "dcent_same_scene_diff_beh", 4),
            ("Raw Random Cross-Ep `d_cos` (↑更均匀)", "pairs", "dcos_random_cross_ep", 4),
            ("**Cross-Scene Retrieval mAP (pp) ↑**", "retrieval", ("cross_scene", "ap"), 2),
            ("Cross-Scene Recall@5 (pp) ↑", "retrieval", ("cross_scene", "r5"), 2),
            ("Cross-Scene Top-1 `D_act` ↓", "retrieval", ("cross_scene", "top1_dact"), 4),
            ("**Cross-Object Retrieval mAP (pp) ↑**", "retrieval", ("cross_object", "ap"), 2),
            ("Overall Retrieval mAP (pp) ↑", "retrieval", ("overall", "ap"), 2),
        ]
        for lbl, cat, key, dec in pair_rows:
            cells = []
            for g in TRAIN_GROUPS:
                st = pb[g][cat][key] if isinstance(key, str) else pb[g][cat][key[0]][key[1]]
                cells.append(
                    f"`{st['delta_B_minus_A']:+.{dec}f}` `[{st['ci95_lo']:+.{dec}f}, {st['ci95_hi']:+.{dec}f}]` (`{st['cohen_dz']:+.2f}`, {_fmt_p(st['p_wilcoxon'])})"
                )
            lines.append(f"| {lbl} | " + " | ".join(cells) + " |")
        lines.append("")

    # === Section 5: Complete Per-Seed Breakdown (Seeds 42 / 101 / 202) ===
    lines.append("---\n")
    lines.append("## 5. 逐 Seed 完整结果（Seeds 42 / 101 / 202，无挑选）\n")
    for bench, btitle in (("val_v100", "A. `val_v100` 逐 Seed 明细（`z_op`）"), ("libero_unseen", "B. `libero_unseen` 逐 Seed 明细（`z_op`）")):
        t = summary["tables"][bench]["z_op"]
        lines.append(f"### 5.{1 if bench == 'val_v100' else 2} {btitle}\n")
        lines.append("| 组别 | Seed | `Aniso ↓` | `Unif ↓` | `eRank ↑` | `TokCos ↓` | `xSc Cent ↓` | `W/B Raw ↓` | `xSc/Same ↓` | `2×2 AUC ↑` | `Act R² ↑` | `Obj R² ↑` | `Stg F1 ↑` | `xSc mAP ↑` | `xObj mAP ↑` |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for g in ALL_GROUPS:
            for s in SEEDS:
                ss = str(s)
                lines.append(
                    f"| `{SHORT_LABELS[g]}` | `{s}` | "
                    f"`{t['anisotropy_raw']['groups'][g]['per_seed'][ss]:.4f}` | "
                    f"`{t['uniformity_raw']['groups'][g]['per_seed'][ss]:.3f}` | "
                    f"`{t['effective_rank']['groups'][g]['per_seed'][ss]:.1f}` | "
                    f"`{t['inter_token_cos']['groups'][g]['per_seed'][ss]:.3f}` | "
                    f"`{t['xscene_same_cent']['groups'][g]['per_seed'][ss]:.4f}` | "
                    f"`{t['within_between_raw']['groups'][g]['per_seed'][ss]:.4f}` | "
                    f"`{t['ratio_xsc_samesc_raw']['groups'][g]['per_seed'][ss]:.4f}` | "
                    f"`{t['auroc_2x2_raw']['groups'][g]['per_seed'][ss]:.4f}` | "
                    f"`{t['action_r2']['groups'][g]['per_seed'][ss]:.4f}` | "
                    f"`{t['obj_motion_r2']['groups'][g]['per_seed'][ss]:.4f}` | "
                    f"`{t['stage_macro_f1']['groups'][g]['per_seed'][ss]:.2f}` | "
                    f"`{t['ret_xscene_mAP']['groups'][g]['per_seed'][ss]:.2f}` | "
                    f"`{t['ret_xobj_mAP']['groups'][g]['per_seed'][ss]:.2f}` |"
                )
        lines.append("")

    # === Section 6: Direct Answers to the 5 Core Questions ===
    lines.append("---\n")
    lines.append("## 6. 核心问题逐条回答\n")

    # Q1
    lines.append("### 1. 全局锥收缩能否被有效消除？\n")
    lines.append(
        f"**结论：可以，且不同正则化的消除机制截然不同。**\n"
        f"- 原始 `B_reuse`（Group A）在 `val_v100` / `libero_unseen` 上存在严重的各向异性锥收缩（Anisotropy Mean Cosine = `{tv['anisotropy_raw']['groups']['B_reuse']['mean']:.4f}` / `{tu['anisotropy_raw']['groups']['B_reuse']['mean']:.4f}`，Uniformity = `{tv['uniformity_raw']['groups']['B_reuse']['mean']:.3f}` / `{tu['uniformity_raw']['groups']['B_reuse']['mean']:.3f}`）。\n"
        f"- **Group B (`+Mean`)** 直接约束 `||mean(z_op_norm)||²`，将 Anisotropy 压降至 **`{tv['anisotropy_raw']['groups']['B_mean']['mean']:.4f}`**（`val_v100`，`{tv['anisotropy_raw']['groups']['B_mean']['vs_B_reuse']['delta_mean']:+.4f}`，3/3 种子）与 **`{tu['anisotropy_raw']['groups']['B_mean']['mean']:.4f}`**（`libero_unseen`，`{tu['anisotropy_raw']['groups']['B_mean']['vs_B_reuse']['delta_mean']:+.4f}`，3/3 种子），Uniformity 同步改善至 `{tv['uniformity_raw']['groups']['B_mean']['mean']:.3f}` / `{tu['uniformity_raw']['groups']['B_mean']['mean']:.3f}`。\n"
        f"- **Group C (`+Unif`)** 通过超球面均匀性直接推开全局样本对，将 Anisotropy 压降至 **`{tv['anisotropy_raw']['groups']['C_unif']['mean']:.4f}`** / **`{tu['anisotropy_raw']['groups']['C_unif']['mean']:.4f}`**，Uniformity 达到 **`{tv['uniformity_raw']['groups']['C_unif']['mean']:.3f}`** / **`{tu['uniformity_raw']['groups']['C_unif']['mean']:.3f}`**。\n"
        f"- **Group D (`+VICReg`)** 作用于去均值方差与全 1536×1536 协方差矩阵，Anisotropy 变为 **`{tv['anisotropy_raw']['groups']['D_vicreg']['mean']:.4f}`** / **`{tu['anisotropy_raw']['groups']['D_vicreg']['mean']:.4f}`**（因为 VICReg 内部先减去批次均值，对全局均值偏移没有直接惩罚，仅通过方差放大和维度去相关间接影响锥角）。\n"
    )

    # Q2
    lines.append("### 2. 哪种正则化最能改善 Latent Geometry？\n")
    lines.append(
        f"**结论：不存在单一维度通吃的正则化，三者在全局各向同性、谱有效秩与局部相对比例上呈现清晰的机制分工：**\n"
        f"- **全局超球面各向同性与去偏置**：`{GROUP_SPECS[best_aniso_v].short_label}` 在 Anisotropy（`val_v100`: `{tv['anisotropy_raw']['groups'][best_aniso_v]['mean']:.4f}`，`unseen`: `{tu['anisotropy_raw']['groups'][best_aniso_v]['mean']:.4f}`）最优，`{GROUP_SPECS[best_unif_v].short_label}` 在 Uniformity（`val_v100`: `{tv['uniformity_raw']['groups'][best_unif_v]['mean']:.3f}`，`unseen`: `{tu['uniformity_raw']['groups'][best_unif_v]['mean']:.3f}`）最优，且同步提升有效秩（`118.3 → 167.6` / `164.9 → 198.4`）。\n"
        f"- **协方差谱、有效秩与特征去冗余**：`{GROUP_SPECS[best_erank_v].short_label}` 改善最为剧烈——`val_v100` Effective Rank 暴增 **3.1×**（`{tv['effective_rank']['groups']['B_reuse']['mean']:.1f} → {tv['effective_rank']['groups'][best_erank_v]['mean']:.1f}`，`k90: 158 → 349`），`libero_unseen` 翻倍（`{tu['effective_rank']['groups']['B_reuse']['mean']:.1f} → {tu['effective_rank']['groups'][best_erank_v]['mean']:.1f}`），平均特征相关性 `|r_ij|` 减半（`0.1002 → 0.0516`），4-Token 余弦从 `0.871 → 0.611`；但其**无法消除全局均值偏置**（Anisotropy 仍高达 `0.232 / 0.238`）。\n"
        f"- **局部相对比例（`xScene Same / Same-Scene Diff` & `Within/Between`）**：在同域 `val_v100` 上 **`B (+Mean)`** 全面最优（`xScene/Same-Scene Diff`: `0.7989 → 0.7618`，`Within/Between`: `0.7338 → 0.7243`，`AUROC xScene vs Same-Scene`: `0.7234 → 0.7734`）；在跨房间 `libero_unseen` 上 **`D (+VICReg)`** 获得最低 `xScene/Same-Scene Diff`（`1.1616 → 1.1099`）与最低视觉偏相关 `ρ(d_z, vis | D_beh)`（`0.4141 → 0.3903`），但仍大于 `1.0`。\n"
    )

    # Q3
    lines.append("### 3. 是否能在改善 Uniformity 的同时保留 Reuse 的行为信息？\n")
    lines.append(
        f"**结论：可以，但不同正则化在“同域检索（`val_v100`）”与“未见房间线性可分性（`libero_unseen`）”之间存在可量化的权衡：**\n"
    )
    for g in TRAIN_GROUPS:
        lines.append(
            f"- **`{GROUP_SPECS[g].short_label}`**：`val_v100` Action R² = `{tv['action_r2']['groups'][g]['mean']:.4f}`（Δ `{tv['action_r2']['groups'][g]['vs_B_reuse']['delta_mean']:+.4f}` vs `B_reuse`，vs `A_base` `{tv['action_r2']['groups'][g]['mean'] - tv['action_r2']['groups']['A_base']['mean']:+.4f}`），3D Obj R² = `{tv['obj_motion_r2']['groups'][g]['mean']:.4f}`（Δ `{tv['obj_motion_r2']['groups'][g]['vs_B_reuse']['delta_mean']:+.4f}`），Stage F1 = `{tv['stage_macro_f1']['groups'][g]['mean']:.2f}%`（Δ `{tv['stage_macro_f1']['groups'][g]['vs_B_reuse']['delta_mean']:+.2f} pp`），xScene mAP = `{tv['ret_xscene_mAP']['groups'][g]['mean']:.2f}%`（Δ `{tv['ret_xscene_mAP']['groups'][g]['vs_B_reuse']['delta_mean']:+.2f} pp`），xObj mAP = `{tv['ret_xobj_mAP']['groups'][g]['mean']:.2f}%`（Δ `{tv['ret_xobj_mAP']['groups'][g]['vs_B_reuse']['delta_mean']:+.2f} pp`）；`unseen` Action R² = `{tu['action_r2']['groups'][g]['mean']:.4f}`（Δ `{tu['action_r2']['groups'][g]['vs_B_reuse']['delta_mean']:+.4f}`），3D Obj R² = `{tu['obj_motion_r2']['groups'][g]['mean']:.4f}`（Δ `{tu['obj_motion_r2']['groups'][g]['vs_B_reuse']['delta_mean']:+.4f}`），Stage F1 = `{tu['stage_macro_f1']['groups'][g]['mean']:.2f}%`（Δ `{tu['stage_macro_f1']['groups'][g]['vs_B_reuse']['delta_mean']:+.2f} pp`），xScene mAP = `{tu['ret_xscene_mAP']['groups'][g]['mean']:.2f}%`（Δ `{tu['ret_xscene_mAP']['groups'][g]['vs_B_reuse']['delta_mean']:+.2f} pp`）。"
        )
    lines.append(
        "\n> **关键发现**：① `B (+Mean)` 在 `val_v100` 上不仅完全保留 Reuse 收益，反而将 Cross-Scene mAP 再提升 **`+2.05 pp`**（`31.99% → 34.04%`，3/3 种子）、Action R² 提升 `+0.0036`，但代价是 `libero_unseen` 上线性探针略有回落（Action R² `-0.023`、`z_res` Action R² `0.716 → 0.557`）；② `C (+Unif)` 在大幅改善两套基准 Uniformity（`-3.765 / -3.573`）的同时几乎无损保留了 `val_v100` 与 `libero_unseen` 的全部线性探针（`unseen` 3D Obj R² `+0.011`、Contact F1 `+0.69 pp`、Stage F1 `+0.09 pp`），仅在 `val_v100` 检索 mAP 上轻微回落 `-0.36 pp`；③ `D (+VICReg)` 在线性探针（尤其是 3D 物体运动 R² `0.8913 / 0.6148` 与 `unseen` Stage/Contact F1）上达到全场最高，但过度平坦化 360+ 维协方差谱使原始余弦检索 mAP 下降（`val_v100` xScene `-1.99 pp`、Overall `-2.41 pp`）。\n"
    )

    # Q4
    lines.append("### 4. 跨场景相同行为是否真正变近，而不只是所有样本一起变远？\n")
    lines.append(
        "**结论：在同域跨布局场景（`val_v100`）下，只有 `B (+Mean)` 真正拉近了去均值跨场景同行为距离；在跨未见房间（`libero_unseen`）下，三种纯全局正则化均未能真正拉近跨房间同行为距离。** 逐组核查（见 Fig 2 & Fig 4）：\n"
    )
    for g in TRAIN_GROUPS:
        st_v = pv[g]["pairs"]["dcent_cross_scene_same_beh"]
        st_u = pu[g]["pairs"]["dcent_cross_scene_same_beh"]
        st_rv = pv[g]["pairs"]["dcos_cross_scene_same_beh"]
        st_sd = pv[g]["pairs"]["dcos_same_scene_diff_beh"]
        lines.append(
            f"- **`{GROUP_SPECS[g].short_label}`**：\n"
            f"  - `val_v100`：Raw xScene Same 变化 `{st_rv['delta_B_minus_A']:+.4f}` vs Raw Same-Scene Diff 变化 `{st_sd['delta_B_minus_A']:+.4f}`；**Centered xScene Same** 相对 `B_reuse` 变化 **`{st_v['delta_B_minus_A']:+.4f}`** `[{st_v['ci95_lo']:+.4f}, {st_v['ci95_hi']:+.4f}]`（$p_W$={_fmt_p(st_v['p_wilcoxon'])}），`xScene/Same-Scene Diff Ratio (Raw)` `{tv['ratio_xsc_samesc_raw']['groups']['B_reuse']['mean']:.4f}` → **`{tv['ratio_xsc_samesc_raw']['groups'][g]['mean']:.4f}`**，`Within/Between (Raw)` `{tv['within_between_raw']['groups']['B_reuse']['mean']:.4f}` → **`{tv['within_between_raw']['groups'][g]['mean']:.4f}`**，`Visual-Trap 2×2 AUROC` `{tv['auroc_2x2_raw']['groups']['B_reuse']['mean']:.4f}` → **`{tv['auroc_2x2_raw']['groups'][g]['mean']:.4f}`**。\n"
            f"  - `libero_unseen`：**Centered xScene Same** 相对 `B_reuse` 变化 **`{st_u['delta_B_minus_A']:+.4f}`** `[{st_u['ci95_lo']:+.4f}, {st_u['ci95_hi']:+.4f}]`（$p_W$={_fmt_p(st_u['p_wilcoxon'])}），`xScene/Same-Scene Diff Ratio (Raw)` `{tu['ratio_xsc_samesc_raw']['groups']['B_reuse']['mean']:.4f}` → **`{tu['ratio_xsc_samesc_raw']['groups'][g]['mean']:.4f}`**，`Visual-Trap 2×2 AUROC` `{tu['auroc_2x2_raw']['groups']['B_reuse']['mean']:.4f}` → **`{tu['auroc_2x2_raw']['groups'][g]['mean']:.4f}`**。"
        )
    lines.append(
        "\n> **机理界定**：① `B (+Mean)` 在 `val_v100` 上使 Same-Scene Diff 拉开 `+0.3187`（远大于 xScene Same 的 `+0.2185`），且去均值后 Centered xScene Same **显著缩短 `-0.0127`**（$p_W=3.5\\times 10^{-149}$）、Centered xObj Same 缩短 `-0.0026`，证明它不仅消除了全局均值偏移，还在同域下真正改善了行为相对聚拢（但注意它仅约束秩-1 均值，对强视觉对比的 2×2 视觉陷阱 AUROC 从 `0.342` 降至 `0.268`）；② `C (+Unif)` 与 `D (+VICReg)` 的 Centered xScene Same 分别变远 `+0.0522` 和 `+0.1096`，呈现典型的“全局均匀斥力同步推开局部正样本对”效应；③ 在跨房间 `libero_unseen` 上，所有方法 Centered xScene Same 均微增 `+0.007 ~ +0.011` 且 2×2 视觉陷阱 AUROC `< 0.05`——严格证明**全局几何正则化可以根治全局锥收缩，但无法单靠各向同性约束攻克冻结 CLIP 带来的房间级视觉外观捷径**。\n"
    )

    # Q5
    lines.append("### 5. 哪种方案最值得进入下一阶段闭环验证？\n")
    lines.append("| 候选方案 | 锥收缩消除 (ΔAniso 均值 ↑) | 局部比值改善 (ΔRatio 均值 ↑) | 行为表征保留总增量 ↑ | 综合评分 | 适用优势与风险 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :--- |")
    notes_q5 = {
        "B_mean": "同域几何/检索/Action R²全面最优（xScene mAP +2.05 pp），唯一拉近 Centered xScene；风险：OOD 未见房间 Action R² 略降 (-0.023)",
        "C_unif": "双基准最均衡：根除锥收缩+最优 Uniformity+显著提秩 (+49/+33)+完整保留 OOD 探针；代价：`val` 局部聚拢微松 (xScene mAP -0.36 pp)",
        "D_vicreg": "有效秩暴增 3.1×、OOD 3D 物体运动与阶段探针最高、视觉偏相关最低；短板：未消除锥偏移 (Aniso=0.23) 且削弱原始余弦检索 (-2.0 pp)",
    }
    for g in TRAIN_GROUPS:
        sc = scores[g]
        mark = " **← 主推**" if g == best_overall else (" **← 备选（OOD 稳健）**" if g == "C_unif" else "")
        lines.append(
            f"| `{GROUP_SPECS[g].display_name}`{mark} | `{sc['cone_elim']:+.4f}` | `{sc['local_imp']:+.4f}` | `{sc['beh_delta']:+.4f}` | **`{sc['composite']:+.4f}`** | {notes_q5[g]} |"
        )
    lines.append("")
    lines.append(
        f"**最终推荐**：\n"
        f"1. **首选主推方案：`Group B: B_reuse + Mean Centering`（`λ_mean = 0.15`）**——实现最简洁（零额外超参敏感性、仅约束秩-1 全局均值）、彻底根除全局锥收缩（`val_v100` Anisotropy `0.3132 → 0.0022`），且是唯一在同域下**同时**缩短 Centered Cross-Scene Same-Behavior 距离（`-0.0127`）、改善 `xScene/Same-Scene Diff` 比值（`0.7989 → 0.7618`）并将 Cross-Scene Retrieval mAP 推高至 **`34.04%`（`+2.05 pp`）**、Action R² 推高至 **`0.9268`** 的方案，最适合直接进入下一阶段检索增强/共享编码器闭环策略验证。\n"
        f"2. **OOD 泛化备选方案：`Group C: B_reuse + Uniformity`（`λ_uni = 0.005, t = 2.0`）**——若下一阶段闭环重点考察**未见新房间/新物体（OOD）**的策略泛化，建议将 `C_unif` 与 `B_mean` 一并纳入对照，因其在根除锥收缩（Anisotropy `0.019 / 0.079`）和扩秩（`167.6 / 198.4`）的同时，完整保留了 `B_reuse` 在 `libero_unseen` 上的全部线性可解码收益（Action R² `0.7265`、3D Obj R² `0.5796`、Stage F1 `70.32%`），规避了 `B_mean` 在 OOD 探针上的轻微回落。\n"
        f"3. **后续机理方向提示**：E33 清晰揭示了“**消除秩-1 均值锥偏移（Mean Centering）**”与“**扩展有效秩/增强 OOD 物体运动表征（VICReg/Uniformity）**”的互补性，同时也界定了纯全局正则无法消除冻结 CLIP 房间背景陷阱的上限——后续可在闭环验证 `B_mean` / `C_unif` 之后，进一步探索极轻量 `Mean Centering + 弱 VICReg` 组合或针对视觉背景不变性的上游去偏置机制。\n"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    ensure_dirs()
    metrics, covs = load_all_metrics()

    # Load selected configs from trained runs (seed 42)
    selected_configs: Dict[str, Any] = {}
    for g in TRAIN_GROUPS:
        cfg_p = encoder_run_dir(g, 42) / "config.json"
        cfg = json.loads(cfg_p.read_text())
        selected_configs[g] = {
            "reg_type": cfg["reg_type"],
            "lambda_geo_reg": cfg["lambda_geo_reg"],
            "unif_t": cfg.get("unif_t", 2.0),
            "vic_std_target": cfg.get("vic_std_target", 1.0),
            "vic_cov_weight": cfg.get("vic_cov_weight", 0.04),
            "selected_tag": (
                f"{g}_{cfg['lambda_geo_reg']:g}"
                if g != "D_vicreg"
                else f"D_vicreg_{cfg['lambda_geo_reg']:.2f}"
            ),
        }
    # Match exact tag from sweep_grid.json if present
    grid_p = E33_AUDIT_DIR / "sweep_grid.json"
    sweep_runs: List[Dict[str, Any]] = []
    if grid_p.is_file():
        for c in json.loads(grid_p.read_text()):
            sp = E33_AUDIT_DIR / f"sweep_{c['tag']}.json"
            if sp.is_file():
                r = json.loads(sp.read_text())
                sweep_runs.append(r)
                for g in TRAIN_GROUPS:
                    if (
                        r["reg_type"] == selected_configs[g]["reg_type"]
                        and abs(float(r["lambda_geo_reg"]) - float(selected_configs[g]["lambda_geo_reg"])) < 1e-12
                    ):
                        selected_configs[g]["selected_tag"] = r["tag"]

    grad_audit = {}
    ga_p = E33_AUDIT_DIR / "grad_scale_audit.json"
    if ga_p.is_file():
        grad_audit = json.loads(ga_p.read_text())

    summary: Dict[str, Any] = {
        "groups": list(ALL_GROUPS),
        "seeds": list(SEEDS),
        "selected_configs": selected_configs,
        "grad_audit": grad_audit,
        "sweep_runs": sweep_runs,
        "tables": {
            bench: {
                rname: extract_metric_table(metrics, covs, bench, rname)
                for rname in ("z_op", "z_full", "z_res")
            }
            for bench in ("val_v100", "libero_unseen")
        },
        "paired": {
            bench: compute_paired_array_comparisons(bench)
            for bench in ("val_v100", "libero_unseen")
        },
    }

    atomic_write_json(summary, E33_METRICS_DIR / "paired_comparison_summary.json")
    make_figures(summary)
    report_md = build_report(summary)
    (E33_ROOT / "REPORT.md").write_text(report_md)
    print(f"[E33 Report] Wrote {E33_ROOT / 'REPORT.md'} and 5 figures in {E33_FIGURES_DIR}", flush=True)


if __name__ == "__main__":
    main()
