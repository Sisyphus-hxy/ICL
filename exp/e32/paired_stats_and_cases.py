"""Step 4: Paired Statistical Tests, Neighborhood Comparison, Publication Figures & Case Extraction.

Computes strictly paired A_base vs B_reuse statistical comparisons (Wilcoxon signed-rank, paired t-test,
Cohen's d_z, Paired Bootstrap 95% CI across 2,000 resamples) for every seed (42 / 101 / 202) and
3-seed summary, without cherry-picking any seed or metric.

Also extracts concrete retrieval success cases, failure cases, visual-trap cases, and Grasp-vs-Lift
cases with real RGB strips from raw LIBERO HDF5 files, and generates 6 diagnostic figures.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_e32")

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import ks_2samp, spearmanr, ttest_rel, wasserstein_distance, wilcoxon

from e5 import RAW_LIBERO
from e5.train import atomic_write_json

from . import (
    CONTROL_2X2_CATEGORIES,
    E32_CACHE_DIR,
    E32_CASES_DIR,
    E32_FIGURES_DIR,
    E32_METRICS_DIR,
    E32_PAIRS_DIR,
    LOCAL_WINDOW_LEN,
    MANIP_STAGES,
    MODELS,
    PAIR_CATEGORIES,
    REPRS,
    SEEDS,
    STAGE_CONTRAST_CATEGORIES,
    ensure_dirs,
)

# Clean academic palette
COL_A = "#3B6FB6"     # A_base (Reuse OFF)
COL_B = "#D95F02"     # B_reuse (Reuse ON)
COL_CLIP = "#7F7F7F"  # CLIP v0 reference
COL_POS = "#1B9E77"
COL_NEG = "#E7298A"


def paired_stats(a: np.ndarray, b: np.ndarray, *, n_boot: int = 2000, seed: int = 32100) -> Dict[str, Any]:
    """Compute paired delta (B - A), Bootstrap 95% CI, paired Wilcoxon & paired t-test, Cohen's d_z."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert len(a) == len(b)
    n = len(a)
    if n == 0:
        return {"n": 0}
    diff = b - a
    mean_a = float(a.mean())
    mean_b = float(b.mean())
    mean_d = float(diff.mean())
    std_d = float(diff.std(ddof=1)) if n > 1 else 0.0
    dz = float(mean_d / max(std_d, 1e-12))

    # Paired bootstrap 95% CI (vectorized in batches for speed)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    batch = 200
    for s in range(0, n_boot, batch):
        e = min(s + batch, n_boot)
        idx = rng.integers(0, n, size=(e - s, n))
        boot_means[s:e] = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.quantile(boot_means, [0.025, 0.975])

    # Paired t-test & Wilcoxon signed-rank
    if n > 1 and std_d > 1e-12:
        t_stat, p_t = ttest_rel(b, a)
        nz = np.abs(diff) > 1e-12
        if int(nz.sum()) >= 10:
            w_stat, p_w = wilcoxon(diff[nz], alternative="two-sided")
        else:
            w_stat, p_w = 0.0, 1.0
    else:
        t_stat, p_t, w_stat, p_w = 0.0, 1.0, 0.0, 1.0

    ks_stat = float(ks_2samp(a, b).statistic) if n > 1 else 0.0
    w1_dist = float(wasserstein_distance(a, b)) if n > 1 else 0.0
    return {
        "n": int(n),
        "mean_A": round(mean_a, 6),
        "mean_B": round(mean_b, 6),
        "delta_B_minus_A": round(mean_d, 6),
        "ci95_lo": round(float(ci_lo), 6),
        "ci95_hi": round(float(ci_hi), 6),
        "cohen_dz": round(dz, 4),
        "t_stat": round(float(t_stat), 4),
        "p_ttest": float(p_t),
        "p_wilcoxon": float(p_w),
        "ks_stat": round(ks_stat, 5),
        "wasserstein1": round(w1_dist, 6),
    }


def agg_3seed(vals_a: List[float], vals_b: List[float]) -> Dict[str, Any]:
    a = np.array(vals_a, dtype=np.float64)
    b = np.array(vals_b, dtype=np.float64)
    d = b - a
    p_t = float(ttest_rel(b, a).pvalue) if np.std(d) > 1e-12 else 1.0
    return {
        "A_per_seed": [round(float(x), 5) for x in a.tolist()],
        "B_per_seed": [round(float(x), 5) for x in b.tolist()],
        "delta_per_seed": [round(float(x), 5) for x in d.tolist()],
        "A_mean": round(float(a.mean()), 5),
        "A_std": round(float(a.std(ddof=0)), 5),
        "B_mean": round(float(b.mean()), 5),
        "B_std": round(float(b.std(ddof=0)), 5),
        "delta_mean": round(float(d.mean()), 5),
        "delta_std": round(float(d.std(ddof=0)), 5),
        "seeds_B_gt_A": int((d > 0).sum()),
        "seeds_B_lt_A": int((d < 0).sum()),
        "seed_paired_p": round(p_t, 5),
    }


def compute_all_paired_comparisons() -> Dict[str, Any]:
    """Load all 6 model-seed JSONs + NPZ arrays and run complete paired statistical analysis."""
    metrics: Dict[str, Dict[int, Dict[str, Any]]] = {m: {} for m in MODELS}
    for m in MODELS:
        for s in SEEDS:
            metrics[m][s] = json.loads((E32_METRICS_DIR / f"metrics_{m}_seed_{s}.json").read_text())
    clip_ref = json.loads((E32_METRICS_DIR / "metrics_clip_v0_ref.json").read_text())

    out: Dict[str, Any] = {"clip_v0_ref": clip_ref, "benchmarks": {}}

    for bench in ("val_v100", "libero_unseen"):
        b_out: Dict[str, Any] = {"by_repr": {}, "neighborhood_shift_zop": {}}

        for rname in REPRS:
            r_out: Dict[str, Any] = {
                "pair_distances_paired": {},
                "pair_distances_centered_paired": {},
                "retrieval_paired": {},
                "summary_3seed": {},
            }

            # 1. Per-seed + pooled paired tests on raw pair distances & retrieval queries
            all_pair_keys = (
                list(PAIR_CATEGORIES)
                + list(CONTROL_2X2_CATEGORIES)
                + list(STAGE_CONTRAST_CATEGORIES)
                + ["random_cross_ep"]
            )
            arr_a = {s: np.load(E32_METRICS_DIR / f"arrays_{bench}_A_base_seed_{s}_{rname}.npz") for s in SEEDS}
            arr_b = {s: np.load(E32_METRICS_DIR / f"arrays_{bench}_B_reuse_seed_{s}_{rname}.npz") for s in SEEDS}

            for pk in all_pair_keys:
                per_s_raw = {}
                per_s_cent = {}
                for s in SEEDS:
                    per_s_raw[str(s)] = paired_stats(arr_a[s][f"dcos_{pk}"], arr_b[s][f"dcos_{pk}"], seed=32100 + s)
                    per_s_cent[str(s)] = paired_stats(arr_a[s][f"dcent_{pk}"], arr_b[s][f"dcent_{pk}"], seed=32200 + s)
                # Also seed-averaged per-pair vector (each pair's mean across 3 seeds -> paired test across pairs)
                if len(arr_a[42][f"dcos_{pk}"]) > 0:
                    a_mean_pair = np.mean([arr_a[s][f"dcos_{pk}"] for s in SEEDS], axis=0)
                    b_mean_pair = np.mean([arr_b[s][f"dcos_{pk}"] for s in SEEDS], axis=0)
                    per_s_raw["seed_avg_pairs"] = paired_stats(a_mean_pair, b_mean_pair, seed=32199)
                    ac_mean_pair = np.mean([arr_a[s][f"dcent_{pk}"] for s in SEEDS], axis=0)
                    bc_mean_pair = np.mean([arr_b[s][f"dcent_{pk}"] for s in SEEDS], axis=0)
                    per_s_cent["seed_avg_pairs"] = paired_stats(ac_mean_pair, bc_mean_pair, seed=32299)
                r_out["pair_distances_paired"][pk] = per_s_raw
                r_out["pair_distances_centered_paired"][pk] = per_s_cent

            # Retrieval paired tests (per-query R@1, R@5, R@10, AP, Top-1 D_act, Top-1 v0_ag)
            for mode in ("overall", "cross_scene", "cross_object", "cross_task"):
                m_res = {}
                for met in ("r1", "r5", "r10", "ap", "top1_dact", "top1_v0_ag"):
                    per_s = {}
                    for s in SEEDS:
                        v = arr_a[s][f"ret_{mode}_valid"] if met in ("r1", "r5", "r10", "ap") else np.ones(len(arr_a[s][f"ret_{mode}_r1"]), dtype=bool)
                        scale = 100.0 if met in ("r1", "r5", "r10", "ap") else 1.0
                        per_s[str(s)] = paired_stats(
                            arr_a[s][f"ret_{mode}_{met}"][v] * scale,
                            arr_b[s][f"ret_{mode}_{met}"][v] * scale,
                            seed=32300 + s,
                        )
                    v0 = arr_a[42][f"ret_{mode}_valid"] if met in ("r1", "r5", "r10", "ap") else np.ones(len(arr_a[42][f"ret_{mode}_r1"]), dtype=bool)
                    scale = 100.0 if met in ("r1", "r5", "r10", "ap") else 1.0
                    a_q = np.mean([arr_a[s][f"ret_{mode}_{met}"][v0] * scale for s in SEEDS], axis=0)
                    b_q = np.mean([arr_b[s][f"ret_{mode}_{met}"][v0] * scale for s in SEEDS], axis=0)
                    per_s["seed_avg_queries"] = paired_stats(a_q, b_q, seed=32399)
                    m_res[met] = per_s
                r_out["retrieval_paired"][mode] = m_res

            # 2. 3-Seed Mean ± Std across all scalar metrics
            def _extract(model: str, path_keys: Tuple[str, ...]) -> List[float]:
                vals = []
                for s in SEEDS:
                    cur = metrics[model][s][bench][rname]
                    for k in path_keys:
                        cur = cur[k]
                    vals.append(float(cur))
                return vals

            scalar_specs = {
                # Spectral & collapse
                "effective_rank": ("spectral_collapse", "effective_rank"),
                "participation_ratio": ("spectral_collapse", "participation_ratio"),
                "top10_var_ratio": ("spectral_collapse", "top10_var_ratio"),
                "dim_std_mean": ("spectral_collapse", "dim_std_mean"),
                "dim_var_mean": ("spectral_collapse", "dim_var_mean"),
                "dead_dims_lt_1e3": ("spectral_collapse", "dead_dims_lt_1e3"),
                "norm_mean": ("spectral_collapse", "norm_mean"),
                "inter_token_cos": ("spectral_collapse", "inter_token_cos"),
                # Alignment & uniformity
                "alignment_xscene_raw": ("geometry_controls", "alignment_uniformity", "alignment_xscene_raw"),
                "alignment_xobj_raw": ("geometry_controls", "alignment_uniformity", "alignment_xobj_raw"),
                "uniformity_t2_raw": ("geometry_controls", "alignment_uniformity", "uniformity_t2_raw"),
                "anisotropy_mean_cos_raw": ("geometry_controls", "alignment_uniformity", "anisotropy_mean_cos_raw"),
                "alignment_xscene_centered": ("geometry_controls", "alignment_uniformity", "alignment_xscene_centered"),
                "uniformity_t2_centered": ("geometry_controls", "alignment_uniformity", "uniformity_t2_centered"),
                # Ratios & AUROCs
                "same_beh_mean_dcos": ("geometry_controls", "ratios_and_aurocs", "same_beh_mean_dcos"),
                "diff_beh_mean_dcos": ("geometry_controls", "ratios_and_aurocs", "diff_beh_mean_dcos"),
                "within_between_ratio_all_raw": ("geometry_controls", "ratios_and_aurocs", "within_between_ratio_all_raw"),
                "within_between_ratio_all_centered": ("geometry_controls", "ratios_and_aurocs", "within_between_ratio_all_centered"),
                "ratio_xscene_vs_samescene_raw": ("geometry_controls", "ratios_and_aurocs", "ratio_xscene_vs_samescene_raw"),
                "ratio_xscene_vs_samescene_centered": ("geometry_controls", "ratios_and_aurocs", "ratio_xscene_vs_samescene_centered"),
                "ratio_xobj_vs_samescene_raw": ("geometry_controls", "ratios_and_aurocs", "ratio_xobj_vs_samescene_raw"),
                "ratio_xtask_vs_sametask_diffphase_raw": ("geometry_controls", "ratios_and_aurocs", "ratio_xtask_vs_sametask_diffphase_raw"),
                "auroc_xscene_vs_samescene_raw": ("geometry_controls", "ratios_and_aurocs", "auroc_xscene_vs_samescene_raw"),
                "auroc_xscene_vs_samescene_centered": ("geometry_controls", "ratios_and_aurocs", "auroc_xscene_vs_samescene_centered"),
                "auroc_xobj_vs_samescene_raw": ("geometry_controls", "ratios_and_aurocs", "auroc_xobj_vs_samescene_raw"),
                "auroc_xtask_vs_sametask_diffphase_raw": ("geometry_controls", "ratios_and_aurocs", "auroc_xtask_vs_sametask_diffphase_raw"),
                "auroc_beh_over_vis_2x2_raw": ("geometry_controls", "ratios_and_aurocs", "auroc_beh_over_vis_2x2_raw"),
                "auroc_beh_over_vis_2x2_centered": ("geometry_controls", "ratios_and_aurocs", "auroc_beh_over_vis_2x2_centered"),
                "disentanglement_gap_raw": ("geometry_controls", "ratios_and_aurocs", "disentanglement_gap_raw"),
                "disentanglement_gap_centered": ("geometry_controls", "ratios_and_aurocs", "disentanglement_gap_centered"),
                # Correlations
                "spearman_dcos_dbeh": ("geometry_controls", "correlations", "spearman_dcos_dbeh"),
                "spearman_dcos_dact": ("geometry_controls", "correlations", "spearman_dcos_dact"),
                "spearman_dcos_dobj": ("geometry_controls", "correlations", "spearman_dcos_dobj"),
                "spearman_dcos_vis_both": ("geometry_controls", "correlations", "spearman_dcos_vis_both"),
                "partial_spearman_dbeh_given_vis": ("geometry_controls", "correlations", "partial_spearman_dbeh_given_vis"),
                "partial_spearman_dact_given_vis": ("geometry_controls", "correlations", "partial_spearman_dact_given_vis"),
                "partial_spearman_dobj_given_vis": ("geometry_controls", "correlations", "partial_spearman_dobj_given_vis"),
                "partial_spearman_vis_given_dbeh": ("geometry_controls", "correlations", "partial_spearman_vis_given_dbeh"),
                "partial_spearman_dcent_dbeh_given_vis": ("geometry_controls", "correlations", "partial_spearman_dcent_dbeh_given_vis"),
                "partial_spearman_dcent_vis_given_dbeh": ("geometry_controls", "correlations", "partial_spearman_dcent_vis_given_dbeh"),
                # Grasp vs Lift geometry
                "d_grasp_grasp_xscene": ("geometry_controls", "grasp_lift_geometry", "d_grasp_grasp_xscene"),
                "d_lift_lift_xscene": ("geometry_controls", "grasp_lift_geometry", "d_lift_lift_xscene"),
                "d_grasp_lift_same_task": ("geometry_controls", "grasp_lift_geometry", "d_grasp_lift_same_task"),
                "d_grasp_lift_xtask": ("geometry_controls", "grasp_lift_geometry", "d_grasp_lift_xtask"),
                "sep_ratio_gl_same_task": ("geometry_controls", "grasp_lift_geometry", "sep_ratio_gl_same_task"),
                "sep_ratio_gl_xtask": ("geometry_controls", "grasp_lift_geometry", "sep_ratio_gl_xtask"),
                "auroc_grasp_vs_lift_same_task": ("geometry_controls", "grasp_lift_geometry", "auroc_grasp_vs_lift_same_task"),
                "auroc_grasp_vs_lift_xtask": ("geometry_controls", "grasp_lift_geometry", "auroc_grasp_vs_lift_xtask"),
                "fisher_grasp_lift": ("geometry_controls", "grasp_lift_geometry", "fisher_grasp_lift"),
                "centroid_cos_dist_grasp_lift": ("geometry_controls", "grasp_lift_geometry", "centroid_cos_dist_grasp_lift"),
                "fisher_lift_place": ("geometry_controls", "grasp_lift_geometry", "fisher_lift_place"),
                "fisher_grasp_release": ("geometry_controls", "grasp_lift_geometry", "fisher_grasp_release"),
                # Retrieval
                "ret_overall_r1": ("retrieval_multiscale", "retrieval", "overall", "recall_at_1_pct"),
                "ret_overall_r5": ("retrieval_multiscale", "retrieval", "overall", "recall_at_5_pct"),
                "ret_overall_r10": ("retrieval_multiscale", "retrieval", "overall", "recall_at_10_pct"),
                "ret_overall_mAP": ("retrieval_multiscale", "retrieval", "overall", "mAP_pct"),
                "ret_overall_top1_dact": ("retrieval_multiscale", "retrieval", "overall", "top1_dact_allq"),
                "ret_overall_top1_v0_ag": ("retrieval_multiscale", "retrieval", "overall", "top1_v0_ag_cos"),
                "ret_overall_hub_gini": ("retrieval_multiscale", "retrieval", "overall", "hub_gini_top1"),
                "ret_xscene_r1": ("retrieval_multiscale", "retrieval", "cross_scene", "recall_at_1_pct"),
                "ret_xscene_r5": ("retrieval_multiscale", "retrieval", "cross_scene", "recall_at_5_pct"),
                "ret_xscene_r10": ("retrieval_multiscale", "retrieval", "cross_scene", "recall_at_10_pct"),
                "ret_xscene_mAP": ("retrieval_multiscale", "retrieval", "cross_scene", "mAP_pct"),
                "ret_xscene_top1_dact": ("retrieval_multiscale", "retrieval", "cross_scene", "top1_dact_allq"),
                "ret_xobj_r1": ("retrieval_multiscale", "retrieval", "cross_object", "recall_at_1_pct"),
                "ret_xobj_r5": ("retrieval_multiscale", "retrieval", "cross_object", "recall_at_5_pct"),
                "ret_xobj_r10": ("retrieval_multiscale", "retrieval", "cross_object", "recall_at_10_pct"),
                "ret_xobj_mAP": ("retrieval_multiscale", "retrieval", "cross_object", "mAP_pct"),
                "ret_xtask_r1": ("retrieval_multiscale", "retrieval", "cross_task", "recall_at_1_pct"),
                "ret_xtask_r5": ("retrieval_multiscale", "retrieval", "cross_task", "recall_at_5_pct"),
                "ret_xtask_r10": ("retrieval_multiscale", "retrieval", "cross_task", "recall_at_10_pct"),
                "ret_xtask_mAP": ("retrieval_multiscale", "retrieval", "cross_task", "mAP_pct"),
                "unfiltered_top1_xscene_frac_pct": ("retrieval_multiscale", "retrieval", "unfiltered_top1_xscene_frac_pct"),
                "unfiltered_top1_xscene_samebeh_pct": ("retrieval_multiscale", "retrieval", "unfiltered_top1_xscene_samebeh_pct"),
                # Stage k-NN Grasp/Lift contamination
                "knn_ov_k5_grasp_to_grasp": ("retrieval_multiscale", "stage_knn_confusion", "overall", "k5", "grasp_lift_rates", "grasp_to_grasp_pct"),
                "knn_ov_k5_grasp_to_lift": ("retrieval_multiscale", "stage_knn_confusion", "overall", "k5", "grasp_lift_rates", "grasp_to_lift_pct"),
                "knn_ov_k5_lift_to_lift": ("retrieval_multiscale", "stage_knn_confusion", "overall", "k5", "grasp_lift_rates", "lift_to_lift_pct"),
                "knn_ov_k5_lift_to_grasp": ("retrieval_multiscale", "stage_knn_confusion", "overall", "k5", "grasp_lift_rates", "lift_to_grasp_pct"),
                "knn_xs_k5_grasp_to_grasp": ("retrieval_multiscale", "stage_knn_confusion", "cross_scene", "k5", "grasp_lift_rates", "grasp_to_grasp_pct"),
                "knn_xs_k5_grasp_to_lift": ("retrieval_multiscale", "stage_knn_confusion", "cross_scene", "k5", "grasp_lift_rates", "grasp_to_lift_pct"),
                "knn_xs_k5_lift_to_lift": ("retrieval_multiscale", "stage_knn_confusion", "cross_scene", "k5", "grasp_lift_rates", "lift_to_lift_pct"),
                "knn_xs_k5_lift_to_grasp": ("retrieval_multiscale", "stage_knn_confusion", "cross_scene", "k5", "grasp_lift_rates", "lift_to_grasp_pct"),
                # Linear probes
                "probe_act_r2_all": ("linear_probes", "action_probe", "disjoint_split_r2_all"),
                "probe_act_r2_pos": ("linear_probes", "action_probe", "disjoint_split_r2_pos"),
                "probe_act_r2_rot": ("linear_probes", "action_probe", "disjoint_split_r2_rot"),
                "probe_act_r2_grip": ("linear_probes", "action_probe", "disjoint_split_r2_grip"),
                "probe_obj_motion_r2": ("linear_probes", "obj_motion_probe", "r2_all_12d"),
                "probe_obj_delta3d_r2": ("linear_probes", "obj_motion_probe", "r2_obj_delta_3d"),
                "probe_grip_acc": ("linear_probes", "gripper_phase_probe", "acc_pct"),
                "probe_grip_f1": ("linear_probes", "gripper_phase_probe", "macro_f1_pct"),
                "probe_stage_acc": ("linear_probes", "manip_stage_probe", "acc_pct"),
                "probe_stage_f1": ("linear_probes", "manip_stage_probe", "macro_f1_pct"),
                "probe_stage_grasp_f1": ("linear_probes", "manip_stage_probe", "per_stage_f1_pct", "Grasp"),
                "probe_stage_lift_f1": ("linear_probes", "manip_stage_probe", "per_stage_f1_pct", "Lift"),
                "probe_stage_place_f1": ("linear_probes", "manip_stage_probe", "per_stage_f1_pct", "Lower_Place"),
                "probe_stage_release_f1": ("linear_probes", "manip_stage_probe", "per_stage_f1_pct", "Release"),
                "probe_gl_bin_acc": ("linear_probes", "grasp_vs_lift_binary_probe", "acc_pct"),
                "probe_gl_bin_f1": ("linear_probes", "grasp_vs_lift_binary_probe", "macro_f1_pct"),
                "probe_gl_bin_auc": ("linear_probes", "grasp_vs_lift_binary_probe", "roc_auc"),
                "probe_contact_acc": ("linear_probes", "contact_state_probe", "acc_pct"),
                "probe_contact_f1": ("linear_probes", "contact_state_probe", "macro_f1_pct"),
                "probe_hold_vs_push_acc": ("linear_probes", "contact_state_probe", "hold_vs_empty_push_acc_pct"),
            }
            if bench == "val_v100":
                scalar_specs["probe_s5_act_r2_all"] = ("linear_probes", "action_probe", "s5_to_val_r2_all")
                scalar_specs["probe_s5_act_r2_pos"] = ("linear_probes", "action_probe", "s5_to_val_r2_pos")
                scalar_specs["probe_s5_act_r2_grip"] = ("linear_probes", "action_probe", "s5_to_val_r2_grip")

            for sname, pkeys in scalar_specs.items():
                r_out["summary_3seed"][sname] = agg_3seed(_extract("A_base", pkeys), _extract("B_reuse", pkeys))

            # Pair category mean d_cos 3-seed summary
            for pk in list(PAIR_CATEGORIES) + list(CONTROL_2X2_CATEGORIES) + list(STAGE_CONTRAST_CATEGORIES):
                r_out["summary_3seed"][f"dcos_{pk}"] = agg_3seed(
                    _extract("A_base", ("geometry_controls", "pair_distances", pk, "d_cos", "mean")),
                    _extract("B_reuse", ("geometry_controls", "pair_distances", pk, "d_cos", "mean")),
                )
                r_out["summary_3seed"][f"dcent_{pk}"] = agg_3seed(
                    _extract("A_base", ("geometry_controls", "pair_distances", pk, "d_cos_centered", "mean")),
                    _extract("B_reuse", ("geometry_controls", "pair_distances", pk, "d_cos_centered", "mean")),
                )

            b_out["by_repr"][rname] = r_out

        # 3. Global vs Local Neighborhood Shift (z_op: A vs B Jaccard@10, distance Spearman rho, quantile shift)
        jacc_ov_l, jacc_xs_l, rho_rand_l, rho_xsc_l = [], [], [], []
        q_shifts = []
        for s in SEEDS:
            aa = np.load(E32_METRICS_DIR / f"arrays_{bench}_A_base_seed_{s}_z_op.npz")
            bb = np.load(E32_METRICS_DIR / f"arrays_{bench}_B_reuse_seed_{s}_z_op.npz")
            t10_a, t10_b = aa["top10_overall_idx"], bb["top10_overall_idx"]
            xs10_a, xs10_b = aa["top10_xscene_idx"], bb["top10_xscene_idx"]
            jov = [len(set(t10_a[i]) & set(t10_b[i])) / len(set(t10_a[i]) | set(t10_b[i])) for i in range(len(t10_a))]
            jxs = [len(set(xs10_a[i]) & set(xs10_b[i])) / len(set(xs10_a[i]) | set(xs10_b[i])) for i in range(len(xs10_a))]
            jacc_ov_l.append(float(np.mean(jov)))
            jacc_xs_l.append(float(np.mean(jxs)))
            da_r, db_r = aa["dcos_random_cross_ep"], bb["dcos_random_cross_ep"]
            da_x, db_x = aa["dcos_cross_scene_same_beh"], bb["dcos_cross_scene_same_beh"]
            rho_rand_l.append(float(spearmanr(da_r, db_r).statistic))
            rho_xsc_l.append(float(spearmanr(da_x, db_x).statistic))
            # Check distance shift across 5 quantiles of A_base distance (local vs mid vs far!)
            qs = np.quantile(da_r, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            bins = []
            for bi in range(5):
                m = (da_r >= qs[bi]) & (da_r <= qs[bi + 1])
                bins.append(round(float((db_r[m] - da_r[m]).mean()), 5))
            q_shifts.append(bins)

        b_out["neighborhood_shift_zop"] = {
            "top10_overall_jaccard_per_seed": [round(x, 4) for x in jacc_ov_l],
            "top10_overall_jaccard_mean": round(float(np.mean(jacc_ov_l)), 4),
            "top10_xscene_jaccard_per_seed": [round(x, 4) for x in jacc_xs_l],
            "top10_xscene_jaccard_mean": round(float(np.mean(jacc_xs_l)), 4),
            "dist_spearman_rand_A_vs_B_per_seed": [round(x, 4) for x in rho_rand_l],
            "dist_spearman_rand_A_vs_B_mean": round(float(np.mean(rho_rand_l)), 4),
            "dist_spearman_xscene_A_vs_B_mean": round(float(np.mean(rho_xsc_l)), 4),
            "delta_by_A_dist_quintile_mean": [round(float(x), 5) for x in np.mean(q_shifts, axis=0).tolist()],
        }

        out["benchmarks"][bench] = b_out

    atomic_write_json(out, E32_METRICS_DIR / "paired_comparison_summary.json")
    return out


def _read_clip_rgb_strip(ep_id_str: str, start_step: int) -> np.ndarray:
    """Read 3 keyframes (t=0, 8, 15) of agentview + eye_in_hand RGB from raw HDF5 -> horizontal strip."""
    parts = ep_id_str.split("/")
    h5p = RAW_LIBERO / parts[0] / f"{parts[1]}_demo.hdf5"
    dk = parts[2]
    with h5py.File(h5p, "r") as f:
        grp = f["data"][dk]["obs"]
        T = grp["agentview_rgb"].shape[0]
        ts = [min(start_step + o, T - 1) for o in (0, 8, 15)]
        ag = [grp["agentview_rgb"][t][::-1] for t in ts]  # flip upright (OpenGL convention in LIBERO)
        wr = [grp["eye_in_hand_rgb"][t][::-1] for t in ts]
    top = np.concatenate(ag, axis=1)
    bot = np.concatenate(wr, axis=1)
    return np.concatenate([top, bot], axis=0)


def extract_qualitative_cases(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Extract concrete success, failure, visual-trap, and Grasp-vs-Lift retrieval cases (z_op, seed 42 + 3-seed check)."""
    cases_all: Dict[str, Any] = {}

    for bench in ("val_v100", "libero_unseen"):
        kin = torch.load(E32_CACHE_DIR / f"{bench}_kinematics.pt", map_location="cpu", weights_only=False)
        pb = torch.load(E32_PAIRS_DIR / f"{bench}_pairs.pt", map_location="cpu", weights_only=False)
        q_idx = pb["retrieval_query_idx"]

        aa42 = np.load(E32_METRICS_DIR / f"arrays_{bench}_A_base_seed_42_z_op.npz")
        bb42 = np.load(E32_METRICS_DIR / f"arrays_{bench}_B_reuse_seed_42_z_op.npz")

        def _describe_clip(ci: int) -> Dict[str, Any]:
            ep_i = int(kin["ep_ids"][ci])
            return {
                "clip_idx": int(ci),
                "ep_id": str(kin["ep_id_strs"][ep_i]),
                "start_step": int(kin["seg_starts"][ci]),
                "task": str(kin["task_names"][int(kin["task_ids"][ci])]).split("/", 1)[-1],
                "scene": str(kin["scene_names"][int(kin["scene_ids"][ci])]),
                "active_obj": str(kin["active_obj_cat"][ci]),
                "manip_stage": MANIP_STAGES[int(kin["manip_stage"][ci])],
                "ee_dz_cm": round(100.0 * float(kin["ee_dz"][ci]), 2),
                "obj_dz_cm": round(100.0 * float(kin["obj_dz"][ci]), 2),
                "gw_mid_cm": round(100.0 * float(kin["gw_mid"][ci]), 2),
            }

        def _describe_pair(qi_pos: int, mode_key: str) -> Dict[str, Any]:
            q_g = int(q_idx[qi_pos])
            idx_key = "top10_xscene_idx" if mode_key == "cross_scene" else "top10_overall_idx"
            sim_key = "top10_xscene_sim" if mode_key == "cross_scene" else "top10_overall_sim"
            a_t1 = int(aa42[idx_key][qi_pos, 0])
            b_t1 = int(bb42[idx_key][qi_pos, 0])
            a_t5 = [MANIP_STAGES[int(kin["manip_stage"][int(x)])] for x in aa42[idx_key][qi_pos, :5]]
            b_t5 = [MANIP_STAGES[int(kin["manip_stage"][int(x)])] for x in bb42[idx_key][qi_pos, :5]]

            def _pair_metrics(g: int) -> Dict[str, Any]:
                d_act = float(np.linalg.norm(kin["phi"][q_g] - kin["phi"][g]))
                v_ag = float(np.dot(kin["v0_agent_norm"][q_g], kin["v0_agent_norm"][g]))
                v_both = float(np.dot(kin["v0_both_norm"][q_g], kin["v0_both_norm"][g]))
                return {
                    "d_act": round(d_act, 4),
                    "v0_ag_cos": round(v_ag, 4),
                    "v0_both_cos": round(v_both, 4),
                    "same_stage": bool(kin["manip_stage"][q_g] == kin["manip_stage"][g]),
                    "same_scene": bool(kin["scene_ids"][q_g] == kin["scene_ids"][g]),
                    "same_obj": bool(kin["obj_cat_ids"][q_g] == kin["obj_cat_ids"][g]),
                }

            return {
                "query_pos": int(qi_pos),
                "mode": mode_key,
                "query": _describe_clip(q_g),
                "A_top1": {**_describe_clip(a_t1), "sim": round(float(aa42[sim_key][qi_pos, 0]), 4), **_pair_metrics(a_t1)},
                "B_top1": {**_describe_clip(b_t1), "sim": round(float(bb42[sim_key][qi_pos, 0]), 4), **_pair_metrics(b_t1)},
                "A_top5_stages": a_t5,
                "B_top5_stages": b_t5,
                "A_r1": float(aa42[f"ret_{mode_key}_r1"][qi_pos]),
                "B_r1": float(bb42[f"ret_{mode_key}_r1"][qi_pos]),
                "A_ap": round(float(aa42[f"ret_{mode_key}_ap"][qi_pos]), 4),
                "B_ap": round(float(bb42[f"ret_{mode_key}_ap"][qi_pos]), 4),
            }

        # Case 1: Cross-scene retrieval where B_reuse succeeds and A_base fails
        v_xs = aa42["ret_cross_scene_valid"]
        b_win_xs = np.flatnonzero(v_xs & (bb42["ret_cross_scene_r1"] > 0.5) & (aa42["ret_cross_scene_r1"] < 0.5))
        # Prefer largest AP gain + interesting stage (Grasp/Lift/Lower_Place/Release)
        interesting = np.isin(kin["manip_stage"][q_idx], [1, 2, 4, 5])
        b_win_xs_int = b_win_xs[interesting[b_win_xs]] if np.any(interesting[b_win_xs]) else b_win_xs
        b_win_xs_ord = b_win_xs_int[np.argsort(-(bb42["ret_cross_scene_ap"][b_win_xs_int] - aa42["ret_cross_scene_ap"][b_win_xs_int]))][:5]

        # Case 2: Cross-scene retrieval where A_base succeeds and B_reuse FAILS (failure case of Reuse!)
        a_win_xs = np.flatnonzero(v_xs & (aa42["ret_cross_scene_r1"] > 0.5) & (bb42["ret_cross_scene_r1"] < 0.5))
        a_win_xs_int = a_win_xs[interesting[a_win_xs]] if np.any(interesting[a_win_xs]) else a_win_xs
        a_win_xs_ord = a_win_xs_int[np.argsort(-(aa42["ret_cross_scene_ap"][a_win_xs_int] - bb42["ret_cross_scene_ap"][a_win_xs_int]))][:5]

        # Case 3: Visual-trap failure in overall retrieval (high v0_ag_cos >= 0.88, wrong stage/high d_act!)
        ov_v = aa42["ret_overall_valid"]
        vis_trap_b = np.flatnonzero(
            ov_v & (bb42["ret_overall_r1"] < 0.5) & (bb42["ret_overall_top1_v0_ag"] >= 0.85) & (bb42["ret_overall_top1_dact"] >= 0.70)
        )
        vis_trap_b_ord = vis_trap_b[np.argsort(-bb42["ret_overall_top1_dact"][vis_trap_b])][:5]

        # Case 4: Grasp vs Lift confusion case (query is Grasp, B or A retrieves Lift as Top-1!)
        q_is_grasp = kin["manip_stage"][q_idx] == 1
        a_t1_st = kin["manip_stage"][aa42["top10_overall_idx"][:, 0]]
        b_t1_st = kin["manip_stage"][bb42["top10_overall_idx"][:, 0]]
        gl_conf_b = np.flatnonzero(q_is_grasp & (b_t1_st == 2) & (a_t1_st == 1))[:5]
        gl_conf_a = np.flatnonzero(q_is_grasp & (a_t1_st == 2) & (b_t1_st == 1))[:5]
        gl_both_conf = np.flatnonzero(q_is_grasp & (a_t1_st == 2) & (b_t1_st == 2))[:5]

        cases_all[bench] = {
            "B_wins_cross_scene": [_describe_pair(int(i), "cross_scene") for i in b_win_xs_ord],
            "A_wins_cross_scene_B_failure": [_describe_pair(int(i), "cross_scene") for i in a_win_xs_ord],
            "B_visual_trap_failure": [_describe_pair(int(i), "overall") for i in vis_trap_b_ord],
            "grasp_query_B_confused_as_Lift": [_describe_pair(int(i), "overall") for i in gl_conf_b],
            "grasp_query_A_confused_as_Lift": [_describe_pair(int(i), "overall") for i in gl_conf_a],
            "grasp_query_both_confused_as_Lift": [_describe_pair(int(i), "overall") for i in gl_both_conf],
            "counts_seed42": {
                "B_wins_xscene_r1": int(len(b_win_xs)),
                "A_wins_xscene_r1": int(len(a_win_xs)),
                "B_vis_trap_failures": int(len(vis_trap_b)),
                "grasp_q_A_lift_B_grasp": int((q_is_grasp & (a_t1_st == 2) & (b_t1_st == 1)).sum()),
                "grasp_q_B_lift_A_grasp": int((q_is_grasp & (b_t1_st == 2) & (a_t1_st == 1)).sum()),
                "grasp_q_both_lift": int((q_is_grasp & (a_t1_st == 2) & (b_t1_st == 2)).sum()),
            },
        }

    atomic_write_json(cases_all, E32_CASES_DIR / "retrieval_cases.json")
    return cases_all


def generate_figures(summary: Dict[str, Any], cases: Dict[str, Any]) -> None:
    """Generate 6 high-resolution publication diagnostic figures under exp/e32/outputs/figures/."""
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 160,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    metrics: Dict[str, Dict[int, Dict[str, Any]]] = {m: {} for m in MODELS}
    for m in MODELS:
        for s in SEEDS:
            metrics[m][s] = json.loads((E32_METRICS_DIR / f"metrics_{m}_seed_{s}.json").read_text())
    clip_ref = summary["clip_v0_ref"]

    # =========================================================================
    # FIG 1: Pair Distance Distributions Across All 5 Categories (val_v100 & libero_unseen)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    cat_labels = [
        "Cross-Scene\nSame-Beh",
        "Cross-Object\nSame-Beh",
        "Cross-Task\nRelated-Beh",
        "Same-Scene\nDiff-Beh",
        "Same-Task\nDiff-Phase",
    ]
    cat_order = [
        "cross_scene_same_beh",
        "cross_object_same_beh",
        "cross_task_related_beh",
        "same_scene_diff_beh",
        "same_task_diff_phase",
    ]

    for row_i, (bench, btitle) in enumerate([("val_v100", "Held-Out Val (LIBERO-Gen Chain, 23,390 clips)"), ("libero_unseen", "Unseen Multi-Suite (Rooms & Objects, 10,432 clips)")]):
        # Left: Violin/Box distance distributions (seed 42 pooled across all pairs)
        ax = axes[row_i, 0]
        aa = np.load(E32_METRICS_DIR / f"arrays_{bench}_A_base_seed_42_z_op.npz")
        bb = np.load(E32_METRICS_DIR / f"arrays_{bench}_B_reuse_seed_42_z_op.npz")
        cc = np.load(E32_METRICS_DIR / f"arrays_{bench}_clip_v0_seed_0_v0_both.npz")
        pos = np.arange(len(cat_order))
        w = 0.25
        for idx_k, pk in enumerate(cat_order):
            for off, arr, col, lbl in [
                (-w, aa[f"dcos_{pk}"], COL_A, "A_base (z_op)"),
                (0.0, bb[f"dcos_{pk}"], COL_B, "B_reuse (z_op)"),
                (w, cc[f"dcos_{pk}"], COL_CLIP, "CLIP v0 (visual)"),
            ]:
                if len(arr) == 0:
                    continue
                vp = ax.violinplot([arr], positions=[pos[idx_k] + off], widths=0.22, showmeans=True, showmedians=False, showextrema=False)
                for body in vp["bodies"]:
                    body.set_facecolor(col)
                    body.set_alpha(0.55)
                vp["cmeans"].set_color("black")
                vp["cmeans"].set_linewidth(1.5)
                q25, q50, q75 = np.quantile(arr, [0.25, 0.50, 0.75])
                ax.plot([pos[idx_k] + off, pos[idx_k] + off], [q25, q75], color=col, lw=2.5)
                if idx_k == 0:
                    ax.plot([], [], color=col, lw=6, alpha=0.65, label=lbl)
        ax.set_xticks(pos)
        ax.set_xticklabels(cat_labels)
        ax.set_ylabel("Cosine Distance  $1 - \\cos(z_i, z_j)$")
        ax.set_title(f"{btitle} — Pair Distance Distributions")
        ax.legend(loc="upper left", frameon=True)

        # Right: ECDF of Cross-Scene Same-Beh vs Same-Scene Diff-Beh (A vs B)
        ax2 = axes[row_i, 1]
        for pk, ls, name_p in [
            ("cross_scene_same_beh", "-", "Cross-Scene Same-Beh"),
            ("same_scene_diff_beh", "--", "Same-Scene Diff-Beh"),
            ("same_task_diff_phase", ":", "Same-Task Diff-Phase"),
        ]:
            for arr, col, mtag in [(aa[f"dcos_{pk}"], COL_A, "A_base"), (bb[f"dcos_{pk}"], COL_B, "B_reuse")]:
                xs = np.sort(arr)
                ys = np.linspace(0, 1, len(xs))
                ax2.plot(xs, ys, linestyle=ls, color=col, lw=1.8, label=f"{mtag}: {name_p}")
        ax2.set_xlabel("Cosine Distance  $1 - \\cos(z_i, z_j)$")
        ax2.set_ylabel("Empirical CDF")
        ax2.set_title(f"{btitle} — ECDF Separation (Left = Closer)")
        ax2.legend(loc="lower right", fontsize=8, frameon=True)

    fig.suptitle("E32 Fig 1: Behavioral Pair Distance Distributions & ECDFs (Frozen z_op, 1536D)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(E32_FIGURES_DIR / "fig1_pair_distance_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 2: 2x2 Visual-vs-Behavior Disentanglement & Partial Correlation Controls
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    c2_keys = ["beh_sim_vis_sim", "beh_sim_vis_diff", "beh_diff_vis_sim", "beh_diff_vis_diff"]
    c2_lbls = ["Beh-Sim\nVis-Sim", "Beh-Sim\nVis-Diff\n(Invariance)", "Beh-Diff\nVis-Sim\n(Visual Trap)", "Beh-Diff\nVis-Diff"]

    for row_i, (bench, btitle) in enumerate([("val_v100", "Held-Out Val (val_v100)"), ("libero_unseen", "Unseen Multi-Suite (libero_unseen)")]):
        s3 = summary["benchmarks"][bench]["by_repr"]["z_op"]["summary_3seed"]
        ax = axes[row_i, 0]
        x = np.arange(4)
        w = 0.25
        a_m = [s3[f"dcos_{k}"]["A_mean"] for k in c2_keys]
        a_s = [s3[f"dcos_{k}"]["A_std"] for k in c2_keys]
        b_m = [s3[f"dcos_{k}"]["B_mean"] for k in c2_keys]
        b_s = [s3[f"dcos_{k}"]["B_std"] for k in c2_keys]
        c_m = [clip_ref[bench]["geometry_controls"]["pair_distances"][k]["d_cos"]["mean"] for k in c2_keys]
        ax.bar(x - w, a_m, w, yerr=a_s, capsize=3, color=COL_A, label="A_base (z_op)")
        ax.bar(x, b_m, w, yerr=b_s, capsize=3, color=COL_B, label="B_reuse (z_op)")
        ax.bar(x + w, c_m, w, color=COL_CLIP, alpha=0.8, label="CLIP v0 (visual)")
        ax.set_xticks(x)
        ax.set_xticklabels(c2_lbls)
        ax.set_ylabel("Mean Cosine Distance (3-Seed Mean ± Std)")
        ax.set_title(f"{btitle}: 2×2 Visual-vs-Behavior Control")
        ax.legend(loc="upper left")

        # Right: Partial Spearman Correlations & AUROCs across z_op / z_full / z_res
        ax2 = axes[row_i, 1]
        met_specs = [
            ("partial_spearman_dbeh_given_vis", "Partial ρ(z, D_beh | vis)\n(Pure Behavior ↑)"),
            ("partial_spearman_vis_given_dbeh", "Partial ρ(z, vis | D_beh)\n(Visual Leakage ↓)"),
            ("auroc_beh_over_vis_2x2_raw", "2×2 AUROC\nBeh-Sim/Vis-Diff vs Trap ↑"),
            ("auroc_xscene_vs_samescene_raw", "AUROC: Cross-Scene\nvs Same-Scene Diff ↑"),
        ]
        xm = np.arange(len(met_specs))
        am = [s3[k]["A_mean"] for k, _ in met_specs]
        as_ = [s3[k]["A_std"] for k, _ in met_specs]
        bm = [s3[k]["B_mean"] for k, _ in met_specs]
        bs_ = [s3[k]["B_std"] for k, _ in met_specs]
        cm = [
            clip_ref[bench]["geometry_controls"]["correlations"]["partial_spearman_dbeh_given_vis"],
            clip_ref[bench]["geometry_controls"]["correlations"]["partial_spearman_vis_given_dbeh"],
            clip_ref[bench]["geometry_controls"]["ratios_and_aurocs"]["auroc_beh_over_vis_2x2_raw"],
            clip_ref[bench]["geometry_controls"]["ratios_and_aurocs"]["auroc_xscene_vs_samescene_raw"],
        ]
        ax2.bar(xm - w, am, w, yerr=as_, capsize=3, color=COL_A, label="A_base (z_op)")
        ax2.bar(xm, bm, w, yerr=bs_, capsize=3, color=COL_B, label="B_reuse (z_op)")
        ax2.bar(xm + w, cm, w, color=COL_CLIP, alpha=0.8, label="CLIP v0")
        for i in range(len(xm)):
            ax2.text(xm[i] - w, am[i] + 0.015, f"{am[i]:.3f}", ha="center", va="bottom", fontsize=7.5, color=COL_A)
            ax2.text(xm[i], bm[i] + 0.015, f"{bm[i]:.3f}", ha="center", va="bottom", fontsize=7.5, color=COL_B)
        ax2.set_xticks(xm)
        ax2.set_xticklabels([lbl for _, lbl in met_specs], fontsize=8.5)
        ax2.set_ylim(0, 1.08)
        ax2.set_title(f"{btitle}: Behavior Signal vs Visual Shortcut")
        ax2.legend(loc="upper right")

    fig.suptitle("E32 Fig 2: Visual vs Behavioral Disentanglement & Partial Correlation Controls", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(E32_FIGURES_DIR / "fig2_visual_vs_behavior_disentanglement.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 3: Behavioral Retrieval (Recall@1/5/10 & mAP) + Multi-Scale k-NN Purity
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    ret_modes = [
        ("overall", "Overall"),
        ("cross_scene", "Cross-Scene"),
        ("cross_object", "Cross-Object"),
        ("cross_task", "Cross-Task"),
    ]
    ks = [1, 5, 10, 25, 50, 100, 250]

    for row_i, (bench, btitle) in enumerate([("val_v100", "Held-Out Val (val_v100)"), ("libero_unseen", "Unseen Multi-Suite (libero_unseen)")]):
        s3 = summary["benchmarks"][bench]["by_repr"]["z_op"]["summary_3seed"]
        ax = axes[row_i, 0]
        x = np.arange(len(ret_modes))
        w = 0.18
        for j, (mtag, pref, col, alpha) in enumerate([
            ("A_base R@1", "A", COL_A, 0.95),
            ("B_reuse R@1", "B", COL_B, 0.95),
            ("A_base mAP", "A", COL_A, 0.45),
            ("B_reuse mAP", "B", COL_B, 0.45),
        ]):
            is_map = "mAP" in mtag
            vals, errs = [], []
            for mkey, _ in ret_modes:
                mk = "xscene" if mkey == "cross_scene" else ("xobj" if mkey == "cross_object" else ("xtask" if mkey == "cross_task" else "overall"))
                sk = f"ret_{mk}_{'mAP' if is_map else 'r1'}"
                vals.append(s3[sk][f"{pref}_mean"])
                errs.append(s3[sk][f"{pref}_std"])
            off = (j - 1.5) * w
            ax.bar(x + off, vals, w, yerr=errs, capsize=2, color=col, alpha=alpha, label=mtag)
            for xi, vi in zip(x + off, vals):
                ax.text(xi, vi + 0.8, f"{vi:.1f}", ha="center", va="bottom", fontsize=7.2)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in ret_modes])
        ax.set_ylim(0, 104 if row_i == 0 else 62)
        ax.set_ylabel("Score (%)  (3-Seed Mean ± Std)")
        ax.set_title(f"{btitle}: Pure z_op Retrieval (Recall@1 & mAP)")
        ax.legend(ncol=2, loc="upper right", fontsize=8)

        # Multi-scale k-NN behavioral purity (Same-Behavior % & D_act across k=1..250)
        ax2 = axes[row_i, 1]
        a_sb = [np.mean([metrics["A_base"][s][bench]["z_op"]["retrieval_multiscale"]["multiscale_knn"][f"k{k}"]["same_beh_pct"] for s in SEEDS]) for k in ks]
        b_sb = [np.mean([metrics["B_reuse"][s][bench]["z_op"]["retrieval_multiscale"]["multiscale_knn"][f"k{k}"]["same_beh_pct"] for s in SEEDS]) for k in ks]
        c_sb = [clip_ref[bench]["retrieval_multiscale"]["multiscale_knn"][f"k{k}"]["same_beh_pct"] for k in ks]
        a_da = [np.mean([metrics["A_base"][s][bench]["z_op"]["retrieval_multiscale"]["multiscale_knn"][f"k{k}"]["dact"] for s in SEEDS]) for k in ks]
        b_da = [np.mean([metrics["B_reuse"][s][bench]["z_op"]["retrieval_multiscale"]["multiscale_knn"][f"k{k}"]["dact"] for s in SEEDS]) for k in ks]
        ax2.plot(ks, a_sb, "-o", color=COL_A, lw=2.0, label="A_base Same-Beh Purity (%)")
        ax2.plot(ks, b_sb, "-s", color=COL_B, lw=2.0, label="B_reuse Same-Beh Purity (%)")
        ax2.plot(ks, c_sb, "--^", color=COL_CLIP, lw=1.6, label="CLIP v0 Same-Beh Purity (%)")
        ax2.set_xscale("log")
        ax2.set_xticks(ks)
        ax2.set_xticklabels([str(k) for k in ks])
        ax2.set_xlabel("Neighborhood Scale K (Cross-Episode Neighbors)")
        ax2.set_ylabel("Same-Behavior Purity (%) ↑")
        ax2_r = ax2.twinx()
        ax2_r.plot(ks, a_da, ":o", color=COL_A, alpha=0.7, label="A_base Mean D_act ↓")
        ax2_r.plot(ks, b_da, ":s", color=COL_B, alpha=0.7, label="B_reuse Mean D_act ↓")
        ax2_r.set_ylabel("Mean Action Distance D_act ↓")
        ax2_r.grid(False)
        ax2.set_title(f"{btitle}: Local-to-Global Neighborhood Purity (k=1..250)")
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="center right", fontsize=7.5)

    fig.suptitle("E32 Fig 3: Behavioral Retrieval (Zero-Metadata, Zero-Leakage) & Multi-Scale Neighborhood Purity", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(E32_FIGURES_DIR / "fig3_behavioral_retrieval_and_multiscale.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 4: Dedicated Grasp vs Lift & Manipulation Stage Geometry Check
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    st_short = ["Appr", "Grasp", "Lift", "Trans", "Place", "Rel", "Art/P", "Retr"]

    # Top-left: Stage contrast distance bar chart on val_v100 (z_op)
    ax = axes[0, 0]
    sc_keys = [
        ("grasp_grasp_xscene", "Grasp-Grasp\n(xScene)"),
        ("lift_lift_xscene", "Lift-Lift\n(xScene)"),
        ("grasp_lift_same_task", "Grasp-Lift\n(SameTask)"),
        ("grasp_lift_xtask", "Grasp-Lift\n(xTask)"),
        ("lift_place", "Lift-Place"),
        ("grasp_release", "Grasp-Rel"),
    ]
    s3_v = summary["benchmarks"]["val_v100"]["by_repr"]["z_op"]["summary_3seed"]
    xs = np.arange(len(sc_keys))
    w = 0.34
    ax.bar(xs - w / 2, [s3_v[f"dcos_{k}"]["A_mean"] for k, _ in sc_keys], w,
           yerr=[s3_v[f"dcos_{k}"]["A_std"] for k, _ in sc_keys], capsize=3, color=COL_A, label="A_base (z_op)")
    ax.bar(xs + w / 2, [s3_v[f"dcos_{k}"]["B_mean"] for k, _ in sc_keys], w,
           yerr=[s3_v[f"dcos_{k}"]["B_std"] for k, _ in sc_keys], capsize=3, color=COL_B, label="B_reuse (z_op)")
    ax.set_xticks(xs)
    ax.set_xticklabels([l for _, l in sc_keys], fontsize=8.5)
    ax.set_ylabel("Mean Cosine Distance")
    ax.set_title("val_v100: Grasp vs Lift vs Place Pairwise Latent Distance (z_op)")
    ax.legend()

    # Top-right: Same on libero_unseen
    ax = axes[0, 1]
    s3_u = summary["benchmarks"]["libero_unseen"]["by_repr"]["z_op"]["summary_3seed"]
    ax.bar(xs - w / 2, [s3_u[f"dcos_{k}"]["A_mean"] for k, _ in sc_keys], w,
           yerr=[s3_u[f"dcos_{k}"]["A_std"] for k, _ in sc_keys], capsize=3, color=COL_A, label="A_base (z_op)")
    ax.bar(xs + w / 2, [s3_u[f"dcos_{k}"]["B_mean"] for k, _ in sc_keys], w,
           yerr=[s3_u[f"dcos_{k}"]["B_std"] for k, _ in sc_keys], capsize=3, color=COL_B, label="B_reuse (z_op)")
    ax.set_xticks(xs)
    ax.set_xticklabels([l for _, l in sc_keys], fontsize=8.5)
    ax.set_ylabel("Mean Cosine Distance")
    ax.set_title("libero_unseen: Grasp vs Lift vs Place Pairwise Latent Distance (z_op)")
    ax.legend()

    # Bottom-left: val_v100 Cross-Scene Top-5 k-NN Stage Confusion Matrix for B_reuse (3-seed mean)
    cm_a = np.mean([metrics["A_base"][s]["val_v100"]["z_op"]["retrieval_multiscale"]["stage_knn_confusion"]["cross_scene"]["k5"]["confusion_pct"] for s in SEEDS], axis=0)
    cm_b = np.mean([metrics["B_reuse"][s]["val_v100"]["z_op"]["retrieval_multiscale"]["stage_knn_confusion"]["cross_scene"]["k5"]["confusion_pct"] for s in SEEDS], axis=0)
    ax = axes[1, 0]
    im = ax.imshow(cm_b, cmap="Blues", vmin=0, vmax=80)
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.set_xticklabels(st_short, rotation=30)
    ax.set_yticklabels(st_short)
    ax.set_xlabel("Retrieved Cross-Scene Top-5 Neighbor Stage")
    ax.set_ylabel("Query Physical Stage")
    ax.set_title("val_v100 Cross-Scene k-NN Stage Composition: B_reuse (z_op, %)")
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{cm_b[i, j]:.1f}", ha="center", va="center", fontsize=7.5,
                    color="white" if cm_b[i, j] > 42 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Bottom-right: Delta Heatmap (B_reuse - A_base) of Cross-Scene Top-5 k-NN Stage Confusion
    ax = axes[1, 1]
    diff_cm = cm_b - cm_a
    vmax = max(5.0, float(np.abs(diff_cm).max()))
    im2 = ax.imshow(diff_cm, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.set_xticklabels(st_short, rotation=30)
    ax.set_yticklabels(st_short)
    ax.set_xlabel("Retrieved Cross-Scene Top-5 Neighbor Stage")
    ax.set_ylabel("Query Physical Stage")
    ax.set_title("Δ (B_reuse − A_base) Cross-Scene k-NN Stage Composition (pp)")
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{diff_cm[i, j]:+.1f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(diff_cm[i, j]) > 0.6 * vmax else "black")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("E32 Fig 4: Dedicated Grasp vs Lift & Manipulation Stage Neighborhood Check (Frozen z_op)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(E32_FIGURES_DIR / "fig4_grasp_lift_stage_geometry.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 5: Linear Probes (z_op / z_full / z_res) + Alignment/Uniformity + Effective Rank
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))

    # Top-left: Linear probes on val_v100 across z_op, z_full, z_res
    ax = axes[0, 0]
    p_specs = [
        ("probe_act_r2_all", "Action R²\n(×100)", 100.0),
        ("probe_obj_motion_r2", "3D ObjMot\nR² (×100)", 100.0),
        ("probe_grip_f1", "Gripper5\nMacro-F1", 1.0),
        ("probe_stage_f1", "Stage8\nMacro-F1", 1.0),
        ("probe_gl_bin_acc", "Grasp/Lift\nBin Acc", 1.0),
        ("probe_contact_f1", "Contact7\nMacro-F1", 1.0),
    ]
    xp = np.arange(len(p_specs))
    w = 0.34
    s3_vop = summary["benchmarks"]["val_v100"]["by_repr"]["z_op"]["summary_3seed"]
    a_v = [s3_vop[k]["A_mean"] * sc for k, _, sc in p_specs]
    a_e = [s3_vop[k]["A_std"] * sc for k, _, sc in p_specs]
    b_v = [s3_vop[k]["B_mean"] * sc for k, _, sc in p_specs]
    b_e = [s3_vop[k]["B_std"] * sc for k, _, sc in p_specs]
    ax.bar(xp - w / 2, a_v, w, yerr=a_e, capsize=3, color=COL_A, label="A_base (z_op)")
    ax.bar(xp + w / 2, b_v, w, yerr=b_e, capsize=3, color=COL_B, label="B_reuse (z_op)")
    for i in range(len(xp)):
        ax.text(xp[i] - w / 2, a_v[i] + 0.6, f"{a_v[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color=COL_A)
        ax.text(xp[i] + w / 2, b_v[i] + 0.6, f"{b_v[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color=COL_B)
    ax.set_xticks(xp)
    ax.set_xticklabels([l for _, l, _ in p_specs], fontsize=8.5)
    ax.set_ylim(40, 105)
    ax.set_ylabel("Score (% / R²×100)")
    ax.set_title("val_v100: Frozen-Encoder Behavior Separability Linear Probes (z_op)")
    ax.legend(loc="lower right")

    # Top-right: Same linear probes on libero_unseen
    ax = axes[0, 1]
    s3_uop = summary["benchmarks"]["libero_unseen"]["by_repr"]["z_op"]["summary_3seed"]
    a_u = [s3_uop[k]["A_mean"] * sc for k, _, sc in p_specs]
    a_ue = [s3_uop[k]["A_std"] * sc for k, _, sc in p_specs]
    b_u = [s3_uop[k]["B_mean"] * sc for k, _, sc in p_specs]
    b_ue = [s3_uop[k]["B_std"] * sc for k, _, sc in p_specs]
    ax.bar(xp - w / 2, a_u, w, yerr=a_ue, capsize=3, color=COL_A, label="A_base (z_op)")
    ax.bar(xp + w / 2, b_u, w, yerr=b_ue, capsize=3, color=COL_B, label="B_reuse (z_op)")
    for i in range(len(xp)):
        ax.text(xp[i] - w / 2, a_u[i] + a_ue[i] + 1.0, f"{a_u[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color=COL_A)
        ax.text(xp[i] + w / 2, b_u[i] + b_ue[i] + 1.0, f"{b_u[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color=COL_B)
    ax.set_xticks(xp)
    ax.set_xticklabels([l for _, l, _ in p_specs], fontsize=8.5)
    ax.set_ylim(20, 108)
    ax.set_ylabel("Score (% / R²×100)")
    ax.set_title("libero_unseen: Frozen-Encoder Behavior Separability Linear Probes (z_op)")
    ax.legend(loc="lower right")

    # Bottom-left: Alignment vs Uniformity Plane (z_op, z_full, z_res across all 3 seeds!)
    ax = axes[1, 0]
    markers = {"z_op": "o", "z_full": "s", "z_res": "^"}
    for rname in REPRS:
        for m, col in [("A_base", COL_A), ("B_reuse", COL_B)]:
            xs_u = [metrics[m][s]["val_v100"][rname]["geometry_controls"]["alignment_uniformity"]["uniformity_t2_raw"] for s in SEEDS]
            ys_a = [metrics[m][s]["val_v100"][rname]["geometry_controls"]["alignment_uniformity"]["alignment_xscene_raw"] for s in SEEDS]
            ax.scatter(xs_u, ys_a, c=col, marker=markers[rname], s=65, alpha=0.85, label=f"{m} ({rname})")
    ax.set_xlabel("Uniformity  $\\log \\mathbb{E}[e^{-2\\|u-v\\|^2}]$  (Lower = More Uniform)")
    ax.set_ylabel("Cross-Scene Alignment  $\\mathbb{E}[\\|u-v\\|^2]$  (Lower = Tighter)")
    ax.set_ylim(0.95, 1.92)
    ax.set_title("val_v100: Alignment vs Uniformity (3 Seeds × z_op / z_full / z_res)")
    ax.legend(ncol=2, fontsize=8, loc="lower left")

    # Bottom-right: Effective Rank & Representation Breakdown (z_op vs z_full vs z_res)
    ax = axes[1, 1]
    xr = np.arange(3)
    w = 0.34
    a_er = [summary["benchmarks"]["val_v100"]["by_repr"][r]["summary_3seed"]["effective_rank"]["A_mean"] for r in REPRS]
    a_es = [summary["benchmarks"]["val_v100"]["by_repr"][r]["summary_3seed"]["effective_rank"]["A_std"] for r in REPRS]
    b_er = [summary["benchmarks"]["val_v100"]["by_repr"][r]["summary_3seed"]["effective_rank"]["B_mean"] for r in REPRS]
    b_es = [summary["benchmarks"]["val_v100"]["by_repr"][r]["summary_3seed"]["effective_rank"]["B_std"] for r in REPRS]
    ax.bar(xr - w / 2, a_er, w, yerr=a_es, capsize=3, color=COL_A, label="A_base")
    ax.bar(xr + w / 2, b_er, w, yerr=b_es, capsize=3, color=COL_B, label="B_reuse")
    for i in range(3):
        ax.text(xr[i] - w / 2, a_er[i] + a_es[i] + 4, f"{a_er[i]:.1f}", ha="center", va="bottom", fontsize=8.5, color=COL_A)
        ax.text(xr[i] + w / 2, b_er[i] + b_es[i] + 4, f"{b_er[i]:.1f}", ha="center", va="bottom", fontsize=8.5, color=COL_B)
    ax.set_xticks(xr)
    ax.set_xticklabels(["z_op (1536D)", "z_full (3072D)", "z_res (1536D)"])
    ax.set_ylim(0, 290)
    ax.set_ylabel("Spectral Effective Rank")
    ax.set_title("val_v100: Spectral Effective Rank & Collapse Check")
    ax.legend()

    fig.suptitle("E32 Fig 5: Linear Behavior Probes, Alignment–Uniformity Trade-off & Effective Rank", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(E32_FIGURES_DIR / "fig5_probes_rank_alignment_uniformity.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 6: Concrete Qualitative RGB Retrieval Success & Failure Cases
    # =========================================================================
    # Pick 4 representative cases across val_v100 & libero_unseen:
    #   Row 0: libero_unseen Cross-Scene B wins over A
    #   Row 1: val_v100 Cross-Scene A wins over B (Reuse failure case!)
    #   Row 2: libero_unseen Visual-Trap failure (static scene fools retrieval!)
    #   Row 3: val_v100 Grasp query confused as Lift
    selected_rows = []
    for bench, key, row_title in [
        ("libero_unseen", "B_wins_cross_scene", "Case 1 (Unseen Cross-Scene): B_reuse Succeeds, A_base Fails"),
        ("val_v100", "A_wins_cross_scene_B_failure", "Case 2 (Val Cross-Scene): A_base Succeeds, B_reuse Fails"),
        ("libero_unseen", "B_visual_trap_failure", "Case 3 (Unseen Visual Trap): B_reuse Fooled by Static Scene"),
        ("val_v100", "grasp_query_B_confused_as_Lift", "Case 4 (Val Grasp vs Lift): B_reuse Confuses Grasp with Lift"),
    ]:
        lst = cases[bench].get(key, [])
        if not lst and key == "grasp_query_B_confused_as_Lift":
            lst = cases[bench].get("grasp_query_both_confused_as_Lift", [])
        if lst:
            selected_rows.append((row_title, lst[0]))

    if selected_rows:
        fig, axes = plt.subplots(len(selected_rows), 3, figsize=(16.5, 4.3 * len(selected_rows)))
        if len(selected_rows) == 1:
            axes = axes[None, :]
        def _short_sc(s: str) -> str:
            return s.replace("libero_goal_chain_selected_view", "goal_chain_unseen").replace("libero_10/", "")
        for ri, (rtitle, c) in enumerate(selected_rows):
            for ci_col, (role, entry) in enumerate([("QUERY", c["query"]), ("A_base Top-1", c["A_top1"]), ("B_reuse Top-1", c["B_top1"])]):
                ax = axes[ri, ci_col]
                strip = _read_clip_rgb_strip(entry["ep_id"], int(entry["start_step"]))
                ax.imshow(strip)
                ax.set_xticks([])
                ax.set_yticks([])
                sc_s = _short_sc(entry["scene"])
                if role == "QUERY":
                    sub = (
                        f"{rtitle}\nQUERY [{entry['manip_stage']}] {entry['active_obj']} | {sc_s}\n"
                        f"dz_ee={entry['ee_dz_cm']:+.1f}cm, dz_obj={entry['obj_dz_cm']:+.1f}cm, gw={entry['gw_mid_cm']:.1f}cm"
                    )
                else:
                    ok = "MATCH" if entry["same_stage"] and entry["d_act"] <= 0.48 else "MISMATCH"
                    sub = (
                        f"{role} ({ok}) [{entry['manip_stage']}] {entry['active_obj']} | {sc_s}\n"
                        f"sim={entry['sim']:.3f} | D_act={entry['d_act']:.3f} | v0_ag={entry['v0_ag_cos']:.3f} | "
                        f"dz_ee={entry['ee_dz_cm']:+.1f}cm"
                    )
                ax.set_title(sub, fontsize=8.3, pad=6, fontweight="bold" if role == "QUERY" else "normal")
        fig.suptitle("E32 Fig 6: Qualitative Retrieval Cases & Failure Modes (Top: Agentview t=0/8/15, Bottom: Wrist t=0/8/15)", fontsize=13, fontweight="bold")
        fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.02, hspace=0.38, wspace=0.06)
        fig.savefig(E32_FIGURES_DIR / "fig6_retrieval_cases_and_failures.png", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    ensure_dirs()
    t0 = time.monotonic()
    print("[Step 4] Computing paired statistical tests & 3-seed summaries...", flush=True)
    summary = compute_all_paired_comparisons()
    print("[Step 4] Extracting qualitative retrieval & failure cases...", flush=True)
    cases = extract_qualitative_cases(summary)
    print("[Step 4] Generating 6 diagnostic figures...", flush=True)
    generate_figures(summary, cases)
    print(f"[Step 4 DONE] Elapsed {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
