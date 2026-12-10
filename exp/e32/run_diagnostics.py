"""Step 3: Full E32 Behavioral Latent Geometry, Retrieval, Linear Probe, and Control Diagnostics.

Evaluates frozen E29 paired encoders (`A_base` vs `B_reuse`, Seeds 42/101/202) across:
  - Representations: `z_op` (1536D, primary), `z_full` (3072D), `z_res` (1536D), plus `clip_v0` reference
  - Benchmarks: `val_v100` (1,555 held-out Val eps, 23,390 segs) & `libero_unseen` (800 unseen multi-suite eps)

Strict E32 Discipline:
  - Encoders 100% frozen; embeddings loaded from independent single-clip forward passes.
  - Zero Forward Predictor, zero Q/K head, zero Reranker, zero Task/Layout metadata in retrieval.
  - Strictly excludes same trajectory (and therefore all overlapping/nearby temporal windows) in retrieval.
  - Independent linear probes trained strictly on episode-disjoint splits.
  - Saves full per-pair & per-query arrays for exact paired statistical tests (Wilcoxon, t-test, Bootstrap CI).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from e5.train import atomic_write_json
from e12.eval_suite import _ridge_fit_predict
from e25.phase_a_retrieval import load_action_stats_and_all_actions, load_shared_segment_context
from e25.phase_b_eval import _gini
from e29.eval_representation import compute_f1_binary, compute_macro_f1, fast_roc_auc, fit_gpu_linear_classifier

from . import (
    CONTROL_2X2_CATEGORIES,
    E32_CACHE_DIR,
    E32_EMB_DIR,
    E32_METRICS_DIR,
    E32_PAIRS_DIR,
    MANIP_STAGES,
    MODELS,
    OP_DIM,
    PAIR_CATEGORIES,
    REPRS,
    SEEDS,
    STAGE_CONTRAST_CATEGORIES,
    ensure_dirs,
)


def extract_repr_array(b_fp16: torch.Tensor, repr_name: str) -> np.ndarray:
    """Extract float32 `(N, D)` array for `z_op`, `z_full`, or `z_res`."""
    n = b_fp16.shape[0]
    if repr_name == "z_op":
        return b_fp16[:, :, :OP_DIM].float().reshape(n, -1).numpy()
    if repr_name == "z_res":
        return b_fp16[:, :, OP_DIM:].float().reshape(n, -1).numpy()
    if repr_name == "z_full":
        return b_fp16.float().reshape(n, -1).numpy()
    raise ValueError(f"Unknown repr_name: {repr_name}")


def l2_normalize_np(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(n, 1e-8)).astype(np.float32)


def dist_summary(d: np.ndarray) -> Dict[str, float]:
    if len(d) == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "median": float("nan")}
    q10, q25, q50, q75, q90 = np.quantile(d, [0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "n": int(len(d)),
        "mean": round(float(d.mean()), 6),
        "std": round(float(d.std()), 6),
        "median": round(float(q50), 6),
        "q25": round(float(q25), 6),
        "q75": round(float(q75), 6),
        "iqr": round(float(q75 - q25), 6),
        "p10": round(float(q10), 6),
        "p90": round(float(q90), 6),
    }


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Exact rank-based partial Spearman correlation corr(x, y | z)."""
    r_xy = float(spearmanr(x, y).statistic)
    r_xz = float(spearmanr(x, z).statistic)
    r_yz = float(spearmanr(y, z).statistic)
    denom = math.sqrt(max(1.0 - r_xz * r_xz, 1e-12) * max(1.0 - r_yz * r_yz, 1e-12))
    return float((r_xy - r_xz * r_yz) / denom)


def compute_spectral_and_collapse_stats(
    Z: np.ndarray,
    device: torch.device,
    b_tokens_fp16: Optional[torch.Tensor] = None,
    repr_name: str = "z_op",
) -> Dict[str, Any]:
    """Effective rank, participation ratio, variance spectrum, dead dims, and token diversity."""
    zt = torch.from_numpy(Z).to(device=device, dtype=torch.float64)
    mu = zt.mean(dim=0, keepdim=True)
    zc = zt - mu
    cov = (zc.T @ zc) / max(float(zt.shape[0] - 1), 1.0)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(0.0).flip(0)
    tot = eigvals.sum().clamp_min(1e-12)
    p = (eigvals / tot).clamp_min(1e-12)
    erank = float(torch.exp(-(p * torch.log(p)).sum()).item())
    pr = float((tot * tot / (eigvals * eigvals).sum().clamp_min(1e-12)).item())
    cum = torch.cumsum(eigvals, dim=0) / tot

    stds = zc.std(dim=0).cpu().numpy()
    norms = torch.linalg.norm(zt, dim=-1).cpu().numpy()

    out: Dict[str, Any] = {
        "dim": int(Z.shape[1]),
        "effective_rank": round(erank, 3),
        "participation_ratio": round(pr, 3),
        "top1_var_ratio": round(float(cum[0].item()), 5),
        "top10_var_ratio": round(float(cum[min(9, len(cum) - 1)].item()), 5),
        "top50_var_ratio": round(float(cum[min(49, len(cum) - 1)].item()), 5),
        "top100_var_ratio": round(float(cum[min(99, len(cum) - 1)].item()), 5),
        "dim_std_mean": round(float(stds.mean()), 6),
        "dim_std_std": round(float(stds.std()), 6),
        "dim_std_min": round(float(stds.min()), 6),
        "dim_std_max": round(float(stds.max()), 6),
        "dim_var_mean": round(float((stds ** 2).mean()), 6),
        "dead_dims_lt_1e3": int((stds < 1e-3).sum()),
        "dead_dims_lt_1e2": int((stds < 1e-2).sum()),
        "norm_mean": round(float(norms.mean()), 5),
        "norm_std": round(float(norms.std()), 5),
        "norm_cv": round(float(norms.std() / max(norms.mean(), 1e-8)), 5),
    }

    if b_tokens_fp16 is not None and repr_name in ("z_op", "z_res", "z_full"):
        if repr_name == "z_op":
            tok = b_tokens_fp16[:, :, :OP_DIM].float()
        elif repr_name == "z_res":
            tok = b_tokens_fp16[:, :, OP_DIM:].float()
        else:
            tok = b_tokens_fp16.float()
        # Token-wise norms & average inter-token cosine similarity (check token collapse!)
        t_norms = tok.norm(dim=-1).mean(dim=0).numpy()
        tn = F.normalize(tok, dim=-1, eps=1e-6)  # (N, 4, d)
        # Sample 4096 clips for inter-token cosine
        sub = tn[: min(4096, len(tn))]
        inter = torch.bmm(sub, sub.transpose(1, 2))  # (M, 4, 4)
        off_mask = ~torch.eye(4, dtype=torch.bool)
        inter_cos = float(inter[:, off_mask].mean().item())
        out["token_norms"] = [round(float(x), 4) for x in t_norms.tolist()]
        out["inter_token_cos"] = round(inter_cos, 5)
    return out


def compute_geometry_and_controls(
    Z: np.ndarray,
    kin: Dict[str, Any],
    pair_bench: Dict[str, Any],
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Evaluate all pair categories, alignment/uniformity, ratios, 2x2 controls, and Grasp-vs-Lift geometry."""
    Z_unit = l2_normalize_np(Z)
    Z_cent = l2_normalize_np(Z - Z.mean(axis=0, keepdims=True))
    rms_scale = float(np.sqrt(np.mean(np.sum((Z - Z.mean(axis=0, keepdims=True)) ** 2, axis=-1))))

    pairs = pair_bench["pairs"]
    cat_stats: Dict[str, Any] = {}
    saved_dists: Dict[str, np.ndarray] = {}

    all_pair_keys = (
        list(PAIR_CATEGORIES)
        + list(CONTROL_2X2_CATEGORIES)
        + list(STAGE_CONTRAST_CATEGORIES)
        + ["random_cross_ep"]
    )
    for k in all_pair_keys:
        entry = pairs[k]
        ia, ib = entry["ia"], entry["ib"]
        if len(ia) == 0:
            cat_stats[k] = {"n": 0}
            saved_dists[f"dcos_{k}"] = np.zeros(0, dtype=np.float32)
            saved_dists[f"dcent_{k}"] = np.zeros(0, dtype=np.float32)
            continue
        d_cos = (1.0 - (Z_unit[ia] * Z_unit[ib]).sum(axis=-1)).astype(np.float32)
        d_cent = (1.0 - (Z_cent[ia] * Z_cent[ib]).sum(axis=-1)).astype(np.float32)
        d_l2n = (np.linalg.norm(Z[ia] - Z[ib], axis=-1) / max(rms_scale, 1e-8)).astype(np.float32)
        cat_stats[k] = {
            "d_cos": dist_summary(d_cos),
            "d_cos_centered": dist_summary(d_cent),
            "d_l2_rms": dist_summary(d_l2n),
        }
        saved_dists[f"dcos_{k}"] = d_cos
        saved_dists[f"dcent_{k}"] = d_cent

    # === Alignment & Uniformity (Wang & Isola 2020 on S^{D-1}: ||u-v||^2 = 2 * d_cos) ===
    def _align(key: str, centered: bool = False) -> float:
        arr = saved_dists[f"{'dcent' if centered else 'dcos'}_{key}"]
        return round(float(np.mean(2.0 * arr)), 6) if len(arr) > 0 else float("nan")

    def _unif(centered: bool = False, t: float = 2.0) -> float:
        arr = saved_dists[f"{'dcent' if centered else 'dcos'}_random_cross_ep"]
        sq = 2.0 * arr.astype(np.float64)
        # log-mean-exp for numerical stability
        v = -t * sq
        m = float(np.max(v))
        return round(float(m + math.log(float(np.mean(np.exp(v - m))))), 6)

    d_rand = saved_dists["dcos_random_cross_ep"]
    d_rand_c = saved_dists["dcent_random_cross_ep"]
    alignment_uniformity = {
        "alignment_xscene_raw": _align("cross_scene_same_beh", False),
        "alignment_xobj_raw": _align("cross_object_same_beh", False),
        "alignment_xtask_raw": _align("cross_task_related_beh", False),
        "uniformity_t2_raw": _unif(False, 2.0),
        "anisotropy_mean_cos_raw": round(float(1.0 - d_rand.mean()), 6),
        "alignment_xscene_centered": _align("cross_scene_same_beh", True),
        "alignment_xobj_centered": _align("cross_object_same_beh", True),
        "alignment_xtask_centered": _align("cross_task_related_beh", True),
        "uniformity_t2_centered": _unif(True, 2.0),
        "anisotropy_mean_cos_centered": round(float(1.0 - d_rand_c.mean()), 6),
    }

    # === Within / Between Ratios & Separability AUROCs ===
    def _ratio(num_key: str, den_key: str, centered: bool = False) -> float:
        pfx = "dcent" if centered else "dcos"
        a, b = saved_dists[f"{pfx}_{num_key}"], saved_dists[f"{pfx}_{den_key}"]
        if len(a) == 0 or len(b) == 0:
            return float("nan")
        return round(float(a.mean() / max(float(b.mean()), 1e-8)), 5)

    def _pair_auroc(pos_key: str, neg_key: str, centered: bool = False) -> float:
        pfx = "dcent" if centered else "dcos"
        dp, dn = saved_dists[f"{pfx}_{pos_key}"], saved_dists[f"{pfx}_{neg_key}"]
        if len(dp) == 0 or len(dn) == 0:
            return float("nan")
        y = np.concatenate([np.ones(len(dp), dtype=np.int64), np.zeros(len(dn), dtype=np.int64)])
        # Higher score = closer (-distance)
        s = np.concatenate([-dp, -dn])
        return round(fast_roc_auc(y, s), 5)

    r_entry = pairs["random_cross_ep"]
    same_b_mask = r_entry["is_same_beh"]
    diff_b_mask = r_entry["is_diff_beh"]
    d_same_all = np.concatenate([saved_dists["dcos_cross_scene_same_beh"], saved_dists["dcos_cross_object_same_beh"]])
    d_diff_all = d_rand[diff_b_mask] if diff_b_mask.any() else d_rand
    d_same_all_c = np.concatenate([saved_dists["dcent_cross_scene_same_beh"], saved_dists["dcent_cross_object_same_beh"]])
    d_diff_all_c = d_rand_c[diff_b_mask] if diff_b_mask.any() else d_rand_c

    ratios_and_aurocs = {
        "same_beh_mean_dcos": round(float(d_same_all.mean()), 6),
        "diff_beh_mean_dcos": round(float(d_diff_all.mean()), 6),
        "within_between_ratio_all_raw": round(float(d_same_all.mean() / max(float(d_diff_all.mean()), 1e-8)), 5),
        "within_between_ratio_all_centered": round(float(d_same_all_c.mean() / max(float(d_diff_all_c.mean()), 1e-8)), 5),
        "ratio_xscene_vs_samescene_raw": _ratio("cross_scene_same_beh", "same_scene_diff_beh", False),
        "ratio_xscene_vs_samescene_centered": _ratio("cross_scene_same_beh", "same_scene_diff_beh", True),
        "ratio_xobj_vs_samescene_raw": _ratio("cross_object_same_beh", "same_scene_diff_beh", False),
        "ratio_xobj_vs_samescene_centered": _ratio("cross_object_same_beh", "same_scene_diff_beh", True),
        "ratio_xtask_vs_sametask_diffphase_raw": _ratio("cross_task_related_beh", "same_task_diff_phase", False),
        "ratio_xtask_vs_sametask_diffphase_centered": _ratio("cross_task_related_beh", "same_task_diff_phase", True),
        "auroc_xscene_vs_samescene_raw": _pair_auroc("cross_scene_same_beh", "same_scene_diff_beh", False),
        "auroc_xscene_vs_samescene_centered": _pair_auroc("cross_scene_same_beh", "same_scene_diff_beh", True),
        "auroc_xobj_vs_samescene_raw": _pair_auroc("cross_object_same_beh", "same_scene_diff_beh", False),
        "auroc_xtask_vs_sametask_diffphase_raw": _pair_auroc("cross_task_related_beh", "same_task_diff_phase", False),
        "auroc_beh_over_vis_2x2_raw": _pair_auroc("beh_sim_vis_diff", "beh_diff_vis_sim", False),
        "auroc_beh_over_vis_2x2_centered": _pair_auroc("beh_sim_vis_diff", "beh_diff_vis_sim", True),
        "disentanglement_gap_raw": round(
            float(saved_dists["dcos_beh_diff_vis_sim"].mean() - saved_dists["dcos_beh_sim_vis_diff"].mean()), 6
        ) if len(saved_dists["dcos_beh_sim_vis_diff"]) > 0 and len(saved_dists["dcos_beh_diff_vis_sim"]) > 0 else float("nan"),
        "disentanglement_gap_centered": round(
            float(saved_dists["dcent_beh_diff_vis_sim"].mean() - saved_dists["dcent_beh_sim_vis_diff"].mean()), 6
        ) if len(saved_dists["dcent_beh_sim_vis_diff"]) > 0 and len(saved_dists["dcent_beh_diff_vis_sim"]) > 0 else float("nan"),
    }

    # === Global & Partial Spearman Correlations on 20k random cross-episode pairs ===
    d_beh_r = r_entry["d_beh"]
    d_act_r = r_entry["d_act"]
    d_obj_r = r_entry["d_obj"]
    d_vis_ag_r = 1.0 - r_entry["v0_ag_cos"]
    d_vis_both_r = 1.0 - r_entry["v0_both_cos"]
    correlations = {
        "spearman_dcos_dbeh": round(float(spearmanr(d_rand, d_beh_r).statistic), 5),
        "spearman_dcos_dact": round(float(spearmanr(d_rand, d_act_r).statistic), 5),
        "spearman_dcos_dobj": round(float(spearmanr(d_rand, d_obj_r).statistic), 5),
        "spearman_dcos_vis_ag": round(float(spearmanr(d_rand, d_vis_ag_r).statistic), 5),
        "spearman_dcos_vis_both": round(float(spearmanr(d_rand, d_vis_both_r).statistic), 5),
        "partial_spearman_dbeh_given_vis": round(partial_spearman(d_rand, d_beh_r, d_vis_both_r), 5),
        "partial_spearman_dact_given_vis": round(partial_spearman(d_rand, d_act_r, d_vis_both_r), 5),
        "partial_spearman_dobj_given_vis": round(partial_spearman(d_rand, d_obj_r, d_vis_both_r), 5),
        "partial_spearman_vis_given_dbeh": round(partial_spearman(d_rand, d_vis_both_r, d_beh_r), 5),
        "partial_spearman_vis_ag_given_dbeh": round(partial_spearman(d_rand, d_vis_ag_r, d_beh_r), 5),
        "spearman_dcent_dbeh": round(float(spearmanr(d_rand_c, d_beh_r).statistic), 5),
        "partial_spearman_dcent_dbeh_given_vis": round(partial_spearman(d_rand_c, d_beh_r, d_vis_both_r), 5),
        "partial_spearman_dcent_vis_given_dbeh": round(partial_spearman(d_rand_c, d_vis_both_r, d_beh_r), 5),
    }

    # === Dedicated Grasp vs Lift & Stage Centroid / Fisher Discriminant Geometry ===
    stages = kin["manip_stage"]
    d_gg = saved_dists["dcos_grasp_grasp_xscene"]
    d_ll = saved_dists["dcos_lift_lift_xscene"]
    d_gl_st = saved_dists["dcos_grasp_lift_same_task"]
    d_gl_xt = saved_dists["dcos_grasp_lift_xtask"]

    within_gl = np.concatenate([d_gg, d_ll]) if (len(d_gg) > 0 and len(d_ll) > 0) else np.zeros(0, dtype=np.float32)
    auroc_gl_st = (
        round(
            fast_roc_auc(
                np.concatenate([np.ones(len(within_gl), dtype=np.int64), np.zeros(len(d_gl_st), dtype=np.int64)]),
                np.concatenate([-within_gl, -d_gl_st]),
            ),
            5,
        )
        if (len(within_gl) > 0 and len(d_gl_st) > 0)
        else float("nan")
    )
    auroc_gl_xt = (
        round(
            fast_roc_auc(
                np.concatenate([np.ones(len(within_gl), dtype=np.int64), np.zeros(len(d_gl_xt), dtype=np.int64)]),
                np.concatenate([-within_gl, -d_gl_xt]),
            ),
            5,
        )
        if (len(within_gl) > 0 and len(d_gl_xt) > 0)
        else float("nan")
    )

    # Centroids & Fisher ratio between Grasp (1), Lift (2), Transport (3), Lower_Place (4), Release (5)
    stage_centroids = {}
    stage_within_var = {}
    for sid in range(len(MANIP_STAGES)):
        m = stages == sid
        if m.sum() >= 5:
            zs = Z_unit[m]
            c = zs.mean(axis=0)
            stage_centroids[sid] = c
            stage_within_var[sid] = float(np.mean(np.sum((zs - c[None, :]) ** 2, axis=-1)))

    def _fisher(s1: int, s2: int) -> Tuple[float, float]:
        if s1 not in stage_centroids or s2 not in stage_centroids:
            return float("nan"), float("nan")
        c1, c2 = stage_centroids[s1], stage_centroids[s2]
        b2 = float(np.sum((c1 - c2) ** 2))
        w2 = 0.5 * (stage_within_var[s1] + stage_within_var[s2])
        cos_d = float(1.0 - np.dot(c1, c2) / max(np.linalg.norm(c1) * np.linalg.norm(c2), 1e-8))
        return round(b2 / max(w2, 1e-8), 5), round(cos_d, 5)

    f_gl, cd_gl = _fisher(1, 2)
    f_lp, cd_lp = _fisher(2, 4)
    f_gr, cd_gr = _fisher(1, 5)
    f_ag, cd_ag = _fisher(0, 1)
    f_lt, cd_lt = _fisher(2, 3)

    grasp_lift_geom = {
        "d_grasp_grasp_xscene": round(float(d_gg.mean()), 6) if len(d_gg) else float("nan"),
        "d_lift_lift_xscene": round(float(d_ll.mean()), 6) if len(d_ll) else float("nan"),
        "d_grasp_lift_same_task": round(float(d_gl_st.mean()), 6) if len(d_gl_st) else float("nan"),
        "d_grasp_lift_xtask": round(float(d_gl_xt.mean()), 6) if len(d_gl_xt) else float("nan"),
        "sep_ratio_gl_same_task": round(float(d_gl_st.mean() / max(float(within_gl.mean()), 1e-8)), 5) if (len(within_gl) and len(d_gl_st)) else float("nan"),
        "sep_ratio_gl_xtask": round(float(d_gl_xt.mean() / max(float(within_gl.mean()), 1e-8)), 5) if (len(within_gl) and len(d_gl_xt)) else float("nan"),
        "auroc_grasp_vs_lift_same_task": auroc_gl_st,
        "auroc_grasp_vs_lift_xtask": auroc_gl_xt,
        "fisher_grasp_lift": f_gl,
        "centroid_cos_dist_grasp_lift": cd_gl,
        "fisher_lift_place": f_lp,
        "centroid_cos_dist_lift_place": cd_lp,
        "fisher_grasp_release": f_gr,
        "centroid_cos_dist_grasp_release": cd_gr,
        "fisher_approach_grasp": f_ag,
        "centroid_cos_dist_approach_grasp": cd_ag,
        "fisher_lift_transport": f_lt,
        "centroid_cos_dist_lift_transport": cd_lt,
    }

    return (
        {
            "pair_distances": cat_stats,
            "alignment_uniformity": alignment_uniformity,
            "ratios_and_aurocs": ratios_and_aurocs,
            "correlations": correlations,
            "grasp_lift_geometry": grasp_lift_geom,
        },
        saved_dists,
    )


@torch.inference_mode()
def evaluate_retrieval_and_multiscale(
    Z: np.ndarray,
    kin: Dict[str, Any],
    pair_bench: Dict[str, Any],
    device: torch.device,
    *,
    save_top10: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Exact GPU Full-Gallery Behavioral Retrieval (Overall, Cross-Scene, Cross-Object, Cross-Task)
    + Multi-Scale k-NN Purity Curve + 8x8 Stage k-NN Confusion Matrix (Grasp vs Lift neighborhood check!).

    ZERO metadata in similarity, STRICTLY excludes same trajectory (`ep[g] == ep[q]`).
    """
    Z_unit = l2_normalize_np(Z)
    q_idx = pair_bench["retrieval_query_idx"]
    vis_low_ag = float(pair_bench["vis_thresholds"]["v0_ag_low"])
    N = len(Z_unit)
    Q = len(q_idx)

    # Move compact gallery tensors to GPU for lightning-fast exact all-pairs relevance & ranking!
    k_gpu = torch.from_numpy(Z_unit).to(device=device, dtype=torch.float16)
    phi_gpu = torch.from_numpy(kin["phi"]).to(device=device, dtype=torch.float32)
    phi_sq = phi_gpu.square().sum(dim=1)  # (N,)
    om_gpu = torch.from_numpy(kin["obj_motion_12d"]).to(device=device, dtype=torch.float32)
    ee_d_gpu = torch.from_numpy(kin["ee_delta_pos"]).to(device=device, dtype=torch.float32)
    ee_n_gpu = ee_d_gpu.norm(dim=-1)
    ee_u_gpu = ee_d_gpu / ee_n_gpu.clamp_min(1e-6)[:, None]
    v0_ag_gpu = torch.from_numpy(kin["v0_agent_norm"]).to(device=device, dtype=torch.float16)

    ep_gpu = torch.from_numpy(kin["ep_ids"].astype(np.int64)).to(device)
    sc_gpu = torch.from_numpy(kin["scene_ids"].astype(np.int64)).to(device)
    ob_gpu = torch.from_numpy(kin["obj_cat_ids"].astype(np.int64)).to(device)
    tk_gpu = torch.from_numpy(kin["task_ids"].astype(np.int64)).to(device)
    st_gpu = torch.from_numpy(kin["manip_stage"].astype(np.int64)).to(device)
    gp_gpu = torch.from_numpy(kin["grip_phase"].astype(np.int64)).to(device)
    ct_gpu = torch.from_numpy(kin["contact_state"].astype(np.int64)).to(device)

    modes = ("overall", "cross_scene", "cross_object", "cross_task")
    per_q = {
        m: {
            "valid": np.zeros(Q, dtype=bool),
            "r1": np.zeros(Q, dtype=np.float32),
            "r5": np.zeros(Q, dtype=np.float32),
            "r10": np.zeros(Q, dtype=np.float32),
            "p5": np.zeros(Q, dtype=np.float32),
            "p10": np.zeros(Q, dtype=np.float32),
            "ap": np.zeros(Q, dtype=np.float32),
            "top1_dact": np.zeros(Q, dtype=np.float32),
            "top5_dact": np.zeros(Q, dtype=np.float32),
            "top1_dobj": np.zeros(Q, dtype=np.float32),
            "top1_stage_ok": np.zeros(Q, dtype=np.float32),
            "top1_contact_ok": np.zeros(Q, dtype=np.float32),
            "top1_v0_ag": np.zeros(Q, dtype=np.float32),
            "top1_idx": np.full(Q, -1, dtype=np.int32),
        }
        for m in modes
    }

    # Multi-scale k-NN behavioral purity (overall cross-episode)
    ks_scale = (1, 5, 10, 25, 50, 100, 250)
    max_k = max(ks_scale)
    scale_acc = {
        k: {"dact": [], "dobj": [], "stage_ok": [], "same_beh": [], "xscene_frac": [], "v0_ag": []}
        for k in ks_scale
    }
    # 8x8 Stage k-NN confusion matrices (rows = query stage, cols = retrieved neighbor stage)
    n_st = len(MANIP_STAGES)
    stage_knn_overall = {k: np.zeros((n_st, n_st), dtype=np.int64) for k in (1, 5, 10)}
    stage_knn_xscene = {k: np.zeros((n_st, n_st), dtype=np.int64) for k in (1, 5, 10)}

    top10_overall_idx = np.empty((Q, 10), dtype=np.int32)
    top10_overall_sim = np.empty((Q, 10), dtype=np.float32)
    top10_xscene_idx = np.empty((Q, 10), dtype=np.int32)
    top10_xscene_sim = np.empty((Q, 10), dtype=np.float32)
    top1_overall_xscene_rate = np.zeros(Q, dtype=np.float32)
    top1_overall_xscene_samebeh = np.zeros(Q, dtype=np.float32)

    # Pre-split object motion components on GPU for exact D_obj computation
    om_od = om_gpu[:, 0:3]
    om_rd = om_gpu[:, 3:6]
    om_oz = om_gpu[:, 9]
    om_gw = om_gpu[:, 11]

    bs = 128
    for s in range(0, Q, bs):
        e = min(s + bs, Q)
        qb = torch.from_numpy(q_idx[s:e]).to(device)
        B = e - s

        # Exact latent cosine similarities (B, N)
        sims = (k_gpu[qb] @ k_gpu.T).float()
        same_ep = ep_gpu[qb, None] == ep_gpu[None, :]
        # Strict anti-leakage: zero same-episode (implies zero overlapping/nearby temporal windows!)
        assert int(same_ep.sum().item()) >= B
        diff_ep = ~same_ep

        # Visual scene similarity (strictly for Cross-Scene gallery definition & logging!)
        vag = (v0_ag_gpu[qb] @ v0_ag_gpu.T).float()

        # Exact physical behavioral distances (B, N)
        q_phi = phi_gpu[qb]
        d_act = (phi_sq[qb, None] + phi_sq[None, :] - 2.0 * (q_phi @ phi_gpu.T)).clamp_min(0.0).sqrt()

        # Object-centric 3D distance D_obj
        d_od = torch.cdist(om_od[qb], om_od, p=2) / 0.05
        d_rd = torch.cdist(om_rd[qb], om_rd, p=2) / 0.05
        d_oz = (om_oz[qb, None] - om_oz[None, :]).abs() / 0.05
        d_gw = (om_gw[qb, None] - om_gw[None, :]).abs() / 0.02
        d_obj = 0.45 * d_od + 0.30 * d_rd + 0.15 * d_oz + 0.10 * d_gw

        dir_c = ee_u_gpu[qb] @ ee_u_gpu.T
        both_m = (ee_n_gpu[qb, None] > 0.020) & (ee_n_gpu[None, :] > 0.020)

        same_st = st_gpu[qb, None] == st_gpu[None, :]
        same_gp = gp_gpu[qb, None] == gp_gpu[None, :]
        same_ct = ct_gpu[qb, None] == ct_gpu[None, :]

        rel_beh = (
            diff_ep
            & same_st
            & same_gp
            & same_ct
            & (d_act <= 0.48)
            & (d_obj <= 0.85)
            & ((~both_m) | (dir_c >= 0.60))
        )

        # Gallery subset masks (all strictly subset of diff_ep!)
        m_xscene = diff_ep & (sc_gpu[qb, None] != sc_gpu[None, :]) & (vag <= vis_low_ag)
        m_xobj = diff_ep & (ob_gpu[qb, None] != ob_gpu[None, :]) & (ob_gpu[qb, None] >= 0) & (ob_gpu[None, :] >= 0)
        m_xtask = diff_ep & (tk_gpu[qb, None] != tk_gpu[None, :])

        mode_masks = {
            "overall": diff_ep,
            "cross_scene": m_xscene,
            "cross_object": m_xobj,
            "cross_task": m_xtask,
        }

        # Multi-scale k-NN purity on overall cross-episode retrieval
        sims_ov = sims.masked_fill(~diff_ep, -1e9)
        top_vals_max, top_idx_max = torch.topk(sims_ov, k=max_k, dim=1)  # (B, max_k)
        row_ar = torch.arange(B, device=device)[:, None]
        da_k = d_act[row_ar, top_idx_max]
        do_k = d_obj[row_ar, top_idx_max]
        st_ok_k = same_st[row_ar, top_idx_max].float()
        sb_k = rel_beh[row_ar, top_idx_max].float()
        xs_k = m_xscene[row_ar, top_idx_max].float()
        va_k = vag[row_ar, top_idx_max]

        for k in ks_scale:
            scale_acc[k]["dact"].append(da_k[:, :k].mean(dim=1).cpu().numpy())
            scale_acc[k]["dobj"].append(do_k[:, :k].mean(dim=1).cpu().numpy())
            scale_acc[k]["stage_ok"].append(st_ok_k[:, :k].mean(dim=1).cpu().numpy())
            scale_acc[k]["same_beh"].append(sb_k[:, :k].mean(dim=1).cpu().numpy())
            scale_acc[k]["xscene_frac"].append(xs_k[:, :k].mean(dim=1).cpu().numpy())
            scale_acc[k]["v0_ag"].append(va_k[:, :k].mean(dim=1).cpu().numpy())

        top10_overall_idx[s:e] = top_idx_max[:, :10].cpu().numpy().astype(np.int32)
        top10_overall_sim[s:e] = top_vals_max[:, :10].cpu().numpy().astype(np.float32)
        top1_overall_xscene_rate[s:e] = xs_k[:, 0].cpu().numpy()
        top1_overall_xscene_samebeh[s:e] = (xs_k[:, 0] * sb_k[:, 0]).cpu().numpy()

        # Accumulate overall 8x8 Stage k-NN confusion matrices
        q_st_np = st_gpu[qb].cpu().numpy()
        nbr_st_ov = st_gpu[top_idx_max[:, :10]].cpu().numpy()  # (B, 10)
        for k in (1, 5, 10):
            for bi in range(B):
                qs = int(q_st_np[bi])
                for ni in range(k):
                    stage_knn_overall[k][qs, int(nbr_st_ov[bi, ni])] += 1

        # Exact Recall@1/5/10, Precision@5/10, and exact full-gallery mAP for all 4 retrieval modes
        for mname, gmask in mode_masks.items():
            sm = sims.masked_fill(~gmask, -1e9)
            rel_m = rel_beh & gmask
            n_rel = rel_m.sum(dim=1)  # (B,)
            valid_b = (n_rel > 0) & (gmask.sum(dim=1) >= 10)

            # Top-10 metrics (fast exact topk)
            tv10, ti10 = torch.topk(sm, k=10, dim=1)
            if mname == "cross_scene":
                top10_xscene_idx[s:e] = ti10.cpu().numpy().astype(np.int32)
                top10_xscene_sim[s:e] = tv10.cpu().numpy().astype(np.float32)
                nbr_st_xs = st_gpu[ti10].cpu().numpy()
                for k in (1, 5, 10):
                    for bi in range(B):
                        if gmask[bi].sum().item() >= k:
                            qs = int(q_st_np[bi])
                            for ni in range(k):
                                stage_knn_xscene[k][qs, int(nbr_st_xs[bi, ni])] += 1

            rel10 = rel_m[row_ar, ti10]  # (B, 10)
            hit1 = rel10[:, 0].float()
            hit5 = rel10[:, :5].any(dim=1).float()
            hit10 = rel10.any(dim=1).float()
            p5 = rel10[:, :5].float().mean(dim=1)
            p10 = rel10.float().mean(dim=1)

            # Exact AP over the FULL gallery (sort descending on GPU, exact cumulative precision!)
            order = torch.argsort(sm, dim=1, descending=True)
            rel_sorted = rel_m.gather(1, order).float()  # (B, N)
            cum_rel = torch.cumsum(rel_sorted, dim=1)
            ranks = torch.arange(1, N + 1, device=device, dtype=torch.float32)[None, :]
            prec_at_r = cum_rel / ranks
            ap = (prec_at_r * rel_sorted).sum(dim=1) / n_rel.clamp_min(1).float()

            t1 = ti10[:, 0]
            pq = per_q[mname]
            pq["valid"][s:e] = valid_b.cpu().numpy()
            pq["r1"][s:e] = hit1.cpu().numpy()
            pq["r5"][s:e] = hit5.cpu().numpy()
            pq["r10"][s:e] = hit10.cpu().numpy()
            pq["p5"][s:e] = p5.cpu().numpy()
            pq["p10"][s:e] = p10.cpu().numpy()
            pq["ap"][s:e] = ap.cpu().numpy()
            pq["top1_dact"][s:e] = d_act[torch.arange(B, device=device), t1].cpu().numpy()
            pq["top5_dact"][s:e] = d_act[row_ar, ti10[:, :5]].mean(dim=1).cpu().numpy()
            pq["top1_dobj"][s:e] = d_obj[torch.arange(B, device=device), t1].cpu().numpy()
            pq["top1_stage_ok"][s:e] = same_st[torch.arange(B, device=device), t1].float().cpu().numpy()
            pq["top1_contact_ok"][s:e] = same_ct[torch.arange(B, device=device), t1].float().cpu().numpy()
            pq["top1_v0_ag"][s:e] = vag[torch.arange(B, device=device), t1].cpu().numpy()
            pq["top1_idx"][s:e] = t1.cpu().numpy().astype(np.int32)

    # Aggregate summaries
    ret_summary: Dict[str, Any] = {}
    saved_q: Dict[str, np.ndarray] = {}
    for mname in modes:
        pq = per_q[mname]
        v = pq["valid"]
        cnt_t1 = np.bincount(pq["top1_idx"][pq["top1_idx"] >= 0], minlength=N)
        ret_summary[mname] = {
            "num_valid_queries": int(v.sum()),
            "num_total_queries": int(Q),
            "recall_at_1_pct": round(100.0 * float(pq["r1"][v].mean()), 3) if v.any() else float("nan"),
            "recall_at_5_pct": round(100.0 * float(pq["r5"][v].mean()), 3) if v.any() else float("nan"),
            "recall_at_10_pct": round(100.0 * float(pq["r10"][v].mean()), 3) if v.any() else float("nan"),
            "precision_at_5_pct": round(100.0 * float(pq["p5"][v].mean()), 3) if v.any() else float("nan"),
            "precision_at_10_pct": round(100.0 * float(pq["p10"][v].mean()), 3) if v.any() else float("nan"),
            "mAP_pct": round(100.0 * float(pq["ap"][v].mean()), 3) if v.any() else float("nan"),
            "top1_dact_allq": round(float(pq["top1_dact"].mean()), 5),
            "top5_dact_allq": round(float(pq["top5_dact"].mean()), 5),
            "top1_dobj_allq": round(float(pq["top1_dobj"].mean()), 5),
            "top1_stage_acc_pct": round(100.0 * float(pq["top1_stage_ok"].mean()), 3),
            "top1_contact_acc_pct": round(100.0 * float(pq["top1_contact_ok"].mean()), 3),
            "top1_v0_ag_cos": round(float(pq["top1_v0_ag"].mean()), 5),
            "hub_gini_top1": round(float(_gini(cnt_t1)), 5),
            "max_indegree_top1": int(cnt_t1.max()),
        }
        saved_q[f"ret_{mname}_valid"] = v
        saved_q[f"ret_{mname}_r1"] = pq["r1"]
        saved_q[f"ret_{mname}_r5"] = pq["r5"]
        saved_q[f"ret_{mname}_r10"] = pq["r10"]
        saved_q[f"ret_{mname}_ap"] = pq["ap"]
        saved_q[f"ret_{mname}_top1_dact"] = pq["top1_dact"]
        saved_q[f"ret_{mname}_top1_v0_ag"] = pq["top1_v0_ag"]

    ret_summary["unfiltered_top1_xscene_frac_pct"] = round(100.0 * float(top1_overall_xscene_rate.mean()), 3)
    ret_summary["unfiltered_top1_xscene_samebeh_pct"] = round(100.0 * float(top1_overall_xscene_samebeh.mean()), 3)

    multiscale_summary = {}
    for k in ks_scale:
        multiscale_summary[f"k{k}"] = {
            "dact": round(float(np.concatenate(scale_acc[k]["dact"]).mean()), 5),
            "dobj": round(float(np.concatenate(scale_acc[k]["dobj"]).mean()), 5),
            "stage_acc_pct": round(100.0 * float(np.concatenate(scale_acc[k]["stage_ok"]).mean()), 3),
            "same_beh_pct": round(100.0 * float(np.concatenate(scale_acc[k]["same_beh"]).mean()), 3),
            "xscene_frac_pct": round(100.0 * float(np.concatenate(scale_acc[k]["xscene_frac"]).mean()), 3),
            "v0_ag_cos": round(float(np.concatenate(scale_acc[k]["v0_ag"]).mean()), 5),
        }

    # Normalize stage k-NN confusion matrices into row percentages + explicit Grasp/Lift contamination rates
    def _norm_cm(cm: np.ndarray) -> Tuple[List[List[float]], Dict[str, float]]:
        row_s = cm.sum(axis=1, keepdims=True)
        pct = np.where(row_s > 0, 100.0 * cm / np.maximum(row_s, 1), 0.0)
        stats = {
            "grasp_to_grasp_pct": round(float(pct[1, 1]), 3),
            "grasp_to_lift_pct": round(float(pct[1, 2]), 3),
            "lift_to_lift_pct": round(float(pct[2, 2]), 3),
            "lift_to_grasp_pct": round(float(pct[2, 1]), 3),
            "lift_to_transport_pct": round(float(pct[2, 3]), 3),
            "place_to_place_pct": round(float(pct[4, 4]), 3),
            "place_to_lift_pct": round(float(pct[4, 2]), 3),
            "release_to_release_pct": round(float(pct[5, 5]), 3),
            "grasp_lift_sym_confusion_pct": round(0.5 * float(pct[1, 2] + pct[2, 1]), 3),
        }
        return [[round(float(x), 2) for x in row] for row in pct.tolist()], stats

    stage_knn_out: Dict[str, Any] = {"overall": {}, "cross_scene": {}}
    for k in (1, 5, 10):
        cm_ov, st_ov = _norm_cm(stage_knn_overall[k])
        cm_xs, st_xs = _norm_cm(stage_knn_xscene[k])
        stage_knn_out["overall"][f"k{k}"] = {"confusion_pct": cm_ov, "grasp_lift_rates": st_ov}
        stage_knn_out["cross_scene"][f"k{k}"] = {"confusion_pct": cm_xs, "grasp_lift_rates": st_xs}

    if save_top10:
        saved_q["top10_overall_idx"] = top10_overall_idx
        saved_q["top10_overall_sim"] = top10_overall_sim
        saved_q["top10_xscene_idx"] = top10_xscene_idx
        saved_q["top10_xscene_sim"] = top10_xscene_sim

    return (
        {
            "retrieval": ret_summary,
            "multiscale_knn": multiscale_summary,
            "stage_knn_confusion": stage_knn_out,
        },
        saved_q,
    )


def evaluate_linear_probes(
    Z: np.ndarray,
    kin: Dict[str, Any],
    device: torch.device,
    *,
    Z_s5: Optional[np.ndarray] = None,
    A10_s5: Optional[np.ndarray] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Independent Frozen-Encoder Linear Probes (Action R², 3D Object Motion R², Gripper Phase,
    Grasp/Lift/Place Stage, Binary Grasp-vs-Lift, Contact State)."""
    tr = kin["probe_is_train"]
    te = ~tr
    Z_tr, Z_te = Z[tr], Z[te]

    def _r2(pred: np.ndarray, gt: np.ndarray) -> float:
        var = float(((gt - gt.mean(0, keepdims=True)) ** 2).mean())
        return float(1.0 - np.mean((pred - gt) ** 2) / max(var, 1e-12))

    # 1. Action Linear Probe R² (episode-disjoint 60/40 split + S5->Val when available)
    A10 = kin["a10"].reshape(len(Z), -1)
    p_act, _ = _ridge_fit_predict(Z_tr, A10[tr], Z_te, device=device)
    p16 = p_act.reshape(-1, 16, 10)
    g16 = A10[te].reshape(-1, 16, 10)
    action_probe = {
        "disjoint_split_r2_all": round(_r2(p_act, A10[te]), 5),
        "disjoint_split_r2_pos": round(_r2(p16[:, :, :3].reshape(-1, 48), g16[:, :, :3].reshape(-1, 48)), 5),
        "disjoint_split_r2_rot": round(_r2(p16[:, :, 3:9].reshape(-1, 96), g16[:, :, 3:9].reshape(-1, 96)), 5),
        "disjoint_split_r2_grip": round(_r2(p16[:, :, 9], g16[:, :, 9]), 5),
        "disjoint_split_mae10": round(float(np.mean(np.abs(p_act - A10[te]))), 5),
    }

    if Z_s5 is not None and A10_s5 is not None:
        p_s5, _ = _ridge_fit_predict(Z_s5, A10_s5, Z, device=device)
        p16s = p_s5.reshape(-1, 16, 10)
        g16s = A10.reshape(-1, 16, 10)
        action_probe["s5_to_val_r2_all"] = round(_r2(p_s5, A10), 5)
        action_probe["s5_to_val_r2_pos"] = round(_r2(p16s[:, :, :3].reshape(-1, 48), g16s[:, :, :3].reshape(-1, 48)), 5)
        action_probe["s5_to_val_r2_rot"] = round(_r2(p16s[:, :, 3:9].reshape(-1, 96), g16s[:, :, 3:9].reshape(-1, 96)), 5)
        action_probe["s5_to_val_r2_grip"] = round(_r2(p16s[:, :, 9], g16s[:, :, 9]), 5)
        action_probe["s5_to_val_mae10"] = round(float(np.mean(np.abs(p_s5 - A10))), 5)

    # 2. Object-Centric 3D Motion Linear Probe R²
    OM = kin["obj_motion_12d"]
    p_om, _ = _ridge_fit_predict(Z_tr, OM[tr], Z_te, device=device)
    obj_motion_probe = {
        "r2_all_12d": round(_r2(p_om, OM[te]), 5),
        "r2_obj_delta_3d": round(_r2(p_om[:, 0:3], OM[te, 0:3]), 5),
        "r2_ee_rel_obj_delta_3d": round(_r2(p_om[:, 3:6], OM[te, 3:6]), 5),
        "r2_ee_delta_3d": round(_r2(p_om[:, 6:9], OM[te, 6:9]), 5),
        "r2_obj_z_above_init": round(_r2(p_om[:, 9:10], OM[te, 9:10]), 5),
    }

    # 3. 5-Class Gripper Phase Linear Classifier
    gp = kin["grip_phase"]
    gp_pred = fit_gpu_linear_classifier(Z_tr, gp[tr], Z_te, 5, device, steps=500, lr=0.05, wd=1e-3, seed=seed + 10)
    gripper_probe = {
        "acc_pct": round(100.0 * float((gp_pred == gp[te]).mean()), 3),
        "macro_f1_pct": round(100.0 * compute_macro_f1(gp[te], gp_pred, 5), 3),
        "grasp_f1_pct": round(100.0 * compute_f1_binary((gp[te] == 1).astype(np.int64), (gp_pred == 1).astype(np.int64)), 3),
        "release_f1_pct": round(100.0 * compute_f1_binary((gp[te] == 3).astype(np.int64), (gp_pred == 3).astype(np.int64)), 3),
    }

    # 4. 8-Class Physical Manipulation Stage Linear Classifier (Grasp / Lift / Transport / Lower_Place / Release ...)
    st = kin["manip_stage"]
    n_st = len(MANIP_STAGES)
    st_pred = fit_gpu_linear_classifier(Z_tr, st[tr], Z_te, n_st, device, steps=500, lr=0.05, wd=1e-3, seed=seed + 20)
    per_stage_f1 = {}
    for sid, sname in enumerate(MANIP_STAGES):
        if int((st[te] == sid).sum()) > 0:
            per_stage_f1[sname] = round(
                100.0 * compute_f1_binary((st[te] == sid).astype(np.int64), (st_pred == sid).astype(np.int64)), 3
            )
    cm_st = np.zeros((n_st, n_st), dtype=np.int64)
    for yt, yp in zip(st[te].tolist(), st_pred.tolist()):
        cm_st[yt, yp] += 1
    cm_pct = np.where(cm_st.sum(1, keepdims=True) > 0, 100.0 * cm_st / np.maximum(cm_st.sum(1, keepdims=True), 1), 0.0)
    stage_probe = {
        "acc_pct": round(100.0 * float((st_pred == st[te]).mean()), 3),
        "macro_f1_pct": round(100.0 * compute_macro_f1(st[te], st_pred, n_st), 3),
        "per_stage_f1_pct": per_stage_f1,
        "grasp_to_lift_err_pct": round(float(cm_pct[1, 2]), 3),
        "lift_to_grasp_err_pct": round(float(cm_pct[2, 1]), 3),
        "confusion_pct": [[round(float(x), 2) for x in row] for row in cm_pct.tolist()],
    }

    # 5. Dedicated Binary Grasp (1) vs Lift (2) Linear Probe (exact logit ROC-AUC + F1 + Acc!)
    gl_tr = tr & ((st == 1) | (st == 2))
    gl_te = te & ((st == 1) | (st == 2))
    grasp_vs_lift_probe: Dict[str, Any] = {"n_train": int(gl_tr.sum()), "n_test": int(gl_te.sum())}
    if gl_tr.sum() >= 20 and gl_te.sum() >= 20 and (st[gl_te] == 1).any() and (st[gl_te] == 2).any():
        torch.manual_seed(seed + 30)
        xtr = torch.from_numpy(Z[gl_tr].astype(np.float32)).to(device)
        xte = torch.from_numpy(Z[gl_te].astype(np.float32)).to(device)
        ytr = torch.from_numpy((st[gl_tr] == 2).astype(np.int64)).to(device)  # 1 = Lift, 0 = Grasp
        yte = (st[gl_te] == 2).astype(np.int64)
        mu = xtr.mean(0, keepdim=True)
        sd = xtr.std(0, keepdim=True).clamp_min(1e-5)
        xtr = (xtr - mu) / sd
        xte = (xte - mu) / sd
        cnt = torch.bincount(ytr, minlength=2).float().clamp_min(1.0)
        cw = (cnt.sum() / (2.0 * cnt)).sqrt()
        clf = nn.Linear(xtr.shape[1], 2).to(device)
        opt = torch.optim.AdamW(clf.parameters(), lr=0.05, weight_decay=1e-3)
        for _ in range(400):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(clf(xtr), ytr, weight=cw).backward()
            opt.step()
        with torch.inference_mode():
            logits = clf(xte)
            probs_lift = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            pred = logits.argmax(dim=-1).cpu().numpy()
        grasp_vs_lift_probe.update(
            {
                "acc_pct": round(100.0 * float((pred == yte).mean()), 3),
                "macro_f1_pct": round(100.0 * compute_macro_f1(yte, pred, 2), 3),
                "roc_auc": round(fast_roc_auc(yte, probs_lift), 5),
            }
        )

    # 6. 7-Class Physical Contact State Linear Classifier
    ct = kin["contact_state"]
    ct_pred = fit_gpu_linear_classifier(Z_tr, ct[tr], Z_te, 7, device, steps=500, lr=0.05, wd=1e-3, seed=seed + 40)
    he_mask = (ct[te] == 3) | (ct[te] == 4)
    hold_vs_push = float((ct_pred[he_mask] == ct[te][he_mask]).mean()) if he_mask.any() else float("nan")
    contact_probe = {
        "acc_pct": round(100.0 * float((ct_pred == ct[te]).mean()), 3),
        "macro_f1_pct": round(100.0 * compute_macro_f1(ct[te], ct_pred, 7), 3),
        "hold_vs_empty_push_acc_pct": round(100.0 * hold_vs_push, 3) if not math.isnan(hold_vs_push) else float("nan"),
    }

    return {
        "action_probe": action_probe,
        "obj_motion_probe": obj_motion_probe,
        "gripper_phase_probe": gripper_probe,
        "manip_stage_probe": stage_probe,
        "grasp_vs_lift_binary_probe": grasp_vs_lift_probe,
        "contact_state_probe": contact_probe,
    }


def evaluate_one_benchmark_repr(
    bench_name: str,
    model_key: str,
    seed: int,
    repr_name: str,
    Z: np.ndarray,
    kin: Dict[str, Any],
    pair_bench: Dict[str, Any],
    device: torch.device,
    *,
    b_tokens_fp16: Optional[torch.Tensor] = None,
    Z_s5: Optional[np.ndarray] = None,
    A10_s5: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    spec = compute_spectral_and_collapse_stats(Z, device, b_tokens_fp16=b_tokens_fp16, repr_name=repr_name)
    geom, saved_dists = compute_geometry_and_controls(Z, kin, pair_bench, device)
    ret, saved_q = evaluate_retrieval_and_multiscale(
        Z, kin, pair_bench, device, save_top10=(repr_name == "z_op" or model_key == "clip_v0")
    )
    probes = evaluate_linear_probes(Z, kin, device, Z_s5=Z_s5, A10_s5=A10_s5, seed=seed)

    # Save raw arrays for paired statistical tests & qualitative case extraction
    arr_path = E32_METRICS_DIR / f"arrays_{bench_name}_{model_key}_seed_{seed}_{repr_name}.npz"
    np.savez_compressed(arr_path, **saved_dists, **saved_q)

    dt = time.monotonic() - t0
    print(
        f"  [{bench_name}] {model_key:8s} s={seed:3d} {repr_name:7s} | "
        f"erank={spec['effective_rank']:6.1f} | "
        f"xsc/same={geom['ratios_and_aurocs']['ratio_xscene_vs_samescene_raw']:.3f} "
        f"AUC_bv={geom['ratios_and_aurocs']['auroc_beh_over_vis_2x2_raw']:.4f} | "
        f"R@1={ret['retrieval']['overall']['recall_at_1_pct']:5.1f}% "
        f"xscR@1={ret['retrieval']['cross_scene']['recall_at_1_pct']:5.1f}% "
        f"mAP={ret['retrieval']['cross_scene']['mAP_pct']:5.1f}% | "
        f"ActR2={probes['action_probe']['disjoint_split_r2_all']:.4f} "
        f"StgF1={probes['manip_stage_probe']['macro_f1_pct']:5.1f}% "
        f"GL_AUC={probes['grasp_vs_lift_binary_probe'].get('roc_auc', float('nan')):.4f} ({dt:.1f}s)",
        flush=True,
    )
    return {
        "benchmark": bench_name,
        "model": model_key,
        "seed": int(seed),
        "repr": repr_name,
        "spectral_collapse": spec,
        "geometry_controls": geom,
        "retrieval_multiscale": ret,
        "linear_probes": probes,
        "elapsed_sec": round(dt, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--include-clip-ref", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Diagnostics] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    # Load offline kinematics & fixed pair benchmarks
    val_kin = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
    val_pairs = torch.load(E32_PAIRS_DIR / "val_v100_pairs.pt", map_location="cpu", weights_only=False)
    lu_kin = torch.load(E32_CACHE_DIR / "libero_unseen_kinematics.pt", map_location="cpu", weights_only=False)
    lu_pairs = torch.load(E32_PAIRS_DIR / "libero_unseen_pairs.pt", map_location="cpu", weights_only=False)

    # Load S5 actions for S5->Val action probe (consistent with E29)
    ctx = load_shared_segment_context()
    _, a10_all, _, _ = load_action_stats_and_all_actions(ctx)
    A10_s5 = a10_all[ctx["s5_global_seg_idx"]].reshape(len(ctx["s5_global_seg_idx"]), -1).astype(np.float32)

    if args.include_clip_ref:
        ref_out = E32_METRICS_DIR / "metrics_clip_v0_ref.json"
        if args.force or (not ref_out.is_file()):
            print("\n=== Evaluating Unlearned Visual Reference: clip_v0 (v0_both 1536D) ===", flush=True)
            res_ref = {
                "val_v100": evaluate_one_benchmark_repr(
                    "val_v100", "clip_v0", 0, "v0_both", val_kin["v0_both_norm"], val_kin, val_pairs, device
                ),
                "libero_unseen": evaluate_one_benchmark_repr(
                    "libero_unseen", "clip_v0", 0, "v0_both", lu_kin["v0_both_norm"], lu_kin, lu_pairs, device
                ),
            }
            atomic_write_json(res_ref, ref_out)

    for model_key in args.models:
        for seed in args.seeds:
            out_json = E32_METRICS_DIR / f"metrics_{model_key}_seed_{seed}.json"
            if (not args.force) and out_json.is_file():
                print(f"[Diagnostics] Skip existing {out_json.name}", flush=True)
                continue

            print(f"\n=== Evaluating {model_key} (seed={seed}) ===", flush=True)
            emb = torch.load(E32_EMB_DIR / f"{model_key}_seed_{seed}.pt", map_location="cpu", weights_only=False)
            b_val = emb["val_v100_b_fp16"]
            b_s5 = emb["s5_train_b_fp16"]
            b_lu = emb["libero_unseen_b_fp16"]

            out_payload: Dict[str, Any] = {
                "model": model_key,
                "seed": int(seed),
                "ckpt_path": emb["ckpt_path"],
                "val_v100": {},
                "libero_unseen": {},
            }
            for rname in REPRS:
                Z_val = extract_repr_array(b_val, rname)
                Z_s5 = extract_repr_array(b_s5, rname)
                Z_lu = extract_repr_array(b_lu, rname)

                out_payload["val_v100"][rname] = evaluate_one_benchmark_repr(
                    "val_v100", model_key, seed, rname, Z_val, val_kin, val_pairs, device,
                    b_tokens_fp16=b_val, Z_s5=Z_s5, A10_s5=A10_s5,
                )
                out_payload["libero_unseen"][rname] = evaluate_one_benchmark_repr(
                    "libero_unseen", model_key, seed, rname, Z_lu, lu_kin, lu_pairs, device,
                    b_tokens_fp16=b_lu,
                )

            atomic_write_json(out_payload, out_json)
            print(f"[Diagnostics] Saved {out_json.name}", flush=True)


if __name__ == "__main__":
    main()
