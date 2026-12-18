#!/usr/bin/env python3
"""D6.2 Phase 0.2 & 0.3: Fine-Grained Physical Compatibility Correlations of Real S5 Training Pairs.

Strictly zero-training offline diagnosis reusing D6.1 + D6.2 augmented physical GT:
  - Evaluates all fine-grained physical attributes:
      1. Relative release XY/Z (`ep_rel_dx_cm`, `ep_rel_dy_cm`, `ep_rel_dxy_cm`, `ep_rel_dz_cm`)
      2. Descent velocity & carry clearance (`ep_pre_rel_vz_cms`, `ep_carry_peak_dz_cm`)
      3. Deceleration process (`ep_pre_rel_decel_cms`, `ep_speed_at_rel_cms`)
      4. Grasp & release timing (`ep_t_grasp_s`, `ep_t_rel_abs_s`, `ep_t_rel_after_grasp_s`,
         `ep_t_grasp_frac`, `ep_t_release_frac`, `ep_contact_before_rel_s`)
      5. Target-relative motion trajectories (`ep_xy_approach_dx/dy_cm`, 16-pt `traj_carry_rel_cm`,
         layout-invariant `traj_carry_shape_cm`, 8-pt `traj_pre_rel_cm`, `traj_pre_rel_vz_cms`,
         `traj_approach_ee_src_cm`)
  - Statistical rigor against finite-sample demeaning biases:
      * Naive S5 demeaning (`n_T in {2,3}`) induces `-1/(n_T-1) ~ -0.83` negative correlation bias!
      * Shared Val demeaning (`n_val=5`) induces `+1/(n_val+1) ~ +0.17` positive shared-error bias!
      * We therefore use TWO exact zero-bias within-task estimators:
          (i) Disjoint-Split-Mean demeaning: subtract `mu_val_A` (val eps 0,1) from `y_q` and
              disjoint `mu_val_B` (val eps 2,3,4) from `y_d` (zero shared estimation error: E[r_rand]=0),
              plus unbiased variance-debiased Pearson `r_unbiased` and Spearman `rho_unbiased`;
          (ii) Exact ANOVA pairwise U-statistic using unbiased pooled within-task variance `sigma_W^2`
               (completely invariant to task-mean estimation!):
                 `r_wt_exact = 1 - E[(y_q - y_d)^2] / (2 * sigma_W^2)`   (E[r_wt_exact | rand] = 0.000)
                 `R2_tr_wt   = 1 - E[(y_q - y_d)^2] / sigma_W^2`         (E[R2_tr_wt | rand] = -1.000)
      * Both naive biases are also logged explicitly for audit transparency.
  - Reports Global, Unbiased Within-Task Residual, and Layout-Controlled Conditional correlations,
    broken down by All / BiB / Non-BiB and all 5 operation stages (`approach`, `grasp`, `carry`,
    `release`, `retreat`).
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.linear_model import RidgeCV

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d2 import COMBO_CLIP_CACHE_DIR, TEMPORAL_STRIDE_S4
from exp_d.d6_2 import D62_GT_DIR, D62_PHASE0_DIR, MACRO_STAGE_NAMES, ensure_dirs

SCALAR_ATTRS: List[Tuple[str, str]] = [
    ("ep_rel_dx_cm", "rel_xy"),
    ("ep_rel_dy_cm", "rel_xy"),
    ("ep_rel_dxy_cm", "rel_xy"),
    ("ep_rel_dz_cm", "rel_z"),
    ("ep_pre_rel_vz_cms", "descent"),
    ("ep_carry_peak_dz_cm", "descent"),
    ("ep_pre_rel_decel_cms", "decel"),
    ("ep_speed_at_rel_cms", "decel"),
    ("ep_t_grasp_s", "timing"),
    ("ep_t_rel_abs_s", "timing"),
    ("ep_t_rel_after_grasp_s", "timing"),
    ("ep_t_grasp_frac", "timing"),
    ("ep_t_release_frac", "timing"),
    ("ep_contact_before_rel_s", "timing"),
    ("ep_xy_approach_dx_cm", "traj"),
    ("ep_xy_approach_dy_cm", "traj"),
]

CORE8_ATTRS: List[str] = [
    "ep_rel_dx_cm",
    "ep_rel_dy_cm",
    "ep_rel_dxy_cm",
    "ep_rel_dz_cm",
    "ep_pre_rel_vz_cms",
    "ep_pre_rel_decel_cms",
    "ep_speed_at_rel_cms",
    "ep_t_rel_after_grasp_s",
]

TRAJ_ATTRS: List[str] = [
    "traj_carry_rel_cm",
    "traj_carry_shape_cm",
    "traj_pre_rel_cm",
    "traj_pre_rel_shape_cm",
    "traj_pre_rel_vz_cms",
    "traj_approach_ee_src_cm",
]

STAGE_CHUNK_ATTRS: List[str] = [
    "obj_goal_dx_cm",
    "obj_goal_dy_cm",
    "obj_goal_dxy_cm",
    "obj_goal_dz_cm",
    "descent_vz_cms",
    "speed_ee_cms",
    "pre_contact_decel_cms",
    "grip_open_rate_mms",
    "time_to_release_s",
]


def _layout_vec(ep: Dict[str, Any]) -> np.ndarray:
    """12D initial scene layout descriptor (cm): p_src_0, p_goal_0, init_rel_xyz, init_ee_src_xyz."""
    return np.concatenate(
        [
            np.asarray(ep["p_src_0_cm"], dtype=np.float64),
            np.asarray(ep["p_goal_0_cm"], dtype=np.float64),
            np.asarray(ep["init_rel_xyz_cm"], dtype=np.float64),
            np.asarray(ep["init_ee_src_xyz_cm"], dtype=np.float64),
        ]
    )


def _weighted_pearson(x: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3:
        return float("nan")
    if w is None:
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return 0.0
        return float(pearsonr(x, y)[0])
    w = np.asarray(w, dtype=np.float64)
    w = w / np.sum(w)
    mx = float(np.sum(w * x))
    my = float(np.sum(w * y))
    dx = x - mx
    dy = y - my
    vx = float(np.sum(w * dx * dx))
    vy = float(np.sum(w * dy * dy))
    if vx < 1e-12 or vy < 1e-12:
        return 0.0
    return float(np.sum(w * dx * dy) / np.sqrt(vx * vy))


def _weighted_spearman(x: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3:
        return float("nan")
    if w is None:
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return 0.0
        return float(spearmanr(x, y)[0])
    return _weighted_pearson(rankdata(x), rankdata(y), w)


def compute_pair_scalar_metrics(
    yq: np.ndarray,
    yd: np.ndarray,
    w: Optional[np.ndarray] = None,
    *,
    raw_yq: Optional[np.ndarray] = None,
    raw_yd: Optional[np.ndarray] = None,
    sigma_w2: Optional[float] = None,
) -> Dict[str, float]:
    yq = np.asarray(yq, dtype=np.float64)
    yd = np.asarray(yd, dtype=np.float64)
    n = len(yq)
    if n < 3:
        return {
            "n": n,
            "pearson_r": float("nan"),
            "spearman_rho": float("nan"),
            "mae": float("nan"),
            "r2_transfer": float("nan"),
            "r2_linear": float("nan"),
        }
    wn = np.ones(n, dtype=np.float64) / n if w is None else (np.asarray(w, dtype=np.float64) / np.sum(w))
    r = _weighted_pearson(yq, yd, wn)
    rho = _weighted_spearman(yq, yd, wn)

    # For MAE and MSE, use exact raw pair differences if provided (invariant to task-mean estimation noise!)
    dq = np.asarray(raw_yq, dtype=np.float64) if raw_yq is not None else yq
    dd = np.asarray(raw_yd, dtype=np.float64) if raw_yd is not None else yd
    diff = dq - dd
    mae = float(np.sum(wn * np.abs(diff)))
    mse = float(np.sum(wn * diff * diff))

    if sigma_w2 is not None and sigma_w2 > 1e-12:
        r2_transfer = 1.0 - mse / sigma_w2
        r_exact = 1.0 - mse / (2.0 * sigma_w2)
    else:
        mu_q = float(np.sum(wn * dq))
        var_q = float(np.sum(wn * (dq - mu_q) ** 2))
        r2_transfer = 1.0 - mse / max(var_q, 1e-12)
        r_exact = None

    out = {
        "n": int(n),
        "pearson_r": round(r, 4),
        "spearman_rho": round(rho, 4),
        "mae": round(mae, 4),
        "r2_transfer": round(r2_transfer, 4),
        "r2_linear": round(float(r * r) if np.isfinite(r) else float("nan"), 4),
    }
    if r_exact is not None:
        out["r_wt_exact"] = round(float(r_exact), 4)
    return out


def compute_pair_traj_metrics(
    tq: np.ndarray,
    td: np.ndarray,
    w: Optional[np.ndarray] = None,
    *,
    raw_tq: Optional[np.ndarray] = None,
    raw_td: Optional[np.ndarray] = None,
    sigma_w2_tot: Optional[float] = None,
) -> Dict[str, float]:
    tq = np.asarray(tq, dtype=np.float64)
    td = np.asarray(td, dtype=np.float64)
    n = tq.shape[0]
    if n < 3:
        return {"n": n, "pearson_r": float("nan"), "spearman_rho": float("nan"), "mae": float("nan"), "r2_transfer": float("nan")}
    wn = np.ones(n, dtype=np.float64) / n if w is None else (np.asarray(w, dtype=np.float64) / np.sum(w))
    fq = tq.reshape(n, -1)
    fd = td.reshape(n, -1)
    K = fq.shape[1]

    rs, rhos = [], []
    for j in range(K):
        if np.std(fq[:, j]) > 1e-9 and np.std(fd[:, j]) > 1e-9:
            rs.append(_weighted_pearson(fq[:, j], fd[:, j], wn))
            rhos.append(_weighted_spearman(fq[:, j], fd[:, j], wn))

    rq = np.asarray(raw_tq, dtype=np.float64) if raw_tq is not None else tq
    rd = np.asarray(raw_td, dtype=np.float64) if raw_td is not None else td
    frq = rq.reshape(n, -1)
    frd = rd.reshape(n, -1)
    diff = frq - frd
    if rq.ndim == 3 and rq.shape[2] == 3:
        pt_err = np.linalg.norm(rq - rd, axis=-1).mean(axis=-1)
        mae = float(np.sum(wn * pt_err))
    else:
        mae = float(np.sum(wn * np.abs(diff).mean(axis=-1)))

    mse_tot = float(np.sum(wn[:, None] * (diff ** 2)))
    if sigma_w2_tot is not None and sigma_w2_tot > 1e-12:
        r2_transfer = 1.0 - mse_tot / sigma_w2_tot
        r_exact = 1.0 - mse_tot / (2.0 * sigma_w2_tot)
    else:
        mu_q = np.sum(wn[:, None] * frq, axis=0, keepdims=True)
        var_tot = float(np.sum(wn[:, None] * ((frq - mu_q) ** 2)))
        r2_transfer = 1.0 - mse_tot / max(var_tot, 1e-12)
        r_exact = None

    nq = np.linalg.norm(fq, axis=-1) + 1e-8
    nd = np.linalg.norm(fd, axis=-1) + 1e-8
    cos_mean = float(np.sum(wn * (np.sum(fq * fd, axis=-1) / (nq * nd))))

    out = {
        "n": int(n),
        "pearson_r": round(float(np.mean(rs)) if rs else 0.0, 4),
        "spearman_rho": round(float(np.mean(rhos)) if rhos else 0.0, 4),
        "mae": round(mae, 4),
        "r2_transfer": round(r2_transfer, 4),
        "traj_cos": round(cos_mean, 4),
    }
    if r_exact is not None:
        out["r_wt_exact"] = round(float(r_exact), 4)
    return out


def _unbiased_within_task_var(
    by_task: Dict[str, List[int]],
    val_fn,
    subset_filter=None,
) -> float:
    """Exact unbiased pooled within-task variance: sum_T sum_{i in T} (y_i - ybar_T)^2 / sum_T (n_T - 1)."""
    ss = 0.0
    dof = 0
    for _, gids in by_task.items():
        if subset_filter is not None:
            gids = [g for g in gids if subset_filter(g)]
        if len(gids) < 2:
            continue
        arr = np.stack([val_fn(g) for g in gids], axis=0).astype(np.float64)
        mu = arr.mean(axis=0, keepdims=True)
        ss += float(np.sum((arr - mu) ** 2))
        dof += len(gids) - 1
    return ss / max(dof, 1)


def _stage_summaries(gt_all: Dict[int, Dict[str, Any]]) -> Dict[int, Dict[int, Dict[str, float]]]:
    out: Dict[int, Dict[int, Dict[str, float]]] = {}
    for gid, ep in gt_all.items():
        by_s: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for ch in ep["chunks"]:
            by_s[int(ch["macro_stage"])].append(ch)
        ep_s: Dict[int, Dict[str, float]] = {}
        for s, chs in by_s.items():
            d: Dict[str, float] = {}
            for k in STAGE_CHUNK_ATTRS:
                d[k] = float(np.mean([c[k] for c in chs]))
            disp = np.mean([np.asarray(c["ee_disp_cm"], dtype=np.float64) for c in chs], axis=0)
            d["ee_disp_x_cm"] = float(disp[0])
            d["ee_disp_y_cm"] = float(disp[1])
            d["ee_disp_z_cm"] = float(disp[2])
            ep_s[s] = d
        out[gid] = ep_s
    return out


def _macro_mean(attr_dict: Dict[str, Dict[str, float]], keys: Sequence[str]) -> Dict[str, float]:
    out = {}
    for m in ("pearson_r", "spearman_rho", "r_wt_exact", "mae", "r2_transfer", "r2_linear"):
        vals = [attr_dict[k][m] for k in keys if k in attr_dict and m in attr_dict[k] and np.isfinite(attr_dict[k][m])]
        if vals:
            out[m] = round(float(np.mean(vals)), 4)
    return out


def main() -> None:
    ensure_dirs()
    t0 = time.monotonic()

    with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
        gt_all: Dict[int, Dict[str, Any]] = pickle.load(f)

    bm = load_benchmark_metadata_and_actions("combination")
    ep_base = int(bm["ep_id_base"])
    ep_lengths_20hz = bm["ep_lengths"]
    s5_split = json.loads((COMBO_CLIP_CACHE_DIR / "s5_split.json").read_text())

    # Exact unique ordered cross pairs in S5 with uniform per-query weight 1/u(q) & start weight n_starts(q)/u(q)
    s5_pairs: List[Tuple[int, int]] = []
    w_ep_unif: List[float] = []
    w_start_cross: List[float] = []
    s5_gids: List[int] = []

    for task, ep_list in sorted(s5_split["s5_by_task"].items()):
        ep_sorted = sorted(int(x) for x in ep_list)
        u = len(ep_sorted) - 1
        for q in ep_sorted:
            qg = ep_base + q
            s5_gids.append(qg)
            T20 = int(ep_lengths_20hz[q])
            n_st = len(np.arange(0, max(1, T20 - 1), TEMPORAL_STRIDE_S4))
            for d in ep_sorted:
                if d == q:
                    continue
                dg = ep_base + d
                s5_pairs.append((qg, dg))
                w_ep_unif.append(1.0 / u)
                w_start_cross.append(float(n_st) / u)

    w_ep_unif_arr = np.asarray(w_ep_unif, dtype=np.float64)
    w_start_cross_arr = np.asarray(w_start_cross, dtype=np.float64)

    # With-2.5%-self pair list (explicit self-pair inflation audit)
    s5_pairs_with_self: List[Tuple[int, int]] = list(s5_pairs)
    w_with_self: List[float] = (0.975 * w_start_cross_arr).tolist()
    for qg in s5_gids:
        q = qg - ep_base
        T20 = int(ep_lengths_20hz[q])
        n_st = len(np.arange(0, max(1, T20 - 1), TEMPORAL_STRIDE_S4))
        s5_pairs_with_self.append((qg, qg))
        w_with_self.append(0.025 * float(n_st))
    w_with_self_arr = np.asarray(w_with_self, dtype=np.float64)

    # Group episodes by split & task
    val_by_task: Dict[str, List[int]] = defaultdict(list)
    s5_by_task: Dict[str, List[int]] = defaultdict(list)
    test_by_task: Dict[str, List[int]] = defaultdict(list)
    s5_val_by_task: Dict[str, List[int]] = defaultdict(list)
    for gid, ep in gt_all.items():
        if ep["split"] == "val":
            val_by_task[ep["task"]].append(gid)
            s5_val_by_task[ep["task"]].append(gid)
        elif ep["split"] == "train":
            s5_by_task[ep["task"]].append(gid)
            s5_val_by_task[ep["task"]].append(gid)
        elif ep["split"] == "test":
            test_by_task[ep["task"]].append(gid)

    # 1. Exact unbiased pooled within-task variance `sigma_W^2` per attribute & subset (All / BiB / Non-BiB)
    # Computed on S5 + Val pooled (7-8 eps per train_full task, 2 eps per train_cov2 task -> unbiased ANOVA!)
    sub_filters = {
        "all": None,
        "bib": lambda g: bool(gt_all[g]["is_bib"]),
        "non_bib": lambda g: not bool(gt_all[g]["is_bib"]),
    }
    sigma_w2_scalar: Dict[str, Dict[str, float]] = {sub: {} for sub in sub_filters}
    sigma_w2_traj: Dict[str, Dict[str, float]] = {sub: {} for sub in sub_filters}
    for sub, filt in sub_filters.items():
        for k, _ in SCALAR_ATTRS:
            sigma_w2_scalar[sub][k] = _unbiased_within_task_var(s5_val_by_task, lambda g, kk=k: gt_all[g][kk], filt)
        for k in TRAJ_ATTRS:
            sigma_w2_traj[sub][k] = _unbiased_within_task_var(s5_val_by_task, lambda g, kk=k: gt_all[g][kk], filt)

    # 2. Disjoint split-val task means (val_A = first 2 eps, val_B = last 3 eps) -> ZERO shared estimation error!
    val_mean_A_sc: Dict[str, Dict[str, float]] = {}
    val_mean_B_sc: Dict[str, Dict[str, float]] = {}
    val_mean_all_sc: Dict[str, Dict[str, float]] = {}
    val_mean_A_tr: Dict[str, Dict[str, np.ndarray]] = {}
    val_mean_B_tr: Dict[str, Dict[str, np.ndarray]] = {}
    s5_mean_sc: Dict[str, Dict[str, float]] = {}

    for t, gids in val_by_task.items():
        gs = sorted(gids)
        gA, gB = gs[:2], gs[2:]
        val_mean_A_sc[t] = {k: float(np.mean([gt_all[g][k] for g in gA])) for k, _ in SCALAR_ATTRS}
        val_mean_B_sc[t] = {k: float(np.mean([gt_all[g][k] for g in gB])) for k, _ in SCALAR_ATTRS}
        val_mean_all_sc[t] = {k: float(np.mean([gt_all[g][k] for g in gs])) for k, _ in SCALAR_ATTRS}
        val_mean_A_tr[t] = {k: np.mean([gt_all[g][k] for g in gA], axis=0) for k in TRAJ_ATTRS}
        val_mean_B_tr[t] = {k: np.mean([gt_all[g][k] for g in gB], axis=0) for k in TRAJ_ATTRS}
    for t, gids in s5_by_task.items():
        s5_mean_sc[t] = {k: float(np.mean([gt_all[g][k] for g in gids])) for k, _ in SCALAR_ATTRS}

    # 3. Layout -> Within-Task Execution Residual model (fitted on Val, evaluated out-of-sample on S5 & Test!)
    val_gids_sorted = sorted(g for gids in val_by_task.values() for g in gids)
    val_layout_mean_A = {t: np.mean([_layout_vec(gt_all[g]) for g in sorted(gids)[:2]], axis=0) for t, gids in val_by_task.items()}
    val_layout_mean_B = {t: np.mean([_layout_vec(gt_all[g]) for g in sorted(gids)[2:]], axis=0) for t, gids in val_by_task.items()}
    val_layout_mean_all = {t: np.mean([_layout_vec(gt_all[g]) for g in gids], axis=0) for t, gids in val_by_task.items()}

    # Use leave-one-out demeaning on Val for fitting layout regression cleanly
    X_val_L_list = []
    for g in val_gids_sorted:
        t = gt_all[g]["task"]
        others = [x for x in val_by_task[t] if x != g]
        mu_l = np.mean([_layout_vec(gt_all[x]) for x in others], axis=0)
        X_val_L_list.append(_layout_vec(gt_all[g]) - mu_l)
    X_val_L = np.stack(X_val_L_list, axis=0)

    # Test Unseen-10 (500 eps, n_T = 50) layout->execution predictability via 5-fold episode-disjoint CV (cleaner, large n_T!)
    test_gids_sorted = sorted(g for gids in test_by_task.values() for g in gids)
    test_layout_mean = {t: np.mean([_layout_vec(gt_all[g]) for g in gids], axis=0) for t, gids in test_by_task.items()}
    test_scalar_mean = {
        t: {k: float(np.mean([gt_all[g][k] for g in gids])) for k, _ in SCALAR_ATTRS}
        for t, gids in test_by_task.items()
    }
    X_test_L = np.stack([_layout_vec(gt_all[g]) - test_layout_mean[gt_all[g]["task"]] for g in test_gids_sorted], axis=0)

    s5_in_val_gids = [g for g in sorted(s5_gids) if gt_all[g]["task"] in val_by_task]
    X_s5_L_A = np.stack([_layout_vec(gt_all[g]) - val_layout_mean_A[gt_all[g]["task"]] for g in s5_in_val_gids], axis=0)
    X_s5_L_B = np.stack([_layout_vec(gt_all[g]) - val_layout_mean_B[gt_all[g]["task"]] for g in s5_in_val_gids], axis=0)
    X_s5_L_all = np.stack([_layout_vec(gt_all[g]) - val_layout_mean_all[gt_all[g]["task"]] for g in s5_in_val_gids], axis=0)

    alphas = np.logspace(-2, 5, 29)
    layout_predictability: Dict[str, Dict[str, float]] = {}
    s5_layout_pred_A: Dict[int, Dict[str, float]] = {g: {} for g in s5_in_val_gids}
    s5_layout_pred_B: Dict[int, Dict[str, float]] = {g: {} for g in s5_in_val_gids}
    s5_layout_pred_all: Dict[int, Dict[str, float]] = {g: {} for g in s5_in_val_gids}
    sigma_w2_layout_resid: Dict[str, Dict[str, float]] = {sub: {} for sub in sub_filters}

    for k, _ in SCALAR_ATTRS:
        # Leave-one-out target on Val
        y_val_wt = np.array(
            [
                gt_all[g][k] - float(np.mean([gt_all[x][k] for x in val_by_task[gt_all[g]["task"]] if x != g]))
                for g in val_gids_sorted
            ],
            dtype=np.float64,
        )
        reg = RidgeCV(alphas=alphas).fit(X_val_L, y_val_wt)

        # Out-of-sample evaluation on Test Unseen-10 (n_T=50, virtually exact task mean!)
        y_test_wt = np.array([gt_all[g][k] - test_scalar_mean[gt_all[g]["task"]][k] for g in test_gids_sorted], dtype=np.float64)
        pred_test = reg.predict(X_test_L)
        # Also in-distribution 5-fold CV on Test Unseen-10 (in case train->test layout shifts)
        folds = np.arange(len(test_gids_sorted)) % 5
        pred_test_cv = np.zeros_like(y_test_wt)
        for fi in range(5):
            tr_m = folds != fi
            te_m = folds == fi
            pred_test_cv[te_m] = RidgeCV(alphas=alphas).fit(X_test_L[tr_m], y_test_wt[tr_m]).predict(X_test_L[te_m])

        test_bib_m = np.array([gt_all[g]["is_bib"] for g in test_gids_sorted], dtype=bool)
        r2_t_all = 1.0 - float(np.mean((y_test_wt - pred_test_cv) ** 2)) / max(float(np.var(y_test_wt)), 1e-12)
        r2_t_bib = 1.0 - float(np.mean((y_test_wt[test_bib_m] - pred_test_cv[test_bib_m]) ** 2)) / max(float(np.var(y_test_wt[test_bib_m])), 1e-12)
        r2_t_nbib = 1.0 - float(np.mean((y_test_wt[~test_bib_m] - pred_test_cv[~test_bib_m]) ** 2)) / max(float(np.var(y_test_wt[~test_bib_m])), 1e-12)
        r2_val_to_test = 1.0 - float(np.mean((y_test_wt - pred_test) ** 2)) / max(float(np.var(y_test_wt)), 1e-12)

        # Compute unbiased layout-residualized within-task variance on S5 + Val using Val-fitted model on S5
        pred_s5_A = reg.predict(X_s5_L_A)
        pred_s5_B = reg.predict(X_s5_L_B)
        pred_s5_all = reg.predict(X_s5_L_all)
        for i, g in enumerate(s5_in_val_gids):
            s5_layout_pred_A[g][k] = float(pred_s5_A[i])
            s5_layout_pred_B[g][k] = float(pred_s5_B[i])
            s5_layout_pred_all[g][k] = float(pred_s5_all[i])

        # Exact layout-adjusted value `y_adj(g) = y(g) - reg.predict(L(g) - mu_L_task)` -> task mean cancels in pair diff!
        # Compute unbiased within-task variance of `y_adj` over S5 + Val
        y_adj_map = {}
        for g in s5_in_val_gids:
            y_adj_map[g] = float(gt_all[g][k] - s5_layout_pred_all[g][k])
        for g in val_gids_sorted:
            t = gt_all[g]["task"]
            l_c = _layout_vec(gt_all[g]) - val_layout_mean_all[t]
            y_adj_map[g] = float(gt_all[g][k] - reg.predict(l_c[None, :])[0])
        for sub, filt in sub_filters.items():
            # Restrict to train_full tasks (in val_by_task)
            tf_by_t = {t: gids for t, gids in s5_val_by_task.items() if t in val_by_task}
            sigma_w2_layout_resid[sub][k] = _unbiased_within_task_var(tf_by_t, lambda g: y_adj_map[g], filt)

        layout_predictability[k] = {
            "test_5fold_r2_all": round(r2_t_all, 4),
            "test_5fold_r2_bib": round(r2_t_bib, 4),
            "test_5fold_r2_non_bib": round(r2_t_nbib, 4),
            "val_to_test_r2_all": round(r2_val_to_test, 4),
        }

    # 4. Evaluate pairing regimes
    def _eval_subset(
        pairs: List[Tuple[int, int]],
        weights: Optional[np.ndarray],
        subset_name: str,
        mode: str,
    ) -> Dict[str, Any]:
        sel_idx = []
        for i, (qg, dg) in enumerate(pairs):
            is_b = gt_all[qg]["is_bib"]
            if subset_name == "bib" and not is_b:
                continue
            if subset_name == "non_bib" and is_b:
                continue
            if mode in ("wt_resid_unbiased", "layout_controlled", "wt_resid_shared_val_bias"):
                if gt_all[qg]["task"] not in val_by_task or gt_all[dg]["task"] not in val_by_task:
                    continue
            sel_idx.append(i)
        if not sel_idx:
            return {"n_pairs": 0}
        sub_pairs = [pairs[i] for i in sel_idx]
        sub_w = weights[sel_idx] if weights is not None else None

        scalars: Dict[str, Dict[str, float]] = {}
        for k, _ in SCALAR_ATTRS:
            raw_q = np.array([gt_all[q][k] for q, _ in sub_pairs], dtype=np.float64)
            raw_d = np.array([gt_all[d][k] for _, d in sub_pairs], dtype=np.float64)
            if mode == "global":
                scalars[k] = compute_pair_scalar_metrics(raw_q, raw_d, sub_w)
            elif mode == "wt_resid_unbiased":
                # Disjoint val means A vs B -> zero shared estimation error -> E[r_rand] = 0!
                # Exact raw_q - raw_d vs unbiased sigma_W^2 for MAE, r_wt_exact, R2_transfer!
                yq = np.array([gt_all[q][k] - val_mean_A_sc[gt_all[q]["task"]][k] for q, _ in sub_pairs], dtype=np.float64)
                yd = np.array([gt_all[d][k] - val_mean_B_sc[gt_all[d]["task"]][k] for _, d in sub_pairs], dtype=np.float64)
                scalars[k] = compute_pair_scalar_metrics(
                    yq, yd, sub_w, raw_yq=raw_q, raw_yd=raw_d, sigma_w2=sigma_w2_scalar[subset_name][k]
                )
            elif mode == "layout_controlled":
                yq = np.array(
                    [gt_all[q][k] - val_mean_A_sc[gt_all[q]["task"]][k] - s5_layout_pred_A[q][k] for q, _ in sub_pairs],
                    dtype=np.float64,
                )
                yd = np.array(
                    [gt_all[d][k] - val_mean_B_sc[gt_all[d]["task"]][k] - s5_layout_pred_B[d][k] for _, d in sub_pairs],
                    dtype=np.float64,
                )
                adj_q = np.array([gt_all[q][k] - s5_layout_pred_all[q][k] for q, _ in sub_pairs], dtype=np.float64)
                adj_d = np.array([gt_all[d][k] - s5_layout_pred_all[d][k] for _, d in sub_pairs], dtype=np.float64)
                scalars[k] = compute_pair_scalar_metrics(
                    yq, yd, sub_w, raw_yq=adj_q, raw_yd=adj_d, sigma_w2=sigma_w2_layout_resid[subset_name][k]
                )
            elif mode == "wt_resid_naive_s5_mean":
                yq = np.array([gt_all[q][k] - s5_mean_sc[gt_all[q]["task"]][k] for q, _ in sub_pairs], dtype=np.float64)
                yd = np.array([gt_all[d][k] - s5_mean_sc[gt_all[d]["task"]][k] for _, d in sub_pairs], dtype=np.float64)
                scalars[k] = compute_pair_scalar_metrics(yq, yd, sub_w)
            elif mode == "wt_resid_shared_val_bias":
                yq = np.array([gt_all[q][k] - val_mean_all_sc[gt_all[q]["task"]][k] for q, _ in sub_pairs], dtype=np.float64)
                yd = np.array([gt_all[d][k] - val_mean_all_sc[gt_all[d]["task"]][k] for _, d in sub_pairs], dtype=np.float64)
                scalars[k] = compute_pair_scalar_metrics(yq, yd, sub_w)
            else:
                raise ValueError(mode)

        trajs: Dict[str, Dict[str, float]] = {}
        if mode in ("global", "wt_resid_unbiased"):
            for k in TRAJ_ATTRS:
                rtq = np.stack([gt_all[q][k] for q, _ in sub_pairs], axis=0)
                rtd = np.stack([gt_all[d][k] for _, d in sub_pairs], axis=0)
                if mode == "global":
                    trajs[k] = compute_pair_traj_metrics(rtq, rtd, sub_w)
                else:
                    tq = np.stack([gt_all[q][k] - val_mean_A_tr[gt_all[q]["task"]][k] for q, _ in sub_pairs], axis=0)
                    td = np.stack([gt_all[d][k] - val_mean_B_tr[gt_all[d]["task"]][k] for _, d in sub_pairs], axis=0)
                    trajs[k] = compute_pair_traj_metrics(
                        tq, td, sub_w, raw_tq=rtq, raw_td=rtd, sigma_w2_tot=sigma_w2_traj[subset_name][k]
                    )

        return {
            "n_pairs": len(sub_pairs),
            "core8_mean": _macro_mean(scalars, CORE8_ATTRS),
            "all16_mean": _macro_mean(scalars, [k for k, _ in SCALAR_ATTRS]),
            "scalars": scalars,
            "trajectories": trajs,
        }

    regimes: Dict[str, Any] = {}
    for mode in ("global", "wt_resid_unbiased", "layout_controlled", "wt_resid_naive_s5_mean", "wt_resid_shared_val_bias"):
        regimes[mode] = {}
        for sub in ("all", "bib", "non_bib"):
            regimes[mode][sub] = _eval_subset(s5_pairs, w_ep_unif_arr, sub, mode)

    # Self-pair & start-weighting audit
    weighting_audit = {
        "cross_ep_unif_global_all": regimes["global"]["all"]["core8_mean"],
        "cross_20k_start_weighted_global_all": _eval_subset(s5_pairs, w_start_cross_arr, "all", "global")["core8_mean"],
        "with_2p5pct_self_global_all": _eval_subset(s5_pairs_with_self, w_with_self_arr, "all", "global")["core8_mean"],
        "cross_ep_unif_wt_resid_all": regimes["wt_resid_unbiased"]["all"]["core8_mean"],
        "cross_20k_start_weighted_wt_resid_all": _eval_subset(s5_pairs, w_start_cross_arr, "all", "wt_resid_unbiased")["core8_mean"],
        "with_2p5pct_self_wt_resid_all": _eval_subset(s5_pairs_with_self, w_with_self_arr, "all", "wt_resid_unbiased")["core8_mean"],
        "cross_ep_unif_wt_resid_bib": regimes["wt_resid_unbiased"]["bib"]["core8_mean"],
        "with_2p5pct_self_wt_resid_bib": _eval_subset(s5_pairs_with_self, w_with_self_arr, "bib", "wt_resid_unbiased")["core8_mean"],
    }

    # Layout-distance stratified conditional correlation on Test Unseen-10 (n_T=50 -> 24,500 cross pairs, clean!)
    # Use exact unbiased ANOVA r_wt_exact AND leave-pair-out demeaned Pearson r!
    test_sigma_w2: Dict[str, Dict[str, float]] = {sub: {} for sub in sub_filters}
    for sub, filt in sub_filters.items():
        for k in CORE8_ATTRS:
            test_sigma_w2[sub][k] = _unbiased_within_task_var(test_by_task, lambda g, kk=k: gt_all[g][kk], filt)

    test_pairs: List[Tuple[int, int]] = []
    for t, gids in test_by_task.items():
        for q in gids:
            for d in gids:
                if q != d:
                    test_pairs.append((q, d))

    def _layout_stratified_test(pairs_in: List[Tuple[int, int]], sub: str) -> Dict[str, Any]:
        dists = np.array(
            [float(np.linalg.norm(gt_all[q]["init_rel_xyz_cm"][:2] - gt_all[d]["init_rel_xyz_cm"][:2])) for q, d in pairs_in],
            dtype=np.float64,
        )
        qs = np.quantile(dists, [0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0])
        bins = [
            ("closest_5pct", dists <= qs[1]),
            ("closest_10pct", dists <= qs[2]),
            ("q1_closest_25pct", dists <= qs[3]),
            ("q2_25_50pct", (dists > qs[3]) & (dists <= qs[4])),
            ("q3_50_75pct", (dists > qs[4]) & (dists <= qs[5])),
            ("q4_farthest_25pct", dists > qs[5]),
            ("all_cross", np.ones(len(dists), dtype=bool)),
        ]
        out: Dict[str, Any] = {"total_pairs": len(pairs_in)}
        for bname, mask in bins:
            idx_b = np.flatnonzero(mask)
            bpairs = [pairs_in[i] for i in idx_b]
            sc = {}
            for k in CORE8_ATTRS:
                rq = np.array([gt_all[q][k] for q, _ in bpairs], dtype=np.float64)
                rd = np.array([gt_all[d][k] for _, d in bpairs], dtype=np.float64)
                # Leave-pair-out task mean (48 other eps -> negligible bias)
                yq = np.array(
                    [gt_all[q][k] - (50.0 * test_scalar_mean[gt_all[q]["task"]][k] - gt_all[q][k] - gt_all[d][k]) / 48.0 for q, d in bpairs],
                    dtype=np.float64,
                )
                yd = np.array(
                    [gt_all[d][k] - (50.0 * test_scalar_mean[gt_all[d]["task"]][k] - gt_all[q][k] - gt_all[d][k]) / 48.0 for q, d in bpairs],
                    dtype=np.float64,
                )
                sc[k] = compute_pair_scalar_metrics(yq, yd, raw_yq=rq, raw_yd=rd, sigma_w2=test_sigma_w2[sub][k])
            out[bname] = {
                "n_pairs": int(len(bpairs)),
                "delta_init_rel_xy_cm_mean": round(float(dists[idx_b].mean()), 3),
                "core8_mean": _macro_mean(sc, CORE8_ATTRS),
                "by_attr_r_exact": {k: sc[k]["r_wt_exact"] for k in CORE8_ATTRS},
            }
        return out

    layout_stratified = {
        "test_all": _layout_stratified_test(test_pairs, "all"),
        "test_bib": _layout_stratified_test([(q, d) for q, d in test_pairs if gt_all[q]["is_bib"]], "bib"),
        "test_non_bib": _layout_stratified_test([(q, d) for q, d in test_pairs if not gt_all[q]["is_bib"]], "non_bib"),
    }

    # 5. Stage-level compatibility across all 5 operation stages (Global vs Unbiased WT-Resid)
    stage_sum = _stage_summaries(gt_all)
    stage_keys = STAGE_CHUNK_ATTRS + ["ee_disp_x_cm", "ee_disp_y_cm", "ee_disp_z_cm"]
    val_stage_A: Dict[Tuple[str, int], Dict[str, float]] = {}
    val_stage_B: Dict[Tuple[str, int], Dict[str, float]] = {}
    for t, gids in val_by_task.items():
        gs = sorted(gids)
        gA, gB = gs[:2], gs[2:]
        for s in range(5):
            avA = [stage_sum[g][s] for g in gA if s in stage_sum[g]]
            avB = [stage_sum[g][s] for g in gB if s in stage_sum[g]]
            if avA and avB:
                val_stage_A[(t, s)] = {k: float(np.mean([a[k] for a in avA])) for k in stage_keys}
                val_stage_B[(t, s)] = {k: float(np.mean([a[k] for a in avB])) for k in stage_keys}

    stage_breakdown: Dict[str, Any] = {}
    for s in range(5):
        sname = MACRO_STAGE_NAMES[s]
        stage_breakdown[sname] = {}
        for sub, filt in sub_filters.items():
            # Unbiased stage within-task variance on S5 + Val
            s_by_t = {
                t: [g for g in gids if s in stage_sum[g] and (filt is None or filt(g))]
                for t, gids in s5_val_by_task.items()
            }
            sw2_st = {
                k: _unbiased_within_task_var(s_by_t, lambda g, kk=k, ss=s: stage_sum[g][ss][kk])
                for k in stage_keys
            }
            g_pairs, g_w = [], []
            r_pairs, r_w = [], []
            for idx_p, (q, d) in enumerate(s5_pairs):
                is_b = gt_all[q]["is_bib"]
                if sub == "bib" and not is_b:
                    continue
                if sub == "non_bib" and is_b:
                    continue
                if s in stage_sum[q] and s in stage_sum[d]:
                    g_pairs.append((q, d))
                    g_w.append(w_ep_unif_arr[idx_p])
                    if (gt_all[q]["task"], s) in val_stage_A:
                        r_pairs.append((q, d))
                        r_w.append(w_ep_unif_arr[idx_p])
            g_res, r_res = {}, {}
            gw_arr = np.asarray(g_w, dtype=np.float64) if g_w else None
            rw_arr = np.asarray(r_w, dtype=np.float64) if r_w else None
            for k in stage_keys:
                if len(g_pairs) >= 3:
                    rq = np.array([stage_sum[q][s][k] for q, _ in g_pairs], dtype=np.float64)
                    rd = np.array([stage_sum[d][s][k] for _, d in g_pairs], dtype=np.float64)
                    g_res[k] = compute_pair_scalar_metrics(rq, rd, gw_arr)
                if len(r_pairs) >= 3:
                    rq = np.array([stage_sum[q][s][k] for q, _ in r_pairs], dtype=np.float64)
                    rd = np.array([stage_sum[d][s][k] for _, d in r_pairs], dtype=np.float64)
                    yq = np.array([stage_sum[q][s][k] - val_stage_A[(gt_all[q]["task"], s)][k] for q, _ in r_pairs], dtype=np.float64)
                    yd = np.array([stage_sum[d][s][k] - val_stage_B[(gt_all[d]["task"], s)][k] for _, d in r_pairs], dtype=np.float64)
                    r_res[k] = compute_pair_scalar_metrics(yq, yd, rw_arr, raw_yq=rq, raw_yd=rd, sigma_w2=sw2_st[k])
            stage_breakdown[sname][sub] = {
                "n_global_pairs": len(g_pairs),
                "n_wt_resid_pairs": len(r_pairs),
                "global_mean": _macro_mean(g_res, stage_keys),
                "wt_resid_mean": _macro_mean(r_res, stage_keys),
                "global_by_attr": g_res,
                "wt_resid_by_attr": r_res,
            }

    out = {
        "regimes": regimes,
        "weighting_and_self_pair_audit": weighting_audit,
        "layout_to_wt_resid_predictability": layout_predictability,
        "layout_distance_stratified": layout_stratified,
        "stage_breakdown": stage_breakdown,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }

    out_path = D62_PHASE0_DIR / "phase0_2_3_pairing_compat.json"
    atomic_write_json(out, out_path)
    print(f"[D6.2 Phase 0.2-0.3 DONE] Saved -> {out_path} ({out['elapsed_sec']}s)", flush=True)
    print("Summary Core-8 Mean Correlations (Real S5 Cross Pairs, Excl. Self):", flush=True)
    for mode in ("global", "wt_resid_unbiased", "layout_controlled", "wt_resid_naive_s5_mean", "wt_resid_shared_val_bias"):
        for sub in ("all", "bib", "non_bib"):
            c8 = regimes[mode][sub]["core8_mean"]
            re = c8.get("r_wt_exact", float("nan"))
            print(
                f"  {mode:24s} | {sub:7s} | n={regimes[mode][sub]['n_pairs']:4d} | "
                f"r={c8.get('pearson_r', float('nan')):+.4f} rho={c8.get('spearman_rho', float('nan')):+.4f} "
                f"r_exact={re:+.4f} R2_tr={c8.get('r2_transfer', float('nan')):+.4f}",
                flush=True,
            )
    print("\nLayout -> Within-Task Execution Residual R2 (Test Unseen-10 5-fold CV):", flush=True)
    for k in CORE8_ATTRS:
        lp = layout_predictability[k]
        print(f"  {k:24s} | all={lp['test_5fold_r2_all']:+.4f} bib={lp['test_5fold_r2_bib']:+.4f} nbib={lp['test_5fold_r2_non_bib']:+.4f}", flush=True)
    print("\nLayout-Distance Stratified Test Unseen-10 (All / BiB):", flush=True)
    for tag in ("test_all", "test_bib"):
        print(f"  [{tag}]", flush=True)
        for bn in ("closest_5pct", "closest_10pct", "q1_closest_25pct", "q4_farthest_25pct", "all_cross"):
            b = layout_stratified[tag][bn]
            c8 = b["core8_mean"]
            print(
                f"    {bn:18s} | n={b['n_pairs']:5d} | d_rel={b['delta_init_rel_xy_cm_mean']:5.2f}cm | "
                f"r={c8['pearson_r']:+.4f} r_exact={c8['r_wt_exact']:+.4f} R2_tr={c8['r2_transfer']:+.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
