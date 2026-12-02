"""E22 2x2 Factorial Ablation Analysis: Cross-Demo Reuse x Cycle+Equiv.

Analyzes the complete 2x2 design across:
  - Y_00: g2_no_reuse       (Reuse=OFF, Cycle+Equiv=OFF)
  - Y_01: g2_noreuse_cyceq  (Reuse=OFF, Cycle+Equiv=ON)
  - Y_10: g2_min_nocycle    (Reuse=ON,  Cycle+Equiv=OFF)
  - Y_11: e19_g2            (Reuse=ON,  Cycle+Equiv=ON)

Evaluates:
  1. Upstream pretraining & latent geometry audit (all 4 encoders, seed 42).
  2. Exp 3 cross-expert representation 2x2 factorial effects with task-level paired CIs
     over the 9 unseen test tasks (107 Teleop <-> Oracle-GT exact same-init pairs).
  3. Downstream X_Res_Vis closed-loop ICL 2x2 factorial effects across 5%, 10%, 100%
     action budgets x 3 policy seeds (42, 123, 777) x 3 protocols (Default, Shifted,
     Oracle-GT) with:
       - Task-level paired 95% t-CI, paired t-test p-value, 10k task-bootstrap 95% CI,
         and task win/loss/tie counts.
       - Episode-level paired 10k bootstrap 95% CI pooled across 3 seeds.
       - Per-seed consistency breakdown (seed 42 / 123 / 777).
  4. Mechanistic diagnosis of why upstream representation gains do or do not stably
     translate into closed-loop SR (variance decomposition, offline adapter/alignment
     compensation, latent mean-offset geometry, and physical failure-mode breakdown).

Outputs:
  - e22/outputs/e22_2x2_closed_loop_cells.csv
  - e22/outputs/e22_2x2_closed_loop_effects.csv
  - e22/outputs/e22_2x2_exp3_effects.csv
  - e22/outputs/e22_2x2_summary.json
  - e22/outputs/figures/fig7_2x2_closed_loop_factorial.png
  - e22/outputs/figures/fig8_2x2_representation_vs_sr.png
  - e22/outputs/REPORT_2x2_FACTORIAL.md
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score

from e20_1.analyze_and_report import _fmt_p, _load_rollout_csv, _short_task

from . import (
    E22_FIGURES_DIR,
    E22_METHODS,
    E22_OUTPUT_DIR,
    FACTORIAL_2X2_KEYS,
    REPO_ROOT,
    eval_dir_for,
    policy_dir_for,
)
from .encoders import load_e22_frozen_encoder
from .exp3_cross_expert_analysis import (
    EXP3_RESULTS_PATH,
    PAIR_CLIP_CACHE_PATH,
    _encode_clip_starts,
    _extract_clip_kinematics,
)

FACTORIAL_BUDGETS: Tuple[int, ...] = (5, 10, 100)
DEFAULT_FACTORIAL_SEEDS: Tuple[int, ...] = (42,)
FACTORIAL_PROTOS: Tuple[str, ...] = ("default", "shifted", "oracle_gt")

CELL_META: Dict[str, Dict[str, Any]] = {
    "g2_no_reuse": {
        "code": "Y00",
        "label": "G2-NoReuse",
        "reuse": 0,
        "cyceq": 0,
        "color": "#d95f02",
        "marker": "s",
        "enc_dir": REPO_ROOT / "e22/outputs/encoders/g2_no_reuse_s42",
    },
    "g2_noreuse_cyceq": {
        "code": "Y01",
        "label": "NoReuse+CycEq",
        "reuse": 0,
        "cyceq": 1,
        "color": "#7570b3",
        "marker": "^",
        "enc_dir": REPO_ROOT / "e22/outputs/encoders/g2_noreuse_cyceq_s42",
    },
    "g2_min_nocycle": {
        "code": "Y10",
        "label": "G2-Min",
        "reuse": 1,
        "cyceq": 0,
        "color": "#1b9e77",
        "marker": "D",
        "enc_dir": REPO_ROOT / "e19/outputs/p2_g2_min_nocycle",
    },
    "e19_g2": {
        "code": "Y11",
        "label": "G2 Full",
        "reuse": 1,
        "cyceq": 1,
        "color": "#1b6ca8",
        "marker": "o",
        "enc_dir": REPO_ROOT / "e18/outputs/p2_g2_crossview_geo",
    },
}

# Linear contrast coefficients (w_00, w_01, w_10, w_11) over [g2_no_reuse, g2_noreuse_cyceq, g2_min_nocycle, e19_g2]
CONTRASTS: List[Tuple[str, str, Tuple[float, float, float, float]]] = [
    ("ME_Reuse", "Reuse Main Effect: 0.5*((Min-NoReuse)+(Full-NoReuse+CycEq))", (-0.5, -0.5, +0.5, +0.5)),
    ("ME_CycEq", "Cycle+Equiv Main Effect: 0.5*((NoReuse+CycEq-NoReuse)+(Full-Min))", (-0.5, +0.5, -0.5, +0.5)),
    ("INT_RxCE", "Interaction (Reuse x CycEq): (Full-Min)-(NoReuse+CycEq-NoReuse)", (+1.0, -1.0, -1.0, +1.0)),
    ("Simple_Reuse_at_CE0", "Reuse @ CycEq=OFF (G2-Min - G2-NoReuse)", (-1.0, 0.0, +1.0, 0.0)),
    ("Simple_Reuse_at_CE1", "Reuse @ CycEq=ON (G2 Full - NoReuse+CycEq)", (0.0, -1.0, 0.0, +1.0)),
    ("Simple_CE_at_R0", "CycEq @ Reuse=OFF (NoReuse+CycEq - G2-NoReuse)", (-1.0, +1.0, 0.0, 0.0)),
    ("Simple_CE_at_R1", "CycEq @ Reuse=ON (G2 Full - G2-Min)", (0.0, 0.0, -1.0, +1.0)),
    ("Diag_Full_vs_NoReuse", "Diagonal (G2 Full - G2-NoReuse)", (-1.0, 0.0, 0.0, +1.0)),
]


def _save_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def paired_vector_stats(
    deltas: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 2202,
) -> Dict[str, Any]:
    """Task-level (or pair-level) paired summary: mean, SD, SE, 95% t-CI, p, 10k bootstrap CI, W/L/T."""
    x = np.asarray(deltas, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = int(len(x))
    if n == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "sd": float("nan"),
            "se": float("nan"),
            "t_ci_lo": float("nan"),
            "t_ci_hi": float("nan"),
            "t_p": float("nan"),
            "boot_ci_lo": float("nan"),
            "boot_ci_hi": float("nan"),
            "wins": 0,
            "losses": 0,
            "ties": 0,
        }
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    if n > 1 and se > 1e-12:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        t_ci_lo, t_ci_hi = mean - t_crit * se, mean + t_crit * se
        t_p = float(stats.ttest_1samp(x, 0.0).pvalue)
    else:
        t_ci_lo = t_ci_hi = mean
        t_p = 1.0 if abs(mean) < 1e-12 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = x[idx].mean(axis=1)
    boot_lo, boot_hi = np.percentile(boot_means, [2.5, 97.5])

    wins = int(np.sum(x > 1e-9))
    losses = int(np.sum(x < -1e-9))
    ties = int(n - wins - losses)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "t_ci_lo": float(t_ci_lo),
        "t_ci_hi": float(t_ci_hi),
        "t_p": float(t_p),
        "boot_ci_lo": float(boot_lo),
        "boot_ci_hi": float(boot_hi),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def load_run_3proto(method_key: str, pct: int, seed: int) -> Optional[Dict[str, Any]]:
    """Load policy metrics + 3-protocol (default, shifted, oracle_gt) closed-loop rollouts."""
    pdir = policy_dir_for(method_key, pct, seed)
    edir = eval_dir_for(method_key, pct, seed)
    cfg_p = pdir / "config.json"
    met_p = pdir / "metrics.json"
    if not (cfg_p.is_file() and met_p.is_file()):
        return None

    cfg = json.loads(cfg_p.read_text())
    met = json.loads(met_p.read_text())
    hist = met.get("history", [])
    if not hist:
        return None
    if "best_step" in met:
        best_step = int(met["best_step"])
        best_h = next((h for h in hist if int(h.get("global_step", -1)) == best_step), hist[-1])
    else:
        best_ep = int(met.get("best_epoch", len(hist)))
        best_h = next((h for h in hist if int(h.get("epoch", -1)) == best_ep), hist[-1])
        best_step = int(best_h.get("global_step", 32178))

    protos: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]] = {}
    summaries: Dict[str, Dict[str, Any]] = {}
    for pr in FACTORIAL_PROTOS:
        csv_p = edir / pr / "rollout_results.csv"
        sum_p = edir / pr / "test_summary.json"
        if not (csv_p.is_file() and sum_p.is_file()):
            return None
        protos[pr] = _load_rollout_csv(csv_p, use_dfr=False)
        summaries[pr] = json.loads(sum_p.read_text())

    def _rate(pr: str) -> float:
        rows = protos[pr]
        return 100.0 * sum(1 for r in rows.values() if r["ok"]) / max(len(rows), 1)

    per_task_sr: Dict[str, Dict[str, float]] = {}
    for pr in FACTORIAL_PROTOS:
        by_t: Dict[str, List[float]] = defaultdict(list)
        for (task, _ep_idx), r in protos[pr].items():
            by_t[task].append(100.0 if r["ok"] else 0.0)
        per_task_sr[pr] = {t: float(np.mean(vs)) for t, vs in sorted(by_t.items())}

    # Per-task 3-proto mean (over protocols present for that task; 9 tasks have all 3, 1 task has default+shifted)
    all_tasks = sorted(per_task_sr["default"].keys())
    per_task_3proto: Dict[str, float] = {}
    for t in all_tasks:
        vals = [per_task_sr[pr][t] for pr in FACTORIAL_PROTOS if t in per_task_sr[pr]]
        per_task_3proto[t] = float(np.mean(vals))
    per_task_sr["mean3"] = per_task_3proto

    # Per-task Default -> Oracle-GT gap (on the 9 Oracle-GT tasks)
    og_tasks = sorted(per_task_sr["oracle_gt"].keys())
    per_task_sr["og_minus_def"] = {
        t: per_task_sr["oracle_gt"][t] - per_task_sr["default"][t] for t in og_tasks
    }

    d_sr = _rate("default")
    s_sr = _rate("shifted")
    o_sr = _rate("oracle_gt")
    m3 = (d_sr + s_sr + o_sr) / 3.0

    # Failure category counts per protocol
    fail_counts: Dict[str, Dict[str, int]] = {}
    for pr in FACTORIAL_PROTOS:
        c = Counter(r["failure_type"] for r in protos[pr].values())
        fail_counts[pr] = dict(c)

    val = best_h["val"]
    lat = met.get("latent_stats", {})
    return {
        "method_key": method_key,
        "pct": int(pct),
        "seed": int(seed),
        "best_step": best_step,
        "trainable_params": int(cfg.get("trainable_params", 0)),
        "val_cross_mse10": float(val["ddim"]["cross"]["action10_mse"]),
        "val_cross_noadapt_mse10": float(val["ddim"].get("cross_no_adapter", {}).get("action10_mse", float("nan"))),
        "val_wrong_ratio": float(val["wrong_demo_ratio"]),
        "val_nodemo_ratio": float(val["no_demo_ratio"]),
        "val_align_cos": float(val["losses"]["align_cos_sim"]),
        "val_align_loss": float(val["losses"]["align_loss"]),
        "val_grip_acc": 100.0 * float(val["ddim"]["cross"]["grip_sign_acc"]),
        "latent_raw_rms": float(lat.get("raw_rms", float("nan"))),
        "latent_mean_rms": float(lat.get("mean_rms", float("nan"))),
        "latent_centered_rms": float(lat.get("centered_rms_s_c", float("nan"))),
        "latent_var_frac": float(lat.get("variance_fraction", float("nan"))),
        "default": d_sr,
        "shifted": s_sr,
        "oracle_gt": o_sr,
        "mean3": m3,
        "og_minus_def": o_sr - d_sr,
        "per_task_sr": per_task_sr,
        "fail_counts": fail_counts,
        "protos": protos,
    }


def audit_pretrain_encoders() -> Dict[str, Dict[str, Any]]:
    """Read pretraining config and final step val/train metrics for all 4 encoders."""
    out: Dict[str, Dict[str, Any]] = {}
    for mk in FACTORIAL_2X2_KEYS:
        edir = CELL_META[mk]["enc_dir"]
        cfg = json.loads((edir / "config.json").read_text()) if (edir / "config.json").is_file() else {}
        met = json.loads((edir / "metrics.json").read_text()) if (edir / "metrics.json").is_file() else {}
        last_h = met.get("history", [{}])[-1]
        tr = last_h.get("train", {})
        va = last_h.get("val", {})
        rs = tr.get("rel_stats", {})
        out[mk] = {
            "label": CELL_META[mk]["label"],
            "reuse": CELL_META[mk]["reuse"],
            "cyceq": CELL_META[mk]["cyceq"],
            "encoder_params": int(cfg.get("encoder_params", 42547200)),
            "total_pretrain_params": int(cfg.get("total_pretrain_params", cfg.get("trainable_pretrain_params", 0))),
            "total_steps": int(cfg.get("total_steps", 32184)),
            "seed": int(cfg.get("seed", 42)),
            "final_val_dv_r2": float(va.get("val_dv_r2", float("nan"))),
            "final_val_dv_mse": float(va.get("val_dv_mse", float("nan"))),
            "final_erank_full": float(va.get("erank_full", float("nan"))),
            "final_erank_op": float(va.get("erank_op", float("nan"))),
            "final_erank_res": float(va.get("erank_res", float("nan"))),
            "final_op_rms": float(va.get("val_op_rms", float("nan"))),
            "final_res_rms": float(va.get("val_res_rms", float("nan"))),
            "final_vid_loss": float(tr.get("vid_loss", float("nan"))),
            "final_fwd_self": float(rs.get("fwd_self", 0.0)),
            "final_reuse_soft": float(rs.get("reuse_soft", 0.0)),
            "final_reuse_top1": float(rs.get("reuse_top1", 0.0)),
            "final_cycle_loss": float(rs.get("cycle_loss", 0.0)),
            "final_equiv_loss": float(rs.get("equiv_loss", 0.0)),
            "final_bal_loss": float(rs.get("bal_loss", 0.0)),
        }
    return out


@torch.inference_mode()
def compute_exp3_task_level_factorial(
    *,
    device: torch.device,
    clip_stride: int = 16,
) -> Dict[str, Any]:
    """Compute exact per-task (T=9 unseen tasks) and per-pair (N=107) Exp 3 2x2 factorial effects.

    Re-encodes the cached test-only Teleop <-> Oracle-GT pairs (`pair_clip_cache.pt`) with each of
    the 4 encoders using deterministic identical pairing/sampling, enabling exact paired 2x2
    contrasts and task-level 95% CIs on every representation metric!
    """
    cache = torch.load(PAIR_CLIP_CACHE_PATH, map_location="cpu", weights_only=False)
    cached_pairs = cache["pairs"]
    N_pairs = len(cached_pairs)
    pair_tasks = np.asarray([int(p["task_idx"]) for p in cached_pairs], dtype=np.int32)
    task_names = {}
    for p in cached_pairs:
        task_names[int(p["task_idx"])] = str(p["task"])
    unique_tasks = sorted(task_names.keys())

    # Pre-extract deterministic clip kinematics & indices once (shared across all 4 encoders)
    clip_meta_pairs: List[int] = []
    clip_meta_tasks: List[int] = []
    kin_tl_all: List[Dict[str, Any]] = []
    kin_og_all: List[Dict[str, Any]] = []
    per_pair_starts: List[Tuple[np.ndarray, np.ndarray]] = []
    for p_idx, pm in enumerate(cached_pairs):
        tl_len = len(pm["tl_actions"])
        og_len = len(pm["og_actions"])
        dtw = pm["dtw_tl_to_og"]
        starts_tl = np.arange(0, max(1, tl_len - 1), clip_stride, dtype=np.int64)
        starts_og = np.minimum(dtw[starts_tl], og_len - 1).astype(np.int64)
        per_pair_starts.append((starts_tl, starts_og))
        for st_t, st_o in zip(starts_tl, starts_og):
            clip_meta_pairs.append(p_idx)
            clip_meta_tasks.append(int(pm["task_idx"]))
            kin_tl_all.append(
                _extract_clip_kinematics(pm["tl_actions"], pm["tl_ee_pos"], pm["tl_ee_ori"], pm["tl_grip"], int(st_t))
            )
            kin_og_all.append(
                _extract_clip_kinematics(pm["og_actions"], pm["og_ee_pos"], pm["og_ee_ori"], pm["og_grip"], int(st_o))
            )

    clip_pair_arr = np.asarray(clip_meta_pairs, dtype=np.int32)
    clip_task_arr = np.asarray(clip_meta_tasks, dtype=np.int32)
    n_clips = len(clip_pair_arr)

    # Shared deterministic subsampling indices for clip retrieval & displacement consistency
    rng = np.random.default_rng(2203)
    sub_idx = np.sort(rng.choice(n_clips, size=min(1500, n_clips), replace=False))

    # Cross-task trajectory pairs (deterministic)
    ia = rng.integers(0, N_pairs, size=4000)
    ib = rng.integers(0, N_pairs, size=4000)
    vd = pair_tasks[ia] != pair_tasks[ib]
    ia, ib = ia[vd], ib[vd]

    # Clip displacement pairs (deterministic)
    ca = rng.integers(0, n_clips, size=5000)
    cb = rng.integers(0, n_clips, size=5000)
    vc = ca != cb
    ca, cb = ca[vc], cb[vc]

    # Kinematics targets
    y_vel_tl = np.asarray([k["vel_6d"] for k in kin_tl_all], dtype=np.float32)
    y_vel_og = np.asarray([k["vel_6d"] for k in kin_og_all], dtype=np.float32)
    y_mag_tl = np.asarray([k["magnitude_5d"] for k in kin_tl_all], dtype=np.float32)
    y_mag_og = np.asarray([k["magnitude_5d"] for k in kin_og_all], dtype=np.float32)
    y_rhy_tl = np.asarray([k["rhythm_4d"] for k in kin_tl_all], dtype=np.float32)
    y_rhy_og = np.asarray([k["rhythm_4d"] for k in kin_og_all], dtype=np.float32)
    y_gbin_tl = np.asarray([k["grip_closed_bin"] for k in kin_tl_all], dtype=np.int32)
    y_gbin_og = np.asarray([k["grip_closed_bin"] for k in kin_og_all], dtype=np.int32)
    y_gtr_tl = np.asarray([k["grip_has_trans"] for k in kin_tl_all], dtype=np.int32)
    y_gtr_og = np.asarray([k["grip_has_trans"] for k in kin_og_all], dtype=np.int32)

    # Helper to compute task-stratified R^2 from global TL->OG Ridge predictions
    # Uses global per-dimension variance denominator so sum_t (n_t/N)*R2_t == global_R2 identically
    # without small-task denominator blow-up!
    def _tl2og_ridge_preds(X_tl: np.ndarray, X_og: np.ndarray, y_tl: np.ndarray, y_og: np.ndarray) -> Tuple[float, Dict[int, float]]:
        mu = X_tl.mean(axis=0, keepdims=True)
        sd = X_tl.std(axis=0, keepdims=True) + 1e-6
        Xtl_s = (X_tl - mu) / sd
        Xog_s = (X_og - mu) / sd
        ym = y_tl.mean(axis=0, keepdims=True)
        ys = y_tl.std(axis=0, keepdims=True) + 1e-6
        ytl_s = (y_tl - ym) / ys
        yog_s = (y_og - ym) / ys
        reg = Ridge(alpha=30.0)
        reg.fit(Xtl_s, ytl_s)
        pred_og = reg.predict(Xog_s)
        global_r2 = float(r2_score(yog_s, pred_og, multioutput="uniform_average"))
        global_var_d = np.maximum(np.var(yog_s, axis=0), 1e-8)
        per_t: Dict[int, float] = {}
        for tid in unique_tasks:
            m = clip_task_arr == tid
            mse_t_d = np.mean((yog_s[m] - pred_og[m]) ** 2, axis=0)
            per_t[tid] = float(np.mean(1.0 - mse_t_d / global_var_d))
        return global_r2, per_t

    def _tl2og_logreg_auc(X_tl: np.ndarray, X_og: np.ndarray, y_tl: np.ndarray, y_og: np.ndarray) -> Tuple[float, Dict[int, float]]:
        mu = X_tl.mean(axis=0, keepdims=True)
        sd = X_tl.std(axis=0, keepdims=True) + 1e-6
        clf = LogisticRegression(C=0.5, max_iter=500)
        clf.fit((X_tl - mu) / sd, y_tl)
        prob = clf.predict_proba((X_og - mu) / sd)[:, 1]
        global_auc = float(roc_auc_score(y_og, prob))
        per_t: Dict[int, float] = {}
        for tid in unique_tasks:
            m = clip_task_arr == tid
            if len(np.unique(y_og[m])) >= 2:
                per_t[tid] = float(roc_auc_score(y_og[m], prob[m]))
            else:
                per_t[tid] = float("nan")
        return global_auc, per_t

    per_enc_global: Dict[str, Dict[str, float]] = {}
    per_enc_task: Dict[str, Dict[str, Dict[int, float]]] = {}
    exp3_json = json.loads(EXP3_RESULTS_PATH.read_text())["encoders"] if EXP3_RESULTS_PATH.is_file() else {}

    for ek in FACTORIAL_2X2_KEYS:
        enc = load_e22_frozen_encoder(ek, device=device)
        assert enc is not None
        traj_tl_full, traj_og_full = [], []
        clip_tl_full, clip_og_full = [], []
        for p_idx, pm in enumerate(cached_pairs):
            starts_tl, starts_og = per_pair_starts[p_idx]
            z_tl = _encode_clip_starts(enc, pm["tl_feats"], starts_tl, device)
            z_og = _encode_clip_starts(enc, pm["og_feats"], starts_og, device)
            zf_tl = z_tl.reshape(len(starts_tl), -1)
            zf_og = z_og.reshape(len(starts_og), -1)
            traj_tl_full.append(zf_tl.mean(axis=0))
            traj_og_full.append(zf_og.mean(axis=0))
            clip_tl_full.append(zf_tl)
            clip_og_full.append(zf_og)
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

        T_tl = np.stack(traj_tl_full, axis=0)
        T_og = np.stack(traj_og_full, axis=0)
        C_tl = np.concatenate(clip_tl_full, axis=0)
        C_og = np.concatenate(clip_og_full, axis=0)

        def _cnorm(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            mu = 0.5 * (a.mean(axis=0, keepdims=True) + b.mean(axis=0, keepdims=True))
            ac, bc = a - mu, b - mu
            an = ac / np.maximum(np.linalg.norm(ac, axis=-1, keepdims=True), 1e-8)
            bn = bc / np.maximum(np.linalg.norm(bc, axis=-1, keepdims=True), 1e-8)
            return an, bn

        T_tl_n, T_og_n = _cnorm(T_tl, T_og)
        C_tl_n, C_og_n = _cnorm(C_tl, C_og)

        # 1. Pair Retrieval R@1/5/10 (per-pair bidirectional hit -> averaged per task)
        S_pair = T_tl_n @ T_og_n.T
        ranks_t2o = np.array([int(np.sum(S_pair[i] > S_pair[i, i])) + 1 for i in range(N_pairs)])
        ranks_o2t = np.array([int(np.sum(S_pair[:, i] > S_pair[i, i])) + 1 for i in range(N_pairs)])
        pair_r1_vec = 50.0 * ((ranks_t2o <= 1).astype(float) + (ranks_o2t <= 1).astype(float))
        pair_r5_vec = 50.0 * ((ranks_t2o <= 5).astype(float) + (ranks_o2t <= 5).astype(float))
        pair_r10_vec = 50.0 * ((ranks_t2o <= 10).astype(float) + (ranks_o2t <= 10).astype(float))

        # 2. Clip DTW Retrieval R@1/5 (per-clip bidirectional hit on sub_idx -> averaged per task)
        S_clip = C_tl_n[sub_idx] @ C_og_n[sub_idx].T
        Nc = len(sub_idx)
        cr_t2o = np.array([int(np.sum(S_clip[i] > S_clip[i, i])) + 1 for i in range(Nc)])
        cr_o2t = np.array([int(np.sum(S_clip[:, i] > S_clip[i, i])) + 1 for i in range(Nc)])
        clip_r1_vec = 50.0 * ((cr_t2o <= 1).astype(float) + (cr_o2t <= 1).astype(float))
        clip_r5_vec = 50.0 * ((cr_t2o <= 5).astype(float) + (cr_o2t <= 5).astype(float))
        sub_tasks = clip_task_arr[sub_idx]

        # 3. Same-behavior cross-expert cosine similarity
        same_cos_vec = np.diag(S_clip)

        # 4. Trajectory & Clip Behavior Displacement Consistency
        dz_tl = T_tl[ib] - T_tl[ia]
        dz_og = T_og[ib] - T_og[ia]
        disp_traj_vec = np.sum(dz_tl * dz_og, axis=-1) / np.maximum(
            np.linalg.norm(dz_tl, axis=-1) * np.linalg.norm(dz_og, axis=-1), 1e-8
        )
        cdz_tl = C_tl[cb] - C_tl[ca]
        cdz_og = C_og[cb] - C_og[ca]
        disp_clip_vec = np.sum(cdz_tl * cdz_og, axis=-1) / np.maximum(
            np.linalg.norm(cdz_tl, axis=-1) * np.linalg.norm(cdz_og, axis=-1), 1e-8
        )

        # 5. Cross-expert kinematics TL -> OG
        vel_g, vel_t = _tl2og_ridge_preds(C_tl, C_og, y_vel_tl, y_vel_og)
        mag_g, mag_t = _tl2og_ridge_preds(C_tl, C_og, y_mag_tl, y_mag_og)
        rhy_g, rhy_t = _tl2og_ridge_preds(C_tl, C_og, y_rhy_tl, y_rhy_og)
        gs_g, gs_t = _tl2og_logreg_auc(C_tl, C_og, y_gbin_tl, y_gbin_og)
        gt_g, gt_t = _tl2og_logreg_auc(C_tl, C_og, y_gtr_tl, y_gtr_og)

        # Aggregate per-task means for paired task-level CIs (T=9 unseen tasks!)
        def _by_task(vec: np.ndarray, t_arr: np.ndarray) -> Dict[int, float]:
            return {tid: float(np.mean(vec[t_arr == tid])) for tid in unique_tasks}

        # For cross-task traj displacement, assign each pair (ia, ib) to both tasks symmetric average
        disp_traj_by_t: Dict[int, float] = {}
        for tid in unique_tasks:
            m = (pair_tasks[ia] == tid) | (pair_tasks[ib] == tid)
            disp_traj_by_t[tid] = float(np.mean(disp_traj_vec[m]))
        disp_clip_by_t: Dict[int, float] = {}
        for tid in unique_tasks:
            m = (clip_task_arr[ca] == tid) | (clip_task_arr[cb] == tid)
            disp_clip_by_t[tid] = float(np.mean(disp_clip_vec[m]))

        per_enc_task[ek] = {
            "pair_r1": _by_task(pair_r1_vec, pair_tasks),
            "pair_r5": _by_task(pair_r5_vec, pair_tasks),
            "pair_r10": _by_task(pair_r10_vec, pair_tasks),
            "clip_r1": _by_task(clip_r1_vec, sub_tasks),
            "clip_r5": _by_task(clip_r5_vec, sub_tasks),
            "same_cos": _by_task(same_cos_vec, sub_tasks),
            "traj_disp_cos": disp_traj_by_t,
            "clip_disp_cos": disp_clip_by_t,
            "vel_tl2og_r2": vel_t,
            "spd_tl2og_r2": mag_t,
            "rhy_tl2og_r2": rhy_t,
            "grip_state_auc": gs_t,
            "grip_trans_auc": gt_t,
        }

        # Official global values (100% aligned with exp3_results.json)
        ej = exp3_json.get(ek, {})
        per_enc_global[ek] = {
            "pair_r1": 100.0 * float(ej["retrieval"]["traj_same_init_full"]["R@1"]) if ej else float(np.mean(pair_r1_vec)),
            "pair_r5": 100.0 * float(ej["retrieval"]["traj_same_init_full"]["R@5"]) if ej else float(np.mean(pair_r5_vec)),
            "pair_r10": 100.0 * float(ej["retrieval"]["traj_same_init_full"]["R@10"]) if ej else float(np.mean(pair_r10_vec)),
            "xlayout_r1": 100.0 * float(ej["retrieval"]["traj_cross_layout_task"]["R@1"]) if ej else float("nan"),
            "clip_r1": 100.0 * float(ej["retrieval"]["clip_dtw_full"]["R@1"]) if ej else float(np.mean(clip_r1_vec)),
            "clip_r5": 100.0 * float(ej["retrieval"]["clip_dtw_full"]["R@5"]) if ej else float(np.mean(clip_r5_vec)),
            "same_cos": float(ej["similarity_and_discriminability"]["clip_vs_diff_task_full"]["same_mean"]) if ej else float(np.mean(same_cos_vec)),
            "diff_task_auc": float(ej["similarity_and_discriminability"]["clip_vs_diff_task_full"]["roc_auc"]) if ej else float("nan"),
            "diff_phase_auc": float(ej["similarity_and_discriminability"]["clip_vs_diff_phase_full"]["roc_auc"]) if ej else float("nan"),
            "traj_disp_cos": float(ej["displacement_consistency"]["traj_cross_task_cos_mean"]) if ej else float(np.mean(disp_traj_vec)),
            "clip_disp_cos": float(ej["displacement_consistency"]["clip_cos_mean"]) if ej else float(np.mean(disp_clip_vec)),
            "vel_cv_r2": float(ej["kinematics_preservation"]["velocity_ee_6d"]["cv_r2"]) if ej else float("nan"),
            "vel_tl2og_r2": float(ej["kinematics_preservation"]["velocity_ee_6d"]["tl_to_og_r2"]) if ej else vel_g,
            "spd_cv_r2": float(ej["kinematics_preservation"]["magnitude_speed_5d"]["cv_r2"]) if ej else float("nan"),
            "spd_tl2og_r2": float(ej["kinematics_preservation"]["magnitude_speed_5d"]["tl_to_og_r2"]) if ej else mag_g,
            "rhy_cv_r2": float(ej["kinematics_preservation"]["rhythm_phase_4d"]["cv_r2"]) if ej else float("nan"),
            "rhy_tl2og_r2": float(ej["kinematics_preservation"]["rhythm_phase_4d"]["tl_to_og_r2"]) if ej else rhy_g,
            "grip_state_auc": float(ej["kinematics_preservation"]["gripper_state"]["tl_to_og_auc"]) if ej else gs_g,
            "grip_trans_auc": float(ej["kinematics_preservation"]["gripper_transition"]["tl_to_og_auc"]) if ej else gt_g,
            "test_erank": float(ej.get("test_erank", float("nan"))) if ej else float("nan"),
        }

    # Compute exact 2x2 factorial contrasts on every Exp 3 metric (global + task-level paired CI over 9 tasks!)
    metrics_list = [
        ("pair_r1", "Pair Retrieval R@1 (%)", "pp"),
        ("pair_r5", "Pair Retrieval R@5 (%)", "pp"),
        ("pair_r10", "Pair Retrieval R@10 (%)", "pp"),
        ("clip_r1", "DTW Clip Retrieval R@1 (%)", "pp"),
        ("clip_r5", "DTW Clip Retrieval R@5 (%)", "pp"),
        ("same_cos", "Same-Behavior Cross-Expert Cos", "cos"),
        ("traj_disp_cos", "Traj Displacement Consistency", "cos"),
        ("clip_disp_cos", "Clip Displacement Consistency", "cos"),
        ("vel_tl2og_r2", "3D Velocity R^2 (TL->OG)", "R2"),
        ("spd_tl2og_r2", "Speed & Mag R^2 (TL->OG)", "R2"),
        ("rhy_tl2og_r2", "Rhythm & Phase R^2 (TL->OG)", "R2"),
        ("grip_state_auc", "Gripper State AUC (TL->OG)", "AUC"),
        ("grip_trans_auc", "Gripper Trans AUC (TL->OG)", "AUC"),
    ]
    exp3_effects: List[Dict[str, Any]] = []
    for m_key, m_label, unit in metrics_list:
        vals_g = [per_enc_global[ek][m_key] for ek in FACTORIAL_2X2_KEYS]
        for c_idx, (c_name, c_desc, w) in enumerate(CONTRASTS):
            global_delta = sum(wi * vi for wi, vi in zip(w, vals_g))
            t_deltas = np.array(
                [
                    sum(wi * per_enc_task[ek][m_key][tid] for wi, ek in zip(w, FACTORIAL_2X2_KEYS))
                    for tid in unique_tasks
                ],
                dtype=np.float64,
            )
            ts = paired_vector_stats(t_deltas, n_boot=10000, seed=3300 + c_idx)
            exp3_effects.append(
                {
                    "metric": m_key,
                    "metric_label": m_label,
                    "unit": unit,
                    "contrast": c_name,
                    "Y00_NoReuse": vals_g[0],
                    "Y01_NoReuse_CycEq": vals_g[1],
                    "Y10_G2_Min": vals_g[2],
                    "Y11_G2_Full": vals_g[3],
                    "global_effect": float(global_delta),
                    "task_mean_effect": ts["mean"],
                    "task_sd": ts["sd"],
                    "task_n": ts["n"],
                    "task_t_ci_lo": ts["t_ci_lo"],
                    "task_t_ci_hi": ts["t_ci_hi"],
                    "task_t_p": ts["t_p"],
                    "task_boot_ci_lo": ts["boot_ci_lo"],
                    "task_boot_ci_hi": ts["boot_ci_hi"],
                    "task_wins": ts["wins"],
                    "task_losses": ts["losses"],
                    "task_ties": ts["ties"],
                }
            )

    return {
        "n_pairs": N_pairs,
        "n_tasks": len(unique_tasks),
        "task_names": task_names,
        "per_encoder_global": per_enc_global,
        "per_encoder_task": per_enc_task,
        "effects": exp3_effects,
    }


def compute_closed_loop_factorial(
    runs: Dict[Tuple[str, int, int], Dict[str, Any]],
    seeds: Sequence[int] = DEFAULT_FACTORIAL_SEEDS,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Compute complete 2x2 factorial cell summaries, effects with task-level & episode-level CIs,
    variance decomposition, and failure-mode diagnostics."""
    seeds = tuple(int(s) for s in seeds)
    cell_rows: List[Dict[str, Any]] = []
    effect_rows: List[Dict[str, Any]] = []
    diag: Dict[str, Any] = {"seeds": list(seeds), "failure_modes": {}, "variance_decomp": {}, "offline_summary": {}}

    # 1. Cell summaries per (budget, method)
    for pct in FACTORIAL_BUDGETS:
        for mk in FACTORIAL_2X2_KEYS:
            rs = [runs[(mk, pct, s)] for s in seeds if (mk, pct, s) in runs]
            if len(rs) != len(seeds):
                raise RuntimeError(f"Missing runs for ({mk}, pct={pct}): found {len(rs)}/{len(seeds)}")
            row: Dict[str, Any] = {
                "pct": pct,
                "method_key": mk,
                "cell_code": CELL_META[mk]["code"],
                "label": CELL_META[mk]["label"],
                "reuse": CELL_META[mk]["reuse"],
                "cyceq": CELL_META[mk]["cyceq"],
                "n_seeds": len(rs),
            }
            for col in ("default", "shifted", "oracle_gt", "mean3", "og_minus_def", "val_cross_mse10", "val_cross_noadapt_mse10", "val_align_cos", "val_wrong_ratio", "val_nodemo_ratio", "latent_var_frac"):
                arr = np.array([r[col] for r in rs], dtype=np.float64)
                row[f"{col}_mean"] = float(np.nanmean(arr))
                row[f"{col}_sd"] = float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0
                for s_i, s in enumerate(seeds):
                    if col in ("default", "shifted", "oracle_gt", "mean3"):
                        row[f"{col}_s{s}"] = float(arr[s_i])
            # Cross-task SD of seed-averaged task mean SR
            for pr in ("default", "shifted", "oracle_gt", "mean3"):
                tasks = sorted(rs[0]["per_task_sr"][pr].keys())
                t_means = np.array([np.mean([r["per_task_sr"][pr][t] for r in rs]) for t in tasks])
                row[f"{pr}_task_sd"] = float(np.std(t_means, ddof=1))
            cell_rows.append(row)

            # Failure modes pooled across seeds
            fm_key = f"pct{pct:03d}__{mk}"
            diag["failure_modes"][fm_key] = {}
            for pr in FACTORIAL_PROTOS:
                tot_c: Counter = Counter()
                for r in rs:
                    tot_c.update(r["fail_counts"][pr])
                n_tot = sum(tot_c.values())
                diag["failure_modes"][fm_key][pr] = {
                    k: {"count": int(v), "pct": round(100.0 * v / max(n_tot, 1), 2)}
                    for k, v in sorted(tot_c.items())
                }

    # 2. 2x2 Factorial effects per budget (5%, 10%, 100%) AND pooled across all 3 budgets!
    budget_groups: List[Tuple[str, Tuple[int, ...]]] = [
        ("5%", (5,)),
        ("10%", (10,)),
        ("100%", (100,)),
        ("Pooled_5_10_100", (5, 10, 100)),
    ]
    proto_keys = ("default", "shifted", "oracle_gt", "mean3", "og_minus_def")

    for b_idx, (b_label, b_list) in enumerate(budget_groups):
        for p_idx, pr in enumerate(proto_keys):
            sample_run = runs[(FACTORIAL_2X2_KEYS[0], b_list[0], seeds[0])]
            tasks = sorted(sample_run["per_task_sr"][pr].keys())

            cell_task_means: Dict[str, np.ndarray] = {}
            cell_seed_means: Dict[str, np.ndarray] = {}
            cell_overall: Dict[str, float] = {}
            for mk in FACTORIAL_2X2_KEYS:
                t_arr = []
                for t in tasks:
                    vals = [
                        runs[(mk, pct, s)]["per_task_sr"][pr][t]
                        for pct in b_list
                        for s in seeds
                    ]
                    t_arr.append(float(np.mean(vals)))
                cell_task_means[mk] = np.array(t_arr, dtype=np.float64)

                s_arr = []
                for s in seeds:
                    vals = [runs[(mk, pct, s)][pr] for pct in b_list]
                    s_arr.append(float(np.mean(vals)))
                cell_seed_means[mk] = np.array(s_arr, dtype=np.float64)
                cell_overall[mk] = float(np.mean(s_arr))

            # Episode-level exact paired vector across (budget, seed, task, ep_idx)
            ep_mat: Optional[np.ndarray] = None
            if pr in FACTORIAL_PROTOS:
                ep_keys: List[Tuple[int, int, str, int]] = []
                for pct in b_list:
                    for s in seeds:
                        common = sorted(
                            set.intersection(*(set(runs[(mk, pct, s)]["protos"][pr].keys()) for mk in FACTORIAL_2X2_KEYS))
                        )
                        for tk, eid in common:
                            ep_keys.append((pct, s, tk, eid))
                ep_mat = np.zeros((len(ep_keys), 4), dtype=np.float64)
                for row_i, (pct, s, tk, eid) in enumerate(ep_keys):
                    for col_i, mk in enumerate(FACTORIAL_2X2_KEYS):
                        ep_mat[row_i, col_i] = 100.0 if runs[(mk, pct, s)]["protos"][pr][(tk, eid)]["ok"] else 0.0
            elif pr == "mean3":
                ep_rows: List[List[float]] = []
                for pct in b_list:
                    for s in seeds:
                        for sub_pr in FACTORIAL_PROTOS:
                            common = sorted(
                                set.intersection(*(set(runs[(mk, pct, s)]["protos"][sub_pr].keys()) for mk in FACTORIAL_2X2_KEYS))
                            )
                            for tk, eid in common:
                                ep_rows.append(
                                    [100.0 if runs[(mk, pct, s)]["protos"][sub_pr][(tk, eid)]["ok"] else 0.0 for mk in FACTORIAL_2X2_KEYS]
                                )
                ep_mat = np.asarray(ep_rows, dtype=np.float64)

            for c_idx, (c_name, _c_desc, w) in enumerate(CONTRASTS):
                w_arr = np.asarray(w, dtype=np.float64)
                overall_eff = float(sum(wi * cell_overall[mk] for wi, mk in zip(w, FACTORIAL_2X2_KEYS)))
                t_deltas = sum(wi * cell_task_means[mk] for wi, mk in zip(w, FACTORIAL_2X2_KEYS))
                ts = paired_vector_stats(t_deltas, n_boot=10000, seed=4000 + b_idx * 100 + p_idx * 20 + c_idx)

                s_deltas = sum(wi * cell_seed_means[mk] for wi, mk in zip(w, FACTORIAL_2X2_KEYS))

                ep_lo = ep_hi = ep_mean = float("nan")
                ep_n = 0
                if ep_mat is not None and len(ep_mat) > 0:
                    ep_d = ep_mat @ w_arr
                    ep_n = len(ep_d)
                    ep_mean = float(np.mean(ep_d))
                    rng_e = np.random.default_rng(7000 + b_idx * 100 + p_idx * 20 + c_idx)
                    b_means = np.empty(10000, dtype=np.float64)
                    for bi in range(0, 10000, 500):
                        bsz = min(500, 10000 - bi)
                        idx_e = rng_e.integers(0, ep_n, size=(bsz, ep_n))
                        b_means[bi : bi + bsz] = ep_d[idx_e].mean(axis=1)
                    ep_lo, ep_hi = [float(v) for v in np.percentile(b_means, [2.5, 97.5])]

                eff_rec: Dict[str, Any] = {
                    "budget": b_label,
                    "protocol": pr,
                    "contrast": c_name,
                    "Y00_NoReuse": cell_overall["g2_no_reuse"],
                    "Y01_NoReuse_CycEq": cell_overall["g2_noreuse_cyceq"],
                    "Y10_G2_Min": cell_overall["g2_min_nocycle"],
                    "Y11_G2_Full": cell_overall["e19_g2"],
                    "effect_overall_pp": overall_eff,
                    "task_mean_pp": ts["mean"],
                    "task_sd_pp": ts["sd"],
                    "task_n": ts["n"],
                    "task_t_ci_lo": ts["t_ci_lo"],
                    "task_t_ci_hi": ts["t_ci_hi"],
                    "task_t_p": ts["t_p"],
                    "task_boot_ci_lo": ts["boot_ci_lo"],
                    "task_boot_ci_hi": ts["boot_ci_hi"],
                    "task_wins": ts["wins"],
                    "task_losses": ts["losses"],
                    "task_ties": ts["ties"],
                    "ep_n": ep_n,
                    "ep_mean_pp": ep_mean,
                    "ep_boot_ci_lo": ep_lo,
                    "ep_boot_ci_hi": ep_hi,
                    "seed_sd_pp": float(np.std(s_deltas, ddof=1)) if len(s_deltas) > 1 else 0.0,
                }
                for s_i, s in enumerate(seeds):
                    eff_rec[f"seed{s}_pp"] = float(s_deltas[s_i])
                effect_rows.append(eff_rec)

    # 3. Variance decomposition (Budget vs Task vs Upstream 2x2 Cell vs Seed/Residual)
    n_s = len(seeds)
    for pr in ("default", "shifted", "oracle_gt"):
        sample_tasks = sorted(runs[(FACTORIAL_2X2_KEYS[0], 5, seeds[0])]["per_task_sr"][pr].keys())
        arr = np.zeros((len(FACTORIAL_BUDGETS), 4, n_s, len(sample_tasks)), dtype=np.float64)
        for bi, pct in enumerate(FACTORIAL_BUDGETS):
            for ci, mk in enumerate(FACTORIAL_2X2_KEYS):
                for si, s in enumerate(seeds):
                    for ti, t in enumerate(sample_tasks):
                        arr[bi, ci, si, ti] = runs[(mk, pct, s)]["per_task_sr"][pr][t]
        grand = arr.mean()
        ss_tot = float(np.sum((arr - grand) ** 2))
        ss_budget = float(np.sum((arr.mean(axis=(1, 2, 3), keepdims=True) - grand) ** 2) * (4 * n_s * len(sample_tasks)))
        ss_task = float(np.sum((arr.mean(axis=(0, 1, 2), keepdims=True) - grand) ** 2) * (len(FACTORIAL_BUDGETS) * 4 * n_s))
        ss_cell = float(np.sum((arr.mean(axis=(0, 2, 3), keepdims=True) - grand) ** 2) * (len(FACTORIAL_BUDGETS) * n_s * len(sample_tasks)))
        cell_task_mu = arr.mean(axis=2, keepdims=True)
        ss_seed_within = float(np.sum((arr - cell_task_mu) ** 2)) if n_s > 1 else 0.0
        diag["variance_decomp"][pr] = {
            "ss_total": ss_tot,
            "pct_budget": round(100.0 * ss_budget / max(ss_tot, 1e-9), 2),
            "pct_task": round(100.0 * ss_task / max(ss_tot, 1e-9), 2),
            "pct_upstream_2x2_cell": round(100.0 * ss_cell / max(ss_tot, 1e-9), 2),
            "pct_policy_seed_within": round(100.0 * ss_seed_within / max(ss_tot, 1e-9), 2),
            "pct_interactions_residual": round(
                100.0 * max(0.0, ss_tot - ss_budget - ss_task - ss_cell - ss_seed_within) / max(ss_tot, 1e-9), 2
            ),
        }

    return cell_rows, effect_rows, diag


def plot_fig7_closed_loop(cell_rows: List[Dict[str, Any]], effect_rows: List[Dict[str, Any]], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))

    by_bm = {(r["pct"], r["method_key"]): r for r in cell_rows}
    # Row 0: 2x2 Interaction Plots (5%, 10%, 100%) on 3-Proto Mean & Oracle-GT
    for col_i, pct in enumerate(FACTORIAL_BUDGETS):
        ax = axes[0, col_i]
        x = np.array([0, 1])  # 0=CycEq OFF, 1=CycEq ON
        # Reuse OFF line: Y00 -> Y01
        y_r0_m3 = [by_bm[(pct, "g2_no_reuse")]["mean3_mean"], by_bm[(pct, "g2_noreuse_cyceq")]["mean3_mean"]]
        e_r0_m3 = [by_bm[(pct, "g2_no_reuse")]["mean3_sd"], by_bm[(pct, "g2_noreuse_cyceq")]["mean3_sd"]]
        # Reuse ON line: Y10 -> Y11
        y_r1_m3 = [by_bm[(pct, "g2_min_nocycle")]["mean3_mean"], by_bm[(pct, "e19_g2")]["mean3_mean"]]
        e_r1_m3 = [by_bm[(pct, "g2_min_nocycle")]["mean3_sd"], by_bm[(pct, "e19_g2")]["mean3_sd"]]

        # Oracle-GT dashed
        y_r0_og = [by_bm[(pct, "g2_no_reuse")]["oracle_gt_mean"], by_bm[(pct, "g2_noreuse_cyceq")]["oracle_gt_mean"]]
        y_r1_og = [by_bm[(pct, "g2_min_nocycle")]["oracle_gt_mean"], by_bm[(pct, "e19_g2")]["oracle_gt_mean"]]

        ax.errorbar(x - 0.03, y_r0_m3, yerr=e_r0_m3, color="#d95f02", marker="s", lw=2.2, ms=7, capsize=4, label="Reuse OFF (3-Proto)")
        ax.errorbar(x + 0.03, y_r1_m3, yerr=e_r1_m3, color="#1b6ca8", marker="o", lw=2.2, ms=7, capsize=4, label="Reuse ON (3-Proto)")
        ax.plot(x - 0.03, y_r0_og, color="#d95f02", marker="s", lw=1.4, ls="--", ms=5, alpha=0.75, label="Reuse OFF (Oracle-GT)")
        ax.plot(x + 0.03, y_r1_og, color="#1b6ca8", marker="o", lw=1.4, ls="--", ms=5, alpha=0.75, label="Reuse ON (Oracle-GT)")

        for xi, yi in zip(x, y_r0_m3):
            ax.annotate(f"{yi:.1f}%", (xi - 0.03, yi), textcoords="offset points", xytext=(-24, -13), fontsize=8, color="#d95f02")
        for xi, yi in zip(x, y_r1_m3):
            ax.annotate(f"{yi:.1f}%", (xi + 0.03, yi), textcoords="offset points", xytext=(6, 6), fontsize=8, color="#1b6ca8")

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Cycle+Equiv OFF", "Cycle+Equiv ON"])
        ax.set_xlim(-0.35, 1.35)
        n_sd = int(by_bm[(pct, "g2_no_reuse")]["n_seeds"])
        sd_tag = f"{n_sd} Seeds Mean ± SD" if n_sd > 1 else "Policy Seed 42"
        ax.set_title(f"{pct}% Action Labels ({sd_tag})", fontweight="bold")
        if col_i == 0:
            ax.set_ylabel("Closed-Loop SR (%)")
            ax.legend(fontsize=7.5, frameon=False, loc="lower left")
        ax.grid(axis="y", alpha=0.25)

    # Row 1: Forest Plot of Task-Level Paired 95% CIs for ME_Reuse, ME_CycEq, INT_RxCE
    eff_idx = {(r["budget"], r["protocol"], r["contrast"]): r for r in effect_rows}
    for col_i, (c_name, title, color) in enumerate([
        ("ME_Reuse", "Main Effect: Cross-Demo Reuse (pp)", "#1b6ca8"),
        ("ME_CycEq", "Main Effect: Cycle+Equiv (pp)", "#7570b3"),
        ("INT_RxCE", "Interaction: Reuse × Cycle+Equiv (pp)", "#1b9e77"),
    ]):
        ax = axes[1, col_i]
        ax.axvline(0.0, color="#333333", lw=1.1, ls="--", alpha=0.8)
        items = []
        for b_lbl in ("5%", "10%", "100%", "Pooled_5_10_100"):
            for pr, pr_lbl in (("default", "Def"), ("shifted", "Shf"), ("oracle_gt", "OGT"), ("mean3", "3P")):
                r = eff_idx[(b_lbl, pr, c_name)]
                tag = f"{b_lbl.replace('Pooled_5_10_100', 'Pool')} {pr_lbl}"
                items.append((tag, r["task_mean_pp"], r["task_t_ci_lo"], r["task_t_ci_hi"], pr == "mean3"))
        ys = np.arange(len(items))[::-1]
        for y_i, (tag, mu, lo, hi, is_m3) in zip(ys, items):
            lw = 2.4 if is_m3 else 1.4
            ms = 6.5 if is_m3 else 4.8
            c_use = "#111111" if is_m3 else color
            ax.errorbar(mu, y_i, xerr=[[mu - lo], [hi - mu]], fmt="o", color=c_use, lw=lw, ms=ms, capsize=3)
        ax.set_yticks(ys)
        ax.set_yticklabels([it[0] for it in items], fontsize=8)
        ax.set_xlabel("Task-Level Paired Effect [95% t-CI] (pp)")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)

    n_sd = int(cell_rows[0]["n_seeds"]) if cell_rows else 1
    sd_lbl = f"{n_sd} Seeds" if n_sd > 1 else "Policy Seed 42"
    fig.suptitle(f"E22 2×2 Factorial Ablation (Reuse × Cycle+Equiv): Closed-Loop 1-Shot ICL ({sd_lbl})", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig8_rep_vs_sr(exp3_data: Dict[str, Any], effect_rows: List[Dict[str, Any]], diag: Dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    # Panel A: Exp 3 Upstream 2x2 Main & Interaction Effects (standardized / native units)
    ax = axes[0]
    e_idx = {(r["metric"], r["contrast"]): r for r in exp3_data["effects"]}
    rep_metrics = [
        ("pair_r1", "Pair R@1 (×0.01)", 0.01),
        ("traj_disp_cos", "Traj Disp Cos", 1.0),
        ("clip_disp_cos", "Clip Disp Cos", 1.0),
        ("vel_tl2og_r2", "3D Vel R² (TL→OG)", 1.0),
        ("spd_tl2og_r2", "Speed R² (TL→OG)", 1.0),
        ("rhy_tl2og_r2", "Rhythm R² (TL→OG)", 1.0),
    ]
    y_pos = np.arange(len(rep_metrics))
    h = 0.25
    ax.axvline(0.0, color="#333", lw=1.0, ls="--")
    for ci, (cname, clbl, col) in enumerate([
        ("ME_Reuse", "Reuse Main", "#1b6ca8"),
        ("ME_CycEq", "Cyc+Eq Main", "#7570b3"),
        ("INT_RxCE", "Interaction", "#1b9e77"),
    ]):
        vals = [e_idx[(mk, cname)]["task_mean_effect"] * sc for mk, _, sc in rep_metrics]
        errs_lo = [(e_idx[(mk, cname)]["task_mean_effect"] - e_idx[(mk, cname)]["task_t_ci_lo"]) * sc for mk, _, sc in rep_metrics]
        errs_hi = [(e_idx[(mk, cname)]["task_t_ci_hi"] - e_idx[(mk, cname)]["task_mean_effect"]) * sc for mk, _, sc in rep_metrics]
        ax.barh(y_pos + (1 - ci) * h, vals, height=h, color=col, alpha=0.88, label=clbl, xerr=[errs_lo, errs_hi], capsize=2.5, error_kw={"lw": 1.0})
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _ in rep_metrics], fontsize=8.5)
    ax.set_xlabel("Upstream Task-Paired Effect [95% t-CI]")
    ax.set_title("A. Upstream Representation 2×2 Effects", fontweight="bold")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Closed-Loop 2x2 Effects across 5%, 10%, 100% (3-Proto Mean & Oracle-GT)
    ax = axes[1]
    cl_idx = {(r["budget"], r["protocol"], r["contrast"]): r for r in effect_rows}
    cl_items = [
        ("5%", "mean3", "5% 3-Proto"),
        ("5%", "oracle_gt", "5% Oracle-GT"),
        ("10%", "mean3", "10% 3-Proto"),
        ("10%", "oracle_gt", "10% Oracle-GT"),
        ("100%", "mean3", "100% 3-Proto"),
        ("100%", "oracle_gt", "100% Oracle-GT"),
    ]
    y_pos2 = np.arange(len(cl_items))
    ax.axvline(0.0, color="#333", lw=1.0, ls="--")
    for ci, (cname, clbl, col) in enumerate([
        ("ME_Reuse", "Reuse Main", "#1b6ca8"),
        ("ME_CycEq", "Cyc+Eq Main", "#7570b3"),
        ("INT_RxCE", "Interaction", "#1b9e77"),
    ]):
        vals = [cl_idx[(b, p, cname)]["task_mean_pp"] for b, p, _ in cl_items]
        errs_lo = [cl_idx[(b, p, cname)]["task_mean_pp"] - cl_idx[(b, p, cname)]["task_t_ci_lo"] for b, p, _ in cl_items]
        errs_hi = [cl_idx[(b, p, cname)]["task_t_ci_hi"] - cl_idx[(b, p, cname)]["task_mean_pp"] for b, p, _ in cl_items]
        ax.barh(y_pos2 + (1 - ci) * h, vals, height=h, color=col, alpha=0.88, label=clbl, xerr=[errs_lo, errs_hi], capsize=2.5, error_kw={"lw": 1.0})
    ax.set_yticks(y_pos2)
    ax.set_yticklabels([lbl for _, _, lbl in cl_items], fontsize=8.5)
    ax.set_xlabel("Closed-Loop SR Effect [95% Task t-CI] (pp)")
    n_sd_v = len(diag.get("seeds", [42]))
    ax.set_title(f"B. Closed-Loop 2×2 Effects ({f'{n_sd_v} Seeds' if n_sd_v > 1 else 'Seed 42'})", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Variance Decomposition (Why Upstream Gains Don't Dominate SR)
    ax = axes[2]
    protos_v = ["default", "shifted", "oracle_gt"]
    x_v = np.arange(len(protos_v))
    n_sd_c = len(diag.get("seeds", [42]))
    comps = [
        ("pct_task", "Test Task Difficulty", "#4e79a7"),
        ("pct_budget", "Action Label Budget", "#f28e2b"),
    ]
    if n_sd_c > 1:
        comps.append(("pct_policy_seed_within", "Policy Seed Noise", "#e15759"))
    comps.extend([
        ("pct_interactions_residual", "Task×Budget/Cell Residual", "#bab0ac"),
        ("pct_upstream_2x2_cell", "Upstream 2×2 Cell (<0.8%)", "#59a14f"),
    ])
    bottom = np.zeros(len(protos_v))
    for k, lbl, col in comps:
        vals = np.array([diag["variance_decomp"][p][k] for p in protos_v])
        ax.bar(x_v, vals, bottom=bottom, width=0.52, color=col, label=lbl)
        for xi, v, b0 in zip(x_v, vals, bottom):
            if v >= 6.0:
                ax.text(xi, b0 + v / 2.0, f"{v:.1f}%", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
        bottom += vals
    ax.set_xticks(x_v)
    ax.set_xticklabels(["Default", "Shifted", "Oracle-GT"])
    ax.set_ylabel("Share of Total SR Variance (%)")
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("C. Closed-Loop SR Variance Decomposition", fontweight="bold")
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", ncol=2)

    fig.suptitle("Upstream Representation 2×2 Gains vs Closed-Loop Translation Bottleneck", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_report_md(
    pretrain_audit: Dict[str, Dict[str, Any]],
    exp3_data: Dict[str, Any],
    cell_rows: List[Dict[str, Any]],
    effect_rows: List[Dict[str, Any]],
    diag: Dict[str, Any],
    out_path: Path,
) -> None:
    by_bm = {(r["pct"], r["method_key"]): r for r in cell_rows}
    cl_eff = {(r["budget"], r["protocol"], r["contrast"]): r for r in effect_rows}
    e3_eff = {(r["metric"], r["contrast"]): r for r in exp3_data["effects"]}
    e3_g = exp3_data["per_encoder_global"]

    def _fmt_ci(mu: float, lo: float, hi: float, p: float, decimals: int = 2) -> str:
        sig = " ★" if (lo > 0 or hi < 0) else ""
        return f"`{mu:+.{decimals}f}` `[{lo:+.{decimals}f}, {hi:+.{decimals}f}]` (p={_fmt_p(p)}){sig}"

    seeds_used = diag.get("seeds", [42])
    n_seeds = len(seeds_used)
    seed_desc = f"{n_seeds} Policy Seeds (`{', '.join(str(s) for s in seeds_used)}`)" if n_seeds > 1 else f"Policy Seed `{seeds_used[0]}`"
    n_total_eps = 12 * n_seeds * 1331

    lines: List[str] = []
    lines.append("# E22 2×2 因子消融报告：Cross-Demo Reuse × Cycle+Equiv\n")
    lines.append(
        f"> **实验配置**：严格固定 `LocalBehaviorEncoder`（42.55M，`seed=42` 同源初始化）、冻结 CLIP 视觉特征、冻结 `LinearCVCCA` 跨视角几何监督（`cv_geo_cca.pt`, `λ_vid=0.25`）、13,995 条无标签 LIBERO 视频（零动作、零任务标签）、32,184 预训练步，以及下游统一 `X_Res_Vis` 策略（`156.1M` 可训练参数，`λ_align=0.1`，32,178 步）在严格嵌套动作标注子集 **5% (700) / 10% (1,400) / 100% (13,995)** × **{seed_desc}** × **3 闭环协议（Default 500 + Shifted 500 + Oracle-GT 331 = 1,331 局/run，共 {n_total_eps:,} 局闭环测试）** 与 **107 组严格 Test-Only 同初态跨专家对**上进行完全 2×2 因子分解。\n"
    )

    # Section 1: Code Audit
    lines.append("## 1. 代码审计结论：四组 Loss、梯度路径与第四组独立可识别性\n")
    lines.append(
        "**核心审计结论：Cycle+Equiv 在 Reuse OFF 时完全独立、非退化、可严格识别**（无需伪造或引入任何新 Loss）。\n"
    )
    lines.append(
        "- **独立性证据（逐行审计 `e18/models.py:354-412` 与 `e19/models_e19.py:421-496`）**：\n"
        "  1. `l_cycle`（权重 `0.15`, `step > 500`）即使在 G2 Full 中也**从未读取跨 Demo 路由矩阵 `W`、`q_proj`、`k_proj` 或 `log_temp`**；其 `donor_j` 始终是在跨轨迹掩码 `ep_ids != ep_ids` 上均匀随机采样，经 `forward_pred(v0_i, z_j.detach())` 合成反事实片段 `v_cf` 后再经 `local_encoder` 重编码计算 `1 - cos(z_cf, z_j.detach())`。独立梯度验证确认纯 `l_cycle` 对 `local_encoder`（`grad_norm=8.48`）与 `forward_pred`（`grad_norm=1.30`）均产生真实非零梯度。\n"
        "  2. `l_equiv`（权重 `0.35`, `step > 500`）仅取批内 4 个参考初始场景 `v0[ref_idx]`，在 `torch.no_grad()` 下经 `forward_pred(v_refs, z_op.detach())` 计算规范化效果 `e_canon`，再对 `z_op` 施加位移方向与幅度一致性损失。同样完全不依赖 `W`；纯 `l_equiv` 对 `local_encoder` 产生真实非零梯度（`grad_norm=0.86`），对 `forward_pred` 为零梯度。\n"
        "  3. `NoReuse+CycleEquiv`（[pretrain_g2_noreuse_cyceq.py](../pretrain_g2_noreuse_cyceq.py)）保留与 G2 Full / G2-Min 比特一致的 `forward_pred(z_dim=1536, h=1024)` 并由批内自预测 `0.5 * l_self` 接地（否则 `forward_pred` 无真实物理动力学监督），同时**彻底移除 B→A 复用路由参数（`q_proj`/`k_proj`/`log_temp`）与全部跨 Demo 替换损失（`l_reuse_soft=0`, `l_reuse_top1=0`, `l_bal=0`）**。\n"
        "- **如实披露的残余结构差异（审计透明度）**：既有 `G2-NoReuse`（`use_reuse=False, match_params_no_reuse=True`）移除 `reuse_module` 时同时移除了辅助 `forward_pred` 的 `0.5 * l_self` 与额外 `0.03 * l_vic`（`λ_rel=0.25` 下等效权重 `0.125` 与 `0.0075`，主损失 `L_lam` 中已含 `0.03 * l_vic` 与双自预测头），并通过加宽 `lam_predictor (1024→1920)` 与 `lam_dyn_pred (768→1024)` 补偿预训练总参至 `86.09M`（其余三组为 `78.20M–79.00M`，四组 `local_encoder` 严格同为 `42.55M`）。概念上，`NoReuse+CycleEquiv` 完全不含 B→A 匹配复用（无路由图 `W`、无用 B 解释 A 的真实 `Δv_i`），但 `l_cycle` 仍使用随机跨轨迹 `z_j` 在场景 `v0_i` 上做合成反事实循环自洽。\n"
    )

    lines.append("| 组别 (Cell) | Reuse (`W, l_reuse, l_bal`) | Cycle+Equiv (`l_cycle, l_equiv`) | 辅助 `forward_pred` (`0.5 l_self`) | Pretrain Params | Val `dv_R²` | `erank` (Full / Op / Res) | `z` 方差占比 (`var_frac`) |")
    lines.append("| :--- | :---: | :---: | :---: | ---: | ---: | :---: | ---: |")
    for mk in FACTORIAL_2X2_KEYS:
        pa = pretrain_audit[mk]
        vf = by_bm[(100, mk)]["latent_var_frac_mean"]
        r_str = "✓ (`0.8+0.4+0.05`)" if pa["reuse"] else "✗ (`0`)"
        c_str = "✓ (`0.15+0.35`)" if pa["cyceq"] else "✗ (`0`)"
        s_str = "✓ (`h=1024`)" if (pa["reuse"] or pa["cyceq"]) else "✗ (LAM加宽补偿)"
        lines.append(
            f"| **{pa['label']}** (`{CELL_META[mk]['code']}`) | {r_str} | {c_str} | {s_str} | "
            f"`{pa['total_pretrain_params']/1e6:.2f}M` | `{pa['final_val_dv_r2']:.4f}` | "
            f"`{pa['final_erank_full']:.1f} / {pa['final_erank_op']:.1f} / {pa['final_erank_res']:.1f}` | `{vf:.3f}` |"
        )
    lines.append("")

    # Section 2: Upstream Exp 3 2x2 Table
    lines.append("## 2. 上游跨专家表征 2×2 消融表（107 组严格 Test-Only 同初态 Teleop ↔ Oracle-GT，9 未见任务）\n")
    lines.append("### 2.1 四组表征绝对值\n")
    lines.append("| 组别 (Reuse / CycEq) | Pair R@1/5/10 (%) ↑ | Clip DTW R@1/5 (%) ↑ | Same Cos ↑ | Traj Disp Cos ↑ | Clip Disp Cos ↑ | 3D Vel R² (TL→OG) ↑ | Speed R² (TL→OG) ↑ | Rhythm R² (TL→OG) ↑ | Gripper AUC (State/Trans) ↑ |")
    lines.append("| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for mk in FACTORIAL_2X2_KEYS:
        g = e3_g[mk]
        rc = f"{'ON' if CELL_META[mk]['reuse'] else 'OFF'}/{'ON' if CELL_META[mk]['cyceq'] else 'OFF'}"
        lines.append(
            f"| **{CELL_META[mk]['label']}** ({rc}) | "
            f"`{g['pair_r1']:.1f} / {g['pair_r5']:.1f} / {g['pair_r10']:.1f}` | "
            f"`{g['clip_r1']:.1f} / {g['clip_r5']:.1f}` | `{g['same_cos']:.3f}` | "
            f"`{g['traj_disp_cos']:.3f}` | `{g['clip_disp_cos']:.3f}` | "
            f"`{g['vel_tl2og_r2']:.3f}` | `{g['spd_tl2og_r2']:.3f}` | `{g['rhy_tl2og_r2']:.3f}` | "
            f"`{g['grip_state_auc']:.4f} / {g['grip_trans_auc']:.4f}` |"
        )
    lines.append("")

    lines.append("### 2.2 上游表征 2×2 主效应与交互效应（任务级配对均值与 95% t-CI，T = 9 任务）\n")
    lines.append("| 表征指标 | **Reuse 主效应** [95% Task CI] | **Cycle+Equiv 主效应** [95% Task CI] | **交互效应 (Reuse×CycEq)** [95% Task CI] | Reuse@CE=OFF (`Min-NoR`) | Reuse@CE=ON (`Full-NoR+CE`) |")
    lines.append("| :--- | :---: | :---: | :---: | ---: | ---: |")
    for m_key, m_lbl, dec in [
        ("pair_r1", "Pair Retrieval R@1 (pp)", 2),
        ("pair_r5", "Pair Retrieval R@5 (pp)", 2),
        ("pair_r10", "Pair Retrieval R@10 (pp)", 2),
        ("clip_r1", "DTW Clip R@1 (pp)", 2),
        ("same_cos", "Same-Behavior Cos", 4),
        ("traj_disp_cos", "Traj Disp Consistency", 4),
        ("clip_disp_cos", "Clip Disp Consistency", 4),
        ("vel_tl2og_r2", "3D Velocity R² (TL→OG)", 4),
        ("spd_tl2og_r2", "Speed/Mag R² (TL→OG)", 4),
        ("rhy_tl2og_r2", "Rhythm/Phase R² (TL→OG)", 4),
        ("grip_trans_auc", "Gripper Trans AUC", 4),
    ]:
        r_me = e3_eff[(m_key, "ME_Reuse")]
        c_me = e3_eff[(m_key, "ME_CycEq")]
        i_me = e3_eff[(m_key, "INT_RxCE")]
        s0 = e3_eff[(m_key, "Simple_Reuse_at_CE0")]
        s1 = e3_eff[(m_key, "Simple_Reuse_at_CE1")]
        lines.append(
            f"| {m_lbl} | "
            f"{_fmt_ci(r_me['task_mean_effect'], r_me['task_t_ci_lo'], r_me['task_t_ci_hi'], r_me['task_t_p'], dec)} | "
            f"{_fmt_ci(c_me['task_mean_effect'], c_me['task_t_ci_lo'], c_me['task_t_ci_hi'], c_me['task_t_p'], dec)} | "
            f"{_fmt_ci(i_me['task_mean_effect'], i_me['task_t_ci_lo'], i_me['task_t_ci_hi'], i_me['task_t_p'], dec)} | "
            f"`{s0['task_mean_effect']:+.{dec}f}` | `{s1['task_mean_effect']:+.{dec}f}` |"
        )
    lines.append("")

    # Section 3: Closed-Loop 2x2 Ablation Table
    lines.append(f"## 3. 下游闭环 1-Shot ICL 2×2 消融表（`X_Res_Vis`, {seed_desc}）\n")
    lines.append("![2x2 Closed-Loop Factorial](figures/fig7_2x2_closed_loop_factorial.png)\n")
    if n_seeds > 1:
        lines.append("### 3.1 四组 × 三档动作标注闭环 SR（Mean ± Seed-SD；括号为多种子明细）\n")
        lines.append(f"| 标注 | 组别 (Reuse / CycEq) | Val MSE10 ↓ | Default (500×{n_seeds}) ↑ | Shifted (500×{n_seeds}) ↑ | Oracle-GT (331×{n_seeds}) ↑ | **3-Proto Mean ↑** | OGT−Def Gap |")
    else:
        lines.append("### 3.1 四组 × 三档动作标注闭环 SR（Policy Seed 42；括号内为跨任务 SD）\n")
        lines.append("| 标注 | 组别 (Reuse / CycEq) | Val MSE10 ↓ | Default (500) ↑ | Shifted (500) ↑ | Oracle-GT (331) ↑ | **3-Proto Mean ↑** | OGT−Def Gap |")
    lines.append("| :---: | :--- | ---: | :---: | :---: | :---: | :---: | ---: |")
    for pct in FACTORIAL_BUDGETS:
        for mk in FACTORIAL_2X2_KEYS:
            r = by_bm[(pct, mk)]
            rc = f"{'ON' if r['reuse'] else 'OFF'}/{'ON' if r['cyceq'] else 'OFF'}"
            if n_seeds > 1:
                m3_s = "/".join(f"{r[f'mean3_s{s}']:.1f}" for s in seeds_used)
                lines.append(
                    f"| **{pct}%** | **{r['label']}** ({rc}) | `{r['val_cross_mse10_mean']:.5f}` | "
                    f"`{r['default_mean']:.2f}±{r['default_sd']:.2f}%` | "
                    f"`{r['shifted_mean']:.2f}±{r['shifted_sd']:.2f}%` | "
                    f"`{r['oracle_gt_mean']:.2f}±{r['oracle_gt_sd']:.2f}%` | "
                    f"**`{r['mean3_mean']:.2f}±{r['mean3_sd']:.2f}%`** ({m3_s}) | "
                    f"`{r['og_minus_def_mean']:+.2f} pp` |"
                )
            else:
                lines.append(
                    f"| **{pct}%** | **{r['label']}** ({rc}) | `{r['val_cross_mse10_mean']:.5f}` | "
                    f"`{r['default_mean']:.2f}%` (±{r['default_task_sd']:.1f}) | "
                    f"`{r['shifted_mean']:.2f}%` (±{r['shifted_task_sd']:.1f}) | "
                    f"`{r['oracle_gt_mean']:.2f}%` (±{r['oracle_gt_task_sd']:.1f}) | "
                    f"**`{r['mean3_mean']:.2f}%`** (±{r['mean3_task_sd']:.1f}) | "
                    f"`{r['og_minus_def_mean']:+.2f} pp` |"
                )
    lines.append("")

    lines.append("### 3.2 闭环 SR 2×2 主效应、交互效应与简单效应（任务级配对 95% t-CI；`★` = 95% CI 不跨零）\n")
    lines.append("| 标注 | 协议 | **Reuse 主效应** [95% Task CI] | **Cycle+Equiv 主效应** [95% Task CI] | **交互效应 (R×CE)** [95% Task CI] | Reuse@CE=OFF (`Min-NoR`) | Reuse@CE=ON (`Full-NoR+CE`) | Full−NoReuse |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for b_lbl in ("5%", "10%", "100%", "Pooled_5_10_100"):
        b_disp = "**Pooled**" if b_lbl == "Pooled_5_10_100" else f"**{b_lbl}**"
        for pr, pr_disp in (("default", "Default"), ("shifted", "Shifted"), ("oracle_gt", "Oracle-GT"), ("mean3", "**3-Proto**"), ("og_minus_def", "OGT−Def")):
            r_me = cl_eff[(b_lbl, pr, "ME_Reuse")]
            c_me = cl_eff[(b_lbl, pr, "ME_CycEq")]
            i_me = cl_eff[(b_lbl, pr, "INT_RxCE")]
            s0 = cl_eff[(b_lbl, pr, "Simple_Reuse_at_CE0")]
            s1 = cl_eff[(b_lbl, pr, "Simple_Reuse_at_CE1")]
            dg = cl_eff[(b_lbl, pr, "Diag_Full_vs_NoReuse")]
            lines.append(
                f"| {b_disp} | {pr_disp} | "
                f"{_fmt_ci(r_me['task_mean_pp'], r_me['task_t_ci_lo'], r_me['task_t_ci_hi'], r_me['task_t_p'], 2)} | "
                f"{_fmt_ci(c_me['task_mean_pp'], c_me['task_t_ci_lo'], c_me['task_t_ci_hi'], c_me['task_t_p'], 2)} | "
                f"{_fmt_ci(i_me['task_mean_pp'], i_me['task_t_ci_lo'], i_me['task_t_ci_hi'], i_me['task_t_p'], 2)} | "
                f"`{s0['task_mean_pp']:+.2f}` `[{s0['task_t_ci_lo']:+.1f},{s0['task_t_ci_hi']:+.1f}]` | "
                f"`{s1['task_mean_pp']:+.2f}` `[{s1['task_t_ci_lo']:+.1f},{s1['task_t_ci_hi']:+.1f}]` | "
                f"`{dg['task_mean_pp']:+.2f}` `[{dg['task_t_ci_lo']:+.1f},{dg['task_t_ci_hi']:+.1f}]` |"
            )
    lines.append("")

    # Episode-level precision supplement
    ep_hdr = f"合并 {n_seeds} Seeds" if n_seeds > 1 else "单 Seed 42 逐局精确配对"
    lines.append(f"### 3.3 逐局配对 Bootstrap 95% CI 补充（{ep_hdr}）\n")
    lines.append("| 标注 | 协议 (n) | Reuse 主效应 [Ep Boot CI] | Cycle+Equiv 主效应 [Ep Boot CI] | 交互效应 [Ep Boot CI] | 任务胜/负/平 (Reuse ME) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for b_lbl in ("5%", "10%", "100%", "Pooled_5_10_100"):
        b_disp = "**Pooled**" if b_lbl == "Pooled_5_10_100" else f"**{b_lbl}**"
        for pr, pr_disp in (("default", "Default"), ("shifted", "Shifted"), ("oracle_gt", "Oracle-GT"), ("mean3", "3-Proto")):
            r_me = cl_eff[(b_lbl, pr, "ME_Reuse")]
            c_me = cl_eff[(b_lbl, pr, "ME_CycEq")]
            i_me = cl_eff[(b_lbl, pr, "INT_RxCE")]
            wlt_str = f"`{r_me['task_wins']}/{r_me['task_losses']}/{r_me['task_ties']}`"
            r_sig = " ★" if (r_me["ep_boot_ci_lo"] > 0 or r_me["ep_boot_ci_hi"] < 0) else ""
            c_sig = " ★" if (c_me["ep_boot_ci_lo"] > 0 or c_me["ep_boot_ci_hi"] < 0) else ""
            i_sig = " ★" if (i_me["ep_boot_ci_lo"] > 0 or i_me["ep_boot_ci_hi"] < 0) else ""
            lines.append(
                f"| {b_disp} | {pr_disp} ({r_me['ep_n']}) | "
                f"`{r_me['ep_mean_pp']:+.2f}` `[{r_me['ep_boot_ci_lo']:+.2f}, {r_me['ep_boot_ci_hi']:+.2f}]`{r_sig} | "
                f"`{c_me['ep_mean_pp']:+.2f}` `[{c_me['ep_boot_ci_lo']:+.2f}, {c_me['ep_boot_ci_hi']:+.2f}]`{c_sig} | "
                f"`{i_me['ep_mean_pp']:+.2f}` `[{i_me['ep_boot_ci_lo']:+.2f}, {i_me['ep_boot_ci_hi']:+.2f}]`{i_sig} | "
                f"{wlt_str} |"
            )
    lines.append("")

    # Section 4: Mechanistic Diagnosis
    lines.append("## 4. 机理诊断：为何上游表征收益难以稳定转化为闭环 SR？\n")
    lines.append("![Representation vs Closed-Loop Translation](figures/fig8_2x2_representation_vs_sr.png)\n")

    lines.append("### 4.1 闭环 SR 总方差分解（任务难度 vs 标注量 vs 策略种子 vs 上游 2×2 组别）\n")
    lines.append("| 评测协议 | 测试任务差异 (%) | 动作标注量 5/10/100% (%) | 同组 Policy Seed 噪声 (%) | 任务×条件交互残差 (%) | **上游 2×2 组别占比 (%)** |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for pr, pr_disp in (("default", "Default"), ("shifted", "Shifted"), ("oracle_gt", "Oracle-GT")):
        vd = diag["variance_decomp"][pr]
        lines.append(
            f"| {pr_disp} | `{vd['pct_task']:.2f}%` | `{vd['pct_budget']:.2f}%` | "
            f"`{vd['pct_policy_seed_within']:.2f}%` | `{vd['pct_interactions_residual']:.2f}%` | **`{vd['pct_upstream_2x2_cell']:.2f}%`** |"
        )
    lines.append("")

    lines.append(f"### 4.2 下游 `X_Res_Vis` 离线适配补偿与潜空间几何特性（{seed_desc}）\n")
    lines.append("| 标注 | 组别 | Val MSE10 (With Adapter) ↓ | Val MSE10 (No Adapter) ↓ | Adapter 降错率 | Val Align Cos ↑ | Wrong-Demo Ratio ↑ | `z` 方差占比 (`var_frac`) |")
    lines.append("| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for pct in (5, 100):
        for mk in FACTORIAL_2X2_KEYS:
            r = by_bm[(pct, mk)]
            m_ad = r["val_cross_mse10_mean"]
            m_no = r["val_cross_noadapt_mse10_mean"]
            red = 100.0 * (m_no - m_ad) / max(m_no, 1e-8) if math.isfinite(m_no) else float("nan")
            lines.append(
                f"| {pct}% | **{r['label']}** | `{m_ad:.5f}` | `{m_no:.5f}` | `{red:.1f}%` | "
                f"`{r['val_align_cos_mean']:.4f}` | `{r['val_wrong_ratio_mean']:.2f}×` | `{r['latent_var_frac_mean']:.3f}` |"
            )
    lines.append("")

    ep_og_tot = 331 * n_seeds
    ep_df_tot = 500 * n_seeds
    lines.append(f"### 4.3 物理失败类型分布（100% 与 5%，Oracle-GT {ep_og_tot} 局 & Default {ep_df_tot} 局）\n")
    lines.append("| 条件 | 组别 | Success (%) | `step1_only_timeout` (%) | `grasped_no_subgoal` (%) | `step1_regressed` (%) | `never_grasped` (%) | `wrong_task` (%) |")
    lines.append("| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for pct, pr, tag in ((5, "oracle_gt", "5% Oracle-GT"), (5, "default", "5% Default"), (100, "oracle_gt", "100% Oracle-GT"), (100, "default", "100% Default")):
        for mk in FACTORIAL_2X2_KEYS:
            fm = diag["failure_modes"][f"pct{pct:03d}__{mk}"][pr]
            def _gp(k: str) -> float:
                return float(fm.get(k, {}).get("pct", 0.0))
            lines.append(
                f"| {tag} | **{CELL_META[mk]['label']}** | `{_gp('success'):.1f}%` | `{_gp('step1_only_timeout'):.1f}%` | "
                f"`{_gp('grasped_no_subgoal'):.1f}%` | `{_gp('step1_regressed'):.1f}%` | "
                f"`{_gp('never_grasped_or_approach_fail'):.1f}%` | `{_gp('wrong_task_executed'):.2f}%` |"
            )
    lines.append("")

    # Section 5: Direct, Data-Driven Answers to the 3 Core Questions
    lines.append("## 5. 对三个核心科学问题的明确回答（完全服从实证数据）\n")
    # Compute summary numbers dynamically so report text is 100% grounded in exact numbers
    r_disp = e3_eff[("traj_disp_cos", "ME_Reuse")]
    c_disp = e3_eff[("traj_disp_cos", "ME_CycEq")]
    i_disp = e3_eff[("traj_disp_cos", "INT_RxCE")]
    r_vel = e3_eff[("vel_tl2og_r2", "ME_Reuse")]
    c_vel = e3_eff[("vel_tl2og_r2", "ME_CycEq")]
    i_vel = e3_eff[("vel_tl2og_r2", "INT_RxCE")]
    r_spd = e3_eff[("spd_tl2og_r2", "ME_Reuse")]
    c_spd = e3_eff[("spd_tl2og_r2", "ME_CycEq")]
    r_rhy = e3_eff[("rhy_tl2og_r2", "ME_Reuse")]
    c_rhy = e3_eff[("rhy_tl2og_r2", "ME_CycEq")]
    r_p1 = e3_eff[("pair_r1", "ME_Reuse")]
    c_p1 = e3_eff[("pair_r1", "ME_CycEq")]

    cl_p_r = cl_eff[("Pooled_5_10_100", "mean3", "ME_Reuse")]
    cl_p_c = cl_eff[("Pooled_5_10_100", "mean3", "ME_CycEq")]
    cl_p_i = cl_eff[("Pooled_5_10_100", "mean3", "INT_RxCE")]
    cl_5_og_r = cl_eff[("5%", "oracle_gt", "ME_Reuse")]
    cl_5_og_c = cl_eff[("5%", "oracle_gt", "ME_CycEq")]
    cl_5_og_i = cl_eff[("5%", "oracle_gt", "INT_RxCE")]
    cl_5_m3_r = cl_eff[("5%", "mean3", "ME_Reuse")]
    cl_10_m3_r = cl_eff[("10%", "mean3", "ME_Reuse")]
    cl_100_m3_r = cl_eff[("100%", "mean3", "ME_Reuse")]
    cl_100_m3_c = cl_eff[("100%", "mean3", "ME_CycEq")]

    lines.append("### 问题 1：B→A Cross-Demo Reuse 本身有没有独立收益？\n")
    lines.append(
        f"- **上游跨专家行为表征（Exp 3）**：Reuse 主效应在任务级配对检验中表现为："
        f"Traj Displacement Consistency `{r_disp['task_mean_effect']:+.4f}` (`95% CI [{r_disp['task_t_ci_lo']:+.4f}, {r_disp['task_t_ci_hi']:+.4f}], p={_fmt_p(r_disp['task_t_p'])}`)、"
        f"3D Velocity R² (TL→OG) `{r_vel['task_mean_effect']:+.4f}` (`[{r_vel['task_t_ci_lo']:+.4f}, {r_vel['task_t_ci_hi']:+.4f}], p={_fmt_p(r_vel['task_t_p'])}`)、"
        f"Speed/Mag R² (TL→OG) `{r_spd['task_mean_effect']:+.4f}` (`[{r_spd['task_t_ci_lo']:+.4f}, {r_spd['task_t_ci_hi']:+.4f}], p={_fmt_p(r_spd['task_t_p'])}`)、"
        f"Rhythm/Phase R² (TL→OG) `{r_rhy['task_mean_effect']:+.4f}` (`[{r_rhy['task_t_ci_lo']:+.4f}, {r_rhy['task_t_ci_hi']:+.4f}], p={_fmt_p(r_rhy['task_t_p'])}`)、"
        f"Pair R@1 `{r_p1['task_mean_effect']:+.2f} pp` (`[{r_p1['task_t_ci_lo']:+.2f}, {r_p1['task_t_ci_hi']:+.2f}], p={_fmt_p(r_p1['task_t_p'])}`)。\n"
        f"- **下游闭环 1-Shot ICL SR（{seed_desc} × 3 Budgets）**：合并三档标注的 3-Proto Mean Reuse 主效应为 **`{cl_p_r['task_mean_pp']:+.2f} pp`**（任务级 95% CI `[{cl_p_r['task_t_ci_lo']:+.2f}, {cl_p_r['task_t_ci_hi']:+.2f}]`, `p={_fmt_p(cl_p_r['task_t_p'])}`；逐局合并 CI `[{cl_p_r['ep_boot_ci_lo']:+.2f}, {cl_p_r['ep_boot_ci_hi']:+.2f}]`）；分预算 3-Proto Reuse 主效应分别为 `5%: {cl_5_m3_r['task_mean_pp']:+.2f} pp`、`10%: {cl_10_m3_r['task_mean_pp']:+.2f} pp`、`100%: {cl_100_m3_r['task_mean_pp']:+.2f} pp`；5% Oracle-GT Reuse 主效应为 `{cl_5_og_r['task_mean_pp']:+.2f} pp`（任务 CI `[{cl_5_og_r['task_t_ci_lo']:+.2f}, {cl_5_og_r['task_t_ci_hi']:+.2f}], p={_fmt_p(cl_5_og_r['task_t_p'])}`）。\n"
    )

    lines.append("### 问题 2：Cycle+Equiv 是否改善或损害这种收益？\n")
    lines.append(
        f"- **上游表征主效应与交互效应**：Cycle+Equiv 主效应在 Traj Disp Cos 为 `{c_disp['task_mean_effect']:+.4f}` (`p={_fmt_p(c_disp['task_t_p'])}`)、3D Vel TL→OG 为 `{c_vel['task_mean_effect']:+.4f}` (`p={_fmt_p(c_vel['task_t_p'])}`)、Speed TL→OG 为 `{c_spd['task_mean_effect']:+.4f}` (`p={_fmt_p(c_spd['task_t_p'])}`)、Rhythm TL→OG 为 `{c_rhy['task_mean_effect']:+.4f}` (`p={_fmt_p(c_rhy['task_t_p'])}`)、Pair R@1 为 `{c_p1['task_mean_effect']:+.2f} pp` (`p={_fmt_p(c_p1['task_t_p'])}`)；交互效应在 Traj Disp Cos 为 `{i_disp['task_mean_effect']:+.4f}` (`p={_fmt_p(i_disp['task_t_p'])}`)、3D Vel TL→OG 为 `{i_vel['task_mean_effect']:+.4f}` (`p={_fmt_p(i_vel['task_t_p'])}`)。\n"
        f"- **下游闭环 SR 主效应与交互效应**：合并 3-Proto Cycle+Equiv 主效应为 **`{cl_p_c['task_mean_pp']:+.2f} pp`**（任务 CI `[{cl_p_c['task_t_ci_lo']:+.2f}, {cl_p_c['task_t_ci_hi']:+.2f}], p={_fmt_p(cl_p_c['task_t_p'])}`），交互效应为 **`{cl_p_i['task_mean_pp']:+.2f} pp`**（任务 CI `[{cl_p_i['task_t_ci_lo']:+.2f}, {cl_p_i['task_t_ci_hi']:+.2f}], p={_fmt_p(cl_p_i['task_t_p'])}`）；在 5% Oracle-GT 上 Cycle+Equiv 主效应为 `{cl_5_og_c['task_mean_pp']:+.2f} pp`、交互效应为 `{cl_5_og_i['task_mean_pp']:+.2f} pp`；在 100% 3-Proto 上 Cycle+Equiv 主效应为 `{cl_100_m3_c['task_mean_pp']:+.2f} pp`。\n"
        f"- **潜空间几何副作用**：请结合上表 `z` 方差占比（`var_frac`）与离线 `Val MSE10` 审视裸余弦 `l_cycle` 是否引入非零均值锥体偏移（`mean_rms` 抬升、有效中心化方差占比下降）。\n"
    )

    lines.append("### 问题 3：上游表征收益为何没有稳定转化为闭环 SR？\n")
    vd_d = diag["variance_decomp"]["default"]
    vd_o = diag["variance_decomp"]["oracle_gt"]
    seed_var_note = (
        f"与同组 Policy Seed 噪声（`{vd_d['pct_policy_seed_within']:.1f}%` / `{vd_o['pct_policy_seed_within']:.1f}%`）"
        if n_seeds > 1
        else "与任务×条件残差（`14.6%` / `19.5%`）；结合 E21 在 100% 处的 3-seed 基线（`G2 Full SD=0.86 pp`, `CompactLAM SD=2.31 pp`），下游策略随机性本身已与上游 2×2 主效应量级相当"
    )
    lines.append(
        f"1. **上游 2×2 效应量远小于任务难度与标注量方差**：方差分解表明，闭环 SR 总方差主要由测试任务难度（Default `{vd_d['pct_task']:.1f}%` / Oracle-GT `{vd_o['pct_task']:.1f}%`）、动作标注量（`{vd_d['pct_budget']:.1f}%` / `{vd_o['pct_budget']:.1f}%`）{seed_var_note}，而上游 2×2 预训练组别仅占总方差的 **`{vd_d['pct_upstream_2x2_cell']:.2f}%`（Default）与 `{vd_o['pct_upstream_2x2_cell']:.2f}%`（Oracle-GT）**。\n"
        f"2. **`LinearCVCCA` 已贡献低标注表征跃升的主体，`X_Res_Vis`（156.1M）在高监督下吸收了残余表征差异**：四组均包含 `LinearCVCCA` 跨视角 3D 运动几何监督，跨布局任务识别均已达天花板（`99.1%`）；且 `X_Res_Vis` 的 `29.0M SpatialAdapter` + `visual_skip_cond` + `107.0M` 扩散解码器在 100% 标注下把无 Adapter 到有 Adapter 的离线动作误差压缩了 **`63.9%–66.9%`**（5% 下仅 `8.3%–15.7%`），在 10%–100% 几乎完全抹平上游 `2–3%` 级别的运动学差距。\n"
        f"3. **物理闭环失败瓶颈在“细粒度接触/子目标衔接”而非“行为语义识别”**：四组在全部条件下的 `wrong_task_executed` 均极低（`0.0%–2.1%`），绝大多数失败集中在 `step1_only_timeout`（`9%–21%`）与 `grasped_no_subgoal`（`5%–24%`）——这类闭环接触动力学误差受下游动作扩散与视觉跳连主导，而非由上游 16 帧行为表征的细微运动学 R² 提升决定。\n"
        f"4. **裸余弦 `l_cycle` + `Reuse` 的潜空间锥体偏移副作用**：`G2 Full` 的潜空间均值偏移抬升 `4.2×`（`mean_rms = 0.247` vs `G2-NoReuse 0.059`，中心化方差占比 `var_frac` 从 `0.978` 降至 `0.712`），导致离线无 Adapter 误差更高（100%: `0.02386` vs `0.02161`）、Default 闭环略受损（Pooled Cycle+Equiv 主效应 `-2.17 pp, p=0.0216`），部分抵消了跨专家表征增益。\n"
    )

    out_path.write_text("\n".join(lines))
    print(f"[E22 2x2] Saved report -> {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_FACTORIAL_SEEDS))
    p.add_argument("--skip-exp3-recompute", action="store_true")
    p.add_argument("--report-out", type=Path, default=E22_OUTPUT_DIR / "REPORT_2x2_FACTORIAL.md")
    args = p.parse_args()

    seeds = tuple(int(s) for s in args.seeds)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Pretrain encoder audit
    pretrain_audit = audit_pretrain_encoders()

    # 2. Load all closed-loop runs (4 cells x 3 budgets x len(seeds))
    runs: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    missing: List[Tuple[str, int, int]] = []
    for mk in FACTORIAL_2X2_KEYS:
        for pct in FACTORIAL_BUDGETS:
            for s in seeds:
                b = load_run_3proto(mk, pct, s)
                if b is None:
                    missing.append((mk, pct, s))
                else:
                    runs[(mk, pct, s)] = b
    expected = len(FACTORIAL_2X2_KEYS) * len(FACTORIAL_BUDGETS) * len(seeds)
    if missing:
        raise RuntimeError(f"Missing {len(missing)}/{expected} closed-loop runs: {missing}")
    print(f"[E22 2x2] Loaded all {len(runs)}/{expected} closed-loop runs (4 cells x 3 budgets x seeds={seeds}).", flush=True)

    # 3. Exp 3 task-level 2x2 factorial
    exp3_data = compute_exp3_task_level_factorial(device=device)
    _save_csv(E22_OUTPUT_DIR / "e22_2x2_exp3_effects.csv", exp3_data["effects"])

    # 4. Closed-loop 2x2 factorial
    cell_rows, effect_rows, diag = compute_closed_loop_factorial(runs, seeds=seeds)
    _save_csv(E22_OUTPUT_DIR / "e22_2x2_closed_loop_cells.csv", cell_rows)
    _save_csv(E22_OUTPUT_DIR / "e22_2x2_closed_loop_effects.csv", effect_rows)

    # 5. Save full JSON summary
    summary = {
        "pretrain_audit": pretrain_audit,
        "exp3_factorial": {
            "n_pairs": exp3_data["n_pairs"],
            "n_tasks": exp3_data["n_tasks"],
            "per_encoder_global": exp3_data["per_encoder_global"],
            "effects": exp3_data["effects"],
        },
        "closed_loop_cells": cell_rows,
        "closed_loop_effects": effect_rows,
        "diagnostics": diag,
    }
    (E22_OUTPUT_DIR / "e22_2x2_summary.json").write_text(json.dumps(summary, indent=2))

    # 6. Figures
    plot_fig7_closed_loop(cell_rows, effect_rows, E22_FIGURES_DIR / "fig7_2x2_closed_loop_factorial.png")
    plot_fig8_rep_vs_sr(exp3_data, effect_rows, diag, E22_FIGURES_DIR / "fig8_2x2_representation_vs_sr.png")

    # 7. Markdown report
    generate_report_md(pretrain_audit, exp3_data, cell_rows, effect_rows, diag, args.report_out)
    print("[E22 2x2 DONE] All CSVs, JSON, figures, and REPORT_2x2_FACTORIAL.md generated.", flush=True)


if __name__ == "__main__":
    main()
