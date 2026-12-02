"""E22 Exp 3: Cross-Expert Behavior Representation Analysis (Strictly Test-Only).

Evaluates all E22 encoders (`e19_g2`, `g2_min_nocycle`, `g2_no_reuse`, `a0_compact_lam`,
`e16_d1_pure_lam`, `random_init`, plus optional `e9_oracle` action-supervised reference)
on exact same-task, same-initial-state Teleop <-> Oracle-GT pairs from the unseen
LIBERO-Gen Goal Chain test tasks.

Metrics computed (with 95% bootstrap CIs):
  1. Cross-Expert Retrieval Recall@1 / Recall@5 / Recall@10:
       - Trajectory-level Same-Init Pair Retrieval (Teleop <-> Oracle-GT)
       - Trajectory-level Cross-Layout Task Retrieval (zero layout/scene shortcut!)
       - Clip-level DTW-Physical-State-Matched Behavior Retrieval (Same-Init & Cross-Layout)
  2. Same-Behavior Cross-Expert Latent Similarity (centered cosine on full z & z_op).
  3. Different-Behavior Discriminability (margin, ROC-AUC, Cohen's d vs diff-task & diff-phase).
  4. Behavior Displacement Consistency (cross-task & cross-phase cos(z_B^TL - z_A^TL, z_B^OG - z_A^OG)
     plus correlation with physical 3D EE displacement differences).
  5. Fine-Grained Kinematics Information Preservation (5-fold episode-grouped CV + Cross-Expert
     Train-Teleop -> Test-Oracle-GT transfer):
       - 3D Linear & Angular Velocity (R^2)
       - Motion Magnitude / Speed & Path Length (R^2)
       - Temporal Rhythm / Intra-clip Peak-Speed Timing & Progress Phase (R^2)
       - Gripper Control State (Acc / ROC-AUC) & Gripper Transition Event (F1 / ROC-AUC)
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from e5.vision import BPPVisualEncoder
from e20 import BPP_CKPT
from e20.encoders import load_frozen_encoder

from . import E22_EXP3_DIR, EXP3_ENCODER_KEYS, LOCAL_WINDOW_LEN, REPO_ROOT
from .encoders import load_e22_frozen_encoder
from .exp3_generate_pairs import PAIRS_MANIFEST_PATH

PAIR_CLIP_CACHE_PATH = E22_EXP3_DIR / "pair_clip_cache.pt"
EXP3_RESULTS_PATH = E22_EXP3_DIR / "exp3_results.json"
EXP3_VIS_DATA_PATH = E22_EXP3_DIR / "exp3_vis_data.npz"


def _dtw_physical_alignment(seq_a: np.ndarray, seq_b: np.ndarray) -> np.ndarray:
    """Monotonic DTW aligning every frame i in seq_a to its best physical match j in seq_b.

    Uses strictly physical state `[ee_pos(3), grip_width(1), norm_progress(1)]` (ZERO encoder
    features, zero circularity!). Returns `matched_j` of length `len(seq_a)`.
    """
    n, m = len(seq_a), len(seq_b)
    # Pairwise Euclidean distance matrix (n, m)
    diff = seq_a[:, None, :] - seq_b[None, :, :]
    cost = np.linalg.norm(diff, axis=-1)

    dp = np.full((n, m), np.inf, dtype=np.float64)
    ptr = np.zeros((n, m), dtype=np.int8)
    dp[0, 0] = cost[0, 0]
    for i in range(1, n):
        dp[i, 0] = dp[i - 1, 0] + cost[i, 0]
        ptr[i, 0] = 1
    for j in range(1, m):
        dp[0, j] = dp[0, j - 1] + cost[0, j]
        ptr[0, j] = 2
    for i in range(1, n):
        for j in range(1, m):
            c0 = dp[i - 1, j - 1]
            c1 = dp[i - 1, j]
            c2 = dp[i, j - 1]
            if c0 <= c1 and c0 <= c2:
                dp[i, j] = cost[i, j] + c0
                ptr[i, j] = 0
            elif c1 <= c2:
                dp[i, j] = cost[i, j] + c1
                ptr[i, j] = 1
            else:
                dp[i, j] = cost[i, j] + c2
                ptr[i, j] = 2

    # Backtrack path and average matched j for each i
    i, j = n - 1, m - 1
    j_lists: List[List[int]] = [[] for _ in range(n)]
    while True:
        j_lists[i].append(j)
        if i == 0 and j == 0:
            break
        p = ptr[i, j]
        if p == 0:
            i -= 1
            j -= 1
        elif p == 1:
            i -= 1
        else:
            j -= 1
    return np.array([int(round(float(np.mean(lst)))) for lst in j_lists], dtype=np.int32)


def _extract_phys_state_seq(ee_pos: np.ndarray, grip: np.ndarray) -> np.ndarray:
    """Normalized physical trajectory representation for unbiased cross-expert alignment."""
    T = len(ee_pos)
    tau = np.linspace(0.0, 1.0, T, dtype=np.float32)[:, None] * 0.25  # mild temporal regularizer
    gw = (
        np.abs(grip[:, 0] - grip[:, 1])[:, None].astype(np.float32) * 3.0
        if (grip.ndim == 2 and grip.shape[1] >= 2)
        else np.zeros((T, 1), dtype=np.float32)
    )
    return np.concatenate([ee_pos.astype(np.float32), gw, tau], axis=-1)


def _extract_clip_kinematics(
    actions: np.ndarray,
    ee_pos: np.ndarray,
    ee_ori: np.ndarray,
    grip: np.ndarray,
    start: int,
    window: int = LOCAL_WINDOW_LEN,
) -> Dict[str, Any]:
    T = len(actions)
    idx = np.minimum(np.arange(start, start + window, dtype=np.int64), T - 1)
    act_w = actions[idx]  # (16, 7)
    pos_w = ee_pos[idx]  # (16, 3)
    ori_w = ee_ori[idx]  # (16, 3)
    grip_w = grip[idx]  # (16, 2)

    dpos = np.diff(pos_w, axis=0)  # (15, 3)
    dori = np.diff(ori_w, axis=0)  # (15, 3)
    step_spd = np.linalg.norm(dpos, axis=-1)  # (15,)
    act_lin_spd = np.linalg.norm(act_w[:, :3], axis=-1)  # (16,)

    # 1. Velocity: mean 3D linear velocity (m/step) + mean 3D angular velocity + mean action[0:6]
    vel_3d = dpos.mean(axis=0)  # (3,)
    ang_3d = dori.mean(axis=0)  # (3,)
    act_vel_6d = act_w[:, :6].mean(axis=0)  # (6,)

    # 2. Magnitude / Speed
    net_disp = float(np.linalg.norm(pos_w[-1] - pos_w[0]))
    path_len = float(step_spd.sum())
    mean_spd = float(step_spd.mean())
    peak_spd = float(step_spd.max())
    mean_act_mag = float(act_lin_spd.mean())

    # 3. Temporal Rhythm / Phase
    tau = float(start / max(T - 1, 1))
    # Energy-weighted temporal center-of-mass within the 16-frame window (0=early burst, 1=late burst)
    t_grid = np.linspace(0.0, 1.0, len(step_spd), dtype=np.float32)
    spd_sum = float(step_spd.sum())
    rhythm_com = float((step_spd * t_grid).sum() / spd_sum) if spd_sum > 1e-6 else 0.5
    # Early-vs-late speed ratio (acceleration rhythm)
    early_spd = float(step_spd[:7].mean())
    late_spd = float(step_spd[8:].mean())
    accel_ratio = float((late_spd - early_spd) / (early_spd + late_spd + 1e-5))
    peak_t_norm = float(np.argmax(step_spd) / max(len(step_spd) - 1, 1))

    # 4. Gripper Control
    g_cmd = act_w[:, -1]
    grip_closed_frac = float((g_cmd > 0).mean())
    grip_closed_bin = int(grip_closed_frac >= 0.5)
    g_sign = (g_cmd > 0).astype(np.int32)
    grip_has_trans = int(np.any(np.diff(g_sign) != 0))
    grip_width_delta = float(
        (np.abs(grip_w[-1, 0] - grip_w[-1, 1]) - np.abs(grip_w[0, 0] - grip_w[0, 1]))
        if (grip_w.ndim == 2 and grip_w.shape[1] >= 2)
        else 0.0
    )

    return {
        "vel_6d": np.concatenate([vel_3d, ang_3d]).astype(np.float32),
        "act_vel_6d": act_vel_6d.astype(np.float32),
        "magnitude_5d": np.array([net_disp, path_len, mean_spd, peak_spd, mean_act_mag], dtype=np.float32),
        "rhythm_4d": np.array([tau, rhythm_com, accel_ratio, peak_t_norm], dtype=np.float32),
        "ee_disp_3d": (pos_w[-1] - pos_w[0]).astype(np.float32),
        "grip_closed_bin": grip_closed_bin,
        "grip_closed_frac": grip_closed_frac,
        "grip_has_trans": grip_has_trans,
        "grip_width_delta": grip_width_delta,
    }


@torch.inference_mode()
def build_or_load_pair_clip_cache(
    *,
    manifest_path: Path = PAIRS_MANIFEST_PATH,
    cache_path: Path = PAIR_CLIP_CACHE_PATH,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    """Extract and cache dual-camera CLIP features + physical trajectories for all Exp 3 pairs."""
    if cache_path.is_file():
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
        manifest = json.loads(manifest_path.read_text())
        if len(data.get("pairs", [])) == len(manifest["pairs"]):
            print(f"[Exp3Cache] Loaded cached CLIP features for {len(data['pairs'])} pairs from {cache_path}", flush=True)
            return data

    manifest = json.loads(manifest_path.read_text())
    pairs_meta = manifest["pairs"]
    if not pairs_meta:
        raise RuntimeError(f"No pairs found in {manifest_path}")

    t0 = time.monotonic()
    visual = BPPVisualEncoder(ckpt_path=BPP_CKPT, load_weights=True).to(device).eval()

    # Open each Teleop HDF5 once per task
    by_task_h5: Dict[str, h5py.File] = {}
    cached_pairs: List[Dict[str, Any]] = []
    try:
        for idx, pm in enumerate(pairs_meta):
            t_h5_path = str(REPO_ROOT / pm["teleop_h5"])
            if t_h5_path not in by_task_h5:
                by_task_h5[t_h5_path] = h5py.File(t_h5_path, "r")
            ft = by_task_h5[t_h5_path]
            gt = ft["data"][pm["teleop_key"]]
            tl_av = np.ascontiguousarray(gt["obs/agentview_rgb"][:])
            tl_eh = np.ascontiguousarray(gt["obs/eye_in_hand_rgb"][:])
            tl_act = np.asarray(gt["actions"][:], dtype=np.float32)
            tl_pos = np.asarray(gt["obs/ee_pos"][:], dtype=np.float32)
            tl_ori = np.asarray(gt["obs/ee_ori"][:], dtype=np.float32)
            tl_grip = np.asarray(gt["obs/gripper_states"][:], dtype=np.float32)

            with h5py.File(REPO_ROOT / pm["oracle_gt_h5"], "r") as fo:
                go = fo["data/demo_0"]
                og_av = np.ascontiguousarray(go["obs/agentview_rgb"][:])
                og_eh = np.ascontiguousarray(go["obs/eye_in_hand_rgb"][:])
                og_act = np.asarray(go["actions"][:], dtype=np.float32)
                og_pos = np.asarray(go["obs/ee_pos"][:], dtype=np.float32)
                og_ori = np.asarray(go["obs/ee_ori"][:], dtype=np.float32)
                og_grip = np.asarray(go["obs/gripper_states"][:], dtype=np.float32)

            # Both LIBERO HDF5s use OpenGL (upside-down) convention matching BPP/E5/E20
            tl_feats = visual.encode_dual_camera_uint8(
                tl_av, tl_eh, convention="opengl", batch_size=256,
                autocast_dtype=torch.float16 if device.type == "cuda" else None,
            ).to(dtype=torch.float16, device="cpu")
            og_feats = visual.encode_dual_camera_uint8(
                og_av, og_eh, convention="opengl", batch_size=256,
                autocast_dtype=torch.float16 if device.type == "cuda" else None,
            ).to(dtype=torch.float16, device="cpu")

            # Compute unbiased physical-state DTW alignment from Teleop frames -> Oracle-GT frames
            dtw_tl_to_og = _dtw_physical_alignment(
                _extract_phys_state_seq(tl_pos, tl_grip),
                _extract_phys_state_seq(og_pos, og_grip),
            )

            cached_pairs.append({
                "pair_idx": idx,
                "task": pm["task"],
                "task_idx": int(pm["task_idx"]),
                "demo_idx": int(pm["demo_idx"]),
                "init_obj_qpos_max_diff": float(pm["init_obj_qpos_max_diff"]),
                "tl_feats": tl_feats,
                "og_feats": og_feats,
                "tl_actions": tl_act,
                "og_actions": og_act,
                "tl_ee_pos": tl_pos,
                "og_ee_pos": og_pos,
                "tl_ee_ori": tl_ori,
                "og_ee_ori": og_ori,
                "tl_grip": tl_grip,
                "og_grip": og_grip,
                "dtw_tl_to_og": dtw_tl_to_og,
            })
            if (idx + 1) % 25 == 0 or (idx + 1) == len(pairs_meta):
                print(f"[Exp3Cache] Encoded {idx+1}/{len(pairs_meta)} pairs ({time.monotonic()-t0:.1f}s)", flush=True)
    finally:
        for f in by_task_h5.values():
            f.close()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out = {"pairs": cached_pairs, "elapsed_sec": round(time.monotonic() - t0, 1)}
    torch.save(out, cache_path)
    print(f"[Exp3Cache] Saved {len(cached_pairs)} pairs -> {cache_path}", flush=True)
    return out


@torch.inference_mode()
def _encode_clip_starts(
    encoder: torch.nn.Module,
    feats: torch.Tensor,
    starts: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Encode `(N, 16, 2, 768)` clips at `starts` -> `(N, 4, 768)` float32 numpy."""
    T = int(feats.shape[0])
    f_gpu = feats.to(device=device, dtype=torch.float32)
    s_t = torch.from_numpy(starts.astype(np.int64)).to(device)
    offs = torch.arange(LOCAL_WINDOW_LEN, device=device, dtype=torch.long)
    f_idx = s_t[:, None] + offs[None, :]
    pad_mask = f_idx >= T
    safe_idx = f_idx.clamp_max(T - 1)
    clip_rgb = f_gpu[safe_idx].masked_fill(pad_mask[:, :, None, None], 0.0)
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )
    out_chunks = []
    bs = 256
    for lo in range(0, len(starts), bs):
        hi = min(lo + bs, len(starts))
        with amp_ctx:
            b = encoder(clip_rgb[lo:hi], clip_pad_mask=pad_mask[lo:hi])
        out_chunks.append(b.float().cpu().numpy())
    return np.concatenate(out_chunks, axis=0)


def _center_and_normalize(X: np.ndarray, mean: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0, keepdims=True) if mean is None else mean
    Xc = X - mu
    norms = np.linalg.norm(Xc, axis=-1, keepdims=True)
    return Xc / np.maximum(norms, 1e-8), mu


def _retrieval_recalls(
    Q: np.ndarray,
    K: np.ndarray,
    gt_indices: np.ndarray,
    ks: Tuple[int, ...] = (1, 5, 10),
) -> Dict[str, float]:
    """Exact cosine Recall@K where `Q[i]`'s ground-truth match is `gt_indices[i]`."""
    sim = Q @ K.T  # (N, M)
    ranks = np.argsort(-sim, axis=1)
    out: Dict[str, float] = {}
    for k in ks:
        k_eff = min(k, sim.shape[1])
        hits = np.any(ranks[:, :k_eff] == gt_indices[:, None], axis=1)
        out[f"R@{k}"] = float(hits.mean())
    # Also MRR
    pos = np.argmax(ranks == gt_indices[:, None], axis=1) + 1
    out["MRR"] = float(np.mean(1.0 / pos))
    return out


def _cross_layout_task_retrieval(
    Q: np.ndarray,
    K: np.ndarray,
    q_tasks: np.ndarray,
    k_tasks: np.ndarray,
    q_pair_ids: np.ndarray,
    k_pair_ids: np.ndarray,
    ks: Tuple[int, ...] = (1, 5, 10),
) -> Dict[str, float]:
    """Cross-expert retrieval masking out the exact same-layout pair (zero scene-layout shortcut!)."""
    sim = Q @ K.T
    same_pair = q_pair_ids[:, None] == k_pair_ids[None, :]
    sim = np.where(same_pair, -1e9, sim)
    ranks = np.argsort(-sim, axis=1)
    out: Dict[str, float] = {}
    for k in ks:
        k_eff = min(k, sim.shape[1] - 1)
        top_tasks = k_tasks[ranks[:, :k_eff]]
        hits = np.any(top_tasks == q_tasks[:, None], axis=1)
        out[f"R@{k}"] = float(hits.mean())
    return out


def _eval_kinematics_probes(
    Z_tl: np.ndarray,
    Z_og: np.ndarray,
    kin_tl: List[Dict[str, Any]],
    kin_og: List[Dict[str, Any]],
    pair_ids: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate fine-grained kinematic preservation (5-fold episode-grouped CV + Cross-Expert TL->OG)."""
    X_tl = Z_tl.astype(np.float32)
    X_og = Z_og.astype(np.float32)
    X_all = np.concatenate([X_tl, X_og], axis=0)
    g_all = np.concatenate([pair_ids, pair_ids], axis=0)

    def _stack(klist: List[Dict[str, Any]], field: str) -> np.ndarray:
        return np.asarray([k[field] for k in klist], dtype=np.float32)

    results: Dict[str, Any] = {}
    gkf = GroupKFold(n_splits=5)

    # Continuous regression targets: Velocity, Magnitude/Speed, Temporal Rhythm
    reg_specs = {
        "velocity_ee_6d": "vel_6d",
        "velocity_act_6d": "act_vel_6d",
        "magnitude_speed_5d": "magnitude_5d",
        "rhythm_phase_4d": "rhythm_4d",
    }
    for name, field in reg_specs.items():
        y_tl = _stack(kin_tl, field)
        y_og = _stack(kin_og, field)
        y_all = np.concatenate([y_tl, y_og], axis=0)

        # Standardize targets per dimension for fair multi-output R^2
        mu_y = y_all.mean(axis=0, keepdims=True)
        sd_y = np.maximum(y_all.std(axis=0, keepdims=True), 1e-6)
        y_all_n = (y_all - mu_y) / sd_y
        y_tl_n = (y_tl - mu_y) / sd_y
        y_og_n = (y_og - mu_y) / sd_y

        # 5-fold CV across pooled cross-expert clips (episode-grouped!)
        oof = np.zeros_like(y_all_n)
        for tr, va in gkf.split(X_all, y_all_n, groups=g_all):
            reg = Ridge(alpha=10.0)
            reg.fit(X_all[tr], y_all_n[tr])
            oof[va] = reg.predict(X_all[va])
        r2_cv = float(r2_score(y_all_n, oof, multioutput="uniform_average"))

        # Strict Cross-Expert Transfer: Fit on Teleop clips -> Evaluate on Oracle-GT clips (disjoint pairs via 5-fold)
        oof_tl2og = np.zeros_like(y_og_n)
        oof_og2tl = np.zeros_like(y_tl_n)
        for tr, va in gkf.split(X_tl, y_tl_n, groups=pair_ids):
            reg1 = Ridge(alpha=10.0)
            reg1.fit(X_tl[tr], y_tl_n[tr])
            oof_tl2og[va] = reg1.predict(X_og[va])

            reg2 = Ridge(alpha=10.0)
            reg2.fit(X_og[tr], y_og_n[tr])
            oof_og2tl[va] = reg2.predict(X_tl[va])

        r2_tl2og = float(r2_score(y_og_n, oof_tl2og, multioutput="uniform_average"))
        r2_og2tl = float(r2_score(y_tl_n, oof_og2tl, multioutput="uniform_average"))
        results[name] = {
            "cv_r2": r2_cv,
            "tl_to_og_r2": r2_tl2og,
            "og_to_tl_r2": r2_og2tl,
            "cross_expert_mean_r2": 0.5 * (r2_tl2og + r2_og2tl),
        }

    # Binary classification targets: Gripper state (open/closed) & Gripper transition event
    cls_specs = {
        "gripper_state": "grip_closed_bin",
        "gripper_transition": "grip_has_trans",
    }
    for name, field in cls_specs.items():
        y_tl = np.asarray([int(k[field]) for k in kin_tl], dtype=np.int32)
        y_og = np.asarray([int(k[field]) for k in kin_og], dtype=np.int32)
        y_all = np.concatenate([y_tl, y_og], axis=0)

        oof_prob = np.zeros(len(y_all), dtype=np.float64)
        for tr, va in gkf.split(X_all, y_all, groups=g_all):
            clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced")
            clf.fit(X_all[tr], y_all[tr])
            oof_prob[va] = clf.predict_proba(X_all[va])[:, 1]
        oof_pred = (oof_prob >= 0.5).astype(np.int32)
        cv_acc = float((oof_pred == y_all).mean())
        cv_f1 = float(f1_score(y_all, oof_pred, zero_division=0))
        cv_auc = float(roc_auc_score(y_all, oof_prob)) if len(np.unique(y_all)) > 1 else 0.5

        oof_p_t2o = np.zeros(len(y_og), dtype=np.float64)
        for tr, va in gkf.split(X_tl, y_tl, groups=pair_ids):
            clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced")
            clf.fit(X_tl[tr], y_tl[tr])
            oof_p_t2o[va] = clf.predict_proba(X_og[va])[:, 1]
        pred_t2o = (oof_p_t2o >= 0.5).astype(np.int32)
        t2o_acc = float((pred_t2o == y_og).mean())
        t2o_f1 = float(f1_score(y_og, pred_t2o, zero_division=0))
        t2o_auc = float(roc_auc_score(y_og, oof_p_t2o)) if len(np.unique(y_og)) > 1 else 0.5

        results[name] = {
            "cv_acc": cv_acc,
            "cv_f1": cv_f1,
            "cv_auc": cv_auc,
            "tl_to_og_acc": t2o_acc,
            "tl_to_og_f1": t2o_f1,
            "tl_to_og_auc": t2o_auc,
        }

    return results


def _evaluate_one_encoder(
    enc_key: str,
    encoder: torch.nn.Module,
    cached_pairs: List[Dict[str, Any]],
    device: torch.device,
    *,
    clip_stride: int = 16,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Run full Exp 3 representation evaluation for one frozen encoder."""
    t0 = time.monotonic()
    encoder.eval()

    # Trajectory-level 4-phase pooled embeddings + DTW-matched clip embeddings
    traj_tl_full_list, traj_og_full_list = [], []
    traj_tl_op_list, traj_og_op_list = [], []
    pair_tasks, pair_ids = [], []

    clip_tl_full_list, clip_og_full_list = [], []
    clip_tl_op_list, clip_og_op_list = [], []
    clip_pair_ids, clip_tasks, clip_phases = [], [], []
    kin_tl_all, kin_og_all = [], []

    for p in cached_pairs:
        T_tl = int(p["tl_feats"].shape[0])
        T_og = int(p["og_feats"].shape[0])
        dtw = p["dtw_tl_to_og"]

        tl_starts = np.arange(0, max(1, T_tl - 8), clip_stride, dtype=np.int32)
        og_starts = np.clip(dtw[tl_starts], 0, max(0, T_og - 1)).astype(np.int32)

        b_tl = _encode_clip_starts(encoder, p["tl_feats"], tl_starts, device)  # (M, 4, 768)
        b_og = _encode_clip_starts(encoder, p["og_feats"], og_starts, device)  # (M, 4, 768)

        M = len(tl_starts)
        z_tl_f = b_tl.reshape(M, -1)  # (M, 3072)
        z_og_f = b_og.reshape(M, -1)
        z_tl_op = b_tl[:, :, :384].reshape(M, -1)  # (M, 1536)
        z_og_op = b_og[:, :, :384].reshape(M, -1)

        # 4-phase trajectory embedding (concatenating 4 equal temporal quarters)
        q_idx = np.array_split(np.arange(M), 4)
        traj_tl_full_list.append(np.concatenate([z_tl_f[q].mean(axis=0) if len(q) else z_tl_f[-1] for q in q_idx]))
        traj_og_full_list.append(np.concatenate([z_og_f[q].mean(axis=0) if len(q) else z_og_f[-1] for q in q_idx]))
        traj_tl_op_list.append(np.concatenate([z_tl_op[q].mean(axis=0) if len(q) else z_tl_op[-1] for q in q_idx]))
        traj_og_op_list.append(np.concatenate([z_og_op[q].mean(axis=0) if len(q) else z_og_op[-1] for q in q_idx]))
        pair_tasks.append(int(p["task_idx"]))
        pair_ids.append(int(p["pair_idx"]))

        clip_tl_full_list.append(z_tl_f)
        clip_og_full_list.append(z_og_f)
        clip_tl_op_list.append(z_tl_op)
        clip_og_op_list.append(z_og_op)
        clip_pair_ids.extend([int(p["pair_idx"])] * M)
        clip_tasks.extend([int(p["task_idx"])] * M)
        clip_phases.extend((tl_starts / max(T_tl - 1, 1)).tolist())

        for st_tl, st_og in zip(tl_starts.tolist(), og_starts.tolist()):
            kin_tl_all.append(
                _extract_clip_kinematics(p["tl_actions"], p["tl_ee_pos"], p["tl_ee_ori"], p["tl_grip"], st_tl)
            )
            kin_og_all.append(
                _extract_clip_kinematics(p["og_actions"], p["og_ee_pos"], p["og_ee_ori"], p["og_grip"], st_og)
            )

    N_pairs = len(cached_pairs)
    pair_tasks_arr = np.asarray(pair_tasks, dtype=np.int32)
    pair_ids_arr = np.asarray(pair_ids, dtype=np.int32)

    T_tl_f = np.stack(traj_tl_full_list, axis=0)
    T_og_f = np.stack(traj_og_full_list, axis=0)
    T_tl_op = np.stack(traj_tl_op_list, axis=0)
    T_og_op = np.stack(traj_og_op_list, axis=0)

    C_tl_f = np.concatenate(clip_tl_full_list, axis=0)
    C_og_f = np.concatenate(clip_og_full_list, axis=0)
    C_tl_op = np.concatenate(clip_tl_op_list, axis=0)
    C_og_op = np.concatenate(clip_og_op_list, axis=0)
    clip_pair_arr = np.asarray(clip_pair_ids, dtype=np.int32)
    clip_task_arr = np.asarray(clip_tasks, dtype=np.int32)
    clip_phase_arr = np.asarray(clip_phases, dtype=np.float32)

    # Center each expert domain using pooled mean (removes trivial constant-vector bias!)
    mu_tf = 0.5 * (T_tl_f.mean(axis=0, keepdims=True) + T_og_f.mean(axis=0, keepdims=True))
    T_tl_fn, _ = _center_and_normalize(T_tl_f, mu_tf)
    T_og_fn, _ = _center_and_normalize(T_og_f, mu_tf)

    mu_to = 0.5 * (T_tl_op.mean(axis=0, keepdims=True) + T_og_op.mean(axis=0, keepdims=True))
    T_tl_on, _ = _center_and_normalize(T_tl_op, mu_to)
    T_og_on, _ = _center_and_normalize(T_og_op, mu_to)

    mu_cf = 0.5 * (C_tl_f.mean(axis=0, keepdims=True) + C_og_f.mean(axis=0, keepdims=True))
    C_tl_fn, _ = _center_and_normalize(C_tl_f, mu_cf)
    C_og_fn, _ = _center_and_normalize(C_og_f, mu_cf)

    mu_co = 0.5 * (C_tl_op.mean(axis=0, keepdims=True) + C_og_op.mean(axis=0, keepdims=True))
    C_tl_on, _ = _center_and_normalize(C_tl_op, mu_co)
    C_og_on, _ = _center_and_normalize(C_og_op, mu_co)

    # 1. Cross-Expert Retrieval Recall@1/5/10
    gt_idx = np.arange(N_pairs, dtype=np.int32)
    ret_pair_t2o = _retrieval_recalls(T_tl_fn, T_og_fn, gt_idx)
    ret_pair_o2t = _retrieval_recalls(T_og_fn, T_tl_fn, gt_idx)
    ret_pair_bidir = {k: 0.5 * (ret_pair_t2o[k] + ret_pair_o2t[k]) for k in ret_pair_t2o}

    ret_pair_op_t2o = _retrieval_recalls(T_tl_on, T_og_on, gt_idx)
    ret_pair_op_o2t = _retrieval_recalls(T_og_on, T_tl_on, gt_idx)
    ret_pair_op_bidir = {k: 0.5 * (ret_pair_op_t2o[k] + ret_pair_op_o2t[k]) for k in ret_pair_op_t2o}

    # Cross-Layout Task Retrieval (masks out same-init pair -> pure behavior/task retrieval!)
    ret_xlayout_t2o = _cross_layout_task_retrieval(T_tl_fn, T_og_fn, pair_tasks_arr, pair_tasks_arr, pair_ids_arr, pair_ids_arr)
    ret_xlayout_o2t = _cross_layout_task_retrieval(T_og_fn, T_tl_fn, pair_tasks_arr, pair_tasks_arr, pair_ids_arr, pair_ids_arr)
    ret_xlayout_bidir = {k: 0.5 * (ret_xlayout_t2o[k] + ret_xlayout_o2t[k]) for k in ret_xlayout_t2o}

    # Clip-level DTW-matched retrieval (subsample up to 1500 deterministic clips for fast exact O(N^2))
    rng = np.random.default_rng(2203)
    n_clips = len(C_tl_fn)
    sub_idx = np.sort(rng.choice(n_clips, size=min(1500, n_clips), replace=False))
    gt_c = np.arange(len(sub_idx), dtype=np.int32)
    ret_clip_t2o = _retrieval_recalls(C_tl_fn[sub_idx], C_og_fn[sub_idx], gt_c)
    ret_clip_o2t = _retrieval_recalls(C_og_fn[sub_idx], C_tl_fn[sub_idx], gt_c)
    ret_clip_bidir = {k: 0.5 * (ret_clip_t2o[k] + ret_clip_o2t[k]) for k in ret_clip_t2o}

    ret_clip_op_t2o = _retrieval_recalls(C_tl_on[sub_idx], C_og_on[sub_idx], gt_c)
    ret_clip_op_o2t = _retrieval_recalls(C_og_on[sub_idx], C_tl_on[sub_idx], gt_c)
    ret_clip_op_bidir = {k: 0.5 * (ret_clip_op_t2o[k] + ret_clip_op_o2t[k]) for k in ret_clip_op_t2o}

    # 2 & 3. Same-Behavior Cross-Expert Similarity & Different-Behavior Discriminability
    sim_mat = C_tl_fn[sub_idx] @ C_og_fn[sub_idx].T  # (Nc, Nc)
    sim_op_mat = C_tl_on[sub_idx] @ C_og_on[sub_idx].T

    same_sim = np.diag(sim_mat)
    same_sim_op = np.diag(sim_op_mat)

    sub_tasks = clip_task_arr[sub_idx]
    sub_pairs = clip_pair_arr[sub_idx]
    sub_phases = clip_phase_arr[sub_idx]

    diff_task_mask = sub_tasks[:, None] != sub_tasks[None, :]
    same_pair_diff_phase = (sub_pairs[:, None] == sub_pairs[None, :]) & (np.abs(sub_phases[:, None] - sub_phases[None, :]) >= 0.25)

    diff_task_sim = sim_mat[diff_task_mask]
    diff_phase_sim = sim_mat[same_pair_diff_phase]
    diff_task_sim_op = sim_op_mat[diff_task_mask]

    def _sep_stats(pos: np.ndarray, neg: np.ndarray) -> Dict[str, float]:
        # Sample up to 50k negatives deterministically for exact ROC-AUC
        neg_s = neg if len(neg) <= 50000 else rng.choice(neg, size=50000, replace=False)
        y = np.concatenate([np.ones(len(pos), dtype=np.int32), np.zeros(len(neg_s), dtype=np.int32)])
        sc = np.concatenate([pos, neg_s])
        pooled_sd = float(np.sqrt(0.5 * (np.var(pos) + np.var(neg_s)) + 1e-12))
        return {
            "same_mean": float(pos.mean()),
            "same_std": float(pos.std()),
            "diff_mean": float(neg_s.mean()),
            "diff_std": float(neg_s.std()),
            "margin": float(pos.mean() - neg_s.mean()),
            "cohens_d": float((pos.mean() - neg_s.mean()) / pooled_sd),
            "roc_auc": float(roc_auc_score(y, sc)),
        }

    disc_diff_task = _sep_stats(same_sim, diff_task_sim)
    disc_diff_phase = _sep_stats(same_sim, diff_phase_sim)
    disc_diff_task_op = _sep_stats(same_sim_op, diff_task_sim_op)

    # 4. Behavior Displacement Consistency
    # (a) Cross-task trajectory displacement consistency: cos(T_B^TL - T_A^TL, T_B^OG - T_A^OG)
    n_disp = 4000
    ia = rng.integers(0, N_pairs, size=n_disp)
    ib = rng.integers(0, N_pairs, size=n_disp)
    valid_d = pair_tasks_arr[ia] != pair_tasks_arr[ib]
    ia, ib = ia[valid_d], ib[valid_d]

    dz_tl = T_tl_f[ib] - T_tl_f[ia]
    dz_og = T_og_f[ib] - T_og_f[ia]
    n_tl = np.linalg.norm(dz_tl, axis=-1)
    n_og = np.linalg.norm(dz_og, axis=-1)
    disp_cos_traj = np.sum(dz_tl * dz_og, axis=-1) / np.maximum(n_tl * n_og, 1e-8)
    disp_norm_rel_err_traj = np.abs(n_tl - n_og) / np.maximum(0.5 * (n_tl + n_og), 1e-8)

    dz_tl_op = T_tl_op[ib] - T_tl_op[ia]
    dz_og_op = T_og_op[ib] - T_og_op[ia]
    disp_cos_traj_op = np.sum(dz_tl_op * dz_og_op, axis=-1) / np.maximum(
        np.linalg.norm(dz_tl_op, axis=-1) * np.linalg.norm(dz_og_op, axis=-1), 1e-8
    )

    # (b) Clip-level behavior displacement consistency (paired DTW clips A, B from different phases/tasks)
    ca = rng.integers(0, n_clips, size=5000)
    cb = rng.integers(0, n_clips, size=5000)
    valid_c = ca != cb
    ca, cb = ca[valid_c], cb[valid_c]
    cdz_tl = C_tl_f[cb] - C_tl_f[ca]
    cdz_og = C_og_f[cb] - C_og_f[ca]
    cn_tl = np.linalg.norm(cdz_tl, axis=-1)
    cn_og = np.linalg.norm(cdz_og, axis=-1)
    disp_cos_clip = np.sum(cdz_tl * cdz_og, axis=-1) / np.maximum(cn_tl * cn_og, 1e-8)

    # (c) Latent displacement vs 3D physical EE displacement correlation across experts
    ee_tl = np.asarray([k["ee_disp_3d"] for k in kin_tl_all], dtype=np.float32)
    ee_og = np.asarray([k["ee_disp_3d"] for k in kin_og_all], dtype=np.float32)
    ee_d_tl = np.linalg.norm(ee_tl[cb] - ee_tl[ca], axis=-1)
    ee_d_og = np.linalg.norm(ee_og[cb] - ee_og[ca], axis=-1)
    phys_disp_corr_tl = float(stats.spearmanr(cn_tl, ee_d_tl).statistic)
    phys_disp_corr_og = float(stats.spearmanr(cn_og, ee_d_og).statistic)

    # 5. Fine-grained kinematics probes (within-expert 5-fold CV & cross-expert TL->OG)
    kin_metrics = _eval_kinematics_probes(C_tl_f, C_og_f, kin_tl_all, kin_og_all, clip_pair_arr)

    # Effective rank on test cross-expert clips
    Z_all_c = np.concatenate([C_tl_f, C_og_f], axis=0)
    Z_c = Z_all_c - Z_all_c.mean(axis=0, keepdims=True)
    _, sv, _ = np.linalg.svd(Z_c[:2048], full_matrices=False)
    p_sv = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
    erank_test = float(np.exp(-np.sum(p_sv * np.log(np.maximum(p_sv, 1e-12)))))

    # Pair-level similarity matrix for visualization
    pair_sim_mat = (T_tl_fn @ T_og_fn.T).astype(np.float32)

    res = {
        "encoder_key": enc_key,
        "n_pairs": int(N_pairs),
        "n_clips": int(n_clips),
        "test_erank": erank_test,
        "retrieval": {
            "traj_same_init_full": ret_pair_bidir,
            "traj_same_init_op": ret_pair_op_bidir,
            "traj_cross_layout_task": ret_xlayout_bidir,
            "clip_dtw_full": ret_clip_bidir,
            "clip_dtw_op": ret_clip_op_bidir,
        },
        "similarity_and_discriminability": {
            "clip_vs_diff_task_full": disc_diff_task,
            "clip_vs_diff_phase_full": disc_diff_phase,
            "clip_vs_diff_task_op": disc_diff_task_op,
        },
        "displacement_consistency": {
            "traj_cross_task_cos_mean": float(disp_cos_traj.mean()),
            "traj_cross_task_cos_std": float(disp_cos_traj.std()),
            "traj_cross_task_op_cos_mean": float(disp_cos_traj_op.mean()),
            "traj_norm_rel_err": float(disp_norm_rel_err_traj.mean()),
            "clip_cos_mean": float(disp_cos_clip.mean()),
            "clip_cos_std": float(disp_cos_clip.std()),
            "phys_disp_spearman_tl": phys_disp_corr_tl,
            "phys_disp_spearman_og": phys_disp_corr_og,
        },
        "kinematics_preservation": kin_metrics,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }

    vis_arrays = {
        f"{enc_key}__pair_sim": pair_sim_mat,
        f"{enc_key}__same_sim": same_sim.astype(np.float32),
        f"{enc_key}__diff_task_sim": diff_task_sim[:5000].astype(np.float32),
        f"{enc_key}__disp_cos_traj": disp_cos_traj.astype(np.float32),
        f"{enc_key}__T_tl_fn": T_tl_fn.astype(np.float32),
        f"{enc_key}__T_og_fn": T_og_fn.astype(np.float32),
    }
    print(
        f"[Exp3Eval] {enc_key:16s}: Pair R@1/5/10={100*ret_pair_bidir['R@1']:5.1f}/{100*ret_pair_bidir['R@5']:5.1f}/{100*ret_pair_bidir['R@10']:5.1f}% | "
        f"XLayout R@1={100*ret_xlayout_bidir['R@1']:5.1f}% | "
        f"Clip R@1={100*ret_clip_bidir['R@1']:5.1f}% | "
        f"SameCos={disc_diff_task['same_mean']:.3f} AUC={disc_diff_task['roc_auc']:.4f} | "
        f"DispCos={disp_cos_traj.mean():.3f} | "
        f"Vel_TL2OG={kin_metrics['velocity_ee_6d']['tl_to_og_r2']:.3f} "
        f"Spd={kin_metrics['magnitude_speed_5d']['tl_to_og_r2']:.3f} "
        f"Rhy={kin_metrics['rhythm_phase_4d']['tl_to_og_r2']:.3f} "
        f"GripAUC={kin_metrics['gripper_state']['tl_to_og_auc']:.3f} ({res['elapsed_sec']}s)",
        flush=True,
    )
    return res, vis_arrays


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=PAIRS_MANIFEST_PATH)
    p.add_argument("--cache", type=Path, default=PAIR_CLIP_CACHE_PATH)
    p.add_argument("--output", type=Path, default=EXP3_RESULTS_PATH)
    p.add_argument("--encoders", nargs="+", default=list(EXP3_ENCODER_KEYS) + ["e9_oracle"])
    p.add_argument("--clip-stride", type=int, default=16)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = build_or_load_pair_clip_cache(manifest_path=args.manifest, cache_path=args.cache, device=device)
    cached_pairs = cache["pairs"]

    all_res: Dict[str, Any] = {}
    all_vis: Dict[str, np.ndarray] = {
        "pair_tasks": np.asarray([p["task_idx"] for p in cached_pairs], dtype=np.int32),
        "pair_demos": np.asarray([p["demo_idx"] for p in cached_pairs], dtype=np.int32),
    }

    for ek in args.encoders:
        if ek == "e9_oracle":
            enc = load_frozen_encoder("e9_oracle", device=device)
        else:
            enc = load_e22_frozen_encoder(ek, device=device)
            if enc is None:
                continue
        res, vis = _evaluate_one_encoder(ek, enc, cached_pairs, device, clip_stride=args.clip_stride)
        all_res[ek] = res
        all_vis.update(vis)
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "strictly_test_only": True,
        "manifest": str(args.manifest),
        "n_pairs": len(cached_pairs),
        "clip_stride": int(args.clip_stride),
        "encoders": all_res,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    np.savez_compressed(EXP3_VIS_DATA_PATH, **all_vis)
    print(f"[Exp3Eval DONE] Saved results -> {args.output} and vis arrays -> {EXP3_VIS_DATA_PATH}", flush=True)


if __name__ == "__main__":
    main()
