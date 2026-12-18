"""E34 Phase B Step 3: Comprehensive 3-Dataset Representation & Cross-Dataset Retrieval Analysis.

Compares:
  - `E33_B_mean_chain` (Seed 42): Chain-only B_reuse + Mean Centering
  - `E34_multi_B_mean` (Seed 42): 3-Dataset (Chain + Combination + RLBench-1800) B_reuse + Mean Centering
  (plus `E29_B_reuse` Seed 42 as initialization reference!)

Evaluates on strictly independent held-out Val/Test data across ALL THREE benchmarks
(plus `libero_unseen` 4-suite zero-shot transfer):
  1. Action Probe R^2 (Chain, Combination Val & Unseen-10, RLBench Val & Test & 12->6)
  2. 3D Object Motion R^2 (Chain E32 12D, Combination HDF5 12D, RLBench 3D metric RGB-D scene flow)
  3. Manipulation Stage / Contact / Gripper Phase Probes (all 3 datasets)
  4. Effective Rank, Anisotropy, Uniformity (per dataset + pooled 3-dataset space)
  5. Cross-Scene / Cross-Object / Cross-Variation Retrieval (all 3 datasets)
  6. Cross-Dataset Retrieval across all 6 directed pairs (Chain <-> Combo <-> RLBench)
     plus Cross-Dataset Reuse routing weights & cross-dataset forward prediction transfer
  7. Dataset Identity Probe (3-way & pairwise linear accuracy, MMD, centroid cosine, cross-dataset kNN)

All action/kinematic labels are strictly OFFLINE evaluation only.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_write_json
from e9 import DEFAULT_DENSE_CACHE_DIR
from e12.eval_suite import _ridge_fit_predict
from e16.video_relations import compute_clip_state_change_targets
from e18 import GEN_CACHE_DIR
from e25.phase_a_retrieval import load_action_stats_and_all_actions, load_shared_segment_context
from e29.eval_representation import (
    compute_macro_f1,
    encode_all_segments,
    encode_clips_from_arrays,
    fit_gpu_linear_classifier,
    load_e29_full_model,
)
from e30.eval_probes import eval_combination_probes, eval_rlbench_complementary_probes
from e32.build_kinematics_and_pairs import parse_xml_joints
from e32.run_diagnostics import (
    compute_geometry_and_controls,
    compute_spectral_and_collapse_stats,
    evaluate_linear_probes,
    evaluate_retrieval_and_multiscale,
    extract_repr_array,
    l2_normalize_np,
)

from . import (
    E18_RLBENCH_CACHE_DIR,
    E30_COMBO_CACHE_DIR,
    E30_RLBENCH_CACHE_DIR,
    E32_CACHE_DIR,
    E32_PAIRS_DIR,
    E34_REPR_DIR,
    LOCAL_WINDOW_LEN,
    OP_DIM,
    e29_breuse_ckpt,
    e33_bmean_ckpt,
    e34_multi_encoder_ckpt,
    ensure_dirs,
)


def _r2(pred: np.ndarray, gt: np.ndarray) -> float:
    var = float(((gt - gt.mean(0, keepdims=True)) ** 2).mean())
    return float(1.0 - np.mean((pred - gt) ** 2) / max(var, 1e-12))


def _compute_geom_metrics(Z: np.ndarray, device: torch.device, seed: int = 42) -> Dict[str, float]:
    """Effective Rank, Participation Ratio, Anisotropy (raw cosine), Uniformity (t=2 raw & centered)."""
    zt = torch.from_numpy(Z).to(device=device, dtype=torch.float64)
    N, D = zt.shape
    zc = zt - zt.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(float(N - 1), 1.0)
    ev = torch.linalg.eigvalsh(cov).clamp_min(0.0).flip(0)
    tot = ev.sum().clamp_min(1e-12)
    p = (ev / tot).clamp_min(1e-12)
    erank = float(torch.exp(-(p * torch.log(p)).sum()).item())
    pr = float((tot * tot / (ev * ev).sum().clamp_min(1e-12)).item())

    zn = F.normalize(zt.float(), dim=-1, eps=1e-6)
    aniso = float((zn.mean(dim=0).square().sum().item() * N - 1.0) / max(N - 1, 1))

    # Exact uniformity on up to 4096 random subsample (deterministic seed)
    rng = np.random.default_rng(seed)
    m = min(4096, N)
    sub = rng.choice(N, size=m, replace=False) if m < N else np.arange(N)
    zs = zn[sub]
    sim = zs @ zs.T
    sqd = (2.0 - 2.0 * sim).clamp_min(0.0)
    off = ~torch.eye(m, device=device, dtype=torch.bool)
    unif_raw = float((torch.logsumexp(-2.0 * sqd[off], dim=0) - math.log(int(off.sum().item()))).item())

    zsc = F.normalize(zc.float()[sub], dim=-1, eps=1e-6)
    simc = zsc @ zsc.T
    sqdc = (2.0 - 2.0 * simc).clamp_min(0.0)
    unif_cent = float((torch.logsumexp(-2.0 * sqdc[off], dim=0) - math.log(int(off.sum().item()))).item())

    return {
        "effective_rank": round(erank, 2),
        "participation_ratio": round(pr, 2),
        "anisotropy_raw": round(aniso, 5),
        "uniformity_raw": round(unif_raw, 4),
        "uniformity_centered": round(unif_cent, 4),
    }


def _classify_kinematic_stage_and_grip(
    dpos_xyz: np.ndarray,
    grip_seq: np.ndarray,
    *,
    closed_sign: int = -1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dataset-agnostic kinematic labels from `(N, 16, 3)` position deltas and `(N, 16)` signed gripper.

    Polarity note (audited in D4.4 Phase 0):
      - RLBench uses `closed_sign=-1` (`+1 = open, -1 = closed`).
      - LIBERO uses `closed_sign=+1` (`+1 = closed, -1 = open`).
      Default stays `-1` for legacy cache backward compatibility; LIBERO callers should pass `closed_sign=+1`.

    Returns:
      - `grip_bin`: `(N,)` 0=closed, 1=open (at clip midpoint)
      - `grip_phase`: `(N,)` 5-class: 0=open_static, 1=open_move, 2=closing(grasp), 3=closed_move, 4=opening(release)
      - `manip_stage`: `(N,)` 6-class: 0=approach_down, 1=grasp, 2=lift_up, 3=transport_closed, 4=place_down, 5=release/retreat
    """
    assert closed_sign in (-1, 1)
    open_seq = (-float(closed_sign)) * np.asarray(grip_seq, dtype=np.float32)
    N = len(dpos_xyz)
    net = dpos_xyz.sum(axis=1)  # (N, 3)
    dz = net[:, 2]
    dxy = np.linalg.norm(net[:, :2], axis=-1)
    spd = np.linalg.norm(net, axis=-1)
    spd_med = float(np.median(spd)) if N > 0 else 1e-3

    g_start = open_seq[:, :4].mean(axis=1)
    g_end = open_seq[:, -4:].mean(axis=1)
    g_mid = open_seq[:, 6:10].mean(axis=1)
    grip_bin = (g_mid > 0.0).astype(np.int64)

    closing = (g_start > 0.0) & (g_end < 0.0)
    opening = (g_start < 0.0) & (g_end > 0.0)
    is_closed = (g_mid <= 0.0) & (~closing) & (~opening)

    grip_phase = np.zeros(N, dtype=np.int64)
    grip_phase[(~is_closed) & (spd > 0.35 * spd_med)] = 1
    grip_phase[closing] = 2
    grip_phase[is_closed] = 3
    grip_phase[opening] = 4

    # 6-class manipulation stage
    manip_stage = np.zeros(N, dtype=np.int64)
    for i in range(N):
        if closing[i]:
            manip_stage[i] = 1  # grasp
        elif opening[i]:
            manip_stage[i] = 5  # release
        elif is_closed[i]:
            if dz[i] > 0.25 * max(dxy[i], 0.3 * spd_med):
                manip_stage[i] = 2  # lift_up
            elif dz[i] < -0.25 * max(dxy[i], 0.3 * spd_med):
                manip_stage[i] = 4  # place_down
            else:
                manip_stage[i] = 3  # transport_closed
        else:
            if dz[i] > 0.25 * max(dxy[i], 0.3 * spd_med):
                manip_stage[i] = 5  # retreat_up
            else:
                manip_stage[i] = 0  # approach

    return grip_bin, grip_phase, manip_stage


def _extract_combo_test_3d_kinematics() -> Dict[str, Any]:
    """Extract 12D 3D object motion & physical contact/stage labels for Combination unseen-10 test clips."""
    cache_path = E34_REPR_DIR / "combo_test_kinematics.npz"
    eps = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())
    el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    a7 = np.load(E30_COMBO_CACHE_DIR / "actions_7d.npy", allow_pickle=False)

    ep_l, fr_l, task_l = [], [], []
    test_eps = [i for i, e in enumerate(eps) if e["fold"] == "test"]
    tasks = sorted({eps[i]["task"] for i in test_eps})
    t2i = {t: i for i, t in enumerate(tasks)}
    for ei in test_eps:
        T = int(el[ei])
        fs = np.arange(0, max(1, T - LOCAL_WINDOW_LEN + 1), 8, dtype=np.int64)
        ep_l.append(np.full(len(fs), ei, dtype=np.int64))
        fr_l.append(fs)
        task_l.append(np.full(len(fs), t2i[eps[ei]["task"]], dtype=np.int64))

    ep_arr = np.concatenate(ep_l)
    fr_arr = np.concatenate(fr_l)
    tid_arr = np.concatenate(task_l)
    N = len(ep_arr)

    if cache_path.is_file():
        d = np.load(cache_path, allow_pickle=False)
        return {k: d[k] for k in d.files}

    # Extract true 3D object motion (12D) + contact binary from Combination test HDF5 files
    obj_motion_12d = np.zeros((N, 12), dtype=np.float32)
    obj_moved_flag = np.zeros(N, dtype=np.int64)
    by_h5: Dict[str, List[int]] = defaultdict(list)
    for ei in test_eps:
        by_h5[eps[ei]["h5_path"]].append(ei)

    ep_to_clip_idxs: Dict[int, np.ndarray] = {}
    for ei in test_eps:
        ep_to_clip_idxs[ei] = np.flatnonzero(ep_arr == ei)

    for h5p, ei_list in sorted(by_h5.items()):
        with h5py.File(h5p, "r") as f:
            dg = f["data"]
            for ei in ei_list:
                cidxs = ep_to_clip_idxs[ei]
                if len(cidxs) == 0:
                    continue
                demo = dg[eps[ei]["demo_key"]]
                states = demo["states"][:]  # (T, n_state)
                ee_pos = demo["obs"]["ee_pos"][:].astype(np.float32)
                xml_str = demo.attrs.get("model_file", None)
                if xml_str is None:
                    xml_str = dg.attrs.get("model_file", "")
                if isinstance(xml_str, bytes):
                    xml_str = xml_str.decode("utf-8")
                free_js, art_js = parse_xml_joints(xml_str) if xml_str else ([], [])
                T = len(states)
                for ci in cidxs:
                    s0 = int(fr_arr[ci])
                    s1 = min(s0 + LOCAL_WINDOW_LEN - 1, T - 1)
                    sm = min(s0 + LOCAL_WINDOW_LEN // 2, T - 1)
                    # Find dominant moving free object in this clip
                    best_disp = 0.0
                    best_vec = np.zeros(12, dtype=np.float32)
                    for _, _, qoff in free_js:
                        if qoff + 3 <= states.shape[1]:
                            p0 = states[s0, qoff : qoff + 3].astype(np.float32)
                            pm = states[sm, qoff : qoff + 3].astype(np.float32)
                            p1 = states[s1, qoff : qoff + 3].astype(np.float32)
                            dp_all = p1 - p0
                            dist = float(np.linalg.norm(dp_all))
                            if dist > best_disp:
                                best_disp = dist
                                rel0 = p0 - ee_pos[s0]
                                rel1 = p1 - ee_pos[s1]
                                best_vec = np.concatenate([
                                    dp_all, pm - p0, p1 - pm, rel1 - rel0
                                ]).astype(np.float32)
                    # Also check articulated joints (drawer)
                    for _, _, qoff in art_js:
                        if qoff < states.shape[1]:
                            dq = float(states[s1, qoff] - states[s0, qoff])
                            if abs(dq) > best_disp:
                                best_disp = abs(dq)
                                best_vec[0] = dq
                                best_vec[3] = float(states[sm, qoff] - states[s0, qoff])
                                best_vec[6] = float(states[s1, qoff] - states[sm, qoff])
                    obj_motion_12d[ci] = best_vec
                    obj_moved_flag[ci] = 1 if best_disp > 0.01 else 0

    win = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
    g_idx = fo[ep_arr][:, None] + np.minimum(fr_arr[:, None] + win, (el[ep_arr] - 1)[:, None])
    a7_seq = a7[g_idx].astype(np.float32)
    grip_bin, grip_phase, manip_stage = _classify_kinematic_stage_and_grip(a7_seq[:, :, :3], a7_seq[:, :, 6])

    out = {
        "ep_arr": ep_arr,
        "fr_arr": fr_arr,
        "tid_arr": tid_arr,
        "a7_seq": a7_seq,
        "obj_motion_12d": obj_motion_12d,
        "obj_moved_flag": obj_moved_flag,
        "grip_bin": grip_bin,
        "grip_phase": grip_phase,
        "manip_stage": manip_stage,
    }
    np.savez_compressed(cache_path, **out)
    return out


def _build_rlbench_eval_kinematics() -> Dict[str, Any]:
    """Build Val+Test clip kinematics for RLBench-18 (physical actions, 3D RGB-D scene flow, stage/grip)."""
    eps = json.loads((E30_RLBENCH_CACHE_DIR / "episodes.json").read_text())
    el = np.load(E30_RLBENCH_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    fo = np.load(E30_RLBENCH_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    a7_phys = np.load(E30_RLBENCH_CACHE_DIR / "actions_7d.npy", allow_pickle=False)
    flow3d = np.load(E18_RLBENCH_CACHE_DIR / "flow3d_features.npy", allow_pickle=False)  # (N_f, 2, 48) fp16

    tasks = sorted({e["task"] for e in eps})
    t2i = {t: i for i, t in enumerate(tasks)}
    ep_l, fr_l, tid_l, var_l, fold_l = [], [], [], [], []
    for ei, row in enumerate(eps):
        if row["fold"] not in ("val", "test"):
            continue
        T = int(el[ei])
        fs = np.arange(0, max(1, T - LOCAL_WINDOW_LEN + 1), 8, dtype=np.int64)
        ep_l.append(np.full(len(fs), ei, dtype=np.int64))
        fr_l.append(fs)
        tid_l.append(np.full(len(fs), t2i[row["task"]], dtype=np.int64))
        var_l.append(np.full(len(fs), int(row.get("variation", 0)), dtype=np.int64))
        fold_l.extend([row["fold"]] * len(fs))

    ep_arr = np.concatenate(ep_l)
    fr_arr = np.concatenate(fr_l)
    tid_arr = np.concatenate(tid_l)
    var_arr = np.concatenate(var_l)
    fold_arr = np.array(fold_l, dtype=object)

    win = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
    g_idx = fo[ep_arr][:, None] + np.minimum(fr_arr[:, None] + win, (el[ep_arr] - 1)[:, None])
    a7_seq = a7_phys[g_idx].astype(np.float32)  # (N, 16, 7) physical m/rad/grip
    # 3D metric RGB-D scene flow clip summary (front camera world-frame 3D velocity + centroid disp: 12D)
    f3 = flow3d[g_idx].astype(np.float32)  # (N, 16, 2, 48)
    # Front cam [0:3] active world 3D vel, [15:18] active 3D centroid disp, averaged in 2 halves -> 12D
    f3_front_h1 = np.concatenate([f3[:, :8, 0, 0:3].mean(1), f3[:, :8, 0, 15:18].mean(1)], axis=-1)
    f3_front_h2 = np.concatenate([f3[:, 8:, 0, 0:3].mean(1), f3[:, 8:, 0, 15:18].mean(1)], axis=-1)
    obj_motion_3d = np.concatenate([f3_front_h1, f3_front_h2], axis=-1).astype(np.float32)  # (N, 12)
    f3_speed = f3[:, :, 0, 12].mean(axis=1)
    active_contact_flag = (f3_speed > float(np.median(f3_speed))).astype(np.int64)

    grip_bin, grip_phase, manip_stage = _classify_kinematic_stage_and_grip(a7_seq[:, :, :3], a7_seq[:, :, 6])

    return {
        "ep_arr": ep_arr,
        "fr_arr": fr_arr,
        "tid_arr": tid_arr,
        "var_arr": var_arr,
        "fold_arr": fold_arr,
        "a7_seq": a7_seq,
        "obj_motion_3d": obj_motion_3d,
        "active_contact_flag": active_contact_flag,
        "grip_bin": grip_bin,
        "grip_phase": grip_phase,
        "manip_stage": manip_stage,
    }


def _eval_within_dataset_probes_and_retrieval(
    Z_op: np.ndarray,
    Z_full: np.ndarray,
    ep_arr: np.ndarray,
    tid_arr: np.ndarray,
    a7_seq: np.ndarray,
    obj_motion: np.ndarray,
    contact_flag: np.ndarray,
    grip_phase: np.ndarray,
    manip_stage: np.ndarray,
    device: torch.device,
    seed: int = 42,
    var_arr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Episode-disjoint probes (3D Object Motion, Manip Stage, Contact, Gripper) + Cross-Scene/Task Retrieval."""
    uniq_eps = np.unique(ep_arr)
    rng = np.random.default_rng(seed + 3410)
    perm_eps = rng.permutation(uniq_eps)
    tr_eps = set(perm_eps[: len(perm_eps) // 2].tolist())
    tr_m = np.array([int(e) in tr_eps for e in ep_arr], dtype=bool)
    te_m = ~tr_m

    # 3D Object Motion R^2 (disjoint)
    pred_obj_op, _ = _ridge_fit_predict(Z_op[tr_m], obj_motion[tr_m], Z_op[te_m], device=device)
    pred_obj_full, _ = _ridge_fit_predict(Z_full[tr_m], obj_motion[tr_m], Z_full[te_m], device=device)
    obj_r2_op = _r2(pred_obj_op, obj_motion[te_m])
    obj_r2_full = _r2(pred_obj_full, obj_motion[te_m])

    # Action Probe R^2 (disjoint)
    a7_f = a7_seq.reshape(len(ep_arr), -1)
    pred_a_op, _ = _ridge_fit_predict(Z_op[tr_m], a7_f[tr_m], Z_op[te_m], device=device)
    pred_a_full, _ = _ridge_fit_predict(Z_full[tr_m], a7_f[tr_m], Z_full[te_m], device=device)

    # Manipulation Stage (6-class), Gripper Phase (5-class), Contact/Active (2-class) Linear Probes on z_op
    stage_p = fit_gpu_linear_classifier(Z_op[tr_m], manip_stage[tr_m], Z_op[te_m], num_classes=6, device=device, seed=seed)
    grip_p = fit_gpu_linear_classifier(Z_op[tr_m], grip_phase[tr_m], Z_op[te_m], num_classes=5, device=device, seed=seed)
    cont_p = fit_gpu_linear_classifier(Z_op[tr_m], contact_flag[tr_m], Z_op[te_m], num_classes=2, device=device, seed=seed)

    stage_acc = float((stage_p == manip_stage[te_m]).mean())
    stage_f1 = float(compute_macro_f1(manip_stage[te_m], stage_p, 6))
    grip_f1 = float(compute_macro_f1(grip_phase[te_m], grip_p, 5))
    cont_f1 = float(compute_macro_f1(contact_flag[te_m], cont_p, 2))

    # Retrieval on z_op (strictly excluding same episode!)
    N = len(Z_op)
    q_n = min(1500, N)
    q_idx = rng.choice(N, size=q_n, replace=False) if q_n < N else np.arange(N)
    zn = torch.from_numpy(l2_normalize_np(Z_op)).to(device)
    # Normalized action direction for behavioral similarity
    dpos_net = a7_seq[:, :, :3].sum(axis=1)
    dpos_n = dpos_net / np.maximum(np.linalg.norm(dpos_net, axis=-1, keepdims=True), 1e-6)
    a_std = a7_f.std(axis=0, keepdims=True).clip(min=1e-4)
    a_norm = (a7_f - a7_f.mean(axis=0, keepdims=True)) / a_std

    sim = (zn[q_idx] @ zn.T).cpu().numpy()
    q_ep = ep_arr[q_idx]
    q_tid = tid_arr[q_idx]
    q_st = manip_stage[q_idx]

    # 1) Cross-Episode Overall Retrieval (same manip_stage match + top-1 D_act)
    r1_stage, r5_stage, dact1_all = [], [], []
    # 2) Cross-Task / Cross-Object Retrieval (tid != q_tid)
    r1_ct_stage, r5_ct_stage, dact1_ct, cos1_ct = [], [], [], []
    # 3) Cross-Scene / Cross-Variation Retrieval (same task, diff episode; if var_arr, diff variation when possible)
    r1_cs_stage, dact1_cs = [], []

    for i in range(q_n):
        row = sim[i].copy()
        row[ep_arr == q_ep[i]] = -1e9
        top5 = np.argpartition(-row, 5)[:5]
        top5 = top5[np.argsort(-row[top5])]
        r1_stage.append(float(manip_stage[top5[0]] == q_st[i]))
        r5_stage.append(float(np.any(manip_stage[top5] == q_st[i])))
        dact1_all.append(float(np.mean(np.abs(a_norm[q_idx[i]] - a_norm[top5[0]]))))

        # Cross-task/object
        row_ct = row.copy()
        row_ct[tid_arr == q_tid[i]] = -1e9
        if np.max(row_ct) > -1e8:
            t5_ct = np.argpartition(-row_ct, 5)[:5]
            t5_ct = t5_ct[np.argsort(-row_ct[t5_ct])]
            r1_ct_stage.append(float(manip_stage[t5_ct[0]] == q_st[i]))
            r5_ct_stage.append(float(np.any(manip_stage[t5_ct] == q_st[i])))
            dact1_ct.append(float(np.mean(np.abs(a_norm[q_idx[i]] - a_norm[t5_ct[0]]))))
            cos1_ct.append(float(np.dot(dpos_n[q_idx[i]], dpos_n[t5_ct[0]])))

        # Same-task cross-episode/cross-variation
        row_cs = row.copy()
        row_cs[tid_arr != q_tid[i]] = -1e9
        if var_arr is not None:
            diff_var = (tid_arr == q_tid[i]) & (var_arr != var_arr[q_idx[i]]) & (ep_arr != q_ep[i])
            if np.any(diff_var):
                row_cs[~diff_var] = -1e9
        if np.max(row_cs) > -1e8:
            t1_cs = int(np.argmax(row_cs))
            r1_cs_stage.append(float(manip_stage[t1_cs] == q_st[i]))
            dact1_cs.append(float(np.mean(np.abs(a_norm[q_idx[i]] - a_norm[t1_cs]))))

    return {
        "action_probe_r2_disjoint_zop": round(_r2(pred_a_op, a7_f[te_m]), 4),
        "action_probe_r2_disjoint_full": round(_r2(pred_a_full, a7_f[te_m]), 4),
        "obj_motion_3d_r2_zop": round(obj_r2_op, 4),
        "obj_motion_3d_r2_full": round(obj_r2_full, 4),
        "manip_stage_acc_pct": round(100.0 * stage_acc, 2),
        "manip_stage_macro_f1_pct": round(100.0 * stage_f1, 2),
        "gripper_phase_macro_f1_pct": round(100.0 * grip_f1, 2),
        "contact_state_macro_f1_pct": round(100.0 * cont_f1, 2),
        "retrieval_overall_stage_r1_pct": round(100.0 * float(np.mean(r1_stage)), 2),
        "retrieval_overall_stage_r5_pct": round(100.0 * float(np.mean(r5_stage)), 2),
        "retrieval_overall_top1_dact": round(float(np.mean(dact1_all)), 4),
        "retrieval_cross_obj_task_stage_r1_pct": round(100.0 * float(np.mean(r1_ct_stage)), 2),
        "retrieval_cross_obj_task_stage_r5_pct": round(100.0 * float(np.mean(r5_ct_stage)), 2),
        "retrieval_cross_obj_task_top1_dact": round(float(np.mean(dact1_ct)), 4),
        "retrieval_cross_obj_task_top1_dir_cos": round(float(np.mean(cos1_ct)), 4),
        "retrieval_cross_scene_var_stage_r1_pct": round(100.0 * float(np.mean(r1_cs_stage)), 2),
        "retrieval_cross_scene_var_top1_dact": round(float(np.mean(dact1_cs)), 4),
    }


def _eval_cross_dataset_and_identity(
    ds_packs: Dict[str, Dict[str, Any]],
    model: torch.nn.Module,
    device: torch.device,
    n_per_ds: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Cross-Dataset Retrieval (6 directed pairs), Dataset Identity Probe, MMD, and Cross-Dataset Reuse."""
    ds_names = ("chain", "combination", "rlbench")
    rng = np.random.default_rng(seed + 3499)

    sub: Dict[str, Dict[str, np.ndarray]] = {}
    for name in ds_names:
        pk = ds_packs[name]
        N = len(pk["Z_op"])
        m = min(n_per_ds, N)
        idx = rng.choice(N, size=m, replace=False) if m < N else np.arange(N)
        sub[name] = {k: v[idx] for k, v in pk.items() if isinstance(v, np.ndarray)}

    # 1. Pooled 3-dataset geometry (z_op & z_full)
    Zop_pool = np.concatenate([sub[n]["Z_op"] for n in ds_names], axis=0)
    Zfull_pool = np.concatenate([sub[n]["Z_full"] for n in ds_names], axis=0)
    V0_pool = np.concatenate([sub[n]["V0"] for n in ds_names], axis=0)
    ds_labels = np.concatenate([np.full(len(sub[n]["Z_op"]), i, dtype=np.int64) for i, n in enumerate(ds_names)])
    ep_pool = np.concatenate([sub[n]["ep_id"] + i * 100000 for i, n in enumerate(ds_names)])

    pooled_geom_zop = _compute_geom_metrics(Zop_pool, device, seed=seed)
    pooled_geom_full = _compute_geom_metrics(Zfull_pool, device, seed=seed)

    # 2. Dataset Identity Probe (episode-disjoint 50/50 split) on z_op, z_full, and raw CLIP v0
    uniq_ep = np.unique(ep_pool)
    perm_ep = rng.permutation(uniq_ep)
    tr_ep_set = set(perm_ep[: len(perm_ep) // 2].tolist())
    tr_m = np.array([int(e) in tr_ep_set for e in ep_pool], dtype=bool)
    te_m = ~tr_m

    def _id_probe(X: np.ndarray, y: np.ndarray, n_cls: int) -> float:
        pred = fit_gpu_linear_classifier(X[tr_m], y[tr_m], X[te_m], num_classes=n_cls, device=device, seed=seed)
        return round(100.0 * float((pred == y[te_m]).mean()), 2)

    id_3way = {
        "z_op_acc_pct": _id_probe(Zop_pool, ds_labels, 3),
        "z_full_acc_pct": _id_probe(Zfull_pool, ds_labels, 3),
        "clip_v0_acc_pct": _id_probe(V0_pool, ds_labels, 3),
    }

    # Pairwise Dataset Identity Probe + Centroid Cosine + Linear MMD^2 on L2-normalized z_op
    zn_by_ds = {n: torch.from_numpy(l2_normalize_np(sub[n]["Z_op"])).to(device) for n in ds_names}
    pairwise_domain: Dict[str, Any] = {}
    for i in range(3):
        for j in range(i + 1, 3):
            ni, nj = ds_names[i], ds_names[j]
            mask_ij = (ds_labels == i) | (ds_labels == j)
            y_ij = (ds_labels[mask_ij] == j).astype(np.int64)
            tr_ij = tr_m[mask_ij]
            te_ij = te_m[mask_ij]
            p_op = fit_gpu_linear_classifier(Zop_pool[mask_ij][tr_ij], y_ij[tr_ij], Zop_pool[mask_ij][te_ij], num_classes=2, device=device, seed=seed)
            p_v0 = fit_gpu_linear_classifier(V0_pool[mask_ij][tr_ij], y_ij[tr_ij], V0_pool[mask_ij][te_ij], num_classes=2, device=device, seed=seed)

            mu_i = zn_by_ds[ni].mean(dim=0)
            mu_j = zn_by_ds[nj].mean(dim=0)
            centroid_cos = float(F.cosine_similarity(mu_i[None], mu_j[None]).item())
            mmd_lin = float((mu_i - mu_j).square().sum().item())
            pairwise_domain[f"{ni}_vs_{nj}"] = {
                "z_op_id_acc_pct": round(100.0 * float((p_op == y_ij[te_ij]).mean()), 2),
                "clip_v0_id_acc_pct": round(100.0 * float((p_v0 == y_ij[te_ij]).mean()), 2),
                "centroid_cosine_zop": round(centroid_cos, 4),
                "linear_mmd2_zop": round(mmd_lin, 5),
            }

    # Pooled kNN cross-dataset neighbor fraction (unrestricted cosine kNN in pooled 3-dataset z_op)
    zn_pool = torch.from_numpy(l2_normalize_np(Zop_pool)).to(device)
    ep_t = torch.from_numpy(ep_pool).to(device)
    ds_t = torch.from_numpy(ds_labels).to(device)
    sim_pool = zn_pool @ zn_pool.T
    sim_pool.masked_fill_(ep_t[:, None] == ep_t[None, :], -1e9)
    top1_idx = sim_pool.argmax(dim=-1)
    top10_idx = sim_pool.topk(10, dim=-1).indices
    cross_ds_top1_frac = float((ds_t[top1_idx] != ds_t).float().mean().item())
    cross_ds_top10_frac = float((ds_t[top10_idx] != ds_t[:, None]).float().mean().item())

    # 3. Cross-Dataset Retrieval (all 6 ordered pairs A -> B, raw & dataset-centered z_op!)
    cross_ret: Dict[str, Any] = {}
    zn_cent_by_ds = {
        n: F.normalize(
            torch.from_numpy(sub[n]["Z_op"]).to(device) - torch.from_numpy(sub[n]["Z_op"]).to(device).mean(dim=0, keepdim=True),
            dim=-1,
            eps=1e-6,
        )
        for n in ds_names
    }

    for src in ds_names:
        for dst in ds_names:
            if src == dst:
                continue
            pair_key = f"{src}_to_{dst}"
            s_pk, d_pk = sub[src], sub[dst]
            # Raw cosine
            sim_raw = (zn_by_ds[src] @ zn_by_ds[dst].T).cpu().numpy()
            top1 = np.argmax(sim_raw, axis=1)
            top5 = np.argpartition(-sim_raw, 5, axis=1)[:, :5]

            # Centered cosine (per-dataset mean removed)
            sim_cent = (zn_cent_by_ds[src] @ zn_cent_by_ds[dst].T).cpu().numpy()
            top1_c = np.argmax(sim_cent, axis=1)

            # Random baseline expected matches
            rand_grip = float(np.mean(s_pk["grip_bin"][:, None] == d_pk["grip_bin"][None, :]))
            rand_stage = float(np.mean(s_pk["manip_stage"][:, None] == d_pk["manip_stage"][None, :]))

            # Vertical dz sign agreement on active-dz clips
            s_dz = s_pk["dz"]
            d_dz = d_pk["dz"]
            s_act = np.abs(s_dz) > np.percentile(np.abs(s_dz), 40)
            dz_agree_raw = float(np.mean(np.sign(s_dz[s_act]) == np.sign(d_dz[top1[s_act]])))
            dz_agree_cent = float(np.mean(np.sign(s_dz[s_act]) == np.sign(d_dz[top1_c[s_act]])))
            dz_rand = float(np.mean(np.sign(s_dz[s_act])[:, None] == np.sign(d_dz)[None, :]))

            # Stage R@1 and R@5
            stage_r1 = float(np.mean(s_pk["manip_stage"] == d_pk["manip_stage"][top1]))
            stage_r5 = float(np.mean(np.any(s_pk["manip_stage"][:, None] == d_pk["manip_stage"][top5], axis=1)))
            stage_r1_c = float(np.mean(s_pk["manip_stage"] == d_pk["manip_stage"][top1_c]))

            grip_r1 = float(np.mean(s_pk["grip_bin"] == d_pk["grip_bin"][top1]))
            grip_r1_c = float(np.mean(s_pk["grip_bin"] == d_pk["grip_bin"][top1_c]))
            gphase_r1 = float(np.mean(s_pk["grip_phase"] == d_pk["grip_phase"][top1]))

            cross_ret[pair_key] = {
                "raw_top1_cos": round(float(np.max(sim_raw, axis=1).mean()), 4),
                "grip_state_r1_pct": round(100.0 * grip_r1, 2),
                "grip_state_r1_centered_pct": round(100.0 * grip_r1_c, 2),
                "grip_state_random_pct": round(100.0 * rand_grip, 2),
                "grip_phase_r1_pct": round(100.0 * gphase_r1, 2),
                "manip_stage_r1_pct": round(100.0 * stage_r1, 2),
                "manip_stage_r5_pct": round(100.0 * stage_r5, 2),
                "manip_stage_r1_centered_pct": round(100.0 * stage_r1_c, 2),
                "manip_stage_random_pct": round(100.0 * rand_stage, 2),
                "vertical_dz_sign_r1_pct": round(100.0 * dz_agree_raw, 2),
                "vertical_dz_sign_r1_centered_pct": round(100.0 * dz_agree_cent, 2),
                "vertical_dz_sign_random_pct": round(100.0 * dz_rand, 2),
            }

    # 4. Cross-Dataset Reuse Module Diagnostics (3x3 routing weights + cross-dataset forward prediction error reduction!)
    donor_mat = np.zeros((3, 3), dtype=np.float64)
    cross_ds_reuse_red: Dict[str, Any] = {}
    if getattr(model, "reuse_module", None) is not None:
        m_sub = 192
        z_l, ep_l, ds_l, rgb_l, pad_l = [], [], [], [], []
        for di, name in enumerate(ds_names):
            z_l.append(torch.from_numpy(sub[name]["Z_op"][:m_sub]).to(device))
            ep_l.append(torch.from_numpy(sub[name]["ep_id"][:m_sub] + di * 100000).to(device))
            ds_l.append(torch.full((m_sub,), di, dtype=torch.long, device=device))
            rgb_l.append(torch.from_numpy(sub[name]["clip_rgb"][:m_sub]).to(device))
            pad_l.append(torch.from_numpy(sub[name]["clip_pad"][:m_sub]).to(device))
        Z_r = torch.cat(z_l, dim=0)
        EP_r = torch.cat(ep_l, dim=0)
        DS_r = torch.cat(ds_l, dim=0)
        RGB_r = torch.cat(rgb_l, dim=0)
        PAD_r = torch.cat(pad_l, dim=0)

        with torch.no_grad():
            valid_all = EP_r[:, None] != EP_r[None, :]
            W_all, _, _ = model.reuse_module.compute_relation_weights(Z_r, valid_all)
            for qd in range(3):
                qm = DS_r == qd
                for dd in range(3):
                    dm = DS_r == dd
                    donor_mat[qd, dd] = float(W_all[qm][:, dm].sum(dim=-1).mean().item())

            # Measure cross-dataset forward prediction MSE reduction using strictly OTHER-dataset donors!
            tg = compute_clip_state_change_targets(RGB_r, PAD_r, None)
            v0 = tg["v0"].float()
            dv = tg["delta_v_seg"].float()
            sv = tg["seg_valid"].float()
            for qd, qn in enumerate(ds_names):
                qm = DS_r == qd
                # Self-z prediction
                pred_self, _ = model.reuse_module.forward_pred(v0[qm], Z_r[qm])
                mse_self = float((((pred_self - dv[qm]).square().mean((2, 3)) * sv[qm]).sum() / sv[qm].sum().clamp_min(1.0)).item())
                for dd, dn in enumerate(ds_names):
                    if qd == dd:
                        continue
                    dm = DS_r == dd
                    # Restrict donors strictly to dataset `dd`!
                    valid_qd = torch.zeros((int(qm.sum()), int(dm.sum())), device=device, dtype=torch.bool)
                    valid_qd[:] = True
                    qn_v = F.normalize(model.reuse_module.q_proj(Z_r[qm]), dim=-1)
                    kn_v = F.normalize(model.reuse_module.k_proj(Z_r[dm]), dim=-1)
                    temp = model.reuse_module.log_temp.exp().clamp(0.05, 0.5)
                    logits = (qn_v @ kn_v.T) / temp
                    k_eff = min(16, logits.shape[1])
                    tk = logits.topk(k_eff, dim=-1)
                    w_qd = torch.softmax(tk.values, dim=-1)
                    z_don = (w_qd.unsqueeze(-1) * Z_r[dm][tk.indices]).sum(dim=1)
                    pred_xds, _ = model.reuse_module.forward_pred(v0[qm], z_don)
                    mse_xds = float((((pred_xds - dv[qm]).square().mean((2, 3)) * sv[qm]).sum() / sv[qm].sum().clamp_min(1.0)).item())

                    # Random donor baseline from dataset `dd`
                    rand_perm = torch.randperm(int(dm.sum()), device=device)[: int(qm.sum())]
                    pred_rnd, _ = model.reuse_module.forward_pred(v0[qm], Z_r[dm][rand_perm])
                    mse_rnd = float((((pred_rnd - dv[qm]).square().mean((2, 3)) * sv[qm]).sum() / sv[qm].sum().clamp_min(1.0)).item())
                    red_pct = 100.0 * (mse_rnd - mse_xds) / max(mse_rnd, 1e-12)
                    cross_ds_reuse_red[f"{qn}_from_{dn}"] = {
                        "self_mse": round(mse_self, 6),
                        "cross_ds_donor_mse": round(mse_xds, 6),
                        "random_ds_donor_mse": round(mse_rnd, 6),
                        "error_reduction_vs_rand_pct": round(red_pct, 2),
                    }

    return {
        "pooled_geometry_zop": pooled_geom_zop,
        "pooled_geometry_full": pooled_geom_full,
        "dataset_identity_probe_3way": id_3way,
        "pairwise_domain_shift": pairwise_domain,
        "pooled_knn_cross_dataset_top1_pct": round(100.0 * cross_ds_top1_frac, 2),
        "pooled_knn_cross_dataset_top10_pct": round(100.0 * cross_ds_top10_frac, 2),
        "cross_dataset_retrieval": cross_ret,
        "reuse_module_3x3_donor_weights": {
            "order": list(ds_names),
            "matrix": [[round(float(x), 4) for x in row] for row in donor_mat.tolist()],
            "cross_dataset_total_weight_pct": round(100.0 * float(1.0 - np.trace(donor_mat) / 3.0), 2),
        },
        "cross_dataset_reuse_forward_transfer": cross_ds_reuse_red,
    }


def _gather_clip_rgb_sample(
    ff: np.ndarray,
    fo: np.ndarray,
    el: np.ndarray,
    ep_arr: np.ndarray,
    fr_arr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    win = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
    raw = fr_arr[:, None] + win
    pad = raw >= el[ep_arr][:, None]
    clamped = np.minimum(raw, np.maximum(el[ep_arr] - 1, 0)[:, None])
    g_idx = fo[ep_arr][:, None] + clamped
    rgb = np.asarray(ff[g_idx], dtype=np.float32)
    rgb[pad] = 0.0
    return rgb, pad


def evaluate_encoder_full(
    name: str,
    ckpt_path: Path,
    device: torch.device,
    *,
    ctx: Dict[str, Any],
    v100_ff: np.ndarray,
    v100_fo: np.ndarray,
    v100_kin: Dict[str, Any],
    v100_pairs: Dict[str, Any],
    v100_a10_s5: np.ndarray,
    lu_ff: np.ndarray,
    lu_fo: np.ndarray,
    lu_el: np.ndarray,
    lu_kin: Dict[str, Any],
    lu_pairs: Dict[str, Any],
    combo_kin: Dict[str, Any],
    rlb_kin: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.monotonic()
    print(f"\n[E34 ReprEval] === Evaluating {name} ({ckpt_path}) ===", flush=True)
    model, pl = load_e29_full_model(ckpt_path, device)
    enc = model.local_encoder
    assert not any(p.requires_grad for p in enc.parameters())

    # 1. Chain val_v100 & S5 (exact E32/E33 protocol)
    b_val = encode_all_segments(
        enc, v100_ff, v100_fo, ctx["ep_lengths"], ctx["seg_ep_ids"], ctx["anchor_steps"],
        ctx["val_global_seg_idx"], device, batch_size=2048,
    )
    b_s5 = encode_all_segments(
        enc, v100_ff, v100_fo, ctx["ep_lengths"], ctx["seg_ep_ids"], ctx["anchor_steps"],
        ctx["s5_global_seg_idx"], device, batch_size=2048,
    )
    Z_val_op = extract_repr_array(b_val, "z_op")
    Z_val_full = extract_repr_array(b_val, "z_full")
    Z_s5_op = extract_repr_array(b_s5, "z_op")
    Z_s5_full = extract_repr_array(b_s5, "z_full")

    chain_spec = compute_spectral_and_collapse_stats(Z_val_op, device, b_tokens_fp16=b_val, repr_name="z_op")
    chain_geom, _ = compute_geometry_and_controls(Z_val_op, v100_kin, v100_pairs, device)
    chain_ret, _ = evaluate_retrieval_and_multiscale(Z_val_op, v100_kin, v100_pairs, device, save_top10=False)
    chain_probes_op = evaluate_linear_probes(Z_val_op, v100_kin, device, Z_s5=Z_s5_op, A10_s5=v100_a10_s5, seed=42)
    chain_probes_full = evaluate_linear_probes(Z_val_full, v100_kin, device, Z_s5=Z_s5_full, A10_s5=v100_a10_s5, seed=42)
    chain_geom_simple = _compute_geom_metrics(Z_val_op, device, seed=42)

    # 2. libero_unseen (4 unseen LIBERO suites, exact E32/E33 protocol)
    z_lu_f32, _ = encode_clips_from_arrays(
        enc, lu_ff, lu_fo, lu_el,
        np.asarray(lu_kin["ep_ids"], dtype=np.int64), np.asarray(lu_kin["seg_starts"], dtype=np.int64),
        device, batch_size=1024,
    )
    b_lu = torch.from_numpy(z_lu_f32).half()
    Z_lu_op = extract_repr_array(b_lu, "z_op")
    lu_spec = compute_spectral_and_collapse_stats(Z_lu_op, device, b_tokens_fp16=b_lu, repr_name="z_op")
    lu_geom, _ = compute_geometry_and_controls(Z_lu_op, lu_kin, lu_pairs, device)
    lu_ret, _ = evaluate_retrieval_and_multiscale(Z_lu_op, lu_kin, lu_pairs, device, save_top10=False)
    lu_probes_op = evaluate_linear_probes(Z_lu_op, lu_kin, device, seed=42)

    # 3. LIBERO Spatial Combination (E30 official probes + 3D object motion + stage/contact + retrieval)
    combo_e30_probes = eval_combination_probes(enc, device, seed=42)
    c_ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    c_fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    c_el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    Z_co4, V0_co = encode_clips_from_arrays(
        enc, c_ff, c_fo, c_el, combo_kin["ep_arr"], combo_kin["fr_arr"], device, batch_size=1024
    )
    Z_co_op = Z_co4[:, :, :OP_DIM].reshape(len(Z_co4), -1)
    Z_co_full = Z_co4.reshape(len(Z_co4), -1)
    combo_geom = _compute_geom_metrics(Z_co_op, device, seed=42)
    combo_ext = _eval_within_dataset_probes_and_retrieval(
        Z_co_op, Z_co_full,
        combo_kin["ep_arr"], combo_kin["tid_arr"], combo_kin["a7_seq"],
        combo_kin["obj_motion_12d"], combo_kin["obj_moved_flag"],
        combo_kin["grip_phase"], combo_kin["manip_stage"],
        device=device, seed=42,
    )

    # 4. RLBench-18 (E30 official S5 & 12->6 probes + 3D RGB-D scene flow + stage/contact + retrieval)
    rlb_e30_probes = eval_rlbench_complementary_probes(enc, device, cell="B_reuse", seed=42)
    r_ff = np.load(E30_RLBENCH_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    r_fo = np.load(E30_RLBENCH_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    r_el = np.load(E30_RLBENCH_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    Z_rl4, V0_rl = encode_clips_from_arrays(
        enc, r_ff, r_fo, r_el, rlb_kin["ep_arr"], rlb_kin["fr_arr"], device, batch_size=1024
    )
    Z_rl_op = Z_rl4[:, :, :OP_DIM].reshape(len(Z_rl4), -1)
    Z_rl_full = Z_rl4.reshape(len(Z_rl4), -1)
    rlb_geom = _compute_geom_metrics(Z_rl_op, device, seed=42)
    rlb_ext = _eval_within_dataset_probes_and_retrieval(
        Z_rl_op, Z_rl_full,
        rlb_kin["ep_arr"], rlb_kin["tid_arr"], rlb_kin["a7_seq"],
        rlb_kin["obj_motion_3d"], rlb_kin["active_contact_flag"],
        rlb_kin["grip_phase"], rlb_kin["manip_stage"],
        device=device, seed=42, var_arr=rlb_kin["var_arr"],
    )

    # 5. Cross-Dataset Retrieval, Dataset Identity Probe & Cross-Dataset Reuse Analysis
    # Prepare unified kinematic pack for Chain val_v100
    ch_ep = ctx["seg_ep_ids"][ctx["val_global_seg_idx"]].astype(np.int64)
    ch_fr = ctx["anchor_steps"][ctx["val_global_seg_idx"]].astype(np.int64)
    ch_a7 = np.asarray(v100_kin["a7"], dtype=np.float32)
    ch_gbin, ch_gph, ch_mst = _classify_kinematic_stage_and_grip(ch_a7[:, :, :3], ch_a7[:, :, 6])
    ch_v0 = np.asarray(v100_kin["v0_both_norm"], dtype=np.float32).reshape(len(Z_val_op), -1)

    # Gather compact clip_rgb slices (first 256 random clips per dataset) for reuse_module forward transfer test
    rng_c = np.random.default_rng(34042)
    ch_sub_i = rng_c.choice(len(Z_val_op), size=min(2000, len(Z_val_op)), replace=False)
    co_sub_i = rng_c.choice(len(Z_co_op), size=min(2000, len(Z_co_op)), replace=False)
    rl_sub_i = rng_c.choice(len(Z_rl_op), size=min(2000, len(Z_rl_op)), replace=False)

    ch_rgb, ch_pad = _gather_clip_rgb_sample(v100_ff, v100_fo, ctx["ep_lengths"], ch_ep[ch_sub_i], ch_fr[ch_sub_i])
    co_rgb, co_pad = _gather_clip_rgb_sample(c_ff, c_fo, c_el, combo_kin["ep_arr"][co_sub_i], combo_kin["fr_arr"][co_sub_i])
    rl_rgb, rl_pad = _gather_clip_rgb_sample(r_ff, r_fo, r_el, rlb_kin["ep_arr"][rl_sub_i], rlb_kin["fr_arr"][rl_sub_i])

    ds_packs = {
        "chain": {
            "Z_op": Z_val_op[ch_sub_i],
            "Z_full": Z_val_full[ch_sub_i],
            "V0": ch_v0[ch_sub_i],
            "ep_id": ch_ep[ch_sub_i],
            "grip_bin": ch_gbin[ch_sub_i],
            "grip_phase": ch_gph[ch_sub_i],
            "manip_stage": ch_mst[ch_sub_i],
            "dz": ch_a7[ch_sub_i, :, 2].sum(axis=1),
            "clip_rgb": ch_rgb,
            "clip_pad": ch_pad,
        },
        "combination": {
            "Z_op": Z_co_op[co_sub_i],
            "Z_full": Z_co_full[co_sub_i],
            "V0": V0_co.reshape(len(Z_co_op), -1)[co_sub_i],
            "ep_id": combo_kin["ep_arr"][co_sub_i],
            "grip_bin": combo_kin["grip_bin"][co_sub_i],
            "grip_phase": combo_kin["grip_phase"][co_sub_i],
            "manip_stage": combo_kin["manip_stage"][co_sub_i],
            "dz": combo_kin["a7_seq"][co_sub_i, :, 2].sum(axis=1),
            "clip_rgb": co_rgb,
            "clip_pad": co_pad,
        },
        "rlbench": {
            "Z_op": Z_rl_op[rl_sub_i],
            "Z_full": Z_rl_full[rl_sub_i],
            "V0": V0_rl.reshape(len(Z_rl_op), -1)[rl_sub_i],
            "ep_id": rlb_kin["ep_arr"][rl_sub_i],
            "grip_bin": rlb_kin["grip_bin"][rl_sub_i],
            "grip_phase": rlb_kin["grip_phase"][rl_sub_i],
            "manip_stage": rlb_kin["manip_stage"][rl_sub_i],
            "dz": rlb_kin["a7_seq"][rl_sub_i, :, 2].sum(axis=1),
            "clip_rgb": rl_rgb,
            "clip_pad": rl_pad,
        },
    }

    cross_ds = _eval_cross_dataset_and_identity(ds_packs, model, device, n_per_ds=2000, seed=42)

    elapsed = round(time.monotonic() - t0, 1)
    res = {
        "encoder_name": name,
        "ckpt_path": str(ckpt_path),
        "elapsed_sec": elapsed,
        "chain_val_v100": {
            "geometry_simple": chain_geom_simple,
            "spectral": chain_spec,
            "geometry": chain_geom,
            "retrieval": chain_ret,
            "probes_zop": chain_probes_op,
            "probes_full": chain_probes_full,
        },
        "libero_unseen": {
            "spectral": lu_spec,
            "geometry": lu_geom,
            "retrieval": lu_ret,
            "probes_zop": lu_probes_op,
        },
        "combination": {
            "geometry_zop": combo_geom,
            "e30_probes": combo_e30_probes,
            "extended_3d_stage_retrieval": combo_ext,
        },
        "rlbench": {
            "geometry_zop": rlb_geom,
            "e30_probes": rlb_e30_probes,
            "extended_3d_stage_retrieval": rlb_ext,
        },
        "cross_dataset": cross_ds,
    }
    atomic_write_json(res, E34_REPR_DIR / f"repr_{name}.json")
    print(
        f"[E34 ReprEval DONE] {name} in {elapsed}s | "
        f"Chain ActR2(op)={chain_probes_op['action_probe']['disjoint_split_r2_all']:.4f} Obj3D={chain_probes_op['obj_motion_probe']['r2_all_12d']:.4f} | "
        f"Combo Unseen S5={combo_e30_probes['unseen_combo_10']['probe_s5_full']['all']:.4f} Obj3D={combo_ext['obj_motion_3d_r2_zop']:.4f} | "
        f"RLB S5 Test={rlb_e30_probes['s5_test_velocity_probe_full']['all']:.4f} Obj3D={rlb_ext['obj_motion_3d_r2_zop']:.4f} | "
        f"DS-ID(3way zop)={cross_ds['dataset_identity_probe_3way']['z_op_acc_pct']:.2f}% "
        f"xDS-kNN@1={cross_ds['pooled_knn_cross_dataset_top1_pct']:.2f}%",
        flush=True,
    )
    return res


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoders", nargs="+", default=["E33_B_mean_s42", "E34_multi_B_mean_s42", "E29_B_reuse_s42"])
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_map = {
        "E33_B_mean_s42": e33_bmean_ckpt(42),
        "E34_multi_B_mean_s42": e34_multi_encoder_ckpt(42),
        "E29_B_reuse_s42": e29_breuse_ckpt(42),
    }

    print("[E34 ReprEval] Loading shared offline evaluation caches (Chain, Unseen, Combo, RLBench)...", flush=True)
    ctx = load_shared_segment_context()
    v100_ff = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    v100_fo = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    v100_kin = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
    v100_pairs = torch.load(E32_PAIRS_DIR / "val_v100_pairs.pt", map_location="cpu", weights_only=False)
    _, all_a10, _, _ = load_action_stats_and_all_actions(ctx)
    v100_a10_s5 = all_a10[ctx["s5_global_seg_idx"]].reshape(len(ctx["s5_global_seg_idx"]), -1).astype(np.float32)

    lu_dir = GEN_CACHE_DIR / "libero_unseen"
    lu_ff = np.load(lu_dir / "frame_features.npy", mmap_mode="r")
    lu_fo = np.load(lu_dir / "frame_offsets.npy", allow_pickle=False)
    lu_el = np.load(lu_dir / "ep_lengths.npy", allow_pickle=False)
    lu_kin = torch.load(E32_CACHE_DIR / "libero_unseen_kinematics.pt", map_location="cpu", weights_only=False)
    lu_pairs = torch.load(E32_PAIRS_DIR / "libero_unseen_pairs.pt", map_location="cpu", weights_only=False)

    combo_kin = _extract_combo_test_3d_kinematics()
    rlb_kin = _build_rlbench_eval_kinematics()

    summary: Dict[str, Any] = {}
    for enc_name in args.encoders:
        out_p = E34_REPR_DIR / f"repr_{enc_name}.json"
        if (not args.force) and out_p.is_file():
            print(f"[E34 ReprEval] Reusing cached {out_p}", flush=True)
            summary[enc_name] = json.loads(out_p.read_text())
            continue
        summary[enc_name] = evaluate_encoder_full(
            enc_name,
            ckpt_map[enc_name],
            device,
            ctx=ctx,
            v100_ff=v100_ff,
            v100_fo=v100_fo,
            v100_kin=v100_kin,
            v100_pairs=v100_pairs,
            v100_a10_s5=v100_a10_s5,
            lu_ff=lu_ff,
            lu_fo=lu_fo,
            lu_el=lu_el,
            lu_kin=lu_kin,
            lu_pairs=lu_pairs,
            combo_kin=combo_kin,
            rlb_kin=rlb_kin,
        )

    atomic_write_json(summary, E34_REPR_DIR / "repr_eval_summary.json")
    print(f"\n[E34 ReprEval ALL DONE] Saved -> {E34_REPR_DIR / 'repr_eval_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
