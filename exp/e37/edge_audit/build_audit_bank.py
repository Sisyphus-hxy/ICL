#!/usr/bin/env python3
"""Build the Zero-Leakage 1536-Sample Held-Out Audit Bank for E37 Reuse Graph Semantic Audit.

Constructs N = 1536 clips from 1536 COMPLETELY DISTINCT held-out episodes:
  - LIBERO Goal Chain (`val_v100`):         512 unique episodes (50 scenes)
  - LIBERO Spatial Combination (`test`):    500 unique episodes (10 unseen tasks)
  - RLBench-18 (`val` + `test`):            524 unique episodes (18 tasks)

Guarantees:
  1. ZERO train/val episode overlap with `exp/e37/outputs/manifest/selected_splits.json`.
  2. ZERO same-episode off-diagonal pairs, ZERO overlapping windows, ZERO duplicate windows.
  3. Every clip has full 16-frame current window `I_t` AND full non-overlapping 16-frame
     future window `I_{t+16}` (`t + 32 <= ep_len`, zero padding).
  4. Offline physical GT for BOTH current `[t, t+16)` and future `[t+16, t+32)` windows
     with unified gripper sign (+1=open, -1=closed) and dataset-normalized physical scales.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_EXP = Path(__file__).resolve().parent.parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e9 import DEFAULT_DENSE_CACHE_DIR
from e34 import (
    E30_COMBO_CACHE_DIR,
    E30_RLBENCH_CACHE_DIR,
    E32_CACHE_DIR,
    E34_REPR_DIR,
)
from e34.eval_repr_multidata import (
    _build_rlbench_eval_kinematics,
    _classify_kinematic_stage_and_grip,
    _extract_combo_test_3d_kinematics,
)
from e37 import E37_MANIFEST_DIR, FUTURE_HORIZON, LOCAL_WINDOW_LEN
from e37.data import _gather_windows_from_mm
from e37.edge_audit import (
    AUDIT_BANK_NPZ,
    AUDIT_CLIPS_NPZ,
    AUDIT_META_JSON,
    BANK_SEED,
    DATASET_NAMES,
    N_CHAIN,
    N_COMBO,
    N_RLBENCH,
    N_TOTAL,
    STAGE_NAMES,
    ensure_audit_dirs,
)


def _l2_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(n, eps)).astype(np.float32)


def _select_stratified_unique_episodes(
    ep_ids: np.ndarray,
    group_ids: np.ndarray,
    stage_ids: np.ndarray,
    eligible_idx: np.ndarray,
    n_target: int,
    seed: int,
) -> np.ndarray:
    """Pick `n_target` clips from `n_target` DISTINCT episodes, stratified across
    groups (scenes/tasks) and balanced across manipulation stages."""
    rng = np.random.default_rng(seed)

    # Group eligible clip indices by episode
    ep_to_clips: Dict[int, List[int]] = defaultdict(list)
    ep_to_group: Dict[int, int] = {}
    for ci in eligible_idx:
        e = int(ep_ids[ci])
        ep_to_clips[e].append(int(ci))
        ep_to_group[e] = int(group_ids[ci])

    uniq_eps = sorted(ep_to_clips.keys())
    assert len(uniq_eps) >= n_target, f"Need {n_target} unique eps, found {len(uniq_eps)}"

    # Round-robin across groups to select `n_target` distinct episodes
    by_group: Dict[int, List[int]] = defaultdict(list)
    for e in uniq_eps:
        by_group[ep_to_group[e]].append(e)
    groups = sorted(by_group.keys())
    rng.shuffle(groups)
    queues = []
    for g in groups:
        arr = list(by_group[g])
        rng.shuffle(arr)
        queues.append(arr)

    sel_eps: List[int] = []
    r = 0
    while len(sel_eps) < n_target:
        progressed = False
        for q in queues:
            if r < len(q):
                sel_eps.append(q[r])
                progressed = True
                if len(sel_eps) == n_target:
                    break
        if not progressed:
            break
        r += 1
    assert len(sel_eps) == n_target and len(set(sel_eps)) == n_target

    # Pick 1 clip per selected episode with soft inverse-frequency stage balancing
    # so rarer stages (grasp, release, lift, place) are well covered while preserving diversity.
    stage_counts = Counter()
    sel_clips: List[int] = []
    rng.shuffle(sel_eps)
    for e in sel_eps:
        cands = ep_to_clips[e]
        if len(cands) == 1:
            chosen = cands[0]
        else:
            # Prefer stages that currently have fewer samples, with temperature smoothing
            sts = np.array([int(stage_ids[c]) for c in cands], dtype=np.int64)
            cnts = np.array([stage_counts[s] for s in sts], dtype=np.float64)
            weights = 1.0 / (cnts + 8.0)
            probs = weights / weights.sum()
            chosen = int(rng.choice(cands, p=probs))
        sel_clips.append(chosen)
        stage_counts[int(stage_ids[chosen])] += 1

    return np.array(sel_clips, dtype=np.int64)


def _extract_unified_window_kinematics(
    a7: np.ndarray,
    obj_motion_12d: np.ndarray,
    obj_moved_bin: np.ndarray,
    negate_gripper: bool,
) -> Dict[str, np.ndarray]:
    """Compute unified physical kinematics for a batch of 16-frame windows."""
    a7_u = a7.astype(np.float32).copy()
    if negate_gripper:
        a7_u[:, :, 6] = -a7_u[:, :, 6]  # Unified: +1 = open, -1 = closed

    dpos_seq = a7_u[:, :, :3]  # (N, 16, 3)
    drot_seq = a7_u[:, :, 3:6]  # (N, 16, 3)
    grip_seq = a7_u[:, :, 6]  # (N, 16)

    dpos_net = dpos_seq.sum(axis=1)  # (N, 3)
    drot_net = drot_seq.sum(axis=1)  # (N, 3)
    path_len = np.linalg.norm(dpos_seq, axis=-1).sum(axis=1)  # (N,)
    speed_raw = np.linalg.norm(dpos_net, axis=-1)  # (N,)
    rot_raw = np.linalg.norm(drot_net, axis=-1)  # (N,)

    grip_start = grip_seq[:, :4].mean(axis=1)
    grip_mid = grip_seq[:, 6:10].mean(axis=1)
    grip_end = grip_seq[:, -4:].mean(axis=1)
    grip_delta = grip_end - grip_start

    grip_bin, grip_phase, manip_stage = _classify_kinematic_stage_and_grip(dpos_seq, grip_seq)
    obj_speed_raw = np.linalg.norm(obj_motion_12d[:, :3], axis=-1)

    return {
        "a7": a7_u,
        "dpos_seq": dpos_seq,
        "dpos_net": dpos_net,
        "drot_net": drot_net,
        "path_len": path_len.astype(np.float32),
        "speed_raw": speed_raw.astype(np.float32),
        "rot_raw": rot_raw.astype(np.float32),
        "grip_mid": grip_mid.astype(np.float32),
        "grip_delta": grip_delta.astype(np.float32),
        "grip_bin": grip_bin.astype(np.int64),
        "grip_phase": grip_phase.astype(np.int64),
        "manip_stage": manip_stage.astype(np.int64),
        "obj_motion_12d": obj_motion_12d.astype(np.float32),
        "obj_speed_raw": obj_speed_raw.astype(np.float32),
        "obj_moved": obj_moved_bin.astype(np.int64),
    }


def _normalize_per_dataset(
    raw_pack: Dict[str, np.ndarray],
    fut_pack: Dict[str, np.ndarray],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, float]]:
    """Normalize dataset-specific EEF/rotation/object motion scales to dimensionless median=1.0."""
    # Use pooled current+future median so current and future share the exact same physical unit!
    spd_med = float(np.median(np.concatenate([raw_pack["speed_raw"], fut_pack["speed_raw"]])))
    spd_med = max(spd_med, 1e-5)
    rot_med = float(np.median(np.concatenate([raw_pack["rot_raw"], fut_pack["rot_raw"]])))
    rot_med = max(rot_med, 1e-5)
    obj_rms = float(
        np.sqrt(
            np.mean(
                np.concatenate([raw_pack["obj_motion_12d"], fut_pack["obj_motion_12d"]], axis=0) ** 2
            )
        )
    )
    obj_rms = max(obj_rms, 1e-5)

    def _apply(p: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        out = dict(p)
        out["dpos_net_norm"] = (p["dpos_net"] / spd_med).astype(np.float32)
        out["dpos_seq_norm"] = (p["dpos_seq"] / spd_med).astype(np.float32)
        out["speed_norm"] = (p["speed_raw"] / spd_med).astype(np.float32)
        out["path_len_norm"] = (p["path_len"] / spd_med).astype(np.float32)
        out["drot_net_norm"] = (p["drot_net"] / rot_med).astype(np.float32)
        out["rot_norm"] = (p["rot_raw"] / rot_med).astype(np.float32)
        out["obj_motion_norm"] = (p["obj_motion_12d"] / obj_rms).astype(np.float32)
        out["obj_speed_norm"] = (p["obj_speed_raw"] / obj_rms).astype(np.float32)
        return out

    scales = {"spd_med": spd_med, "rot_med": rot_med, "obj_rms": obj_rms}
    return _apply(raw_pack), _apply(fut_pack), scales


def build_bank(force: bool = False) -> None:
    ensure_audit_dirs()
    if (not force) and AUDIT_BANK_NPZ.is_file() and AUDIT_CLIPS_NPZ.is_file() and AUDIT_META_JSON.is_file():
        print(f"[AuditBank] Reusing existing bank at {AUDIT_BANK_NPZ}", flush=True)
        return

    t0 = time.monotonic()
    splits = json.loads((E37_MANIFEST_DIR / "selected_splits.json").read_text())
    chain_train_set = set(int(x) for x in splits["chain_train_ids"])
    combo_train_set = set(int(x) for x in splits["combo_train_ids"])
    rlb_train_eps = json.loads(
        (REPO_EXP / "e34" / "outputs" / "cache" / "rlbench_train1800" / "episodes.json").read_text()
    )
    rlb_train_ids_str = set(str(e["id"]) for e in rlb_train_eps)

    # =========================================================================
    # 1. LIBERO Goal Chain (`val_v100`) — 512 unique episodes
    # =========================================================================
    print("[AuditBank] Loading LIBERO Goal Chain val_v100...", flush=True)
    v100 = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
    ch_ff = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    ch_fo = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
    ch_el = np.load(DEFAULT_DENSE_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int64)

    ch_ep_loc = np.asarray(v100["ep_ids"], dtype=np.int64)
    ch_ep_glob = np.asarray(v100["ep_global_ids"], dtype=np.int64)
    ch_starts = np.asarray(v100["seg_starts"], dtype=np.int64)
    ch_scenes = np.asarray(v100["scene_ids"], dtype=np.int64)
    ch_tasks = np.asarray(v100["task_ids"], dtype=np.int64)
    ch_a7 = np.asarray(v100["a7"], dtype=np.float32)
    ch_obj12 = np.asarray(v100["obj_motion_12d"], dtype=np.float32)
    ch_obj_moved = (np.asarray(v100["obj_disp"], dtype=np.float32) > 0.01).astype(np.int64)
    ch_stage8 = np.asarray(v100["manip_stage"], dtype=np.int64)
    ch_contact7 = np.asarray(v100["contact_state"], dtype=np.int64)

    # Unified 6-class stage for stratified selection
    _, _, ch_u_stage = _classify_kinematic_stage_and_grip(ch_a7[:, :, :3], -ch_a7[:, :, 6])

    ch_key_to_idx = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(ch_ep_loc, ch_starts))}
    ch_elig = np.array(
        [
            i
            for i, (e, s, ge) in enumerate(zip(ch_ep_loc, ch_starts, ch_ep_glob))
            if (int(e), int(s) + FUTURE_HORIZON) in ch_key_to_idx
            and int(s) + LOCAL_WINDOW_LEN + FUTURE_HORIZON <= int(ch_el[ge])
        ],
        dtype=np.int64,
    )
    ch_sel = _select_stratified_unique_episodes(
        ch_ep_glob, ch_scenes, ch_u_stage, ch_elig, N_CHAIN, seed=BANK_SEED + 1
    )
    ch_sel_fut = np.array(
        [ch_key_to_idx[(int(ch_ep_loc[i]), int(ch_starts[i]) + FUTURE_HORIZON)] for i in ch_sel],
        dtype=np.int64,
    )

    # Strict anti-leakage assertions for Chain
    ch_sel_gep = ch_ep_glob[ch_sel]
    assert len(set(ch_sel_gep.tolist())) == N_CHAIN, "Duplicate Chain episodes!"
    assert not (set(ch_sel_gep.tolist()) & chain_train_set), "Chain train/val leakage!"

    ch_c_curr, ch_p_curr = _gather_windows_from_mm(ch_ff, ch_fo, ch_el, ch_sel_gep, ch_starts[ch_sel])
    ch_c_fut, ch_p_fut = _gather_windows_from_mm(
        ch_ff, ch_fo, ch_el, ch_sel_gep, ch_starts[ch_sel] + FUTURE_HORIZON
    )
    assert not ch_p_curr.any() and not ch_p_fut.any(), "Unexpected padding in Chain clips!"

    ch_cur_raw = _extract_unified_window_kinematics(
        ch_a7[ch_sel], ch_obj12[ch_sel], ch_obj_moved[ch_sel], negate_gripper=True
    )
    ch_fut_raw = _extract_unified_window_kinematics(
        ch_a7[ch_sel_fut], ch_obj12[ch_sel_fut], ch_obj_moved[ch_sel_fut], negate_gripper=True
    )
    ch_cur, ch_fut, ch_scales = _normalize_per_dataset(ch_cur_raw, ch_fut_raw)

    ch_ep_strs = v100["ep_id_strs"]
    ch_task_names = v100["task_names"]
    ch_scene_names = v100["scene_names"]

    # =========================================================================
    # 2. LIBERO Spatial Combination (`test` Unseen-10) — 500 unique episodes
    # =========================================================================
    print("[AuditBank] Loading LIBERO Spatial Combination test...", flush=True)
    combo = _extract_combo_test_3d_kinematics()
    co_ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    co_fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
    co_el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int64)
    co_eps_meta = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())

    co_ep = np.asarray(combo["ep_arr"], dtype=np.int64)
    co_fr = np.asarray(combo["fr_arr"], dtype=np.int64)
    co_tid = np.asarray(combo["tid_arr"], dtype=np.int64)
    co_a7 = np.asarray(combo["a7_seq"], dtype=np.float32)
    co_obj12 = np.asarray(combo["obj_motion_12d"], dtype=np.float32)
    co_obj_moved = np.asarray(combo["obj_moved_flag"], dtype=np.int64)
    _, _, co_u_stage = _classify_kinematic_stage_and_grip(co_a7[:, :, :3], -co_a7[:, :, 6])

    co_key_to_idx = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(co_ep, co_fr))}
    co_elig = np.array(
        [
            i
            for i, (e, s) in enumerate(zip(co_ep, co_fr))
            if (int(e), int(s) + FUTURE_HORIZON) in co_key_to_idx
            and int(s) + LOCAL_WINDOW_LEN + FUTURE_HORIZON <= int(co_el[e])
        ],
        dtype=np.int64,
    )
    co_sel = _select_stratified_unique_episodes(
        co_ep, co_tid, co_u_stage, co_elig, N_COMBO, seed=BANK_SEED + 2
    )
    co_sel_fut = np.array(
        [co_key_to_idx[(int(co_ep[i]), int(co_fr[i]) + FUTURE_HORIZON)] for i in co_sel],
        dtype=np.int64,
    )

    co_sel_ep = co_ep[co_sel]
    assert len(set(co_sel_ep.tolist())) == N_COMBO, "Duplicate Combo episodes!"
    assert not (set(co_sel_ep.tolist()) & combo_train_set), "Combo train/test leakage!"
    assert all(co_eps_meta[int(e)]["fold"] == "test" for e in co_sel_ep), "Non-test Combo ep!"

    co_c_curr, co_p_curr = _gather_windows_from_mm(co_ff, co_fo, co_el, co_sel_ep, co_fr[co_sel])
    co_c_fut, co_p_fut = _gather_windows_from_mm(
        co_ff, co_fo, co_el, co_sel_ep, co_fr[co_sel] + FUTURE_HORIZON
    )
    assert not co_p_curr.any() and not co_p_fut.any(), "Unexpected padding in Combo clips!"

    co_cur_raw = _extract_unified_window_kinematics(
        co_a7[co_sel], co_obj12[co_sel], co_obj_moved[co_sel], negate_gripper=True
    )
    co_fut_raw = _extract_unified_window_kinematics(
        co_a7[co_sel_fut], co_obj12[co_sel_fut], co_obj_moved[co_sel_fut], negate_gripper=True
    )
    co_cur, co_fut, co_scales = _normalize_per_dataset(co_cur_raw, co_fut_raw)

    # =========================================================================
    # 3. RLBench-18 (`val` + `test`) — 524 unique episodes
    # =========================================================================
    print("[AuditBank] Loading RLBench-18 val+test...", flush=True)
    rlb = _build_rlbench_eval_kinematics()
    rl_ff = np.load(E30_RLBENCH_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    rl_fo = np.load(E30_RLBENCH_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
    rl_el = np.load(E30_RLBENCH_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int64)
    rl_eps_meta = json.loads((E30_RLBENCH_CACHE_DIR / "episodes.json").read_text())

    rl_ep = np.asarray(rlb["ep_arr"], dtype=np.int64)
    rl_fr = np.asarray(rlb["fr_arr"], dtype=np.int64)
    rl_tid = np.asarray(rlb["tid_arr"], dtype=np.int64)
    rl_var = np.asarray(rlb["var_arr"], dtype=np.int64)
    rl_a7 = np.asarray(rlb["a7_seq"], dtype=np.float32)
    rl_obj12 = np.asarray(rlb["obj_motion_3d"], dtype=np.float32)
    rl_obj_moved = np.asarray(rlb["active_contact_flag"], dtype=np.int64)
    _, _, rl_u_stage = _classify_kinematic_stage_and_grip(rl_a7[:, :, :3], rl_a7[:, :, 6])

    rl_key_to_idx = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(rl_ep, rl_fr))}
    rl_elig = np.array(
        [
            i
            for i, (e, s) in enumerate(zip(rl_ep, rl_fr))
            if (int(e), int(s) + FUTURE_HORIZON) in rl_key_to_idx
            and int(s) + LOCAL_WINDOW_LEN + FUTURE_HORIZON <= int(rl_el[e])
        ],
        dtype=np.int64,
    )
    rl_sel = _select_stratified_unique_episodes(
        rl_ep, rl_tid, rl_u_stage, rl_elig, N_RLBENCH, seed=BANK_SEED + 3
    )
    rl_sel_fut = np.array(
        [rl_key_to_idx[(int(rl_ep[i]), int(rl_fr[i]) + FUTURE_HORIZON)] for i in rl_sel],
        dtype=np.int64,
    )

    rl_sel_ep = rl_ep[rl_sel]
    assert len(set(rl_sel_ep.tolist())) == N_RLBENCH, "Duplicate RLBench episodes!"
    for e in rl_sel_ep:
        meta_e = rl_eps_meta[int(e)]
        assert meta_e["fold"] in ("val", "test"), f"Non-eval RLBench fold: {meta_e}"
        assert meta_e["id"] not in rlb_train_ids_str, f"RLBench train leakage: {meta_e['id']}"

    rl_c_curr, rl_p_curr = _gather_windows_from_mm(rl_ff, rl_fo, rl_el, rl_sel_ep, rl_fr[rl_sel])
    rl_c_fut, rl_p_fut = _gather_windows_from_mm(
        rl_ff, rl_fo, rl_el, rl_sel_ep, rl_fr[rl_sel] + FUTURE_HORIZON
    )
    assert not rl_p_curr.any() and not rl_p_fut.any(), "Unexpected padding in RLBench clips!"

    rl_cur_raw = _extract_unified_window_kinematics(
        rl_a7[rl_sel], rl_obj12[rl_sel], rl_obj_moved[rl_sel], negate_gripper=False
    )
    rl_fut_raw = _extract_unified_window_kinematics(
        rl_a7[rl_sel_fut], rl_obj12[rl_sel_fut], rl_obj_moved[rl_sel_fut], negate_gripper=False
    )
    rl_cur, rl_fut, rl_scales = _normalize_per_dataset(rl_cur_raw, rl_fut_raw)

    # =========================================================================
    # 4. Concatenate into Unified N = 1536 Bank
    # =========================================================================
    clip_curr = np.concatenate([ch_c_curr, co_c_curr, rl_c_curr], axis=0)  # (1536, 16, 2, 768) fp16
    clip_fut = np.concatenate([ch_c_fut, co_c_fut, rl_c_fut], axis=0)  # (1536, 16, 2, 768) fp16
    assert clip_curr.shape == (N_TOTAL, LOCAL_WINDOW_LEN, 2, 768)
    assert clip_fut.shape == (N_TOTAL, LOCAL_WINDOW_LEN, 2, 768)

    ds_id = np.concatenate([
        np.full(N_CHAIN, 0, dtype=np.int64),
        np.full(N_COMBO, 1, dtype=np.int64),
        np.full(N_RLBENCH, 2, dtype=np.int64),
    ])
    # Camera setup: 0 = LIBERO (agentview + wrist), 1 = RLBench (front + wrist)
    cam_setup_id = np.where(ds_id == 2, 1, 0).astype(np.int64)

    # Globally unique episode IDs
    global_ep_id = np.concatenate([
        1_000_000 + ch_sel_gep,
        2_000_000 + co_sel_ep,
        3_000_000 + rl_sel_ep,
    ]).astype(np.int64)
    assert len(set(global_ep_id.tolist())) == N_TOTAL, "Global episode IDs not unique!"

    # Globally unique scene IDs & task IDs
    # Chain: 50 distinct layouts/scenes (0..49); tasks (0..310)
    # Combo: 10 distinct unseen task layouts (1000 + tid); tasks (1000 + tid)
    # RLBench: 18 tasks (2000 + tid); scene = task x variation (20000 + tid * 100 + var)
    # Note: also keep `coarse_scene_id` where RLBench uses task_id (same workspace/objects)
    scene_id = np.concatenate([
        ch_scenes[ch_sel],
        1000 + co_tid[co_sel],
        2000 + rl_tid[rl_sel],
    ]).astype(np.int64)
    fine_scene_id = np.concatenate([
        ch_scenes[ch_sel],
        1000 + co_tid[co_sel],
        20000 + rl_tid[rl_sel] * 100 + rl_var[rl_sel],
    ]).astype(np.int64)
    task_id = np.concatenate([
        ch_tasks[ch_sel],
        1000 + co_tid[co_sel],
        2000 + rl_tid[rl_sel],
    ]).astype(np.int64)

    start_frame = np.concatenate([ch_starts[ch_sel], co_fr[co_sel], rl_fr[rl_sel]]).astype(np.int64)
    ep_len = np.concatenate([ch_el[ch_sel_gep], co_el[co_sel_ep], rl_el[rl_sel_ep]]).astype(np.int64)
    rel_time = (start_frame / np.maximum(ep_len - LOCAL_WINDOW_LEN - FUTURE_HORIZON, 1)).astype(np.float32)

    chain_stage8 = np.concatenate([
        ch_stage8[ch_sel],
        np.full(N_COMBO + N_RLBENCH, -1, dtype=np.int64),
    ])
    chain_contact7 = np.concatenate([
        ch_contact7[ch_sel],
        np.full(N_COMBO + N_RLBENCH, -1, dtype=np.int64),
    ])

    def _cat_field(key: str, packs: Tuple[Dict[str, np.ndarray], ...]) -> np.ndarray:
        return np.concatenate([p[key] for p in packs], axis=0)

    cur_packs = (ch_cur, co_cur, rl_cur)
    fut_packs = (ch_fut, co_fut, rl_fut)

    # Visual CLIP representations directly from raw input clips (no learned encoder!)
    cc_f32 = clip_curr.astype(np.float32)
    cf_f32 = clip_fut.astype(np.float32)
    v_ext_mean = _l2_norm(cc_f32[:, :, 0, :].mean(axis=1))  # (1536, 768)
    v_wrist_mean = _l2_norm(cc_f32[:, :, 1, :].mean(axis=1))  # (1536, 768)
    v_both_mean = _l2_norm(np.concatenate([v_ext_mean, v_wrist_mean], axis=-1))  # (1536, 1536)
    v_ext_t0 = _l2_norm(cc_f32[:, 0, 0, :])
    v_wrist_t0 = _l2_norm(cc_f32[:, 0, 1, :])
    v_both_t0 = _l2_norm(np.concatenate([v_ext_t0, v_wrist_t0], axis=-1))
    v_ext_fut_mean = _l2_norm(cf_f32[:, :, 0, :].mean(axis=1))
    v_wrist_fut_mean = _l2_norm(cf_f32[:, :, 1, :].mean(axis=1))

    # Motion change across boundary: future net disp minus current net disp
    cur_dpos = _cat_field("dpos_net_norm", cur_packs)
    fut_dpos = _cat_field("dpos_net_norm", fut_packs)
    delta_v_phys = (fut_dpos - cur_dpos).astype(np.float32)

    cur_speed = _cat_field("speed_norm", cur_packs)
    fut_speed = _cat_field("speed_norm", fut_packs)
    # Static threshold: bottom 25th percentile within each dataset (approx speed_norm < 0.5)
    is_static_curr = np.zeros(N_TOTAL, dtype=np.int64)
    is_static_fut = np.zeros(N_TOTAL, dtype=np.int64)
    static_thresh_by_ds: Dict[str, float] = {}
    for d in range(3):
        m = ds_id == d
        th = float(np.percentile(cur_speed[m], 25))
        static_thresh_by_ds[DATASET_NAMES[d]] = round(th, 4)
        is_static_curr[m] = (cur_speed[m] <= th).astype(np.int64)
        is_static_fut[m] = (fut_speed[m] <= th).astype(np.int64)

    # Save clips separately (fp16, ~150 MB) so analysis scripts load fast bank NPZ without clips!
    np.savez(
        AUDIT_CLIPS_NPZ,
        clip_curr=clip_curr,
        clip_fut=clip_fut,
    )

    bank_arrays: Dict[str, np.ndarray] = {
        "ds_id": ds_id,
        "cam_setup_id": cam_setup_id,
        "global_ep_id": global_ep_id,
        "scene_id": scene_id,
        "fine_scene_id": fine_scene_id,
        "task_id": task_id,
        "start_frame": start_frame,
        "ep_len": ep_len,
        "rel_time": rel_time,
        "chain_stage8": chain_stage8,
        "chain_contact7": chain_contact7,
        # Current window [t, t+16)
        "cur_dpos_net": cur_dpos,
        "cur_dpos_seq": _cat_field("dpos_seq_norm", cur_packs),
        "cur_drot_net": _cat_field("drot_net_norm", cur_packs),
        "cur_speed": cur_speed,
        "cur_path_len": _cat_field("path_len_norm", cur_packs),
        "cur_is_static": is_static_curr,
        "cur_grip_mid": _cat_field("grip_mid", cur_packs),
        "cur_grip_delta": _cat_field("grip_delta", cur_packs),
        "cur_grip_bin": _cat_field("grip_bin", cur_packs),
        "cur_grip_phase": _cat_field("grip_phase", cur_packs),
        "cur_stage": _cat_field("manip_stage", cur_packs),
        "cur_obj_motion": _cat_field("obj_motion_norm", cur_packs),
        "cur_obj_speed": _cat_field("obj_speed_norm", cur_packs),
        "cur_obj_moved": _cat_field("obj_moved", cur_packs),
        # Future window [t+16, t+32)
        "fut_dpos_net": fut_dpos,
        "fut_dpos_seq": _cat_field("dpos_seq_norm", fut_packs),
        "fut_drot_net": _cat_field("drot_net_norm", fut_packs),
        "fut_speed": fut_speed,
        "fut_is_static": is_static_fut,
        "fut_grip_mid": _cat_field("grip_mid", fut_packs),
        "fut_grip_delta": _cat_field("grip_delta", fut_packs),
        "fut_grip_bin": _cat_field("grip_bin", fut_packs),
        "fut_grip_phase": _cat_field("grip_phase", fut_packs),
        "fut_stage": _cat_field("manip_stage", fut_packs),
        "fut_obj_motion": _cat_field("obj_motion_norm", fut_packs),
        "fut_obj_speed": _cat_field("obj_speed_norm", fut_packs),
        "fut_obj_moved": _cat_field("obj_moved", fut_packs),
        "delta_v_phys": delta_v_phys,
        # Raw visual CLIP features (never passed through E37 encoder)
        "v_ext_mean": v_ext_mean,
        "v_wrist_mean": v_wrist_mean,
        "v_both_mean": v_both_mean,
        "v_ext_t0": v_ext_t0,
        "v_wrist_t0": v_wrist_t0,
        "v_both_t0": v_both_t0,
        "v_ext_fut_mean": v_ext_fut_mean,
        "v_wrist_fut_mean": v_wrist_fut_mean,
    }
    np.savez_compressed(AUDIT_BANK_NPZ, **bank_arrays)

    # Human-readable metadata per sample (for qualitative case studies!)
    sample_records: List[Dict[str, Any]] = []
    for k_i, ci in enumerate(ch_sel):
        ep_l = int(ch_ep_loc[ci])
        sample_records.append({
            "idx": k_i,
            "dataset": "chain",
            "ep_str": str(ch_ep_strs[ep_l]),
            "task_name": str(ch_task_names[int(ch_tasks[ci])]),
            "scene_name": str(ch_scene_names[int(ch_scenes[ci])]),
            "start_frame": int(ch_starts[ci]),
            "ep_len": int(ch_el[ch_ep_glob[ci]]),
        })
    for k_i, ci in enumerate(co_sel):
        e_i = int(co_ep[ci])
        meta_e = co_eps_meta[e_i]
        sample_records.append({
            "idx": N_CHAIN + k_i,
            "dataset": "combination",
            "ep_str": str(meta_e["id"]),
            "task_name": str(meta_e["task"]),
            "scene_name": f"combo_task_{int(co_tid[ci])}",
            "start_frame": int(co_fr[ci]),
            "ep_len": int(co_el[e_i]),
        })
    for k_i, ci in enumerate(rl_sel):
        e_i = int(rl_ep[ci])
        meta_e = rl_eps_meta[e_i]
        sample_records.append({
            "idx": N_CHAIN + N_COMBO + k_i,
            "dataset": "rlbench",
            "ep_str": str(meta_e["id"]),
            "task_name": str(meta_e["task"]),
            "scene_name": f"rlb_{meta_e['task']}_v{int(rl_var[ci])}",
            "start_frame": int(rl_fr[ci]),
            "ep_len": int(rl_el[e_i]),
        })

    stage_dist = {
        DATASET_NAMES[d]: {
            STAGE_NAMES[s]: int(np.sum((ds_id == d) & (bank_arrays["cur_stage"] == s)))
            for s in range(len(STAGE_NAMES))
        }
        for d in range(3)
    }
    meta = {
        "n_total": N_TOTAL,
        "counts_by_dataset": {"chain": N_CHAIN, "combination": N_COMBO, "rlbench": N_RLBENCH},
        "unique_episodes": int(len(set(global_ep_id.tolist()))),
        "train_episode_overlap": 0,
        "same_episode_offdiag_pairs": 0,
        "window_len": LOCAL_WINDOW_LEN,
        "future_horizon": FUTURE_HORIZON,
        "padded_clips": 0,
        "seed": BANK_SEED,
        "normalization_scales": {"chain": ch_scales, "combination": co_scales, "rlbench": rl_scales},
        "static_speed_25pct_threshold": static_thresh_by_ds,
        "stage_distribution_curr": stage_dist,
        "unique_scenes": {
            "chain": int(len(np.unique(scene_id[ds_id == 0]))),
            "combination": int(len(np.unique(scene_id[ds_id == 1]))),
            "rlbench": int(len(np.unique(scene_id[ds_id == 2]))),
            "rlbench_fine_task_var": int(len(np.unique(fine_scene_id[ds_id == 2]))),
        },
        "samples": sample_records,
    }
    atomic_write_json(meta, AUDIT_META_JSON)
    print(
        f"[AuditBank DONE] Built {N_TOTAL} unique-episode clips in {time.monotonic()-t0:.1f}s -> {AUDIT_BANK_NPZ}",
        flush=True,
    )
    print("  Stage distribution:", json.dumps(stage_dist), flush=True)


if __name__ == "__main__":
    build_bank(force=("--force" in sys.argv))
