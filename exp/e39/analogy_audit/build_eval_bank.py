#!/usr/bin/env python3
"""Build Zero-Leakage Multi-Window Held-Out Evaluation Bank for E39 Behavior Space Analogy Diagnostic.

Constructs a unified multi-window held-out benchmark across 3 datasets:
  - LIBERO Goal Chain (`val_v100`):         250 unique episodes stratified across all 50 scenes
  - LIBERO Spatial Combination (`test`):    250 unique episodes stratified across all 10 unseen tasks
  - RLBench-18 (`val` + `test`):            250 unique episodes stratified across all 18 tasks

For every selected episode, extracts ALL non-overlapping full 16-frame windows
(`start % 16 == 0` and `start + 16 <= ep_len`, zero padding!) in chronological order.
This enables BOTH:
  - Consecutive non-overlapping 16-frame transitions `(W_k, W_{k+1})` (`[t,t+16) -> [t+16,t+32)`),
  - Arbitrary-lag cross-stage behavioral transitions `(W_k, W_m)` within the same episode,
  - Multi-tier candidate pools (Global, Same-Scene, Same-Scene Time-Matched, Same-Episode,
    and Symmetric Past-vs-Future Time-Controlled Same-Episode),
  - Strictly causal cross-episode / leave-one-scene-out unsupervised discovery (Exp C).

Strict Anti-Leakage Assertions:
  1. ZERO train episode overlap with `exp/e37/outputs/manifest/selected_splits.json`
     or `exp/e34/outputs/cache/rlbench_train1800/episodes.json`.
  2. ZERO padded frames across all clips.
  3. Offline physical GT is saved exclusively for evaluation/audit (NEVER used during discovery).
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
from e32 import E32_CACHE_DIR
from e34 import E30_COMBO_CACHE_DIR, E30_RLBENCH_CACHE_DIR
from e34.eval_repr_multidata import (
    _build_rlbench_eval_kinematics,
    _classify_kinematic_stage_and_grip,
    _extract_combo_test_3d_kinematics,
)
from e37 import E37_MANIFEST_DIR, FUTURE_HORIZON, LOCAL_WINDOW_LEN
from e37.data import _gather_windows_from_mm
from e37.edge_audit.build_audit_bank import _extract_unified_window_kinematics, _l2_norm

from e39.analogy_audit import (
    DATASET_NAMES,
    EVAL_BANK_NPZ,
    EVAL_CLIPS_NPZ,
    EVAL_META_JSON,
    STAGE_NAMES,
    ensure_dirs,
)

BANK_SEED = 39001
N_EPS_PER_DS = 250
MIN_WINDOWS_PER_EP = 5


def _select_stratified_episodes(
    ep_to_indices: Dict[int, List[int]],
    ep_to_group: Dict[int, int],
    n_target: int,
    seed: int,
) -> List[int]:
    """Round-robin stratified selection of `n_target` unique episodes across groups (scenes/tasks)."""
    rng = np.random.default_rng(seed)
    eligible = [e for e, idxs in ep_to_indices.items() if len(idxs) >= MIN_WINDOWS_PER_EP]
    assert len(eligible) >= n_target, f"Need {n_target} eligible eps, got {len(eligible)}"

    by_group: Dict[int, List[int]] = defaultdict(list)
    for e in sorted(eligible):
        by_group[ep_to_group[e]].append(e)

    groups = sorted(by_group.keys())
    rng.shuffle(groups)
    queues: List[List[int]] = []
    for g in groups:
        arr = list(by_group[g])
        rng.shuffle(arr)
        queues.append(arr)

    selected: List[int] = []
    r = 0
    while len(selected) < n_target:
        progressed = False
        for q in queues:
            if r < len(q):
                selected.append(q[r])
                progressed = True
                if len(selected) == n_target:
                    break
        if not progressed:
            break
        r += 1
    assert len(selected) == n_target and len(set(selected)) == n_target
    return sorted(selected)


def _normalize_single_dataset(pack: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    spd_med = max(float(np.median(pack["speed_raw"])), 1e-5)
    rot_med = max(float(np.median(pack["rot_raw"])), 1e-5)
    obj_rms = max(float(np.sqrt(np.mean(pack["obj_motion_12d"] ** 2))), 1e-5)

    out = dict(pack)
    out["dpos_net_norm"] = (pack["dpos_net"] / spd_med).astype(np.float32)
    out["dpos_seq_norm"] = (pack["dpos_seq"] / spd_med).astype(np.float32)
    out["speed_norm"] = (pack["speed_raw"] / spd_med).astype(np.float32)
    out["path_len_norm"] = (pack["path_len"] / spd_med).astype(np.float32)
    out["drot_net_norm"] = (pack["drot_net"] / rot_med).astype(np.float32)
    out["rot_norm"] = (pack["rot_raw"] / rot_med).astype(np.float32)
    out["obj_motion_norm"] = (pack["obj_motion_12d"] / obj_rms).astype(np.float32)
    out["obj_speed_norm"] = (pack["obj_speed_raw"] / obj_rms).astype(np.float32)
    return out, {"spd_med": spd_med, "rot_med": rot_med, "obj_rms": obj_rms}


def build_eval_bank(force: bool = False) -> None:
    ensure_dirs()
    if (not force) and EVAL_BANK_NPZ.is_file() and EVAL_CLIPS_NPZ.is_file() and EVAL_META_JSON.is_file():
        print(f"[E39 EvalBank] Reusing existing bank at {EVAL_BANK_NPZ}", flush=True)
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
    # 1. LIBERO Goal Chain (`val_v100`) — 250 episodes x all stride-16 windows
    # =========================================================================
    print("[E39 EvalBank] Loading LIBERO Goal Chain val_v100...", flush=True)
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
    ch_obj_cat_raw = [str(x) for x in v100["active_obj_cat"]]
    ch_obj_names_raw = [str(x) for x in v100["active_obj_name"]]
    uniq_obj_cats = sorted(set(ch_obj_cat_raw))
    obj_cat_to_id = {c: i for i, c in enumerate(uniq_obj_cats)}
    ch_obj_cat_id = np.array([obj_cat_to_id[c] for c in ch_obj_cat_raw], dtype=np.int64)

    ch_ep_to_idxs: Dict[int, List[int]] = defaultdict(list)
    ch_ep_to_group: Dict[int, int] = {}
    for i, (ge, s, sc) in enumerate(zip(ch_ep_glob, ch_starts, ch_scenes)):
        ge_i, s_i = int(ge), int(s)
        if (s_i % LOCAL_WINDOW_LEN == 0) and (s_i + LOCAL_WINDOW_LEN <= int(ch_el[ge_i])):
            ch_ep_to_idxs[ge_i].append(i)
            ch_ep_to_group[ge_i] = int(sc)
    for ge in ch_ep_to_idxs:
        ch_ep_to_idxs[ge].sort(key=lambda idx: int(ch_starts[idx]))

    ch_sel_eps = _select_stratified_episodes(ch_ep_to_idxs, ch_ep_to_group, N_EPS_PER_DS, BANK_SEED + 1)
    assert not (set(ch_sel_eps) & chain_train_set), "Chain train/val leakage!"
    ch_sel = np.array([idx for ge in ch_sel_eps for idx in ch_ep_to_idxs[ge]], dtype=np.int64)
    ch_clips, ch_pad = _gather_windows_from_mm(ch_ff, ch_fo, ch_el, ch_ep_glob[ch_sel], ch_starts[ch_sel])
    assert not ch_pad.any(), "Unexpected padding in Chain clips!"
    ch_kin_raw = _extract_unified_window_kinematics(
        ch_a7[ch_sel], ch_obj12[ch_sel], ch_obj_moved[ch_sel], negate_gripper=True
    )
    ch_kin, ch_scales = _normalize_single_dataset(ch_kin_raw)

    ch_ep_strs = v100["ep_id_strs"]
    ch_task_names = v100["task_names"]
    ch_scene_names = v100["scene_names"]

    # =========================================================================
    # 2. LIBERO Spatial Combination (`test` Unseen-10) — 250 episodes
    # =========================================================================
    print("[E39 EvalBank] Loading LIBERO Spatial Combination test...", flush=True)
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

    co_ep_to_idxs: Dict[int, List[int]] = defaultdict(list)
    co_ep_to_group: Dict[int, int] = {}
    for i, (e, s, t) in enumerate(zip(co_ep, co_fr, co_tid)):
        e_i, s_i = int(e), int(s)
        if (s_i % LOCAL_WINDOW_LEN == 0) and (s_i + LOCAL_WINDOW_LEN <= int(co_el[e_i])):
            co_ep_to_idxs[e_i].append(i)
            co_ep_to_group[e_i] = int(t)
    for e in co_ep_to_idxs:
        co_ep_to_idxs[e].sort(key=lambda idx: int(co_fr[idx]))

    co_sel_eps = _select_stratified_episodes(co_ep_to_idxs, co_ep_to_group, N_EPS_PER_DS, BANK_SEED + 2)
    assert not (set(co_sel_eps) & combo_train_set), "Combo train/test leakage!"
    assert all(co_eps_meta[int(e)]["fold"] == "test" for e in co_sel_eps), "Non-test Combo ep!"
    co_sel = np.array([idx for e in co_sel_eps for idx in co_ep_to_idxs[e]], dtype=np.int64)
    co_clips, co_pad = _gather_windows_from_mm(co_ff, co_fo, co_el, co_ep[co_sel], co_fr[co_sel])
    assert not co_pad.any(), "Unexpected padding in Combo clips!"
    co_kin_raw = _extract_unified_window_kinematics(
        co_a7[co_sel], co_obj12[co_sel], co_obj_moved[co_sel], negate_gripper=True
    )
    co_kin, co_scales = _normalize_single_dataset(co_kin_raw)

    # =========================================================================
    # 3. RLBench-18 (`val` + `test`) — 250 episodes
    # =========================================================================
    print("[E39 EvalBank] Loading RLBench-18 val+test...", flush=True)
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

    rl_ep_to_idxs: Dict[int, List[int]] = defaultdict(list)
    rl_ep_to_group: Dict[int, int] = {}
    for i, (e, s, t) in enumerate(zip(rl_ep, rl_fr, rl_tid)):
        e_i, s_i = int(e), int(s)
        if (s_i % LOCAL_WINDOW_LEN == 0) and (s_i + LOCAL_WINDOW_LEN <= int(rl_el[e_i])):
            rl_ep_to_idxs[e_i].append(i)
            rl_ep_to_group[e_i] = int(t)
    for e in rl_ep_to_idxs:
        rl_ep_to_idxs[e].sort(key=lambda idx: int(rl_fr[idx]))

    rl_sel_eps = _select_stratified_episodes(rl_ep_to_idxs, rl_ep_to_group, N_EPS_PER_DS, BANK_SEED + 3)
    for e in rl_sel_eps:
        meta_e = rl_eps_meta[int(e)]
        assert meta_e["fold"] in ("val", "test"), f"Non-eval RLBench fold: {meta_e}"
        assert meta_e["id"] not in rlb_train_ids_str, f"RLBench train leakage: {meta_e['id']}"
    rl_sel = np.array([idx for e in rl_sel_eps for idx in rl_ep_to_idxs[e]], dtype=np.int64)
    rl_clips, rl_pad = _gather_windows_from_mm(rl_ff, rl_fo, rl_el, rl_ep[rl_sel], rl_fr[rl_sel])
    assert not rl_pad.any(), "Unexpected padding in RLBench clips!"
    rl_kin_raw = _extract_unified_window_kinematics(
        rl_a7[rl_sel], rl_obj12[rl_sel], rl_obj_moved[rl_sel], negate_gripper=False
    )
    rl_kin, rl_scales = _normalize_single_dataset(rl_kin_raw)

    # =========================================================================
    # 4. Concatenate Unified Multi-Window Held-Out Bank
    # =========================================================================
    n_ch, n_co, n_rl = len(ch_sel), len(co_sel), len(rl_sel)
    N = n_ch + n_co + n_rl

    clips = np.concatenate([ch_clips, co_clips, rl_clips], axis=0)  # (N, 16, 2, 768) fp16
    assert clips.shape == (N, LOCAL_WINDOW_LEN, 2, 768)

    ds_id = np.concatenate([
        np.full(n_ch, 0, dtype=np.int64),
        np.full(n_co, 1, dtype=np.int64),
        np.full(n_rl, 2, dtype=np.int64),
    ])
    global_ep_id = np.concatenate([
        1_000_000 + ch_ep_glob[ch_sel],
        2_000_000 + co_ep[co_sel],
        3_000_000 + rl_ep[rl_sel],
    ]).astype(np.int64)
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
    obj_cat_id = np.concatenate([
        ch_obj_cat_id[ch_sel],
        np.full(n_co + n_rl, -1, dtype=np.int64),
    ]).astype(np.int64)
    start_frame = np.concatenate([ch_starts[ch_sel], co_fr[co_sel], rl_fr[rl_sel]]).astype(np.int64)
    ep_len = np.concatenate([
        ch_el[ch_ep_glob[ch_sel]], co_el[co_ep[co_sel]], rl_el[rl_ep[rl_sel]]
    ]).astype(np.int64)
    rel_time = (start_frame / np.maximum(ep_len - LOCAL_WINDOW_LEN, 1)).astype(np.float32)

    # Exact non-overlapping chronological links within each episode
    key_to_idx: Dict[Tuple[int, int], int] = {
        (int(ge), int(sf)): i for i, (ge, sf) in enumerate(zip(global_ep_id, start_frame))
    }
    assert len(key_to_idx) == N, "Duplicate (ep, start_frame) windows!"
    next_idx = np.full(N, -1, dtype=np.int64)
    prev_idx = np.full(N, -1, dtype=np.int64)
    for i, (ge, sf) in enumerate(zip(global_ep_id, start_frame)):
        ge_i, sf_i = int(ge), int(sf)
        if (ge_i, sf_i + FUTURE_HORIZON) in key_to_idx:
            next_idx[i] = key_to_idx[(ge_i, sf_i + FUTURE_HORIZON)]
        if (ge_i, sf_i - FUTURE_HORIZON) in key_to_idx:
            prev_idx[i] = key_to_idx[(ge_i, sf_i - FUTURE_HORIZON)]

    # Verify zero overlap for all linked transitions
    has_next = next_idx >= 0
    assert np.all(global_ep_id[next_idx[has_next]] == global_ep_id[has_next])
    assert np.all(start_frame[next_idx[has_next]] - start_frame[has_next] == FUTURE_HORIZON)

    packs = (ch_kin, co_kin, rl_kin)
    def _cat(k: str) -> np.ndarray:
        return np.concatenate([p[k] for p in packs], axis=0)

    speed = _cat("speed_norm")
    is_static = np.zeros(N, dtype=np.int64)
    static_thresh: Dict[str, float] = {}
    for d in range(3):
        m = ds_id == d
        th = float(np.percentile(speed[m], 25))
        static_thresh[DATASET_NAMES[d]] = round(th, 4)
        is_static[m] = (speed[m] <= th).astype(np.int64)

    # Raw CLIP visual features (no learned encoder!)
    cf = clips.astype(np.float32)
    v_ext_mean = _l2_norm(cf[:, :, 0, :].mean(axis=1))
    v_wrist_mean = _l2_norm(cf[:, :, 1, :].mean(axis=1))
    v_both_mean = _l2_norm(np.concatenate([v_ext_mean, v_wrist_mean], axis=-1))

    np.savez(EVAL_CLIPS_NPZ, clips=clips)
    np.savez_compressed(
        EVAL_BANK_NPZ,
        ds_id=ds_id,
        global_ep_id=global_ep_id,
        scene_id=scene_id,
        fine_scene_id=fine_scene_id,
        task_id=task_id,
        obj_cat_id=obj_cat_id,
        start_frame=start_frame,
        ep_len=ep_len,
        rel_time=rel_time,
        next_idx=next_idx,
        prev_idx=prev_idx,
        dpos_net=_cat("dpos_net_norm"),
        dpos_seq=_cat("dpos_seq_norm"),
        drot_net=_cat("drot_net_norm"),
        speed=speed,
        path_len=_cat("path_len_norm"),
        is_static=is_static,
        grip_mid=_cat("grip_mid"),
        grip_delta=_cat("grip_delta"),
        grip_bin=_cat("grip_bin"),
        grip_phase=_cat("grip_phase"),
        manip_stage=_cat("manip_stage"),
        obj_motion=_cat("obj_motion_norm"),
        obj_speed=_cat("obj_speed_norm"),
        obj_moved=_cat("obj_moved"),
        v_ext_mean=v_ext_mean,
        v_wrist_mean=v_wrist_mean,
        v_both_mean=v_both_mean,
    )

    # Compact per-window metadata for readable case studies
    samples_meta: List[Dict[str, Any]] = []
    for k_i, ci in enumerate(ch_sel):
        samples_meta.append({
            "idx": k_i,
            "ds": "chain",
            "ep": str(ch_ep_strs[int(ch_ep_loc[ci])]),
            "scene": str(ch_scene_names[int(ch_scenes[ci])]),
            "task": str(ch_task_names[int(ch_tasks[ci])]),
            "obj": str(ch_obj_names_raw[ci]),
            "obj_cat": str(ch_obj_cat_raw[ci]),
            "t": int(ch_starts[ci]),
        })
    for k_i, ci in enumerate(co_sel):
        e_i = int(co_ep[ci])
        me = co_eps_meta[e_i]
        samples_meta.append({
            "idx": n_ch + k_i,
            "ds": "combo",
            "ep": str(me["id"]),
            "scene": f"combo_t{int(co_tid[ci])}",
            "task": str(me["task"]),
            "obj": "",
            "obj_cat": "",
            "t": int(co_fr[ci]),
        })
    for k_i, ci in enumerate(rl_sel):
        e_i = int(rl_ep[ci])
        me = rl_eps_meta[e_i]
        samples_meta.append({
            "idx": n_ch + n_co + k_i,
            "ds": "rlbench",
            "ep": str(me["id"]),
            "scene": f"rlb_{me['task']}_v{int(rl_var[ci])}",
            "task": str(me["task"]),
            "obj": "",
            "obj_cat": "",
            "t": int(rl_fr[ci]),
        })

    meta = {
        "seed": BANK_SEED,
        "n_windows_total": N,
        "n_windows_by_ds": {"chain": n_ch, "combo": n_co, "rlbench": n_rl},
        "n_episodes_by_ds": {"chain": len(ch_sel_eps), "combo": len(co_sel_eps), "rlbench": len(rl_sel_eps)},
        "n_transitions_by_ds": {
            DATASET_NAMES[d]: int(np.sum((ds_id == d) & has_next)) for d in range(3)
        },
        "n_stage_change_transitions_by_ds": {
            DATASET_NAMES[d]: int(
                np.sum(
                    (ds_id == d)
                    & has_next
                    & (np.where(has_next, _cat("manip_stage")[np.maximum(next_idx, 0)], -1) != _cat("manip_stage"))
                )
            )
            for d in range(3)
        },
        "train_episode_overlap": 0,
        "padded_clips": 0,
        "chain_obj_cats": uniq_obj_cats,
        "normalization_scales": {"chain": ch_scales, "combo": co_scales, "rlbench": rl_scales},
        "static_speed_25pct_threshold": static_thresh,
        "samples": samples_meta,
    }
    atomic_write_json(meta, EVAL_META_JSON)
    print(
        f"[E39 EvalBank DONE] {N} non-overlapping windows across 750 held-out eps "
        f"(Chain={n_ch}, Combo={n_co}, RLBench={n_rl}; transitions={int(has_next.sum())}) "
        f"in {time.monotonic()-t0:.1f}s -> {EVAL_BANK_NPZ}",
        flush=True,
    )


if __name__ == "__main__":
    build_eval_bank(force=("--force" in sys.argv))
