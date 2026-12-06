"""Step 1: Extract and cache frozen E36 z_op (1536D) features & unified behavioral labels.

Strictly offline & read-only:
  - Loads E36 seed_42 checkpoints (`last_ema.pt`, plus `stage1_4000.pt` & `stage2_6000.pt` for stage evolution)
  - Encoder 100% frozen (`eval()`, `requires_grad=False`)
  - Zero Task ID / Action / Language / Depth fed to encoder
  - Uses exact E36/E35 evaluation data splits:
      1. Chain `val_v100` (23,390 clips, 1,555 held-out Val episodes)
      2. Combination Unseen-10 `test` (11,630 clips, 500 unseen-combination episodes)
      3. RLBench-18 `val+test` (13,146 clips, 540 episodes, 18 tasks)
      4. Zero-shot `libero_unseen` (10,432 clips, 800 episodes, 4 unseen LIBERO suites)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

from e5.train import atomic_write_json
from e9 import DEFAULT_DENSE_CACHE_DIR
from e18 import GEN_CACHE_DIR
from e25.phase_a_retrieval import load_shared_segment_context
from e29.eval_representation import encode_all_segments, encode_clips_from_arrays
from e34 import E30_COMBO_CACHE_DIR, E30_RLBENCH_CACHE_DIR, E32_CACHE_DIR, E32_PAIRS_DIR
from e34.eval_repr_multidata import (
    _build_rlbench_eval_kinematics,
    _classify_kinematic_stage_and_grip,
    _extract_combo_test_3d_kinematics,
)
from e35.eval_repr import _load_e35_full_model

from . import (
    CACHE_DIR,
    E36_FINAL_CKPT,
    E36_STAGE1_CKPT,
    E36_STAGE2_CKPT,
    OP_DIM,
    ensure_dirs,
)


def _compute_motion_labels(dpos_seq: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute unified scale-invariant Motion targets from `(N, 16, 3)` position deltas.

    Returns:
      - `dpos_net`: `(N, 3)` net displacement over 16 frames
      - `dpos_unit`: `(N, 3)` unit direction vector (zero if near-static)
      - `dpos_h1_unit`: `(N, 3)` first-half (0:8) unit direction
      - `dpos_h2_unit`: `(N, 3)` second-half (8:16) unit direction
      - `speed`: `(N,)` net displacement norm `||dpos_net||`
      - `speed_norm`: `(N,)` scale-normalized speed `speed / median(speed)`
      - `speed_bin`: `(N,)` 3-class speed regime (0=slow/static, 1=medium, 2=fast; dataset tertiles)
      - `dz`: `(N,)` net vertical displacement
      - `dz_sign`: `(N,)` binary vertical sign (0=down, 1=up)
      - `dz_active`: `(N,)` bool mask `|dz| > 40th percentile` (exact E34/E35/E36 protocol)
      - `motion_dir7`: `(N,)` 7-class dominant axis motion (0=static, 1=+x, 2=-x, 3=+y, 4=-y, 5=+z, 6=-z)
      - `motion_vec`: `(N, 11)` continuous standardized motion vector `[dpos_unit(3), h1_unit(3), h2_unit(3), log1p(speed_norm), dz_norm]`
    """
    dpos_seq = np.asarray(dpos_seq, dtype=np.float32)
    net = dpos_seq.sum(axis=1)  # (N, 3)
    h1 = dpos_seq[:, :8, :].sum(axis=1)
    h2 = dpos_seq[:, 8:, :].sum(axis=1)

    spd = np.linalg.norm(net, axis=-1).astype(np.float32)
    spd_med = float(np.median(spd)) if len(spd) > 0 else 1e-6
    spd_norm = (spd / max(spd_med, 1e-6)).astype(np.float32)

    def _unit(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        out = np.zeros_like(v, dtype=np.float32)
        m = n[:, 0] > 1e-6
        out[m] = v[m] / n[m]
        return out

    u_net = _unit(net)
    u_h1 = _unit(h1)
    u_h2 = _unit(h2)

    q33, q67 = np.quantile(spd, [1.0 / 3.0, 2.0 / 3.0])
    speed_bin = np.zeros(len(spd), dtype=np.int64)
    speed_bin[spd >= q33] = 1
    speed_bin[spd >= q67] = 2

    dz = net[:, 2].astype(np.float32)
    dz_sign = (dz >= 0.0).astype(np.int64)
    dz_thresh = float(np.percentile(np.abs(dz), 40.0))
    dz_active = (np.abs(dz) > dz_thresh)

    # 7-class dominant axis direction (static = bottom 15% speed)
    static_thr = float(np.percentile(spd, 15.0))
    motion_dir7 = np.zeros(len(spd), dtype=np.int64)
    dom_axis = np.argmax(np.abs(net), axis=1)  # 0=x, 1=y, 2=z
    for i in range(len(spd)):
        if spd[i] <= static_thr:
            motion_dir7[i] = 0
        else:
            ax = int(dom_axis[i])
            pos = net[i, ax] >= 0.0
            motion_dir7[i] = 1 + 2 * ax + (0 if pos else 1)

    dz_std = float(np.std(dz)) + 1e-6
    dz_norm = (dz / dz_std).astype(np.float32)
    log_spd = np.log1p(spd_norm).astype(np.float32)
    motion_vec = np.concatenate(
        [u_net, u_h1, u_h2, log_spd[:, None], dz_norm[:, None]], axis=1
    ).astype(np.float32)

    return {
        "dpos_net": net.astype(np.float32),
        "dpos_unit": u_net,
        "dpos_h1_unit": u_h1,
        "dpos_h2_unit": u_h2,
        "speed": spd,
        "speed_norm": spd_norm,
        "speed_bin": speed_bin,
        "dz": dz,
        "dz_sign": dz_sign,
        "dz_active": dz_active,
        "motion_dir7": motion_dir7,
        "motion_vec": motion_vec,
    }


def _episode_disjoint_split(ep_ids: np.ndarray, seed: int) -> np.ndarray:
    uniq = np.unique(ep_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    tr_set = set(perm[: len(perm) // 2].tolist())
    return np.array([int(e) in tr_set for e in ep_ids], dtype=bool)


def _save_dataset_pack(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def extract_all(device: torch.device, force: bool = False) -> None:
    ensure_dirs()
    t0 = time.monotonic()

    meta_path = CACHE_DIR / "extract_manifest.json"
    required_files = [
        CACHE_DIR / "chain.npz",
        CACHE_DIR / "combination.npz",
        CACHE_DIR / "rlbench.npz",
        CACHE_DIR / "libero_unseen.npz",
        CACHE_DIR / "stage_evolution_sub2000.npz",
    ]
    if (not force) and all(p.is_file() for p in required_files) and meta_path.is_file():
        print(f"[Extract] All caches already exist in {CACHE_DIR}. Skipping (use --force to recompute).", flush=True)
        return

    assert E36_FINAL_CKPT.is_file(), f"Missing E36 checkpoint: {E36_FINAL_CKPT}"
    print(f"[Extract] Loading frozen E36 final checkpoint: {E36_FINAL_CKPT}", flush=True)
    model, pl = _load_e35_full_model(E36_FINAL_CKPT, device)
    enc = model.local_encoder
    assert not any(p.requires_grad for p in enc.parameters())
    step_final = int(pl.get("step", -1))
    print(f"[Extract] Loaded E36 encoder (step={step_final}, frozen=True)", flush=True)

    # ------------------------------------------------------------------
    # 1. Chain val_v100 (23,390 segments)
    # ------------------------------------------------------------------
    print("[Extract] [1/4] Encoding Chain val_v100...", flush=True)
    ctx = load_shared_segment_context()
    v100_ff = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    v100_fo = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    v100_kin = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
    v100_pairs = torch.load(E32_PAIRS_DIR / "val_v100_pairs.pt", map_location="cpu", weights_only=False)

    b_val = encode_all_segments(
        enc, v100_ff, v100_fo, ctx["ep_lengths"], ctx["seg_ep_ids"], ctx["anchor_steps"],
        ctx["val_global_seg_idx"], device, batch_size=2048,
    )
    z_op_tok_ch = b_val[:, :, :OP_DIM].half().numpy()  # (N, 4, 384) fp16
    z_op_ch = b_val[:, :, :OP_DIM].float().reshape(len(b_val), -1).numpy()

    ch_a7 = np.asarray(v100_kin["a7"], dtype=np.float32)
    # Physical gripper sign alignment: LIBERO a7[:, :, 6] uses -1=open, +1=closed (corr(a7_grip, gw)=-0.858),
    # whereas RLBench uses +1=open, -1=closed. Negate LIBERO gripper channel so all datasets share +1=open, -1=closed!
    ch_gbin, ch_gph_u, ch_mst_u = _classify_kinematic_stage_and_grip(ch_a7[:, :, :3], -ch_a7[:, :, 6])
    ch_mot = _compute_motion_labels(ch_a7[:, :, :3])
    ch_contact_active = (np.asarray(v100_kin["obj_disp"], dtype=np.float32) > 0.01).astype(np.int64)
    ch_pack = {
        "z_op_tok": z_op_tok_ch,
        "z_op": z_op_ch,
        "v0_agent": np.asarray(v100_kin["v0_agent_norm"], dtype=np.float16),
        "v0_both": np.asarray(v100_kin["v0_both_norm"], dtype=np.float16),
        "ep_id": np.asarray(v100_kin["ep_ids"], dtype=np.int64),
        "seg_start": np.asarray(v100_kin["seg_starts"], dtype=np.int64),
        "scene_id": np.asarray(v100_kin["scene_ids"], dtype=np.int64),
        "task_id": np.asarray(v100_kin["task_ids"], dtype=np.int64),
        "obj_cat_id": np.asarray(v100_kin["obj_cat_ids"], dtype=np.int64),
        "probe_is_train": np.asarray(v100_kin["probe_is_train"], dtype=bool),
        "retrieval_query_idx": np.asarray(v100_pairs["retrieval_query_idx"], dtype=np.int64),
        "vis_ag_low": np.array([float(v100_pairs["vis_thresholds"]["v0_ag_low"])], dtype=np.float32),
        "vis_ag_high": np.array([float(v100_pairs["vis_thresholds"]["v0_ag_high"])], dtype=np.float32),
        "a7_pos_seq": ch_a7[:, :, :3].astype(np.float32),
        "a7_grip_seq": ch_a7[:, :, 6].astype(np.float32),
        "ee_delta_pos": np.asarray(v100_kin["ee_delta_pos"], dtype=np.float32),
        "obj_motion_12d": np.asarray(v100_kin["obj_motion_12d"], dtype=np.float32),
        "obj_disp": np.asarray(v100_kin["obj_disp"], dtype=np.float32),
        "contact_active": ch_contact_active,
        "contact_state": np.asarray(v100_kin["contact_state"], dtype=np.int64),
        "grip_bin": ch_gbin,
        "grip_phase_u": ch_gph_u,
        "grip_phase_native": np.asarray(v100_kin["grip_phase"], dtype=np.int64),
        "manip_stage_u": ch_mst_u,
        "manip_stage_8": np.asarray(v100_kin["manip_stage"], dtype=np.int64),
        **ch_mot,
    }
    _save_dataset_pack(CACHE_DIR / "chain.npz", ch_pack)
    print(f"  -> Chain saved: N={len(z_op_ch)}, z_op={z_op_ch.shape}, elapsed={time.monotonic()-t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 2. Combination Unseen-10 test (11,630 segments)
    # ------------------------------------------------------------------
    print("[Extract] [2/4] Encoding Combination unseen-10 test...", flush=True)
    combo_kin = _extract_combo_test_3d_kinematics()
    c_ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    c_fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    c_el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    Z_co4, V0_co = encode_clips_from_arrays(
        enc, c_ff, c_fo, c_el, combo_kin["ep_arr"], combo_kin["fr_arr"], device, batch_size=1024
    )
    z_op_tok_co = Z_co4[:, :, :OP_DIM].astype(np.float16)
    z_op_co = Z_co4[:, :, :OP_DIM].astype(np.float32).reshape(len(Z_co4), -1)

    co_a7 = np.asarray(combo_kin["a7_seq"], dtype=np.float32)
    co_mot = _compute_motion_labels(co_a7[:, :, :3])
    co_gbin, co_gph_u, co_mst_u = _classify_kinematic_stage_and_grip(co_a7[:, :, :3], -co_a7[:, :, 6])
    # V0_co has shape (N, 2, 768) -> agent=0, wrist=1; L2-normalize agent view for visual similarity
    co_v0_ag = V0_co[:, 0, :].astype(np.float32)
    co_v0_ag = co_v0_ag / np.maximum(np.linalg.norm(co_v0_ag, axis=-1, keepdims=True), 1e-8)
    co_v0_both = V0_co.reshape(len(Z_co4), -1).astype(np.float32)
    co_v0_both = co_v0_both / np.maximum(np.linalg.norm(co_v0_both, axis=-1, keepdims=True), 1e-8)

    co_pack = {
        "z_op_tok": z_op_tok_co,
        "z_op": z_op_co,
        "v0_agent": co_v0_ag.astype(np.float16),
        "v0_both": co_v0_both.astype(np.float16),
        "ep_id": np.asarray(combo_kin["ep_arr"], dtype=np.int64),
        "seg_start": np.asarray(combo_kin["fr_arr"], dtype=np.int64),
        "scene_id": np.asarray(combo_kin["tid_arr"], dtype=np.int64),  # task layout serves as scene group in Combo
        "task_id": np.asarray(combo_kin["tid_arr"], dtype=np.int64),
        "probe_is_train": _episode_disjoint_split(combo_kin["ep_arr"], seed=36042),
        "a7_pos_seq": co_a7[:, :, :3].astype(np.float32),
        "a7_grip_seq": co_a7[:, :, 6].astype(np.float32),
        "obj_motion_12d": np.asarray(combo_kin["obj_motion_12d"], dtype=np.float32),
        "contact_active": np.asarray(combo_kin["obj_moved_flag"], dtype=np.int64),
        "grip_bin": co_gbin,
        "grip_phase_u": co_gph_u,
        "manip_stage_u": co_mst_u,
        **co_mot,
    }
    _save_dataset_pack(CACHE_DIR / "combination.npz", co_pack)
    print(f"  -> Combination saved: N={len(z_op_co)}, elapsed={time.monotonic()-t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 3. RLBench-18 val+test (13,146 segments)
    # ------------------------------------------------------------------
    print("[Extract] [3/4] Encoding RLBench-18 val+test...", flush=True)
    rlb_kin = _build_rlbench_eval_kinematics()
    r_ff = np.load(E30_RLBENCH_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    r_fo = np.load(E30_RLBENCH_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    r_el = np.load(E30_RLBENCH_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    Z_rl4, V0_rl = encode_clips_from_arrays(
        enc, r_ff, r_fo, r_el, rlb_kin["ep_arr"], rlb_kin["fr_arr"], device, batch_size=1024
    )
    z_op_tok_rl = Z_rl4[:, :, :OP_DIM].astype(np.float16)
    z_op_rl = Z_rl4[:, :, :OP_DIM].astype(np.float32).reshape(len(Z_rl4), -1)

    rl_a7 = np.asarray(rlb_kin["a7_seq"], dtype=np.float32)
    rl_mot = _compute_motion_labels(rl_a7[:, :, :3])
    rl_v0_ag = V0_rl[:, 0, :].astype(np.float32)
    rl_v0_ag = rl_v0_ag / np.maximum(np.linalg.norm(rl_v0_ag, axis=-1, keepdims=True), 1e-8)
    rl_v0_both = V0_rl.reshape(len(Z_rl4), -1).astype(np.float32)
    rl_v0_both = rl_v0_both / np.maximum(np.linalg.norm(rl_v0_both, axis=-1, keepdims=True), 1e-8)

    rl_pack = {
        "z_op_tok": z_op_tok_rl,
        "z_op": z_op_rl,
        "v0_agent": rl_v0_ag.astype(np.float16),
        "v0_both": rl_v0_both.astype(np.float16),
        "ep_id": np.asarray(rlb_kin["ep_arr"], dtype=np.int64),
        "seg_start": np.asarray(rlb_kin["fr_arr"], dtype=np.int64),
        "scene_id": np.asarray(rlb_kin["tid_arr"], dtype=np.int64),
        "task_id": np.asarray(rlb_kin["tid_arr"], dtype=np.int64),
        "var_id": np.asarray(rlb_kin["var_arr"], dtype=np.int64),
        "probe_is_train": _episode_disjoint_split(rlb_kin["ep_arr"], seed=36043),
        "a7_pos_seq": rl_a7[:, :, :3].astype(np.float32),
        "a7_grip_seq": rl_a7[:, :, 6].astype(np.float32),
        "obj_motion_12d": np.asarray(rlb_kin["obj_motion_3d"], dtype=np.float32),
        "contact_active": np.asarray(rlb_kin["active_contact_flag"], dtype=np.int64),
        "grip_bin": np.asarray(rlb_kin["grip_bin"], dtype=np.int64),
        "grip_phase_u": np.asarray(rlb_kin["grip_phase"], dtype=np.int64),
        "manip_stage_u": np.asarray(rlb_kin["manip_stage"], dtype=np.int64),
        **rl_mot,
    }
    _save_dataset_pack(CACHE_DIR / "rlbench.npz", rl_pack)
    print(f"  -> RLBench saved: N={len(z_op_rl)}, elapsed={time.monotonic()-t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 4. Zero-shot libero_unseen (10,432 segments)
    # ------------------------------------------------------------------
    print("[Extract] [4/4] Encoding Zero-Shot libero_unseen...", flush=True)
    lu_dir = GEN_CACHE_DIR / "libero_unseen"
    lu_ff = np.load(lu_dir / "frame_features.npy", mmap_mode="r")
    lu_fo = np.load(lu_dir / "frame_offsets.npy", allow_pickle=False)
    lu_el = np.load(lu_dir / "ep_lengths.npy", allow_pickle=False)
    lu_kin = torch.load(E32_CACHE_DIR / "libero_unseen_kinematics.pt", map_location="cpu", weights_only=False)
    lu_pairs = torch.load(E32_PAIRS_DIR / "libero_unseen_pairs.pt", map_location="cpu", weights_only=False)

    z_lu4, _ = encode_clips_from_arrays(
        enc, lu_ff, lu_fo, lu_el,
        np.asarray(lu_kin["ep_ids"], dtype=np.int64),
        np.asarray(lu_kin["seg_starts"], dtype=np.int64),
        device, batch_size=1024,
    )
    z_op_tok_lu = z_lu4[:, :, :OP_DIM].astype(np.float16)
    z_op_lu = z_lu4[:, :, :OP_DIM].astype(np.float32).reshape(len(z_lu4), -1)

    lu_a7 = np.asarray(lu_kin["a7"], dtype=np.float32)
    lu_gbin, lu_gph_u, lu_mst_u = _classify_kinematic_stage_and_grip(lu_a7[:, :, :3], -lu_a7[:, :, 6])
    lu_mot = _compute_motion_labels(lu_a7[:, :, :3])
    lu_contact_active = (np.asarray(lu_kin["obj_disp"], dtype=np.float32) > 0.01).astype(np.int64)
    lu_pack = {
        "z_op_tok": z_op_tok_lu,
        "z_op": z_op_lu,
        "v0_agent": np.asarray(lu_kin["v0_agent_norm"], dtype=np.float16),
        "v0_both": np.asarray(lu_kin["v0_both_norm"], dtype=np.float16),
        "ep_id": np.asarray(lu_kin["ep_ids"], dtype=np.int64),
        "seg_start": np.asarray(lu_kin["seg_starts"], dtype=np.int64),
        "scene_id": np.asarray(lu_kin["scene_ids"], dtype=np.int64),
        "task_id": np.asarray(lu_kin["task_ids"], dtype=np.int64),
        "suite_id": np.asarray(lu_kin["suite_ids"], dtype=np.int64),
        "obj_cat_id": np.asarray(lu_kin["obj_cat_ids"], dtype=np.int64),
        "probe_is_train": np.asarray(lu_kin["probe_is_train"], dtype=bool),
        "retrieval_query_idx": np.asarray(lu_pairs["retrieval_query_idx"], dtype=np.int64),
        "vis_ag_low": np.array([float(lu_pairs["vis_thresholds"]["v0_ag_low"])], dtype=np.float32),
        "vis_ag_high": np.array([float(lu_pairs["vis_thresholds"]["v0_ag_high"])], dtype=np.float32),
        "a7_pos_seq": lu_a7[:, :, :3].astype(np.float32),
        "a7_grip_seq": lu_a7[:, :, 6].astype(np.float32),
        "ee_delta_pos": np.asarray(lu_kin["ee_delta_pos"], dtype=np.float32),
        "obj_motion_12d": np.asarray(lu_kin["obj_motion_12d"], dtype=np.float32),
        "obj_disp": np.asarray(lu_kin["obj_disp"], dtype=np.float32),
        "contact_active": lu_contact_active,
        "contact_state": np.asarray(lu_kin["contact_state"], dtype=np.int64),
        "grip_bin": lu_gbin,
        "grip_phase_u": lu_gph_u,
        "grip_phase_native": np.asarray(lu_kin["grip_phase"], dtype=np.int64),
        "manip_stage_u": lu_mst_u,
        "manip_stage_8": np.asarray(lu_kin["manip_stage"], dtype=np.int64),
        **lu_mot,
    }
    _save_dataset_pack(CACHE_DIR / "libero_unseen.npz", lu_pack)
    print(f"  -> libero_unseen saved: N={len(z_op_lu)}, elapsed={time.monotonic()-t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 5. Stage Evolution Subsample (exact E36 2,000 clips/ds, seed 35042) for 4K / 6K / 32K
    # ------------------------------------------------------------------
    print("[Extract] [Bonus] Extracting Stage 1 (4K) & Stage 2 (6K) z_op on E36 2,000/ds subsample...", flush=True)
    rng_c = np.random.default_rng(35042)
    ch_sub = rng_c.choice(len(z_op_ch), size=min(2000, len(z_op_ch)), replace=False)
    co_sub = rng_c.choice(len(z_op_co), size=min(2000, len(z_op_co)), replace=False)
    rl_sub = rng_c.choice(len(z_op_rl), size=min(2000, len(z_op_rl)), replace=False)

    stage_pack: Dict[str, np.ndarray] = {
        "chain_sub_idx": ch_sub.astype(np.int64),
        "combination_sub_idx": co_sub.astype(np.int64),
        "rlbench_sub_idx": rl_sub.astype(np.int64),
        "stage3_32k_chain": z_op_ch[ch_sub].astype(np.float16),
        "stage3_32k_combination": z_op_co[co_sub].astype(np.float16),
        "stage3_32k_rlbench": z_op_rl[rl_sub].astype(np.float16),
    }

    ch_ep_global = ctx["seg_ep_ids"][ctx["val_global_seg_idx"]].astype(np.int64)
    ch_fr_global = ctx["anchor_steps"][ctx["val_global_seg_idx"]].astype(np.int64)

    for tag, ckpt_p in (("stage1_4k", E36_STAGE1_CKPT), ("stage2_6k", E36_STAGE2_CKPT)):
        if not ckpt_p.is_file():
            continue
        m_st, _ = _load_e35_full_model(ckpt_p, device)
        e_st = m_st.local_encoder
        zc, _ = encode_clips_from_arrays(e_st, v100_ff, v100_fo, ctx["ep_lengths"], ch_ep_global[ch_sub], ch_fr_global[ch_sub], device, batch_size=1024)
        zo, _ = encode_clips_from_arrays(e_st, c_ff, c_fo, c_el, combo_kin["ep_arr"][co_sub], combo_kin["fr_arr"][co_sub], device, batch_size=1024)
        zr, _ = encode_clips_from_arrays(e_st, r_ff, r_fo, r_el, rlb_kin["ep_arr"][rl_sub], rlb_kin["fr_arr"][rl_sub], device, batch_size=1024)
        stage_pack[f"{tag}_chain"] = zc[:, :, :OP_DIM].reshape(len(zc), -1).astype(np.float16)
        stage_pack[f"{tag}_combination"] = zo[:, :, :OP_DIM].reshape(len(zo), -1).astype(np.float16)
        stage_pack[f"{tag}_rlbench"] = zr[:, :, :OP_DIM].reshape(len(zr), -1).astype(np.float16)
        del m_st, e_st
        torch.cuda.empty_cache()

    _save_dataset_pack(CACHE_DIR / "stage_evolution_sub2000.npz", stage_pack)

    manifest = {
        "final_ckpt": str(E36_FINAL_CKPT),
        "final_step": step_final,
        "stage1_ckpt": str(E36_STAGE1_CKPT),
        "stage2_ckpt": str(E36_STAGE2_CKPT),
        "counts": {
            "chain": int(len(z_op_ch)),
            "combination": int(len(z_op_co)),
            "rlbench": int(len(z_op_rl)),
            "libero_unseen": int(len(z_op_lu)),
        },
        "subsample_seed": 35042,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    atomic_write_json(manifest, meta_path)
    print(f"[Extract ALL DONE] Elapsed {manifest['elapsed_sec']}s -> {CACHE_DIR}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Extract] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)
    extract_all(device, force=args.force)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
