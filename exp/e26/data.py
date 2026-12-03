"""E26 Zero-Leakage Data & Multi-Factor Compatibility Pair Construction Pipeline.

Builds and caches three strictly separated artifacts under `exp/e26/outputs/cache/`:
  1. `v100_zop_pca512.pt`:
       Unsupervised V100 train-only (210,701 segments) mean + top-512 PCA basis U_512
       (explains 99.76% variance of frozen G2 Full z_op) and unit PCA vectors for all segments.
       ZERO labels, ZERO val/test segments used in fitting.
  2. `s5_compat_cache.pt`:
       Strictly uses ONLY the 5% labeled episodes (S5 = 700 episodes, split into
       S5_cal_train = 560 episodes / 8,495 segs and S5_cal_val = 140 episodes / 2,004 segs;
       enforced via `allowed_episode_ids=s5_eps`).
       Extracts multi-factor behavioral compatibility signals:
         - Normalized 16-step motion structure (D_act, 3D translation direction cosine)
         - Grasp / Release 5-class phase + 7-class physical contact state (from proprio finger width)
         - Interaction geometry (EE height z, 6D EE orientation, gripper contact width, wrist/scene v0)
         - Bidirectional Frozen E19 Forward Predictor transfer error Excess(A<-B) & Excess(B<-A)
       Precomputes structured candidate pools (M=96 per S5_cal_train anchor) covering:
         - Cross-layout, cross-task compatible positives
         - Hard Negative 1: Same scene, different operation
         - Hard Negative 2: Visually similar, opposite motion direction
         - Hard Negative 3: Action-similar, conflicting phase/contact or interaction geometry
         - Fine-grained frozen G2 z_op top-32 neighborhood (for sharp large-bank ranking)
  3. `v100_reuse_pool.pt`:
       65,536 unlabeled V100 train-only segments spanning all 13,995 train episodes with
       precomputed CLIP visual state-change targets (v0, delta_v_seg, seg_valid) for fast
       auxiliary L_reuse and L_reg regularization. ZERO actions, ZERO task/layout metadata.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_torch_save, atomic_write_json
from e16.video_relations import ConditionalStateChangePredictor, compute_clip_state_change_targets
from e20 import DENSE_CACHE_DIR, E5_CACHE_DIR, STAGE2_MEM_H_DIR
from e23 import E23_CACHE_DIR
from e23.action_reusability import (
    ActionReusabilityStats,
    extract_weighted_action_phi,
    fit_action_reusability_stats,
    load_allowed_segment_actions,
)
from e23.audit_and_cache import CAL_SPLIT_PATH
from e24_c.audit_and_diagnostics import classify_gripper_phase
from e25.audit import load_e19_reuse_heads_and_predictor
from e25.phase_a_retrieval import load_shared_segment_context

from . import (
    E26_CACHE_DIR,
    EMBED_DIM,
    G2_FULL_CKPT,
    LOCAL_WINDOW_LEN,
    OP_DIM,
    PROJ_DIM,
    Z_OP_DIM,
)


def classify_physical_contact_state(
    grip_phase: np.ndarray,
    gw_start: np.ndarray,
    gw_mid: np.ndarray,
    gw_end: np.ndarray,
    hold_width_thresh: float = 0.015,
) -> np.ndarray:
    """7-class physical contact state combining gripper command phase & physical finger opening width.

    Classes:
      0: open_free
      1: grasp_onto_obj   (closing transition ending with finger gap > 1.5cm)
      2: grasp_empty      (closing transition ending with empty closed fingers)
      3: close_holding    (closed hold with object between fingers)
      4: close_empty_push (closed hold with empty fingers, e.g., pushing/pressing)
      5: release_from_obj (opening transition starting from holding object)
      6: release_empty    (opening transition starting from empty closed fingers)
    """
    n = len(grip_phase)
    ct = np.zeros(n, dtype=np.int64)
    ct[grip_phase == 0] = 0
    ct[(grip_phase == 1) & (gw_end > hold_width_thresh)] = 1
    ct[(grip_phase == 1) & (gw_end <= hold_width_thresh)] = 2
    ct[(grip_phase == 2) & (gw_mid > hold_width_thresh)] = 3
    ct[(grip_phase == 2) & (gw_mid <= hold_width_thresh)] = 4
    ct[(grip_phase == 3) & (gw_start > hold_width_thresh)] = 5
    ct[(grip_phase == 3) & (gw_start <= hold_width_thresh)] = 6
    ct[grip_phase == 4] = 1
    return ct


def load_allowed_segment_proprio(
    seg_global_idx: np.ndarray,
    seg_ep_ids: np.ndarray,
    *,
    allowed_episode_ids: List[int],
    ctx: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Load start/mid/end 11D proprioception ONLY for allowed S5 episodes (strict anti-leakage)."""
    allowed_set = {int(e) for e in allowed_episode_ids}
    bad = [int(e) for e in np.unique(seg_ep_ids).tolist() if int(e) not in allowed_set]
    if bad:
        raise PermissionError(f"ANTI-LEAKAGE VIOLATION: Attempted to load proprio for disallowed episodes {bad[:5]}!")

    proprio = np.load(E5_CACHE_DIR / "proprio_11d.npy", mmap_mode="r")
    act_off = np.load(E5_CACHE_DIR / "action_offsets.npy", allow_pickle=False).astype(np.int64)
    mem_steps = ctx["anchor_steps"].astype(np.int64)
    ep_lens = ctx["ep_lengths"].astype(np.int64)

    st = mem_steps[seg_global_idx]
    mid_st = np.minimum(st + 8, np.maximum(ep_lens[seg_ep_ids] - 1, 0))
    end_st = np.minimum(st + LOCAL_WINDOW_LEN - 1, np.maximum(ep_lens[seg_ep_ids] - 1, 0))

    p_s = np.asarray(proprio[act_off[seg_ep_ids] + st], dtype=np.float32)
    p_m = np.asarray(proprio[act_off[seg_ep_ids] + mid_st], dtype=np.float32)
    p_e = np.asarray(proprio[act_off[seg_ep_ids] + end_st], dtype=np.float32)

    return {
        "ee_pos_start": p_s[:, :3],
        "ee_pos_mid": p_m[:, :3],
        "ee_z_start": p_s[:, 2],
        "ee_z_mid": p_m[:, 2],
        "ee_ori_start": p_s[:, 3:9],
        "ee_ori_mid": p_m[:, 3:9],
        "gw_start": p_s[:, 9] - p_s[:, 10],
        "gw_mid": p_m[:, 9] - p_m[:, 10],
        "gw_end": p_e[:, 9] - p_e[:, 10],
    }


@torch.inference_mode()
def gather_clip_state_change_targets(
    seg_indices: np.ndarray,
    *,
    ctx: Dict[str, Any],
    device: torch.device,
    batch_size: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(v0, delta_v_seg, seg_valid)` CLIP targets on CPU fp16/fp32."""
    frame_feats = np.load(DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    frame_offs = np.load(DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
    ep_lens = ctx["ep_lengths"]
    seg_ep_ids = ctx["seg_ep_ids"]
    anchor_steps = ctx["anchor_steps"]

    n = len(seg_indices)
    v0_out = torch.empty((n, 2, EMBED_DIM), dtype=torch.float16)
    dv_out = torch.empty((n, 4, 2, EMBED_DIM), dtype=torch.float16)
    sv_out = torch.empty((n, 4), dtype=torch.float32)
    offs16 = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        si = seg_indices[s:e]
        eps = seg_ep_ids[si]
        st = anchor_steps[si].astype(np.int64)
        idx16 = st[:, None] + offs16
        pad = idx16 >= ep_lens[eps, None]
        safe16 = np.minimum(idx16, np.maximum(ep_lens[eps, None] - 1, 0))
        clips = torch.from_numpy(frame_feats[frame_offs[eps, None] + safe16]).to(device=device, dtype=torch.float32)
        pad_t = torch.from_numpy(pad).to(device=device)
        clips = clips.masked_fill(pad_t[:, :, None, None], 0.0)
        tgts = compute_clip_state_change_targets(clips, pad_t, None)
        v0_out[s:e] = tgts["v0"].half().cpu()
        dv_out[s:e] = tgts["delta_v_seg"].half().cpu()
        sv_out[s:e] = tgts["seg_valid"].float().cpu()
    return v0_out, dv_out, sv_out


@torch.inference_mode()
def build_v100_zop_pca_cache(
    *,
    ctx: Dict[str, Any],
    g2_mem_b: torch.Tensor,
    device: torch.device,
    force: bool = False,
) -> Dict[str, Any]:
    """Fit unsupervised PCA-512 strictly on V100 train segments (zero labels, zero val/test)."""
    out_path = E26_CACHE_DIR / "v100_zop_pca512.pt"
    if (not force) and out_path.is_file():
        return torch.load(out_path, map_location="cpu", weights_only=False)

    t0 = time.monotonic()
    train_idx = ctx["train_global_seg_idx"]
    n_all = int(g2_mem_b.shape[0])
    zop_tr = g2_mem_b[train_idx, :, :OP_DIM].float().reshape(len(train_idx), Z_OP_DIM)
    z_mean = zop_tr.mean(dim=0)  # (1536,)

    cov = torch.zeros((Z_OP_DIM, Z_OP_DIM), device=device, dtype=torch.float64)
    zm_gpu = z_mean.to(device=device, dtype=torch.float64)
    for s in range(0, len(train_idx), 16384):
        b = zop_tr[s : s + 16384].to(device=device, dtype=torch.float64) - zm_gpu[None, :]
        cov += b.T @ b
    cov /= float(len(train_idx))

    eigvals, eigvecs = torch.linalg.eigh(cov)
    eigvals = eigvals.flip(0)
    eigvecs = eigvecs.flip(1)
    pca_basis = eigvecs[:, :PROJ_DIM].float().cpu()  # (1536, 512)
    explained_var = float((eigvals[:PROJ_DIM].sum() / eigvals.sum().clamp_min(1e-12)).item())

    # Project all 234,091 segments to unit-norm x512 fp16
    basis_gpu = pca_basis.to(device=device, dtype=torch.float32)
    zm_f32 = z_mean.to(device=device, dtype=torch.float32)
    x512_all = torch.empty((n_all, PROJ_DIM), dtype=torch.float16)
    for s in range(0, n_all, 16384):
        e = min(s + 16384, n_all)
        zb = g2_mem_b[s:e, :, :OP_DIM].to(device=device, dtype=torch.float32).reshape(e - s, Z_OP_DIM)
        xb = F.normalize((zb - zm_f32[None, :]) @ basis_gpu, dim=-1, eps=1e-6)
        x512_all[s:e] = xb.half().cpu()

    payload = {
        "z_mean": z_mean,
        "pca_basis": pca_basis,
        "explained_var_512": explained_var,
        "num_fit_train_segments": int(len(train_idx)),
        "uses_val_or_test": False,
        "uses_labels": False,
        "x512_all_fp16": x512_all,
    }
    atomic_torch_save(payload, out_path)
    print(
        f"[E26 Data] Built V100 PCA-{PROJ_DIM} cache (explained_var={100*explained_var:.3f}%) in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return payload


@torch.inference_mode()
def _eval_fp_mse_pairs(
    fp: ConditionalStateChangePredictor,
    v0_a: torch.Tensor,
    dv_a: torch.Tensor,
    sv_a: torch.Tensor,
    z_op_b: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 4096,
) -> torch.Tensor:
    n = v0_a.shape[0]
    out = torch.empty(n, dtype=torch.float32, device=device)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        pdv, _ = fp(v0_a[s:e], z_op_b[s:e])
        sq = (pdv - dv_a[s:e]).square().mean(dim=(2, 3))
        out[s:e] = (sq * sv_a[s:e]).sum(dim=1) / sv_a[s:e].sum(dim=1).clamp_min(1.0)
    return out


@torch.inference_mode()
def build_s5_compatibility_cache(
    *,
    ctx: Dict[str, Any],
    g2_mem_b: torch.Tensor,
    x512_all: torch.Tensor,
    fp: ConditionalStateChangePredictor,
    device: torch.device,
    m_cand: int = 96,
    force: bool = False,
) -> Dict[str, Any]:
    """Build multi-factor directed behavioral compatibility pools strictly on S5 (5% labeled)."""
    out_path = E26_CACHE_DIR / "s5_compat_cache.pt"
    if (not force) and out_path.is_file():
        return torch.load(out_path, map_location="cpu", weights_only=False)

    t0 = time.monotonic()
    cal_split = json.loads(CAL_SPLIT_PATH.read_text())
    s5_eps = cal_split["s5_episode_indices"]
    cal_train_eps = cal_split["cal_train_episode_indices"]
    cal_val_eps = cal_split["cal_val_episode_indices"]

    # Hard anti-leakage checks
    ep_folds = ctx["ep_folds"]
    assert all(ep_folds[e] == "train" for e in s5_eps), "S5 must be strictly inside train fold!"
    assert len(set(cal_train_eps) & set(cal_val_eps)) == 0

    tr_act = load_allowed_segment_actions(cal_train_eps, allowed_episode_ids=s5_eps)
    va_act = load_allowed_segment_actions(cal_val_eps, allowed_episode_ids=s5_eps)
    stats = fit_action_reusability_stats(tr_act)

    seg_v0_all = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)["seg_v0"]
    ep_tasks = ctx["ep_tasks"]
    ep_layouts = ctx["ep_layouts"]
    uniq_tasks = sorted(set(ep_tasks.tolist()))
    t_to_id = {t: i for i, t in enumerate(uniq_tasks)}
    ep_task_ids = np.array([t_to_id[t] for t in ep_tasks], dtype=np.int64)

    def _pack_split(act_dict: Dict[str, Any], split_name: str) -> Dict[str, Any]:
        seg_g = act_dict["seg_global_idx"].astype(np.int64)
        seg_e = act_dict["seg_ep_ids"].astype(np.int64)
        a7 = act_dict["actions_7d"].float()  # (N, 16, 7)
        phi = extract_weighted_action_phi(a7, stats).float()  # (N, 112)
        gp = classify_gripper_phase(a7[:, :, 6].numpy())
        prop = load_allowed_segment_proprio(seg_g, seg_e, allowed_episode_ids=s5_eps, ctx=ctx)
        ct = classify_physical_contact_state(gp, prop["gw_start"], prop["gw_mid"], prop["gw_end"])

        net_dp = a7[:, :, :3].sum(dim=1)  # (N, 3)
        move_mag = net_dp.norm(dim=-1)
        move_dir = F.normalize(net_dp, dim=-1, eps=1e-6)

        v0_raw = seg_v0_all[seg_g].float()  # (N, 2, 768)
        v0_agent = F.normalize(v0_raw[:, 0, :], dim=-1)
        v0_wrist = F.normalize(v0_raw[:, 1, :], dim=-1)
        v0_both = F.normalize(v0_raw.reshape(len(seg_g), -1), dim=-1)

        v0_t, dv_t, sv_t = gather_clip_state_change_targets(seg_g, ctx=ctx, device=device)
        zop_t = g2_mem_b[seg_g, :, :OP_DIM].float().reshape(len(seg_g), Z_OP_DIM)
        self_mse = _eval_fp_mse_pairs(
            fp,
            v0_t.to(device, dtype=torch.float32),
            dv_t.to(device, dtype=torch.float32),
            sv_t.to(device, dtype=torch.float32),
            zop_t.to(device, dtype=torch.float32),
            device=device,
        ).cpu()

        print(
            f"[E26 Data] Packed {split_name}: N={len(seg_g):,}, self_pred_mse={self_mse.mean().item():.5f}",
            flush=True,
        )
        return {
            "seg_global_idx": torch.from_numpy(seg_g),
            "seg_ep_ids": torch.from_numpy(seg_e),
            "seg_task_ids": torch.from_numpy(ep_task_ids[seg_e]),
            "seg_layouts": torch.from_numpy(ep_layouts[seg_e]),
            "x512": x512_all[seg_g].clone(),  # fp16
            "phi": phi,
            "a7": a7.half(),
            "grip_phase": torch.from_numpy(gp).long(),
            "contact_state": torch.from_numpy(ct).long(),
            "move_mag": move_mag,
            "move_dir": move_dir,
            "ee_z": torch.from_numpy(prop["ee_z_start"]).float(),
            "ee_ori": F.normalize(torch.from_numpy(prop["ee_ori_start"]).float(), dim=-1),
            "gw_mid": torch.from_numpy(prop["gw_mid"]).float(),
            "v0_agent": v0_agent.half(),
            "v0_wrist": v0_wrist.half(),
            "v0_both": v0_both.half(),
            "self_pred_mse": self_mse,
            "v0_fp16": v0_t,
            "dv_fp16": dv_t,
            "sv_fp32": sv_t,
        }

    tr_pack = _pack_split(tr_act, "S5_cal_train")
    va_pack = _pack_split(va_act, "S5_cal_val")

    # -----------------------------------------------------------------------
    # Mine structured candidate pool (M = 96 per anchor) on S5_cal_train ONLY
    # -----------------------------------------------------------------------
    N = int(len(tr_pack["seg_global_idx"]))
    x_gpu = tr_pack["x512"].to(device=device, dtype=torch.float32)
    phi_gpu = tr_pack["phi"].to(device=device, dtype=torch.float32)
    gp_gpu = tr_pack["grip_phase"].to(device=device)
    ct_gpu = tr_pack["contact_state"].to(device=device)
    mag_gpu = tr_pack["move_mag"].to(device=device)
    dir_gpu = tr_pack["move_dir"].to(device=device)
    ez_gpu = tr_pack["ee_z"].to(device=device)
    ori_gpu = tr_pack["ee_ori"].to(device=device)
    gw_gpu = tr_pack["gw_mid"].to(device=device)
    vag_gpu = tr_pack["v0_agent"].to(device=device, dtype=torch.float32)
    vwr_gpu = tr_pack["v0_wrist"].to(device=device, dtype=torch.float32)
    vbo_gpu = tr_pack["v0_both"].to(device=device, dtype=torch.float32)
    ep_gpu = tr_pack["seg_ep_ids"].to(device=device)
    lay_gpu = tr_pack["seg_layouts"].to(device=device)
    tid_gpu = tr_pack["seg_task_ids"].to(device=device)

    cand_idx = np.empty((N, m_cand), dtype=np.int32)
    cand_roles = np.zeros((N, m_cand), dtype=np.uint8)
    # Bitmask roles:
    #   bit 0 (1): cross-layout, cross-task compatible positive
    #   bit 1 (2): HN1 same-scene diff-op
    #   bit 2 (4): HN2 visually-similar opposite motion direction
    #   bit 3 (8): HN3 action-similar phase/contact/interaction-geometry conflict
    #   bit 4 (16): fine z_op neighborhood candidate
    #   bit 5 (32): strict action-only positive (for e26_action_only ablation)

    cand_d_act = np.empty((N, m_cand), dtype=np.float32)
    cand_geo_cost = np.empty((N, m_cand), dtype=np.float32)
    cand_phase_pen = np.empty((N, m_cand), dtype=np.float32)
    cand_dir_pen = np.empty((N, m_cand), dtype=np.float32)
    cand_xscene = np.empty((N, m_cand), dtype=bool)
    cand_v0_cos = np.empty((N, m_cand), dtype=np.float32)
    cand_wr_cos = np.empty((N, m_cand), dtype=np.float32)

    # Pre-extract raw z_op and CLIP targets on GPU for bidirectional Frozen E19 PredMSE
    tr_zop_gpu = g2_mem_b[tr_pack["seg_global_idx"].numpy(), :, :OP_DIM].to(device=device, dtype=torch.float32).reshape(N, Z_OP_DIM)
    tr_v0_gpu = tr_pack["v0_fp16"].to(device=device, dtype=torch.float32)
    tr_dv_gpu = tr_pack["dv_fp16"].to(device=device, dtype=torch.float32)
    tr_sv_gpu = tr_pack["sv_fp32"].to(device=device, dtype=torch.float32)
    tr_self_gpu = tr_pack["self_pred_mse"].to(device=device, dtype=torch.float32)

    cand_exc_ab = np.empty((N, m_cand), dtype=np.float32)
    cand_exc_ba = np.empty((N, m_cand), dtype=np.float32)

    n_pos_slots = 16
    n_hn1_slots = 16
    n_hn2_slots = 12
    n_hn3_slots = 16
    n_fine_slots = m_cand - (n_pos_slots + n_hn1_slots + n_hn2_slots + n_hn3_slots)  # 36

    rng = np.random.default_rng(26042)
    chunk = 256
    t_mine = time.monotonic()

    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        B = e - s

        sim_z = x_gpu[s:e] @ x_gpu.T  # (B, N)
        d_act = torch.cdist(phi_gpu[s:e], phi_gpu, p=2)  # (B, N)
        dir_c = dir_gpu[s:e] @ dir_gpu.T
        both_mov = (mag_gpu[s:e, None] > 0.08) & (mag_gpu[None, :] > 0.08)
        dir_pen = torch.where(both_mov, F.relu(0.3 - dir_c), torch.zeros_like(dir_c))

        dz = (ez_gpu[s:e, None] - ez_gpu[None, :]).abs()
        ori_c = ori_gpu[s:e] @ ori_gpu.T
        dgw = (gw_gpu[s:e, None] - gw_gpu[None, :]).abs()
        ag_c = vag_gpu[s:e] @ vag_gpu.T
        wr_c = vwr_gpu[s:e] @ vwr_gpu.T
        v0_c = vbo_gpu[s:e] @ vbo_gpu.T

        diff_ep = ep_gpu[s:e, None] != ep_gpu[None, :]
        x_lt = diff_ep & (lay_gpu[s:e, None] != lay_gpu[None, :]) & (tid_gpu[s:e, None] != tid_gpu[None, :])
        same_gp = gp_gpu[s:e, None] == gp_gpu[None, :]
        same_ct = ct_gpu[s:e, None] == ct_gpu[None, :]

        # Normalized interaction geometry discrepancy
        # Combines EE height, EE approach orientation, physical gripper contact width, and wrist-view target geometry
        geo_cost = (
            (dz / 0.12).clamp_max(2.0)
            + (1.0 - ori_c).clamp(0.0, 2.0) * 2.5
            + (dgw / 0.03).clamp_max(2.0) * 0.7
            + (1.0 - wr_c).clamp(0.0, 2.0) * 0.6
        )
        phase_pen = (~same_gp).float() * 1.0 + (same_gp & (~same_ct)).float() * 0.45

        # Composite pre-predictor compatibility cost (lower = more compatible)
        pre_cost = d_act + 0.50 * phase_pen + 0.25 * geo_cost + 0.35 * dir_pen

        # 1. Cross-layout, cross-task compatible positives
        pos_mask = (
            x_lt
            & (d_act <= 0.50)
            & same_gp
            & same_ct
            & (dz <= 0.12)
            & (ori_c >= 0.80)
            & ((~both_mov) | (dir_c >= 0.25))
        )
        # Fallback if a rare anchor has < n_pos_slots strict positives: relax to cross-layout compatible
        pos_score = -pre_cost + torch.where(pos_mask, 10.0, torch.where(x_lt & same_gp, 2.0, -5.0))
        pos_score.masked_fill_(~diff_ep, -1e6)
        idx_pos = torch.topk(pos_score, k=n_pos_slots, dim=1).indices  # (B, 16)

        # 2. HN1: Same scene (agentview >= 0.84 or same layout), different op (d_act >= 0.65 or !same_gp)
        hn1_mask = diff_ep & ((ag_c >= 0.84) | (lay_gpu[s:e, None] == lay_gpu[None, :])) & ((d_act >= 0.65) | (~same_gp))
        hn1_score = sim_z + torch.where(hn1_mask, 5.0, -5.0)
        hn1_score.masked_fill_(~diff_ep, -1e6)
        idx_hn1 = torch.topk(hn1_score, k=n_hn1_slots, dim=1).indices  # (B, 16)

        # 3. HN2: Visually similar (v0 >= 0.68 or z_op >= 0.45), opposite motion direction (dir_c <= 0.0, both moving)
        hn2_mask = diff_ep & ((v0_c >= 0.68) | (sim_z >= 0.45)) & both_mov & (dir_c <= 0.0)
        hn2_score = sim_z - 0.5 * dir_c + torch.where(hn2_mask, 5.0, -5.0)
        hn2_score.masked_fill_(~diff_ep, -1e6)
        idx_hn2 = torch.topk(hn2_score, k=n_hn2_slots, dim=1).indices  # (B, 12)

        # 4. HN3: Action-similar (d_act <= 0.55) BUT conflicting phase/contact OR conflicting interaction geometry
        hn3_mask = diff_ep & (d_act <= 0.55) & ((~same_gp) | (~same_ct) | (dz > 0.10) | (ori_c < 0.80) | (dgw > 0.025))
        hn3_score = sim_z + 0.3 * geo_cost + 0.5 * phase_pen + torch.where(hn3_mask, 5.0, -5.0)
        hn3_score.masked_fill_(~diff_ep, -1e6)
        idx_hn3 = torch.topk(hn3_score, k=n_hn3_slots, dim=1).indices  # (B, 16)

        # 5. Fine-grained z_op top-36 neighborhood (crucial for sharpening 210k Top-1/Top-8!)
        sim_z_masked = sim_z.masked_fill(~diff_ep, -1e6)
        idx_fine = torch.topk(sim_z_masked, k=n_fine_slots, dim=1).indices  # (B, 36)

        # Combine & deduplicate per anchor, backfilling with random cross-episode segments if duplicates exist
        raw_cat = torch.cat([idx_pos, idx_hn1, idx_hn2, idx_hn3, idx_fine], dim=1).cpu().numpy()  # (B, 96)
        ep_s_np = tr_pack["seg_ep_ids"].numpy()[s:e]
        ep_all_np = tr_pack["seg_ep_ids"].numpy()

        dedup = np.empty((B, m_cand), dtype=np.int32)
        for bi in range(B):
            seen = set()
            row: List[int] = []
            for cid in raw_cat[bi].tolist():
                if cid not in seen:
                    seen.add(cid)
                    row.append(cid)
            while len(row) < m_cand:
                rands = rng.integers(0, N, size=32)
                for rc in rands.tolist():
                    if rc not in seen and ep_all_np[rc] != ep_s_np[bi]:
                        seen.add(rc)
                        row.append(rc)
                        if len(row) == m_cand:
                            break
            dedup[bi] = np.array(row[:m_cand], dtype=np.int32)

        dedup_t = torch.from_numpy(dedup).to(device=device, dtype=torch.long)  # (B, M)
        row_ar = torch.arange(B, device=device)[:, None]

        # Gather exact pair attributes & role bitmasks
        g_dact = d_act[row_ar, dedup_t]
        g_geo = geo_cost[row_ar, dedup_t]
        g_ph = phase_pen[row_ar, dedup_t]
        g_dp = dir_pen[row_ar, dedup_t]
        g_xlt = x_lt[row_ar, dedup_t]
        g_v0 = v0_c[row_ar, dedup_t]
        g_wr = wr_c[row_ar, dedup_t]

        m_pos = pos_mask[row_ar, dedup_t]
        m_hn1 = hn1_mask[row_ar, dedup_t]
        m_hn2 = hn2_mask[row_ar, dedup_t]
        m_hn3 = hn3_mask[row_ar, dedup_t]
        m_act_pos = x_lt[row_ar, dedup_t] & (g_dact <= 0.35)
        # Mark fine z_op neighborhood (top 36 in sim_z)
        z_thresh = torch.topk(sim_z_masked, k=n_fine_slots, dim=1).values[:, -1:]
        m_fine = sim_z[row_ar, dedup_t] >= z_thresh

        roles_b = (
            m_pos.to(torch.uint8) * 1
            + m_hn1.to(torch.uint8) * 2
            + m_hn2.to(torch.uint8) * 4
            + m_hn3.to(torch.uint8) * 8
            + m_fine.to(torch.uint8) * 16
            + m_act_pos.to(torch.uint8) * 32
        )

        # Compute EXACT bidirectional Frozen E19 Forward Predictor Excess MSE for all (B, M) pairs!
        # Forward A <- B: F_psi(v0_A, z_op_B) vs dv_A
        flat_b = dedup_t.reshape(-1)
        v0_a_rep = tr_v0_gpu[s:e, None].expand(B, m_cand, 2, EMBED_DIM).reshape(B * m_cand, 2, EMBED_DIM)
        dv_a_rep = tr_dv_gpu[s:e, None].expand(B, m_cand, 4, 2, EMBED_DIM).reshape(B * m_cand, 4, 2, EMBED_DIM)
        sv_a_rep = tr_sv_gpu[s:e, None].expand(B, m_cand, 4).reshape(B * m_cand, 4)
        z_b_flat = tr_zop_gpu[flat_b]
        mse_ab = _eval_fp_mse_pairs(fp, v0_a_rep, dv_a_rep, sv_a_rep, z_b_flat, device=device).reshape(B, m_cand)
        exc_ab = mse_ab - tr_self_gpu[s:e, None]

        # Reverse B <- A: F_psi(v0_B, z_op_A) vs dv_B
        z_a_rep = tr_zop_gpu[s:e, None].expand(B, m_cand, Z_OP_DIM).reshape(B * m_cand, Z_OP_DIM)
        mse_ba = _eval_fp_mse_pairs(
            fp, tr_v0_gpu[flat_b], tr_dv_gpu[flat_b], tr_sv_gpu[flat_b], z_a_rep, device=device
        ).reshape(B, m_cand)
        exc_ba = mse_ba - tr_self_gpu[dedup_t]

        cand_idx[s:e] = dedup
        cand_roles[s:e] = roles_b.cpu().numpy()
        cand_d_act[s:e] = g_dact.cpu().numpy()
        cand_geo_cost[s:e] = g_geo.cpu().numpy()
        cand_phase_pen[s:e] = g_ph.cpu().numpy()
        cand_dir_pen[s:e] = g_dp.cpu().numpy()
        cand_xscene[s:e] = g_xlt.cpu().numpy()
        cand_v0_cos[s:e] = g_v0.cpu().numpy()
        cand_wr_cos[s:e] = g_wr.cpu().numpy()
        cand_exc_ab[s:e] = exc_ab.cpu().numpy()
        cand_exc_ba[s:e] = exc_ba.cpu().numpy()

    # Drop heavy CLIP tensors from s5_compat_cache (keep them lightweight; V100 reuse pool carries unlabeled CLIP targets)
    for pack in (tr_pack, va_pack):
        for k in ("v0_fp16", "dv_fp16", "sv_fp32"):
            del pack[k]

    # Also compute cal_val -> cal_train Frozen E19 Predictor excess MSE for top-64 z_op neighbors
    # so S5_cal_val can select checkpoints on BOTH action compatibility AND visual state-change transfer!
    N_va = int(len(va_pack["seg_global_idx"]))
    va_v0_t, va_dv_t, va_sv_t = gather_clip_state_change_targets(
        va_pack["seg_global_idx"].numpy(), ctx=ctx, device=device
    )
    va_v0_g = va_v0_t.to(device=device, dtype=torch.float32)
    va_dv_g = va_dv_t.to(device=device, dtype=torch.float32)
    va_sv_g = va_sv_t.to(device=device, dtype=torch.float32)
    va_self_g = va_pack["self_pred_mse"].to(device=device, dtype=torch.float32)
    va_x_g = va_pack["x512"].to(device=device, dtype=torch.float32)
    va_top64_idx = torch.topk(va_x_g @ x_gpu.T, k=64, dim=1).indices  # (N_va, 64)
    va_top64_exc = np.empty((N_va, 64), dtype=np.float32)
    for s in range(0, N_va, 128):
        e = min(s + 128, N_va)
        B = e - s
        fb = va_top64_idx[s:e].reshape(-1)
        v0r = va_v0_g[s:e, None].expand(B, 64, 2, EMBED_DIM).reshape(B * 64, 2, EMBED_DIM)
        dvr = va_dv_g[s:e, None].expand(B, 64, 4, 2, EMBED_DIM).reshape(B * 64, 4, 2, EMBED_DIM)
        svr = va_sv_g[s:e, None].expand(B, 64, 4).reshape(B * 64, 4)
        mses = _eval_fp_mse_pairs(fp, v0r, dvr, svr, tr_zop_gpu[fb], device=device).reshape(B, 64)
        va_top64_exc[s:e] = (mses - va_self_g[s:e, None]).cpu().numpy()

    role_stats = {
        "frac_anchors_with_pos": round(float(((cand_roles & 1) > 0).any(axis=1).mean()), 4),
        "frac_anchors_with_hn1": round(float(((cand_roles & 2) > 0).any(axis=1).mean()), 4),
        "frac_anchors_with_hn2": round(float(((cand_roles & 4) > 0).any(axis=1).mean()), 4),
        "frac_anchors_with_hn3": round(float(((cand_roles & 8) > 0).any(axis=1).mean()), 4),
        "mean_pos_per_anchor": round(float(((cand_roles & 1) > 0).sum(axis=1).mean()), 2),
        "mean_hn1_per_anchor": round(float(((cand_roles & 2) > 0).sum(axis=1).mean()), 2),
        "mean_hn2_per_anchor": round(float(((cand_roles & 4) > 0).sum(axis=1).mean()), 2),
        "mean_hn3_per_anchor": round(float(((cand_roles & 8) > 0).sum(axis=1).mean()), 2),
        "mean_exc_ab_pos": round(float(cand_exc_ab[(cand_roles & 1) > 0].mean()), 6),
        "mean_exc_ab_hn3": round(float(cand_exc_ab[(cand_roles & 8) > 0].mean()), 6),
        "mean_abs_dir_asym_exc": round(float(np.abs(cand_exc_ab - cand_exc_ba).mean()), 6),
    }

    payload = {
        "action_stats": stats.to_dict(),
        "s5_episode_indices": s5_eps,
        "cal_train_episode_indices": cal_train_eps,
        "cal_val_episode_indices": cal_val_eps,
        "uses_u95_actions": False,
        "uses_val_actions": False,
        "m_cand": int(m_cand),
        "role_stats": role_stats,
        "cal_train": tr_pack,
        "cal_val": va_pack,
        "cal_val_top64_idx": va_top64_idx.cpu().int(),
        "cal_val_top64_exc": torch.from_numpy(va_top64_exc),
        "train_pools": {
            "cand_idx": torch.from_numpy(cand_idx),
            "cand_roles": torch.from_numpy(cand_roles),
            "cand_d_act": torch.from_numpy(cand_d_act),
            "cand_geo_cost": torch.from_numpy(cand_geo_cost),
            "cand_phase_pen": torch.from_numpy(cand_phase_pen),
            "cand_dir_pen": torch.from_numpy(cand_dir_pen),
            "cand_xscene": torch.from_numpy(cand_xscene),
            "cand_v0_cos": torch.from_numpy(cand_v0_cos),
            "cand_wr_cos": torch.from_numpy(cand_wr_cos),
            "cand_exc_ab": torch.from_numpy(cand_exc_ab),
            "cand_exc_ba": torch.from_numpy(cand_exc_ba),
        },
    }
    atomic_torch_save(payload, out_path)
    atomic_write_json(role_stats, E26_CACHE_DIR / "s5_compat_mining_stats.json")
    print(
        f"[E26 Data] Built S5 compatibility pools ({N:,} x {m_cand}) in {time.monotonic()-t_mine:.1f}s "
        f"(total {time.monotonic()-t0:.1f}s) | {json.dumps(role_stats)}",
        flush=True,
    )
    return payload


@torch.inference_mode()
def build_v100_unlabeled_reuse_pool(
    *,
    ctx: Dict[str, Any],
    g2_mem_b: torch.Tensor,
    x512_all: torch.Tensor,
    device: torch.device,
    pool_size: int = 65536,
    seed: int = 26099,
    force: bool = False,
) -> Dict[str, Any]:
    """Build stratified unlabeled V100 train-only pool (65,536 segments) for L_reuse & L_reg."""
    out_path = E26_CACHE_DIR / "v100_reuse_pool.pt"
    if (not force) and out_path.is_file():
        return torch.load(out_path, map_location="cpu", weights_only=False)

    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    train_idx = ctx["train_global_seg_idx"]
    ep_folds = ctx["ep_folds"]
    seg_ep_ids = ctx["seg_ep_ids"]

    sel_pos = np.sort(rng.choice(len(train_idx), size=min(pool_size, len(train_idx)), replace=False))
    pool_global = train_idx[sel_pos].astype(np.int64)
    pool_eps = seg_ep_ids[pool_global].astype(np.int64)
    assert np.all(ep_folds[pool_eps] == "train"), "Unlabeled reuse pool must be 100% train fold!"

    v0_t, dv_t, sv_t = gather_clip_state_change_targets(pool_global, ctx=ctx, device=device)
    zop_fp16 = g2_mem_b[pool_global, :, :OP_DIM].reshape(len(pool_global), Z_OP_DIM).clone()
    x512_fp16 = x512_all[pool_global].clone()

    payload = {
        "pool_size": int(len(pool_global)),
        "unique_train_episodes": int(len(np.unique(pool_eps))),
        "uses_actions": False,
        "uses_task_or_layout": False,
        "uses_val_or_test": False,
        "seg_global_idx": torch.from_numpy(pool_global),
        "seg_ep_ids": torch.from_numpy(pool_eps),
        "x512_fp16": x512_fp16,
        "zop_fp16": zop_fp16,
        "v0_fp16": v0_t,
        "dv_fp16": dv_t,
        "sv_fp32": sv_t,
    }
    atomic_torch_save(payload, out_path)
    print(
        f"[E26 Data] Built unlabeled V100 reuse pool ({len(pool_global):,} segs across "
        f"{payload['unique_train_episodes']:,} train eps) in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return payload


def prepare_all_e26_caches(
    device: torch.device = torch.device("cuda"),
    force: bool = False,
) -> Dict[str, Any]:
    E26_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ctx = load_shared_segment_context()
    g2_mem_b = torch.load(E23_CACHE_DIR / "e19_g2_mem_b_fp16.pt", map_location="cpu", weights_only=False)["mem_b"]
    reuse_bundle = load_e19_reuse_heads_and_predictor(G2_FULL_CKPT, device=device)
    fp = reuse_bundle["forward_pred"]

    pca_cache = build_v100_zop_pca_cache(ctx=ctx, g2_mem_b=g2_mem_b, device=device, force=force)
    s5_cache = build_s5_compatibility_cache(
        ctx=ctx,
        g2_mem_b=g2_mem_b,
        x512_all=pca_cache["x512_all_fp16"],
        fp=fp,
        device=device,
        force=force,
    )
    v100_pool = build_v100_unlabeled_reuse_pool(
        ctx=ctx,
        g2_mem_b=g2_mem_b,
        x512_all=pca_cache["x512_all_fp16"],
        device=device,
        force=force,
    )
    return {"pca": pca_cache, "s5": s5_cache, "v100_pool": v100_pool}


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prepare_all_e26_caches(device=dev, force=False)
