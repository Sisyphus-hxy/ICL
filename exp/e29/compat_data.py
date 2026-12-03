"""E29 Strictly Leak-Free S5 Compatibility Data & Structured Sampler.

Constructs multi-factor cross-scene behavioral compatibility pools STRICTLY from the 5%
action-labeled episode split `S5` (700 episodes: `cal_train` = 560 eps, `cal_val` = 140 eps).

Strict Zero-Leakage & No-Circularity Guarantees:
  1. NEVER reads actions or proprioception for any episode outside `S5` (enforced via
     `allowed_episode_ids=s5_eps` assertions).
  2. ZERO Task ID and ZERO Layout ID used in compatibility pair mining (even within S5!):
     cross-scene separation is determined purely from `ep_A != ep_B` and low initial scene
     visual similarity (`v0_agent_cos <= 0.82`).
  3. ZERO pretrained G2 / E19 encoder features or pretrained forward predictors used in
     mining! This guarantees strict 2x2 factorial isolation when training A, B, C, D from
     scratch.
  4. Mines structured candidate pools per S5 anchor covering:
       - Cross-Scene Compatible Positives: different episode, visually distinct scene
         (`v0_agent_cos <= 0.82`), similar motion structure (`D_act <= 0.48`, aligned motion
         direction), matching grasp/release phase AND 7-class physical contact state, and
         compatible interaction geometry (`|dz| <= 0.12`, `ori_cos >= 0.80`, `|dgw| <= 0.025`).
       - HN1 (Visually Similar, Different Behavior): high initial visual similarity
         (`v0_agent_cos >= 0.80` or `v0_both_cos >= 0.72`) with different action (`D_act >= 0.60`),
         different gripper phase, or opposite motion direction.
       - HN2 (Action Similar, Conflicting Phase/Contact or Geometry): similar raw action
         (`D_act <= 0.55`) BUT conflicting gripper phase, conflicting 7-class physical contact
         state, or conflicting interaction geometry (`|dz| > 0.10`, `ori_cos < 0.80`, `|dgw| > 0.025`).
       - Random / Medium cross-episode background candidates for smooth global ordering.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_torch_save, atomic_write_json
from e23 import E23_CACHE_DIR
from e23.action_reusability import (
    ActionReusabilityStats,
    extract_weighted_action_phi,
    fit_action_reusability_stats,
    load_allowed_segment_actions,
)
from e24_c.audit_and_diagnostics import classify_gripper_phase
from e25.phase_a_retrieval import load_shared_segment_context
from e26.data import classify_physical_contact_state, load_allowed_segment_proprio

from . import CAL_SPLIT_PATH, DEFAULT_DENSE_CACHE_DIR, E29_CACHE_DIR, EMBED_DIM, LOCAL_WINDOW_LEN


def _mine_s5_pools_no_g2(
    pack: Dict[str, torch.Tensor],
    *,
    device: torch.device,
    k_pos: int = 16,
    k_hn1: int = 16,
    k_hn2: int = 16,
    seed: int = 29042,
) -> Dict[str, torch.Tensor]:
    """Mine strictly leak-free Pos / HN1 / HN2 candidate indices purely from S5 actions, proprio & v0."""
    n = int(len(pack["seg_global_idx"]))
    phi = pack["phi"].to(device=device, dtype=torch.float32)
    gp = pack["grip_phase"].to(device=device)
    ct = pack["contact_state"].to(device=device)
    mag = pack["move_mag"].to(device=device)
    mdir = pack["move_dir"].to(device=device)
    ez = pack["ee_z"].to(device=device)
    ori = pack["ee_ori"].to(device=device)
    gw = pack["gw_mid"].to(device=device)
    vag = pack["v0_agent"].to(device=device, dtype=torch.float32)
    vwr = pack["v0_wrist"].to(device=device, dtype=torch.float32)
    vbo = pack["v0_both"].to(device=device, dtype=torch.float32)
    ep = pack["seg_ep_ids"].to(device=device)

    pos_idx = np.empty((n, k_pos), dtype=np.int32)
    hn1_idx = np.empty((n, k_hn1), dtype=np.int32)
    hn2_idx = np.empty((n, k_hn2), dtype=np.int32)
    has_strict_pos = np.zeros(n, dtype=bool)
    has_strict_hn1 = np.zeros(n, dtype=bool)
    has_strict_hn2 = np.zeros(n, dtype=bool)

    chunk = 256
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d_act = torch.cdist(phi[s:e], phi, p=2)  # (B, N)
        dir_c = mdir[s:e] @ mdir.T
        both_mov = (mag[s:e, None] > 0.08) & (mag[None, :] > 0.08)
        dir_pen = torch.where(both_mov, F.relu(0.30 - dir_c), torch.zeros_like(dir_c))

        dz = (ez[s:e, None] - ez[None, :]).abs()
        ori_c = ori[s:e] @ ori.T
        dgw = (gw[s:e, None] - gw[None, :]).abs()
        ag_c = vag[s:e] @ vag.T
        wr_c = vwr[s:e] @ vwr.T
        v0_c = vbo[s:e] @ vbo.T

        diff_ep = ep[s:e, None] != ep[None, :]
        # Purely visual cross-scene criterion: ZERO Task ID, ZERO Layout ID!
        x_scene = diff_ep & (ag_c <= 0.82)
        same_gp = gp[s:e, None] == gp[None, :]
        same_ct = ct[s:e, None] == ct[None, :]

        geo_cost = (
            (dz / 0.12).clamp_max(2.0)
            + (1.0 - ori_c).clamp(0.0, 2.0) * 2.5
            + (dgw / 0.03).clamp_max(2.0) * 0.7
            + (1.0 - wr_c).clamp(0.0, 2.0) * 0.6
        )
        phase_pen = (~same_gp).float() * 1.0 + (same_gp & (~same_ct)).float() * 0.45
        pre_cost = d_act + 0.50 * phase_pen + 0.25 * geo_cost + 0.35 * dir_pen

        # 1. Cross-scene compatible positives
        pos_mask = (
            x_scene
            & (d_act <= 0.48)
            & same_gp
            & same_ct
            & (dz <= 0.12)
            & (ori_c >= 0.80)
            & (dgw <= 0.025)
            & ((~both_mov) | (dir_c >= 0.25))
        )
        has_strict_pos[s:e] = pos_mask.any(dim=1).cpu().numpy()
        pos_score = -pre_cost + torch.where(pos_mask, 10.0, torch.where(x_scene & same_gp, 2.0, -5.0))
        pos_score.masked_fill_(~diff_ep, -1e6)
        pos_idx[s:e] = torch.topk(pos_score, k=k_pos, dim=1).indices.cpu().numpy()

        # 2. HN1: Visually similar scene, different behavior (diff op OR opposite direction)
        vis_sim = (ag_c >= 0.80) | (v0_c >= 0.72)
        diff_beh = (d_act >= 0.60) | (~same_gp) | (both_mov & (dir_c <= 0.0))
        hn1_mask = diff_ep & vis_sim & diff_beh
        has_strict_hn1[s:e] = hn1_mask.any(dim=1).cpu().numpy()
        hn1_score = v0_c + 0.5 * ag_c + 0.4 * d_act.clamp_max(2.0) + torch.where(hn1_mask, 5.0, -5.0)
        hn1_score.masked_fill_(~diff_ep, -1e6)
        hn1_idx[s:e] = torch.topk(hn1_score, k=k_hn1, dim=1).indices.cpu().numpy()

        # 3. HN2: Action-similar, BUT conflicting phase/contact OR conflicting interaction geometry
        geo_or_phase_conflict = (~same_gp) | (~same_ct) | (dz > 0.10) | (ori_c < 0.80) | (dgw > 0.025)
        hn2_mask = diff_ep & (d_act <= 0.55) & geo_or_phase_conflict
        has_strict_hn2[s:e] = hn2_mask.any(dim=1).cpu().numpy()
        hn2_score = (
            -d_act
            + 0.45 * phase_pen
            + 0.30 * geo_cost
            + 0.20 * v0_c
            + torch.where(hn2_mask, 5.0, -5.0)
        )
        hn2_score.masked_fill_(~diff_ep, -1e6)
        hn2_idx[s:e] = torch.topk(hn2_score, k=k_hn2, dim=1).indices.cpu().numpy()

    stats = {
        "frac_with_strict_pos": round(float(has_strict_pos.mean()), 4),
        "frac_with_strict_hn1": round(float(has_strict_hn1.mean()), 4),
        "frac_with_strict_hn2": round(float(has_strict_hn2.mean()), 4),
    }
    return {
        "pos_idx": torch.from_numpy(pos_idx),
        "hn1_idx": torch.from_numpy(hn1_idx),
        "hn2_idx": torch.from_numpy(hn2_idx),
        "stats": stats,
    }


def build_or_load_e29_s5_compat_cache(
    *,
    device: torch.device = torch.device("cuda"),
    force: bool = False,
) -> Dict[str, Any]:
    """Build and cache strictly S5-only compatibility pools (ZERO G2, ZERO U95, ZERO Task/Layout ID)."""
    E29_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = E29_CACHE_DIR / "e29_s5_compat_cache.pt"
    if (not force) and out_path.is_file():
        return torch.load(out_path, map_location="cpu", weights_only=False)

    t0 = time.monotonic()
    ctx = load_shared_segment_context()
    cal_split = json.loads(CAL_SPLIT_PATH.read_text())
    s5_eps = sorted(int(e) for e in cal_split["s5_episode_indices"])
    cal_train_eps = sorted(int(e) for e in cal_split["cal_train_episode_indices"])
    cal_val_eps = sorted(int(e) for e in cal_split["cal_val_episode_indices"])

    # Hard anti-leakage checks
    ep_folds = ctx["ep_folds"]
    assert len(s5_eps) == 700, f"Expected 700 S5 episodes, got {len(s5_eps)}"
    assert all(ep_folds[e] == "train" for e in s5_eps), "S5 must be strictly inside train fold!"
    assert len(set(cal_train_eps) & set(cal_val_eps)) == 0
    assert set(cal_train_eps) | set(cal_val_eps) == set(s5_eps)

    tr_act = load_allowed_segment_actions(cal_train_eps, allowed_episode_ids=s5_eps)
    va_act = load_allowed_segment_actions(cal_val_eps, allowed_episode_ids=s5_eps)
    all_act = load_allowed_segment_actions(s5_eps, allowed_episode_ids=s5_eps)

    # Fit action normalization scales strictly on S5_cal_train (zero leakage to cal_val or Val!)
    stats: ActionReusabilityStats = fit_action_reusability_stats(tr_act)

    seg_v0_all = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)["seg_v0"]
    anchor_steps = ctx["anchor_steps"]

    def _pack(act_dict: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        seg_g = act_dict["seg_global_idx"].astype(np.int64)
        seg_e = act_dict["seg_ep_ids"].astype(np.int64)
        seg_fr = anchor_steps[seg_g].astype(np.int64)
        a7 = act_dict["actions_7d"].float()
        phi = extract_weighted_action_phi(a7, stats).float()
        gp = classify_gripper_phase(a7[:, :, 6].numpy())
        prop = load_allowed_segment_proprio(seg_g, seg_e, allowed_episode_ids=s5_eps, ctx=ctx)
        ct = classify_physical_contact_state(gp, prop["gw_start"], prop["gw_mid"], prop["gw_end"])

        net_dp = a7[:, :, :3].sum(dim=1)
        move_mag = net_dp.norm(dim=-1)
        move_dir = F.normalize(net_dp, dim=-1, eps=1e-6)

        v0_raw = seg_v0_all[seg_g].float()  # (N, 2, 768)
        v0_agent = F.normalize(v0_raw[:, 0, :], dim=-1)
        v0_wrist = F.normalize(v0_raw[:, 1, :], dim=-1)
        v0_both = F.normalize(v0_raw.reshape(len(seg_g), -1), dim=-1)

        return {
            "seg_global_idx": torch.from_numpy(seg_g),
            "seg_ep_ids": torch.from_numpy(seg_e),
            "seg_frames": torch.from_numpy(seg_fr),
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
        }

    tr_pack = _pack(tr_act)
    va_pack = _pack(va_act)
    all_pack = _pack(all_act)

    tr_pools = _mine_s5_pools_no_g2(tr_pack, device=device, seed=29042)
    all_pools = _mine_s5_pools_no_g2(all_pack, device=device, seed=29043)

    payload = {
        "action_stats": stats.to_dict(),
        "s5_episode_indices": s5_eps,
        "cal_train_episode_indices": cal_train_eps,
        "cal_val_episode_indices": cal_val_eps,
        "uses_u95_actions": False,
        "uses_task_id": False,
        "uses_layout_id": False,
        "uses_pretrained_g2": False,
        "cal_train": tr_pack,
        "cal_val": va_pack,
        "s5_all": all_pack,
        "cal_train_pools": tr_pools,
        "s5_all_pools": all_pools,
    }
    atomic_torch_save(payload, out_path)
    atomic_write_json(
        {
            "num_cal_train_segs": int(len(tr_pack["seg_global_idx"])),
            "num_cal_val_segs": int(len(va_pack["seg_global_idx"])),
            "num_s5_all_segs": int(len(all_pack["seg_global_idx"])),
            "cal_train_pool_stats": tr_pools["stats"],
            "s5_all_pool_stats": all_pools["stats"],
            "uses_u95_actions": False,
            "uses_task_id": False,
            "uses_layout_id": False,
            "uses_pretrained_g2": False,
        },
        E29_CACHE_DIR / "e29_s5_compat_stats.json",
    )
    print(
        f"[E29 CompatData] Built leak-free S5 cache in {time.monotonic()-t0:.1f}s | "
        f"cal_train={len(tr_pack['seg_global_idx']):,} ({tr_pools['stats']}) | "
        f"s5_all={len(all_pack['seg_global_idx']):,} ({all_pools['stats']})",
        flush=True,
    )
    return payload


class S5StructuredCompatSampler:
    """Fast GPU-resident structured S5 compatibility batch sampler (ZERO U95 leakage).

    At each step, draws `n_anchors` random S5 anchors and for each anchor draws:
      - 1 cross-scene compatible positive from `pos_idx`
      - 1 HN1 (visually similar, different behavior) from `hn1_idx`
      - 1 HN2 (action similar, phase/contact/geometry conflict) from `hn2_idx`
    Total batch size = `4 * n_anchors` (default `32 * 4 = 128` clips).
    Returns both the raw dual-camera RGB clips (gathered from the bank's dense CLIP cache)
    AND the exact S5 behavioral attributes needed to compute all `B x B` pairwise relations!
    """

    def __init__(
        self,
        compat_cache: Dict[str, Any],
        *,
        split: str = "cal_train",  # "cal_train" (560 eps) or "s5_all" (700 eps)
        device: torch.device = torch.device("cuda"),
        seed: int = 42,
    ):
        if split not in ("cal_train", "s5_all"):
            raise ValueError(f"split must be 'cal_train' or 's5_all', got {split!r}")
        self.split = split
        self.device = device
        self.rng = np.random.default_rng(int(seed) + 29100)

        pack = compat_cache[split]
        pools = compat_cache[f"{split}_pools"]
        allowed_eps = set(int(e) for e in compat_cache["s5_episode_indices"])
        if split == "cal_train":
            allowed_eps = set(int(e) for e in compat_cache["cal_train_episode_indices"])

        ep_np = pack["seg_ep_ids"].numpy()
        bad = [int(e) for e in np.unique(ep_np).tolist() if int(e) not in allowed_eps]
        if bad:
            raise PermissionError(f"ANTI-LEAKAGE VIOLATION in S5StructuredCompatSampler: {bad[:5]}")

        self.n_segs = int(len(ep_np))
        self.seg_ep_np = ep_np.astype(np.int64)
        self.seg_fr_np = pack["seg_frames"].numpy().astype(np.int64)
        self.pos_idx_np = pools["pos_idx"].numpy().astype(np.int64)
        self.hn1_idx_np = pools["hn1_idx"].numpy().astype(np.int64)
        self.hn2_idx_np = pools["hn2_idx"].numpy().astype(np.int64)

        # Keep lightweight S5 attributes on GPU (~5 MB total!)
        self.ep_gpu = pack["seg_ep_ids"].to(device=device, dtype=torch.long)
        self.phi_gpu = pack["phi"].to(device=device, dtype=torch.float32)
        self.gp_gpu = pack["grip_phase"].to(device=device, dtype=torch.long)
        self.ct_gpu = pack["contact_state"].to(device=device, dtype=torch.long)
        self.mag_gpu = pack["move_mag"].to(device=device, dtype=torch.float32)
        self.dir_gpu = pack["move_dir"].to(device=device, dtype=torch.float32)
        self.ez_gpu = pack["ee_z"].to(device=device, dtype=torch.float32)
        self.ori_gpu = pack["ee_ori"].to(device=device, dtype=torch.float32)
        self.gw_gpu = pack["gw_mid"].to(device=device, dtype=torch.float32)
        self.vag_gpu = pack["v0_agent"].to(device=device, dtype=torch.float32)
        self.vwr_gpu = pack["v0_wrist"].to(device=device, dtype=torch.float32)
        self.vbo_gpu = pack["v0_both"].to(device=device, dtype=torch.float32)

    def sample_batch(
        self,
        bank: Any,
        *,
        n_anchors: int = 32,
    ) -> Dict[str, torch.Tensor]:
        """Sample `(4 * n_anchors)` S5 clips + exact GPU attribute tensors for B x B ranking."""
        anc = self.rng.integers(0, self.n_segs, size=n_anchors)
        kp = self.pos_idx_np.shape[1]
        k1 = self.hn1_idx_np.shape[1]
        k2 = self.hn2_idx_np.shape[1]

        pos = self.pos_idx_np[anc, self.rng.integers(0, kp, size=n_anchors)]
        hn1 = self.hn1_idx_np[anc, self.rng.integers(0, k1, size=n_anchors)]
        hn2 = self.hn2_idx_np[anc, self.rng.integers(0, k2, size=n_anchors)]

        idx_np = np.concatenate([anc, pos, hn1, hn2], axis=0)  # (4 * n_anchors,)
        ep_np = self.seg_ep_np[idx_np]
        fr_np = self.seg_fr_np[idx_np]

        rich = bank.gather_rich_batch(ep_np, fr_np, include_actions=False)
        idx_t = torch.from_numpy(idx_np).to(device=self.device, dtype=torch.long)

        return {
            "clip_rgb": rich["clip_rgb"],
            "clip_pad_mask": rich["clip_pad_mask"],
            "ep_ids": self.ep_gpu[idx_t],
            "phi": self.phi_gpu[idx_t],
            "grip_phase": self.gp_gpu[idx_t],
            "contact_state": self.ct_gpu[idx_t],
            "move_mag": self.mag_gpu[idx_t],
            "move_dir": self.dir_gpu[idx_t],
            "ee_z": self.ez_gpu[idx_t],
            "ee_ori": self.ori_gpu[idx_t],
            "gw_mid": self.gw_gpu[idx_t],
            "v0_agent": self.vag_gpu[idx_t],
            "v0_wrist": self.vwr_gpu[idx_t],
            "v0_both": self.vbo_gpu[idx_t],
            "n_anchors": int(n_anchors),
        }


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    build_or_load_e29_s5_compat_cache(device=dev, force=False)
