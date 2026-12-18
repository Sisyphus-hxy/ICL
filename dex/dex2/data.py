#!/usr/bin/env python3
"""Meta-Training Dataset & Demo-Query Pair Sampler for DEX2-1.

STRICT ZERO-LEAKAGE & CAUSAL POLICY GUARANTEE:
  - Query inputs contain ONLY:
      (1) current 3-view visual observation `o_t` (`cls_t`, `spatial_t` @ 10 Hz)
      (2) current measured 52D robot proprioceptive state `p_t`
  - Query NEVER receives future frames, future states, GT actions, or task IDs!
  - Task labels (`source_task`) are used ONLY inside the sampler to pair a
    Demo episode with a DISTINCT Query episode of the same behavior (preferring
    different scene / collection session), and are NEVER passed to the model.
  - Supports Demo Swap evaluation (`correct`, `wrong`, `random`, `none`).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from . import (
    ACTION_HORIZON,
    CACHE_DIR,
    DEMO_MAX_WINDOWS,
    DEX1_AUDIT_DIR,
    DEX1_VISUAL_CACHE_DIR,
    STRIDE_10HZ,
)


class DEX2DataBank:
    """Unified RAM/GPU-backed bank for 10 Hz visual obs, 30 Hz kinematics, and Demo latents."""

    def __init__(
        self,
        *,
        encoder_name: str = "xattn_preserve_res",
        splits_to_load: Tuple[str, ...] = ("train", "val"),
        visual_cache_dir: Path = DEX1_VISUAL_CACHE_DIR,
        kin_cache_dir: Path = CACHE_DIR / "kinematics_30hz",
        demo_cache_root: Path = CACHE_DIR / "demo_latents",
        device: torch.device = torch.device("cpu"),
        gpu_resident_visual: bool = False,
        action_horizon: int = ACTION_HORIZON,
    ):
        self.encoder_name = str(encoder_name)
        self.device = device
        self.action_horizon = int(action_horizon)
        self.is_no_demo = (self.encoder_name == "no_demo")

        self.episodes: List[Dict[str, Any]] = json.loads(
            (DEX1_AUDIT_DIR / "dex1_episodes.json").read_text()
        )
        self.n_eps = len(self.episodes)
        self.norm_stats = json.loads((kin_cache_dir / "train_norm_stats_30hz.json").read_text())

        # Index episodes by split and by (split, source_task)
        self.split_ep_ids: Dict[str, List[int]] = defaultdict(list)
        self.split_task_eps: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
        for ep in self.episodes:
            eid = int(ep["dex1_ep_id"])
            sp = ep["dex1_split"]
            self.split_ep_ids[sp].append(eid)
            self.split_task_eps[sp][ep["source_task"]].append(eid)

        # Compact load ONLY requested splits' 10 Hz visual features (saves VRAM/RAM!)
        split_id_map = {"train": 0, "val": 1, "test_id": 2, "test_unseen": 3}
        req_ids = [split_id_map[s] for s in splits_to_load]
        ep_splits_full = np.load(visual_cache_dir / "ep_splits.npy")
        keep_mask = np.isin(ep_splits_full, np.asarray(req_ids, dtype=ep_splits_full.dtype))
        kept_global = np.flatnonzero(keep_mask)

        ep_off_10_full = np.load(visual_cache_dir / "ep_offsets.npy")
        ep_len_10_full = np.load(visual_cache_dir / "ep_lengths.npy")
        cls_mm = np.load(visual_cache_dir / "cls_feats.npy", mmap_mode="r")
        sp_mm = np.load(visual_cache_dir / "spatial_feats.npy", mmap_mode="r")

        kept_len_10 = ep_len_10_full[kept_global].astype(np.int64)
        kept_off_10 = np.zeros(len(kept_global) + 1, dtype=np.int64)
        kept_off_10[1:] = np.cumsum(kept_len_10)
        tot_10 = int(kept_off_10[-1])

        cls_buf = np.empty((tot_10, 3, 768), dtype=np.float16)
        sp_buf = np.empty((tot_10, 3, 16, 768), dtype=np.float16)
        for loc_i, g_ep in enumerate(kept_global):
            gs, ge = int(ep_off_10_full[g_ep]), int(ep_off_10_full[g_ep + 1])
            ls, le = int(kept_off_10[loc_i]), int(kept_off_10[loc_i + 1])
            cls_buf[ls:le] = cls_mm[gs:ge]
            sp_buf[ls:le] = sp_mm[gs:ge]

        self.global_to_local_ep = np.full(self.n_eps, -1, dtype=np.int64)
        self.global_to_local_ep[kept_global] = np.arange(len(kept_global), dtype=np.int64)
        self.vis_storage_dev = device if (gpu_resident_visual and device.type == "cuda") else torch.device("cpu")
        self.cls_feats = torch.from_numpy(cls_buf).to(self.vis_storage_dev)
        self.spatial_feats = torch.from_numpy(sp_buf).to(self.vis_storage_dev)
        self.vis_offsets_local = kept_off_10
        self.vis_lengths_full = ep_len_10_full

        # Load 30 Hz kinematics (compact ~540 MB total, keep in CPU RAM or GPU)
        self.states_30 = torch.from_numpy(np.load(kin_cache_dir / "states_30hz.npy"))
        self.actions_30 = torch.from_numpy(np.load(kin_cache_dir / "actions_30hz.npy"))
        self.off_30 = np.load(kin_cache_dir / "ep_offsets_30hz.npy")
        self.len_30 = np.load(kin_cache_dir / "ep_lengths_30hz.npy")

        self.demo_cache_root = Path(demo_cache_root)
        # Load frozen Demo latents (compact < 200 MB -> keep on GPU if cuda!)
        self.demo_latents = None
        self.demo_win_off = None
        self.demo_win_cnt = None
        self.demo_rms = 1.0
        self.switch_encoder(self.encoder_name)

    def switch_encoder(self, encoder_name: str) -> None:
        """Hot-swap the pre-extracted frozen Demo latent cache without reloading visual obs."""
        self.encoder_name = str(encoder_name)
        self.is_no_demo = (self.encoder_name == "no_demo")
        if self.is_no_demo:
            self.demo_latents = None
            self.demo_padded = None
            self.demo_win_off = None
            self.demo_win_cnt = None
            self.demo_rms = 1.0
            return
        ddir = self.demo_cache_root / self.encoder_name
        raw_lat = torch.from_numpy(np.load(ddir / "demo_latents.npy"))
        self.demo_win_off = np.load(ddir / "ep_win_offsets.npy")
        self.demo_win_cnt = np.load(ddir / "ep_win_counts.npy")
        self.demo_rms = float(raw_lat.float().square().mean().sqrt().item())
        max_c = int(self.demo_win_cnt.max())
        padded = torch.zeros((self.n_eps, max_c, 4, 512), dtype=torch.float16)
        for eid in range(self.n_eps):
            c_i = int(self.demo_win_cnt[eid])
            s_i = int(self.demo_win_off[eid])
            padded[eid, :c_i] = raw_lat[s_i : s_i + c_i]
        self.demo_padded = padded.to(self.device)
        self.demo_win_cnt_t = torch.from_numpy(self.demo_win_cnt.astype(np.int64)).to(self.device)
        self.demo_latents = None

    def gather_demo_batch(
        self,
        demo_ep_ids: np.ndarray,
        *,
        mode: str = "real",
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather padded Demo latent sequences `(B, M_max, 4, 512)` and `pad_mask` `(B, M_max)`."""
        B = len(demo_ep_ids)
        if self.is_no_demo or mode == "none":
            z = torch.zeros((B, 1, 4, 512), device=self.device, dtype=torch.float32)
            pad = torch.ones((B, 1), device=self.device, dtype=torch.bool)
            return z, pad

        assert self.demo_padded is not None and self.demo_win_cnt is not None
        ep_t = torch.as_tensor(demo_ep_ids, dtype=torch.long, device=self.device)
        cnts_t = self.demo_win_cnt_t[ep_t]
        max_m = int(max(1, cnts_t.max().item()))
        m_arange = torch.arange(max_m, device=self.device, dtype=torch.long)[None, :]
        pad_out = m_arange >= cnts_t[:, None]

        if mode == "random":
            if rng is None:
                rng = np.random.default_rng(0)
            z_out = torch.from_numpy(
                rng.normal(0.0, self.demo_rms, size=(B, max_m, 4, 512)).astype(np.float32)
            ).to(self.device)
            z_out = z_out.masked_fill(pad_out[:, :, None, None], 0.0)
            return z_out, pad_out

        z_out = self.demo_padded[ep_t, :max_m].float()
        return z_out, pad_out

    def gather_batch(
        self,
        query_ep_ids: np.ndarray,
        query_frames_10hz: np.ndarray,
        demo_ep_ids: np.ndarray,
        *,
        demo_mode: str = "real",
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        """Gather a batch of `(o_t, p_t, z_D, a_{t:t+H})` strictly with ZERO future observation leakage."""
        B = len(query_ep_ids)
        loc_eps = self.global_to_local_ep[query_ep_ids]
        assert np.all(loc_eps >= 0), "Attempted to gather an episode from an unloaded split!"

        # 1. Current 3-view visual observation o_t @ 10 Hz (NO future frames!)
        vis_idx = torch.as_tensor(
            self.vis_offsets_local[loc_eps] + query_frames_10hz,
            dtype=torch.long,
            device=self.vis_storage_dev,
        )
        obs_cls = self.cls_feats[vis_idx].to(device=self.device, dtype=torch.float32, non_blocking=True)
        obs_sp = self.spatial_feats[vis_idx].to(device=self.device, dtype=torch.float32, non_blocking=True)

        # 2. Current 30 Hz proprioceptive state p_t and target 30 Hz action chunk a_{t:t+H}
        t30 = query_frames_10hz.astype(np.int64) * STRIDE_10HZ
        ep_len30 = self.len_30[query_ep_ids].astype(np.int64)
        ep_off30 = self.off_30[query_ep_ids].astype(np.int64)
        t30 = np.minimum(t30, ep_len30 - 1)

        s_idx = torch.from_numpy(ep_off30 + t30)
        state52 = self.states_30[s_idx].to(device=self.device, dtype=torch.float32, non_blocking=True)

        h_off = np.arange(self.action_horizon, dtype=np.int64)[None, :]
        raw_t = t30[:, None] + h_off
        clamped_t = np.minimum(raw_t, (ep_len30 - 1)[:, None])
        act_idx = torch.from_numpy(ep_off30[:, None] + clamped_t)
        actions52 = self.actions_30[act_idx].to(device=self.device, dtype=torch.float32, non_blocking=True)

        # 3. Demo Dual-Rank temporal latent z_D (from a DIFFERENT episode)
        demo_z, demo_pad = self.gather_demo_batch(demo_ep_ids, mode=demo_mode, rng=rng)

        return {
            "obs_cls": obs_cls,         # (B, 3, 768)
            "obs_spatial": obs_sp,      # (B, 3, 16, 768)
            "state52": state52,         # (B, 52)
            "actions52": actions52,     # (B, H, 52)
            "demo_z": demo_z,           # (B, M, 4, 512)
            "demo_pad": demo_pad,       # (B, M) bool, True = padded
        }


class MetaEpisodePairSampler:
    """Dynamically constructs `(Demo, Query)` pairs from distinct episodes of the same behavior.

    Task labels are used ONLY here to pair Demo and Query episodes; NEVER passed to the model.
    Prefers pairing Demo and Query from different `scene_id` / `collection_session_id` so the
    policy learns transferable behavior rather than matching scene textures or fixed trajectories.
    """

    def __init__(
        self,
        bank: DEX2DataBank,
        *,
        split: str = "train",
        task_filter: Optional[Sequence[str]] = None,
        seed: int = 42,
    ):
        self.bank = bank
        self.split = str(split)
        self.seed = int(seed)

        task_dict = bank.split_task_eps[self.split]
        if task_filter is not None:
            allowed = set(task_filter)
            tasks = sorted(t for t in task_dict if t in allowed)
        else:
            tasks = sorted(task_dict.keys())
        assert len(tasks) > 0, f"No tasks found for split={split}, filter={task_filter}"
        self.tasks = tasks

        self.task_query_eps: List[np.ndarray] = []
        self.task_demo_candidates: Dict[int, np.ndarray] = {}
        self.task_weights: List[int] = []

        for t in tasks:
            eps = task_dict[t]
            assert len(eps) >= 2, f"Task {t} in {split} has < 2 episodes, cannot pair Demo != Query!"
            self.task_query_eps.append(np.asarray(eps, dtype=np.int64))
            self.task_weights.append(len(eps))
            for q_eid in eps:
                q_meta = bank.episodes[q_eid]
                # Prefer different scene AND different collection session; fallback to any other episode
                diff_both = [
                    d for d in eps
                    if d != q_eid
                    and bank.episodes[d]["scene_id"] != q_meta["scene_id"]
                    and bank.episodes[d]["collection_session_id"] != q_meta["collection_session_id"]
                ]
                if not diff_both:
                    diff_both = [d for d in eps if d != q_eid]
                self.task_demo_candidates[q_eid] = np.asarray(diff_both, dtype=np.int64)

        w = np.asarray(self.task_weights, dtype=np.float64)
        self.task_probs = w / w.sum()
        self.total_query_frames = sum(
            int(bank.vis_lengths_full[eid]) for eps in self.task_query_eps for eid in eps
        )

    def iter_batches(self, epoch: int, batch_size: int) -> Iterator[Dict[str, torch.Tensor]]:
        rng = np.random.default_rng([self.seed, int(epoch), 20261203])
        steps = max(1, math.ceil(self.total_query_frames / batch_size))
        n_tasks = len(self.tasks)

        for _ in range(steps):
            # Task-balanced / episode-proportional sampling
            t_idx = rng.choice(n_tasks, size=batch_size, p=self.task_probs)
            q_eps = np.empty(batch_size, dtype=np.int64)
            q_frs = np.empty(batch_size, dtype=np.int64)
            d_eps = np.empty(batch_size, dtype=np.int64)

            for i in range(batch_size):
                cand_q = self.task_query_eps[int(t_idx[i])]
                q_eid = int(cand_q[int(rng.integers(len(cand_q)))])
                L10 = int(self.bank.vis_lengths_full[q_eid])
                fr = int(rng.integers(max(1, L10 - 1)))
                cand_d = self.task_demo_candidates[q_eid]
                d_eid = int(cand_d[int(rng.integers(len(cand_d)))])
                q_eps[i] = q_eid
                q_frs[i] = fr
                d_eps[i] = d_eid

            yield self.bank.gather_batch(q_eps, q_frs, d_eps, demo_mode="real", rng=rng)
