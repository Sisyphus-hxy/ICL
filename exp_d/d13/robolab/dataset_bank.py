#!/usr/bin/env python3
"""GPU-Resident Frozen-Chunk Bank for D13-RoboLab Downstream Policy Training & Validation.

Mirrors `exp_d/d2/downstream_bank.py` (`D2FrozenChunkS5Bank`) with exact 15 Hz DROID timing:
  - Query observation `obs_4x4`: 2 history frames `[prev_5hz, cur_5hz]` (`dt=0.20s`, stride=3)
    of shape `(B, 2, 2, 16, 768)`.
  - Query proprio `proprio_8d`: `[arm_joint_pos(t) (7 rad), gripper_pos(t) (0..1)]` of shape `(B, 8)`.
  - Target action chunk `actions_8d`: `H_pred = 16` steps @ 15 Hz (`1.07s`), where:
      `actions_8d[:, k, :7] = action_joint_tgt[t+k, :7] - state_joint[t, :7]` (delta joint rad)
      `actions_8d[:, k, 7]  = action_joint_tgt[t+k, 7]` (binary gripper cmd 0/1)
  - Demo conditioning `precomputed_demo_768`: `(B, M, 32, 768)` from the frozen Behavior Encoder
    cache (`cross` = different episode of SAME task, `self` = same episode, `wrong_demo` = episode
    of the paired opposite task in the SAME scene when available, else another task!).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

from exp_d.d2 import DINO_DIM, NUM_CAMERAS, NUM_PATCHES_4X4, NUM_SPATIAL_TOKENS
from exp_d.d13.robolab import (
    DEFAULT_SEED,
    ROBOLAB_ACTION_DIM,
    ROBOLAB_ACTION_HORIZON,
    ROBOLAB_PROPRIO_DIM,
    ROBOLAB_STRIDE_5HZ,
)
from exp_d.d13.robolab.policy import LinearNormalizerND


class RoboLabFrozenChunkBank:
    """GPU-resident training/validation bank for frozen `(M, 32, 768)` RoboLab demos."""

    def __init__(
        self,
        *,
        p4x4_bank_path: Path,
        chunk_cache_path: Path,
        device: torch.device,
        seed: int = DEFAULT_SEED,
        self_ratio: float = 0.25,
        action_horizon: int = ROBOLAB_ACTION_HORIZON,
    ):
        t0 = time.monotonic()
        self.device = torch.device(device)
        self.seed = int(seed)
        self.self_ratio = float(self_ratio)
        self.action_horizon = int(action_horizon)

        p_pl = torch.load(Path(p4x4_bank_path), map_location="cpu", weights_only=False)
        c_pl = torch.load(Path(chunk_cache_path), map_location="cpu", weights_only=False)

        self.manifest: Dict[str, Any] = p_pl["manifest"]
        self.episodes: List[Dict[str, Any]] = self.manifest["episodes"]
        self.ep_by_id: Dict[int, Dict[str, Any]] = {int(r["ep_id"]): r for r in self.episodes}
        self.tasks: List[str] = list(self.manifest["tasks"])
        self.num_eps = len(self.episodes)

        # Keep full compact bank on GPU (for ~720 eps: ~250MB patches + ~150MB chunks = ~400MB VRAM!)
        self.patches_s3 = p_pl["patches_s3"].to(self.device, dtype=torch.float16, non_blocking=True)
        self.states_15hz = p_pl["states_15hz"].to(self.device, dtype=torch.float32, non_blocking=True)
        self.actions_tgt_15hz = p_pl["actions_tgt_15hz"].to(self.device, dtype=torch.float32, non_blocking=True)
        self.chunk_latents = c_pl["chunk_latents"].to(self.device, dtype=torch.float16, non_blocking=True)

        self.s3_offsets = torch.zeros(self.num_eps, dtype=torch.long, device=self.device)
        self.s3_lengths = torch.zeros(self.num_eps, dtype=torch.long, device=self.device)
        self.raw_offsets = torch.zeros(self.num_eps, dtype=torch.long, device=self.device)
        self.raw_lengths = torch.zeros(self.num_eps, dtype=torch.long, device=self.device)
        self.chunk_offsets = torch.zeros(self.num_eps, dtype=torch.long, device=self.device)
        self.chunk_lengths = torch.zeros(self.num_eps, dtype=torch.long, device=self.device)

        for eid in range(self.num_eps):
            so, sl = p_pl["ep_s3_spans"][eid]
            ro, rl = p_pl["ep_raw_spans"][eid]
            co, cl = c_pl["ep_chunk_spans"][eid]
            self.s3_offsets[eid] = int(so)
            self.s3_lengths[eid] = int(sl)
            self.raw_offsets[eid] = int(ro)
            self.raw_lengths[eid] = int(rl)
            self.chunk_offsets[eid] = int(co)
            self.chunk_lengths[eid] = int(cl)

        # Organize episode pools strictly by split
        self.train_eps_by_task: Dict[str, List[int]] = {t: [] for t in self.tasks}
        self.val_eps_by_task: Dict[str, List[int]] = {t: [] for t in self.tasks}
        self.test_eps_by_task: Dict[str, List[int]] = {t: [] for t in self.tasks}
        for r in self.episodes:
            eid, tn, sp = int(r["ep_id"]), str(r["task"]), str(r["split"])
            if sp == "train":
                self.train_eps_by_task[tn].append(eid)
            elif sp == "val":
                self.val_eps_by_task[tn].append(eid)
            else:
                self.test_eps_by_task[tn].append(eid)

        # Build query start indices (every 5Hz stride-3 anchor k = 0, 3, 6, ... up to T-1)
        tr_eps, tr_ts = [], []
        va_eps, va_ts = [], []
        for r in self.episodes:
            eid = int(r["ep_id"])
            T = int(r["length"])
            sp = str(r["split"])
            # Sample every 15Hz frame (dense training!) or stride-2; dense 15Hz gives 3x more action windows
            # while snapping visual obs_4x4 to nearest 5Hz frame `t // 3` and prev `max(0, t // 3 - 1)`!
            if sp == "train":
                for t in range(0, T, 1):
                    tr_eps.append(eid)
                    tr_ts.append(t)
            elif sp == "val":
                for t in range(0, T, ROBOLAB_STRIDE_5HZ):
                    va_eps.append(eid)
                    va_ts.append(t)

        self.train_q_eps = np.asarray(tr_eps, dtype=np.int64)
        self.train_q_ts = np.asarray(tr_ts, dtype=np.int64)
        self.val_q_eps = np.asarray(va_eps, dtype=np.int64)
        self.val_q_ts = np.asarray(va_ts, dtype=np.int64)

        # Deterministic validation pairing (strictly val-only cross & hard same-scene CF wrong demos!)
        vrng = np.random.default_rng(12345)
        n_val = len(self.val_q_eps)
        self.val_cross_demos = np.zeros(n_val, dtype=np.int64)
        self.val_wrong_demos = np.zeros(n_val, dtype=np.int64)
        for i in range(n_val):
            qe = int(self.val_q_eps[i])
            tn = str(self.ep_by_id[qe]["task"])
            same_pool = [e for e in self.val_eps_by_task[tn] if e != qe] or self.val_eps_by_task[tn]
            self.val_cross_demos[i] = int(same_pool[vrng.integers(0, len(same_pool))])
            cfp = self.ep_by_id[qe].get("cf_partner")
            if cfp and len(self.val_eps_by_task.get(cfp, [])) > 0:
                w_pool = self.val_eps_by_task[cfp]
            else:
                other_ts = [ot for ot in self.tasks if ot != tn and len(self.val_eps_by_task[ot]) > 0]
                ot = other_ts[vrng.integers(0, len(other_ts))]
                w_pool = self.val_eps_by_task[ot]
            self.val_wrong_demos[i] = int(w_pool[vrng.integers(0, len(w_pool))])
        self._val_order = vrng.permutation(n_val)

        # Fit 8D delta action normalizer & 8D proprio normalizer STRICTLY on train split!
        self.action_normalizer, self.proprio_normalizer = self._fit_train_normalizers(p_pl)
        vram_mb = (
            self.patches_s3.nbytes + self.states_15hz.nbytes + self.actions_tgt_15hz.nbytes + self.chunk_latents.nbytes
        ) / 1e6
        print(
            f"[RoboLabBank] Ready in {time.monotonic()-t0:.1f}s | tasks={len(self.tasks)} | "
            f"train_starts={len(self.train_q_eps):,} val_starts={len(self.val_q_eps):,} | VRAM={vram_mb:.1f} MB",
            flush=True,
        )

    def _fit_train_normalizers(self, p_pl: Dict[str, Any]) -> Tuple[LinearNormalizerND, LinearNormalizerND]:
        st_cpu = p_pl["states_15hz"].numpy()
        at_cpu = p_pl["actions_tgt_15hz"].numpy()
        deltas_all: List[np.ndarray] = []
        props_all: List[np.ndarray] = []
        H = self.action_horizon
        for r in self.episodes:
            if r["split"] != "train":
                continue
            ro, rl = p_pl["ep_raw_spans"][int(r["ep_id"])]
            st_ep = st_cpu[ro : ro + rl]       # (T, 8)
            at_ep = at_cpu[ro : ro + rl]       # (T, 8)
            props_all.append(st_ep)
            # Sample stride-3 anchors to fit action delta stats fast & cleanly
            for t in range(0, rl, 3):
                idx = np.minimum(t + np.arange(H), rl - 1)
                a = at_ep[idx].copy()          # (H, 8)
                a[:, :7] = a[:, :7] - st_ep[t, :7][None, :]
                deltas_all.append(a)
        a_norm = LinearNormalizerND.fit_minmax(
            np.concatenate(deltas_all, axis=0), fixed_unit_cols=(7,), clip_q=(0.1, 99.9)
        )
        p_norm = LinearNormalizerND.fit_minmax(
            np.concatenate(props_all, axis=0), fixed_unit_cols=(7,), clip_q=(0.1, 99.9)
        )
        return a_norm, p_norm

    def _gather_batch(
        self,
        q_eps: np.ndarray,
        q_ts: np.ndarray,
        d_eps: np.ndarray,
    ) -> Dict[str, torch.Tensor]:
        dev = self.device
        B = len(q_eps)
        qe_t = torch.from_numpy(q_eps).to(dev, dtype=torch.long)
        qt_t = torch.from_numpy(q_ts).to(dev, dtype=torch.long)
        de_t = torch.from_numpy(d_eps).to(dev, dtype=torch.long)

        # 1. Query obs_4x4: [prev_5hz, cur_5hz] -> (B, 2, 2, 16, 768)
        s3_off = self.s3_offsets[qe_t]
        s3_len = self.s3_lengths[qe_t]
        cur_s3 = (qt_t // ROBOLAB_STRIDE_5HZ).clamp_max(s3_len - 1)
        prev_s3 = (cur_s3 - 1).clamp_min(0)
        obs_prev = self.patches_s3[s3_off + prev_s3]
        obs_cur = self.patches_s3[s3_off + cur_s3]
        obs_4x4 = torch.stack([obs_prev, obs_cur], dim=1).float()  # (B, 2, 2, 16, 768)

        # 2. Query proprio_8d & target delta actions_8d (B, H, 8)
        r_off = self.raw_offsets[qe_t]
        r_len = self.raw_lengths[qe_t]
        q_cur_idx = r_off + qt_t.clamp_max(r_len - 1)
        proprio_8d = self.states_15hz[q_cur_idx]  # (B, 8)

        h_steps = torch.arange(self.action_horizon, device=dev, dtype=torch.long)[None, :]
        act_local = (qt_t[:, None] + h_steps).clamp_max(r_len[:, None] - 1)
        act_abs = self.actions_tgt_15hz[r_off[:, None] + act_local]  # (B, H, 8)
        actions_8d = act_abs.clone()
        actions_8d[:, :, :7] = act_abs[:, :, :7] - proprio_8d[:, None, :7]

        # 3. Demo frozen chunk latents (B, M_max, 32, 768) + chunk_pad_mask (B, M_max)
        c_off = self.chunk_offsets[de_t]
        c_len = self.chunk_lengths[de_t]
        M_max = int(c_len.max().item())
        m_arange = torch.arange(M_max, device=dev, dtype=torch.long)[None, :]
        pad_mask = m_arange >= c_len[:, None]
        safe_m = m_arange.clamp_max(c_len[:, None] - 1)
        demo_768 = self.chunk_latents[c_off[:, None] + safe_m].float()

        return {
            "obs_4x4": obs_4x4,
            "proprio_8d": proprio_8d,
            "actions_8d": actions_8d,
            "precomputed_demo_768": demo_768,
            "chunk_pad_mask": pad_mask,
        }

    def sample_train_batch(self, batch_size: int, rng: np.random.Generator) -> Dict[str, torch.Tensor]:
        idx = rng.integers(0, len(self.train_q_eps), size=batch_size)
        q_eps = self.train_q_eps[idx]
        q_ts = self.train_q_ts[idx]
        d_eps = np.empty_like(q_eps)
        is_self = rng.random(batch_size) < self.self_ratio
        for i in range(batch_size):
            qe = int(q_eps[i])
            if is_self[i]:
                d_eps[i] = qe
            else:
                tn = str(self.ep_by_id[qe]["task"])
                pool = self.train_eps_by_task[tn]
                if len(pool) <= 1:
                    d_eps[i] = qe
                else:
                    cand = pool[rng.integers(0, len(pool))]
                    while cand == qe:
                        cand = pool[rng.integers(0, len(pool))]
                    d_eps[i] = cand
        return self._gather_batch(q_eps, q_ts, d_eps)

    def num_val_samples(self) -> int:
        return len(self.val_q_eps)

    def iter_val_batches(
        self,
        mode: str,
        batch_size: int,
        max_samples: int = 1024,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        assert mode in ("cross", "self", "wrong_demo")
        n = min(int(max_samples), len(self._val_order))
        order = self._val_order[:n]
        for s in range(0, n, batch_size):
            sl = order[s : s + batch_size]
            qe = self.val_q_eps[sl]
            qt = self.val_q_ts[sl]
            if mode == "cross":
                de = self.val_cross_demos[sl]
            elif mode == "self":
                de = qe
            else:
                de = self.val_wrong_demos[sl]
            yield self._gather_batch(qe, qt, de)
