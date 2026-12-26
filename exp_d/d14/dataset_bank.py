#!/usr/bin/env python3
"""GPU-Resident Frozen-Chunk Bank for D14 RLBench-18 Downstream Policy Training & Validation.

Mirrors `exp_d/d13/robolab/dataset_bank.py` (`RoboLabFrozenChunkBank`) with exact RLBench 20 Hz timing:
  - Query observation `obs_4x4`: 2 history frames `[prev_5hz, cur_5hz]` (`dt=0.20s`, stride=4)
    of shape `(B, 2, 2, 16, 768)`.
  - Query proprio `proprio_8d`: `[joint_positions(t) (7 rad), gripper_open(t) (0/1)]` of shape `(B, 8)`.
  - Target action chunk `actions_8d`: `H_pred = 16` steps @ 20 Hz (`0.80s`):
      `actions_8d[:, k, :7] = joint_positions(min(t + k + 1, T - 1))` (7D absolute joint target rad)
      `actions_8d[:, k, 7]  = gripper_open(min(t + k + 1, T - 1))`   (1D binary gripper: 1=open, 0=closed)
  - Demo conditioning `precomputed_demo_768`: `(B, M, 32, 768)` from frozen Behavior Encoder cache:
      - Train cross (75%): SAME task, SAME variation, DIFFERENT trajectory strictly inside
        `(train_labeled U train_prompt_extra)` (disjoint from `val`, `test_prompt`, `test`).
      - Train self (25%): same episode.
      - Val cross: SAME task, SAME variation, DIFFERENT trajectory strictly inside `val`
        (383/450 val episodes covering all 18/18 tasks; ZERO train/test leakage!).
      - Val wrong_demo: DIFFERENT task or DIFFERENT variation strictly inside `val`!
  - Normalizers (`action_normalizer`, `proprio_normalizer`) fitted STRICTLY on `train_labeled` (180 eps).
  - Compact GPU-resident (~2.5 GB VRAM) -> completely immune to host page-cache eviction!
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import numpy as np
import torch

from exp_d.d13.robolab.policy import LinearNormalizerND
from exp_d.d14 import (
    DEFAULT_SEED,
    DEFAULT_SELF_RATIO,
    RLBENCH_ACTION_HORIZON,
    RLBENCH_STRIDE_5HZ,
)


class RLBenchFrozenChunkBank:
    """GPU-resident training/validation bank for frozen `(M, 32, 768)` RLBench-18 demos."""

    def __init__(
        self,
        *,
        p4x4_bank_path: Path,
        chunk_cache_path: Path,
        device: torch.device,
        seed: int = DEFAULT_SEED,
        self_ratio: float = DEFAULT_SELF_RATIO,
        action_horizon: int = RLBENCH_ACTION_HORIZON,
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

        # Compactly load ONLY needed query patches (train_labeled + val) onto GPU to save VRAM!
        needed_query_eids = sorted(
            int(r["ep_id"]) for r in self.episodes if r["role"] in ("train_labeled", "val")
        )
        patches_src: torch.Tensor = p_pl["patches_s4"]
        ep_s4_spans_src: Dict[int, Tuple[int, int]] = p_pl["ep_s4_spans"]
        total_q_s4 = sum(int(ep_s4_spans_src[eid][1]) for eid in needed_query_eids)
        compact_s4 = torch.empty((total_q_s4, 2, 16, 768), dtype=torch.float16)

        s4_offs = np.full(self.num_eps, -1, dtype=np.int64)
        s4_lens = np.zeros(self.num_eps, dtype=np.int64)
        cur_s4 = 0
        for eid in needed_query_eids:
            so, sl = ep_s4_spans_src[eid]
            compact_s4[cur_s4 : cur_s4 + sl] = patches_src[so : so + sl]
            s4_offs[eid] = cur_s4
            s4_lens[eid] = sl
            cur_s4 += sl
        self.patches_s4 = compact_s4.to(self.device, dtype=torch.float16, non_blocking=True)
        del compact_s4

        # Load 20Hz states (strictly train_labeled + val ONLY; verified anti-leakage!)
        self.states_20hz = p_pl["states_20hz"].to(self.device, dtype=torch.float32, non_blocking=True)
        raw_offs = np.full(self.num_eps, -1, dtype=np.int64)
        raw_lens = np.zeros(self.num_eps, dtype=np.int64)
        for eid, (ro, rl) in p_pl["ep_raw_spans"].items():
            eid_i = int(eid)
            assert self.ep_by_id[eid_i]["role"] in ("train_labeled", "val"), (
                f"Anti-leakage violation: actions present for role={self.ep_by_id[eid_i]['role']}"
            )
            raw_offs[eid_i] = int(ro)
            raw_lens[eid_i] = int(rl)

        # Load frozen demo chunks for train_labeled + train_prompt_extra + val onto GPU (NEVER test_prompt!)
        needed_chunk_eids = sorted(
            int(r["ep_id"])
            for r in self.episodes
            if r["role"] in ("train_labeled", "train_prompt_extra", "val")
        )
        chunks_src: torch.Tensor = c_pl["chunk_latents"]
        ep_c_spans_src: Dict[int, Tuple[int, int]] = c_pl["ep_chunk_spans"]
        total_c = sum(int(ep_c_spans_src[eid][1]) for eid in needed_chunk_eids)
        compact_c = torch.empty((total_c, 32, 768), dtype=torch.float16)

        c_offs = np.full(self.num_eps, -1, dtype=np.int64)
        c_lens = np.zeros(self.num_eps, dtype=np.int64)
        cur_c = 0
        for eid in needed_chunk_eids:
            co, cl = ep_c_spans_src[eid]
            compact_c[cur_c : cur_c + cl] = chunks_src[co : co + cl]
            c_offs[eid] = cur_c
            c_lens[eid] = cl
            cur_c += cl
        self.chunk_latents = compact_c.to(self.device, dtype=torch.float16, non_blocking=True)
        del compact_c

        self.s4_offsets = torch.from_numpy(s4_offs).to(self.device)
        self.s4_lengths = torch.from_numpy(s4_lens).to(self.device)
        self.raw_offsets = torch.from_numpy(raw_offs).to(self.device)
        self.raw_lengths = torch.from_numpy(raw_lens).to(self.device)
        self.chunk_offsets = torch.from_numpy(c_offs).to(self.device)
        self.chunk_lengths = torch.from_numpy(c_lens).to(self.device)

        # Build strict same-(task, variation) prompt pools for train and val separately!
        self.train_prompt_by_tv: Dict[Tuple[str, int], List[int]] = defaultdict(list)
        self.val_by_tv: Dict[Tuple[str, int], List[int]] = defaultdict(list)
        self.val_by_task: Dict[str, List[int]] = defaultdict(list)

        train_labeled_eids: List[int] = []
        val_eids: List[int] = []
        for r in self.episodes:
            eid = int(r["ep_id"])
            role = str(r["role"])
            tv = (str(r["task"]), int(r["variation"]))
            if role == "train_labeled":
                train_labeled_eids.append(eid)
                self.train_prompt_by_tv[tv].append(eid)
            elif role == "train_prompt_extra":
                self.train_prompt_by_tv[tv].append(eid)
            elif role == "val":
                val_eids.append(eid)
                self.val_by_tv[tv].append(eid)
                self.val_by_task[str(r["task"])].append(eid)

        # Verify 100% of train_labeled episodes have >= 1 different-trajectory same-variation prompt
        for eid in train_labeled_eids:
            r = self.ep_by_id[eid]
            tv = (str(r["task"]), int(r["variation"]))
            others = [x for x in self.train_prompt_by_tv[tv] if x != eid]
            assert len(others) >= 1, f"Train ep {eid} ({tv}) has no different-traj same-var prompt!"

        # Dense 20Hz train starts from strictly the 180 `train_labeled` episodes
        tr_eps, tr_ts = [], []
        for eid in train_labeled_eids:
            T = int(raw_lens[eid])
            for t in range(0, max(1, T - 1), 1):
                tr_eps.append(eid)
                tr_ts.append(t)
        self.train_q_eps = np.asarray(tr_eps, dtype=np.int64)
        self.train_q_ts = np.asarray(tr_ts, dtype=np.int64)

        # Stride-4 (5Hz) val starts strictly from val episodes that have an internal same-variation partner in val
        va_eps, va_ts = [], []
        val_paired_tasks = set()
        for eid in val_eids:
            r = self.ep_by_id[eid]
            tv = (str(r["task"]), int(r["variation"]))
            if len(self.val_by_tv[tv]) < 2:
                continue
            val_paired_tasks.add(str(r["task"]))
            T = int(raw_lens[eid])
            for t in range(0, max(1, T - 1), RLBENCH_STRIDE_5HZ):
                va_eps.append(eid)
                va_ts.append(t)
        assert len(val_paired_tasks) == len(self.tasks), (
            f"Val paired tasks {len(val_paired_tasks)} != {len(self.tasks)}"
        )
        self.val_q_eps = np.asarray(va_eps, dtype=np.int64)
        self.val_q_ts = np.asarray(va_ts, dtype=np.int64)

        # Deterministic validation pairing (strictly val-only: cross=same task+var diff traj, wrong=other task in val)
        vrng = np.random.default_rng(12345)
        n_val = len(self.val_q_eps)
        self.val_cross_demos = np.zeros(n_val, dtype=np.int64)
        self.val_wrong_demos = np.zeros(n_val, dtype=np.int64)
        for i in range(n_val):
            qe = int(self.val_q_eps[i])
            r = self.ep_by_id[qe]
            tn = str(r["task"])
            tv = (tn, int(r["variation"]))
            same_pool = [e for e in self.val_by_tv[tv] if e != qe]
            self.val_cross_demos[i] = int(same_pool[vrng.integers(0, len(same_pool))])
            other_tasks = [ot for ot in self.tasks if ot != tn and len(self.val_by_task[ot]) > 0]
            ot = other_tasks[vrng.integers(0, len(other_tasks))]
            w_pool = self.val_by_task[ot]
            self.val_wrong_demos[i] = int(w_pool[vrng.integers(0, len(w_pool))])
        self._val_order = vrng.permutation(n_val)

        # Fit 8D absolute joint + gripper normalizers STRICTLY on `train_labeled` (180 eps)!
        self.action_normalizer, self.proprio_normalizer = self._fit_train_normalizers(p_pl, train_labeled_eids)

        vram_mb = (
            self.patches_s4.nbytes + self.states_20hz.nbytes + self.chunk_latents.nbytes
        ) / 1e6
        print(
            f"[RLBenchBank] Ready in {time.monotonic()-t0:.1f}s | tasks={len(self.tasks)} | "
            f"train_labeled={len(train_labeled_eids)} eps ({len(self.train_q_eps):,} 20Hz starts) | "
            f"val_paired_starts={len(self.val_q_eps):,} (18/18 tasks) | VRAM={vram_mb:.1f} MB",
            flush=True,
        )

    def _fit_train_normalizers(
        self,
        p_pl: Dict[str, Any],
        train_labeled_eids: List[int],
    ) -> Tuple[LinearNormalizerND, LinearNormalizerND]:
        st_cpu = p_pl["states_20hz"].numpy()
        tr_states: List[np.ndarray] = []
        for eid in train_labeled_eids:
            ro, rl = p_pl["ep_raw_spans"][eid]
            tr_states.append(st_cpu[ro : ro + rl])
        cat = np.concatenate(tr_states, axis=0)  # (N_train_frames, 8)
        # Both proprio_8d and absolute actions_8d live in exact [joint_positions(7), gripper_open(1)] space!
        a_norm = LinearNormalizerND.fit_minmax(cat, fixed_unit_cols=(7,), clip_q=(0.1, 99.9))
        p_norm = LinearNormalizerND.fit_minmax(cat, fixed_unit_cols=(7,), clip_q=(0.1, 99.9))
        return a_norm, p_norm

    def _gather_batch(
        self,
        q_eps: np.ndarray,
        q_ts: np.ndarray,
        d_eps: np.ndarray,
    ) -> Dict[str, torch.Tensor]:
        dev = self.device
        qe_t = torch.from_numpy(q_eps).to(dev, dtype=torch.long, non_blocking=True)
        qt_t = torch.from_numpy(q_ts).to(dev, dtype=torch.long, non_blocking=True)
        de_t = torch.from_numpy(d_eps).to(dev, dtype=torch.long, non_blocking=True)

        # 1. Query obs_4x4: [prev_5hz, cur_5hz] -> (B, 2, 2, 16, 768)
        s4_off = self.s4_offsets[qe_t]
        s4_len = self.s4_lengths[qe_t]
        cur_s4 = (qt_t // RLBENCH_STRIDE_5HZ).clamp_max(s4_len - 1)
        prev_s4 = (cur_s4 - 1).clamp_min(0)
        obs_prev = self.patches_s4[s4_off + prev_s4]
        obs_cur = self.patches_s4[s4_off + cur_s4]
        obs_4x4 = torch.stack([obs_prev, obs_cur], dim=1).float()

        # 2. Query proprio_8d & target absolute actions_8d (B, H, 8): states[t + 1 .. t + H]
        r_off = self.raw_offsets[qe_t]
        r_len = self.raw_lengths[qe_t]
        q_cur_idx = r_off + qt_t.clamp_max(r_len - 1)
        proprio_8d = self.states_20hz[q_cur_idx]

        h_steps = torch.arange(1, self.action_horizon + 1, device=dev, dtype=torch.long)[None, :]
        act_local = (qt_t[:, None] + h_steps).clamp_max(r_len[:, None] - 1)
        actions_8d = self.states_20hz[r_off[:, None] + act_local]

        # 3. Demo frozen chunk latents (B, M_max, 32, 768) + chunk_pad_mask (B, M_max)
        c_off = self.chunk_offsets[de_t]
        c_len = self.chunk_lengths[de_t]
        M_max = int(c_len.max().item())
        m_arange = torch.arange(M_max, device=dev, dtype=torch.long)[None, :]
        pad_mask = m_arange >= c_len[:, None]
        safe_m = m_arange.clamp_max(c_len[:, None] - 1)
        demo_768 = self.chunk_latents[c_off[:, None] + safe_m].float()
        demo_768 = demo_768.masked_fill(pad_mask[:, :, None, None], 0.0)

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
                r = self.ep_by_id[qe]
                pool = self.train_prompt_by_tv[(str(r["task"]), int(r["variation"]))]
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
