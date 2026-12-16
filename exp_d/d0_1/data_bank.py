#!/usr/bin/env python3
"""GPU-Resident DINOv2-CLS (No-Patch) 5% S5 Transfer Data Bank for D0_1.

100% bit-aligned with the CLIP 5% `BPP_Scratch` baselines:
  - Combination (`benchmark == "combination"`):
      Matches `exp/e31/bank.py` (`E31CombinationBank`, `pct=5`, `seed=42`):
      * Exact 369 S5 episodes (`s5_split.json`), 66,875 training starts, K=8 cyclic donor pool.
      * Exact S5-fitted `ActionNormalizer`.
      * Exact 670 Val episodes, stride-4 val starts, `vrng(12345)` & `perm_rng(202630)`.
      * Exact batch schedule `default_rng([seed, pass_idx, 6262])` (`pass_idx = 0, 1, ...`).
  - Chain (`benchmark == "chain"`):
      Matches `exp/e22/data.py` (`E22TransferBank`, `pct=5`, `seed=42`):
      * Exact 700 S5 episodes (`action_subsets_manifest.json` -> `pct005`), 68,648 training starts.
      * Exact E5 `ActionNormalizer`.
      * Exact 1,555 Val episodes, valid starts from `query_ep_offsets`/`query_frame_nums`,
        `rng(seed+777)` cross pairs & `rng(seed+999)` wrong demos.
      * Exact batch schedule `default_rng([seed, pass_idx, 6262])` (`pass_idx = 1, 2, ...`).

Strict Anti-Leakage & GPU-Residency:
  - Only `S5 ∪ Val` DINOv2 CLS features (`0.57 GB` Combo / `1.61 GB` Chain fp16) and actions
    are loaded directly into GPU VRAM (zero U95 features, zero U95 actions, zero page-cache thrashing).
  - Compatible drop-in with `e21.train.evaluate_offline_validation`.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.actions import ActionNormalizer
from e24.donor_tables import cyclic_pad_to_k

from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1 import (
    ACTION_HORIZON,
    BEHAVIOR_STRIDE,
    CHAIN_CLIP_CACHE_DIR,
    COMBO_CLIP_CACHE_DIR,
    D01_CACHE_DIR,
    DEFAULT_SEED,
    DEFAULT_SELF_RATIO,
    EMBED_DIM,
    NUM_BEHAVIOR_TOKENS,
    NUM_QUERY_TOKENS,
)


class D01DINOv2CLSBank:
    """GPU-resident DINOv2-CLS bank matching E31 (Combination) and E22 (Chain) `BPP_Scratch` S5."""

    def __init__(
        self,
        *,
        benchmark: str,
        device: torch.device = torch.device("cuda"),
        cache_root: Path = D01_CACHE_DIR,
        self_ratio: float = DEFAULT_SELF_RATIO,
        seed: int = DEFAULT_SEED,
    ):
        assert benchmark in ("combination", "chain")
        self.benchmark = str(benchmark)
        self.device = device
        self.self_ratio = float(self_ratio)
        self.seed = int(seed)
        self.has_encoder = False

        t0 = time.monotonic()
        bm_meta = load_benchmark_metadata_and_actions(benchmark)
        self.episodes: List[Dict[str, Any]] = bm_meta["episodes"]
        self.num_episodes = len(self.episodes)
        self.kept_train_episode_ids: List[int] = list(bm_meta["s5_local_eps"])
        self.val_episode_ids: List[int] = list(bm_meta["val_local_eps"])
        self.action_normalizer: ActionNormalizer = bm_meta["action_normalizer"]
        ep_lengths_all: np.ndarray = bm_meta["ep_lengths"]
        act_offsets_all: np.ndarray = bm_meta["act_offsets"]
        act_strict_all: np.ndarray = bm_meta["actions_10d_strict"]

        # Load compact S5+Val DINOv2 CLS cache
        bm_cache = Path(cache_root) / benchmark
        if not (bm_cache / "frame_features.npy").is_file():
            raise FileNotFoundError(
                f"Missing D0_1 DINOv2 CLS cache at {bm_cache}. Run extract_s5_cls.py first."
            )
        self.cache_meta: Dict[str, Any] = json.loads((bm_cache / "cache_meta.json").read_text())
        assert self.cache_meta.get("parity_gate", {}).get("passed", False), (
            f"DINOv2 CLS cache parity gate not passed for {benchmark}!"
        )
        cached_ep_ids = np.load(bm_cache / "ep_ids.npy", allow_pickle=False).astype(np.int64)
        cached_ep_offs = np.load(bm_cache / "ep_offsets.npy", allow_pickle=False).astype(np.int64)
        cached_ep_lens = np.load(bm_cache / "ep_lengths.npy", allow_pickle=False).astype(np.int32)
        feats_np = np.load(bm_cache / "frame_features.npy", allow_pickle=False)
        total_cached_frames = int(feats_np.shape[0])

        # Verify every S5 and Val episode is present and build compact aligned action buffer
        needed_eps = sorted(set(self.kept_train_episode_ids) | set(self.val_episode_ids))
        assert np.array_equal(cached_ep_ids, np.asarray(needed_eps, dtype=np.int64)), (
            f"Cached episode IDs mismatch expected S5+Val set for {benchmark}"
        )

        # Map original local_ep -> dense buffer offset (-1 for U95/test -> physically unreachable!)
        frame_offsets_by_ep = np.full(self.num_episodes, -1, dtype=np.int64)
        ep_lengths_by_ep = np.zeros(self.num_episodes, dtype=np.int32)
        compact_actions = np.empty((total_cached_frames, 10), dtype=np.float32)

        mem_anchor_eps_l: List[np.ndarray] = []
        mem_anchor_steps_l: List[np.ndarray] = []
        mem_offsets_by_ep = np.full(self.num_episodes, -1, dtype=np.int64)
        mem_lengths_by_ep = np.zeros(self.num_episodes, dtype=np.int32)
        cur_mem = 0

        for slot, ep in enumerate(needed_eps):
            off = int(cached_ep_offs[slot])
            T = int(cached_ep_lens[slot])
            assert T == int(ep_lengths_all[ep])
            frame_offsets_by_ep[ep] = off
            ep_lengths_by_ep[ep] = T

            a_off = int(act_offsets_all[ep])
            ep_act = act_strict_all[a_off : a_off + T]
            assert np.isfinite(ep_act).all(), f"NaN/Inf action in S5/Val episode {ep}!"
            compact_actions[off : off + T] = ep_act

            steps = np.arange(0, T, int(BEHAVIOR_STRIDE), dtype=np.int32)
            mem_offsets_by_ep[ep] = cur_mem
            mem_lengths_by_ep[ep] = len(steps)
            mem_anchor_eps_l.append(np.full(len(steps), ep, dtype=np.int64))
            mem_anchor_steps_l.append(steps)
            cur_mem += len(steps)

        mem_anchor_eps = np.concatenate(mem_anchor_eps_l)
        mem_anchor_steps = np.concatenate(mem_anchor_steps_l)

        # Move dense S5+Val CLS features & actions directly onto GPU VRAM
        self.frame_features = torch.from_numpy(feats_np).to(device)  # (N_frames, 2, 768) fp16
        self.frame_offsets = torch.from_numpy(frame_offsets_by_ep).to(device)
        self.ep_lengths = torch.from_numpy(ep_lengths_by_ep.astype(np.int64)).to(device)
        self.actions_10d = torch.from_numpy(compact_actions).to(device)
        self.action_offsets = self.frame_offsets

        # Build stride-16 Demo memory visual anchors `mem_h`: `[max(0, s-1), s]` -> `(M, 4, 768)` fp16
        a_ep_t = torch.from_numpy(mem_anchor_eps).to(device)
        a_st_t = torch.from_numpy(mem_anchor_steps.astype(np.int64)).to(device)
        a_prev_t = (a_st_t - 1).clamp_min(0)
        a_off = self.frame_offsets[a_ep_t]
        self.mem_h = (
            torch.stack([self.frame_features[a_off + a_prev_t], self.frame_features[a_off + a_st_t]], dim=1)
            .reshape(len(mem_anchor_eps), NUM_QUERY_TOKENS, EMBED_DIM)
            .contiguous()
        )
        self.mem_offsets = torch.from_numpy(mem_offsets_by_ep).to(device)
        self.mem_lengths = torch.from_numpy(mem_lengths_by_ep.astype(np.int64)).to(device)

        # Dummy stats for BPP_Scratch (`uses_behavior_encoder=False`, identical to E22 & E31)
        self.z_mean = torch.zeros((1, NUM_BEHAVIOR_TOKENS, EMBED_DIM), dtype=torch.float32)
        self.latent_std_s_c = 1.0
        self.latent_stats: Dict[str, Any] = {
            "uses_behavior_encoder": False,
            "latent_std_s_c": 1.0,
            "visual_encoder": "dinov2-with-registers-base-cls",
        }
        self._act_offs = torch.arange(ACTION_HORIZON, device=device, dtype=torch.long)

        # Build benchmark-exact train starts, cross-demo donor pools, and validation sets
        if benchmark == "combination":
            self._setup_combination_splits(ep_lengths_all)
        else:
            self._setup_chain_splits()

        vram_gb = (
            self.frame_features.nbytes + self.mem_h.nbytes + self.actions_10d.nbytes
        ) / 1e9
        print(
            f"[D0_1Bank:{benchmark}] Ready in {time.monotonic()-t0:.1f}s | "
            f"train_eps={len(self.kept_train_episode_ids)} starts={self.num_train_samples():,} | "
            f"val_eps={len(self.val_episode_ids)} val_starts={self.num_val_cross_samples():,} | "
            f"GPU VRAM={vram_gb:.2f} GB",
            flush=True,
        )

    def _setup_combination_splits(self, ep_lengths_all: np.ndarray) -> None:
        # 1. Exact K=8 cyclic same-task S5 donor map matching `e30/cache_combination.py` & `e31/bank.py`
        s5_split = json.loads((COMBO_CLIP_CACHE_DIR / "s5_split.json").read_text())
        s5_by_task: Dict[str, List[int]] = s5_split["s5_by_task"]
        kept_set = set(self.kept_train_episode_ids)
        self.train_cross_donors: Dict[int, np.ndarray] = {}
        for _, ep_list in s5_by_task.items():
            ep_list_sorted = sorted(int(x) for x in ep_list)
            for q in ep_list_sorted:
                others = np.array([d for d in ep_list_sorted if d != q], dtype=np.int32)
                assert len(others) >= 1 and all(int(d) in kept_set for d in others)
                self.train_cross_donors[q] = cyclic_pad_to_k(others, k=8)
        assert set(self.train_cross_donors.keys()) == kept_set

        # 2. Exact training starts: `0..T-2` (66,875 starts)
        tr_ep_l, tr_fr_l = [], []
        for ep in self.kept_train_episode_ids:
            T = int(ep_lengths_all[ep])
            fs = np.arange(0, max(1, T - 1), dtype=np.int32)
            tr_ep_l.append(np.full(len(fs), ep, dtype=np.int32))
            tr_fr_l.append(fs)
        self.train_episodes = np.concatenate(tr_ep_l)
        self.train_frames = np.concatenate(tr_fr_l)

        # 3. Exact validation fold (670 eps, stride-4 starts, vrng=12345, perm_rng=202630)
        val_ep_l, val_fr_l = [], []
        for ep in self.val_episode_ids:
            T = int(ep_lengths_all[ep])
            fs = np.arange(0, max(1, T - 1), 4, dtype=np.int32)
            val_ep_l.append(np.full(len(fs), ep, dtype=np.int32))
            val_fr_l.append(fs)
        self.val_episodes = np.concatenate(val_ep_l)
        self.val_frames = np.concatenate(val_fr_l)

        by_task_val: Dict[str, List[int]] = defaultdict(list)
        for ep in self.val_episode_ids:
            by_task_val[self.episodes[ep]["task"]].append(ep)
        val_cross_donors: Dict[int, np.ndarray] = {}
        for eps_t in by_task_val.values():
            if len(eps_t) < 2:
                continue
            arr = np.array(eps_t, dtype=np.int32)
            for ep in eps_t:
                val_cross_donors[ep] = arr[arr != ep]

        self.val_valid_cross_mask = np.array(
            [int(ep) in val_cross_donors for ep in self.val_episodes], dtype=bool
        )
        n_v = len(self.val_episodes)
        self.val_cross_a = np.full(n_v, -1, dtype=np.int32)
        self.val_wrong_demos = np.full(n_v, -1, dtype=np.int32)
        val_tasks = sorted(by_task_val.keys())
        task_next = {t: val_tasks[(i + 1) % len(val_tasks)] for i, t in enumerate(val_tasks)}
        vrng = np.random.default_rng(12345)
        for i in range(n_v):
            ep = int(self.val_episodes[i])
            pool = val_cross_donors.get(ep)
            if pool is not None and len(pool) > 0:
                self.val_cross_a[i] = int(pool[vrng.integers(0, len(pool))])
            wpool = by_task_val[task_next[self.episodes[ep]["task"]]]
            self.val_wrong_demos[i] = int(wpool[vrng.integers(0, len(wpool))])

        valid_raw = np.flatnonzero(self.val_valid_cross_mask)
        perm_rng = np.random.default_rng(202630)
        self._val_eval_order = valid_raw[perm_rng.permutation(len(valid_raw))]
        self._pass_idx_start = 0

    def _setup_chain_splits(self) -> None:
        # 1. Exact E20/E22 valid starts from `query_ep_offsets` & `query_frame_nums`
        query_ep_offsets = np.load(CHAIN_CLIP_CACHE_DIR / "query_ep_offsets.npy", allow_pickle=False).astype(np.int64)
        query_frame_nums = np.load(CHAIN_CLIP_CACHE_DIR / "query_frame_nums.npy", allow_pickle=False).astype(np.int32)

        def _collect_valid_starts(fold: str) -> Tuple[np.ndarray, np.ndarray]:
            ep_list: List[np.ndarray] = []
            frame_list: List[np.ndarray] = []
            for ep_idx, row in enumerate(self.episodes):
                if row["fold"] != fold:
                    continue
                lo, hi = int(query_ep_offsets[ep_idx]), int(query_ep_offsets[ep_idx + 1])
                ep_frames = query_frame_nums[lo:hi]
                if len(ep_frames) == 0:
                    continue
                prev_f = np.maximum(ep_frames - 1, 0)
                p0 = np.searchsorted(ep_frames, prev_f)
                valid = (p0 < len(ep_frames)) & (
                    ep_frames[np.minimum(p0, len(ep_frames) - 1)] == prev_f
                )
                if not np.any(valid):
                    continue
                v_frames = ep_frames[valid].astype(np.int32)
                ep_list.append(np.full(len(v_frames), ep_idx, dtype=np.int32))
                frame_list.append(v_frames)
            return np.concatenate(ep_list), np.concatenate(frame_list)

        tr_eps_all, tr_frs_all = _collect_valid_starts("train")
        kept_set = set(self.kept_train_episode_ids)
        keep_mask = np.array([int(ep) in kept_set for ep in tr_eps_all], dtype=bool)
        self.train_episodes = tr_eps_all[keep_mask]
        self.train_frames = tr_frs_all[keep_mask]

        # Same-task S5 cross-demo pools strictly inside S5 (matches E22TransferBank)
        by_task_s5: Dict[str, List[int]] = defaultdict(list)
        for ep in sorted(kept_set):
            by_task_s5[self.episodes[ep]["task"]].append(ep)
        self.train_cross_donors: Dict[int, np.ndarray] = {}
        for eps_t in by_task_s5.values():
            assert len(eps_t) >= 2
            arr = np.array(eps_t, dtype=np.int32)
            for ep in eps_t:
                self.train_cross_donors[ep] = arr[arr != ep]

        # Exact E20/E22 validation fold
        self.val_episodes, self.val_frames = _collect_valid_starts("val")
        by_task_val: Dict[str, List[int]] = defaultdict(list)
        for ep in self.val_episode_ids:
            by_task_val[self.episodes[ep]["task"]].append(ep)
        val_cross_donors: Dict[int, np.ndarray] = {}
        for eps_t in by_task_val.values():
            if len(eps_t) < 2:
                continue
            arr = np.array(eps_t, dtype=np.int32)
            for ep in eps_t:
                val_cross_donors[ep] = arr[arr != ep]

        self.val_valid_cross_mask = np.array(
            [int(ep) in val_cross_donors for ep in self.val_episodes], dtype=bool
        )
        n_v = len(self.val_episodes)
        self.val_cross_a = np.full(n_v, -1, dtype=np.int32)
        rng_c = np.random.default_rng(self.seed + 777)
        for i in range(n_v):
            pool = val_cross_donors.get(int(self.val_episodes[i]))
            if pool is None or len(pool) == 0:
                continue
            if len(pool) >= 2:
                chosen = rng_c.choice(pool, size=2, replace=False)
                self.val_cross_a[i] = int(chosen[0])
            else:
                self.val_cross_a[i] = int(pool[0])

        val_tasks = sorted(by_task_val.keys())
        task_next = {t: val_tasks[(idx + 1) % len(val_tasks)] for idx, t in enumerate(val_tasks)}
        rng_w = np.random.default_rng(self.seed + 999)
        self.val_wrong_demos = np.empty(n_v, dtype=np.int32)
        for i, ep in enumerate(self.val_episodes):
            pool = by_task_val[task_next[self.episodes[int(ep)]["task"]]]
            self.val_wrong_demos[i] = int(pool[rng_w.integers(0, len(pool))])

        self._val_eval_order = np.flatnonzero(self.val_valid_cross_mask)
        self._pass_idx_start = 1

    def num_train_samples(self) -> int:
        return len(self.train_episodes)

    def num_val_cross_samples(self) -> int:
        return len(self._val_eval_order)

    def _gather_batch(
        self,
        q_eps: np.ndarray,
        q_frames: np.ndarray,
        demo_eps: np.ndarray,
    ) -> Dict[str, Any]:
        B = len(q_eps)
        dev = self.device
        q_ep_t = torch.from_numpy(q_eps.astype(np.int64)).to(dev, non_blocking=True)
        q_fr_t = torch.from_numpy(q_frames.astype(np.int64)).to(dev, non_blocking=True)
        d_ep_t = torch.from_numpy(demo_eps.astype(np.int64)).to(dev, non_blocking=True)

        d_lens = self.mem_lengths[d_ep_t]
        d_offs = self.mem_offsets[d_ep_t]
        M_max = int(d_lens.max().item())
        pos = torch.arange(M_max, device=dev, dtype=torch.long)[None, :]
        mem_pad_mask = pos >= d_lens[:, None]
        safe_pos = torch.minimum(pos, (d_lens - 1)[:, None])
        mem_idx = d_offs[:, None] + safe_pos

        h_mem = self.mem_h[mem_idx].float().masked_fill(mem_pad_mask[:, :, None, None], 0.0)

        q_off = self.frame_offsets[q_ep_t]
        f_prev = (q_fr_t - 1).clamp_min(0)
        h_q = (
            torch.stack(
                [self.frame_features[q_off + f_prev], self.frame_features[q_off + q_fr_t]],
                dim=1,
            )
            .reshape(B, NUM_QUERY_TOKENS, EMBED_DIM)
            .float()
        )

        a_off = self.action_offsets[q_ep_t]
        q_len = self.ep_lengths[q_ep_t]
        a_steps = torch.minimum(q_fr_t[:, None] + self._act_offs[None, :], (q_len - 1)[:, None])
        actions_10d = self.actions_10d[a_off[:, None] + a_steps].float()

        return {
            "h_mem": h_mem,
            "b_mem": None,
            "mem_pad_mask": mem_pad_mask,
            "h_q": h_q,
            "actions_10d": actions_10d,
        }

    def sample_epoch_schedule(self, pass_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact bit-identical RNG schedule to E31CombinationBank & E22TransferBank."""
        rng = np.random.default_rng([self.seed, int(pass_idx), 6262])
        n = len(self.train_episodes)
        order = rng.permutation(n)
        eps = self.train_episodes[order]
        is_self = rng.random(n) < self.self_ratio
        demos = np.empty(n, dtype=np.int32)
        for i in range(n):
            ep = int(eps[i])
            if is_self[i] or (ep not in self.train_cross_donors):
                demos[i] = ep
            else:
                pool = self.train_cross_donors[ep]
                demos[i] = int(pool[rng.integers(0, len(pool))])
        return order, demos, is_self

    def iter_fixed_step_batches(
        self,
        total_steps: int,
        batch_size: int,
    ) -> Iterator[Tuple[int, int, Dict[str, Any]]]:
        step = 0
        pass_idx = self._pass_idx_start
        while step < total_steps:
            order, demos, _ = self.sample_epoch_schedule(pass_idx)
            n = len(order)
            n_full = n // batch_size
            for b in range(n_full):
                if step >= total_steps:
                    break
                lo = b * batch_size
                hi = lo + batch_size
                idx = order[lo:hi]
                batch = self._gather_batch(
                    self.train_episodes[idx],
                    self.train_frames[idx],
                    demos[lo:hi],
                )
                step += 1
                yield step, pass_idx, batch
            pass_idx += 1

    def iter_val_batches(
        self,
        mode: str,
        batch_size: int,
        *,
        max_samples: Optional[int] = None,
        include_query_clip: bool = False,
    ) -> Iterator[Dict[str, Any]]:
        valid_idx = self._val_eval_order
        if max_samples is not None:
            valid_idx = valid_idx[: min(int(max_samples), len(valid_idx))]
        if mode == "cross_a":
            demos = self.val_cross_a[valid_idx]
        elif mode == "self":
            demos = self.val_episodes[valid_idx]
        elif mode == "wrong_demo":
            demos = self.val_wrong_demos[valid_idx]
        else:
            raise ValueError(f"Unknown val mode={mode!r}")

        for lo in range(0, len(valid_idx), batch_size):
            hi = min(lo + batch_size, len(valid_idx))
            idx = valid_idx[lo:hi]
            yield self._gather_batch(
                self.val_episodes[idx],
                self.val_frames[idx],
                demos[lo:hi],
            )
