#!/usr/bin/env python3
"""GPU-Resident S5 Data Bank for D7.B Frozen Non-Overlapping Multi-Group `(32, 768)` Chunk Caches.

100% identical to `D2FrozenChunkS5Bank` in S5 splits (Combination 369 / Goal Chain 700), K=8 cyclic
same-task donor pools, `ActionNormalizer`, stride-4 train starts, and 1,024 held-out val queries
(`vrng=12345`, `perm_rng=202630`, `val_seed=12345`), generalized ONLY to verify D7.B's exact
non-overlapping block count `exp_m = ceil(len_s4 / L) * G <= MAX_DEMO_LEN (50)`.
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

from e5 import MAX_DEMO_LEN
from e5.actions import ActionNormalizer
from e24.donor_tables import cyclic_pad_to_k

from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    ACTION_HORIZON,
    COMBO_CLIP_CACHE_DIR,
    DEFAULT_SEED,
    DEFAULT_SELF_RATIO,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    NUM_SPATIAL_TOKENS,
    TEMPORAL_STRIDE_S4,
)


class D7BFrozenChunkS5Bank:
    """GPU-resident S5 bank pairing raw 4x4 query obs with frozen `(M_win*G, 32, 768)` D7.B demo tokens."""

    def __init__(
        self,
        *,
        benchmark: str,
        chunk_cache_path: Path,
        device: torch.device = torch.device("cuda"),
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        self_ratio: float = DEFAULT_SELF_RATIO,
        seed: int = DEFAULT_SEED,
    ):
        assert benchmark in ("combination", "chain"), f"Unsupported benchmark={benchmark!r}"
        self.benchmark = str(benchmark)
        self.chunk_cache_path = Path(chunk_cache_path)
        self.device = device
        self.self_ratio = float(self_ratio)
        self.seed = int(seed)

        t0 = time.monotonic()
        bm_meta = load_benchmark_metadata_and_actions(benchmark)
        self.episodes: List[Dict[str, Any]] = bm_meta["episodes"]
        self.num_episodes = len(self.episodes)
        self.ep_id_base = int(bm_meta["ep_id_base"])
        self.kept_train_episode_ids: List[int] = list(bm_meta["s5_local_eps"])
        self.val_episode_ids: List[int] = list(bm_meta["val_local_eps"])
        self.action_normalizer: ActionNormalizer = bm_meta["action_normalizer"]
        ep_lengths_20hz: np.ndarray = bm_meta["ep_lengths"]
        act_offsets_all: np.ndarray = bm_meta["act_offsets"]
        act_strict_all: np.ndarray = bm_meta["actions_10d_strict"]

        needed_eps = sorted(set(self.kept_train_episode_ids) | set(self.val_episode_ids))

        # 1. Load raw 4x4 query features for S5 + Val onto GPU
        idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, benchmark=benchmark)
        self.s4_feats, loc_gid = idx.load_episodes_to_gpu(
            [self.ep_id_base + e for e in needed_eps], device=device
        )

        # 2. Load strictly S5 + Val frozen `(M_win*G, 32, 768)` demo block latents onto GPU
        c_pl = torch.load(self.chunk_cache_path, map_location="cpu", weights_only=False)
        all_chunk_latents: torch.Tensor = c_pl["chunk_latents"]
        assert all_chunk_latents.shape[1:] == (NUM_SPATIAL_TOKENS, DINO_DIM), (
            f"Expected (*, {NUM_SPATIAL_TOKENS}, {DINO_DIM}), got {tuple(all_chunk_latents.shape)}"
        )
        ep_chunk_spans: Dict[int, Tuple[int, int]] = c_pl["ep_chunk_spans"]
        self.window_frames_s4 = int(c_pl.get("window_frames_s4", 4))
        self.num_groups = int(c_pl.get("num_groups", 1))
        L = self.window_frames_s4
        G = self.num_groups

        total_needed_chunks = sum(int(ep_chunk_spans[self.ep_id_base + e][1]) for e in needed_eps)
        compact_chunks = torch.empty(
            (total_needed_chunks, NUM_SPATIAL_TOKENS, DINO_DIM), dtype=torch.float16
        )

        s4_offs = np.full(self.num_episodes, -1, dtype=np.int64)
        s4_lens = np.zeros(self.num_episodes, dtype=np.int32)
        chunk_offs = np.full(self.num_episodes, -1, dtype=np.int64)
        chunk_lens = np.zeros(self.num_episodes, dtype=np.int32)
        ep_lens_20 = np.zeros(self.num_episodes, dtype=np.int32)
        act_offs_compact = np.full(self.num_episodes, -1, dtype=np.int64)

        total_act_frames = sum(int(ep_lengths_20hz[e]) for e in needed_eps)
        compact_actions = np.empty((total_act_frames, 10), dtype=np.float32)
        cur_a = 0
        cur_c = 0

        for ep in needed_eps:
            gid = self.ep_id_base + ep
            off_s4, len_s4 = loc_gid[gid]
            T20 = int(ep_lengths_20hz[ep])
            assert len_s4 == (T20 + TEMPORAL_STRIDE_S4 - 1) // TEMPORAL_STRIDE_S4
            exp_m = ((len_s4 + L - 1) // L) * G
            assert exp_m <= MAX_DEMO_LEN, f"ep={ep} blocks={exp_m} exceeds MAX_DEMO_LEN={MAX_DEMO_LEN}"

            c_off_src, c_len_src = ep_chunk_spans[gid]
            assert int(c_len_src) == exp_m, f"Block len mismatch ep={ep}: {c_len_src} != {exp_m} (L={L},G={G})"
            compact_chunks[cur_c : cur_c + exp_m] = all_chunk_latents[c_off_src : c_off_src + exp_m]
            chunk_offs[ep] = cur_c
            chunk_lens[ep] = exp_m
            cur_c += exp_m

            s4_offs[ep] = off_s4
            s4_lens[ep] = len_s4
            ep_lens_20[ep] = T20

            a_off = int(act_offsets_all[ep])
            ep_act = act_strict_all[a_off : a_off + T20]
            assert np.isfinite(ep_act).all(), f"Anti-leakage check failed: NaN action in ep {ep}"
            compact_actions[cur_a : cur_a + T20] = ep_act
            act_offs_compact[ep] = cur_a
            cur_a += T20
        del c_pl, all_chunk_latents

        self.demo_chunk_latents = compact_chunks.to(device)
        self.s4_offsets = torch.from_numpy(s4_offs).to(device)
        self.s4_lengths = torch.from_numpy(s4_lens.astype(np.int64)).to(device)
        self.chunk_offsets = torch.from_numpy(chunk_offs).to(device)
        self.chunk_lengths = torch.from_numpy(chunk_lens.astype(np.int64)).to(device)
        self.ep_lengths_20hz = torch.from_numpy(ep_lens_20.astype(np.int64)).to(device)
        self.action_offsets = torch.from_numpy(act_offs_compact).to(device)
        self.actions_10d = torch.from_numpy(compact_actions).to(device)
        self._act_offs = torch.arange(ACTION_HORIZON, device=device, dtype=torch.long)

        # 3. Exact K=8 cyclic same-task S5 donor pool strictly inside S5
        kept_set = set(self.kept_train_episode_ids)
        self.train_cross_donors: Dict[int, np.ndarray] = {}
        if benchmark == "combination":
            s5_split = json.loads((COMBO_CLIP_CACHE_DIR / "s5_split.json").read_text())
            for _, ep_list in s5_split["s5_by_task"].items():
                ep_sorted = sorted(int(x) for x in ep_list)
                for q in ep_sorted:
                    others = np.array([d for d in ep_sorted if d != q], dtype=np.int32)
                    assert len(others) >= 1 and all(int(d) in kept_set for d in others)
                    self.train_cross_donors[q] = cyclic_pad_to_k(others, k=8)
        else:
            by_task_s5: Dict[str, List[int]] = defaultdict(list)
            for ep in sorted(kept_set):
                by_task_s5[self.episodes[ep]["task"]].append(ep)
            for _, ep_list in by_task_s5.items():
                ep_sorted = sorted(int(x) for x in ep_list)
                for q in ep_sorted:
                    others = np.array([d for d in ep_sorted if d != q], dtype=np.int32)
                    assert len(others) >= 1 and all(int(d) in kept_set for d in others)
                    self.train_cross_donors[q] = cyclic_pad_to_k(others, k=8)
        assert set(self.train_cross_donors.keys()) == kept_set

        # 4. Exact stride-4 train & val starts matching D1 / D2 / D3 / D7.A
        tr_ep_l, tr_k_l = [], []
        for ep in self.kept_train_episode_ids:
            T20 = int(ep_lengths_20hz[ep])
            fs = np.arange(0, max(1, T20 - 1), TEMPORAL_STRIDE_S4, dtype=np.int32)
            ks = (fs // TEMPORAL_STRIDE_S4).astype(np.int32)
            tr_ep_l.append(np.full(len(ks), ep, dtype=np.int32))
            tr_k_l.append(ks)
        self.train_episodes = np.concatenate(tr_ep_l)
        self.train_ks = np.concatenate(tr_k_l)

        val_ep_l, val_k_l = [], []
        for ep in self.val_episode_ids:
            T20 = int(ep_lengths_20hz[ep])
            fs = np.arange(0, max(1, T20 - 1), TEMPORAL_STRIDE_S4, dtype=np.int32)
            ks = (fs // TEMPORAL_STRIDE_S4).astype(np.int32)
            val_ep_l.append(np.full(len(ks), ep, dtype=np.int32))
            val_k_l.append(ks)
        self.val_episodes = np.concatenate(val_ep_l)
        self.val_ks = np.concatenate(val_k_l)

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

        mean_blks = float(chunk_lens[needed_eps].mean())
        max_blks = int(chunk_lens[needed_eps].max())
        vram_gb = (
            self.s4_feats.nbytes + self.demo_chunk_latents.nbytes + self.actions_10d.nbytes
        ) / 1e9
        print(
            f"[D7BFrozenBank:{benchmark}|L={L},G={G}] Ready in {time.monotonic()-t0:.1f}s | "
            f"train_eps={len(self.kept_train_episode_ids)} s4_starts={len(self.train_episodes):,} | "
            f"val_eps={len(self.val_episode_ids)} val_starts={len(self._val_eval_order):,} | "
            f"mean_blks={mean_blks:.2f} ({mean_blks*32:.0f} tok, max={max_blks}<={MAX_DEMO_LEN}) | "
            f"total VRAM={vram_gb:.2f} GB",
            flush=True,
        )

    def num_train_samples(self) -> int:
        return len(self.train_episodes)

    def num_val_cross_samples(self) -> int:
        return len(self._val_eval_order)

    def _gather_batch(
        self,
        q_eps: np.ndarray,
        q_ks: np.ndarray,
        demo_eps: np.ndarray,
    ) -> Dict[str, torch.Tensor]:
        dev = self.device
        q_ep_t = torch.from_numpy(q_eps.astype(np.int64)).to(dev, non_blocking=True)
        q_k_t = torch.from_numpy(q_ks.astype(np.int64)).to(dev, non_blocking=True)
        d_ep_t = torch.from_numpy(demo_eps.astype(np.int64)).to(dev, non_blocking=True)

        q_off = self.s4_offsets[q_ep_t]
        k_prev = (q_k_t - 1).clamp_min(0)
        obs_4x4 = torch.stack(
            [self.s4_feats[q_off + k_prev], self.s4_feats[q_off + q_k_t]], dim=1
        ).float()

        d_c_offs = self.chunk_offsets[d_ep_t]
        d_c_lens = self.chunk_lengths[d_ep_t]
        M_max = int(d_c_lens.max().item())
        m_pos = torch.arange(M_max, device=dev, dtype=torch.long)[None, :]
        chunk_pad_mask = m_pos >= d_c_lens[:, None]
        safe_m = torch.minimum(m_pos, (d_c_lens - 1)[:, None])
        precomputed_demo_768 = self.demo_chunk_latents[d_c_offs[:, None] + safe_m].float()
        precomputed_demo_768 = precomputed_demo_768.masked_fill(
            chunk_pad_mask[:, :, None, None], 0.0
        )

        a_off = self.action_offsets[q_ep_t]
        q_len20 = self.ep_lengths_20hz[q_ep_t]
        t20 = q_k_t * TEMPORAL_STRIDE_S4
        a_steps = torch.minimum(t20[:, None] + self._act_offs[None, :], (q_len20 - 1)[:, None])
        actions_10d = self.actions_10d[a_off[:, None] + a_steps].float()

        return {
            "obs_4x4": obs_4x4,
            "precomputed_demo_768": precomputed_demo_768,
            "chunk_pad_mask": chunk_pad_mask,
            "actions_10d": actions_10d,
        }

    def sample_epoch_schedule(self, pass_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        *,
        rank: int = 0,
        world_size: int = 1,
    ) -> Iterator[Tuple[int, int, Dict[str, torch.Tensor]]]:
        assert batch_size % world_size == 0
        local_bs = batch_size // world_size
        step = 0
        pass_idx = 0
        while step < total_steps:
            order, demos, _ = self.sample_epoch_schedule(pass_idx)
            n = len(order)
            n_full = n // batch_size
            for b in range(n_full):
                if step >= total_steps:
                    break
                lo = b * batch_size + rank * local_bs
                hi = lo + local_bs
                idx = order[lo:hi]
                batch = self._gather_batch(
                    self.train_episodes[idx],
                    self.train_ks[idx],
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
    ) -> Iterator[Dict[str, torch.Tensor]]:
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
                self.val_ks[idx],
                demos[lo:hi],
            )
