#!/usr/bin/env python3
"""GPU-Resident Asymmetric S5 Data Bank for D5 (`16x16` Query + `4x4` / `32x768` Demo).

100% identical to `D2FrozenChunkS5Bank` in:
  - 5% S5 splits (Combination 369 eps / Goal Chain 700 eps)
  - K=8 cyclic same-task donor pools strictly inside S5
  - S5-fitted `ActionNormalizer`
  - Stride-4 train starts & deterministic epoch schedule (`[seed, pass_idx, 6262]`, `self_ratio=0.025`)
  - Exact 1,024 held-out validation queries (`vrng=12345`, `perm_rng=202630`, `val_seed=12345`)

Key features for D5:
  1. Loads shared dense 16x16 Query FP16 cache strictly for S5 + Val-1024 directly onto GPU VRAM
     (`14.90 GB` Combination / `33.79 GB` Goal Chain), zero CPU RAM pressure & zero disk IO.
  2. Supports BOTH Demo modes cleanly:
       - `demo_mode="chunk_32"` (`d5_e38b`, `d5_cell_reuse`, `d5_relation`): loads frozen
         `(M, 32, 768)` FP16 demo chunk latents onto GPU (`~0.58 GB` Combo / `~1.67 GB` Chain).
       - `demo_mode="raw_s4"` (`d5_base`): loads raw frozen 4x4 DINO `(L_s4, 2, 16, 768)` ->
         `(L_s4, 32, 768)` FP16 demo frames from `caches/dinov2_reg_b14_s4_p4x4_liberogen` onto GPU
         (`~2.30 GB` Combo / `~6.50 GB` Chain), preserving dual-camera spatial structure & frame order.
  3. Supports exact micro-batch slicing (`micro_batch_size`) of each `batch_size=256` global step
     so gradient accumulation is 100% mathematically equivalent to `batch_size=256`.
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
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex

from . import (
    ACTION_HORIZON,
    CHUNK_FRAMES_S4,
    COMBO_CLIP_CACHE_DIR,
    DEFAULT_SEED,
    DEFAULT_SELF_RATIO,
    DEFAULT_VAL_DDIM_SAMPLES,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    NUM_CAMERAS,
    NUM_PATCHES_16X16,
    NUM_SPATIAL_TOKENS,
    TEMPORAL_STRIDE_S4,
    query_cache_paths,
)


class D5AsymmetricS5Bank:
    """GPU-resident S5 bank pairing dense `16x16` query obs with frozen `chunk_32` or `raw_s4` demos."""

    def __init__(
        self,
        *,
        benchmark: str,
        demo_mode: str,
        chunk_cache_path: Optional[Path] = None,
        device: torch.device = torch.device("cuda"),
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        self_ratio: float = DEFAULT_SELF_RATIO,
        seed: int = DEFAULT_SEED,
    ):
        assert benchmark in ("combination", "chain"), f"Unsupported benchmark={benchmark!r}"
        assert demo_mode in ("chunk_32", "raw_s4"), f"Unsupported demo_mode={demo_mode!r}"
        self.benchmark = str(benchmark)
        self.demo_mode = str(demo_mode)
        self.chunk_cache_path = Path(chunk_cache_path) if chunk_cache_path is not None else None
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

        # 1. Load shared 16x16 Query FP16 cache strictly for S5 + Val-1024 directly onto GPU
        qpaths = query_cache_paths(benchmark)
        assert qpaths["feats"].is_file() and qpaths["meta"].is_file(), (
            f"Missing shared 16x16 Query cache for {benchmark}: run exp_d/d5/extract_query_16x16.py first!"
        )
        qmeta = json.loads(qpaths["meta"].read_text())
        q_arr = np.load(qpaths["feats"])  # sequential read into memory then move directly to GPU
        assert q_arr.dtype == np.float16 and q_arr.shape[1:] == (NUM_CAMERAS, NUM_PATCHES_16X16, DINO_DIM)
        self.q16_feats = torch.from_numpy(q_arr).to(device)
        del q_arr

        q_s5_offs = np.full(self.num_episodes, -1, dtype=np.int64)
        for rec in qmeta["s5_episodes"]:
            q_s5_offs[int(rec["local_ep"])] = int(rec["offset"])
        self.q_s5_offsets = torch.from_numpy(q_s5_offs).to(device)

        self._val_frame_row: Dict[Tuple[int, int], int] = {
            (int(r["local_ep"]), int(r["k_s4"])): int(r["row"]) for r in qmeta["val_frames"]
        }

        # 2. Load Demo features strictly for S5 + Val onto GPU
        demo_offs = np.full(self.num_episodes, -1, dtype=np.int64)
        demo_lens = np.zeros(self.num_episodes, dtype=np.int32)
        ep_lens_20 = np.zeros(self.num_episodes, dtype=np.int32)
        act_offs_compact = np.full(self.num_episodes, -1, dtype=np.int64)

        total_act_frames = sum(int(ep_lengths_20hz[e]) for e in needed_eps)
        compact_actions = np.empty((total_act_frames, 10), dtype=np.float32)

        if self.demo_mode == "chunk_32":
            assert self.chunk_cache_path is not None and self.chunk_cache_path.is_file(), (
                f"chunk_32 mode requires chunk_cache_path, got {self.chunk_cache_path}"
            )
            c_pl = torch.load(self.chunk_cache_path, map_location="cpu", weights_only=False)
            all_chunks: torch.Tensor = c_pl["chunk_latents"]  # (N_all, 32, 768) fp16
            assert all_chunks.shape[1:] == (NUM_SPATIAL_TOKENS, DINO_DIM)
            ep_chunk_spans: Dict[int, Tuple[int, int]] = c_pl["ep_chunk_spans"]

            total_steps = sum(int(ep_chunk_spans[self.ep_id_base + e][1]) for e in needed_eps)
            compact_demo = torch.empty((total_steps, NUM_SPATIAL_TOKENS, DINO_DIM), dtype=torch.float16)

            cur_d = 0
            cur_a = 0
            for ep in needed_eps:
                gid = self.ep_id_base + ep
                T20 = int(ep_lengths_20hz[ep])
                len_s4 = (T20 + TEMPORAL_STRIDE_S4 - 1) // TEMPORAL_STRIDE_S4
                exp_m = (len_s4 + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
                c_off_src, c_len_src = ep_chunk_spans[gid]
                assert int(c_len_src) == exp_m, f"Chunk len mismatch ep={ep}: {c_len_src} != {exp_m}"
                compact_demo[cur_d : cur_d + exp_m] = all_chunks[c_off_src : c_off_src + exp_m]
                demo_offs[ep] = cur_d
                demo_lens[ep] = exp_m
                cur_d += exp_m

                ep_lens_20[ep] = T20
                a_off = int(act_offsets_all[ep])
                ep_act = act_strict_all[a_off : a_off + T20]
                assert np.isfinite(ep_act).all(), f"Anti-leakage check failed: NaN action in ep {ep}"
                compact_actions[cur_a : cur_a + T20] = ep_act
                act_offs_compact[ep] = cur_a
                cur_a += T20
            del c_pl, all_chunks
            self.demo_feats = compact_demo.to(device)  # (total_chunks, 32, 768) fp16
        else:
            # `raw_s4`: load raw frozen 4x4 DINO stride-4 frames `(total_s4, 2, 16, 768) -> (total_s4, 32, 768)`
            idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, benchmark=benchmark)
            s4_buf, loc_gid = idx.load_episodes_to_gpu(
                [self.ep_id_base + e for e in needed_eps], device=device
            )
            self.demo_feats = s4_buf.reshape(-1, NUM_SPATIAL_TOKENS, DINO_DIM)  # (total_s4, 32, 768) fp16
            cur_a = 0
            for ep in needed_eps:
                gid = self.ep_id_base + ep
                off_s4, len_s4 = loc_gid[gid]
                T20 = int(ep_lengths_20hz[ep])
                assert len_s4 == (T20 + TEMPORAL_STRIDE_S4 - 1) // TEMPORAL_STRIDE_S4
                demo_offs[ep] = off_s4
                demo_lens[ep] = len_s4
                ep_lens_20[ep] = T20
                a_off = int(act_offsets_all[ep])
                ep_act = act_strict_all[a_off : a_off + T20]
                assert np.isfinite(ep_act).all(), f"Anti-leakage check failed: NaN action in ep {ep}"
                compact_actions[cur_a : cur_a + T20] = ep_act
                act_offs_compact[ep] = cur_a
                cur_a += T20

        self.demo_offsets = torch.from_numpy(demo_offs).to(device)
        self.demo_lengths = torch.from_numpy(demo_lens.astype(np.int64)).to(device)
        self.ep_lengths_20hz = torch.from_numpy(ep_lens_20.astype(np.int64)).to(device)
        self.action_offsets = torch.from_numpy(act_offs_compact).to(device)
        self.actions_10d = torch.from_numpy(compact_actions).to(device)
        self._act_offs = torch.arange(ACTION_HORIZON, device=device, dtype=torch.long)

        # Record demo token statistics across S5 episodes
        s5_dlens = [int(demo_lens[e]) for e in self.kept_train_episode_ids]
        self.demo_stats: Dict[str, Any] = {
            "demo_mode": self.demo_mode,
            "tokens_per_step": NUM_SPATIAL_TOKENS,
            "s5_min_steps": int(min(s5_dlens)),
            "s5_median_steps": int(np.median(s5_dlens)),
            "s5_mean_steps": round(float(np.mean(s5_dlens)), 2),
            "s5_max_steps": int(max(s5_dlens)),
            "s5_median_tokens": int(np.median(s5_dlens)) * NUM_SPATIAL_TOKENS,
            "s5_mean_tokens": round(float(np.mean(s5_dlens)) * NUM_SPATIAL_TOKENS, 1),
            "s5_max_tokens": int(max(s5_dlens)) * NUM_SPATIAL_TOKENS,
        }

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

        # 4. Exact stride-4 train & val starts matching D2 / D3 / D4.4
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

        # Verify all 1,024 val queries are present in the shared 16x16 Query cache
        n_check = min(DEFAULT_VAL_DDIM_SAMPLES, len(self._val_eval_order))
        for idx_v in self._val_eval_order[:n_check]:
            ep = int(self.val_episodes[idx_v])
            k = int(self.val_ks[idx_v])
            assert (ep, max(0, k - 1)) in self._val_frame_row
            assert (ep, k) in self._val_frame_row

        vram_gb = (self.q16_feats.nbytes + self.demo_feats.nbytes + self.actions_10d.nbytes) / 1e9
        print(
            f"[D5Bank:{benchmark}/{self.demo_mode}] Ready in {time.monotonic()-t0:.1f}s | "
            f"train_eps={len(self.kept_train_episode_ids)} s4_starts={len(self.train_episodes):,} | "
            f"val_starts={len(self._val_eval_order):,} (16x16 cached: {n_check}) | "
            f"q16={self.q16_feats.nbytes/1e9:.2f} GB, demo={self.demo_feats.nbytes/1e9:.2f} GB "
            f"(steps={self.demo_stats['s5_min_steps']}..{self.demo_stats['s5_max_steps']}, "
            f"med_tok={self.demo_stats['s5_median_tokens']}) | total VRAM={vram_gb:.2f} GB",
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
        *,
        is_val: bool = False,
    ) -> Dict[str, torch.Tensor]:
        dev = self.device
        q_ep_t = torch.from_numpy(q_eps.astype(np.int64)).to(dev, non_blocking=True)
        q_k_t = torch.from_numpy(q_ks.astype(np.int64)).to(dev, non_blocking=True)
        d_ep_t = torch.from_numpy(demo_eps.astype(np.int64)).to(dev, non_blocking=True)

        if not is_val:
            q_off = self.q_s5_offsets[q_ep_t]
            k_prev = (q_k_t - 1).clamp_min(0)
            obs_16x16 = torch.stack(
                [self.q16_feats[q_off + k_prev], self.q16_feats[q_off + q_k_t]], dim=1
            ).float()
        else:
            prev_rows = np.array(
                [self._val_frame_row[(int(e), max(0, int(k) - 1))] for e, k in zip(q_eps, q_ks)],
                dtype=np.int64,
            )
            curr_rows = np.array(
                [self._val_frame_row[(int(e), int(k))] for e, k in zip(q_eps, q_ks)],
                dtype=np.int64,
            )
            r_prev = torch.from_numpy(prev_rows).to(dev, non_blocking=True)
            r_curr = torch.from_numpy(curr_rows).to(dev, non_blocking=True)
            obs_16x16 = torch.stack([self.q16_feats[r_prev], self.q16_feats[r_curr]], dim=1).float()

        d_offs = self.demo_offsets[d_ep_t]
        d_lens = self.demo_lengths[d_ep_t]
        T_max = int(d_lens.max().item())
        t_pos = torch.arange(T_max, device=dev, dtype=torch.long)[None, :]
        demo_pad_mask = t_pos >= d_lens[:, None]
        safe_t = torch.minimum(t_pos, (d_lens - 1)[:, None])
        precomputed_demo_768 = self.demo_feats[d_offs[:, None] + safe_t].float()
        precomputed_demo_768 = precomputed_demo_768.masked_fill(
            demo_pad_mask[:, :, None, None], 0.0
        )

        a_off = self.action_offsets[q_ep_t]
        q_len20 = self.ep_lengths_20hz[q_ep_t]
        t20 = q_k_t * TEMPORAL_STRIDE_S4
        a_steps = torch.minimum(t20[:, None] + self._act_offs[None, :], (q_len20 - 1)[:, None])
        actions_10d = self.actions_10d[a_off[:, None] + a_steps].float()

        return {
            "obs_16x16": obs_16x16,
            "precomputed_demo_768": precomputed_demo_768,
            "demo_pad_mask": demo_pad_mask,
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

    def iter_fixed_step_microbatches(
        self,
        total_steps: int,
        batch_size: int,
        micro_batch_size: Optional[int] = None,
    ) -> Iterator[Tuple[int, int, List[Dict[str, torch.Tensor]]]]:
        """Yield `(step, pass_idx, [micro_batch_0, ...])` with exact global `batch_size` slicing."""
        mbs = int(micro_batch_size) if micro_batch_size is not None else int(batch_size)
        assert batch_size % mbs == 0, f"batch_size={batch_size} must be divisible by micro_batch_size={mbs}"
        n_accum = batch_size // mbs

        step = 0
        pass_idx = 0
        while step < total_steps:
            order, demos, _ = self.sample_epoch_schedule(pass_idx)
            n = len(order)
            n_full = n // batch_size
            for b in range(n_full):
                if step >= total_steps:
                    break
                base = b * batch_size
                micro_batches: List[Dict[str, torch.Tensor]] = []
                for m in range(n_accum):
                    lo = base + m * mbs
                    hi = lo + mbs
                    idx = order[lo:hi]
                    micro_batches.append(
                        self._gather_batch(
                            self.train_episodes[idx],
                            self.train_ks[idx],
                            demos[lo:hi],
                            is_val=False,
                        )
                    )
                step += 1
                yield step, pass_idx, micro_batches
            pass_idx += 1

    def iter_val_batches(
        self,
        mode: str,
        batch_size: int,
        *,
        max_samples: Optional[int] = None,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        valid_idx = self._val_eval_order
        max_s = DEFAULT_VAL_DDIM_SAMPLES if max_samples is None else int(max_samples)
        valid_idx = valid_idx[: min(max_s, len(valid_idx))]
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
                is_val=True,
            )
