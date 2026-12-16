#!/usr/bin/env python3
"""GPU-Resident 4x4 Spatial-Grid DINOv2 (Stride-4) S5 Data Bank for LIBERO-Gen Spatial Combination.

Loads strictly S5 (369 eps) + Val (670 eps) = 1,039 episodes (`46,762` stride-4 frames = `2.24 GB`
fp16) sequentially from `caches/dinov2_reg_b14_s4_p4x4_liberogen/shards/combination_*_patches.npy`
directly into GPU VRAM (~5s load, zero disk IO during training, zero U95 actions or features).

100% aligned with `E31CombinationBank` (`pct=5`, `seed=42`) & `D01DINOv2CLSBank`:
  - Exact same 369 S5 episodes, exact K=8 cyclic same-task donor pool (`s5_split.json`),
    exact S5-fitted `ActionNormalizer`, exact `self_ratio = 0.025`, `seed = 42`.
  - Exact SAME 1,024 validation `(episode, t=4*k)` queries, SAME `val_cross_a`, SAME
    `val_wrong_demos`, SAME `val_seed = 12345` (because E31 Combination val is already stride-4!).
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
    COMBO_CLIP_CACHE_DIR,
    DEFAULT_SEED,
    DEFAULT_SELF_RATIO,
    DINO_DIM,
    DINOV2_S4_CACHE_DIR,
    NUM_CAMERAS,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d0_1.p4x4_policy import (
    CHUNK_FRAMES_S4,
    DINOV2_P4X4_CACHE_DIR,
    NUM_PATCHES_4X4,
)


class P4x4ShardIndex:
    """Indexes completed `4x4` spatial-patch shards from `caches/dinov2_reg_b14_s4_p4x4_liberogen`."""

    def __init__(
        self,
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
        benchmark: str = "combination",
    ):
        self.p4x4_cache_dir = Path(p4x4_cache_dir)
        self.benchmark = str(benchmark)
        manifest = json.loads((Path(s4_cache_dir) / "episodes_manifest.json").read_text())
        self.man_by_key = {
            (e["benchmark"], e["split"], e["task"], e["demo_key"]): e
            for e in manifest["episodes"]
            if e["benchmark"] == benchmark
        }
        self.records_by_gid: Dict[int, Dict[str, Any]] = {}
        self.test_by_task_demo: Dict[Tuple[str, str], Dict[str, Any]] = {}

        for mp in sorted((self.p4x4_cache_dir / "shards").glob(f"{benchmark}_*_meta.json")):
            sm = json.loads(mp.read_text())
            pf = sm["patches_file"]
            pp = self.p4x4_cache_dir / pf
            if not pp.is_file():
                continue
            expected_bytes = int(sm["sampled_frames"]) * NUM_CAMERAS * NUM_PATCHES_4X4 * DINO_DIM * 2
            if pp.stat().st_size < expected_bytes:
                continue
            for rec in sm["episodes"]:
                key = (rec["benchmark"], rec["split"], rec["task"], rec["demo_key"])
                me = self.man_by_key[key]
                assert int(me["orig_T"]) == int(rec["orig_T"]) and int(me["length"]) == int(rec["length"])
                r_norm = dict(rec)
                r_norm["ep_id"] = int(me["ep_id"])
                r_norm["patches_file"] = pf
                self.records_by_gid[int(me["ep_id"])] = r_norm
                if rec["split"] == "test":
                    t_name = str(rec["task"]).split("/")[-1]
                    self.test_by_task_demo[(t_name, str(rec["demo_key"]))] = r_norm

    def load_episodes_to_gpu(
        self,
        gids: List[int],
        *,
        device: torch.device,
    ) -> Tuple[torch.Tensor, Dict[int, Tuple[int, int]]]:
        ordered = sorted(
            set(int(g) for g in gids),
            key=lambda g: (self.records_by_gid[g]["patches_file"], int(self.records_by_gid[g]["offset"])),
        )
        total_frames = sum(int(self.records_by_gid[g]["length"]) for g in ordered)
        buf = torch.empty(
            (total_frames, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM),
            dtype=torch.float16,
            device=device,
        )
        by_shard: Dict[str, List[int]] = defaultdict(list)
        for g in ordered:
            by_shard[self.records_by_gid[g]["patches_file"]].append(g)

        loc: Dict[int, Tuple[int, int]] = {}
        cur = 0
        for pf, sgids in by_shard.items():
            mm = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
            idx = 0
            n_g = len(sgids)
            while idx < n_g:
                g0 = sgids[idx]
                r_off = int(self.records_by_gid[g0]["offset"])
                r_end = r_off + int(self.records_by_gid[g0]["length"])
                run_gs = [g0]
                idx += 1
                while idx < n_g:
                    gn = sgids[idx]
                    n_off = int(self.records_by_gid[gn]["offset"])
                    n_len = int(self.records_by_gid[gn]["length"])
                    if n_off == r_end and (n_off + n_len - r_off) <= 4096:
                        r_end = n_off + n_len
                        run_gs.append(gn)
                        idx += 1
                    else:
                        break
                span = r_end - r_off
                arr = np.array(mm[r_off:r_end], dtype=np.float16, copy=True)
                buf[cur : cur + span].copy_(torch.from_numpy(arr), non_blocking=False)
                for rg in run_gs:
                    rl = int(self.records_by_gid[rg]["length"])
                    loc[rg] = (cur, rl)
                    cur += rl
            del mm
        assert cur == total_frames
        return buf, loc


class D01P4x4S4Bank:
    """GPU-resident 4x4 DINOv2 (stride-4) Combination S5 bank."""

    def __init__(
        self,
        *,
        device: torch.device = torch.device("cuda"),
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        self_ratio: float = DEFAULT_SELF_RATIO,
        seed: int = DEFAULT_SEED,
    ):
        self.benchmark = "combination"
        self.device = device
        self.self_ratio = float(self_ratio)
        self.seed = int(seed)

        t0 = time.monotonic()
        bm_meta = load_benchmark_metadata_and_actions("combination")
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
        idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, benchmark="combination")
        self.s4_feats, loc_gid = idx.load_episodes_to_gpu(
            [self.ep_id_base + e for e in needed_eps], device=device
        )

        # Build per-episode lookup tensors (U95/test stay -1 / 0 -> physically unreachable)
        s4_offs = np.full(self.num_episodes, -1, dtype=np.int64)
        s4_lens = np.zeros(self.num_episodes, dtype=np.int32)
        chunk_lens = np.zeros(self.num_episodes, dtype=np.int32)
        ep_lens_20 = np.zeros(self.num_episodes, dtype=np.int32)
        act_offs_compact = np.full(self.num_episodes, -1, dtype=np.int64)

        total_act_frames = sum(int(ep_lengths_20hz[e]) for e in needed_eps)
        compact_actions = np.empty((total_act_frames, 10), dtype=np.float32)
        cur_a = 0
        for ep in needed_eps:
            off_s4, len_s4 = loc_gid[self.ep_id_base + ep]
            T20 = int(ep_lengths_20hz[ep])
            assert len_s4 == (T20 + TEMPORAL_STRIDE_S4 - 1) // TEMPORAL_STRIDE_S4
            s4_offs[ep] = off_s4
            s4_lens[ep] = len_s4
            chunk_lens[ep] = (len_s4 + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
            ep_lens_20[ep] = T20

            a_off = int(act_offsets_all[ep])
            ep_act = act_strict_all[a_off : a_off + T20]
            assert np.isfinite(ep_act).all()
            compact_actions[cur_a : cur_a + T20] = ep_act
            act_offs_compact[ep] = cur_a
            cur_a += T20

        self.s4_offsets = torch.from_numpy(s4_offs).to(device)
        self.s4_lengths = torch.from_numpy(s4_lens.astype(np.int64)).to(device)
        self.chunk_lengths = torch.from_numpy(chunk_lens.astype(np.int64)).to(device)
        self.ep_lengths_20hz = torch.from_numpy(ep_lens_20.astype(np.int64)).to(device)
        self.action_offsets = torch.from_numpy(act_offs_compact).to(device)
        self.actions_10d = torch.from_numpy(compact_actions).to(device)
        self._act_offs = torch.arange(ACTION_HORIZON, device=device, dtype=torch.long)
        self._chunk_f_offs = torch.arange(CHUNK_FRAMES_S4, device=device, dtype=torch.long)

        # Exact K=8 cyclic same-task S5 donor map matching E31 & D0_1 CLS
        s5_split = json.loads((COMBO_CLIP_CACHE_DIR / "s5_split.json").read_text())
        s5_by_task: Dict[str, List[int]] = s5_split["s5_by_task"]
        kept_set = set(self.kept_train_episode_ids)
        self.train_cross_donors: Dict[int, np.ndarray] = {}
        for _, ep_list in s5_by_task.items():
            ep_sorted = sorted(int(x) for x in ep_list)
            for q in ep_sorted:
                others = np.array([d for d in ep_sorted if d != q], dtype=np.int32)
                assert len(others) >= 1 and all(int(d) in kept_set for d in others)
                self.train_cross_donors[q] = cyclic_pad_to_k(others, k=8)

        # Stride-4 training starts on S5: `k` such that `4*k < max(1, T-1)`
        tr_ep_l, tr_k_l = [], []
        for ep in self.kept_train_episode_ids:
            T20 = int(ep_lengths_20hz[ep])
            fs = np.arange(0, max(1, T20 - 1), TEMPORAL_STRIDE_S4, dtype=np.int32)
            ks = (fs // TEMPORAL_STRIDE_S4).astype(np.int32)
            tr_ep_l.append(np.full(len(ks), ep, dtype=np.int32))
            tr_k_l.append(ks)
        self.train_episodes = np.concatenate(tr_ep_l)
        self.train_ks = np.concatenate(tr_k_l)

        # EXACT SAME Validation fold & pair assignments as E31 & D0_1 CLS (already stride-4!)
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

        vram_gb = (self.s4_feats.nbytes + self.actions_10d.nbytes) / 1e9
        print(
            f"[D0_1P4x4Bank:combination] Ready in {time.monotonic()-t0:.1f}s | "
            f"train_eps={len(self.kept_train_episode_ids)} s4_starts={len(self.train_episodes):,} | "
            f"val_eps={len(self.val_episode_ids)} val_starts={len(self._val_eval_order):,} | "
            f"GPU VRAM={vram_gb:.2f} GB",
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
        B = len(q_eps)
        dev = self.device
        q_ep_t = torch.from_numpy(q_eps.astype(np.int64)).to(dev, non_blocking=True)
        q_k_t = torch.from_numpy(q_ks.astype(np.int64)).to(dev, non_blocking=True)
        d_ep_t = torch.from_numpy(demo_eps.astype(np.int64)).to(dev, non_blocking=True)

        # 1. Query obs: `[max(0, k-1), k]` (i.e. `[t-4, t]`) -> (B, 2, 2, 16, 768)
        q_off = self.s4_offsets[q_ep_t]
        k_prev = (q_k_t - 1).clamp_min(0)
        obs_4x4 = torch.stack(
            [self.s4_feats[q_off + k_prev], self.s4_feats[q_off + q_k_t]], dim=1
        ).float()

        # 2. Demo chunks: M stride-16 chunks, each has 4 stride-4 frames `[4m..4m+3]`
        d_c_lens = self.chunk_lengths[d_ep_t]  # (B,)
        d_s4_lens = self.s4_lengths[d_ep_t]  # (B,)
        d_s4_offs = self.s4_offsets[d_ep_t]  # (B,)
        M_max = int(d_c_lens.max().item())

        m_pos = torch.arange(M_max, device=dev, dtype=torch.long)[None, :]  # (1, M_max)
        chunk_pad_mask = m_pos >= d_c_lens[:, None]  # (B, M_max)
        f_idx = m_pos[:, :, None] * CHUNK_FRAMES_S4 + self._chunk_f_offs[None, None, :]  # (B, M_max, 4)
        demo_frame_pad = f_idx >= d_s4_lens[:, None, None]  # (B, M_max, 4)
        safe_f = torch.minimum(f_idx, (d_s4_lens - 1)[:, None, None])
        demo_chunks = self.s4_feats[d_s4_offs[:, None, None] + safe_f].float()  # (B, M_max, 4, 2, 16, 768)
        demo_chunks = demo_chunks.masked_fill(demo_frame_pad[:, :, :, None, None, None], 0.0)

        # 3. GT 16-step 20Hz action chunk starting at `t = 4 * k`
        a_off = self.action_offsets[q_ep_t]
        q_len20 = self.ep_lengths_20hz[q_ep_t]
        t20 = q_k_t * TEMPORAL_STRIDE_S4
        a_steps = torch.minimum(t20[:, None] + self._act_offs[None, :], (q_len20 - 1)[:, None])
        actions_10d = self.actions_10d[a_off[:, None] + a_steps].float()

        return {
            "obs_4x4": obs_4x4,
            "demo_chunks": demo_chunks,
            "demo_frame_pad": demo_frame_pad,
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
        assert batch_size % world_size == 0, f"batch_size={batch_size} must be divisible by world_size={world_size}"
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
