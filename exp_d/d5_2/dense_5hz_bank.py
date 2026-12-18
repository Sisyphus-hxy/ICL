#!/usr/bin/env python3
"""5Hz Sliding-Window Encoder Export & GPU-Resident S5 Data Bank (`exp_d/d5_2/dense_5hz_bank.py`).

Enables strictly matched 5Hz (`1,472` med tokens) vs 1.25Hz (`384` med tokens) controlled comparison
between raw 4x4 DINO (`Base`) and frozen Reuse Behavior Encoders (`D3-CellReuse`, `D4.3-Unified`)
with ZERO re-pretraining:
  - `base_1_25hz`    : 4-frame mean-pooled raw 4x4 DINO `(M, 32, 768)` (1.25Hz, 384 med tokens)
  - `enc_5hz`        : sliding-window frozen encoder `[z_ctx, z_op]` `(L_s4, 32, 768)` (5Hz, 1,472 med tokens)
  - `enc_5hz_rawctx` : `[raw_dino_5hz (768D), z_op_5hz (384D)]` `(L_s4, 32, 1152)` (5Hz, 1,472 med tokens)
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
from e5.train import atomic_torch_save
from e24.donor_tables import cyclic_pad_to_k

from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2.eval_cl import load_frozen_d2_encoder
from exp_d.d3.model import load_frozen_d3_encoder

from exp_d.d5_2 import (
    ACTION_HORIZON,
    CHUNK_FRAMES_S4,
    COMBO_CLIP_CACHE_DIR,
    D52_OUTPUT_DIR,
    DEFAULT_SEED,
    DEFAULT_SELF_RATIO,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    MODEL_SPECS,
    NUM_SPATIAL_TOKENS,
    TEMPORAL_STRIDE_S4,
)

DENSE_5HZ_CACHE_DIR = D52_OUTPUT_DIR / "cache_5hz"


@torch.inference_mode()
def encode_s4_episode_to_5hz(
    encoder: torch.nn.Module,
    encoder_kind: str,
    s4_feats: torch.Tensor,
    *,
    batch_windows: int = 256,
    use_bf16: bool = True,
) -> torch.Tensor:
    """Sliding-window encode `(L_s4, 2, 16, 768)` -> `(L_s4, 32, 768)` at 5Hz (stride=1 in s4 frames).

    At every `t = 4m`, window `[4m, 4m+1, 4m+2, 4m+3]` matches `encode_s4_episode_to_chunks` bit-for-bit!
    """
    ln = int(s4_feats.shape[0])
    base_c = torch.arange(ln, dtype=torch.long)[:, None] + torch.arange(CHUNK_FRAMES_S4, dtype=torch.long)[None, :]
    safe_c = base_c.clamp_max(ln - 1)

    if encoder_kind == "d2":
        dev = next(encoder.parameters()).device
        amp_ctx = (
            torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
            if (use_bf16 and dev.type == "cuda")
            else torch.autocast(device_type="cpu", enabled=False)
        )
        outs: List[torch.Tensor] = []
        for s in range(0, ln, batch_windows):
            e = min(s + batch_windows, ln)
            win = s4_feats[safe_c[s:e]].to(device=dev, dtype=torch.float32)
            with amp_ctx:
                out = encoder.forward(win)
            outs.append(out.float())
        return torch.cat(outs, dim=0).contiguous()

    if encoder_kind == "d3":
        dev = next(encoder.local_encoder.parameters()).device
        safe_f = (base_c + CHUNK_FRAMES_S4).clamp_max(ln - 1)
        outs = []
        for s in range(0, ln, batch_windows):
            e = min(s + batch_windows, ln)
            wc = s4_feats[safe_c[s:e]].to(device=dev, dtype=torch.float32)
            wf = (
                s4_feats[safe_f[s:e]].to(device=dev, dtype=torch.float32)
                if getattr(encoder, "active_cell_reuse", False)
                else None
            )
            res = encoder.forward_chunks(wc, wf)
            outs.append(res["b_full"].float())
        return torch.cat(outs, dim=0).contiguous()

    raise ValueError(f"Unsupported encoder_kind={encoder_kind!r}")


def pool_s4_episode_to_1_25hz(s4_feats: torch.Tensor) -> torch.Tensor:
    """Mean-pool 4 consecutive s4 frames -> `(M, 32, 768)` matching exact 1.25Hz chunk count."""
    ln = int(s4_feats.shape[0])
    m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
    base = torch.arange(m, dtype=torch.long)[:, None] * CHUNK_FRAMES_S4 + torch.arange(
        CHUNK_FRAMES_S4, dtype=torch.long
    )[None, :]
    safe = base.clamp_max(ln - 1)
    # (M, 4, 2, 16, 768) -> mean over dim=1 -> (M, 32, 768)
    pooled = s4_feats[safe].float().mean(dim=1).reshape(m, NUM_SPATIAL_TOKENS, DINO_DIM)
    return pooled


def cache_5hz_path(encoder_key: str, benchmark: str) -> Path:
    return DENSE_5HZ_CACHE_DIR / f"{encoder_key}_{benchmark}_s5val_5hz_32x768.pt"


@torch.inference_mode()
def ensure_5hz_cache(
    encoder_key: str,
    benchmark: str,
    *,
    device: torch.device,
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
) -> Path:
    """Export (or reuse existing) 5Hz sliding-window `(total_s4, 32, 768)` FP16 cache for S5+Val episodes."""
    out_path = cache_5hz_path(encoder_key, benchmark)
    if out_path.is_file():
        return out_path

    DENSE_5HZ_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    spec = MODEL_SPECS[encoder_key]
    enc_kind = spec["encoder_kind"]
    enc_ckpt = spec["encoder_ckpt"]
    assert enc_kind in ("d2", "d3") and enc_ckpt is not None

    t0 = time.monotonic()
    bm_meta = load_benchmark_metadata_and_actions(benchmark)
    ep_id_base = int(bm_meta["ep_id_base"])
    needed_eps = sorted(set(bm_meta["s5_local_eps"]) | set(bm_meta["val_local_eps"]))

    idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, benchmark=benchmark)
    s4_feats, loc_gid = idx.load_episodes_to_gpu(
        [ep_id_base + e for e in needed_eps], device=torch.device("cpu")
    )

    if enc_kind == "d2":
        encoder = load_frozen_d2_encoder(enc_ckpt, device=device)
    else:
        encoder, _ = load_frozen_d3_encoder(enc_ckpt, device=device)

    total_s4 = int(s4_feats.shape[0])
    out_buf = torch.empty((total_s4, NUM_SPATIAL_TOKENS, DINO_DIM), dtype=torch.float16)
    ep_spans: Dict[int, Tuple[int, int]] = {}
    for ei, ep in enumerate(needed_eps):
        gid = ep_id_base + ep
        off, ln = loc_gid[gid]
        ep_s4 = s4_feats[off : off + ln]
        enc_5hz = encode_s4_episode_to_5hz(encoder, enc_kind, ep_s4, batch_windows=256, use_bf16=True)
        out_buf[off : off + ln] = enc_5hz.half().cpu()
        ep_spans[gid] = (int(off), int(ln))
        if (ei + 1) % 200 == 0 or (ei + 1) == len(needed_eps):
            print(
                f"[Export5Hz:{encoder_key}/{benchmark}] {ei+1}/{len(needed_eps)} eps ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    del encoder, s4_feats
    if device.type == "cuda":
        torch.cuda.empty_cache()

    atomic_torch_save(
        {
            "encoder_key": encoder_key,
            "benchmark": benchmark,
            "encoder_ckpt": str(enc_ckpt),
            "feats_5hz": out_buf,
            "ep_spans": ep_spans,
        },
        out_path,
    )
    print(
        f"[Export5Hz DONE] Saved {out_path} ({out_buf.nbytes/1e9:.2f} GB) in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return out_path


class Dense5HzS5Bank:
    """GPU-resident S5 bank supporting `base_1_25hz`, `enc_5hz`, and `enc_5hz_rawctx`."""

    def __init__(
        self,
        *,
        benchmark: str,
        arm_mode: str,
        encoder_key: Optional[str] = None,
        device: torch.device = torch.device("cuda:0"),
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        self_ratio: float = DEFAULT_SELF_RATIO,
        seed: int = DEFAULT_SEED,
    ):
        assert benchmark in ("combination", "chain")
        assert arm_mode in ("base_1_25hz", "enc_5hz", "enc_5hz_rawctx")
        self.benchmark = str(benchmark)
        self.arm_mode = str(arm_mode)
        self.encoder_key = encoder_key
        self.device = device
        self.self_ratio = float(self_ratio)
        self.seed = int(seed)
        self.demo_in_dim = 1152 if arm_mode == "enc_5hz_rawctx" else DINO_DIM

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

        # 1. Load raw 4x4 query features onto GPU
        idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, benchmark=benchmark)
        self.s4_feats, loc_gid = idx.load_episodes_to_gpu(
            [self.ep_id_base + e for e in needed_eps], device=device
        )  # (total_s4, 2, 16, 768) fp16

        s4_offs = np.full(self.num_episodes, -1, dtype=np.int64)
        s4_lens = np.zeros(self.num_episodes, dtype=np.int32)
        demo_offs = np.full(self.num_episodes, -1, dtype=np.int64)
        demo_lens = np.zeros(self.num_episodes, dtype=np.int32)
        ep_lens_20 = np.zeros(self.num_episodes, dtype=np.int32)
        act_offs_compact = np.full(self.num_episodes, -1, dtype=np.int64)

        total_act_frames = sum(int(ep_lengths_20hz[e]) for e in needed_eps)
        compact_actions = np.empty((total_act_frames, 10), dtype=np.float32)

        if arm_mode == "base_1_25hz":
            total_chunks = sum(
                (int(loc_gid[self.ep_id_base + e][1]) + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
                for e in needed_eps
            )
            demo_buf = torch.empty((total_chunks, NUM_SPATIAL_TOKENS, DINO_DIM), dtype=torch.float16, device=device)
            cur_d = 0
            cur_a = 0
            for ep in needed_eps:
                gid = self.ep_id_base + ep
                off_s4, len_s4 = loc_gid[gid]
                T20 = int(ep_lengths_20hz[ep])
                pooled = pool_s4_episode_to_1_25hz(self.s4_feats[off_s4 : off_s4 + len_s4])
                m = int(pooled.shape[0])
                demo_buf[cur_d : cur_d + m] = pooled.half()
                s4_offs[ep] = off_s4
                s4_lens[ep] = len_s4
                demo_offs[ep] = cur_d
                demo_lens[ep] = m
                cur_d += m
                ep_lens_20[ep] = T20
                a_off = int(act_offsets_all[ep])
                compact_actions[cur_a : cur_a + T20] = act_strict_all[a_off : a_off + T20]
                act_offs_compact[ep] = cur_a
                cur_a += T20
            self.demo_feats = demo_buf
            self.z_op_5hz = None
        else:
            assert encoder_key is not None
            cpath = ensure_5hz_cache(encoder_key, benchmark, device=device, p4x4_cache_dir=p4x4_cache_dir)
            pl = torch.load(cpath, map_location="cpu", weights_only=False)
            feats_5hz_cpu: torch.Tensor = pl["feats_5hz"]  # (total_s4, 32, 768) fp16
            ep_spans: Dict[int, Tuple[int, int]] = pl["ep_spans"]

            if arm_mode == "enc_5hz":
                self.demo_feats = feats_5hz_cpu.to(device)
                self.z_op_5hz = None
            else:
                # Keep only z_op (second 384D) on GPU; concat with shared self.s4_feats on the fly!
                self.demo_feats = None
                self.z_op_5hz = feats_5hz_cpu[:, :, DINO_DIM // 2 :].contiguous().to(device)
            del pl, feats_5hz_cpu

            cur_a = 0
            for ep in needed_eps:
                gid = self.ep_id_base + ep
                off_s4, len_s4 = loc_gid[gid]
                off_e, len_e = ep_spans[gid]
                assert off_s4 == off_e and len_s4 == len_e, f"Span mismatch gid={gid}"
                T20 = int(ep_lengths_20hz[ep])
                s4_offs[ep] = off_s4
                s4_lens[ep] = len_s4
                demo_offs[ep] = off_e
                demo_lens[ep] = len_e
                ep_lens_20[ep] = T20
                a_off = int(act_offsets_all[ep])
                compact_actions[cur_a : cur_a + T20] = act_strict_all[a_off : a_off + T20]
                act_offs_compact[ep] = cur_a
                cur_a += T20

        self.s4_offsets = torch.from_numpy(s4_offs).to(device)
        self.s4_lengths = torch.from_numpy(s4_lens.astype(np.int64)).to(device)
        self.demo_offsets = torch.from_numpy(demo_offs).to(device)
        self.demo_lengths = torch.from_numpy(demo_lens.astype(np.int64)).to(device)
        self.ep_lengths_20hz = torch.from_numpy(ep_lens_20.astype(np.int64)).to(device)
        self.action_offsets = torch.from_numpy(act_offs_compact).to(device)
        self.actions_10d = torch.from_numpy(compact_actions).to(device)
        self._act_offs = torch.arange(ACTION_HORIZON, device=device, dtype=torch.long)

        s5_dlens = [int(demo_lens[e]) for e in self.kept_train_episode_ids]
        self.demo_stats = {
            "arm_mode": arm_mode,
            "encoder_key": encoder_key,
            "demo_in_dim": self.demo_in_dim,
            "s5_min_steps": int(min(s5_dlens)),
            "s5_median_steps": int(np.median(s5_dlens)),
            "s5_max_steps": int(max(s5_dlens)),
            "s5_median_tokens": int(np.median(s5_dlens)) * NUM_SPATIAL_TOKENS,
        }

        # Exact K=8 cyclic same-task S5 donor pool
        kept_set = set(self.kept_train_episode_ids)
        self.train_cross_donors: Dict[int, np.ndarray] = {}
        if benchmark == "combination":
            s5_split = json.loads((COMBO_CLIP_CACHE_DIR / "s5_split.json").read_text())
            for _, ep_list in s5_split["s5_by_task"].items():
                ep_sorted = sorted(int(x) for x in ep_list)
                for q in ep_sorted:
                    others = np.array([d for d in ep_sorted if d != q], dtype=np.int32)
                    self.train_cross_donors[q] = cyclic_pad_to_k(others, k=8)
        else:
            by_task_s5: Dict[str, List[int]] = defaultdict(list)
            for ep in sorted(kept_set):
                by_task_s5[self.episodes[ep]["task"]].append(ep)
            for _, ep_list in by_task_s5.items():
                ep_sorted = sorted(int(x) for x in ep_list)
                for q in ep_sorted:
                    others = np.array([d for d in ep_sorted if d != q], dtype=np.int32)
                    self.train_cross_donors[q] = cyclic_pad_to_k(others, k=8)

        # Exact stride-4 train & val starts matching D2 / D5.2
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

        extra_bytes = (
            self.demo_feats.nbytes if self.demo_feats is not None else self.z_op_5hz.nbytes
        )
        vram_gb = (self.s4_feats.nbytes + extra_bytes + self.actions_10d.nbytes) / 1e9
        print(
            f"[Dense5HzBank:{benchmark}/{arm_mode}/{encoder_key}] Ready in {time.monotonic()-t0:.1f}s | "
            f"med_steps={self.demo_stats['s5_median_steps']} (med_tok={self.demo_stats['s5_median_tokens']}) | "
            f"dim={self.demo_in_dim} | VRAM={vram_gb:.2f} GB",
            flush=True,
        )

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

        d_offs = self.demo_offsets[d_ep_t]
        d_lens = self.demo_lengths[d_ep_t]
        L_max = int(d_lens.max().item())
        s_pos = torch.arange(L_max, device=dev, dtype=torch.long)[None, :]
        chunk_pad_mask = s_pos >= d_lens[:, None]
        safe_s = torch.minimum(s_pos, (d_lens - 1)[:, None])
        gather_idx = d_offs[:, None] + safe_s

        if self.arm_mode == "enc_5hz_rawctx":
            raw_d = self.s4_feats[gather_idx].reshape(len(q_eps), L_max, NUM_SPATIAL_TOKENS, DINO_DIM).float()
            z_op = self.z_op_5hz[gather_idx].float()
            demo_in = torch.cat([raw_d, z_op], dim=-1)
        else:
            demo_in = self.demo_feats[gather_idx].float()
        demo_in = demo_in.masked_fill(chunk_pad_mask[:, :, None, None], 0.0)

        a_off = self.action_offsets[q_ep_t]
        q_len20 = self.ep_lengths_20hz[q_ep_t]
        t20 = q_k_t * TEMPORAL_STRIDE_S4
        a_steps = torch.minimum(t20[:, None] + self._act_offs[None, :], (q_len20 - 1)[:, None])
        actions_10d = self.actions_10d[a_off[:, None] + a_steps].float()

        return {
            "obs_4x4": obs_4x4,
            "precomputed_demo_768": demo_in,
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
    ) -> Iterator[Tuple[int, int, Dict[str, torch.Tensor]]]:
        step = 0
        pass_idx = 0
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
