#!/usr/bin/env python3
"""E42 `Latent-Reuse ICL`: Pure Latent-Space Cross-Demo Reuse with STRICTLY 5% S5 Action Supervision.

ZERO IDM! ZERO U95 pseudo-actions! ZERO U95 GT actions! ZERO task-name parsing!
100% unmodified `156.1M X_Res_Vis` (`BEHAVIOR_STRIDE = 16`, exact `24,000` Combo / `32,178` Chain steps).

Core Scientific Insight:
  In standard 5% downstream ICL (`E29/E30/E34/E41`), ALL 46.7M parameters of the In-Context Demo
  Reader (`CrossAttnBehaviorReader` + `ResidualTransformer`) are trained ONLY on the 5% labeled
  episodes (`369` Combo / `700` Chain), causing severe overfitting to seen task combinations and
  wasting 95% of the unlabeled videos even though predicting the frozen encoder's own behavior
  latent `z_self = E_reuse(V_{t:t+16}^Q)` from `(h_q, D_demo)` requires ZERO ACTION LABELS!

Two-Stage Pure Latent-Space Paradigm:
  - Stage 1 (`Unlabeled Latent-ICL Pretraining`, ZERO ACTIONS):
      Trains `Reader + SpatialAdapter` (`f_ICL(h_q, h_mem, b_mem) -> z_hat_norm`) across 100%
      unlabeled training RGB videos to predict frozen `z_self_norm = normalize(E_reuse(V_{t:t+16}^Q))`,
      using dataset-agnostic `z_op` Behavioral-Phase Context Splicing (`BP-Splice`: aligns active
      anchor `m* = argmax cos(z_op(q), z_op(d_same, m))` and replaces only the inactive half with
      a random training episode `d_other`, zero task-name parsing!).
  - Stage 2 (`Strictly 5% S5-Only Action Grounding`, ZERO U95 ACTIONS):
      Initializes `X_Res_Vis` from Stage 1 `(Reader + Adapter)` and trains the Action Decoder
      STRICTLY on the 5% `S5` GT action episodes (`369` Combo / `700` Chain). To prevent the
      46.7M `Reader + Adapter` from catastrophically forgetting its 100%-video latent alignment
      when finetuned on 5% `S5`:
        1. `Reader + Adapter` uses anchored learning rate `lr_icl = icl_lr_mult * lr` (or frozen if `0.0`).
        2. Optional unlabeled `U95` latent-only alignment regularization `L_align(z_hat, z_self)`
           (strictly ZERO U95 actions; Action Decoder NEVER receives any U95 sample!).
        3. Optional `z_self_dec_prob` on the SAME 5% `S5` episodes: occasionally feeds the frozen
           encoder's own `z_self_norm` directly into the Action Decoder (with `vis_skip_drop`) so
           the 5% decoder learns a clean, shortcut-free `z -> a` map over the Reuse latent manifold.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.actions import ActionNormalizer
from e5.diffusion import EMAModel
from e5.train import atomic_write_json, seed_everything
from e7.train import get_cosine_schedule_with_min_ratio
from e9 import DEFAULT_DENSE_CACHE_DIR
from e20.encoders import compute_mem_b_and_latent_stats
from e20.policy import compute_fair_alignment_loss
from e21 import ARCH_REGISTRY, EMBED_DIM, NUM_QUERY_TOKENS
from e21.policy import build_e21_policy
from e21.train import evaluate_offline_validation
from e22 import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_DROPOUT,
    DEFAULT_EMA_DECAY,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR,
    DEFAULT_MIN_LR,
    DEFAULT_SELF_RATIO,
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
)
from e22.subsets import SUBSET_MANIFEST_PATH
from e22.train import _save_e22_checkpoint
from e29.train_downstream import load_frozen_e29_local_encoder
from e30 import ACTION_HORIZON, BEHAVIOR_STRIDE, LOCAL_WINDOW_LEN
from e30.cache_combination import COMBO_CACHE_DIR

from e42 import ENCODER_CKPTS, REPO_ROOT, ensure_dirs

E5_CACHE_DIR = REPO_ROOT / "e5" / "outputs" / "cache"
OP_DIM = 384


class StrictS5LatentICLBank:
    """GPU-resident bank with HARD anti-leakage: ALL U95 actions are physically NaN & discarded."""

    def __init__(
        self,
        *,
        benchmark: str,
        encoder: nn.Module,
        device: torch.device,
        self_ratio: float = 0.025,
        splice_prob: float = 0.50,
        task_balanced_s5: bool = False,
        use_official_query_frames: bool = True,
        seed: int = 42,
        use_bf16: bool = True,
    ):
        assert benchmark in ("combination", "chain")
        self.benchmark = benchmark
        self.device = device
        self.self_ratio = float(self_ratio)
        self.splice_prob = float(splice_prob)
        self.task_balanced_s5 = bool(task_balanced_s5)
        self._encoder = encoder
        self._use_bf16 = use_bf16

        t0 = time.monotonic()
        if benchmark == "combination":
            self.episodes = json.loads((COMBO_CACHE_DIR / "episodes.json").read_text())
            s5_meta = json.loads((COMBO_CACHE_DIR / "s5_split.json").read_text())
            s5_eps = sorted(int(x) for x in s5_meta["s5_episode_ids"])
            ff_np = np.load(COMBO_CACHE_DIR / "frame_features.npy", allow_pickle=False)
            fo_np = np.load(COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
            el_np = np.load(COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int32)
            act_disk = np.load(COMBO_CACHE_DIR / "actions_10d.npy", allow_pickle=False).astype(np.float32)
            ns = torch.load(COMBO_CACHE_DIR / "action_normalizer.pt", map_location="cpu", weights_only=True)
            qf_nums = None
            qf_offs = None
        else:
            self.episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
            manifest = json.loads(SUBSET_MANIFEST_PATH.read_text())
            s5_eps = sorted(int(x) for x in manifest["budgets"]["pct005"]["episode_indices"])
            ff_np = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", allow_pickle=False)
            fo_np = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
            el_np = np.load(DEFAULT_DENSE_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int32)
            act_disk = np.load(E5_CACHE_DIR / "actions_10d.npy", allow_pickle=False).astype(np.float32)
            ns = torch.load(E5_CACHE_DIR / "action_normalizer.pt", map_location="cpu", weights_only=True)
            if use_official_query_frames:
                qf_nums = np.load(E5_CACHE_DIR / "query_frame_nums.npy", allow_pickle=False).astype(np.int32)
                qf_offs = np.load(E5_CACHE_DIR / "query_ep_offsets.npy", allow_pickle=False).astype(np.int64)
            else:
                qf_nums = None
                qf_offs = None

        self.action_normalizer = ActionNormalizer(scale=ns["scale"], offset=ns["offset"])
        self.num_episodes = len(self.episodes)
        self.ep_lengths_np = el_np
        self.frame_offsets_np = fo_np

        s5_set = set(s5_eps)
        train_eps = [i for i, e in enumerate(self.episodes) if e["fold"] == "train"]
        u95_eps = [i for i in train_eps if i not in s5_set]
        val_eps = [i for i, e in enumerate(self.episodes) if e["fold"] == "val"]
        assert s5_set.issubset(set(train_eps)) and not (set(train_eps) & set(val_eps))
        self.s5_eps = s5_eps
        self.u95_eps = u95_eps
        self.train_eps_np = np.asarray(train_eps, dtype=np.int32)
        self.val_eps = val_eps

        # HARD ANTI-LEAKAGE: ONLY S5 (5%) & read-only Val actions exist; ALL U95 actions are NaN!
        act_strict = np.full_like(act_disk, np.nan, dtype=np.float32)
        for ep in s5_eps:
            off, ln = int(fo_np[ep]), int(el_np[ep])
            act_strict[off : off + ln] = act_disk[off : off + ln]
        for ep in val_eps:
            off, ln = int(fo_np[ep]), int(el_np[ep])
            act_strict[off : off + ln] = act_disk[off : off + ln]
        del act_disk  # Physically discard U95 GT actions forever!

        # Verify U95 actions are 100% NaN
        for ep in u95_eps[:10]:
            off, ln = int(fo_np[ep]), int(el_np[ep])
            assert np.isnan(act_strict[off : off + ln]).all(), "U95 actions must be NaN!"

        # Exact standard `BEHAVIOR_STRIDE = 16` anchors
        mem_anchor_eps_l, mem_anchor_steps_l = [], []
        mem_lengths_np = np.empty(self.num_episodes, dtype=np.int32)
        for ei in range(self.num_episodes):
            T = int(el_np[ei])
            steps = np.arange(0, T, int(BEHAVIOR_STRIDE), dtype=np.int32)
            mem_lengths_np[ei] = len(steps)
            mem_anchor_eps_l.append(np.full(len(steps), ei, dtype=np.int64))
            mem_anchor_steps_l.append(steps)
        mem_offsets_np = np.zeros(self.num_episodes + 1, dtype=np.int64)
        mem_offsets_np[1:] = np.cumsum(mem_lengths_np)
        mem_anchor_eps = np.concatenate(mem_anchor_eps_l)
        mem_anchor_steps = np.concatenate(mem_anchor_steps_l)
        self.mem_offsets_np = mem_offsets_np
        self.mem_lengths_np = mem_lengths_np

        self.frame_features = torch.from_numpy(ff_np).to(device)
        self.frame_offsets = torch.from_numpy(fo_np).to(device)
        self.ep_lengths = torch.from_numpy(el_np.astype(np.int64)).to(device)
        self.actions_10d = torch.from_numpy(act_strict).to(device)

        a_ep_t = torch.from_numpy(mem_anchor_eps).to(device)
        a_st_t = torch.from_numpy(mem_anchor_steps.astype(np.int64)).to(device)
        a_prev_t = (a_st_t - 1).clamp_min(0)
        a_off = self.frame_offsets[a_ep_t]
        self.mem_h = (
            torch.stack([self.frame_features[a_off + a_prev_t], self.frame_features[a_off + a_st_t]], dim=1)
            .reshape(len(mem_anchor_eps), NUM_QUERY_TOKENS, EMBED_DIM)
            .contiguous()
        )
        self.mem_offsets = torch.from_numpy(mem_offsets_np).to(device)
        self.mem_lengths = torch.from_numpy(mem_lengths_np.astype(np.int64)).to(device)

        ep_is_train = np.array([e["fold"] == "train" for e in self.episodes], dtype=bool)
        train_mem_mask = ep_is_train[mem_anchor_eps]
        self.mem_b, self.z_mean, self.latent_std_s_c, self.latent_stats = compute_mem_b_and_latent_stats(
            encoder,
            frame_features=self.frame_features,
            frame_offsets=self.frame_offsets,
            ep_lengths=self.ep_lengths,
            mem_anchor_eps=mem_anchor_eps,
            mem_anchor_steps=mem_anchor_steps,
            train_mem_mask=train_mem_mask,
            device=device,
            batch_size=1024,
            use_bf16=use_bf16,
        )

        # Normalized `z_op` for fast vectorized phase alignment inside `d_same`
        N_all = len(mem_anchor_eps)
        z_op_all = torch.empty((N_all, 4 * OP_DIM), dtype=torch.float16, device=device)
        for s in range(0, N_all, 4096):
            e = min(s + 4096, N_all)
            z = self.mem_b[s:e, :, :OP_DIM].float().reshape(e - s, 4 * OP_DIM)
            z_op_all[s:e] = F.normalize(z, dim=-1, eps=1e-6).half()
        self.z_op_norm_gpu = z_op_all

        # Standard cross-episode same-task donors (unlabeled video pool = all train videos)
        by_task_tr: Dict[str, List[int]] = defaultdict(list)
        by_task_s5: Dict[str, List[int]] = defaultdict(list)
        for ep in train_eps:
            t = self.episodes[ep]["task"]
            by_task_tr[t].append(ep)
            if ep in s5_set:
                by_task_s5[t].append(ep)
        self.train_cross_donors: Dict[int, np.ndarray] = {}
        for eps_t in by_task_tr.values():
            arr = np.asarray(eps_t, dtype=np.int32)
            for ep in eps_t:
                self.train_cross_donors[ep] = arr[arr != ep]

        self.train_tasks = sorted(by_task_tr.keys())
        self.task_to_all_eps = {t: np.asarray(v, dtype=np.int32) for t, v in by_task_tr.items()}
        self.s5_tasks = sorted(by_task_s5.keys())
        self.task_to_s5_eps = {t: np.asarray(v, dtype=np.int32) for t, v in by_task_s5.items()}

        # Valid frames per episode (official `query_frame_nums` on Chain, dense on Combo)
        self.ep_valid_frames: List[np.ndarray] = []
        for ei in range(self.num_episodes):
            T = int(el_np[ei])
            if qf_nums is not None and qf_offs is not None:
                lo, hi = int(qf_offs[ei]), int(qf_offs[ei + 1])
                fs = qf_nums[lo:hi]
                if len(fs) > 0:
                    prev_f = np.maximum(fs - 1, 0)
                    p0 = np.searchsorted(fs, prev_f)
                    ok = (p0 < len(fs)) & (fs[np.minimum(p0, len(fs) - 1)] == prev_f)
                    fs = fs[ok].astype(np.int32)
                if len(fs) == 0:
                    fs = np.arange(0, max(1, T - 1), dtype=np.int32)
            else:
                fs = np.arange(0, max(1, T - 1), dtype=np.int32)
            self.ep_valid_frames.append(fs)

        def _collect_starts(eps_list: List[int]) -> Tuple[np.ndarray, np.ndarray]:
            el_l, fr_l = [], []
            for ep in eps_list:
                fs = self.ep_valid_frames[ep]
                el_l.append(np.full(len(fs), ep, dtype=np.int32))
                fr_l.append(fs)
            return np.concatenate(el_l), np.concatenate(fr_l)

        self.s5_train_eps, self.s5_train_frs = _collect_starts(s5_eps)
        self.all_video_eps, self.all_video_frs = _collect_starts(train_eps)

        # Validation starts & deterministic pairs
        if qf_nums is not None:
            self.val_episodes, self.val_frames = _collect_starts(val_eps)
        else:
            val_ep_l, val_fr_l = [], []
            for ep in val_eps:
                T = int(el_np[ep])
                fs = np.arange(0, max(1, T - 1), 4, dtype=np.int32)
                val_ep_l.append(np.full(len(fs), ep, dtype=np.int32))
                val_fr_l.append(fs)
            self.val_episodes = np.concatenate(val_ep_l)
            self.val_frames = np.concatenate(val_fr_l)

        by_task_val: Dict[str, List[int]] = defaultdict(list)
        for ep in val_eps:
            by_task_val[self.episodes[ep]["task"]].append(ep)
        val_cross: Dict[int, np.ndarray] = {}
        for eps_t in by_task_val.values():
            if len(eps_t) < 2:
                continue
            arr = np.asarray(eps_t, dtype=np.int32)
            for ep in eps_t:
                val_cross[ep] = arr[arr != ep]
        n_v = len(self.val_episodes)
        self.val_cross_a = np.full(n_v, -1, dtype=np.int32)
        self.val_wrong_demos = np.full(n_v, -1, dtype=np.int32)
        val_tasks = sorted(by_task_val.keys())
        task_next = {t: val_tasks[(i + 1) % len(val_tasks)] for i, t in enumerate(val_tasks)}
        vrng = np.random.default_rng(12345)
        for i in range(n_v):
            ep = int(self.val_episodes[i])
            pool = val_cross.get(ep)
            if pool is not None and len(pool) > 0:
                self.val_cross_a[i] = int(pool[vrng.integers(0, len(pool))])
            wpool = by_task_val[task_next[self.episodes[ep]["task"]]]
            self.val_wrong_demos[i] = int(wpool[vrng.integers(0, len(wpool))])
        valid_raw = np.flatnonzero(self.val_cross_a >= 0)
        self._val_shuffled_idx = valid_raw[np.random.default_rng(202630).permutation(len(valid_raw))]

        self._act_offs = torch.arange(ACTION_HORIZON, device=device, dtype=torch.long)
        self._clip_offs = torch.arange(LOCAL_WINDOW_LEN, device=device, dtype=torch.long)

        print(
            f"[E42 Latent-Reuse-ICL:{benchmark}] Ready in {time.monotonic()-t0:.1f}s | "
            f"S5_GT={len(s5_eps)} ({len(self.s5_train_eps):,} starts) | "
            f"Unlabeled_Videos={len(train_eps)} ({len(self.all_video_eps):,} starts) | "
            f"U95_GT_ACTIONS=NAN_DISCARDED | Val={len(val_eps)} | bp_splice={splice_prob}",
            flush=True,
        )

    def num_val_cross_samples(self) -> int:
        return len(self._val_shuffled_idx)

    @torch.no_grad()
    def _align_phase_zop_batch(
        self, q_eps: np.ndarray, q_frs: np.ndarray, d_same: np.ndarray
    ) -> np.ndarray:
        M_q = self.mem_lengths_np[q_eps]
        m_q = np.minimum(M_q - 1, q_frs // int(BEHAVIOR_STRIDE))
        g_q = self.mem_offsets_np[q_eps] + m_q
        zq = self.z_op_norm_gpu[torch.from_numpy(g_q).to(self.device)]

        d_lens = self.mem_lengths_np[d_same]
        d_offs = self.mem_offsets_np[d_same]
        M_max = int(d_lens.max())
        pos = np.arange(M_max, dtype=np.int64)[None, :]
        pad = pos >= d_lens[:, None]
        safe_pos = np.minimum(pos, (d_lens - 1)[:, None])
        g_d = d_offs[:, None] + safe_pos
        zd = self.z_op_norm_gpu[torch.from_numpy(g_d).to(self.device)]

        sims = torch.einsum("bd,bmd->bm", zq.float(), zd.float())
        sims = sims.masked_fill(torch.from_numpy(pad).to(self.device), -1e4)
        return sims.argmax(dim=-1).cpu().numpy().astype(np.int32)

    def _build_demo_specs(
        self, q_eps: np.ndarray, q_frs: np.ndarray, rng: np.random.Generator, splice_prob: float
    ) -> List[Tuple[int, int, int, int, int, int]]:
        B = len(q_eps)
        d_same = np.empty(B, dtype=np.int32)
        is_self = rng.random(B) < self.self_ratio
        for i in range(B):
            q = int(q_eps[i])
            if is_self[i]:
                d_same[i] = q
            else:
                pool = self.train_cross_donors[q]
                d_same[i] = int(pool[rng.integers(0, len(pool))])

        do_splice = (splice_prob > 0.0) & (~is_self) & (rng.random(B) < splice_prob)
        if np.any(do_splice):
            s_idx = np.flatnonzero(do_splice)
            m_stars = self._align_phase_zop_batch(q_eps[s_idx], q_frs[s_idx], d_same[s_idx])
            m_star_map = {int(s_idx[k]): int(m_stars[k]) for k in range(len(s_idx))}
        else:
            m_star_map = {}

        demo_specs: List[Tuple[int, int, int, int, int, int]] = []
        n_tr = len(self.train_eps_np)
        for i in range(B):
            d1 = int(d_same[i])
            M1 = int(self.mem_lengths_np[d1])
            if i not in m_star_map or M1 < 4:
                demo_specs.append((d1, 0, M1, -1, 0, 0))
                continue
            m1 = m_star_map[i]
            d2 = int(self.train_eps_np[rng.integers(0, n_tr)])
            M2 = int(self.mem_lengths_np[d2])
            if m1 < M1 // 2:
                c1 = min(M1, max(m1 + 2, M1 // 2))
                c2 = min(M2 - 1, M2 // 2)
                demo_specs.append((d1, 0, c1, d2, c2, M2))
            else:
                c2 = max(1, M2 // 2)
                c1 = max(0, min(m1 - 2, M1 // 2))
                demo_specs.append((d2, 0, c2, d1, c1, M1))
        return demo_specs

    def _gather_demo_specs(
        self, demo_specs: List[Tuple[int, int, int, int, int, int]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = len(demo_specs)
        lens = [(hi1 - lo1) + (hi2 - lo2 if ep2 >= 0 else 0) for (ep1, lo1, hi1, ep2, lo2, hi2) in demo_specs]
        M_max = max(lens)
        idx_mat = np.zeros((B, M_max), dtype=np.int64)
        pad_mat = np.ones((B, M_max), dtype=bool)
        mo = self.mem_offsets_np
        for i, (ep1, lo1, hi1, ep2, lo2, hi2) in enumerate(demo_specs):
            l1 = hi1 - lo1
            o1 = int(mo[ep1])
            idx_mat[i, :l1] = np.arange(o1 + lo1, o1 + hi1, dtype=np.int64)
            pad_mat[i, :l1] = False
            if ep2 >= 0 and hi2 > lo2:
                l2 = hi2 - lo2
                o2 = int(mo[ep2])
                idx_mat[i, l1 : l1 + l2] = np.arange(o2 + lo2, o2 + hi2, dtype=np.int64)
                pad_mat[i, l1 : l1 + l2] = False
        idx_t = torch.from_numpy(idx_mat).to(self.device, non_blocking=True)
        pad_t = torch.from_numpy(pad_mat).to(self.device, non_blocking=True)
        h_mem = self.mem_h[idx_t].float().masked_fill(pad_t[:, :, None, None], 0.0)
        b_mem = self.mem_b[idx_t].float().masked_fill(pad_t[:, :, None, None], 0.0)
        return h_mem, b_mem, pad_t

    def _gather_batch(
        self,
        q_eps: np.ndarray,
        q_frames: np.ndarray,
        demo_specs: List[Tuple[int, int, int, int, int, int]],
        *,
        include_actions: bool,
        include_query_clip: bool,
    ) -> Dict[str, torch.Tensor]:
        B = len(q_eps)
        dev = self.device
        h_mem, b_mem, mem_pad_mask = self._gather_demo_specs(demo_specs)

        q_ep_t = torch.from_numpy(q_eps.astype(np.int64)).to(dev, non_blocking=True)
        q_fr_t = torch.from_numpy(q_frames.astype(np.int64)).to(dev, non_blocking=True)
        q_off = self.frame_offsets[q_ep_t]
        q_len = self.ep_lengths[q_ep_t]

        f_prev = (q_fr_t - 1).clamp_min(0)
        h_q = torch.stack(
            [self.frame_features[q_off + f_prev], self.frame_features[q_off + q_fr_t]], dim=1
        ).reshape(B, NUM_QUERY_TOKENS, EMBED_DIM).float()

        out: Dict[str, torch.Tensor] = {
            "h_mem": h_mem,
            "b_mem": b_mem,
            "mem_pad_mask": mem_pad_mask,
            "h_q": h_q,
        }
        if include_actions:
            a_steps = torch.minimum(q_fr_t[:, None] + self._act_offs[None, :], (q_len - 1)[:, None])
            actions_10d = self.actions_10d[q_off[:, None] + a_steps].float()
            assert torch.isfinite(actions_10d).all(), "ANTI-LEAKAGE FAIL: NaN U95 action accessed!"
            out["actions_10d"] = actions_10d
        if include_query_clip:
            c_idx = q_fr_t[:, None] + self._clip_offs[None, :]
            clip_pad_mask = c_idx >= q_len[:, None]
            safe_c = torch.minimum(c_idx, (q_len - 1)[:, None])
            clip_rgb_q = self.frame_features[q_off[:, None] + safe_c].float()
            clip_rgb_q = clip_rgb_q.masked_fill(clip_pad_mask[:, :, None, None], 0.0)
            out["clip_rgb_q"] = clip_rgb_q
            out["clip_pad_mask_q"] = clip_pad_mask
        return out

    def sample_unlabeled_latent_batch(
        self, batch_size: int, rng: np.random.Generator, *, task_balanced: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Sample 100% UNLABELED video batch (ZERO actions!) for In-Context Latent Prediction."""
        if task_balanced:
            q_eps = np.empty(batch_size, dtype=np.int32)
            q_frs = np.empty(batch_size, dtype=np.int32)
            ti_arr = rng.integers(0, len(self.train_tasks), size=batch_size)
            for i, ti in enumerate(ti_arr):
                pool = self.task_to_all_eps[self.train_tasks[int(ti)]]
                ep = int(pool[rng.integers(0, len(pool))])
                fs = self.ep_valid_frames[ep]
                q_eps[i] = ep
                q_frs[i] = int(fs[rng.integers(0, len(fs))])
        else:
            idx = rng.integers(0, len(self.all_video_eps), size=batch_size)
            q_eps = self.all_video_eps[idx]
            q_frs = self.all_video_frs[idx]

        demo_specs = self._build_demo_specs(q_eps, q_frs, rng, splice_prob=self.splice_prob)
        batch = self._gather_batch(q_eps, q_frs, demo_specs, include_actions=False, include_query_clip=True)
        with torch.no_grad():
            with torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16, enabled=(self._use_bf16 and self.device.type == "cuda")
            ):
                z_self = self._encoder(batch["clip_rgb_q"], clip_pad_mask=batch["clip_pad_mask_q"])
        batch["z_self"] = z_self.detach().float()
        return batch

    def sample_s5_action_batch(
        self, batch_size: int, rng: np.random.Generator, *, splice_prob: Optional[float] = None
    ) -> Dict[str, torch.Tensor]:
        """Sample STRICTLY 5% S5 GT action batch (asserts zero NaN / zero U95 actions!)."""
        if self.task_balanced_s5:
            q_eps = np.empty(batch_size, dtype=np.int32)
            q_frs = np.empty(batch_size, dtype=np.int32)
            ti_arr = rng.integers(0, len(self.s5_tasks), size=batch_size)
            for i, ti in enumerate(ti_arr):
                pool = self.task_to_s5_eps[self.s5_tasks[int(ti)]]
                ep = int(pool[rng.integers(0, len(pool))])
                fs = self.ep_valid_frames[ep]
                q_eps[i] = ep
                q_frs[i] = int(fs[rng.integers(0, len(fs))])
        else:
            idx = rng.integers(0, len(self.s5_train_eps), size=batch_size)
            q_eps = self.s5_train_eps[idx]
            q_frs = self.s5_train_frs[idx]

        sp = self.splice_prob if splice_prob is None else float(splice_prob)
        demo_specs = self._build_demo_specs(q_eps, q_frs, rng, splice_prob=sp)
        batch = self._gather_batch(q_eps, q_frs, demo_specs, include_actions=True, include_query_clip=True)
        with torch.no_grad():
            with torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16, enabled=(self._use_bf16 and self.device.type == "cuda")
            ):
                z_self = self._encoder(batch["clip_rgb_q"], clip_pad_mask=batch["clip_pad_mask_q"])
        batch["z_self"] = z_self.detach().float()
        return batch

    def iter_val_batches(
        self,
        demo_mode: str = "cross_a",
        batch_size: int = 256,
        *,
        max_samples: Optional[int] = None,
        include_query_clip: bool = True,
    ):
        idx = self._val_shuffled_idx
        if max_samples is not None and max_samples < len(idx):
            idx = idx[: int(max_samples)]
        q_eps = self.val_episodes[idx]
        q_frames = self.val_frames[idx]
        if demo_mode in ("cross", "cross_a"):
            demo_eps = self.val_cross_a[idx]
        elif demo_mode == "self":
            demo_eps = q_eps
        elif demo_mode == "wrong_demo":
            demo_eps = self.val_wrong_demos[idx]
        else:
            raise ValueError(f"Unknown demo_mode={demo_mode!r}")
        for s in range(0, len(idx), batch_size):
            e = min(s + batch_size, len(idx))
            specs = [(int(d), 0, int(self.mem_lengths_np[int(d)]), -1, 0, 0) for d in demo_eps[s:e]]
            yield self._gather_batch(
                q_eps[s:e], q_frames[s:e], specs, include_actions=True, include_query_clip=include_query_clip
            )


@torch.no_grad()
def evaluate_latent_icl_val(
    policy: nn.Module,
    encoder: nn.Module,
    bank: StrictS5LatentICLBank,
    max_samples: int = 1024,
) -> Dict[str, float]:
    """Evaluate Stage-1 unlabeled In-Context Latent Prediction quality (ZERO actions used!)."""
    policy.eval()
    device = bank.device
    res: Dict[str, float] = {}
    for mode in ("cross_a", "wrong_demo", "no_demo"):
        mse_sum, cos_sum, n_tot = 0.0, 0.0, 0
        src_mode = "cross_a" if mode == "no_demo" else mode
        for batch in bank.iter_val_batches(demo_mode=src_mode, batch_size=256, max_samples=max_samples):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                z_self = encoder(batch["clip_rgb_q"], clip_pad_mask=batch["clip_pad_mask_q"])
                lat = policy.predict_latent(
                    batch["h_q"], batch["h_mem"], batch["b_mem"], batch["mem_pad_mask"],
                    no_demo=(mode == "no_demo"), need_weights=False,
                )
            z_gt = policy.normalize_z(z_self.float())
            z_hat = lat["z_hat_norm"].float()
            B = z_hat.shape[0]
            mse_sum += float(F.mse_loss(z_hat, z_gt, reduction="mean").item()) * B
            cos_sum += float(F.cosine_similarity(z_hat.reshape(B, -1), z_gt.reshape(B, -1), dim=-1).mean().item()) * B
            n_tot += B
        res[f"{mode}_mse"] = mse_sum / max(1, n_tot)
        res[f"{mode}_cos"] = cos_sum / max(1, n_tot)
    res["wrong_ratio"] = res["wrong_demo_mse"] / max(res["cross_a_mse"], 1e-8)
    res["nodemo_ratio"] = res["no_demo_mse"] / max(res["cross_a_mse"], 1e-8)
    return res


def train_latent_reuse_icl(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(args.policy_seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (out_dir / "best.pt").is_file() and (out_dir / "metrics.json").is_file():
        print(f"[E42 Latent-Reuse-ICL] Skipping completed {out_dir}", flush=True)
        return out_dir / "best.pt"

    enc_ckpt = Path(args.encoder_ckpt) if args.encoder_ckpt is not None else ENCODER_CKPTS[args.encoder_key]
    assert enc_ckpt.is_file(), f"Missing encoder ckpt: {enc_ckpt}"
    encoder = load_frozen_e29_local_encoder(enc_ckpt, device=device)
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0

    bank = StrictS5LatentICLBank(
        benchmark=args.benchmark,
        encoder=encoder,
        device=device,
        self_ratio=args.self_ratio,
        splice_prob=args.splice_prob,
        task_balanced_s5=args.task_balanced,
        use_official_query_frames=not args.dense_frames,
        seed=args.policy_seed,
        use_bf16=True,
    )

    arch_spec = ARCH_REGISTRY["X_Res_Vis"]
    policy = build_e21_policy(
        arch_key="X_Res_Vis",
        z_mean=bank.z_mean,
        latent_std_s_c=bank.latent_std_s_c,
        action_normalizer=bank.action_normalizer,
        lambda_align=arch_spec.default_lambda_align,
        dropout=args.dropout,
    ).to(device)

    icl_params = list(policy.reader.parameters()) + (
        list(policy.spatial_adapter.parameters()) if policy.spatial_adapter is not None else []
    )
    dec_params = (
        (list(policy.visual_skip_cond.parameters()) if policy.visual_skip_cond is not None else [])
        + list(policy.action_decoder.parameters())
    )
    all_trainable = icl_params + dec_params

    # =========================================================================
    # STAGE 1: 100% UNLABELED IN-CONTEXT LATENT PRETRAINING (ZERO ACTIONS!)
    # =========================================================================
    stage1_steps = int(args.stage1_steps)
    stage1_history: List[Dict[str, Any]] = []
    t_s1 = time.monotonic()
    if stage1_steps > 0:
        print(
            f"[Stage 1: Unlabeled Latent-ICL] {args.benchmark}/{args.run_tag} enc={args.encoder_key} "
            f"steps={stage1_steps} bp_splice={args.splice_prob} icl_params={sum(p.numel() for p in icl_params):,} "
            f"(ZERO ACTION LABELS!)",
            flush=True,
        )
        opt_s1 = torch.optim.AdamW(
            icl_params, lr=args.stage1_lr, betas=(DEFAULT_BETA1, DEFAULT_BETA2), weight_decay=args.weight_decay
        )
        sched_s1 = get_cosine_schedule_with_min_ratio(
            opt_s1, num_warmup_steps=500, num_training_steps=stage1_steps, min_lr_ratio=0.05
        )
        ema_s1 = EMAModel(
            icl_params, decay=0.998, min_decay=0.0, update_after_step=0,
            use_ema_warmup=False, inv_gamma=1.0, power=0.75, foreach=True,
        ).to(device)

        rng_s1 = np.random.default_rng(args.policy_seed + 11111)
        s1_val_every = max(2000, stage1_steps // 6)
        best_s1_mse = float("inf")
        best_s1_state: Optional[Dict[str, Any]] = None
        t_w = time.monotonic()

        for step in range(1, stage1_steps + 1):
            policy.train()
            batch = bank.sample_unlabeled_latent_batch(
                args.batch_size, rng_s1, task_balanced=args.task_balanced
            )
            opt_s1.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lat = policy.predict_latent(
                    batch["h_q"], batch["h_mem"], batch["b_mem"], batch["mem_pad_mask"], need_weights=False
                )
                z_gt_norm = policy.normalize_z(batch["z_self"].detach())
                align_d = compute_fair_alignment_loss(lat["z_hat_norm"], z_gt_norm)
                loss = align_d["align_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(icl_params, DEFAULT_GRAD_CLIP)
            opt_s1.step()
            sched_s1.step()
            ema_s1.step(icl_params)

            if step % s1_val_every == 0 or step == stage1_steps:
                tr_s = time.monotonic() - t_w
                ema_s1.store(icl_params)
                ema_s1.copy_to(icl_params)
                vm = evaluate_latent_icl_val(policy, encoder, bank, max_samples=1024)
                is_best = vm["cross_a_mse"] < best_s1_mse
                if is_best:
                    best_s1_mse = vm["cross_a_mse"]
                    best_s1_state = {
                        "reader": {k: v.detach().cpu().clone() for k, v in policy.reader.state_dict().items()},
                        "spatial_adapter": (
                            {k: v.detach().cpu().clone() for k, v in policy.spatial_adapter.state_dict().items()}
                            if policy.spatial_adapter is not None
                            else None
                        ),
                    }
                ema_s1.restore(icl_params)
                stage1_history.append({"step": step, **vm})
                print(
                    f"[Stage1 Latent-ICL {args.benchmark}/{args.run_tag} {step:5d}/{stage1_steps}] "
                    f"val_z_mse={vm['cross_a_mse']:.4f} cos={vm['cross_a_cos']:.4f} "
                    f"(wrong={vm['wrong_ratio']:.2f}x nodemo={vm['nodemo_ratio']:.2f}x) "
                    f"{'*BEST*' if is_best else ''} ({tr_s:.0f}s)",
                    flush=True,
                )
                t_w = time.monotonic()

        # Restore best Stage-1 EMA weights into policy
        assert best_s1_state is not None
        policy.reader.load_state_dict(best_s1_state["reader"], strict=True)
        if policy.spatial_adapter is not None and best_s1_state["spatial_adapter"] is not None:
            policy.spatial_adapter.load_state_dict(best_s1_state["spatial_adapter"], strict=True)
        print(
            f"[Stage 1 DONE] best_val_z_mse={best_s1_mse:.4f} in {time.monotonic()-t_s1:.1f}s",
            flush=True,
        )

    # =========================================================================
    # STAGE 2: STRICTLY 5% S5-ONLY ACTION GROUNDING (ZERO U95 ACTIONS!)
    # =========================================================================
    total_steps = int(args.total_steps) if args.total_steps is not None else (24000 if args.benchmark == "combination" else 32178)
    val_every = int(args.val_every_steps) if args.val_every_steps is not None else (2000 if args.benchmark == "combination" else 2681)

    freeze_icl = float(args.icl_lr_mult) <= 0.0
    if freeze_icl:
        for p in icl_params:
            p.requires_grad_(False)
        param_groups = [{"params": dec_params, "lr": args.lr}]
        opt_params = dec_params
    else:
        param_groups = [
            {"params": dec_params, "lr": args.lr},
            {"params": icl_params, "lr": args.lr * float(args.icl_lr_mult)},
        ]
        opt_params = all_trainable

    optimizer = torch.optim.AdamW(
        param_groups, betas=(DEFAULT_BETA1, DEFAULT_BETA2), weight_decay=args.weight_decay
    )
    lr_scheduler = get_cosine_schedule_with_min_ratio(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps,
        min_lr_ratio=float(args.min_lr) / max(float(args.lr), 1e-12),
    )
    ema = EMAModel(
        opt_params, decay=args.ema_decay, min_decay=0.0, update_after_step=0,
        use_ema_warmup=False, inv_gamma=1.0, power=0.75, foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "experiment": "e42_latent_reuse_icl",
        "benchmark": args.benchmark,
        "run_tag": args.run_tag,
        "arch_key": "X_Res_Vis",
        "demo_stride": int(BEHAVIOR_STRIDE),
        "lambda_align": float(arch_spec.default_lambda_align),
        "dropout": float(args.dropout),
        "encoder_key": args.encoder_key,
        "encoder_ckpt": str(enc_ckpt.resolve()),
        "action_budget_pct": 5,
        "uses_u95_gt_actions": False,
        "uses_u95_pseudo_actions": False,
        "uses_idm": False,
        "uses_task_name_parsing": False,
        "stage1_unlabeled_steps": stage1_steps,
        "stage1_lr": float(args.stage1_lr),
        "splice_prob": float(args.splice_prob),
        "stage2_s5_splice_prob": float(args.s5_splice_prob),
        "icl_lr_mult": float(args.icl_lr_mult),
        "u95_latent_reg_weight": float(args.u95_latent_reg_weight),
        "z_self_dec_prob": float(args.z_self_dec_prob),
        "vis_skip_drop": float(args.vis_skip_drop),
        "task_balanced": bool(args.task_balanced),
        "total_steps": total_steps,
        "batch_size": args.batch_size,
        "trainable_params": sum(p.numel() for p in opt_params),
        "encoder_trainable_params": 0,
    }
    atomic_write_json(config, out_dir / "config.json")
    print(
        f"[Stage 2: Strictly 5% S5 Action Grounding] {args.benchmark}/{args.run_tag} "
        f"S5_eps={len(bank.s5_eps)} ZERO_U95_ACTIONS | icl_lr_mult={args.icl_lr_mult} "
        f"u95_lat_reg={args.u95_latent_reg_weight} z_self_dec_p={args.z_self_dec_prob} "
        f"vis_drop={args.vis_skip_drop} steps={total_steps}",
        flush=True,
    )

    rng_s2 = np.random.default_rng(args.policy_seed + 42555)
    best_mse = float("inf")
    best_step = 0
    best_val: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    t_start = time.monotonic()
    t_win = time.monotonic()

    for step in range(1, total_steps + 1):
        policy.train()
        if freeze_icl:
            policy.reader.eval()
            if policy.spatial_adapter is not None:
                policy.spatial_adapter.eval()

        # STRICTLY 5% S5 GT ACTION BATCH (zero U95 actions!)
        s5_batch = bank.sample_s5_action_batch(
            args.batch_size, rng_s2, splice_prob=args.s5_splice_prob
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if freeze_icl:
                with torch.no_grad():
                    lat = policy.predict_latent(
                        s5_batch["h_q"], s5_batch["h_mem"], s5_batch["b_mem"], s5_batch["mem_pad_mask"], need_weights=False
                    )
                z_hat_norm = lat["z_hat_norm"].detach()
            else:
                lat = policy.predict_latent(
                    s5_batch["h_q"], s5_batch["h_mem"], s5_batch["b_mem"], s5_batch["mem_pad_mask"], need_weights=False
                )
                z_hat_norm = lat["z_hat_norm"]

            z_gt_norm = policy.normalize_z(s5_batch["z_self"].detach())
            z_dec_in = z_hat_norm
            if args.z_self_dec_prob > 0.0:
                use_gt_z = torch.rand((z_dec_in.shape[0], 1, 1), device=device) < float(args.z_self_dec_prob)
                z_dec_in = torch.where(use_gt_z, z_gt_norm.to(dtype=z_dec_in.dtype), z_dec_in)

            h_q_dec = s5_batch["h_q"]
            if args.vis_skip_drop > 0.0:
                drop_m = torch.rand((h_q_dec.shape[0], 1, 1), device=device) < float(args.vis_skip_drop)
                h_q_dec = h_q_dec.masked_fill(drop_m, 0.0)

            l_action = policy.diffusion_loss(z_dec_in, h_q_dec, s5_batch["actions_10d"]).mean()
            if not freeze_icl:
                align_s5 = compute_fair_alignment_loss(z_hat_norm, z_gt_norm)["align_loss"]
                loss = l_action + policy.lambda_align * align_s5
            else:
                loss = l_action

            # Optional UNLABELED latent-only regularization on `Reader + Adapter` (ZERO U95 actions!)
            if (not freeze_icl) and args.u95_latent_reg_weight > 0.0:
                u_batch = bank.sample_unlabeled_latent_batch(
                    args.batch_size, rng_s2, task_balanced=args.task_balanced
                )
                lat_u = policy.predict_latent(
                    u_batch["h_q"], u_batch["h_mem"], u_batch["b_mem"], u_batch["mem_pad_mask"], need_weights=False
                )
                z_gt_u = policy.normalize_z(u_batch["z_self"].detach())
                align_u = compute_fair_alignment_loss(lat_u["z_hat_norm"], z_gt_u)["align_loss"]
                loss = loss + float(args.u95_latent_reg_weight) * align_u

        loss.backward()
        torch.nn.utils.clip_grad_norm_(opt_params, DEFAULT_GRAD_CLIP)
        optimizer.step()
        lr_scheduler.step()
        ema.step(opt_params)

        if step % val_every == 0 or step == total_steps:
            train_sec = time.monotonic() - t_win
            t_v0 = time.monotonic()
            ema.store(opt_params)
            ema.copy_to(opt_params)
            val_m = evaluate_offline_validation(
                policy, encoder, bank, batch_size=256, ddim_max_samples=1024, val_seed=12345, use_bf16=True
            )
            cross_mse = float(val_m["ddim"]["cross"]["action10_mse"])
            is_best = cross_mse < best_mse
            if is_best:
                best_mse = cross_mse
                best_step = step
                best_val = val_m
                _save_e22_checkpoint(
                    out_dir / "best.pt",
                    method_key=f"e42_lat_{args.benchmark}_{args.run_tag}",
                    arch_key="X_Res_Vis",
                    action_budget_pct=5,
                    policy=policy,
                    eval_idx=len(history) + 1,
                    global_step=step,
                    pass_idx=1,
                    config=config,
                    latent_stats=bank.latent_stats,
                    val_metrics=val_m,
                )
            if step == total_steps:
                _save_e22_checkpoint(
                    out_dir / "last_ema.pt",
                    method_key=f"e42_lat_{args.benchmark}_{args.run_tag}",
                    arch_key="X_Res_Vis",
                    action_budget_pct=5,
                    policy=policy,
                    eval_idx=len(history) + 1,
                    global_step=step,
                    pass_idx=1,
                    config=config,
                    latent_stats=bank.latent_stats,
                    val_metrics=val_m,
                )
            ema.restore(opt_params)
            val_sec = time.monotonic() - t_v0

            history.append({"step": step, "val": val_m})
            atomic_write_json(
                {
                    "config": config,
                    "stage1_history": stage1_history,
                    "best_step": best_step,
                    "best_val_cross_mse10": best_mse,
                    "best_val": best_val,
                    "total_elapsed_sec": round(time.monotonic() - t_start, 1),
                    "history": history,
                },
                out_dir / "metrics.json",
            )
            print(
                f"[E42 LatICL {args.benchmark}/{args.run_tag} step {step:5d}/{total_steps}] "
                f"cross_mse10={cross_mse:.5f} (wrong={val_m['wrong_demo_ratio']:.2f}x, "
                f"nodemo={val_m['no_demo_ratio']:.2f}x) grip={100*val_m['ddim']['cross']['grip_sign_acc']:.2f}% "
                f"{'*BEST*' if is_best else ''} ({train_sec:.0f}s+{val_sec:.0f}s)",
                flush=True,
            )
            t_win = time.monotonic()

    print(
        f"[E42 LatICL DONE] {args.benchmark}/{args.run_tag} best_val_mse10={best_mse:.5f} "
        f"@step={best_step} in {time.monotonic()-t_start:.1f}s",
        flush=True,
    )
    return out_dir / "best.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--encoder-key", type=str, default="e34_d")
    p.add_argument("--encoder-ckpt", type=Path, default=None)
    p.add_argument("--policy-seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--stage1-steps", type=int, default=20000)
    p.add_argument("--stage1-lr", type=float, default=2e-4)
    p.add_argument("--splice-prob", type=float, default=0.50)
    p.add_argument("--s5-splice-prob", type=float, default=0.35)
    p.add_argument("--icl-lr-mult", type=float, default=0.20)
    p.add_argument("--u95-latent-reg-weight", type=float, default=0.50)
    p.add_argument("--z-self-dec-prob", type=float, default=0.25)
    p.add_argument("--vis-skip-drop", type=float, default=0.25)
    p.add_argument("--task-balanced", action="store_true")
    p.add_argument("--dense-frames", action="store_true")
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--val-every-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--min-lr", type=float, default=DEFAULT_MIN_LR)
    p.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY)
    p.add_argument("--self-ratio", type=float, default=DEFAULT_SELF_RATIO)
    p.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_latent_reuse_icl(parse_args())
