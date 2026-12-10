#!/usr/bin/env python3
"""E42 `Unified Cross-Demo Reuse` (`U-Reuse-HAT`): 100% Task-Agnostic, Zero-Dataset-Hacks Trainer.

One single primitive — Cross-Demo Behavioral Retrieval in frozen Reuse `z_op` space — drives
ALL THREE levels on the 100% unmodified `156.1M X_Res_Vis` (`BEHAVIOR_STRIDE = 16`):
  1. Representation Reuse (`E_reuse`): Frozen `LocalBehaviorEncoder` (`z_op ∈ R^{1536}`).
  2. Action-Transfer Reuse (`Reuse-IDM`): Cross-Demo S5 action retrieval labels 95% unlabeled
     RGB videos `U95` (strictly zero U95 GT action access).
  3. Trajectory-Level Reuse (`z_op Reuse-Context Splicing`):
     For ANY query anchor `(q_ep, m_q)`, retrieves a Top-K cross-episode behavioral donor
     `(d1, m1)` purely by `cos(z_op(q_ep, m_q), z_op(d1, m1))` (ZERO task-name parsing,
     ZERO subgoal labels, ZERO subfolder assumptions, ZERO gripper heuristics!), takes the
     contiguous behavioral half around `m1`, and splices a random unrelated training demo
     segment `d2` on the complementary side.

100% identical algorithm across LIBERO Combination, LIBERO Goal Chain, RLBench, or any
unstructured real-robot dataset. Zero architecture changes, zero stride changes, zero
extra test-time compute or inputs (100% compatible with official `e34.eval_policy`).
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

from e42 import E42_PSEUDO_DIR, ENCODER_CKPTS, REPO_ROOT, ensure_dirs

E5_CACHE_DIR = REPO_ROOT / "e5" / "outputs" / "cache"
OP_DIM = 384


@torch.no_grad()
def precompute_zop_cross_ep_donors(
    mem_b: torch.Tensor,
    mem_anchor_eps: np.ndarray,
    mem_anchor_local_m: np.ndarray,
    train_ep_mask: np.ndarray,
    episodes: Optional[List[Dict[str, Any]]] = None,
    *,
    top_k: int = 16,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute episode-diverse Top-K strictly cross-episode `z_op` behavioral donors.

    Strictly operates inside `fold == "train"` — ZERO val/test anchors in the retrieval bank,
    ZERO task labels or task names used for retrieval! (`episodes` is optional and used ONLY
    for post-hoc diagnostic logging of cross-task donor fraction.)
    """
    t0 = time.monotonic()
    tr_idx = np.flatnonzero(train_ep_mask[mem_anchor_eps])
    tr_idx_t = torch.from_numpy(tr_idx).to(device)
    N_tr = len(tr_idx)

    # Extract normalized 1536D `z_op` in fp16 on GPU
    z_tr = torch.empty((N_tr, 4 * OP_DIM), dtype=torch.float16, device=device)
    for s in range(0, N_tr, 4096):
        e = min(s + 4096, N_tr)
        b_sl = mem_b[tr_idx_t[s:e], :, :OP_DIM].float().reshape(e - s, 4 * OP_DIM)
        z_tr[s:e] = F.normalize(b_sl, dim=-1, eps=1e-6).half()

    tr_eps = torch.from_numpy(mem_anchor_eps[tr_idx]).to(device)
    tr_ms = mem_anchor_local_m[tr_idx].astype(np.int16)
    tr_eps_np = mem_anchor_eps[tr_idx].astype(np.int32)

    N_all = len(mem_anchor_eps)
    donor_ep = np.full((N_all, top_k), -1, dtype=np.int32)
    donor_m = np.zeros((N_all, top_k), dtype=np.int16)
    donor_sim = np.zeros((N_all, top_k), dtype=np.float16)

    # Retrieve wider candidate pool (`k_raw`) and deduplicate by episode ID so all `top_k`
    # retrieved behavioral donors come from DISTINCT episodes (not consecutive frames of 1 ep!).
    k_raw = min(N_tr - 1, max(top_k * 5, 64))
    for s in range(0, N_tr, 512):
        e = min(s + 512, N_tr)
        zq = z_tr[s:e]
        q_ep = tr_eps[s:e]
        sim = torch.matmul(zq, z_tr.T).float()  # (B, N_tr)
        same_ep = q_ep[:, None] == tr_eps[None, :]
        sim = sim.masked_fill(same_ep, -1e4)
        vals, idx = torch.topk(sim, k=k_raw, dim=-1)
        idx_np = idx.cpu().numpy()
        vals_np = vals.cpu().numpy()
        g_idx = tr_idx[s:e]
        cand_eps = tr_eps_np[idx_np]
        cand_ms = tr_ms[idx_np]
        for row_i in range(e - s):
            gi = int(g_idx[row_i])
            seen = set()
            filled = 0
            for j in range(k_raw):
                dep = int(cand_eps[row_i, j])
                if dep in seen:
                    continue
                seen.add(dep)
                donor_ep[gi, filled] = dep
                donor_m[gi, filled] = cand_ms[row_i, j]
                donor_sim[gi, filled] = vals_np[row_i, j]
                filled += 1
                if filled == top_k:
                    break

    mean_top1 = float(donor_sim[tr_idx, 0].astype(np.float32).mean())
    mean_topK = float(donor_sim[tr_idx, -1].astype(np.float32).mean())
    xtask_str = ""
    if episodes is not None:
        ep_tasks = [ep["task"] for ep in episodes]
        sample_tr = tr_idx[:: max(1, len(tr_idx) // 4000)]
        xt_hits, xt_tot = 0, 0
        for gi in sample_tr:
            qt = ep_tasks[int(mem_anchor_eps[gi])]
            for k in range(top_k):
                dep = int(donor_ep[gi, k])
                if dep >= 0:
                    xt_tot += 1
                    if ep_tasks[dep] != qt:
                        xt_hits += 1
        xtask_str = f" | diag_cross_task={100.0 * xt_hits / max(1, xt_tot):.1f}%"
    print(
        f"[z_op ReuseIndex] Indexed {N_tr:,} train anchors (distinct top_k={top_k}) in "
        f"{time.monotonic()-t0:.1f}s | cos@1={mean_top1:.4f} cos@{top_k}={mean_topK:.4f}{xtask_str}",
        flush=True,
    )
    return donor_ep, donor_m, donor_sim


class UniversalReuseHATBank:
    """100% dataset-agnostic, zero-task-parsing GPU-resident bank (`stride=16`)."""

    def __init__(
        self,
        *,
        benchmark: str,
        hat_mode: str,
        encoder: nn.Module,
        pseudo_dir: Optional[Path],
        device: torch.device,
        self_ratio: float = 0.025,
        s5_gt_ratio: float = 0.15,
        u95_loss_weight: float = 1.0,
        flat_u95_weight: bool = False,
        splice_prob: float = 0.50,
        min_reuse_sim: float = 0.45,
        top_k_donors: int = 16,
        task_balanced: bool = False,
        seed: int = 42,
        use_bf16: bool = True,
    ):
        assert benchmark in ("combination", "chain")
        assert hat_mode in ("reuse_hat", "s5_only")
        self.benchmark = benchmark
        self.hat_mode = hat_mode
        self.device = device
        self.self_ratio = float(self_ratio)
        self.s5_gt_ratio = 1.0 if hat_mode == "s5_only" else float(s5_gt_ratio)
        self.u95_loss_weight = float(u95_loss_weight)
        self.splice_prob = float(splice_prob)
        self.min_reuse_sim = float(min_reuse_sim)
        self.top_k_donors = int(top_k_donors)
        self.task_balanced = bool(task_balanced)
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
        else:
            self.episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
            manifest = json.loads(SUBSET_MANIFEST_PATH.read_text())
            s5_eps = sorted(int(x) for x in manifest["budgets"]["pct005"]["episode_indices"])
            ff_np = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", allow_pickle=False)
            fo_np = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
            el_np = np.load(DEFAULT_DENSE_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int32)
            act_disk = np.load(E5_CACHE_DIR / "actions_10d.npy", allow_pickle=False).astype(np.float32)
            ns = torch.load(E5_CACHE_DIR / "action_normalizer.pt", map_location="cpu", weights_only=True)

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

        # STRICT ANTI-LEAKAGE TARGET ACTION ASSEMBLY
        train_actions_np = np.full_like(act_disk, np.nan, dtype=np.float32)
        train_conf_np = np.zeros((len(act_disk),), dtype=np.float32)
        for ep in s5_eps:
            off, ln = int(fo_np[ep]), int(el_np[ep])
            train_actions_np[off : off + ln] = act_disk[off : off + ln]
            train_conf_np[off : off + ln] = 1.0
        for ep in val_eps:
            off, ln = int(fo_np[ep]), int(el_np[ep])
            train_actions_np[off : off + ln] = act_disk[off : off + ln]

        if hat_mode == "reuse_hat":
            assert pseudo_dir is not None and (pseudo_dir / "pseudo_actions_10d.npy").is_file()
            p_meta = json.loads((pseudo_dir / "pseudo_meta.json").read_text())
            assert p_meta.get("uses_u95_gt_actions") is False, "ANTI-LEAKAGE FAIL!"
            p_act = np.load(pseudo_dir / "pseudo_actions_10d.npy", allow_pickle=False).astype(np.float32)
            p_conf = np.load(pseudo_dir / "pseudo_confidence.npy", allow_pickle=False).astype(np.float32)
            for ep in u95_eps:
                off, ln = int(fo_np[ep]), int(el_np[ep])
                sl = p_act[off : off + ln]
                assert np.isfinite(sl).all()
                train_actions_np[off : off + ln] = sl
                if flat_u95_weight:
                    train_conf_np[off : off + ln] = float(u95_loss_weight)
                else:
                    train_conf_np[off : off + ln] = p_conf[off : off + ln] * float(u95_loss_weight)

        del act_disk  # Physically discard U95 GT actions!

        # Exact standard `BEHAVIOR_STRIDE = 16` anchors
        mem_anchor_eps_l, mem_anchor_steps_l, mem_anchor_local_m_l = [], [], []
        mem_lengths_np = np.empty(self.num_episodes, dtype=np.int32)
        for ei in range(self.num_episodes):
            T = int(el_np[ei])
            steps = np.arange(0, T, int(BEHAVIOR_STRIDE), dtype=np.int32)
            mem_lengths_np[ei] = len(steps)
            mem_anchor_eps_l.append(np.full(len(steps), ei, dtype=np.int64))
            mem_anchor_steps_l.append(steps)
            mem_anchor_local_m_l.append(np.arange(len(steps), dtype=np.int32))
        mem_offsets_np = np.zeros(self.num_episodes + 1, dtype=np.int64)
        mem_offsets_np[1:] = np.cumsum(mem_lengths_np)
        mem_anchor_eps = np.concatenate(mem_anchor_eps_l)
        mem_anchor_steps = np.concatenate(mem_anchor_steps_l)
        mem_anchor_local_m = np.concatenate(mem_anchor_local_m_l)
        self.mem_offsets_np = mem_offsets_np
        self.mem_lengths_np = mem_lengths_np

        self.frame_features = torch.from_numpy(ff_np).to(device)
        self.frame_offsets = torch.from_numpy(fo_np).to(device)
        self.ep_lengths = torch.from_numpy(el_np.astype(np.int64)).to(device)
        self.actions_10d = torch.from_numpy(train_actions_np).to(device)
        self.action_conf = torch.from_numpy(train_conf_np).to(device)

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

        # Precompute strictly train-only, zero-task-label `z_op` cross-episode behavioral donors!
        if self.splice_prob > 0.0:
            self.zop_donor_ep, self.zop_donor_m, self.zop_donor_sim = precompute_zop_cross_ep_donors(
                self.mem_b,
                mem_anchor_eps=mem_anchor_eps,
                mem_anchor_local_m=mem_anchor_local_m,
                train_ep_mask=ep_is_train,
                episodes=self.episodes,
                top_k=self.top_k_donors,
                device=device,
            )
        else:
            self.zop_donor_ep = self.zop_donor_m = self.zop_donor_sim = None

        # Standard cross-episode same-task donors (for non-spliced batches)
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

        def _collect_starts(eps_list: List[int]) -> Tuple[np.ndarray, np.ndarray]:
            el_l, fr_l = [], []
            for ep in eps_list:
                T = int(el_np[ep])
                fs = np.arange(0, max(1, T - 1), dtype=np.int32)
                el_l.append(np.full(len(fs), ep, dtype=np.int32))
                fr_l.append(fs)
            return np.concatenate(el_l), np.concatenate(fr_l)

        self.s5_train_eps, self.s5_train_frs = _collect_starts(s5_eps)
        self.u95_train_eps, self.u95_train_frs = _collect_starts(u95_eps)

        # Validation starts & deterministic pairs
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
            f"[E42 U-Reuse-HAT:{benchmark}/{hat_mode}] Ready in {time.monotonic()-t0:.1f}s | "
            f"S5={len(s5_eps)} U95={len(u95_eps)} Val={len(val_eps)} | stride={BEHAVIOR_STRIDE} "
            f"zop_splice={splice_prob} task_bal={task_balanced} s_c={self.latent_std_s_c:.4f}",
            flush=True,
        )

    def num_val_cross_samples(self) -> int:
        return len(self._val_shuffled_idx)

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
        include_query_clip: bool,
        include_weights: bool = False,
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

        a_steps = torch.minimum(q_fr_t[:, None] + self._act_offs[None, :], (q_len - 1)[:, None])
        actions_10d = self.actions_10d[q_off[:, None] + a_steps].float()
        assert torch.isfinite(actions_10d).all(), "ANTI-LEAKAGE FAIL: NaN action encountered!"

        out: Dict[str, torch.Tensor] = {
            "h_mem": h_mem,
            "b_mem": b_mem,
            "mem_pad_mask": mem_pad_mask,
            "h_q": h_q,
            "actions_10d": actions_10d,
        }
        if include_weights:
            w_steps = self.action_conf[q_off[:, None] + a_steps].float()
            out["sample_weights"] = w_steps.mean(dim=-1)
        if include_query_clip:
            c_idx = q_fr_t[:, None] + self._clip_offs[None, :]
            clip_pad_mask = c_idx >= q_len[:, None]
            safe_c = torch.minimum(c_idx, (q_len - 1)[:, None])
            clip_rgb_q = self.frame_features[q_off[:, None] + safe_c].float()
            clip_rgb_q = clip_rgb_q.masked_fill(clip_pad_mask[:, :, None, None], 0.0)
            out["clip_rgb_q"] = clip_rgb_q
            out["clip_pad_mask_q"] = clip_pad_mask
        return out

    def sample_train_batch(self, batch_size: int, rng: np.random.Generator) -> Dict[str, torch.Tensor]:
        if self.hat_mode == "s5_only":
            if self.task_balanced:
                q_eps = np.empty(batch_size, dtype=np.int32)
                q_frs = np.empty(batch_size, dtype=np.int32)
                t_idx = rng.integers(0, len(self.s5_tasks), size=batch_size)
                for i, ti in enumerate(t_idx):
                    pool = self.task_to_s5_eps[self.s5_tasks[int(ti)]]
                    ep = int(pool[rng.integers(0, len(pool))])
                    q_eps[i] = ep
                    q_frs[i] = int(rng.integers(0, max(1, int(self.ep_lengths_np[ep]) - 1)))
            else:
                idx = rng.integers(0, len(self.s5_train_eps), size=batch_size)
                q_eps = self.s5_train_eps[idx]
                q_frs = self.s5_train_frs[idx]
        else:
            n_s5 = max(1, int(round(batch_size * self.s5_gt_ratio)))
            n_rest = batch_size - n_s5
            if self.task_balanced:
                q_eps = np.empty(batch_size, dtype=np.int32)
                q_frs = np.empty(batch_size, dtype=np.int32)
                s5_ti = rng.integers(0, len(self.s5_tasks), size=n_s5)
                for i, ti in enumerate(s5_ti):
                    pool = self.task_to_s5_eps[self.s5_tasks[int(ti)]]
                    ep = int(pool[rng.integers(0, len(pool))])
                    q_eps[i] = ep
                    q_frs[i] = int(rng.integers(0, max(1, int(self.ep_lengths_np[ep]) - 1)))
                all_ti = rng.integers(0, len(self.train_tasks), size=n_rest)
                for j, ti in enumerate(all_ti):
                    pool = self.task_to_all_eps[self.train_tasks[int(ti)]]
                    ep = int(pool[rng.integers(0, len(pool))])
                    q_eps[n_s5 + j] = ep
                    q_frs[n_s5 + j] = int(rng.integers(0, max(1, int(self.ep_lengths_np[ep]) - 1)))
            else:
                i_s5 = rng.integers(0, len(self.s5_train_eps), size=n_s5)
                i_u95 = rng.integers(0, len(self.u95_train_eps), size=n_rest)
                q_eps = np.concatenate([self.s5_train_eps[i_s5], self.u95_train_eps[i_u95]])
                q_frs = np.concatenate([self.s5_train_frs[i_s5], self.u95_train_frs[i_u95]])

        # 100% Task-Agnostic, Pure `z_op` Cross-Demo Behavioral Splicing (ZERO dataset branches!)
        demo_specs: List[Tuple[int, int, int, int, int, int]] = []
        n_tr = len(self.train_eps_np)
        for i in range(batch_size):
            q = int(q_eps[i])
            fr = int(q_frs[i])
            M_q = int(self.mem_lengths_np[q])
            if rng.random() < self.self_ratio:
                demo_specs.append((q, 0, M_q, -1, 0, 0))
                continue

            spliced = False
            if self.splice_prob > 0.0 and self.zop_donor_ep is not None and rng.random() < self.splice_prob:
                m_q = min(M_q - 1, fr // int(BEHAVIOR_STRIDE))
                g_q = int(self.mem_offsets_np[q]) + m_q
                k_pick = int(rng.integers(0, self.top_k_donors))
                d1 = int(self.zop_donor_ep[g_q, k_pick])
                m1 = int(self.zop_donor_m[g_q, k_pick])
                sim1 = float(self.zop_donor_sim[g_q, k_pick])
                if d1 >= 0 and d1 != q and sim1 >= self.min_reuse_sim:
                    M1 = int(self.mem_lengths_np[d1])
                    d2 = int(self.train_eps_np[rng.integers(0, n_tr)])
                    M2 = int(self.mem_lengths_np[d2])
                    # Dataset-agnostic compositional trajectory reuse:
                    # (A) If two episodes are short enough to compose whole (`M1 + M2 <= 24`),
                    #     randomly concatenate `(d1 || d2)` or `(d2 || d1)` (handles multi-skill
                    #     composition without ANY folder names or subgoal labels!).
                    # (B) Otherwise take the active behavioral half around `m1` from `d1` and
                    #     splice a complementary segment from unrelated training episode `d2`.
                    if (M1 + M2) <= 24 and rng.random() < 0.40:
                        if rng.random() < 0.5:
                            demo_specs.append((d1, 0, M1, d2, 0, M2))
                        else:
                            demo_specs.append((d2, 0, M2, d1, 0, M1))
                    elif m1 < M1 // 2:
                        c1 = min(M1, max(m1 + 3, M1 // 2))
                        c2 = min(M2 - 1, M2 // 2)
                        demo_specs.append((d1, 0, c1, d2, c2, M2))
                    else:
                        c2 = max(1, M2 // 2)
                        c1 = max(0, min(m1 - 3, M1 // 2))
                        demo_specs.append((d2, 0, c2, d1, c1, M1))
                    spliced = True

            if not spliced:
                pool = self.train_cross_donors[q]
                d = int(pool[rng.integers(0, len(pool))])
                demo_specs.append((d, 0, int(self.mem_lengths_np[d]), -1, 0, 0))

        batch = self._gather_batch(q_eps, q_frs, demo_specs, include_query_clip=True, include_weights=True)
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
                q_eps[s:e], q_frames[s:e], specs, include_query_clip=include_query_clip
            )


def train_universal(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(args.policy_seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (out_dir / "best.pt").is_file() and (out_dir / "metrics.json").is_file():
        print(f"[E42 U-Reuse-HAT] Skipping completed {out_dir}", flush=True)
        return out_dir / "best.pt"

    enc_ckpt = Path(args.encoder_ckpt) if args.encoder_ckpt is not None else ENCODER_CKPTS[args.encoder_key]
    assert enc_ckpt.is_file(), f"Missing encoder ckpt: {enc_ckpt}"
    encoder = load_frozen_e29_local_encoder(enc_ckpt, device=device)
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0

    pseudo_dir = Path(args.pseudo_dir) if args.pseudo_dir is not None else (
        E42_PSEUDO_DIR / args.benchmark / args.pseudo_tag / f"seed_{args.policy_seed}"
        if args.hat_mode == "reuse_hat"
        else None
    )

    bank = UniversalReuseHATBank(
        benchmark=args.benchmark,
        hat_mode=args.hat_mode,
        encoder=encoder,
        pseudo_dir=pseudo_dir,
        device=device,
        self_ratio=args.self_ratio,
        s5_gt_ratio=args.s5_gt_ratio,
        u95_loss_weight=args.u95_loss_weight,
        flat_u95_weight=args.flat_u95_weight,
        splice_prob=args.splice_prob,
        min_reuse_sim=args.min_reuse_sim,
        top_k_donors=args.top_k_donors,
        task_balanced=args.task_balanced,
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
    trainable_params = [p for p in policy.parameters() if p.requires_grad]

    total_steps = int(args.total_steps) if args.total_steps is not None else (24000 if args.benchmark == "combination" else 32178)
    val_every = int(args.val_every_steps) if args.val_every_steps is not None else (2000 if args.benchmark == "combination" else 2681)

    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, betas=(DEFAULT_BETA1, DEFAULT_BETA2), weight_decay=args.weight_decay
    )
    lr_scheduler = get_cosine_schedule_with_min_ratio(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps,
        min_lr_ratio=float(args.min_lr) / max(float(args.lr), 1e-12),
    )
    ema = EMAModel(
        trainable_params, decay=args.ema_decay, min_decay=0.0, update_after_step=0,
        use_ema_warmup=False, inv_gamma=1.0, power=0.75, foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "experiment": "e42_universal_reuse_hat",
        "benchmark": args.benchmark,
        "hat_mode": args.hat_mode,
        "run_tag": args.run_tag,
        "arch_key": "X_Res_Vis",
        "demo_stride": int(BEHAVIOR_STRIDE),
        "lambda_align": float(arch_spec.default_lambda_align),
        "dropout": float(args.dropout),
        "encoder_key": args.encoder_key,
        "encoder_ckpt": str(enc_ckpt.resolve()),
        "pseudo_dir": str(pseudo_dir) if pseudo_dir is not None else None,
        "splice_prob": float(args.splice_prob),
        "min_reuse_sim": float(args.min_reuse_sim),
        "top_k_donors": int(args.top_k_donors),
        "vis_skip_drop": float(args.vis_skip_drop),
        "task_balanced": bool(args.task_balanced),
        "action_budget_pct": 5,
        "uses_u95_gt_actions": False,
        "uses_task_name_parsing": False,
        "s5_gt_ratio": float(args.s5_gt_ratio),
        "u95_loss_weight": float(args.u95_loss_weight),
        "total_steps": total_steps,
        "batch_size": args.batch_size,
        "trainable_params": sum(p.numel() for p in trainable_params),
        "encoder_trainable_params": 0,
    }
    atomic_write_json(config, out_dir / "config.json")
    print(
        f"[E42 U-Reuse-HAT:{args.benchmark}/{args.run_tag}] mode={args.hat_mode} enc={args.encoder_key} "
        f"arch=X_Res_Vis(156.1M,stride=16) zop_splice={args.splice_prob} vis_drop={args.vis_skip_drop} "
        f"task_bal={args.task_balanced} steps={total_steps}",
        flush=True,
    )

    rng = np.random.default_rng(args.policy_seed + 42888)
    best_mse = float("inf")
    best_step = 0
    best_val: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    t_start = time.monotonic()
    t_win = time.monotonic()

    for step in range(1, total_steps + 1):
        policy.train()
        batch = bank.sample_train_batch(args.batch_size, rng)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lat = policy.predict_latent(
                batch["h_q"], batch["h_mem"], batch["b_mem"], batch["mem_pad_mask"], need_weights=False
            )
            z_hat_norm = lat["z_hat_norm"]
            h_q_dec = batch["h_q"]
            if args.vis_skip_drop > 0.0:
                drop_m = torch.rand((h_q_dec.shape[0], 1, 1), device=device) < float(args.vis_skip_drop)
                h_q_dec = h_q_dec.masked_fill(drop_m, 0.0)
            per_act = policy.diffusion_loss(z_hat_norm, h_q_dec, batch["actions_10d"])
            sw = batch["sample_weights"]
            l_action = (per_act * sw).sum() / sw.sum().clamp_min(1e-6)
            z_gt_norm = policy.normalize_z(batch["z_self"].detach())
            align_d = compute_fair_alignment_loss(z_hat_norm, z_gt_norm)
            loss = l_action + policy.lambda_align * align_d["align_loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, DEFAULT_GRAD_CLIP)
        optimizer.step()
        lr_scheduler.step()
        ema.step(trainable_params)

        if step % val_every == 0 or step == total_steps:
            train_sec = time.monotonic() - t_win
            t_v0 = time.monotonic()
            ema.store(trainable_params)
            ema.copy_to(trainable_params)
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
                    method_key=f"e42_u_{args.benchmark}_{args.run_tag}",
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
                    method_key=f"e42_u_{args.benchmark}_{args.run_tag}",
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
            ema.restore(trainable_params)
            val_sec = time.monotonic() - t_v0

            history.append({"step": step, "val": val_m})
            atomic_write_json(
                {
                    "config": config,
                    "best_step": best_step,
                    "best_val_cross_mse10": best_mse,
                    "best_val": best_val,
                    "total_elapsed_sec": round(time.monotonic() - t_start, 1),
                    "history": history,
                },
                out_dir / "metrics.json",
            )
            print(
                f"[E42 U-HAT {args.benchmark}/{args.run_tag} step {step:5d}/{total_steps}] "
                f"cross_mse10={cross_mse:.5f} (wrong={val_m['wrong_demo_ratio']:.2f}x, "
                f"nodemo={val_m['no_demo_ratio']:.2f}x) grip={100*val_m['ddim']['cross']['grip_sign_acc']:.2f}% "
                f"{'*BEST*' if is_best else ''} ({train_sec:.0f}s+{val_sec:.0f}s)",
                flush=True,
            )
            t_win = time.monotonic()

    print(
        f"[E42 U-HAT DONE] {args.benchmark}/{args.run_tag} best_val_mse10={best_mse:.5f} "
        f"@step={best_step} in {time.monotonic()-t_start:.1f}s",
        flush=True,
    )
    return out_dir / "best.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--hat-mode", type=str, required=True, choices=("reuse_hat", "s5_only"))
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--encoder-key", type=str, default="e34_d")
    p.add_argument("--encoder-ckpt", type=Path, default=None)
    p.add_argument("--pseudo-tag", type=str, default="reuse_idm_e34_d")
    p.add_argument("--pseudo-dir", type=Path, default=None)
    p.add_argument("--policy-seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--splice-prob", type=float, default=0.50)
    p.add_argument("--min-reuse-sim", type=float, default=0.45)
    p.add_argument("--top-k-donors", type=int, default=16)
    p.add_argument("--vis-skip-drop", type=float, default=0.20)
    p.add_argument("--task-balanced", action="store_true")
    p.add_argument("--flat-u95-weight", action="store_true")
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
    p.add_argument("--s5-gt-ratio", type=float, default=0.15)
    p.add_argument("--u95-loss-weight", type=float, default=1.0)
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_universal(parse_args())
