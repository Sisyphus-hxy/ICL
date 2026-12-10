#!/usr/bin/env python3
"""E42-v2 `Reuse-ACL` Trainer: Reuse-Action-Conditioned Compositional HAT (Strictly 5% GT).

Combines ALL four Reuse-driven upgrades on top of `Reuse-HAT`:
  1. Dense Stride-8 Demo Memory (`M = 2x` finer temporal granularity for grasp & fine placement).
  2. Demo-Side Reuse-IDM Action Memory (`a_mem_norm`, shape `(M, 16, 10)`):
     Computed STRICTLY from RGB videos via the frozen 5%-S5-trained `Reuse-IDM` (cross-episode
     self-exclusion on S5 so training/val/test demos share the exact same RGB-only distribution!).
  3. Task-Balanced Sampling + Compositional Cross-Demo Reuse Splicing (`p_splice = 0.50`):
     Balances all 164 Combination / 311 Chain training tasks (eliminating `train_cov2` 20x
     under-sampling and rare `bowl_in_bowl` 16x under-sampling) AND splices `(Phase 1 from d1)
     + (Phase 2 from d2)` across training tasks so the policy learns true compositional Demo
     following instead of memorizing seen `(Phase 1 -> Phase 2)` shortcuts.
  4. Visual-Skip Conditioning Dropout (`0.25`) + Auxiliary Action-Readout Supervision (`0.10`):
     Directly trains the Reader's cross-attention weights `w_anchor` to retrieve the exact
     Demo anchor whose Reuse-IDM action matches the query step.

STRICT ANTI-LEAKAGE:
  - U95 GT actions are NEVER accessed (`del act_disk` after masking to `NaN`).
  - Val/Test GT actions are NEVER accessed for training or `a_mem_norm` computation.
  - Splicing uses ONLY `fold == "train"` episodes and training task splits.
"""

from __future__ import annotations

import argparse
import json
import re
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
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.train import get_cosine_schedule_with_min_ratio
from e9 import DEFAULT_DENSE_CACHE_DIR
from e20.encoders import compute_mem_b_and_latent_stats
from e20.policy import compute_fair_alignment_loss
from e21 import ACTION_DIM_10D, ACTION_HORIZON, EMBED_DIM, NUM_BEHAVIOR_TOKENS, NUM_QUERY_TOKENS
from e21.train import _compute_action_metrics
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
from e29.train_downstream import load_frozen_e29_local_encoder
from e30 import LOCAL_WINDOW_LEN
from e30.cache_combination import COMBO_CACHE_DIR

from e42 import E42_IDM_DIR, E42_PSEUDO_DIR, ENCODER_CKPTS, REPO_ROOT, ensure_dirs
from e42.acl_policy import ReuseACLPolicy
from e42.reuse_idm import (
    ReuseHindsightIDM,
    S5ReuseActionBank,
    _gather_hindsight_vis,
    encode_clips_3windows,
    load_benchmark_data_strict_s5,
)

E5_CACHE_DIR = REPO_ROOT / "e5" / "outputs" / "cache"


def _parse_combo_src_dst(task: str) -> Tuple[Optional[str], Optional[str]]:
    parts = task.split("_and_place_it_")
    if len(parts) != 2:
        return None, None
    return parts[0], parts[1]


def _parse_chain_s1_s2(task: str) -> Tuple[Optional[str], Optional[str]]:
    bare = task.split("/", 1)[-1]
    parts = bare.split("_and_then_")
    if len(parts) != 2:
        return None, None
    return parts[0], parts[1]


@torch.no_grad()
def load_or_compute_rgb_only_a_mem(
    *,
    benchmark: str,
    idm_ckpt: Path,
    encoder: nn.Module,
    stride: int,
    cache_path: Path,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute/load strictly RGB-only `a_mem_norm (N_anc, 16, 10)` fp16 for ALL episodes at `stride`.

    Uses `ep_query = ep_t` so S5 episodes NEVER retrieve themselves from `S5ReuseActionBank`!
    """
    if cache_path.is_file():
        z = np.load(cache_path, allow_pickle=False)
        if int(z["stride"]) == int(stride):
            print(f"[E42 ACL] Loaded cached RGB-only a_mem (stride={stride}) from {cache_path}", flush=True)
            return z["a_mem_norm"], z["mem_offsets"], z["mem_lengths"], z["mem_anchor_steps"]

    t0 = time.monotonic()
    data = load_benchmark_data_strict_s5(benchmark, device=device)
    el_np = data["ep_lengths_np"]
    num_eps = len(el_np)

    pl = torch.load(idm_ckpt, map_location="cpu", weights_only=False)
    idm_mode = str(pl["idm_mode"])
    cfg_json = idm_ckpt.parent / "config.json"
    cfg = json.loads(cfg_json.read_text()) if cfg_json.is_file() else {}
    idm = ReuseHindsightIDM(
        idm_mode=idm_mode,
        d_model=int(cfg.get("d_model", 512)),
        num_layers=int(cfg.get("num_layers", 6)),
        top_k=int(cfg.get("top_k", 8)),
        dropout=float(cfg.get("dropout", 0.15)),
    ).to(device)
    idm.load_state_dict(pl["model"], strict=True)
    idm.eval()

    s5_bank = (
        S5ReuseActionBank(data=data, encoder=encoder, stride=int(cfg.get("bank_stride", 2)), device=device)
        if idm_mode == "reuse_idm"
        else None
    )

    anc_eps_l, anc_steps_l = [], []
    mem_lengths = np.empty(num_eps, dtype=np.int32)
    for ei in range(num_eps):
        T = int(el_np[ei])
        steps = np.arange(0, T, int(stride), dtype=np.int32)
        mem_lengths[ei] = len(steps)
        anc_eps_l.append(np.full(len(steps), ei, dtype=np.int64))
        anc_steps_l.append(steps)
    mem_offsets = np.zeros(num_eps + 1, dtype=np.int64)
    mem_offsets[1:] = np.cumsum(mem_lengths)
    anc_eps = np.concatenate(anc_eps_l)
    anc_steps = np.concatenate(anc_steps_l)
    N = len(anc_eps)

    ff = data["frame_features"]
    fo = data["frame_offsets"]
    el = data["ep_lengths"]

    a_mem_norm = np.empty((N, ACTION_HORIZON, ACTION_DIM_10D), dtype=np.float16)
    for s in range(0, N, 512):
        e = min(s + 512, N)
        ep_t = torch.from_numpy(anc_eps[s:e]).to(device)
        fr_t = torch.from_numpy(anc_steps[s:e].astype(np.int64)).to(device)
        vis_w = _gather_hindsight_vis(ff, fo, el, ep_t, fr_t)
        if idm_mode in ("enc_only", "reuse_idm"):
            beh_t, z_op = encode_clips_3windows(encoder, ff, fo, el, ep_t, fr_t)
        else:
            beh_t, z_op = None, None
        if s5_bank is not None:
            # Cross-episode exclusion (`ep_query = ep_t`) guarantees ZERO self-leakage on S5 demos!
            a_don, a_pri, d_sim, d_w = s5_bank.retrieve_topk(z_op, ep_query=ep_t, k=idm.top_k)
        else:
            a_don = a_pri = d_sim = d_w = None
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred_n, _ = idm(vis_w, beh_t, a_don, a_pri, d_sim, d_w)
        a_mem_norm[s:e] = pred_n.float().clamp(-2.5, 2.5).half().cpu().numpy()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp.npz")
    np.savez(
        tmp_path,
        stride=np.int32(stride),
        a_mem_norm=a_mem_norm,
        mem_offsets=mem_offsets,
        mem_lengths=mem_lengths,
        mem_anchor_steps=anc_steps,
    )
    tmp_path.replace(cache_path)
    del data, idm, s5_bank
    torch.cuda.empty_cache()
    print(
        f"[E42 ACL] Computed RGB-only a_mem_norm ({N:,} stride-{stride} anchors, "
        f"{a_mem_norm.nbytes/(1024**2):.1f} MB) in {time.monotonic()-t0:.1f}s -> {cache_path}",
        flush=True,
    )
    return a_mem_norm, mem_offsets, mem_lengths, anc_steps


class E42ACLTransferBank:
    """GPU-resident bank with Stride-8 Reuse-Action Memory + Task-Balanced Compositional Splicing."""

    def __init__(
        self,
        *,
        benchmark: str,
        encoder: nn.Module,
        pseudo_dir: Path,
        a_mem_norm_np: np.ndarray,
        mem_offsets_np: np.ndarray,
        mem_lengths_np: np.ndarray,
        mem_anchor_steps_np: np.ndarray,
        demo_stride: int = 8,
        device: torch.device,
        self_ratio: float = 0.025,
        s5_gt_ratio: float = 0.25,
        u95_loss_weight: float = 0.85,
        splice_prob: float = 0.50,
        task_balanced: bool = True,
        use_a_mem: bool = True,
        only_s5: bool = False,
        seed: int = 42,
        use_bf16: bool = True,
    ):
        t0 = time.monotonic()
        self.benchmark = benchmark
        self.demo_stride = int(demo_stride)
        self.device = device
        self.self_ratio = float(self_ratio)
        self.s5_gt_ratio = 1.0 if only_s5 else float(s5_gt_ratio)
        self.u95_loss_weight = float(u95_loss_weight)
        self.splice_prob = float(splice_prob)
        self.task_balanced = bool(task_balanced)
        self.use_a_mem = bool(use_a_mem)
        self.only_s5 = bool(only_s5)
        self._encoder = encoder
        self._use_bf16 = use_bf16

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
        self.mem_offsets_np = mem_offsets_np
        self.mem_lengths_np = mem_lengths_np

        s5_set = set(s5_eps)
        train_eps = [i for i, e in enumerate(self.episodes) if e["fold"] == "train"]
        u95_eps = [i for i in train_eps if i not in s5_set]
        val_eps = [i for i, e in enumerate(self.episodes) if e["fold"] == "val"]
        assert s5_set.issubset(set(train_eps)) and not (set(train_eps) & set(val_eps))
        self.s5_eps = s5_eps
        self.u95_eps = u95_eps
        self.train_eps = train_eps
        self.val_eps = val_eps

        # STRICT ANTI-LEAKAGE target action assembly
        p_meta = json.loads((pseudo_dir / "pseudo_meta.json").read_text())
        assert p_meta.get("uses_u95_gt_actions") is False, "ANTI-LEAKAGE FAIL!"
        p_act = np.load(pseudo_dir / "pseudo_actions_10d.npy", allow_pickle=False).astype(np.float32)
        p_conf = np.load(pseudo_dir / "pseudo_confidence.npy", allow_pickle=False).astype(np.float32)

        train_actions_np = np.full_like(act_disk, np.nan, dtype=np.float32)
        train_conf_np = np.zeros((len(act_disk),), dtype=np.float32)
        for ep in s5_eps:
            off, ln = int(fo_np[ep]), int(el_np[ep])
            train_actions_np[off : off + ln] = act_disk[off : off + ln]
            train_conf_np[off : off + ln] = 1.0
        for ep in val_eps:
            off, ln = int(fo_np[ep]), int(el_np[ep])
            train_actions_np[off : off + ln] = act_disk[off : off + ln]
        for ep in u95_eps:
            off, ln = int(fo_np[ep]), int(el_np[ep])
            sl = p_act[off : off + ln]
            assert np.isfinite(sl).all()
            train_actions_np[off : off + ln] = sl
            train_conf_np[off : off + ln] = p_conf[off : off + ln] * float(u95_loss_weight)
        del act_disk  # Physically discard U95 GT actions!

        # Reconstruct mem_anchor_eps for stride-8 anchors
        mem_anchor_eps = np.repeat(np.arange(self.num_episodes, dtype=np.int64), mem_lengths_np)
        assert len(mem_anchor_eps) == len(mem_anchor_steps_np) == len(a_mem_norm_np)

        self.frame_features = torch.from_numpy(ff_np).to(device)
        self.frame_offsets = torch.from_numpy(fo_np).to(device)
        self.ep_lengths = torch.from_numpy(el_np.astype(np.int64)).to(device)
        self.actions_10d = torch.from_numpy(train_actions_np).to(device)
        self.action_conf = torch.from_numpy(train_conf_np).to(device)

        a_ep_t = torch.from_numpy(mem_anchor_eps).to(device)
        a_st_t = torch.from_numpy(mem_anchor_steps_np.astype(np.int64)).to(device)
        a_prev_t = (a_st_t - 1).clamp_min(0)
        a_off = self.frame_offsets[a_ep_t]
        self.mem_h = (
            torch.stack([self.frame_features[a_off + a_prev_t], self.frame_features[a_off + a_st_t]], dim=1)
            .reshape(len(mem_anchor_eps), NUM_QUERY_TOKENS, EMBED_DIM)
            .contiguous()
        )
        self.mem_offsets = torch.from_numpy(mem_offsets_np).to(device)
        self.mem_lengths = torch.from_numpy(mem_lengths_np.astype(np.int64)).to(device)
        self.mem_a_norm = (
            torch.from_numpy(a_mem_norm_np).to(device)
            if self.use_a_mem
            else torch.zeros_like(torch.from_numpy(a_mem_norm_np)).to(device)
        )

        ep_is_train = np.array([e["fold"] == "train" for e in self.episodes], dtype=bool)
        train_mem_mask = ep_is_train[mem_anchor_eps]
        self.mem_b, self.z_mean, self.latent_std_s_c, self.latent_stats = compute_mem_b_and_latent_stats(
            encoder,
            frame_features=self.frame_features,
            frame_offsets=self.frame_offsets,
            ep_lengths=self.ep_lengths,
            mem_anchor_eps=mem_anchor_eps,
            mem_anchor_steps=mem_anchor_steps_np,
            train_mem_mask=train_mem_mask,
            device=device,
            batch_size=1024,
            use_bf16=use_bf16,
        )

        # Detect phase-boundary anchor `m_split[ep]` strictly from RGB-only `a_mem_norm`!
        # On Combination: first anchor where inferred gripper > 0.0 (grasp close).
        # On Chain: temporal midpoint `M // 2`.
        self.ep_m_split = np.zeros(self.num_episodes, dtype=np.int32)
        grip_scale = float(self.action_normalizer.scale[9].item())
        grip_off = float(self.action_normalizer.offset[9].item())
        for ei in range(self.num_episodes):
            M = int(mem_lengths_np[ei])
            if benchmark == "combination":
                lo, hi = int(mem_offsets_np[ei]), int(mem_offsets_np[ei + 1])
                # Unnormalize mean gripper over first 8 steps of each stride-8 anchor
                g_raw = a_mem_norm_np[lo:hi, :8, 9].astype(np.float32).mean(axis=-1) * grip_scale + grip_off
                closed = np.flatnonzero(g_raw > 0.15)
                mg = int(closed[0]) if len(closed) > 0 else (M // 2)
                self.ep_m_split[ei] = int(np.clip(mg, 2, max(2, M - 3)))
            else:
                self.ep_m_split[ei] = int(np.clip(M // 2, 2, max(2, M - 3)))

        # Task-grouped pools for Task-Balanced Sampling & Compositional Reuse Splicing (TRAIN ONLY!)
        by_task_tr: Dict[str, List[int]] = defaultdict(list)
        by_task_s5: Dict[str, List[int]] = defaultdict(list)
        by_p1: Dict[str, List[int]] = defaultdict(list)
        by_p2: Dict[str, List[int]] = defaultdict(list)
        self.ep_p1: Dict[int, Optional[str]] = {}
        self.ep_p2: Dict[int, Optional[str]] = {}

        for ep in train_eps:
            t = self.episodes[ep]["task"]
            by_task_tr[t].append(ep)
            if ep in s5_set:
                by_task_s5[t].append(ep)
            p1, p2 = _parse_combo_src_dst(t) if benchmark == "combination" else _parse_chain_s1_s2(t)
            self.ep_p1[ep] = p1
            self.ep_p2[ep] = p2
            if p1 is not None and p2 is not None:
                by_p1[p1].append(ep)
                by_p2[p2].append(ep)

        self.train_tasks = sorted(by_task_tr.keys())
        self.task_to_all_eps = {t: np.asarray(v, dtype=np.int32) for t, v in by_task_tr.items()}
        self.task_to_s5_eps = {t: np.asarray(v, dtype=np.int32) for t, v in by_task_s5.items() if len(v) > 0}
        self.s5_tasks = sorted(self.task_to_s5_eps.keys())

        self.train_cross_donors: Dict[int, np.ndarray] = {}
        for eps_t in by_task_tr.values():
            arr = np.asarray(eps_t, dtype=np.int32)
            for ep in eps_t:
                self.train_cross_donors[ep] = arr[arr != ep]

        # Compositional splicing lookup tables (strictly train fold!)
        self.p1_to_eps = {k: np.asarray(v, dtype=np.int32) for k, v in by_p1.items()}
        self.p2_to_eps = {k: np.asarray(v, dtype=np.int32) for k, v in by_p2.items()}
        self.all_comp_eps = np.asarray(
            [ep for ep in train_eps if self.ep_p1[ep] is not None and self.ep_p2[ep] is not None],
            dtype=np.int32,
        )

        # Validation starts & deterministic pairs (EXACT protocol!)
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
        self.val_wrong = np.full(n_v, -1, dtype=np.int32)
        vtasks = sorted(by_task_val.keys())
        tnext = {t: vtasks[(i + 1) % len(vtasks)] for i, t in enumerate(vtasks)}
        vrng = np.random.default_rng(12345)
        for i in range(n_v):
            ep = int(self.val_episodes[i])
            pool = val_cross.get(ep)
            if pool is not None and len(pool) > 0:
                self.val_cross_a[i] = int(pool[vrng.integers(0, len(pool))])
            wpool = by_task_val[tnext[self.episodes[ep]["task"]]]
            self.val_wrong[i] = int(wpool[vrng.integers(0, len(wpool))])
        valid_raw = np.flatnonzero(self.val_cross_a >= 0)
        self._val_idx = valid_raw[np.random.default_rng(202642).permutation(len(valid_raw))]

        self._act_offs = torch.arange(ACTION_HORIZON, device=device, dtype=torch.long)
        self._clip_offs = torch.arange(LOCAL_WINDOW_LEN, device=device, dtype=torch.long)

        print(
            f"[E42ACLBank:{benchmark}] Ready in {time.monotonic()-t0:.1f}s | "
            f"tasks={len(self.train_tasks)} (S5_tasks={len(self.s5_tasks)}) comp_eps={len(self.all_comp_eps)} | "
            f"stride={demo_stride} (avg_M={mem_lengths_np.mean():.1f}) splice={splice_prob} a_mem={use_a_mem} | "
            f"s_c={self.latent_std_s_c:.4f}",
            flush=True,
        )

    def _gather_demo_sequences(
        self, demo_specs: List[Tuple[int, int, int, int, int, int]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather (possibly spliced!) Demo sequences `(h_mem, b_mem, a_mem_norm, mem_pad_mask)`.

        Each spec is `(ep1, lo1, hi1, ep2, lo2, hi2)` where `ep2 < 0` means unspliced single demo!
        """
        B = len(demo_specs)
        dev = self.device
        lens = [(hi1 - lo1) + (hi2 - lo2 if ep2 >= 0 else 0) for (ep1, lo1, hi1, ep2, lo2, hi2) in demo_specs]
        M_max = max(lens)

        # Build flat global anchor indices on CPU (~0.1 ms for B=256) then single GPU gather!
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

        idx_t = torch.from_numpy(idx_mat).to(dev, non_blocking=True)
        pad_t = torch.from_numpy(pad_mat).to(dev, non_blocking=True)

        h_mem = self.mem_h[idx_t].float().masked_fill(pad_t[:, :, None, None], 0.0)
        b_mem = self.mem_b[idx_t].float().masked_fill(pad_t[:, :, None, None], 0.0)
        a_mem = self.mem_a_norm[idx_t].float().masked_fill(pad_t[:, :, None, None], 0.0)
        return h_mem, b_mem, a_mem, pad_t

    def _gather_query_and_targets(
        self,
        q_eps: np.ndarray,
        q_frs: np.ndarray,
        demo_specs: List[Tuple[int, int, int, int, int, int]],
        *,
        include_query_clip: bool,
        include_weights: bool,
    ) -> Dict[str, torch.Tensor]:
        B = len(q_eps)
        dev = self.device
        h_mem, b_mem, a_mem, mem_pad_mask = self._gather_demo_sequences(demo_specs)

        q_ep_t = torch.from_numpy(q_eps.astype(np.int64)).to(dev, non_blocking=True)
        q_fr_t = torch.from_numpy(q_frs.astype(np.int64)).to(dev, non_blocking=True)
        q_off = self.frame_offsets[q_ep_t]
        q_len = self.ep_lengths[q_ep_t]

        f_prev = (q_fr_t - 1).clamp_min(0)
        h_q = torch.stack(
            [self.frame_features[q_off + f_prev], self.frame_features[q_off + q_fr_t]], dim=1
        ).reshape(B, NUM_QUERY_TOKENS, EMBED_DIM).float()

        a_steps = torch.minimum(q_fr_t[:, None] + self._act_offs[None, :], (q_len - 1)[:, None])
        actions_10d = self.actions_10d[q_off[:, None] + a_steps].float()
        assert torch.isfinite(actions_10d).all(), "ANTI-LEAKAGE FAIL: NaN target action!"

        out: Dict[str, torch.Tensor] = {
            "h_mem": h_mem,
            "b_mem": b_mem,
            "a_mem_norm": a_mem,
            "mem_pad_mask": mem_pad_mask,
            "h_q": h_q,
            "actions_10d": actions_10d,
        }
        if include_weights:
            w_steps = self.action_conf[q_off[:, None] + a_steps].float()
            out["sample_weights"] = w_steps.mean(dim=-1)
        if include_query_clip:
            c_idx = q_fr_t[:, None] + self._clip_offs[None, :]
            clip_pad = c_idx >= q_len[:, None]
            safe_c = torch.minimum(c_idx, (q_len - 1)[:, None])
            clip_rgb = self.frame_features[q_off[:, None] + safe_c].float()
            clip_rgb = clip_rgb.masked_fill(clip_pad[:, :, None, None], 0.0)
            out["clip_rgb_q"] = clip_rgb
            out["clip_pad_mask_q"] = clip_pad
        return out

    def sample_train_batch(self, batch_size: int, rng: np.random.Generator) -> Dict[str, torch.Tensor]:
        n_s5 = max(1, int(round(batch_size * self.s5_gt_ratio)))
        n_rest = batch_size - n_s5

        q_eps = np.empty(batch_size, dtype=np.int32)
        q_frs = np.empty(batch_size, dtype=np.int32)

        # Part 1: Task-balanced S5 exact GT queries
        s5_t_idx = rng.integers(0, len(self.s5_tasks), size=n_s5)
        for i, ti in enumerate(s5_t_idx):
            pool = self.task_to_s5_eps[self.s5_tasks[int(ti)]]
            ep = int(pool[rng.integers(0, len(pool))])
            q_eps[i] = ep
            q_frs[i] = int(rng.integers(0, max(1, int(self.ep_lengths_np[ep]) - 1)))

        # Part 2: Task-balanced full train pool (S5 + U95) queries
        if self.task_balanced:
            all_t_idx = rng.integers(0, len(self.train_tasks), size=n_rest)
            for j, ti in enumerate(all_t_idx):
                pool = self.task_to_all_eps[self.train_tasks[int(ti)]]
                ep = int(pool[rng.integers(0, len(pool))])
                q_eps[n_s5 + j] = ep
                q_frs[n_s5 + j] = int(rng.integers(0, max(1, int(self.ep_lengths_np[ep]) - 1)))
        else:
            pick = rng.integers(0, len(self.train_eps), size=n_rest)
            for j, idx in enumerate(pick):
                ep = self.train_eps[int(idx)]
                q_eps[n_s5 + j] = ep
                q_frs[n_s5 + j] = int(rng.integers(0, max(1, int(self.ep_lengths_np[ep]) - 1)))

        # Build Demo specs (Standard cross-ep vs Compositional Reuse Splicing!)
        demo_specs: List[Tuple[int, int, int, int, int, int]] = []
        is_spliced_np = np.zeros((batch_size,), dtype=bool)
        for i in range(batch_size):
            q = int(q_eps[i])
            fr = int(q_frs[i])
            T_q = int(self.ep_lengths_np[q])
            M_q = int(self.mem_lengths_np[q])

            if rng.random() < self.self_ratio:
                demo_specs.append((q, 0, M_q, -1, 0, 0))
                continue

            p1 = self.ep_p1[q]
            p2 = self.ep_p2[q]
            do_splice = (
                self.splice_prob > 0.0
                and p1 is not None
                and p2 is not None
                and (rng.random() < self.splice_prob)
            )
            spliced = False
            if do_splice:
                t_split = int(self.ep_m_split[q]) * self.demo_stride
                # Avoid splicing right at the narrow transition boundary on Chain
                in_p1 = fr <= (t_split + 4 if self.benchmark == "combination" else int(0.45 * T_q))
                in_p2 = fr > (t_split + 4 if self.benchmark == "combination" else int(0.55 * T_q))
                if in_p1:
                    cands1 = self.p1_to_eps.get(p1)
                    if cands1 is not None and len(cands1) >= 2:
                        d1 = int(cands1[rng.integers(0, len(cands1))])
                        if d1 == q:
                            d1 = int(cands1[rng.integers(0, len(cands1))])
                        d2 = int(self.all_comp_eps[rng.integers(0, len(self.all_comp_eps))])
                        if d1 != q:
                            m1 = int(self.mem_lengths_np[d1])
                            m2 = int(self.mem_lengths_np[d2])
                            c1 = min(m1, int(self.ep_m_split[d1]) + 2)
                            c2 = min(m2 - 1, int(self.ep_m_split[d2]) + 2)
                            demo_specs.append((d1, 0, c1, d2, c2, m2))
                            spliced = True
                elif in_p2:
                    cands2 = self.p2_to_eps.get(p2)
                    if cands2 is not None and len(cands2) >= 2:
                        d1 = int(cands2[rng.integers(0, len(cands2))])
                        if d1 == q:
                            d1 = int(cands2[rng.integers(0, len(cands2))])
                        d2 = int(self.all_comp_eps[rng.integers(0, len(self.all_comp_eps))])
                        if d1 != q:
                            m1 = int(self.mem_lengths_np[d1])
                            m2 = int(self.mem_lengths_np[d2])
                            c2 = min(m2, int(self.ep_m_split[d2]) + 2)
                            c1 = max(0, int(self.ep_m_split[d1]) - 1)
                            demo_specs.append((d2, 0, c2, d1, c1, m1))
                            spliced = True

            if spliced:
                is_spliced_np[i] = True
            else:
                pool = self.train_cross_donors[q]
                d = int(pool[rng.integers(0, len(pool))])
                demo_specs.append((d, 0, int(self.mem_lengths_np[d]), -1, 0, 0))

        batch = self._gather_query_and_targets(
            q_eps, q_frs, demo_specs, include_query_clip=True, include_weights=True
        )
        batch["is_spliced"] = torch.from_numpy(is_spliced_np).to(self.device, non_blocking=True)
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
        max_samples: Optional[int] = 1024,
    ):
        idx = self._val_idx[: int(max_samples)] if max_samples is not None else self._val_idx
        q_eps = self.val_episodes[idx]
        q_frs = self.val_frames[idx]
        if demo_mode in ("cross", "cross_a"):
            d_eps = self.val_cross_a[idx]
        elif demo_mode == "wrong_demo":
            d_eps = self.val_wrong[idx]
        else:
            d_eps = q_eps
        for s in range(0, len(idx), batch_size):
            e = min(s + batch_size, len(idx))
            specs = [(int(d), 0, int(self.mem_lengths_np[int(d)]), -1, 0, 0) for d in d_eps[s:e]]
            yield self._gather_query_and_targets(
                q_eps[s:e], q_frs[s:e], specs, include_query_clip=False, include_weights=False
            )


@torch.inference_mode()
def evaluate_acl_offline(
    policy: ReuseACLPolicy,
    bank: E42ACLTransferBank,
    *,
    batch_size: int = 256,
    max_samples: int = 1024,
    val_seed: int = 12345,
) -> Dict[str, Any]:
    policy.eval()
    dev = bank.device
    gen = torch.Generator(device="cpu").manual_seed(val_seed)
    n_val = min(max_samples, len(bank._val_idx))
    z0_all = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen, dtype=torch.float32)

    preds: Dict[str, List[np.ndarray]] = {"cross": [], "wrong_demo": [], "no_demo": []}
    readouts: List[np.ndarray] = []
    gts: List[np.ndarray] = []

    it_c = bank.iter_val_batches("cross_a", batch_size=batch_size, max_samples=n_val)
    it_w = bank.iter_val_batches("wrong_demo", batch_size=batch_size, max_samples=n_val)
    cur = 0
    for bc, bw in zip(it_c, it_w):
        B = len(bc["h_q"])
        z0 = z0_all[cur : cur + B].to(dev)
        cur += B
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            oc = policy.predict_action(bc["h_q"], bc["h_mem"], bc["b_mem"], bc["a_mem_norm"], bc["mem_pad_mask"], init_noise=z0)
            ow = policy.predict_action(bw["h_q"], bw["h_mem"], bw["b_mem"], bw["a_mem_norm"], bw["mem_pad_mask"], init_noise=z0)
            on = policy.predict_action(bc["h_q"], bc["h_mem"], bc["b_mem"], bc["a_mem_norm"], bc["mem_pad_mask"], init_noise=z0, no_demo=True)
        preds["cross"].append(oc["action_10d"].float().cpu().numpy())
        preds["wrong_demo"].append(ow["action_10d"].float().cpu().numpy())
        preds["no_demo"].append(on["action_10d"].float().cpu().numpy())
        readouts.append(policy.action_normalizer.unnormalize(oc["a_readout"].float()).cpu().numpy())
        gts.append(bc["actions_10d"].float().cpu().numpy())

    gt_arr = np.concatenate(gts, axis=0)
    ddim = {k: _compute_action_metrics(np.concatenate(v, axis=0), gt_arr) for k, v in preds.items()}
    ro_m = _compute_action_metrics(np.concatenate(readouts, axis=0), gt_arr)
    c_mse = float(ddim["cross"]["action10_mse"])
    w_mse = float(ddim["wrong_demo"]["action10_mse"])
    n_mse = float(ddim["no_demo"]["action10_mse"])
    return {
        "num_samples": int(len(gt_arr)),
        "ddim": ddim,
        "a_readout_metrics": ro_m,
        "wrong_demo_ratio": float(w_mse / max(c_mse, 1e-9)),
        "no_demo_ratio": float(n_mse / max(c_mse, 1e-9)),
    }


def save_acl_checkpoint(
    path: Path,
    *,
    policy: ReuseACLPolicy,
    step: int,
    config: Dict[str, Any],
    latent_stats: Dict[str, Any],
    val_metrics: Dict[str, Any],
) -> None:
    payload = {
        "stage": "e42_reuse_acl_policy",
        "arch_key": policy.arch_key,
        "global_step": int(step),
        "z_mean": policy.z_mean.detach().cpu(),
        "latent_std_s_c": float(policy.latent_std_s_c.item()),
        "action_normalizer": {
            "scale": policy.action_normalizer.scale.detach().cpu(),
            "offset": policy.action_normalizer.offset.detach().cpu(),
        },
        "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
        "config": config,
        "latent_stats": latent_stats,
        "val_metrics": val_metrics,
    }
    atomic_torch_save(payload, path)


def train_acl(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(args.policy_seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (out_dir / "best.pt").is_file() and (out_dir / "metrics.json").is_file():
        print(f"[E42 ACL] Skipping completed {out_dir}", flush=True)
        return out_dir / "best.pt"

    enc_ckpt = Path(args.encoder_ckpt) if args.encoder_ckpt is not None else ENCODER_CKPTS[args.encoder_key]
    idm_ckpt = Path(args.idm_ckpt) if args.idm_ckpt is not None else (
        E42_IDM_DIR / args.benchmark / args.idm_tag / f"seed_{args.policy_seed}" / "best.pt"
    )
    pseudo_dir = Path(args.pseudo_dir) if args.pseudo_dir is not None else (
        E42_PSEUDO_DIR / args.benchmark / args.idm_tag / f"seed_{args.policy_seed}"
    )
    assert enc_ckpt.is_file() and idm_ckpt.is_file() and (pseudo_dir / "pseudo_actions_10d.npy").is_file()

    encoder = load_frozen_e29_local_encoder(enc_ckpt, device=device)
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0

    a_mem_cache = pseudo_dir / f"a_mem_rgb_only_stride{args.demo_stride}.npz"
    a_mem_norm_np, mem_off_np, mem_len_np, mem_steps_np = load_or_compute_rgb_only_a_mem(
        benchmark=args.benchmark,
        idm_ckpt=idm_ckpt,
        encoder=encoder,
        stride=args.demo_stride,
        cache_path=a_mem_cache,
        device=device,
    )

    bank = E42ACLTransferBank(
        benchmark=args.benchmark,
        encoder=encoder,
        pseudo_dir=pseudo_dir,
        a_mem_norm_np=a_mem_norm_np,
        mem_offsets_np=mem_off_np,
        mem_lengths_np=mem_len_np,
        mem_anchor_steps_np=mem_steps_np,
        demo_stride=args.demo_stride,
        device=device,
        self_ratio=args.self_ratio,
        s5_gt_ratio=args.s5_gt_ratio,
        u95_loss_weight=args.u95_loss_weight,
        splice_prob=args.splice_prob,
        task_balanced=(not args.no_task_balance),
        use_a_mem=(not args.no_a_mem),
        only_s5=args.only_s5,
        seed=args.policy_seed,
        use_bf16=True,
    )

    policy = ReuseACLPolicy(
        z_mean=bank.z_mean,
        latent_std_s_c=bank.latent_std_s_c,
        action_normalizer=bank.action_normalizer,
        lambda_align=args.lambda_align,
        dropout=args.dropout,
        visual_skip_drop_prob=args.vis_skip_drop,
        demo_stride=args.demo_stride,
    ).to(device)
    trainable = [p for p in policy.parameters() if p.requires_grad]

    total_steps = int(args.total_steps) if args.total_steps is not None else (28000 if args.benchmark == "combination" else 36000)
    val_every = int(args.val_every_steps) if args.val_every_steps is not None else (2000 if args.benchmark == "combination" else 3000)

    optimizer = torch.optim.AdamW(
        trainable, lr=args.lr, betas=(DEFAULT_BETA1, DEFAULT_BETA2), weight_decay=args.weight_decay
    )
    lr_sched = get_cosine_schedule_with_min_ratio(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps,
        min_lr_ratio=float(args.min_lr) / max(float(args.lr), 1e-12),
    )
    ema = EMAModel(
        trainable, decay=args.ema_decay, min_decay=0.0, update_after_step=0,
        use_ema_warmup=False, inv_gamma=1.0, power=0.75, foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "experiment": "e42_v2_reuse_acl",
        "benchmark": args.benchmark,
        "run_tag": args.run_tag,
        "arch_key": policy.arch_key,
        "encoder_key": args.encoder_key,
        "encoder_ckpt": str(enc_ckpt.resolve()),
        "idm_tag": args.idm_tag,
        "idm_ckpt": str(idm_ckpt.resolve()),
        "pseudo_dir": str(pseudo_dir.resolve()),
        "demo_stride": int(args.demo_stride),
        "use_a_mem": (not args.no_a_mem),
        "splice_prob": float(args.splice_prob),
        "task_balanced": (not args.no_task_balance),
        "vis_skip_drop": float(args.vis_skip_drop),
        "lambda_align": float(args.lambda_align),
        "lambda_readout": float(args.lambda_readout),
        "dropout": float(args.dropout),
        "action_budget_pct": 5,
        "uses_u95_gt_actions": False,
        "s5_gt_ratio": float(args.s5_gt_ratio),
        "u95_loss_weight": float(args.u95_loss_weight),
        "total_steps": total_steps,
        "batch_size": args.batch_size,
        "trainable_params": sum(p.numel() for p in trainable),
    }
    atomic_write_json(config, out_dir / "config.json")
    print(
        f"[E42 ACL:{args.benchmark}/{args.run_tag}] params={config['trainable_params']/1e6:.2f}M "
        f"stride={args.demo_stride} a_mem={config['use_a_mem']} splice={args.splice_prob} "
        f"vis_drop={args.vis_skip_drop} lam_ro={args.lambda_readout} steps={total_steps}",
        flush=True,
    )

    rng = np.random.default_rng(args.policy_seed + 422026)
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
                batch["h_q"], batch["h_mem"], batch["b_mem"], batch["a_mem_norm"], batch["mem_pad_mask"]
            )
            sw = batch["sample_weights"]
            sw_sum = sw.sum().clamp_min(1e-6)
            per_act = policy.diffusion_loss(
                lat["z_hat_norm"], batch["h_q"], lat["a_readout"], batch["actions_10d"], apply_vis_drop=True
            )
            l_act = (per_act * sw).sum() / sw_sum

            z_gt_norm = policy.normalize_z(batch["z_self"].detach())
            l_align = compute_fair_alignment_loss(lat["z_hat_norm"], z_gt_norm)["align_loss"]

            # Auxiliary readout supervision strictly on UNSPLICED demos (avoids opposite-delta conflict!)
            if args.lambda_readout > 0.0 and not args.no_a_mem:
                a_gt_norm = policy.action_normalizer.normalize(batch["actions_10d"].float())
                per_ro = F.smooth_l1_loss(lat["a_readout"].float(), a_gt_norm, beta=0.1, reduction="none").mean(dim=(1, 2))
                sw_ro = sw * (~batch["is_spliced"]).float()
                l_ro = (per_ro * sw_ro).sum() / sw_ro.sum().clamp_min(1e-6) if sw_ro.sum() > 0 else torch.zeros((), device=device)
            else:
                l_ro = torch.zeros((), device=device)

            loss = l_act + policy.lambda_align * l_align + float(args.lambda_readout) * l_ro

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, DEFAULT_GRAD_CLIP)
        optimizer.step()
        lr_sched.step()
        ema.step(trainable)

        if step % val_every == 0 or step == total_steps:
            tr_sec = time.monotonic() - t_win
            t_v0 = time.monotonic()
            ema.store(trainable)
            ema.copy_to(trainable)
            val_m = evaluate_acl_offline(policy, bank, batch_size=256, max_samples=1024, val_seed=12345)
            c_mse = float(val_m["ddim"]["cross"]["action10_mse"])
            ro_mse = float(val_m["a_readout_metrics"]["action10_mse"])
            is_best = c_mse < best_mse
            if is_best:
                best_mse = c_mse
                best_step = step
                best_val = val_m
                save_acl_checkpoint(
                    out_dir / "best.pt",
                    policy=policy, step=step, config=config, latent_stats=bank.latent_stats, val_metrics=val_m,
                )
            if step == total_steps:
                save_acl_checkpoint(
                    out_dir / "last_ema.pt",
                    policy=policy, step=step, config=config, latent_stats=bank.latent_stats, val_metrics=val_m,
                )
            ema.restore(trainable)
            v_sec = time.monotonic() - t_v0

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
                f"[E42 ACL {args.benchmark}/{args.run_tag} step {step:5d}/{total_steps}] "
                f"cross_mse10={c_mse:.5f} ro_mse10={ro_mse:.5f} "
                f"(wrong={val_m['wrong_demo_ratio']:.2f}x, nodemo={val_m['no_demo_ratio']:.2f}x) "
                f"grip={100*val_m['ddim']['cross']['grip_sign_acc']:.2f}% "
                f"{'*BEST*' if is_best else ''} ({tr_sec:.0f}s+{v_sec:.0f}s)",
                flush=True,
            )
            t_win = time.monotonic()

    print(
        f"[E42 ACL DONE] {args.benchmark}/{args.run_tag} best_val_mse10={best_mse:.5f} "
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
    p.add_argument("--idm-tag", type=str, default="reuse_idm_e34_d")
    p.add_argument("--idm-ckpt", type=Path, default=None)
    p.add_argument("--pseudo-dir", type=Path, default=None)
    p.add_argument("--policy-seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--demo-stride", type=int, default=8)
    p.add_argument("--splice-prob", type=float, default=0.50)
    p.add_argument("--vis-skip-drop", type=float, default=0.25)
    p.add_argument("--lambda-align", type=float, default=0.10)
    p.add_argument("--lambda-readout", type=float, default=0.10)
    p.add_argument("--no-task-balance", action="store_true")
    p.add_argument("--no-a-mem", action="store_true")
    p.add_argument("--only-s5", action="store_true")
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
    p.add_argument("--s5-gt-ratio", type=float, default=0.25)
    p.add_argument("--u95-loss-weight", type=float, default=0.85)
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_acl(parse_args())
