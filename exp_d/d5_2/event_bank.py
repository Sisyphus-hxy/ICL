#!/usr/bin/env python3
"""D5.2 Event-Balanced Sampling & Q4x4 Raw-S4 Data Bank (`exp_d/d5_2/event_bank.py`).

Implements:
  1. `detect_gripper_events`: Automatic debounced gripper transition detector using LIBERO's
     native action convention (`+1 = closed`, `-1 = open`). Zero extra labels, zero Oracle,
     zero task-specific rules.
  2. `classify_episode_starts`: Mutually-exclusive phase classification (`grasp_near`,
     `release_near`, `carry`, `approach_retreat`) for both training sampling audits and
     held-out Val-1024 stage-wise action error / gripper accuracy evaluation.
  3. `Q4RawS4S5Bank`: GPU-resident S5 bank for `Base (Q4x4)` pairing raw 4x4 query frames
     with raw frozen 4x4 stride-4 demo frames `(L_s4, 32, 768)` — NO Behavior Encoder and
     NO 16x16 query features.
  4. `EventBalancedBatchIterator`: Wraps any S5 bank (`D2FrozenChunkS5Bank`, `Q4RawS4S5Bank`,
     or `D5AsymmetricS5Bank`) to apply 50% uniform / 25% grasp-near / 25% release-near
     sampling while preserving 100.00% exact episode & task sampling distributions.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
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
    COMBO_CLIP_CACHE_DIR,
    DEFAULT_SEED,
    DEFAULT_SELF_RATIO,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    EB_GRASP_PROB,
    EB_MIN_EVENT_SEP,
    EB_MIN_HOLD_FRAMES,
    EB_RELEASE_PROB,
    EB_UNIFORM_PROB,
    EB_WINDOW_POST_FRAMES,
    EB_WINDOW_PRE_FRAMES,
    NUM_SPATIAL_TOKENS,
    TEMPORAL_STRIDE_S4,
)

PHASE_NAMES: Tuple[str, ...] = ("grasp_near", "release_near", "carry", "approach_retreat")


def detect_gripper_events(
    grip_1d: np.ndarray,
    *,
    min_hold: int = EB_MIN_HOLD_FRAMES,
    min_sep: int = EB_MIN_EVENT_SEP,
) -> Tuple[List[int], List[int]]:
    """Detect debounced grasp (-1 -> +1) and release (+1 -> -1) frames in LIBERO 20Hz actions.

    A state transition is accepted only when the new gripper state persists for at least
    `min_hold` consecutive frames (or reaches episode end), filtering single-frame jitter.
    Repeated same-type transitions closer than `min_sep` frames are suppressed.
    """
    g = np.asarray(grip_1d, dtype=np.float32).reshape(-1)
    T = int(g.shape[0])
    if T <= 1:
        return [], []
    closed = (g > 0.0).astype(np.int32)
    state = int(closed[0])
    grasps: List[int] = []
    releases: List[int] = []
    i = 1
    while i < T:
        if int(closed[i]) != state:
            j = i
            while j < T and int(closed[j]) == int(closed[i]):
                j += 1
            run_len = j - i
            if run_len >= int(min_hold) or j == T:
                new_state = int(closed[i])
                if new_state == 1:
                    if not grasps or (i - grasps[-1]) >= int(min_sep):
                        grasps.append(int(i))
                else:
                    if not releases or (i - releases[-1]) >= int(min_sep):
                        releases.append(int(i))
                state = new_state
            i = j
        else:
            i += 1
    return grasps, releases


def build_event_window_starts(
    fs_20hz: np.ndarray,
    events: List[int],
    *,
    pre_frames: int = EB_WINDOW_PRE_FRAMES,
    post_frames: int = EB_WINDOW_POST_FRAMES,
) -> List[np.ndarray]:
    """For each detected event frame `t_e`, return valid start indices `idx` where
    `t_e - pre_frames <= fs_20hz[idx] <= t_e + post_frames`. Falls back to nearest start if empty."""
    out: List[np.ndarray] = []
    for te in events:
        idx = np.flatnonzero((fs_20hz >= (te - pre_frames)) & (fs_20hz <= (te + post_frames)))
        if len(idx) == 0:
            idx = np.array([int(np.argmin(np.abs(fs_20hz - te)))], dtype=np.int64)
        out.append(idx.astype(np.int64))
    return out


def classify_episode_starts(
    grip_1d: np.ndarray,
    fs_20hz: np.ndarray,
    *,
    pre_frames: int = EB_WINDOW_PRE_FRAMES,
    post_frames: int = EB_WINDOW_POST_FRAMES,
    min_hold: int = EB_MIN_HOLD_FRAMES,
    min_sep: int = EB_MIN_EVENT_SEP,
) -> Dict[str, Any]:
    """Classify every stride-4 start frame `fs_20hz` into mutually-exclusive manipulation phases."""
    g = np.asarray(grip_1d, dtype=np.float32).reshape(-1)
    grasps, releases = detect_gripper_events(g, min_hold=min_hold, min_sep=min_sep)
    g_windows = build_event_window_starts(fs_20hz, grasps, pre_frames=pre_frames, post_frames=post_frames)
    r_windows = build_event_window_starts(fs_20hz, releases, pre_frames=pre_frames, post_frames=post_frames)

    g_cands = set(int(i) for w in g_windows for i in w)
    r_cands = set(int(i) for w in r_windows for i in w)

    phases: List[str] = []
    in_pred_grasp = np.zeros(len(fs_20hz), dtype=bool)
    in_pred_release = np.zeros(len(fs_20hz), dtype=bool)

    for ii, t in enumerate(fs_20hz):
        t_int = int(t)
        for tg in grasps:
            if t_int <= tg < t_int + ACTION_HORIZON:
                in_pred_grasp[ii] = True
                break
        for tr in releases:
            if t_int <= tr < t_int + ACTION_HORIZON:
                in_pred_release[ii] = True
                break
        dg = min((abs(t_int - tg) for tg in grasps), default=10**9) if ii in g_cands else 10**9
        dr = min((abs(t_int - tr) for tr in releases), default=10**9) if ii in r_cands else 10**9
        if ii in g_cands and dg <= dr:
            phases.append("grasp_near")
        elif ii in r_cands:
            phases.append("release_near")
        elif g[min(t_int, len(g) - 1)] > 0.0:
            phases.append("carry")
        else:
            phases.append("approach_retreat")

    return {
        "grasps": grasps,
        "releases": releases,
        "grasp_windows": g_windows,
        "release_windows": r_windows,
        "phases": phases,
        "in_pred_grasp": in_pred_grasp,
        "in_pred_release": in_pred_release,
    }


class Q4RawS4S5Bank:
    """GPU-resident S5 bank for `Base (Q4x4)`: raw 4x4 query + raw 4x4 stride-4 demo frames (NO Behavior Encoder)."""

    def __init__(
        self,
        *,
        benchmark: str,
        device: torch.device = torch.device("cuda"),
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        self_ratio: float = DEFAULT_SELF_RATIO,
        seed: int = DEFAULT_SEED,
    ):
        assert benchmark in ("combination", "chain"), f"Unsupported benchmark={benchmark!r}"
        self.benchmark = str(benchmark)
        self.device = device
        self.self_ratio = float(self_ratio)
        self.seed = int(seed)
        self.demo_mode = "raw_s4"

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

        # Single shared 4x4 DINO stride-4 buffer used for BOTH query obs and raw demo sequence!
        idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, benchmark=benchmark)
        self.s4_feats, loc_gid = idx.load_episodes_to_gpu(
            [self.ep_id_base + e for e in needed_eps], device=device
        )  # (total_s4, 2, 16, 768) fp16
        self.demo_s4_flat = self.s4_feats.view(-1, NUM_SPATIAL_TOKENS, DINO_DIM)  # shared view, zero extra VRAM!

        s4_offs = np.full(self.num_episodes, -1, dtype=np.int64)
        s4_lens = np.zeros(self.num_episodes, dtype=np.int32)
        ep_lens_20 = np.zeros(self.num_episodes, dtype=np.int32)
        act_offs_compact = np.full(self.num_episodes, -1, dtype=np.int64)

        total_act_frames = sum(int(ep_lengths_20hz[e]) for e in needed_eps)
        compact_actions = np.empty((total_act_frames, 10), dtype=np.float32)
        cur_a = 0

        for ep in needed_eps:
            gid = self.ep_id_base + ep
            off_s4, len_s4 = loc_gid[gid]
            T20 = int(ep_lengths_20hz[ep])
            assert len_s4 == (T20 + TEMPORAL_STRIDE_S4 - 1) // TEMPORAL_STRIDE_S4
            s4_offs[ep] = off_s4
            s4_lens[ep] = len_s4
            ep_lens_20[ep] = T20

            a_off = int(act_offsets_all[ep])
            ep_act = act_strict_all[a_off : a_off + T20]
            assert np.isfinite(ep_act).all(), f"Anti-leakage check failed: NaN action in ep {ep}"
            compact_actions[cur_a : cur_a + T20] = ep_act
            act_offs_compact[ep] = cur_a
            cur_a += T20

        self.s4_offsets = torch.from_numpy(s4_offs).to(device)
        self.s4_lengths = torch.from_numpy(s4_lens.astype(np.int64)).to(device)
        self.ep_lengths_20hz = torch.from_numpy(ep_lens_20.astype(np.int64)).to(device)
        self.action_offsets = torch.from_numpy(act_offs_compact).to(device)
        self.actions_10d = torch.from_numpy(compact_actions).to(device)
        self._act_offs = torch.arange(ACTION_HORIZON, device=device, dtype=torch.long)

        s5_lens = [int(s4_lens[e]) for e in self.kept_train_episode_ids]
        self.demo_stats = {
            "demo_mode": "raw_s4",
            "tokens_per_step": NUM_SPATIAL_TOKENS,
            "s5_min_steps": int(min(s5_lens)),
            "s5_median_steps": int(np.median(s5_lens)),
            "s5_mean_steps": round(float(np.mean(s5_lens)), 2),
            "s5_max_steps": int(max(s5_lens)),
            "s5_median_tokens": int(np.median(s5_lens)) * NUM_SPATIAL_TOKENS,
            "s5_max_tokens": int(max(s5_lens)) * NUM_SPATIAL_TOKENS,
        }

        # Exact K=8 cyclic same-task S5 donor pool strictly inside S5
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

        # Exact stride-4 train & val starts matching D2 / D3 / D4.4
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

        vram_gb = (self.s4_feats.nbytes + self.actions_10d.nbytes) / 1e9
        print(
            f"[Q4RawS4Bank:{benchmark}] Ready in {time.monotonic()-t0:.1f}s | "
            f"train_eps={len(self.kept_train_episode_ids)} s4_starts={len(self.train_episodes):,} | "
            f"val_starts={len(self._val_eval_order):,} | "
            f"demo_steps={self.demo_stats['s5_min_steps']}..{self.demo_stats['s5_max_steps']} "
            f"(med_tok={self.demo_stats['s5_median_tokens']}) | VRAM={vram_gb:.2f} GB",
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

        q_off = self.s4_offsets[q_ep_t]
        k_prev = (q_k_t - 1).clamp_min(0)
        obs_4x4 = torch.stack(
            [self.s4_feats[q_off + k_prev], self.s4_feats[q_off + q_k_t]], dim=1
        ).float()

        d_offs = self.s4_offsets[d_ep_t]
        d_lens = self.s4_lengths[d_ep_t]
        L_max = int(d_lens.max().item())
        s_pos = torch.arange(L_max, device=dev, dtype=torch.long)[None, :]
        chunk_pad_mask = s_pos >= d_lens[:, None]
        safe_s = torch.minimum(s_pos, (d_lens - 1)[:, None])
        precomputed_demo_768 = self.demo_s4_flat[d_offs[:, None] + safe_s].float()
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
                    is_val=False,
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
                is_val=True,
            )


class EventBalancedBatchIterator:
    """Episode- & task-distribution-preserving 50/25/25 Event-Balanced training sampler.

    Works identically across `D2FrozenChunkS5Bank`, `Q4RawS4S5Bank`, and `D5AsymmetricS5Bank`.
    """

    def __init__(
        self,
        bank: Any,
        *,
        uniform_prob: float = EB_UNIFORM_PROB,
        grasp_prob: float = EB_GRASP_PROB,
        release_prob: float = EB_RELEASE_PROB,
        pre_frames: int = EB_WINDOW_PRE_FRAMES,
        post_frames: int = EB_WINDOW_POST_FRAMES,
        min_hold: int = EB_MIN_HOLD_FRAMES,
        min_sep: int = EB_MIN_EVENT_SEP,
    ):
        assert abs((uniform_prob + grasp_prob + release_prob) - 1.0) < 1e-6
        self.bank = bank
        self.uniform_prob = float(uniform_prob)
        self.grasp_prob = float(grasp_prob)
        self.release_prob = float(release_prob)
        self.pre_frames = int(pre_frames)
        self.post_frames = int(post_frames)
        self.min_hold = int(min_hold)
        self.min_sep = int(min_sep)

        # Extract per-episode gripper events & phase tables strictly from bank's S5 action labels
        act_np = bank.actions_10d.detach().cpu().numpy()
        act_offs = bank.action_offsets.detach().cpu().numpy()
        ep_lens20 = bank.ep_lengths_20hz.detach().cpu().numpy()

        self.ep_ks: Dict[int, np.ndarray] = {}
        self.ep_info: Dict[int, Dict[str, Any]] = {}
        self.uniform_phase_counts: Dict[str, int] = {p: 0 for p in PHASE_NAMES}
        self.expected_eb_phase_counts: Dict[str, float] = {p: 0.0 for p in PHASE_NAMES}
        self.n_eps_with_grasp = 0
        self.n_eps_with_release = 0
        self.total_grasps = 0
        self.total_releases = 0

        for ep in bank.kept_train_episode_ids:
            T20 = int(ep_lens20[ep])
            a_off = int(act_offs[ep])
            g = act_np[a_off : a_off + T20, 9]
            fs = np.arange(0, max(1, T20 - 1), TEMPORAL_STRIDE_S4, dtype=np.int32)
            ks = (fs // TEMPORAL_STRIDE_S4).astype(np.int32)
            info = classify_episode_starts(
                g,
                fs,
                pre_frames=self.pre_frames,
                post_frames=self.post_frames,
                min_hold=self.min_hold,
                min_sep=self.min_sep,
            )
            self.ep_ks[ep] = ks
            self.ep_info[ep] = info
            L = len(ks)

            if info["grasps"]:
                self.n_eps_with_grasp += 1
                self.total_grasps += len(info["grasps"])
            if info["releases"]:
                self.n_eps_with_release += 1
                self.total_releases += len(info["releases"])

            # Analytical uniform vs EB phase proportions (preserving exact episode weight L)
            p_unif = np.full(L, 1.0 / L, dtype=np.float64)
            p_g = np.zeros(L, dtype=np.float64)
            if info["grasp_windows"]:
                for w in info["grasp_windows"]:
                    p_g[w] += 1.0 / (len(info["grasp_windows"]) * len(w))
            else:
                p_g = p_unif
            p_r = np.zeros(L, dtype=np.float64)
            if info["release_windows"]:
                for w in info["release_windows"]:
                    p_r[w] += 1.0 / (len(info["release_windows"]) * len(w))
            else:
                p_r = p_unif
            p_eb = self.uniform_prob * p_unif + self.grasp_prob * p_g + self.release_prob * p_r
            for ii, ph in enumerate(info["phases"]):
                self.uniform_phase_counts[ph] += 1
                self.expected_eb_phase_counts[ph] += float(L * p_eb[ii])

        # Empirical counters updated during training
        self.sampled_total = 0
        self.sampled_modes: Counter = Counter()
        self.sampled_phases: Counter = Counter()
        self.sampled_event_in_h16_grasp = 0
        self.sampled_event_in_h16_release = 0
        self.sampled_grasp_draws = 0
        self.sampled_release_draws = 0
        self.sampled_ep_counts: Counter = Counter()

    def sample_epoch_schedule(
        self, pass_idx: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        """Generate one full pass with exact episode multiset preserved and 50/25/25 start sampling."""
        rng = np.random.default_rng([self.bank.seed, int(pass_idx), 6262])
        n = len(self.bank.train_episodes)
        order = rng.permutation(n)
        eps = self.bank.train_episodes[order].copy()
        ks_out = np.empty(n, dtype=np.int32)
        demos = np.empty(n, dtype=np.int32)
        is_self = rng.random(n) < self.bank.self_ratio
        mode_u = rng.random(n)

        p_u = self.uniform_prob
        p_ug = self.uniform_prob + self.grasp_prob

        pass_modes = Counter()
        pass_phases = Counter()
        in_h16_g = 0
        in_h16_r = 0
        n_g_draws = 0
        n_r_draws = 0

        for i in range(n):
            ep = int(eps[i])
            ep_ks = self.ep_ks[ep]
            info = self.ep_info[ep]
            L = len(ep_ks)

            u = float(mode_u[i])
            if u < p_u:
                k_idx = int(rng.integers(0, L))
                pass_modes["uniform"] += 1
            elif u < p_ug:
                g_wins = info["grasp_windows"]
                if g_wins:
                    w = g_wins[int(rng.integers(0, len(g_wins)))]
                    k_idx = int(w[int(rng.integers(0, len(w)))])
                    pass_modes["grasp"] += 1
                    n_g_draws += 1
                    if info["in_pred_grasp"][k_idx]:
                        in_h16_g += 1
                else:
                    k_idx = int(rng.integers(0, L))
                    pass_modes["grasp_fallback_uniform"] += 1
            else:
                r_wins = info["release_windows"]
                if r_wins:
                    w = r_wins[int(rng.integers(0, len(r_wins)))]
                    k_idx = int(w[int(rng.integers(0, len(w)))])
                    pass_modes["release"] += 1
                    n_r_draws += 1
                    if info["in_pred_release"][k_idx]:
                        in_h16_r += 1
                else:
                    k_idx = int(rng.integers(0, L))
                    pass_modes["release_fallback_uniform"] += 1

            ks_out[i] = int(ep_ks[k_idx])
            pass_phases[info["phases"][k_idx]] += 1

            if is_self[i] or (ep not in self.bank.train_cross_donors):
                demos[i] = ep
            else:
                pool = self.bank.train_cross_donors[ep]
                demos[i] = int(pool[rng.integers(0, len(pool))])

        stats = {
            "pass_modes": dict(pass_modes),
            "pass_phases": dict(pass_phases),
            "in_h16_g": in_h16_g,
            "in_h16_r": in_h16_r,
            "n_g_draws": n_g_draws,
            "n_r_draws": n_r_draws,
        }
        return eps, ks_out, demos, stats

    def iter_fixed_step_batches(
        self,
        total_steps: int,
        batch_size: int,
    ) -> Iterator[Tuple[int, int, Dict[str, torch.Tensor]]]:
        step = 0
        pass_idx = 0
        while step < total_steps:
            eps, ks_out, demos, _ = self.sample_epoch_schedule(pass_idx)
            n = len(eps)
            n_full = n // batch_size
            # Re-accumulate exact stats ONLY for batches actually consumed!
            for b in range(n_full):
                if step >= total_steps:
                    break
                lo = b * batch_size
                hi = lo + batch_size
                b_eps = eps[lo:hi]
                b_ks = ks_out[lo:hi]
                b_demos = demos[lo:hi]
                for ep_i, k_i in zip(b_eps.tolist(), b_ks.tolist()):
                    self.sampled_total += 1
                    self.sampled_ep_counts[ep_i] += 1
                    info = self.ep_info[ep_i]
                    self.sampled_phases[info["phases"][k_i]] += 1
                    if info["in_pred_grasp"][k_i]:
                        self.sampled_event_in_h16_grasp += 1
                    if info["in_pred_release"][k_i]:
                        self.sampled_event_in_h16_release += 1

                # Call bank's `_gather_batch` (D2FrozenChunkS5Bank has no `is_val` kwarg)
                try:
                    batch = self.bank._gather_batch(b_eps, b_ks, b_demos, is_val=False)
                except TypeError:
                    batch = self.bank._gather_batch(b_eps, b_ks, b_demos)
                step += 1
                yield step, pass_idx, batch
            pass_idx += 1

    def get_sampling_audit(self) -> Dict[str, Any]:
        tot_u = float(sum(self.uniform_phase_counts.values()))
        tot_e = float(sum(self.expected_eb_phase_counts.values()))
        tot_s = max(1, int(self.sampled_total))

        # Verify episode & task distribution preservation (L1 distance)
        orig_ep_counts = Counter(self.bank.train_episodes.tolist())
        orig_task_counts: Counter = Counter()
        samp_task_counts: Counter = Counter()
        ep_l1 = 0.0
        for ep in self.bank.kept_train_episode_ids:
            p_orig = orig_ep_counts[ep] / tot_u
            p_samp = self.sampled_ep_counts[ep] / tot_s if self.sampled_total > 0 else p_orig
            ep_l1 += abs(p_orig - p_samp)
            task = self.bank.episodes[ep]["task"]
            orig_task_counts[task] += orig_ep_counts[ep]
            samp_task_counts[task] += self.sampled_ep_counts[ep]
        task_l1 = sum(
            abs((orig_task_counts[t] / tot_u) - (samp_task_counts[t] / tot_s))
            for t in orig_task_counts
        ) if self.sampled_total > 0 else 0.0

        return {
            "config": {
                "uniform_prob": self.uniform_prob,
                "grasp_prob": self.grasp_prob,
                "release_prob": self.release_prob,
                "pre_frames": self.pre_frames,
                "post_frames": self.post_frames,
                "min_hold": self.min_hold,
                "min_sep": self.min_sep,
            },
            "dataset_events": {
                "num_s5_episodes": len(self.bank.kept_train_episode_ids),
                "num_s4_starts": int(tot_u),
                "eps_with_grasp": self.n_eps_with_grasp,
                "eps_with_release": self.n_eps_with_release,
                "total_grasps": self.total_grasps,
                "total_releases": self.total_releases,
            },
            "uniform_phase_frac": {
                p: round(self.uniform_phase_counts[p] / tot_u, 4) for p in PHASE_NAMES
            },
            "expected_eb_phase_frac": {
                p: round(self.expected_eb_phase_counts[p] / tot_e, 4) for p in PHASE_NAMES
            },
            "empirical_sampled_total": int(self.sampled_total),
            "empirical_phase_frac": {
                p: round(self.sampled_phases[p] / tot_s, 4) for p in PHASE_NAMES
            } if self.sampled_total > 0 else {},
            "empirical_grasp_in_h16_frac": round(self.sampled_event_in_h16_grasp / tot_s, 4)
            if self.sampled_total > 0
            else 0.0,
            "empirical_release_in_h16_frac": round(self.sampled_event_in_h16_release / tot_s, 4)
            if self.sampled_total > 0
            else 0.0,
            "episode_dist_l1_drift": round(float(ep_l1), 5),
            "task_dist_l1_drift": round(float(task_l1), 5),
        }
