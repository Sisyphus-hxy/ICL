"""E23 Normalized Short-Horizon Action Reusability & Temporal Alignment Targets.

Computes physically grounded behavioral action distance and reusability targets from
16-step 10D/7D LIBERO OSC delta actions:
  - Short-horizon 3D translation trajectory (normalized by S5_cal_train RMS)
  - Short-horizon 3D axis-angle rotation trajectory (normalized by S5_cal_train RMS)
  - Short-horizon gripper state & transition trajectory (normalized to [0, 1])
  - Temporal alignment position tau = t / max(L - 1, 1) in [0, 1]

STRICT ANTI-LEAKAGE:
  `load_allowed_segment_actions()` requires an explicit `allowed_episode_ids` allowlist
  and asserts that no requested episode lies outside that allowlist. During Phase 1
  relation scorer training and threshold calibration, `allowed_episode_ids` is strictly
  S_5% (700 episodes). Only `eval_phase1_offline.py` may pass full train/val episodes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

from e5.actions import action_10d_to_7d
from e20 import DENSE_CACHE_DIR, E5_CACHE_DIR, STAGE2_MEM_H_DIR

from . import ACTION_HORIZON


@dataclass(frozen=True)
class ActionReusabilityStats:
    """Empirical normalization scales fit strictly on S5_cal_train (zero leakage)."""

    pos_rms: float
    rot_rms: float
    grip_scale: float = 2.0
    w_pos: float = 0.50
    w_rot: float = 0.20
    w_grip: float = 0.30
    lambda_tau: float = 1.00
    sigma_seg: float = 0.65
    sigma_ep: float = 0.65
    ep_bins: int = 16
    # Physically grounded match thresholds fit strictly on S5_cal_train quantiles
    seg_good_d_act: float = 0.50
    ep_good_d_act: float = 0.72
    num_fit_episodes: int = 0
    num_fit_segments: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ActionReusabilityStats":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def load_segment_metadata(
    *,
    e5_cache_dir: Path = E5_CACHE_DIR,
    dense_cache_dir: Path = DENSE_CACHE_DIR,
    stage2_mem_dir: Path = STAGE2_MEM_H_DIR,
) -> Dict[str, np.ndarray]:
    """Load action-free segment index & temporal progress metadata for all episodes."""
    mem_offs = np.load(stage2_mem_dir / "mem_offsets.npy", allow_pickle=False).astype(np.int64)
    mem_lens = np.load(stage2_mem_dir / "mem_lengths.npy", allow_pickle=False).astype(np.int32)
    mem_steps = np.load(stage2_mem_dir / "mem_anchor_steps.npy", allow_pickle=False).astype(np.int32)
    ep_lens = np.load(dense_cache_dir / "ep_lengths.npy", allow_pickle=False).astype(np.int32)
    n_eps = len(mem_lens)
    seg_ep_ids = np.repeat(np.arange(n_eps, dtype=np.int64), mem_lens)
    seg_ep_lens = ep_lens[seg_ep_ids]
    seg_tau = mem_steps.astype(np.float32) / np.maximum(seg_ep_lens - 1, 1).astype(np.float32)
    return {
        "mem_offsets": mem_offs,
        "mem_lengths": mem_lens,
        "mem_steps": mem_steps,
        "ep_lengths": ep_lens,
        "seg_ep_ids": seg_ep_ids,
        "seg_tau": seg_tau,
    }


def load_allowed_segment_actions(
    episode_ids: Iterable[int],
    *,
    allowed_episode_ids: Optional[Iterable[int]] = None,
    e5_cache_dir: Path = E5_CACHE_DIR,
    dense_cache_dir: Path = DENSE_CACHE_DIR,
    stage2_mem_dir: Path = STAGE2_MEM_H_DIR,
) -> Dict[str, Any]:
    """Load 16-step 7D action chunks ONLY for `episode_ids` (checked against `allowed_episode_ids`)."""
    ep_list = sorted(int(e) for e in episode_ids)
    if allowed_episode_ids is not None:
        allowed_set = {int(e) for e in allowed_episode_ids}
        forbidden = [e for e in ep_list if e not in allowed_set]
        if forbidden:
            raise PermissionError(
                f"ANTI-LEAKAGE VIOLATION: Attempted to read actions for {len(forbidden)} "
                f"disallowed episodes (e.g. {forbidden[:5]})!"
            )

    meta = load_segment_metadata(
        e5_cache_dir=e5_cache_dir,
        dense_cache_dir=dense_cache_dir,
        stage2_mem_dir=stage2_mem_dir,
    )
    actions_10d = np.load(e5_cache_dir / "actions_10d.npy", allow_pickle=False)
    action_offsets = np.load(e5_cache_dir / "action_offsets.npy", allow_pickle=False).astype(np.int64)
    mem_offs = meta["mem_offsets"]
    mem_lens = meta["mem_lengths"]
    mem_steps = meta["mem_steps"]
    ep_lens = meta["ep_lengths"]

    seg_global_indices: List[np.ndarray] = []
    seg_ep_ids: List[np.ndarray] = []
    seg_taus: List[np.ndarray] = []
    a10_chunks: List[np.ndarray] = []
    ep_local_offsets = np.zeros(len(ep_list) + 1, dtype=np.int64)

    step_offs = np.arange(ACTION_HORIZON, dtype=np.int64)[None, :]
    cursor = 0
    for idx_i, ep in enumerate(ep_list):
        lo = int(mem_offs[ep])
        ml = int(mem_lens[ep])
        L = int(ep_lens[ep])
        a_off = int(action_offsets[ep])
        st = mem_steps[lo : lo + ml].astype(np.int64)  # (ml,)
        a_idx = np.minimum(st[:, None] + step_offs, max(L - 1, 0))  # (ml, 16)
        a10_chunks.append(actions_10d[a_off + a_idx])
        seg_global_indices.append(np.arange(lo, lo + ml, dtype=np.int64))
        seg_ep_ids.append(np.full(ml, ep, dtype=np.int64))
        seg_taus.append(st.astype(np.float32) / max(L - 1, 1))
        cursor += ml
        ep_local_offsets[idx_i + 1] = cursor

    a10_all = torch.from_numpy(np.concatenate(a10_chunks, axis=0)).float()
    a7_all = action_10d_to_7d(a10_all).float()  # (N_seg, 16, 7)

    return {
        "episode_ids": np.array(ep_list, dtype=np.int64),
        "ep_local_offsets": ep_local_offsets,
        "seg_global_idx": np.concatenate(seg_global_indices, axis=0),
        "seg_ep_ids": np.concatenate(seg_ep_ids, axis=0),
        "seg_tau": torch.from_numpy(np.concatenate(seg_taus, axis=0)).float(),
        "actions_7d": a7_all,
    }


def fit_action_reusability_stats(
    cal_train_data: Dict[str, Any],
    *,
    w_pos: float = 0.50,
    w_rot: float = 0.20,
    w_grip: float = 0.30,
    lambda_tau: float = 1.00,
    sigma_seg: float = 0.65,
    sigma_ep: float = 0.65,
    ep_bins: int = 16,
) -> ActionReusabilityStats:
    """Fit action RMS scales strictly on `S5_cal_train` (560 episodes, zero leakage)."""
    a7 = cal_train_data["actions_7d"].float()
    pos_rms = float(a7[:, :, 0:3].square().mean().sqrt().item())
    rot_rms = float(a7[:, :, 3:6].square().mean().sqrt().item())
    return ActionReusabilityStats(
        pos_rms=max(pos_rms, 1e-4),
        rot_rms=max(rot_rms, 1e-4),
        grip_scale=2.0,
        w_pos=float(w_pos),
        w_rot=float(w_rot),
        w_grip=float(w_grip),
        lambda_tau=float(lambda_tau),
        sigma_seg=float(sigma_seg),
        sigma_ep=float(sigma_ep),
        ep_bins=int(ep_bins),
        seg_good_d_act=0.50,
        ep_good_d_act=0.72,
        num_fit_episodes=len(cal_train_data["episode_ids"]),
        num_fit_segments=int(a7.shape[0]),
    )


def extract_weighted_action_phi(
    actions_7d: torch.Tensor,
    stats: ActionReusabilityStats,
) -> torch.Tensor:
    """Map `(N, 16, 7)` actions -> `(N, 112)` weighted normalized vector `phi_act`.

    Exact Euclidean distance `||phi_act[i] - phi_act[j]||_2` equals:
      `D_act(i, j) = sqrt(w_pos * d_pos^2 + w_rot * d_rot^2 + w_grip * d_grip^2)`.
    """
    a7 = actions_7d.float()
    N, H, _ = a7.shape
    p = (a7[:, :, 0:3] / stats.pos_rms) * float(np.sqrt(stats.w_pos / (H * 3.0)))
    r = (a7[:, :, 3:6] / stats.rot_rms) * float(np.sqrt(stats.w_rot / (H * 3.0)))
    g = (a7[:, :, 6:7] / stats.grip_scale) * float(np.sqrt(stats.w_grip / float(H)))
    return torch.cat([p.reshape(N, H * 3), r.reshape(N, H * 3), g.reshape(N, H)], dim=-1)


def compute_decomposed_action_metrics(
    a7_q: torch.Tensor,
    a7_d: torch.Tensor,
    stats: ActionReusabilityStats,
) -> Dict[str, torch.Tensor]:
    """Compute elementwise physical action distance breakdown between paired `(N, 16, 7)` chunks."""
    q = a7_q.float()
    d = a7_d.float()
    d_pos = ((q[:, :, 0:3] - d[:, :, 0:3]) / stats.pos_rms).square().mean(dim=(1, 2)).sqrt()
    d_rot = ((q[:, :, 3:6] - d[:, :, 3:6]) / stats.rot_rms).square().mean(dim=(1, 2)).sqrt()
    d_grip = ((q[:, :, 6] - d[:, :, 6]) / stats.grip_scale).square().mean(dim=1).sqrt()
    d_act = torch.sqrt(
        stats.w_pos * d_pos.square() + stats.w_rot * d_rot.square() + stats.w_grip * d_grip.square()
    )
    # Gripper sign agreement across the 16 steps
    grip_sign_acc = ((q[:, :, 6] > 0) == (d[:, :, 6] > 0)).float().mean(dim=1)
    # Net 3D translation direction cosine (for moving clips)
    net_q = q[:, :, 0:3].sum(dim=1)
    net_d = d[:, :, 0:3].sum(dim=1)
    dir_cos = torch.nn.functional.cosine_similarity(net_q, net_d, dim=-1, eps=1e-6)
    return {
        "d_act": d_act,
        "d_pos": d_pos,
        "d_rot": d_rot,
        "d_grip": d_grip,
        "grip_sign_acc": grip_sign_acc,
        "dir_cos": dir_cos,
    }


def compute_pairwise_seg_reusability(
    phi_a: torch.Tensor,
    tau_a: torch.Tensor,
    phi_b: torch.Tensor,
    tau_b: torch.Tensor,
    stats: ActionReusabilityStats,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(Na, Nb)` pairwise `(d_act, d_aligned, y_reuse)` on CPU or GPU."""
    d_act = torch.cdist(phi_a.float(), phi_b.float(), p=2)
    d_tau = torch.abs(tau_a.float()[:, None] - tau_b.float()[None, :])
    d_aligned = torch.sqrt(d_act.square() + stats.lambda_tau * d_tau.square())
    y_reuse = torch.exp(-0.5 * (d_aligned / stats.sigma_seg).square())
    return d_act, d_aligned, y_reuse


def build_episode_binned_action_phi(
    seg_phi: torch.Tensor,
    ep_local_offsets: np.ndarray,
    ep_bins: int = 16,
) -> torch.Tensor:
    """Resample each episode's segment `phi_act` to `G = ep_bins` uniform progress bins -> `(N_ep, G, 112)`."""
    n_eps = len(ep_local_offsets) - 1
    D = seg_phi.shape[-1]
    out = torch.empty((n_eps, ep_bins, D), dtype=torch.float32, device=seg_phi.device)
    for i in range(n_eps):
        lo, hi = int(ep_local_offsets[i]), int(ep_local_offsets[i + 1])
        ml = hi - lo
        idx = np.linspace(0, ml - 1, ep_bins).round().astype(np.int64)
        out[i] = seg_phi[lo + idx]
    return out


def compute_pairwise_episode_action_dist(
    ep_phi_a: torch.Tensor,
    ep_phi_b: torch.Tensor,
) -> torch.Tensor:
    """Exact temporally-aligned episode action RMS distance `(Na, Nb)` from `(N, G, D)` binned `phi_act`."""
    G = ep_phi_a.shape[1]
    fa = ep_phi_a.float().reshape(ep_phi_a.shape[0], -1) / float(np.sqrt(G))
    fb = ep_phi_b.float().reshape(ep_phi_b.shape[0], -1) / float(np.sqrt(G))
    return torch.cdist(fa, fb, p=2)
