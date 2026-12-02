"""E23 Phase 1: Lightweight Action-Anchored Relation Scorer R_theta(z_i, z_j).

Implements the exact, ultra-lightweight (344K params — single linear map W_theta: 3072 -> 112)
Closed-Form Ridge Action-Anchored Relation Calibrator:
    R_theta(z_i, z_j) = cos(z_norm_i, z_norm_j) - beta * ||W_theta z_norm_i - W_theta z_norm_j||_2

Why Closed-Form Ridge + Residual Cosine?
  1. Ultra-lightweight (344,064 params = 0.22% of policy, zero complex networks, 100% deterministic).
  2. Preserves the full 3072D pretrained frozen encoder geometry (no 256D bottleneck collapse).
  3. Directly anchors the frozen latent to normalized short-horizon motion (3D pos + 3D rot)
     and gripper trajectories with exact resolution down to d_act -> 0 (no Gaussian kernel saturation).
  4. Episode-level temporally-aligned relation aggregates R_theta across G=16 uniform progress bins:
       S_ep(i, j) = (1/G) sum_g cos(z_{i,g}, z_{j,g}) - beta * sqrt((1/G) sum_g ||W z_{i,g} - W z_{j,g}||_2^2)

STRICT ANTI-LEAKAGE GUARANTEES:
  - Frozen E22 encoders (`e19_g2`, `g2_no_reuse`) are never modified.
  - W_theta is fit strictly on `S5_cal_train` (560 episodes, 8,495 segments).
  - Ridge alpha, fusion weight beta, and No-Match thresholds (tau_clip, tau_ep) are selected
    STRICTLY on internal `S5_cal_val` (140 episodes, 2,004 segments).
  - Hard `allowed_episode_ids=s5_eps` guarantees ZERO access to U_95% or Val actions.
  - ZERO usage of `task_id` anywhere.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from e5.train import atomic_torch_save, atomic_write_json, seed_everything

from . import (
    DEFAULT_SEED,
    E23_CACHE_DIR,
    E23_SCORERS_DIR,
    EMBED_DIM,
    ENCODER_KEYS,
    NUM_BEHAVIOR_TOKENS,
)
from .action_reusability import (
    ActionReusabilityStats,
    build_episode_binned_action_phi,
    compute_pairwise_episode_action_dist,
    extract_weighted_action_phi,
    fit_action_reusability_stats,
    load_allowed_segment_actions,
    load_segment_metadata,
)
from .audit_and_cache import CAL_SPLIT_PATH


class ActionAnchoredRelationScorer(nn.Module):
    """Lightweight (344K params) linear action-anchor + residual cosine relation scorer."""

    def __init__(
        self,
        in_dim: int = NUM_BEHAVIOR_TOKENS * EMBED_DIM,
        action_phi_dim: int = 112,
        beta_clip: float = 1.0,
        beta_ep: float = 2.0,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.action_phi_dim = int(action_phi_dim)
        self.register_buffer("W", torch.zeros(self.in_dim, self.action_phi_dim, dtype=torch.float32))
        self.register_buffer("b", torch.zeros(self.action_phi_dim, dtype=torch.float32))
        self.register_buffer("beta_clip", torch.tensor(float(beta_clip), dtype=torch.float32))
        self.register_buffer("beta_ep", torch.tensor(float(beta_ep), dtype=torch.float32))

    def predict_action_phi(self, z_norm: torch.Tensor) -> torch.Tensor:
        """Map normalized `(..., 4, 768)` or `(..., 3072)` -> predicted `phi_act` `(..., 112)`."""
        orig_shape = z_norm.shape[:-2] if z_norm.ndim >= 3 and z_norm.shape[-1] == EMBED_DIM else z_norm.shape[:-1]
        x = z_norm.float().reshape(-1, self.in_dim)
        out = x @ self.W + self.b[None, :]
        return out.reshape(*orig_shape, self.action_phi_dim)

    def encode_unit_z_and_phi(self, z_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(z_unit (..., 3072), phi_hat (..., 112))`."""
        orig_shape = z_norm.shape[:-2] if z_norm.ndim >= 3 and z_norm.shape[-1] == EMBED_DIM else z_norm.shape[:-1]
        x = z_norm.float().reshape(-1, self.in_dim)
        z_unit = F.normalize(x, dim=-1)
        phi_hat = x @ self.W + self.b[None, :]
        return z_unit.reshape(*orig_shape, self.in_dim), phi_hat.reshape(*orig_shape, self.action_phi_dim)


def _calibrate_nomatch_threshold_on_cal_val(
    scores: np.ndarray,
    d_acts: np.ndarray,
    good_thresh: float,
) -> Dict[str, float]:
    """Select No-Match threshold strictly on S5_cal_val maximizing F1 of valid low-action-dist matches."""
    is_good = d_acts <= good_thresh
    cands = np.unique(np.quantile(scores, np.linspace(0.05, 0.95, 91)))
    best_f1 = -1.0
    best_tau = float(np.median(scores))
    best_prec = 0.0
    best_rec = 0.0
    best_rej = 0.0

    for tau in cands:
        acc = scores >= tau
        tp = float(np.sum(acc & is_good))
        fp = float(np.sum(acc & (~is_good)))
        fn = float(np.sum((~acc) & is_good))
        prec = tp / max(tp + fp, 1.0)
        rec = tp / max(tp + fn, 1.0)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-8)
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)
            best_prec = prec
            best_rec = rec
            best_rej = float(np.mean(~acc))
    return {
        "threshold": best_tau,
        "cal_val_f1": round(best_f1, 4),
        "cal_val_precision": round(best_prec, 4),
        "cal_val_recall": round(best_rec, 4),
        "cal_val_reject_rate": round(best_rej, 4),
        "cal_val_good_base_rate": round(float(np.mean(is_good)), 4),
        "good_d_act_thresh": float(good_thresh),
    }


def _gather_ep_binned(tensor: torch.Tensor, mem_offs: np.ndarray, mem_lens: np.ndarray, ep_ids: np.ndarray, ep_bins: int) -> torch.Tensor:
    idx = np.empty((len(ep_ids), ep_bins), dtype=np.int64)
    for i, ep in enumerate(ep_ids):
        lo, ml = int(mem_offs[int(ep)]), int(mem_lens[int(ep)])
        idx[i] = lo + np.linspace(0, ml - 1, ep_bins).round().astype(np.int64)
    return tensor[torch.from_numpy(idx.reshape(-1)).to(tensor.device)].reshape(len(ep_ids), ep_bins, -1)


def train_relation_scorer(
    encoder_key: str,
    *,
    seed: int = DEFAULT_SEED,
    output_dir: Optional[Path] = None,
    device: torch.device = torch.device("cuda"),
) -> Path:
    """Fit closed-form Ridge action-anchor W_theta strictly on S5_cal_train + select (alpha, beta, tau) on S5_cal_val."""
    assert encoder_key in ENCODER_KEYS, f"Unsupported encoder_key={encoder_key}"
    seed_everything(seed)
    t0 = time.monotonic()

    cal_split = json.loads(CAL_SPLIT_PATH.read_text())
    s5_eps = cal_split["s5_episode_indices"]
    cal_train_eps = cal_split["cal_train_episode_indices"]
    cal_val_eps = cal_split["cal_val_episode_indices"]

    # STRICT ANTI-LEAKAGE: Only S_5% episodes permitted!
    tr_act = load_allowed_segment_actions(cal_train_eps, allowed_episode_ids=s5_eps)
    va_act = load_allowed_segment_actions(cal_val_eps, allowed_episode_ids=s5_eps)
    stats = fit_action_reusability_stats(tr_act)
    meta = load_segment_metadata()

    cache_pl = torch.load(E23_CACHE_DIR / f"{encoder_key}_mem_b_fp16.pt", map_location="cpu", weights_only=False)
    mem_b = cache_pl["mem_b"]
    z_mean = cache_pl["z_mean"].float().reshape(1, NUM_BEHAVIOR_TOKENS, EMBED_DIM)
    s_c = float(cache_pl["latent_std_s_c"])
    zm_d = z_mean.to(device)

    X_tr = ((mem_b[tr_act["seg_global_idx"]].to(device, dtype=torch.float32) - zm_d) / s_c).reshape(-1, 3072)
    Y_tr = extract_weighted_action_phi(tr_act["actions_7d"], stats).to(device)
    X_va = ((mem_b[va_act["seg_global_idx"]].to(device, dtype=torch.float32) - zm_d) / s_c).reshape(-1, 3072)
    Y_va = extract_weighted_action_phi(va_act["actions_7d"], stats).to(device)

    # Center Y on S5_cal_train for intercept b
    y_mean = Y_tr.mean(dim=0)
    x_mean = X_tr.mean(dim=0)
    Xc = X_tr - x_mean[None, :]
    Yc = Y_tr - y_mean[None, :]
    XtX = Xc.T @ Xc
    XtY = Xc.T @ Yc
    eye = torch.eye(3072, device=device, dtype=torch.float32)

    # 1. Select Ridge alpha strictly on S5_cal_val MSE
    alpha_grid = [5.0, 15.0, 30.0, 50.0, 100.0, 200.0, 500.0, 1000.0]
    best_alpha = 50.0
    best_val_mse = float("inf")
    best_W: Optional[torch.Tensor] = None
    best_b: Optional[torch.Tensor] = None
    alpha_sweep = []
    for alpha in alpha_grid:
        W = torch.linalg.solve(XtX + float(alpha) * eye, XtY)
        b = y_mean - x_mean @ W
        pred_va = X_va @ W + b[None, :]
        mse = float((pred_va - Y_va).square().mean().item())
        r2 = 1.0 - mse / float(Y_va.var().item())
        alpha_sweep.append({"alpha": alpha, "cal_val_mse": round(mse, 6), "cal_val_r2": round(r2, 5)})
        if mse < best_val_mse:
            best_val_mse = mse
            best_alpha = alpha
            best_W = W
            best_b = b

    assert best_W is not None and best_b is not None
    best_r2 = 1.0 - best_val_mse / float(Y_va.var().item())

    # 2. Select fusion weights (beta_clip, beta_ep) strictly on S5_cal_val -> S5_cal_train retrieval!
    Z_tr_u = F.normalize(X_tr, dim=-1)
    Z_va_u = F.normalize(X_va, dim=-1)
    P_tr = X_tr @ best_W + best_b[None, :]
    P_va = X_va @ best_W + best_b[None, :]

    # Clip-level cal_val -> cal_train
    sim_z_clip = Z_va_u @ Z_tr_u.T
    dist_p_clip = torch.cdist(P_va, P_tr, p=2)
    gt_d_clip = torch.cdist(Y_va, Y_tr, p=2)

    beta_grid = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    best_beta_clip = 1.0
    best_clip_d = float("inf")
    best_clip_scores = None
    best_clip_d_arr = None
    clip_beta_sweep = []
    for beta in beta_grid:
        sc_mat = sim_z_clip - beta * dist_p_clip
        top_sc, top_idx = sc_mat.max(dim=-1)
        d_top1 = gt_d_clip[torch.arange(len(Y_va), device=device), top_idx]
        md = float(d_top1.mean().item())
        clip_beta_sweep.append({"beta": beta, "cal_val_clip_d1": round(md, 5)})
        if md < best_clip_d:
            best_clip_d = md
            best_beta_clip = beta
            best_clip_scores = top_sc.cpu().numpy()
            best_clip_d_arr = d_top1.cpu().numpy()

    # Episode-level cal_val -> cal_train (16 uniform progress bins)
    def _local_ep_binned(seg_t: torch.Tensor, local_offs: np.ndarray, ep_bins: int) -> torch.Tensor:
        n_e = len(local_offs) - 1
        out = torch.empty((n_e, ep_bins, seg_t.shape[-1]), dtype=torch.float32, device=seg_t.device)
        for i in range(n_e):
            lo, hi = int(local_offs[i]), int(local_offs[i + 1])
            idx = np.linspace(0, hi - lo - 1, ep_bins).round().astype(np.int64)
            out[i] = seg_t[lo + idx]
        return out

    G = stats.ep_bins
    Z_tr_ep = _local_ep_binned(Z_tr_u, tr_act["ep_local_offsets"], G)
    Z_va_ep = _local_ep_binned(Z_va_u, va_act["ep_local_offsets"], G)
    P_tr_ep = _local_ep_binned(P_tr, tr_act["ep_local_offsets"], G)
    P_va_ep = _local_ep_binned(P_va, va_act["ep_local_offsets"], G)
    Y_tr_ep = build_episode_binned_action_phi(Y_tr, tr_act["ep_local_offsets"], ep_bins=G)
    Y_va_ep = build_episode_binned_action_phi(Y_va, va_act["ep_local_offsets"], ep_bins=G)

    sim_z_ep = (Z_va_ep.reshape(len(cal_val_eps), -1) @ Z_tr_ep.reshape(len(cal_train_eps), -1).T) / float(G)
    dist_p_ep = torch.cdist(
        P_va_ep.reshape(len(cal_val_eps), -1) / float(np.sqrt(G)),
        P_tr_ep.reshape(len(cal_train_eps), -1) / float(np.sqrt(G)),
        p=2,
    )
    gt_d_ep = compute_pairwise_episode_action_dist(Y_va_ep, Y_tr_ep)
    oracle_d_ep = float(gt_d_ep.min(dim=-1).values.mean().item())
    oracle_top3 = gt_d_ep.topk(3, dim=-1, largest=False).indices

    best_beta_ep = 2.0
    best_ep_d = float("inf")
    best_ep_scores = None
    best_ep_d_arr = None
    best_ep_hit3 = 0.0
    ep_beta_sweep = []
    for beta in beta_grid:
        sc_mat = sim_z_ep - beta * dist_p_ep
        top_sc, top_idx = sc_mat.max(dim=-1)
        d_top1 = gt_d_ep[torch.arange(len(cal_val_eps), device=device), top_idx]
        md = float(d_top1.mean().item())
        hit3 = float((top_idx[:, None] == oracle_top3).any(dim=-1).float().mean().item())
        ep_beta_sweep.append({"beta": beta, "cal_val_ep_d1": round(md, 5), "cal_val_hit3": round(hit3, 4)})
        if md < best_ep_d:
            best_ep_d = md
            best_beta_ep = beta
            best_ep_scores = top_sc.cpu().numpy()
            best_ep_d_arr = d_top1.cpu().numpy()
            best_ep_hit3 = hit3

    assert best_clip_scores is not None and best_clip_d_arr is not None
    assert best_ep_scores is not None and best_ep_d_arr is not None

    # 3. Calibrate No-Match thresholds strictly on S5_cal_val!
    nomatch_clip = _calibrate_nomatch_threshold_on_cal_val(best_clip_scores, best_clip_d_arr, stats.seg_good_d_act)
    nomatch_ep = _calibrate_nomatch_threshold_on_cal_val(best_ep_scores, best_ep_d_arr, stats.ep_good_d_act)

    scorer = ActionAnchoredRelationScorer(
        in_dim=3072,
        action_phi_dim=112,
        beta_clip=best_beta_clip,
        beta_ep=best_beta_ep,
    )
    scorer.W.copy_(best_W.cpu())
    scorer.b.copy_(best_b.cpu())
    n_params = int(scorer.W.numel() + scorer.b.numel() + 2)

    out_dir = output_dir if output_dir is not None else (E23_SCORERS_DIR / f"{encoder_key}_anchor_s{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "scorer_type": "closed_form_ridge_residual_cosine",
        "encoder_key": encoder_key,
        "seed": int(seed),
        "n_params": n_params,
        "in_dim": 3072,
        "action_phi_dim": 112,
        "best_ridge_alpha": float(best_alpha),
        "best_beta_clip": float(best_beta_clip),
        "best_beta_ep": float(best_beta_ep),
        "cal_val_action_r2": round(best_r2, 5),
        "cal_val_action_mse": round(best_val_mse, 6),
        "cal_val_clip_d1": round(best_clip_d, 5),
        "cal_val_ep_d1": round(best_ep_d, 5),
        "cal_val_ep_oracle_d1": round(oracle_d_ep, 5),
        "cal_val_ep_hit3": round(best_ep_hit3, 4),
        "cal_train_episodes": len(cal_train_eps),
        "cal_val_episodes": len(cal_val_eps),
        "uses_task_id": False,
        "uses_u95_actions": False,
        "uses_val_actions": False,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    nomatch_cal = {"clip_sim": nomatch_clip, "ep_sim": nomatch_ep}

    ckpt_path = out_dir / "best_scorer.pt"
    atomic_torch_save(
        {
            "stage": "e23_action_anchored_relation_scorer",
            "encoder_key": encoder_key,
            "state_dict": scorer.state_dict(),
            "config": config,
            "action_stats": stats.to_dict(),
            "nomatch_calibration": nomatch_cal,
            "alpha_sweep": alpha_sweep,
            "clip_beta_sweep": clip_beta_sweep,
            "ep_beta_sweep": ep_beta_sweep,
        },
        ckpt_path,
    )
    atomic_write_json(
        {
            "config": config,
            "action_stats": stats.to_dict(),
            "nomatch_calibration": nomatch_cal,
            "alpha_sweep": alpha_sweep,
            "clip_beta_sweep": clip_beta_sweep,
            "ep_beta_sweep": ep_beta_sweep,
        },
        out_dir / "metrics.json",
    )
    print(
        f"[E23 RidgeScorer] {encoder_key}+Anchor | params={n_params:,} | alpha={best_alpha} "
        f"cal_val R2={best_r2:.4f} | beta_clip={best_beta_clip} (clip_d1={best_clip_d:.4f}) | "
        f"beta_ep={best_beta_ep} (ep_d1={best_ep_d:.4f} vs oracle={oracle_d_ep:.4f}, hit@3={100*best_ep_hit3:.1f}%) | "
        f"ep_tau={nomatch_ep['threshold']:.4f} ({config['elapsed_sec']}s)",
        flush=True,
    )
    return ckpt_path


def load_trained_scorer(
    ckpt_path: Path, device: torch.device = torch.device("cuda")
) -> Tuple[ActionAnchoredRelationScorer, Dict[str, Any]]:
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = pl["config"]
    model = ActionAnchoredRelationScorer(
        in_dim=int(cfg["in_dim"]),
        action_phi_dim=int(cfg["action_phi_dim"]),
        beta_clip=float(cfg["best_beta_clip"]),
        beta_ep=float(cfg["best_beta_ep"]),
    )
    model.load_state_dict(pl["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device), pl


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder-key", type=str, default="all", choices=["all", *ENCODER_KEYS])
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    keys = list(ENCODER_KEYS) if args.encoder_key == "all" else [args.encoder_key]
    for mk in keys:
        train_relation_scorer(mk, seed=args.seed, device=dev)


if __name__ == "__main__":
    main()
