"""D4.3-A Spatial Correspondence Transfer Module (Frozen Stop-Grad DINOv2 4x4 Grid).

Strictly obeys all D4.3 locked constraints:
  - Uses ONLY frozen, stop-gradient DINOv2 Reg-B/14 4x4 patch features from `clip_curr`
    (ZERO leakage from `clip_fut`, ZERO Oracle labels, ZERO Task IDs, ZERO new downstream modules).
  - Computes 16x16 intra-camera correspondence matrices independently for camera 0 (`agentview`)
    and camera 1 (`eye_in_hand`); ZERO cross-camera matching.
  - Includes a calibrated Null Candidate (17th column) so unmatched query cells attenuate to 0
    rather than pulling false-match payloads.
  - Distinguishes Source Anchor vs Goal Anchor vs Idle Distractor using frozen DINO temporal
    activity, signed feature delta (`v_last - v_first`), and early-vs-late motion phase.
  - Transports FULL uncompressed 384D donor spatial payloads:
        z_tilde_{j->i, c, s} = sum_{s'=1}^{16} A_{i, j, c, s, s'} * z_op_{j, c, s'}
    preserving exact `(B, 32, 384)` output interface into `D2SpatialFuturePredictor`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from . import (
    CORR_CENTER_VIEW,
    CORR_DETREND_CELL_ALPHA,
    CORR_NULL_SIM,
    CORR_TEMP,
    CORR_W_ACT_PENALTY,
    CORR_W_APP,
    CORR_W_DELTA,
    CORR_W_TEMPORAL_PHASE,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
)


@dataclass(frozen=True)
class CorrespondenceConfig:
    mode: str = "dino_role"  # "fixed" | "dino_vis" | "dino_role"
    temp: float = CORR_TEMP
    null_sim: float = CORR_NULL_SIM
    w_app: float = CORR_W_APP
    w_delta: float = CORR_W_DELTA
    w_act_penalty: float = CORR_W_ACT_PENALTY
    w_temporal_phase: float = CORR_W_TEMPORAL_PHASE
    center_view: bool = CORR_CENTER_VIEW
    detrend_cell_alpha: float = CORR_DETREND_CELL_ALPHA
    app_frame: str = "first"  # "first" | "mean"
    spatial_prior: float = 0.0  # optional tie-breaker on diagonal (default 0 = pure cross-position)
    top_m: int = NUM_PATCHES_4X4  # sparse top-M donor cell restriction (16 = dense, 2-3 = sharp sparse)


@torch.no_grad()
def extract_frozen_dino_cell_descriptors(
    clip_patches: torch.Tensor,
    *,
    center_view: bool = True,
    detrend_cell_alpha: float = CORR_DETREND_CELL_ALPHA,
    app_frame: str = "first",
) -> Dict[str, torch.Tensor]:
    """Extract strictly stop-gradient per-cell appearance & role descriptors from `(B, L, 2, 16, 768)`.

    All outputs are detached float32 tensors on `clip_patches.device`:
      - `app`: `(B, 2, 16, 768)` L2-normalized appearance descriptor per cell.
      - `delta`: `(B, 2, 16, 768)` L2-normalized signed temporal delta `v_{L-1} - v_0`.
      - `act`: `(B, 2, 16)` view-normalized motion activity in `[0, 1]`.
      - `phase`: `(B, 2, 16, max(L-1, 1))` L2-normalized early-vs-late motion profile.
    """
    x = clip_patches.detach().float()
    assert x.ndim == 5 and x.shape[2] == NUM_CAMERAS and x.shape[3] == NUM_PATCHES_4X4, (
        f"Expected (B, L, 2, 16, D), got {tuple(x.shape)}"
    )
    B, L, C, P, D = x.shape

    if app_frame == "mean":
        v_app = x.mean(dim=1)  # (B, 2, 16, D)
    else:
        v_app = x[:, 0]  # (B, 2, 16, D)

    if detrend_cell_alpha > 0.0 and B >= 4:
        v_app = v_app - float(detrend_cell_alpha) * v_app.mean(dim=0, keepdim=True)
    if center_view:
        v_app = v_app - v_app.mean(dim=-2, keepdim=True)
    app = F.normalize(v_app, dim=-1, eps=1e-6)

    if L >= 2:
        dv = x[:, -1] - x[:, 0]  # (B, 2, 16, D) signed departure vs arrival direction
        if detrend_cell_alpha > 0.0 and B >= 4:
            dv = dv - float(detrend_cell_alpha) * dv.mean(dim=0, keepdim=True)
        delta = F.normalize(dv, dim=-1, eps=1e-6)

        step_d = (x[:, 1:] - x[:, :-1]).norm(dim=-1)  # (B, L-1, 2, 16)
        m = step_d.mean(dim=1)  # (B, 2, 16)
        # Normalize relative to view peak with floor so near-static clips don't amplify noise
        m_scale = m.max(dim=-1, keepdim=True).values.clamp_min(1.5)
        act = (m / m_scale).clamp(0.0, 1.0)

        # Temporal phase profile (early vs mid vs late motion energy)
        phase_raw = step_d.permute(0, 2, 3, 1)  # (B, 2, 16, L-1)
        phase = F.normalize(phase_raw + 1e-4, dim=-1, eps=1e-6)
    else:
        delta = torch.zeros_like(app)
        act = torch.zeros((B, C, P), device=x.device, dtype=torch.float32)
        phase = torch.ones((B, C, P, 1), device=x.device, dtype=torch.float32)

    return {
        "app": app.detach(),
        "delta": delta.detach(),
        "act": act.detach(),
        "phase": phase.detach(),
    }


@torch.no_grad()
def compute_dino_correspondence_topk(
    clip_query: torch.Tensor,
    clip_donor: torch.Tensor,
    donor_idx: torch.Tensor,
    cfg: CorrespondenceConfig,
    *,
    desc_query: Optional[Dict[str, torch.Tensor]] = None,
    desc_donor: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    """Compute intra-camera 16x16 soft correspondence matrices for `(B_q, K)` selected donors.

    Args:
        clip_query: `(B_q, L, 2, 16, 768)` frozen DINO query clips (strictly stop-grad).
        clip_donor: `(B_d, L, 2, 16, 768)` frozen DINO donor clips (strictly stop-grad).
        donor_idx : `(B_q, K)` long indices into `clip_donor`.
        cfg       : `CorrespondenceConfig`.

    Returns dict (all detached float32):
        - `A`     : `(B_q, K, 2, 16, 16)` soft correspondence (`sum_{s'} A <= 1`).
        - `p_null`: `(B_q, K, 2, 16)` Null Candidate probability per query cell.
        - `sim`   : `(B_q, K, 2, 16, 16)` raw combined similarity matrix before softmax.
    """
    B_q, K = donor_idx.shape
    dev = clip_query.device

    if cfg.mode == "fixed":
        eye = torch.eye(NUM_PATCHES_4X4, device=dev, dtype=torch.float32)
        A = eye.view(1, 1, 1, NUM_PATCHES_4X4, NUM_PATCHES_4X4).expand(
            B_q, K, NUM_CAMERAS, NUM_PATCHES_4X4, NUM_PATCHES_4X4
        ).contiguous()
        p_null = torch.zeros((B_q, K, NUM_CAMERAS, NUM_PATCHES_4X4), device=dev, dtype=torch.float32)
        return {"A": A, "p_null": p_null, "sim": A}

    dq = (
        desc_query
        if desc_query is not None
        else extract_frozen_dino_cell_descriptors(
            clip_query,
            center_view=cfg.center_view,
            detrend_cell_alpha=cfg.detrend_cell_alpha,
            app_frame=cfg.app_frame,
        )
    )
    dd = (
        desc_donor
        if desc_donor is not None
        else extract_frozen_dino_cell_descriptors(
            clip_donor,
            center_view=cfg.center_view,
            detrend_cell_alpha=cfg.detrend_cell_alpha,
            app_frame=cfg.app_frame,
        )
    )

    # Gather donor descriptors for top-K donors: (B_q, K, 2, 16, ...)
    app_q = dq["app"].unsqueeze(1)             # (B_q, 1, 2, 16, D)
    app_d = dd["app"][donor_idx]               # (B_q, K, 2, 16, D)
    sim_app = torch.einsum("bkcsd,bkctd->bkcst", app_q.expand(-1, K, -1, -1, -1), app_d)

    if cfg.mode == "dino_vis":
        sim = float(cfg.w_app) * sim_app
    elif cfg.mode == "dino_role":
        act_q = dq["act"].unsqueeze(1).expand(-1, K, -1, -1)  # (B_q, K, 2, 16)
        act_d = dd["act"][donor_idx]                           # (B_q, K, 2, 16)
        joint_act = torch.sqrt((act_q.unsqueeze(-1) * act_d.unsqueeze(-2)).clamp_min(0.0))  # (B_q, K, 2, 16, 16)
        act_diff = (act_q.unsqueeze(-1) - act_d.unsqueeze(-2)).abs()  # (B_q, K, 2, 16, 16)

        del_q = dq["delta"].unsqueeze(1).expand(-1, K, -1, -1, -1)
        del_d = dd["delta"][donor_idx]
        sim_delta = torch.einsum("bkcsd,bkctd->bkcst", del_q, del_d)

        ph_q = dq["phase"].unsqueeze(1).expand(-1, K, -1, -1, -1)
        ph_d = dd["phase"][donor_idx]
        sim_phase = torch.einsum("bkcsd,bkctd->bkcst", ph_q, ph_d) - 0.5

        sim = (
            float(cfg.w_app) * sim_app
            + float(cfg.w_delta) * joint_act * sim_delta
            - float(cfg.w_act_penalty) * act_diff
            + float(cfg.w_temporal_phase) * joint_act * sim_phase
        )
    else:
        raise ValueError(f"Unknown correspondence mode: {cfg.mode!r}")

    if cfg.spatial_prior != 0.0:
        eye = torch.eye(NUM_PATCHES_4X4, device=dev, dtype=torch.float32).view(1, 1, 1, 16, 16)
        sim = sim + float(cfg.spatial_prior) * eye

    tau = max(float(cfg.temp), 1e-3)
    if 0 < int(cfg.top_m) < NUM_PATCHES_4X4:
        m_vals, m_inds = torch.topk(sim, k=int(cfg.top_m), dim=-1)
        sim_sparse = torch.full_like(sim, -1e9)
        sim_sparse.scatter_(-1, m_inds, m_vals)
        logits_match = sim_sparse / tau
    else:
        logits_match = sim / tau  # (B_q, K, 2, 16, 16)
    logits_null = torch.full(
        (B_q, K, NUM_CAMERAS, NUM_PATCHES_4X4, 1),
        float(cfg.null_sim) / tau,
        device=dev,
        dtype=torch.float32,
    )
    probs_ext = torch.softmax(torch.cat([logits_match, logits_null], dim=-1), dim=-1)
    A = probs_ext[..., :NUM_PATCHES_4X4].contiguous()
    p_null = probs_ext[..., NUM_PATCHES_4X4].contiguous()
    return {"A": A, "p_null": p_null, "sim": sim}


def remap_donor_payloads_topk(
    z_op_donor: torch.Tensor,
    donor_idx: torch.Tensor,
    A: torch.Tensor,
    w_cond_topk: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Transport FULL uncompressed 32x384 donor payloads onto query 4x4 grids via `A`.

    Implements:
        z_tilde_{j->i, c, s} = sum_{s'=1}^{16} A_{i, j, c, s, s'} * z_op_{j, c, s'}
    separately for each camera `c in {0, 1}` (ZERO cross-camera mixing, ZERO 384D compression).

    Args:
        z_op_donor  : `(B_d, 32, 384)` donor behavior payloads (gradients flow through this!).
        donor_idx   : `(B_q, K)` selected donor indices (index 0 = Top-1 donor).
        A           : `(B_q, K, 2, 16, 16)` stop-grad intra-camera soft correspondence matrices.
        w_cond_topk : `(B_q, K)` normalized conditional donor weights (sum to 1 over K).

    Returns:
        - `z_tilde_soft`: `(B_q, 32, 384)` soft Top-K weighted remapped payload.
        - `z_tilde_t1`  : `(B_q, 32, 384)` straight-through Top-1 remapped payload.
    """
    B_q, K = donor_idx.shape
    D = z_op_donor.shape[-1]
    assert z_op_donor.shape[1] == NUM_CAMERAS * NUM_PATCHES_4X4

    zd = z_op_donor.reshape(-1, NUM_CAMERAS, NUM_PATCHES_4X4, D)  # (B_d, 2, 16, 384)
    zd_topk = zd[donor_idx]  # (B_q, K, 2, 16, 384)

    # Remap each donor k onto query i's 4x4 grid per camera: (B_q, K, 2, 16, 384)
    A_sg = A.detach().to(dtype=zd_topk.dtype)
    z_remapped_k = torch.einsum("bkcst,bkctd->bkcsd", A_sg, zd_topk)

    # Soft Top-K combination across donors
    w_k = w_cond_topk.to(dtype=z_remapped_k.dtype)  # (B_q, K)
    z_soft = torch.einsum("bk,bkcsd->bcsd", w_k, z_remapped_k).reshape(B_q, NUM_CAMERAS * NUM_PATCHES_4X4, D)

    # Hard Top-1 donor (k=0) with straight-through gradient from soft Top-K
    z_t1_hard = z_remapped_k[:, 0].reshape(B_q, NUM_CAMERAS * NUM_PATCHES_4X4, D)
    z_t1 = z_t1_hard + (z_soft - z_soft.detach())
    return z_soft, z_t1


@torch.no_grad()
def summarize_correspondence_stats(A: torch.Tensor, p_null: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Compute diagnostic health stats for soft correspondence `A (B, K, 2, 16, 16)` and `p_null`."""
    diag_mass = torch.diagonal(A, dim1=-2, dim2=-1).mean()
    off_diag_mass = (A.sum(dim=-1) - torch.diagonal(A, dim1=-2, dim2=-1)).mean()
    null_mean = p_null.mean()
    # Normalized row entropy over 17 outcomes (16 cells + Null)
    probs = torch.cat([A, p_null.unsqueeze(-1)], dim=-1).clamp_min(1e-8)
    ent = -(probs * probs.log()).sum(dim=-1).mean() / float(torch.log(torch.tensor(17.0)))
    # Top-1 off-diagonal move fraction (how often argmax match s' != s)
    argmax_s = A.argmax(dim=-1)  # (B, K, 2, 16)
    s_grid = torch.arange(NUM_PATCHES_4X4, device=A.device).view(1, 1, 1, NUM_PATCHES_4X4)
    moved_frac = (argmax_s != s_grid).float().mean()
    return {
        "corr_diag_mass": diag_mass.detach(),
        "corr_offdiag_mass": off_diag_mass.detach(),
        "corr_null_mass": null_mean.detach(),
        "corr_ent_norm": ent.detach(),
        "corr_moved_frac": moved_frac.detach(),
    }
