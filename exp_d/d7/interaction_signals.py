"""Pure-Video Local Spatio-Temporal Interaction Descriptors from Frozen DINOv2 4x4 Features.

Strictly zero labels, zero task-specific rules, zero leakage of `clip_curr[:, 1:]`:
  - Inputs: `clip_fut` `(B, 4, 2, 16, 768)` and optionally `frame0 = clip_curr[:, 0]` `(B, 2, 16, 768)`.
  - Computes intra-camera (camera 0 = agentview, camera 1 = eye_in_hand) 16x16 spatial affinity
    matrices, temporal affinity differences, cross-time antisymmetric spatial flow, and
    mean-subtracted relative motion & motion coupling changes.
  - Preserves spatial (4x4 / 16x16) and temporal structure while suppressing static background
    (via temporal differencing & motion energy weighting) and global common motion (via per-frame
    per-camera spatial mean subtraction).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

# Precompute 4x4 grid Euclidean distances and upper-triangle indices (120 unique off-diag pairs)
_GRID_RC = torch.tensor([(i // 4, i % 4) for i in range(16)], dtype=torch.float32)
_GRID_DIST_SQ = ((_GRID_RC[:, None, :] - _GRID_RC[None, :, :]) ** 2).sum(dim=-1)  # (16, 16)
_TRI_R, _TRI_C = torch.triu_indices(16, 16, offset=1)  # (120,) each


def _prep_spatial_feats(x: torch.Tensor, *, center_view: bool = True, eps: float = 1e-6) -> torch.Tensor:
    """Normalize `(..., 16, D)` DINO patches per camera/frame, optionally subtracting spatial mean."""
    xf = x.float()
    if center_view:
        xf = xf - xf.mean(dim=-2, keepdim=True)
    return F.normalize(xf, dim=-1, eps=eps)


def _spatial_locality_weight(sigma: float, device: torch.device) -> torch.Tensor:
    """Gaussian spatial locality mask on the 4x4 grid (zero diagonal)."""
    d2 = _GRID_DIST_SQ.to(device=device)
    w = torch.exp(-d2 / (2.0 * float(sigma) ** 2))
    w = w * (1.0 - torch.eye(16, device=device))
    return w


def _upper_tri(mat: torch.Tensor) -> torch.Tensor:
    """Extract strict upper triangle `(..., 16, 16)` -> `(..., 120)`."""
    return mat[..., _TRI_R, _TRI_C]


def compute_interaction_components(
    clip_fut: torch.Tensor,
    frame0: Optional[torch.Tensor] = None,
    *,
    center_view: bool = True,
    local_sigma: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    """Compute structured spatio-temporal local interaction tensors from frozen DINO 4x4 patches.

    Args:
        clip_fut: `(B, 4, 2, 16, 768)` future chunk (frames f0, f1, f2, f3).
        frame0  : optional `(B, 2, 16, 768)` query initial static frame t0 (`clip_curr[:, 0]`).
                  Never uses `clip_curr[:, 1:]`.
        center_view: subtract per-frame per-camera spatial mean before L2 norm.
        local_sigma: if set, weight 16x16 matrices by Gaussian spatial proximity on 4x4 grid.

    Returns dict of structured tensors preserving `(B, C=2, T, 16, 16)` or `(B, C=2, T, 16)` geometry:
      - `ssm_diff_step`   : `(B, 2, 3, 16, 16)` consecutive `A_{t+1} - A_t` within `clip_fut`
      - `ssm_diff_net`    : `(B, 2, 1, 16, 16)` net `A_3 - A_0` within `clip_fut`
      - `ssm_diff_ref`    : `(B, 2, 4, 16, 16)` anchor-ref `A_{f_k} - A_{t0}` (if `frame0` given)
      - `cross_flow`      : `(B, 2, 3, 16, 16)` antisymmetric cross-time flow `M_t - M_t^T`
      - `cross_flow_diff` : `(B, 2, 2, 16, 16)` temporal change of flow `F_{t+1} - F_t`
      - `self_change`     : `(B, 2, 3, 16)`     local self-dissimilarity `1 - diag(M_t)`
      - `cross_ref_asym`  : `(B, 2, 4, 16, 16)` antisymmetric flow `M_{t0->fk} - M^T` (if `frame0`)
      - `cross_ref_self`  : `(B, 2, 4, 16)`     `1 - diag(M_{t0->fk})` (if `frame0`)
      - `vel_centered`    : `(B, 2, 3, 16, 768)` mean-subtracted relative patch velocity `v_tilde`
      - `coupling`        : `(B, 2, 3, 16, 16)` motion coupling Gram `v_tilde @ v_tilde^T`
      - `coupling_diff`   : `(B, 2, 2, 16, 16)` temporal coupling change `C_{t+1} - C_t`
      - `rel_motion_sq`   : `(B, 2, 3, 16, 16)` pairwise relative motion `||v_i - v_j||^2`
      - `rel_motion_diff` : `(B, 2, 2, 16, 16)` temporal change of relative motion `R_{t+1} - R_t`
    """
    assert clip_fut.ndim == 5 and clip_fut.shape[1:4] == (4, 2, 16), f"Bad clip_fut shape {clip_fut.shape}"
    # Permute to (B, C=2, L=4, P=16, D=768)
    xf = _prep_spatial_feats(clip_fut.permute(0, 2, 1, 3, 4), center_view=center_view)
    dev = xf.device

    # 1. Intra-camera spatial affinity matrices A_t: (B, 2, 4, 16, 16)
    A_fut = torch.matmul(xf, xf.transpose(-1, -2))
    ssm_diff_step = A_fut[:, :, 1:] - A_fut[:, :, :-1]          # (B, 2, 3, 16, 16)
    ssm_diff_net = (A_fut[:, :, 3] - A_fut[:, :, 0]).unsqueeze(2)  # (B, 2, 1, 16, 16)

    # 2. Cross-time spatial affinity M_t = x_t @ x_{t+1}^T: (B, 2, 3, 16, 16)
    M_step = torch.matmul(xf[:, :, :-1], xf[:, :, 1:].transpose(-1, -2))
    cross_flow = M_step - M_step.transpose(-1, -2)              # antisymmetric, 0 for static bg!
    cross_flow_diff = cross_flow[:, :, 1:] - cross_flow[:, :, :-1]  # (B, 2, 2, 16, 16)
    self_change = (1.0 - torch.diagonal(M_step, dim1=-2, dim2=-1)).clamp_min(0.0)  # (B, 2, 3, 16)

    # 3. Relative motion & motion coupling (suppressing global camera/common motion!)
    vel_raw = xf[:, :, 1:] - xf[:, :, :-1]                      # (B, 2, 3, 16, 768)
    vel_centered = vel_raw - vel_raw.mean(dim=-2, keepdim=True)  # removes uniform common motion!
    coupling = torch.matmul(vel_centered, vel_centered.transpose(-1, -2))  # (B, 2, 3, 16, 16)
    coupling_diff = coupling[:, :, 1:] - coupling[:, :, :-1]    # (B, 2, 2, 16, 16)
    # Pairwise relative motion energy ||v_i - v_j||^2 = ||v_i||^2 + ||v_j||^2 - 2 <v_i, v_j>
    v_sq = torch.diagonal(coupling, dim1=-2, dim2=-1)           # (B, 2, 3, 16)
    rel_motion_sq = (v_sq.unsqueeze(-1) + v_sq.unsqueeze(-2) - 2.0 * coupling).clamp_min(0.0)
    rel_motion_diff = rel_motion_sq[:, :, 1:] - rel_motion_sq[:, :, :-1]  # (B, 2, 2, 16, 16)

    out: Dict[str, torch.Tensor] = {
        "ssm_diff_step": ssm_diff_step,
        "ssm_diff_net": ssm_diff_net,
        "cross_flow": cross_flow,
        "cross_flow_diff": cross_flow_diff,
        "self_change": self_change,
        "vel_centered": vel_centered,
        "coupling": coupling,
        "coupling_diff": coupling_diff,
        "rel_motion_sq": rel_motion_sq,
        "rel_motion_diff": rel_motion_diff,
    }

    if frame0 is not None:
        assert frame0.ndim == 4 and frame0.shape[1:3] == (2, 16), f"Bad frame0 shape {frame0.shape}"
        x0 = _prep_spatial_feats(frame0, center_view=center_view).unsqueeze(2)  # (B, 2, 1, 16, 768)
        A_0 = torch.matmul(x0, x0.transpose(-1, -2))                            # (B, 2, 1, 16, 16)
        ssm_diff_ref = A_fut - A_0                                              # (B, 2, 4, 16, 16)
        M_ref = torch.matmul(x0.expand_as(xf), xf.transpose(-1, -2))            # (B, 2, 4, 16, 16)
        cross_ref_asym = M_ref - M_ref.transpose(-1, -2)                        # (B, 2, 4, 16, 16)
        cross_ref_self = (1.0 - torch.diagonal(M_ref, dim1=-2, dim2=-1)).clamp_min(0.0)
        # Also anchored velocity from t0 to future frames (mean-subtracted)
        dv_ref = xf - x0
        dv_ref_c = dv_ref - dv_ref.mean(dim=-2, keepdim=True)
        coupling_ref = torch.matmul(dv_ref_c, dv_ref_c.transpose(-1, -2))        # (B, 2, 4, 16, 16)
        coupling_ref_diff = coupling_ref[:, :, 1:] - coupling_ref[:, :, :-1]     # (B, 2, 3, 16, 16)
        dv_sq = torch.diagonal(coupling_ref, dim1=-2, dim2=-1)                   # (B, 2, 4, 16)
        rel_disp_ref = (dv_sq.unsqueeze(-1) + dv_sq.unsqueeze(-2) - 2.0 * coupling_ref).clamp_min(0.0)
        rel_disp_ref_diff = rel_disp_ref[:, :, 1:] - rel_disp_ref[:, :, :-1]     # (B, 2, 3, 16, 16)
        out["ssm_diff_ref"] = ssm_diff_ref
        out["cross_ref_asym"] = cross_ref_asym
        out["cross_ref_self"] = cross_ref_self
        out["dv_ref_centered"] = dv_ref_c
        out["coupling_ref"] = coupling_ref
        out["coupling_ref_diff"] = coupling_ref_diff
        out["rel_disp_ref"] = rel_disp_ref
        out["rel_disp_ref_diff"] = rel_disp_ref_diff

    if local_sigma is not None:
        w = _spatial_locality_weight(local_sigma, dev).view(1, 1, 1, 16, 16)
        for k in (
            "ssm_diff_step",
            "ssm_diff_net",
            "ssm_diff_ref",
            "cross_flow",
            "cross_flow_diff",
            "cross_ref_asym",
            "coupling",
            "coupling_diff",
            "rel_motion_sq",
            "rel_motion_diff",
            "coupling_ref",
            "coupling_ref_diff",
            "rel_disp_ref",
            "rel_disp_ref_diff",
        ):
            if k in out:
                out[k] = out[k] * w

    return out


def _build_rel_offset_gather_table(radius: int = 2) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute `(16, K_rel)` neighbor index, valid mask, and Gaussian distance weight for a 4x4 grid.

    Excludes self `(dr=0, dc=0)` since diagonal of SSM diff & antisymmetric flow is identically 0.
    For `radius=2` (`5x5 - 1 = 24` offsets) or `radius=1` (`3x3 - 1 = 8` offsets).
    """
    offsets = [(dr, dc) for dr in range(-radius, radius + 1) for dc in range(-radius, radius + 1) if not (dr == 0 and dc == 0)]
    K_rel = len(offsets)
    nbr_idx = torch.zeros((16, K_rel), dtype=torch.long)
    valid = torch.zeros((16, K_rel), dtype=torch.float32)
    dist_sq = torch.zeros((16, K_rel), dtype=torch.float32)
    for p in range(16):
        r, c = p // 4, p % 4
        for oi, (dr, dc) in enumerate(offsets):
            nr, nc = r + dr, c + dc
            dist_sq[p, oi] = float(dr * dr + dc * dc)
            if 0 <= nr < 4 and 0 <= nc < 4:
                nbr_idx[p, oi] = nr * 4 + nc
                valid[p, oi] = 1.0
    return nbr_idx, valid, dist_sq


_REL1_IDX, _REL1_VAL, _REL1_D2 = _build_rel_offset_gather_table(radius=1)
_REL2_IDX, _REL2_VAL, _REL2_D2 = _build_rel_offset_gather_table(radius=2)


def extract_per_cell_interaction_targets(
    clip_fut: torch.Tensor,
    frame0: torch.Tensor,
    *,
    mode: str = "rel5x5_ssm_flow_coup",
    sigma: float = 1.5,
) -> torch.Tensor:
    """Compute stop-gradient per-cell local interaction targets `(B, 32, D_cell)` for all 32 spatial cells.

    Strictly pure video from frozen DINOv2 4x4 patches: uses ONLY `frame0 = clip_curr[:, 0]`
    and `clip_fut` (ZERO access to `clip_curr[:, 1:]`, ZERO labels, ZERO task-specific rules).

    Modes:
      - `abs_ssm_ref`         : `(B, 32, 112)`  Gaussian-weighted row p of `dA_ref(4x16) + dA_step(3x16)`
      - `rel5x5_ssm_ref`      : `(B, 32, 168)`  Translation-equivariant 5x5 relative offsets `(24)` of `dA_ref(4) + dA_step(3)`
      - `rel3x3_ssm_ref`      : `(B, 32, 56)`   Translation-equivariant 3x3 relative offsets `(8)` of `dA_ref(4) + dA_step(3)`
      - `rel5x5_ssm_flow`     : `(B, 32, 336)`  `dA_ref(4) + dA_step(3) + F_ref(4) + F_step(3)` over 24 rel offsets
      - `rel5x5_ssm_coup`     : `(B, 32, 336)`  `dA_ref(4) + dA_step(3) + C_ref(4) + dC_ref(3)` over 24 rel offsets
      - `rel5x5_ssm_flow_coup`: `(B, 32, 432)`  `dA_ref(4) + dA_step(3) + F_ref(4) + C_ref(4) + dC_ref(3)` over 24 rel offsets
      - `abs_ssm_flow_coup`   : `(B, 32, 288)`  Same 18 time channels in absolute Gaussian-weighted row p `(16)`
    """
    with torch.no_grad():
        dev = clip_fut.device
        # Note: pass local_sigma=None here and apply clean spatial weight in extraction
        comp = compute_interaction_components(clip_fut, frame0, center_view=True, local_sigma=None)

        def _gather_cells(mat_list: list[torch.Tensor], rel_radius: Optional[int]) -> torch.Tensor:
            # Each mat has shape (B, 2, T_i, 16, 16) -> cat along T -> (B, 2, T_tot, 16, 16)
            M = torch.cat(mat_list, dim=2)
            B, C, T, P, _ = M.shape
            if rel_radius is None:
                w = _spatial_locality_weight(sigma, dev).view(1, 1, 1, 16, 16)
                Mw = M * w  # (B, 2, T, 16, 16)
                # (B, 2, 16, T, 16) -> (B, 32, T*16)
                return Mw.permute(0, 1, 3, 2, 4).reshape(B, C * P, T * P)
            else:
                if rel_radius == 1:
                    idx, val, d2 = _REL1_IDX.to(dev), _REL1_VAL.to(dev), _REL1_D2.to(dev)
                else:
                    idx, val, d2 = _REL2_IDX.to(dev), _REL2_VAL.to(dev), _REL2_D2.to(dev)
                w = val * torch.exp(-d2 / (2.0 * float(sigma) ** 2))  # (16, K_rel)
                K_rel = idx.shape[1]
                # Gather M[:, :, :, p, idx[p, k]] -> (B, 2, T, 16, K_rel)
                idx_exp = idx.view(1, 1, 1, 16, K_rel).expand(B, C, T, 16, K_rel)
                G = torch.gather(M, dim=-1, index=idx_exp) * w.view(1, 1, 1, 16, K_rel)
                return G.permute(0, 1, 3, 2, 4).reshape(B, C * P, T * K_rel)

        # Balance block scales lightly by fixed physical constants (no cross-sample stats!):
        # dA_ref ~ 0.15, dA_step ~ 0.08, F_ref ~ 0.20, C_ref = ||dv||^2 ~ 0.20
        dA_ref = comp["ssm_diff_ref"]
        dA_step = comp["ssm_diff_step"]
        F_ref = comp["cross_ref_asym"]
        F_step = comp["cross_flow"]
        C_ref = comp["coupling_ref"]
        dC_ref = comp["coupling_ref_diff"]

        if mode == "abs_ssm_ref":
            return _gather_cells([dA_ref, dA_step], rel_radius=None)
        if mode == "rel5x5_ssm_ref":
            return _gather_cells([dA_ref, dA_step], rel_radius=2)
        if mode == "rel3x3_ssm_ref":
            return _gather_cells([dA_ref, dA_step], rel_radius=1)
        if mode == "rel5x5_ssm_flow":
            return _gather_cells([dA_ref, dA_step, 0.5 * F_ref, 0.5 * F_step], rel_radius=2)
        if mode == "rel5x5_ssm_coup":
            return _gather_cells([dA_ref, dA_step, C_ref, dC_ref], rel_radius=2)
        if mode == "rel5x5_ssm_flow_coup":
            return _gather_cells([dA_ref, dA_step, 0.5 * F_ref, C_ref, dC_ref], rel_radius=2)
        if mode == "abs_ssm_flow_coup":
            return _gather_cells([dA_ref, dA_step, 0.5 * F_ref, C_ref, dC_ref], rel_radius=None)
        raise ValueError(f"Unknown per-cell interaction mode: {mode!r}")


def extract_descriptor_vector(
    clip_fut: torch.Tensor,
    frame0: Optional[torch.Tensor],
    name: str,
    *,
    cam_slice: Optional[int] = None,
) -> torch.Tensor:
    """Extract a named flat interaction descriptor `(B, D_int)` for Phase 0 systematic comparison.

    Every matrix is extracted via its non-redundant upper triangle (or diagonal) so cosine/L2
    metrics are unbiased by double-counting symmetric entries or trivial zero diagonals.
    """
    center_view = not name.endswith("_uncentered")
    base = name[:-len("_uncentered")] if not center_view else name
    local_sigma = 1.5 if base.endswith("_local") else None
    if local_sigma is not None:
        base = base[:-len("_local")]

    need_f0 = base in (
        "ssm_diff_ref",
        "ssm_diff_ref_only",
        "cross_flow_ref",
        "int_ref_full",
        "raw_dino_ref_diff",
        "ssm_flow_ref",
    )
    comp = compute_interaction_components(
        clip_fut,
        frame0 if need_f0 else None,
        center_view=center_view,
        local_sigma=local_sigma,
    )

    def _sel_cam(t: torch.Tensor) -> torch.Tensor:
        if cam_slice is None:
            return t
        return t[:, cam_slice : cam_slice + 1]

    def _flat_tri(t: torch.Tensor) -> torch.Tensor:
        return _upper_tri(_sel_cam(t)).flatten(1)

    def _flat_all(t: torch.Tensor) -> torch.Tensor:
        return _sel_cam(t).flatten(1)

    def _norm_block(t: torch.Tensor) -> torch.Tensor:
        # Per-block RMS normalization across feature dims (scale-balanced, sample-preserving)
        return t / t.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-4)

    if base == "ssm_diff_fut":
        # Priority #1: simple spatio-temporal self-similarity matrix diff within clip_fut
        return torch.cat([_flat_tri(comp["ssm_diff_step"]), _flat_tri(comp["ssm_diff_net"])], dim=-1)

    if base == "ssm_diff_fut_step":
        return _flat_tri(comp["ssm_diff_step"])

    if base == "ssm_diff_ref_only":
        return _flat_tri(comp["ssm_diff_ref"])

    if base == "ssm_diff_ref":
        # Macro t0->fut affinity change + fine consecutive step affinity changes within clip_fut
        b_ref = _flat_tri(comp["ssm_diff_ref"])
        b_step = _flat_tri(comp["ssm_diff_step"])
        return torch.cat([b_ref, b_step], dim=-1)

    if base == "cross_flow_fut":
        return torch.cat(
            [
                _flat_tri(comp["cross_flow"]),
                _flat_tri(comp["cross_flow_diff"]),
                _flat_all(comp["self_change"]),
            ],
            dim=-1,
        )

    if base == "cross_flow_ref":
        return torch.cat(
            [
                _flat_tri(comp["cross_ref_asym"]),
                _flat_all(comp["cross_ref_self"]),
                _flat_tri(comp["cross_flow"]),
                _flat_tri(comp["cross_flow_diff"]),
            ],
            dim=-1,
        )

    if base == "motion_coupling_fut":
        # Motion coupling (off-diag + diag) + coupling change + relative motion change
        return torch.cat(
            [
                _flat_tri(comp["coupling"]),
                _flat_tri(comp["coupling_diff"]),
                _flat_tri(comp["rel_motion_sq"]),
                _flat_tri(comp["rel_motion_diff"]),
            ],
            dim=-1,
        )

    if base == "int_fut_full":
        # Combined pure-clip_fut interaction: SSM diff + antisymmetric flow + motion coupling
        # Scale-matched via fixed empirical RMS scaling per block (no cross-sample stats)
        p_ssm = _flat_tri(comp["ssm_diff_step"])
        p_net = _flat_tri(comp["ssm_diff_net"])
        p_flow = _flat_tri(comp["cross_flow"])
        p_dflow = _flat_tri(comp["cross_flow_diff"])
        p_coup = _flat_tri(comp["coupling"])
        p_dcoup = _flat_tri(comp["coupling_diff"])
        p_rel = _flat_tri(comp["rel_motion_diff"])
        return torch.cat(
            [
                p_ssm,
                p_net,
                p_flow,
                p_dflow,
                p_coup,
                p_dcoup,
                p_rel,
            ],
            dim=-1,
        )

    if base == "ssm_flow_ref":
        # Clean compact combination: t0->fut SSM diff + step SSM diff + cross-time flow
        return torch.cat(
            [
                _flat_tri(comp["ssm_diff_ref"]),
                _flat_tri(comp["ssm_diff_step"]),
                _flat_tri(comp["cross_ref_asym"]),
                _flat_tri(comp["cross_flow"]),
            ],
            dim=-1,
        )

    if base == "int_ref_full":
        # Full t0->fut + internal clip_fut interaction: SSM diff + flow + motion coupling
        return torch.cat(
            [
                _flat_tri(comp["ssm_diff_ref"]),
                _flat_tri(comp["ssm_diff_step"]),
                _flat_tri(comp["cross_ref_asym"]),
                _flat_tri(comp["cross_flow"]),
                _flat_tri(comp["cross_flow_diff"]),
                _flat_tri(comp["coupling"]),
                _flat_tri(comp["coupling_diff"]),
                _flat_tri(comp["rel_motion_diff"]),
            ],
            dim=-1,
        )

    if base == "raw_dino_fut_vel":
        # Motion-only baseline: mean-subtracted per-cell feature velocities (no pairwise structure)
        return _flat_all(comp["vel_centered"])

    if base == "raw_dino_ref_diff":
        # Anchored per-cell feature diff baseline (no pairwise affinity structure)
        return _flat_all(comp["dv_ref_centered"])

    raise ValueError(f"Unknown interaction descriptor: {name!r}")
