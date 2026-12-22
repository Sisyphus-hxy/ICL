"""D10 Pure-Visual Multi-Scale Self-Supervised Descriptors & Current-Block Foreground Aggregation.

Strictly zero labels, zero actions, zero external teachers, zero test/future leakage in
selection/pooling signals:
  - `compute_curr_fg_weights(clip_curr)`:
      Current-block motion saliency weights strictly from `clip_curr` `(B, 4, 2, 16, 768)`.
      Never touches `clip_fut`.
  - `pool_zop_views(z_op, clip_curr)`:
      Extracts the 4 view-aligned 384D representations from `(B, 32, 384)` `z_op`:
        * `fg_pool`     : foreground-weighted pooling over all 32 cells
        * `cam0`        : foreground-weighted pooling over `cam0` (agentview) cells `0..15`
        * `cam1`        : foreground-weighted pooling over `cam1` (wrist) cells `16..31`
        * `cam1_center` : mean pooling over `cam1` 2x2 center contact cells `[21, 22, 25, 26]`
  - `extract_multiscale_visual_targets(clip_curr, clip_fut=None)`:
      Extracts 3 pure frozen-DINO visual change descriptors `phi_m` (stop-grad):
        * `coarse` (`D=56`) : motion energy, temporal envelope, wrist convergence/divergence,
                              and global activity centroid / spread dynamics (strictly `clip_curr`).
        * `mid`    (`D=88`) : D4.4 `diff_soft_corr` directional soft flow (`du`, early/late,
                              2x2 quadrant flow) + foreground-pooled 20D relative motion geometry
                              across `cam0`, `cam1`, `cam1_center` (strictly `clip_curr`).
        * `fine`   (`D=192`): D7/D9 `rel3x3_ssm_ref` & 4-subframe current-block contact changes
                              (`dA_ref`, `dA_step`, center self-change & flow/coupling in `cam1_center`,
                              `cam1` foreground, and `cam0` foreground). Uses `[f1, f2, f3, f4=fut0]`
                              when `clip_fut` is provided (exact D9 `curr4f` 16-frame block boundary),
                              or `[f1, f2, f3, f3]` strictly within `clip_curr` when `clip_fut=None`.
  - `extract_curr_context_descriptor(clip_curr)`:
      Strictly frame-0 static visual context descriptor for unlabeled relation neighbor selection.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from exp_d.d2 import NUM_CAMERAS, NUM_PATCHES_4X4, NUM_SPATIAL_TOKENS
from exp_d.d4_4.rel_geom import (
    _grid_coords_4x4,
    extract_local_relative_geom_targets,
)
from exp_d.d7.interaction_signals import (
    _REL1_D2,
    _REL1_IDX,
    _REL1_VAL,
    _prep_spatial_feats,
)

CENTER_4X4_LIST = [5, 6, 9, 10]
CAM1_CENTER_LIST = [21, 22, 25, 26]
PERIPH_4X4_LIST = [i for i in range(16) if i not in CENTER_4X4_LIST]
QUADRANTS_4X4 = [
    [0, 1, 4, 5],
    [2, 3, 6, 7],
    [8, 9, 12, 13],
    [10, 11, 14, 15],
]

COARSE_DIM = 56
MID_DIM = 88
FINE_SSM_DIM = 192
FINE_C1DYN_DIM = 768
FINE_DIM = FINE_SSM_DIM + FINE_C1DYN_DIM  # 960
SCALE_DIMS: Dict[str, int] = {
    "coarse": COARSE_DIM,
    "mid": MID_DIM,
    "fine": FINE_DIM,
}


@torch.no_grad()
def compute_curr_fg_weights(
    clip_curr: torch.Tensor,
    *,
    power: float = 2.0,
    floor: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute strictly current-block foreground saliency weights from `clip_curr (B, 4, 2, 16, 768)`.

    Uses L2-normalized per-patch cumulative (`x_t - x_0`) + adjacent (`x_{t+1} - x_t`) DINO motion
    energy strictly inside `clip_curr` (ZERO access to `clip_fut`).

    Returns:
        w_all : `(B, 32)` L1-normalized weights across all 32 cells (sum = 1)
        w_cam0: `(B, 16)` L1-normalized weights across `cam0` cells (sum = 1)
        w_cam1: `(B, 16)` L1-normalized weights across `cam1` cells (sum = 1)
    """
    x = F.normalize(clip_curr.detach().float(), dim=-1, eps=1e-6)  # (B, 4, 2, 16, 768)
    step_e = (x[:, 1:] - x[:, :-1]).norm(dim=-1).mean(dim=1)     # (B, 2, 16)
    ref_e = (x[:, 1:] - x[:, :1]).norm(dim=-1).mean(dim=1)       # (B, 2, 16)
    e = (0.5 * step_e + 0.5 * ref_e).reshape(x.shape[0], NUM_SPATIAL_TOKENS)  # (B, 32)

    e_norm = e / e.max(dim=-1, keepdim=True).values.clamp_min(1e-5)
    raw = e_norm.clamp_min(0.0).pow(float(power)) + float(floor)
    w_all = raw / raw.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    raw_c0 = raw[:, :NUM_PATCHES_4X4]
    raw_c1 = raw[:, NUM_PATCHES_4X4:]
    w_cam0 = raw_c0 / raw_c0.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    w_cam1 = raw_c1 / raw_c1.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return w_all, w_cam0, w_cam1


def pool_zop_views(
    z_op: torch.Tensor,
    clip_curr: torch.Tensor,
    *,
    w_all: Optional[torch.Tensor] = None,
    w_cam0: Optional[torch.Tensor] = None,
    w_cam1: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Pool `(B, 32, D)` `z_op` into the 4 view-aligned 384D representations (differentiable in `z_op`).

    Weights `w_all, w_cam0, w_cam1` are strictly stop-gradient current-block visual saliency weights.
    """
    if w_all is None or w_cam0 is None or w_cam1 is None:
        w_all, w_cam0, w_cam1 = compute_curr_fg_weights(clip_curr)
    zf = z_op.float()
    w_all = w_all.to(device=zf.device, dtype=zf.dtype)
    w_cam0 = w_cam0.to(device=zf.device, dtype=zf.dtype)
    w_cam1 = w_cam1.to(device=zf.device, dtype=zf.dtype)

    fg_pool = (zf * w_all.unsqueeze(-1)).sum(dim=1)
    cam0 = (zf[:, :NUM_PATCHES_4X4] * w_cam0.unsqueeze(-1)).sum(dim=1)
    cam1 = (zf[:, NUM_PATCHES_4X4:] * w_cam1.unsqueeze(-1)).sum(dim=1)
    cam1_center = zf[:, CAM1_CENTER_LIST].mean(dim=1)
    return {
        "fg_pool": fg_pool,
        "cam0": cam0,
        "cam1": cam1,
        "cam1_center": cam1_center,
    }


@torch.no_grad()
def extract_curr_context_descriptor(clip_curr: torch.Tensor) -> torch.Tensor:
    """Strictly frame-0 visual context descriptor `(B, 1536)` for unlabeled relation neighbor selection.

    Uses ONLY `clip_curr[:, 0]` (ZERO access to `clip_curr[:, 1:]` or `clip_fut`).
    Concatenates L2-normalized `cam0` mean & `cam1` mean frame-0 DINO descriptors.
    """
    f0 = clip_curr[:, 0].detach().float()  # (B, 2, 16, 768)
    c0 = F.normalize(f0[:, 0].mean(dim=1), dim=-1, eps=1e-6)
    c1 = F.normalize(f0[:, 1].mean(dim=1), dim=-1, eps=1e-6)
    # Also emphasize cam1 center static appearance (container/surface context)
    c1_ctr = F.normalize(f0[:, 1, CENTER_4X4_LIST].mean(dim=1), dim=-1, eps=1e-6)
    return F.normalize(torch.cat([c0, 0.75 * c1, 0.75 * c1_ctr], dim=-1), dim=-1, eps=1e-6)


@torch.no_grad()
def extract_multiscale_visual_targets(
    clip_curr: torch.Tensor,
    clip_fut: Optional[torch.Tensor] = None,
    *,
    sigma_ssm: float = 1.5,
    cell_mean: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Extract pure frozen-DINO multi-scale visual change descriptors `(coarse, mid, fine)`.

    Args:
        clip_curr: `(B, 4, 2, 16, 768)` current 16-frame chunk `[f0, f1, f2, f3]`.
        clip_fut : optional `(B, 4, 2, 16, 768)` next chunk; ONLY `clip_fut[:, 0]` (frame `t+16`,
                   exact end boundary of the 16-frame block) is used in `fine` 4-subframe
                   `rel3x3_ssm_ref` (`curr4f`). If `None`, `fine` runs strictly on `clip_curr`.
    Returns:
        dict with keys `"coarse" (B, 56)`, `"mid" (B, 88)`, `"fine" (B, 192)`,
        plus `"w_all" (B, 32)`, `"w_cam0" (B, 16)`, `"w_cam1" (B, 16)`.
    """
    cc = clip_curr.detach().float()
    B, L, C, P, D = cc.shape
    assert L == 4 and C == 2 and P == 16, f"Unexpected clip_curr shape {cc.shape}"
    dev = cc.device
    coords = _grid_coords_4x4(dev, torch.float32)  # (16, 2)

    w_all, w_cam0, w_cam1 = compute_curr_fg_weights(cc)
    w_cam = torch.stack([w_cam0, w_cam1], dim=1)  # (B, 2, 16)

    # ------------------------------------------------------------------
    # 1. MID: D4.4 diff_soft_corr local motion & relative geometry (strictly clip_curr)
    # ------------------------------------------------------------------
    rel_out = extract_local_relative_geom_targets(
        cc, method="diff_soft_corr", temp=0.08, radius_penalty=0.25, cell_mean=cell_mean
    )
    rel_tgt = rel_out["targets"]         # (B, 2, 16, 20)
    fl = rel_out["flow"]
    du = fl["du"]                        # (B, 2, 16, 2)
    du_e = fl["du_early"]                # (B, 2, 16, 2)
    du_l = fl["du_late"]                 # (B, 2, 16, 2)
    act = fl["act"]                      # (B, 2, 16)

    # Foreground-weighted 2D directional flows per camera: du, du_early, du_late -> 2 * 6 = 12D
    du_fg = (du * w_cam.unsqueeze(-1)).sum(dim=2).reshape(B, 4)          # (B, 4)
    due_fg = (du_e * w_cam.unsqueeze(-1)).sum(dim=2).reshape(B, 4)       # (B, 4)
    dul_fg = (du_l * w_cam.unsqueeze(-1)).sum(dim=2).reshape(B, 4)       # (B, 4)
    # 2x2 quadrant-pooled 2D flow per camera -> 2 * 4 * 2 = 16D (preserves spatial flow layout)
    quad_flows = []
    for q_idx in QUADRANTS_4X4:
        wq = w_cam[:, :, q_idx]
        wq = wq / wq.sum(dim=-1, keepdim=True).clamp_min(1e-5)
        qf = (du[:, :, q_idx] * wq.unsqueeze(-1)).sum(dim=2)  # (B, 2, 2)
        quad_flows.append(qf.reshape(B, 4))
    du_quad = torch.cat(quad_flows, dim=-1)  # (B, 16)

    # Foreground-pooled 20D D4.4 relative geometry in cam0, cam1, and cam1_center -> 60D
    rel_c0 = (rel_tgt[:, 0] * w_cam0.unsqueeze(-1)).sum(dim=1)           # (B, 20)
    rel_c1 = (rel_tgt[:, 1] * w_cam1.unsqueeze(-1)).sum(dim=1)           # (B, 20)
    rel_c1_ctr = rel_tgt[:, 1, CENTER_4X4_LIST].mean(dim=1)              # (B, 20)

    phi_mid = torch.cat([du_fg, due_fg, dul_fg, du_quad, rel_c0, rel_c1, rel_c1_ctr], dim=-1)
    assert phi_mid.shape == (B, MID_DIM), f"phi_mid shape {phi_mid.shape}"

    # ------------------------------------------------------------------
    # 2. COARSE: motion energy, temporal envelope, wrist convergence/divergence, global dynamics
    # ------------------------------------------------------------------
    x_raw = F.normalize(cc, dim=-1, eps=1e-6)                            # (B, 4, 2, 16, 768)
    step_d = (x_raw[:, 1:] - x_raw[:, :-1]).norm(dim=-1)                 # (B, 3, 2, 16)
    net_d = (x_raw[:, 3] - x_raw[:, 0]).norm(dim=-1).unsqueeze(1)        # (B, 1, 2, 16)
    e_all = torch.cat([step_d, net_d], dim=1)                            # (B, 4, 2, 16)
    # Per-cam (mean, max, std) over 16 patches for 3 steps + net -> 4 * 2 * 3 = 24D
    e_mean = e_all.mean(dim=-1).reshape(B, 8)
    e_max = e_all.max(dim=-1).values.reshape(B, 8)
    e_std = e_all.std(dim=-1, unbiased=False).reshape(B, 8)

    # Temporal energy slope & early/mid/late ratios per camera -> 2 + 4 = 6D
    s_cam = step_d.mean(dim=-1)                                          # (B, 3, 2)
    s_sum = s_cam.sum(dim=1).clamp_min(1e-4)                             # (B, 2)
    e_slope = (s_cam[:, 2] - s_cam[:, 0]) / (s_cam[:, 2] + s_cam[:, 0] + 1e-3)  # (B, 2)
    e_frac_early = s_cam[:, 0] / s_sum                                   # (B, 2)
    e_frac_late = s_cam[:, 2] / s_sum                                    # (B, 2)

    # Wrist (cam1) convergence / divergence via view-centered spatial affinity & radial flow -> 4 + 8 + 6 = 18D
    x_c1 = _prep_spatial_feats(cc[:, :, 1], center_view=True)            # (B, 4, 16, 768)
    A_c1 = torch.matmul(x_c1, x_c1.transpose(-1, -2))                    # (B, 4, 16, 16)
    off_m = (1.0 - torch.eye(16, device=dev)).view(1, 1, 16, 16)
    A_c1_step = ((A_c1[:, 1:] - A_c1[:, :-1]) * off_m).sum(dim=(-2, -1)) / (16.0 * 15.0)  # (B, 3)
    A_c1_net = (((A_c1[:, 3] - A_c1[:, 0]) * off_m.squeeze(1)).sum(dim=(-2, -1)) / (16.0 * 15.0)).unsqueeze(-1)  # (B, 1)

    # Center vs periphery self-change in cam1 across 3 steps + net -> 8D
    c1_ref_d = (x_raw[:, 1:, 1] - x_raw[:, :1, 1]).norm(dim=-1)          # (B, 3, 16)
    c1_ctr_e = c1_ref_d[:, :, CENTER_4X4_LIST].mean(dim=-1)              # (B, 3)
    c1_per_e = c1_ref_d[:, :, PERIPH_4X4_LIST].mean(dim=-1)              # (B, 3)
    c1_ctr_per_diff = (c1_ctr_e[:, -1] - c1_per_e[:, -1]).unsqueeze(-1)  # (B, 1)
    c1_ctr_per_ratio = (c1_ctr_e.mean(dim=-1) / (c1_per_e.mean(dim=-1) + 1e-3)).unsqueeze(-1)  # (B, 1)

    # Radial expansion/convergence & speed summary from D4.4 -> 6D
    rad_dd = rel_tgt[:, :, :, 19]                                        # (B, 2, 16)
    spd = rel_tgt[:, :, :, 0]                                            # (B, 2, 16)
    c0_rad = rad_dd[:, 0].mean(dim=-1, keepdim=True)
    c1_rad_all = rad_dd[:, 1].mean(dim=-1, keepdim=True)
    c1_rad_ctr = rad_dd[:, 1, CENTER_4X4_LIST].mean(dim=-1, keepdim=True)
    c1_rad_per = rad_dd[:, 1, PERIPH_4X4_LIST].mean(dim=-1, keepdim=True)
    spd_cam = spd.mean(dim=-1)                                           # (B, 2)

    # Global active centroid shift & spatial spread change per camera -> 2 * 4 = 8D
    we = F.softmax(step_d[:, 0] / 0.15, dim=-1)                          # (B, 2, 16)
    wl = F.softmax(step_d[:, 2] / 0.15, dim=-1)                          # (B, 2, 16)
    ce = torch.einsum("bcs,sd->bcd", we, coords)                         # (B, 2, 2)
    cl = torch.einsum("bcs,sd->bcd", wl, coords)                         # (B, 2, 2)
    c_shift = (cl - ce).reshape(B, 4)                                    # (B, 4)
    # Spread (RMS distance from active centroid) at early vs late -> 4D
    sp_e = torch.einsum("bcs,bcs->bc", we, (coords.view(1, 1, 16, 2) - ce.unsqueeze(2)).square().sum(dim=-1)).sqrt()
    sp_l = torch.einsum("bcs,bcs->bc", wl, (coords.view(1, 1, 16, 2) - cl.unsqueeze(2)).square().sum(dim=-1)).sqrt()
    sp_diff = sp_l - sp_e                                                # (B, 2)
    sp_mean = 0.5 * (sp_e + sp_l)                                        # (B, 2)

    phi_coarse = torch.cat(
        [
            e_mean, e_max, e_std,                                        # 24
            e_slope, e_frac_early, e_frac_late,                          # 6
            A_c1_step, A_c1_net,                                         # 4
            c1_ctr_e, c1_per_e, c1_ctr_per_diff, c1_ctr_per_ratio,       # 8
            c0_rad, c1_rad_all, c1_rad_ctr, c1_rad_per, spd_cam,         # 6
            c_shift, sp_diff, sp_mean,                                   # 8
        ],
        dim=-1,
    )
    assert phi_coarse.shape == (B, COARSE_DIM), f"phi_coarse shape {phi_coarse.shape}"

    # ------------------------------------------------------------------
    # 3. FINE: D7/D9 rel3x3_ssm_ref & 4-subframe current-block contact changes
    # ------------------------------------------------------------------
    if clip_fut is not None:
        seq4 = torch.cat([cc[:, 1:4], clip_fut[:, :1].detach().float()], dim=1)  # (B, 4, 2, 16, 768)
    else:
        seq4 = torch.cat([cc[:, 1:4], cc[:, 3:4]], dim=1)                        # strictly clip_curr

    x0_c = _prep_spatial_feats(cc[:, 0], center_view=True)                       # (B, 2, 16, 768)
    xs_c = _prep_spatial_feats(seq4.permute(0, 2, 1, 3, 4), center_view=True)    # (B, 2, 4, 16, 768)
    A_s = torch.matmul(xs_c, xs_c.transpose(-1, -2))                             # (B, 2, 4, 16, 16)
    A_0 = torch.matmul(x0_c, x0_c.transpose(-1, -2)).unsqueeze(2)                # (B, 2, 1, 16, 16)
    dA_mat = A_s - A_0                                                           # (B, 2, 4, 16, 16)

    idx = _REL1_IDX.to(dev)                                                      # (16, 8)
    val = _REL1_VAL.to(dev)
    d2 = _REL1_D2.to(dev)
    w_rel = val * torch.exp(-d2 / (2.0 * float(sigma_ssm) ** 2))                 # (16, 8)
    idx_exp = idx.view(1, 1, 1, 16, 8).expand(B, 2, 4, 16, 8)
    dA_ref = torch.gather(dA_mat, dim=-1, index=idx_exp) * w_rel.view(1, 1, 1, 16, 8)  # (B, 2, 4, 16, 8)
    dA_step = dA_ref - torch.cat([torch.zeros_like(dA_ref[:, :, :1]), dA_ref[:, :, :-1]], dim=2)

    # (a) cam1_center 4-subframe rel3x3_ssm_ref: dA_ref (32D) + dA_step (32D) = 64D
    f_c1_ctr_ref = dA_ref[:, 1, :, CENTER_4X4_LIST, :].mean(dim=2).reshape(B, 32)
    f_c1_ctr_stp = dA_step[:, 1, :, CENTER_4X4_LIST, :].mean(dim=2).reshape(B, 32)

    # (b) cam1 foreground-weighted 4-subframe rel3x3_ssm_ref: dA_ref (32D) + dA_step (32D) = 64D
    w1_e = w_cam1.view(B, 1, 16, 1)
    f_c1_fg_ref = (dA_ref[:, 1] * w1_e).sum(dim=2).reshape(B, 32)
    f_c1_fg_stp = (dA_step[:, 1] * w1_e).sum(dim=2).reshape(B, 32)

    # (c) cam0 foreground-weighted 4-subframe rel3x3_ssm_ref: dA_ref (32D)
    w0_e = w_cam0.view(B, 1, 16, 1)
    f_c0_fg_ref = (dA_ref[:, 0] * w0_e).sum(dim=2).reshape(B, 32)

    # (d) cam1_center 4-subframe fine contact self-change & cross-time flow / coupling = 32D
    x0_u = F.normalize(cc[:, 0, 1], dim=-1, eps=1e-6)                            # (B, 16, 768)
    xs_u = F.normalize(seq4[:, :, 1], dim=-1, eps=1e-6)                          # (B, 4, 16, 768)
    prev_u = torch.cat([x0_u.unsqueeze(1), xs_u[:, :-1]], dim=1)                 # (B, 4, 16, 768)
    # 4 center cells x 4 subframes ref self-change (16D) + step self-change (16D) = 32D
    ctr_self_ref = (1.0 - (xs_u[:, :, CENTER_4X4_LIST] * x0_u[:, None, CENTER_4X4_LIST]).sum(dim=-1)).clamp_min(0.0).reshape(B, 16)
    ctr_self_stp = (1.0 - (xs_u[:, :, CENTER_4X4_LIST] * prev_u[:, :, CENTER_4X4_LIST]).sum(dim=-1)).clamp_min(0.0).reshape(B, 16)

    phi_fine_ssm = torch.cat(
        [f_c1_ctr_ref, f_c1_ctr_stp, f_c1_fg_ref, f_c1_fg_stp, f_c0_fg_ref, ctr_self_ref, ctr_self_stp],
        dim=-1,
    )
    assert phi_fine_ssm.shape == (B, FINE_SSM_DIM), f"phi_fine_ssm shape {phi_fine_ssm.shape}"

    # (e) cam1_center net 4-subframe contact DINO change (x_end - x_0), purely temporal delta (zero static bg!)
    # Scale-balanced to match rel3x3_ssm_ref magnitude (empirically rms(ssm)~0.055, rms(c1_dyn)~0.025 -> x2.0)
    c1_ctr_dyn = (xs_u[:, -1, CENTER_4X4_LIST] - x0_u[:, CENTER_4X4_LIST]).mean(dim=1)  # (B, 768)
    phi_fine = torch.cat([phi_fine_ssm, 2.0 * c1_ctr_dyn], dim=-1)
    assert phi_fine.shape == (B, FINE_DIM), f"phi_fine shape {phi_fine.shape}"

    return {
        "coarse": phi_coarse.detach(),
        "mid": phi_mid.detach(),
        "fine": phi_fine.detach(),
        "fine_ssm": phi_fine_ssm.detach(),
        "w_all": w_all.detach(),
        "w_cam0": w_cam0.detach(),
        "w_cam1": w_cam1.detach(),
    }
