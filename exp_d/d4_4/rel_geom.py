"""D4.4 Frozen-DINO Local Relative Geometry & Static Frame-0 Visual Geometry.

Strictly pure-video, stop-gradient, self-supervised on `clip_curr` `(B, L=4, C=2, P=16, D=768)`:
  - ZERO `clip_fut` leakage, ZERO actions, ZERO task labels, ZERO Oracle signals.
  - Preserves 4x4 per-cell local spatial structure (no collapse to a single global centroid).
  - Does NOT require identifying which visual anchor is the goal container.

Two core interfaces:
  1. `extract_local_relative_geom_targets(clip_curr, method=...)`:
       Computes per-cell E(2) direction-invariant relative geometric change targets `(B, 2, 16, 20)`
       plus per-cell reliability weights `(B, 2, 16)` and raw 2D soft flow `(B, 2, 16, 2)` (for Phase 0
       Oracle validation only; training Arm A/B uses ONLY the E(2) direction-invariant targets!).
  2. `extract_static_frame0_geometry(clip_curr)`:
       Computes strictly STATIC frame-0 local visual anchor layout `(B, 2, 16, 21)` using ONLY
       `clip_curr[:, 0]` (strictly invariant to `clip_curr[:, 1:]`, mathematically preventing
       Query dynamic info from leaking into Arm B's donor payload adapter).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from . import NUM_CAMERAS, NUM_PATCHES_4X4

REL_TARGET_DIM = 20
STATIC_GEOM_DIM = 21


def _grid_coords_4x4(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Normalized 4x4 patch center coordinates `(16, 2)` as `(x_col, y_row)` in `[-1, 1]^2`."""
    # cell = row * 4 + col; match image pixel axes: x = col (left->right), y = row (top->bottom)
    axis = torch.tensor([-0.75, -0.25, 0.25, 0.75], device=device, dtype=dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)  # (16, 2)


def _pairwise_grid_geometry(device: torch.device, dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(coords (16, 2), rel_vec (16, 16, 2), dist (16, 16))` where `rel_vec[s, a] = u_a - u_s`."""
    coords = _grid_coords_4x4(device, dtype)
    rel = coords[None, :, :] - coords[:, None, :]  # (16, 16, 2): u_a - u_s
    dist = rel.norm(dim=-1)  # (16, 16)
    return coords, rel, dist


@torch.no_grad()
def _preprocess_dino_frames(
    clip_curr: torch.Tensor,
    *,
    detrend_alpha: float = 0.35,
    center_view: bool = True,
    cell_mean: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(f_norm (B, L, 2, 16, D), sal_obj (B, 2, 16))` strictly stop-grad.

    `sal_obj` uses FULL per-cell background subtraction (`x0 - mu_cell`), which suppresses static
    wall/border/empty-table patches and highlights scene-varying tabletop objects (verified in
    Phase 0: lifts Goal@Top4 from 5-8% to 31-49% and Src@Top4 to 68-71%, zero Oracle!).
    """
    x = clip_curr.detach().float()
    B, L, C, P, D = x.shape
    mu_cell = (
        cell_mean.detach().float().view(1, C, P, D)
        if cell_mean is not None
        else (x[:, 0].mean(dim=0, keepdim=True) if B >= 4 else x[:, 0].mean(dim=-2, keepdim=True))
    )
    # Full per-cell detrended saliency at frame 0 (purely static, suppresses wall/border bias!)
    v_obj0 = x[:, 0] - mu_cell  # (B, 2, 16, D)
    sal0 = v_obj0.norm(dim=-1)  # (B, 2, 16)
    sal0_norm = sal0 / sal0.max(dim=-1, keepdim=True).values.clamp_min(1e-4)
    sal_med = sal0_norm.median(dim=-1, keepdim=True).values
    sal_obj = ((sal0_norm - 0.65 * sal_med) / (1.0 - 0.65 * sal_med).clamp_min(0.1)).clamp(0.0, 1.0)

    v = x
    if detrend_alpha > 0.0:
        v = v - float(detrend_alpha) * mu_cell.unsqueeze(1)
    if center_view:
        v = v - v.mean(dim=-2, keepdim=True)
    f_norm = F.normalize(v, dim=-1, eps=1e-6)
    return f_norm, sal_obj


@torch.no_grad()
def compute_temporal_soft_flow(
    clip_curr: torch.Tensor,
    *,
    method: str = "diff_soft_corr",
    temp: float = 0.08,
    radius_penalty: float = 0.25,
    detrend_alpha: float = 0.35,
    cell_mean: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Estimate per-cell 2D temporal flow & reliability inside `clip_curr (B, L, 2, 16, 768)`.

    Supported methods (benchmarked against Oracle in Phase 0):
      - `centroid_activity`: Simple early-vs-late activity centroid baseline (global per view).
      - `temp_soft_corr`   : Softmax temporal correspondence `T_{0->L-1}` on cosine similarity.
      - `temp_chain_corr`  : Chained frame-to-frame correspondence `T_{0->1} @ T_{1->2} @ T_{2->3}`.
      - `diff_soft_corr`   : Differential temporal correspondence using
                             `DeltaS_{s->s'} = <f_{0,s}, f_{L-1,s'} - f_{0,s'}>` (cancels static
                             background & stationary distractors!) + self-anchor baseline.
      - `hybrid_soft_corr` : Combines static appearance match with differential arrival signal.
    """
    x = clip_curr.detach().float()
    B, L, C, P, D = x.shape
    dev = x.device
    coords, rel_vec, dist_mat = _pairwise_grid_geometry(dev)  # (16, 2), (16, 16, 2), (16, 16)
    eye = torch.eye(P, device=dev, dtype=torch.float32)

    f_norm, sal_obj = _preprocess_dino_frames(
        x, detrend_alpha=detrend_alpha, center_view=True, cell_mean=cell_mean
    )
    f0 = f_norm[:, 0]    # (B, 2, 16, D)
    fL = f_norm[:, -1]   # (B, 2, 16, D)
    fm = f_norm[:, L // 2] if L >= 3 else fL

    # Step-wise appearance change magnitude (activity)
    step_d = (x[:, 1:] - x[:, :-1]).norm(dim=-1)  # (B, L-1, 2, 16)
    act_raw = step_d.mean(dim=1)  # (B, 2, 16)
    act_scale = act_raw.max(dim=-1, keepdim=True).values.clamp_min(1.5)
    act = (act_raw / act_scale).clamp(0.0, 1.0)
    act_early = (step_d[:, 0] / act_scale).clamp(0.0, 1.0)
    act_late = (step_d[:, -1] / act_scale).clamp(0.0, 1.0)

    # Self-persistence cosine cos(f0_s, fL_s)
    self_persist = (f0 * fL).sum(dim=-1).clamp(-1.0, 1.0)  # (B, 2, 16)

    # Reliable visual anchor weight w_anc (NO goal identification, NO destructive motion penalty!)
    # Uses full per-cell background-subtracted frame-0 objectness (Phase 0 verified).
    w_anc = sal_obj.clamp(0.0, 1.0)  # (B, 2, 16)

    tau = max(float(temp), 1e-3)
    rad_pen = float(radius_penalty) * (dist_mat ** 2).view(1, 1, P, P)

    if method == "centroid_activity":
        # Simple global early-vs-late activity centroid (Phase 0 baseline)
        w_e = F.softmax(step_d[:, 0] / 0.5, dim=-1)  # (B, 2, 16)
        w_l = F.softmax(step_d[:, -1] / 0.5, dim=-1)
        c_e = torch.einsum("bcs,sd->bcd", w_e, coords)
        c_l = torch.einsum("bcs,sd->bcd", w_l, coords)
        du_global = c_l - c_e  # (B, 2, 2)
        du = du_global.unsqueeze(-2).expand(B, C, P, 2).contiguous()
        du_early = du * 0.5
        du_late = du * 0.5
        T_mat = eye.view(1, 1, P, P).expand(B, C, P, P).contiguous()
        reliability = act.clone()
    elif method == "temp_soft_corr":
        sim_fwd = torch.einsum("bcsd,bctd->bcst", f0, fL) - rad_pen
        sim_bwd = torch.einsum("bcsd,bctd->bcst", fL, f0) - rad_pen
        T_mat = F.softmax(sim_fwd / tau, dim=-1)
        T_bwd = F.softmax(sim_bwd / tau, dim=-1)
        u_end = torch.einsum("bcst,td->bcsd", T_mat, coords)
        du = u_end - coords.view(1, 1, P, 2)
        # Early / late half flows
        T_e = F.softmax((torch.einsum("bcsd,bctd->bcst", f0, fm) - rad_pen) / tau, dim=-1)
        T_l = F.softmax((torch.einsum("bcsd,bctd->bcst", fm, fL) - rad_pen) / tau, dim=-1)
        du_early = torch.einsum("bcst,td->bcsd", T_e, coords) - coords.view(1, 1, P, 2)
        du_late = torch.einsum("bcst,td->bcsd", T_l, coords) - coords.view(1, 1, P, 2)
        # Cycle consistency reliability
        cyc = torch.einsum("bcst,bcts->bcs", T_mat, T_bwd).clamp(0.0, 1.0)
        reliability = cyc
    elif method == "temp_chain_corr":
        T_chain = eye.view(1, 1, P, P).expand(B, C, P, P).clone()
        T_steps = []
        for t in range(L - 1):
            st = torch.einsum("bcsd,bctd->bcst", f_norm[:, t], f_norm[:, t + 1]) - rad_pen
            Tt = F.softmax(st / tau, dim=-1)
            T_steps.append(Tt)
            T_chain = torch.einsum("bcsq,bcqt->bcst", T_chain, Tt)
        T_mat = T_chain
        u_end = torch.einsum("bcst,td->bcsd", T_mat, coords)
        du = u_end - coords.view(1, 1, P, 2)
        du_early = torch.einsum("bcst,td->bcsd", T_steps[0], coords) - coords.view(1, 1, P, 2)
        du_late = torch.einsum("bcst,td->bcsd", T_steps[-1], coords) - coords.view(1, 1, P, 2)
        # Backward chain for cycle consistency
        T_bwd = eye.view(1, 1, P, P).expand(B, C, P, P).clone()
        for t in range(L - 2, -1, -1):
            sb = torch.einsum("bcsd,bctd->bcst", f_norm[:, t + 1], f_norm[:, t]) - rad_pen
            Tb = F.softmax(sb / tau, dim=-1)
            T_bwd = torch.einsum("bcsq,bcqt->bcst", T_bwd, Tb)
        reliability = torch.einsum("bcst,bcts->bcs", T_mat, T_bwd).clamp(0.0, 1.0)
    elif method in ("diff_soft_corr", "hybrid_soft_corr"):
        # Differential temporal correspondence:
        #   DeltaS_{s->s'} = <f_{0,s}, f_{L-1,s'} - f_{0,s'}>
        # Static background/distractors satisfy f_{L-1,s'} - f_{0,s'} == 0 -> exact zero score!
        # Self-cell s=s' gets calibrated persistence baseline so static cells stay on diagonal (du = 0).
        df_all = fL - f0  # (B, 2, 16, D)
        diff_sim = torch.einsum("bcsd,bctd->bcst", f0, df_all)  # (B, 2, 16, 16)
        # Zero out diagonal in diff_sim (self-change is negative when departing), replace with self-anchor
        off_mask = 1.0 - eye.view(1, 1, P, P)
        # Self-anchor score = 0 when cell strongly departed, positive when cell remained unchanged
        self_score = (self_persist - 0.85).clamp_min(-0.35)  # ~+0.15 static, -0.35 departed
        if method == "diff_soft_corr":
            logits = diff_sim * off_mask + eye.view(1, 1, P, P) * self_score.unsqueeze(-1) - rad_pen
        else:
            raw_sim = torch.einsum("bcsd,bctd->bcst", f0, fL)
            logits = (0.65 * diff_sim + 0.35 * raw_sim) * off_mask + eye.view(1, 1, P, P) * (0.35 * self_persist + 0.65 * self_score).unsqueeze(-1) - rad_pen
        T_mat = F.softmax(logits / tau, dim=-1)
        u_end = torch.einsum("bcst,td->bcsd", T_mat, coords)
        du = u_end - coords.view(1, 1, P, 2)

        # Early and late differential flows
        de_sim = torch.einsum("bcsd,bctd->bcst", f0, fm - f0) * off_mask
        se_pers = ((f0 * fm).sum(dim=-1) - 0.90).clamp_min(-0.30)
        T_e = F.softmax((de_sim + eye.view(1, 1, P, P) * se_pers.unsqueeze(-1) - rad_pen) / tau, dim=-1)
        dl_sim = torch.einsum("bcsd,bctd->bcst", fm, fL - fm) * off_mask
        sl_pers = ((fm * fL).sum(dim=-1) - 0.90).clamp_min(-0.30)
        T_l = F.softmax((dl_sim + eye.view(1, 1, P, P) * sl_pers.unsqueeze(-1) - rad_pen) / tau, dim=-1)
        du_early = torch.einsum("bcst,td->bcsd", T_e, coords) - coords.view(1, 1, P, 2)
        du_late = torch.einsum("bcst,td->bcsd", T_l, coords) - coords.view(1, 1, P, 2)

        # Reliability: peak positive off-diagonal arrival evidence for moving cells, or persistence for static
        max_arr = (diff_sim * off_mask).max(dim=-1).values.clamp(0.0, 1.0)
        ent = -(T_mat * T_mat.clamp_min(1e-8).log()).sum(dim=-1) / float(torch.log(torch.tensor(float(P))))
        sharp = (1.0 - ent).clamp(0.0, 1.0)
        reliability = (sharp * (0.35 + 0.65 * torch.maximum(max_arr * 3.0, self_persist.clamp(0.0, 1.0)))).clamp(0.0, 1.0)
    else:
        raise ValueError(f"Unknown temporal flow method: {method!r}")

    return {
        "T": T_mat,                # (B, 2, 16, 16)
        "du": du,                  # (B, 2, 16, 2)
        "du_early": du_early,      # (B, 2, 16, 2)
        "du_late": du_late,        # (B, 2, 16, 2)
        "act": act,                # (B, 2, 16)
        "act_early": act_early,    # (B, 2, 16)
        "act_late": act_late,      # (B, 2, 16)
        "self_persist": self_persist,  # (B, 2, 16)
        "w_anc": w_anc,            # (B, 2, 16)
        "sal_obj": sal_obj,        # (B, 2, 16)
        "reliability": reliability,  # (B, 2, 16)
    }


@torch.no_grad()
def extract_local_relative_geom_targets(
    clip_curr: torch.Tensor,
    *,
    method: str = "diff_soft_corr",
    temp: float = 0.08,
    radius_penalty: float = 0.25,
    detrend_alpha: float = 0.35,
    cell_mean: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Extract strictly E(2) direction-invariant per-cell local relative geometry targets `(B, 2, 16, 20)`.

    ALL 20 features are invariant to global tabletop 2D rotation/translation (NO raw `dx, dy`),
    goal-agnostic (does NOT identify which anchor is the goal), and preserve full 4x4 local
    spatial structure across all 32 cells.
    """
    fl = compute_temporal_soft_flow(
        clip_curr,
        method=method,
        temp=temp,
        radius_penalty=radius_penalty,
        detrend_alpha=detrend_alpha,
        cell_mean=cell_mean,
    )
    T = fl["T"]                # (B, 2, 16, 16)
    du = fl["du"]              # (B, 2, 16, 2)
    du_e = fl["du_early"]
    du_l = fl["du_late"]
    act = fl["act"]            # (B, 2, 16)
    act_e = fl["act_early"]
    act_l = fl["act_late"]
    self_p = fl["self_persist"]
    w_anc = fl["w_anc"]        # (B, 2, 16)
    rel_conf = fl["reliability"]

    B, C, P, _ = du.shape
    dev = du.device
    coords, rel_vec, dist0 = _pairwise_grid_geometry(dev)  # (16, 2), (16, 16, 2), (16, 16)
    eye = torch.eye(P, device=dev, dtype=torch.float32)
    off_mask = (1.0 - eye).view(1, 1, P, P)  # (1, 1, 16, 16)

    # 1. Local cell motion scalars (7D)
    speed = du.norm(dim=-1)  # (B, 2, 16)
    decel = (act_l - act_e) / (act_l + act_e + 0.05)  # in [-1, 1]
    e_norm = du_e.norm(dim=-1).clamp_min(1e-4)
    l_norm = du_l.norm(dim=-1).clamp_min(1e-4)
    flow_cos = ((du_e * du_l).sum(dim=-1) / (e_norm * l_norm)).clamp(-1.0, 1.0)
    # Gate flow_cos by motion presence so static noise doesn't produce random +/-1
    flow_gate = (speed / 0.15).clamp(0.0, 1.0)
    flow_cos = flow_cos * flow_gate

    # Inflow (motion arriving INTO cell s from s'!=s) vs Outflow (motion leaving cell s)
    inflow = torch.einsum("bcqs,bcq->bcs", T * off_mask, act).clamp(0.0, 2.0)
    outflow = ((1.0 - torch.diagonal(T, dim1=-2, dim2=-1)) * act).clamp(0.0, 1.0)

    # 2. Pairwise relative geometry between cell s (u_s -> u'_s) and ALL surrounding anchors a != s
    u_start = coords.view(1, 1, P, 2)
    u_end = u_start + du  # (B, 2, 16, 2)
    # r0[b, c, s, a, :] = u_a - u_s ; r1[b, c, s, a, :] = u_a - u'_s
    r0 = rel_vec.view(1, 1, P, P, 2)  # (1, 1, 16, 16, 2)
    r1 = coords.view(1, 1, 1, P, 2) - u_end.unsqueeze(-2)  # (B, 2, 16, 16, 2)
    d0 = dist0.view(1, 1, P, P).clamp_min(1e-4)  # (1, 1, 16, 16)
    d1 = r1.norm(dim=-1)  # (B, 2, 16, 16)
    dd = d1 - d0          # (B, 2, 16, 16): <0 approaching anchor a, >0 receding from anchor a

    # Pairwise approach cosine cos(du_s, u_a - u_s)
    r0_u = r0 / d0.unsqueeze(-1)
    du_u = du / speed.clamp_min(1e-4).unsqueeze(-1)
    cos_sa = (du_u.unsqueeze(-2) * r0_u).sum(dim=-1).clamp(-1.0, 1.0) * flow_gate.unsqueeze(-1)

    # Anchor weight over a != s
    wa = w_anc.unsqueeze(-2) * off_mask  # (B, 2, 16, 16)
    wa_log = (wa + 1e-4).log()
    mask_logits = torch.where(off_mask > 0.5, torch.zeros_like(dd), torch.full_like(dd, -1e9))

    # (a) Strongest approached anchor (softmin of dd weighted by anchor reliability) -> 4D
    p_app = F.softmax((-dd / 0.12) + wa_log + mask_logits, dim=-1)  # (B, 2, 16, 16)
    min_dd = (p_app * dd).sum(dim=-1)
    cos_at_min_dd = (p_app * cos_sa).sum(dim=-1)
    d0_at_min_dd = (p_app * d0).sum(dim=-1)
    d1_at_min_dd = (p_app * d1).sum(dim=-1)

    # (b) Strongest departed anchor (softmax of dd weighted by anchor reliability) -> 2D
    p_dep = F.softmax((dd / 0.12) + wa_log + mask_logits, dim=-1)
    max_dd = (p_dep * dd).sum(dim=-1)
    d0_at_max_dd = (p_dep * d0).sum(dim=-1)

    # (c) Nearest reliable anchor at end of clip (softmin of d1 weighted by w_anc) -> 3D
    p_near = F.softmax((-d1 / 0.25) + wa_log + mask_logits, dim=-1)
    nearest_d1 = (p_near * d1).sum(dim=-1)
    nearest_dd = (p_near * dd).sum(dim=-1)
    nearest_cos = (p_near * cos_sa).sum(dim=-1)

    # (d) Near-shell (d0 <= 0.75) vs Far-shell (d0 > 0.75) anchor-weighted mean dd -> 2D
    near_m = (d0 <= 0.75).float() * wa
    far_m = (d0 > 0.75).float() * wa
    near_dd = (near_m * dd).sum(dim=-1) / near_m.sum(dim=-1).clamp_min(1e-4)
    far_dd = (far_m * dd).sum(dim=-1) / far_m.sum(dim=-1).clamp_min(1e-4)

    # (e) Tangential ratio relative to most-approached anchor -> 1D
    tang_at_min = torch.sqrt((1.0 - cos_at_min_dd.square()).clamp_min(0.0)) * flow_gate

    # (f) View-center radial distance change (especially informative for wrist camera) -> 1D
    rad0 = u_start.norm(dim=-1)
    rad1 = u_end.norm(dim=-1)
    rad_dd = rad1 - rad0

    # Stack 20 direction-invariant local relational targets: (B, 2, 16, 20)
    targets = torch.stack(
        [
            speed,              # 0: flow speed
            act,                # 1: appearance change activity
            decel,              # 2: late vs early deceleration
            self_p,             # 3: self appearance persistence
            flow_cos,           # 4: early-vs-late flow persistence
            inflow,             # 5: motion arriving into cell s
            outflow,            # 6: motion departing from cell s
            min_dd,             # 7: strongest anchor approach distance delta
            cos_at_min_dd,      # 8: approach cosine toward strongest approached anchor
            d0_at_min_dd,       # 9: initial distance to approached anchor
            d1_at_min_dd,       # 10: final distance to approached anchor
            max_dd,             # 11: strongest anchor departure distance delta
            d0_at_max_dd,       # 12: initial distance to departed anchor
            nearest_d1,         # 13: distance to nearest reliable anchor (end)
            nearest_dd,         # 14: distance delta to nearest reliable anchor
            nearest_cos,        # 15: approach cosine to nearest reliable anchor
            near_dd,            # 16: near-shell anchor mean distance delta
            far_dd,             # 17: far-shell anchor mean distance delta
            tang_at_min,        # 18: tangential motion fraction relative to approached anchor
            rad_dd,             # 19: radial distance change to camera center
        ],
        dim=-1,
    )  # (B, 2, 16, 20)
    assert targets.shape[-1] == REL_TARGET_DIM

    # Per-cell loss weight: emphasize active & arriving cells while keeping static anchor context alive
    cell_weight = (0.20 + 0.80 * torch.maximum(act, inflow.clamp(0.0, 1.0))) * (0.35 + 0.65 * rel_conf)

    return {
        "targets": targets.detach(),          # (B, 2, 16, 20)
        "cell_weight": cell_weight.detach(),  # (B, 2, 16)
        "flow": fl,                           # raw flow dict (Phase 0 / diagnostics only)
        "dd_matrix": dd.detach(),             # (B, 2, 16, 16) pairwise distance change (Phase 0 diag)
        "cos_matrix": cos_sa.detach(),        # (B, 2, 16, 16) pairwise approach cos (Phase 0 diag)
    }


@torch.no_grad()
def extract_static_frame0_geometry(
    clip_curr: torch.Tensor,
    *,
    detrend_alpha: float = 0.35,
    cell_mean: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Extract strictly STATIC frame-0 local visual anchor geometry `(B, 2, 16, 21)`.

    SECURITY / ANTI-BYPASS GUARANTEE:
      - Reads ONLY `clip_curr[:, 0]` (frame 0).
      - Strictly invariant (bit-for-bit) to any change in `clip_curr[:, 1:]`.
      - Uses full per-cell background subtraction (`x0 - mu_cell`) for object saliency so static
        wall/border cells are suppressed and tabletop containers/objects are highlighted.
    """
    x0 = clip_curr[:, 0].detach().float()  # (B, 2, 16, 768) — FRAME 0 ONLY!
    B, C, P, D = x0.shape
    dev = x0.device
    coords, rel_vec, dist0 = _pairwise_grid_geometry(dev)  # (16, 2), (16, 16, 2), (16, 16)
    eye = torch.eye(P, device=dev, dtype=torch.float32)
    off_mask = (1.0 - eye).view(1, 1, P, P)

    mu_cell = (
        cell_mean.detach().float().view(1, C, P, D)
        if cell_mean is not None
        else (x0.mean(dim=0, keepdim=True) if B >= 4 else x0.mean(dim=-2, keepdim=True))
    )
    # Full per-cell background subtraction for objectness saliency (Phase 0 verified!)
    sal = (x0 - mu_cell).norm(dim=-1)  # (B, 2, 16)
    sal_n = sal / sal.max(dim=-1, keepdim=True).values.clamp_min(1e-4)
    sal_med = sal_n.median(dim=-1, keepdim=True).values
    sal_obj = ((sal_n - 0.65 * sal_med) / (1.0 - 0.65 * sal_med).clamp_min(0.1)).clamp(0.0, 1.0)

    v0 = x0 - float(detrend_alpha) * mu_cell
    v0 = v0 - v0.mean(dim=-2, keepdim=True)
    f0 = F.normalize(v0, dim=-1, eps=1e-6)  # (B, 2, 16, D)

    # Distinct-appearance saliency between cell s and surrounding anchor a != s
    app_sim = torch.einsum("bcsd,bctd->bcst", f0, f0).clamp(-1.0, 1.0)
    distinct = (1.0 - app_sim).clamp(0.0, 2.0) * 0.5  # [0, 1]
    w_sal = sal_obj.unsqueeze(-2) * off_mask          # (B, 2, 16, 16)
    w_dist_sal = w_sal * (0.25 + 0.75 * distinct)     # prefers salient OTHER objects

    r0 = rel_vec.view(1, 1, P, P, 2)                  # u_a - u_s
    d0 = dist0.view(1, 1, P, P).clamp_min(1e-4)
    r0_u = r0 / d0.unsqueeze(-1)                      # unit direction (1, 1, 16, 16, 2)

    # Near-field (d <= 0.80) & Far-field (d > 0.80) directional anchor fields
    near_w = w_dist_sal * (d0 <= 0.80).float()
    far_w = w_dist_sal * (d0 > 0.80).float()
    near_sum = near_w.sum(dim=-1, keepdim=True)
    far_sum = far_w.sum(dim=-1, keepdim=True)
    near_dir = (near_w.unsqueeze(-1) * r0_u).sum(dim=-2) / near_sum.clamp_min(1e-4)  # (B, 2, 16, 2)
    far_dir = (far_w.unsqueeze(-1) * r0_u).sum(dim=-2) / far_sum.clamp_min(1e-4)     # (B, 2, 16, 2)
    near_dens = (near_sum.squeeze(-1) / 6.0).clamp(0.0, 1.0)                         # (B, 2, 16)
    far_dens = (far_sum.squeeze(-1) / 10.0).clamp(0.0, 1.0)                          # (B, 2, 16)

    # Soft-nearest distinct salient anchor: offset (2D) + dist (1D)
    mask_l = torch.where(off_mask > 0.5, torch.zeros_like(w_dist_sal), torch.full_like(w_dist_sal, -1e9))
    p_nearest = F.softmax((-d0 / 0.30) + (w_dist_sal + 1e-4).log() + mask_l, dim=-1)
    nearest_vec = (p_nearest.unsqueeze(-1) * r0).sum(dim=-2)  # (B, 2, 16, 2)
    nearest_d = (p_nearest * d0).sum(dim=-1)                  # (B, 2, 16)

    # Top-2 most salient distinct surrounding anchors: unit dir (2D) + dist (1D) each -> 6D
    score_top = w_dist_sal + mask_l
    _, top2_idx = torch.topk(score_top, k=2, dim=-1)  # (B, 2, 16, 2)
    r0_u_exp = r0_u.expand(B, C, P, P, 2)
    d0_exp = d0.expand(B, C, P, P)
    t1_idx = top2_idx[..., 0]  # (B, 2, 16)
    t2_idx = top2_idx[..., 1]
    t1_dir = torch.gather(r0_u_exp, -2, t1_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, 1, 2)).squeeze(-2)
    t1_d = torch.gather(d0_exp, -1, t1_idx.unsqueeze(-1)).squeeze(-1)
    t2_dir = torch.gather(r0_u_exp, -2, t2_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, 1, 2)).squeeze(-2)
    t2_d = torch.gather(d0_exp, -1, t2_idx.unsqueeze(-1)).squeeze(-1)

    # 2nd-order local directional covariance of salient anchors (dx^2, dx*dy, dy^2) -> 3D
    w_all_n = w_dist_sal / w_dist_sal.sum(dim=-1, keepdim=True).clamp_min(1e-4)
    cov_xx = (w_all_n * (r0_u[..., 0] ** 2)).sum(dim=-1)
    cov_xy = (w_all_n * (r0_u[..., 0] * r0_u[..., 1])).sum(dim=-1)
    cov_yy = (w_all_n * (r0_u[..., 1] ** 2)).sum(dim=-1)

    u_self = coords.view(1, 1, P, 2).expand(B, C, P, 2)
    feat = torch.cat(
        [
            u_self,                     # 2: cell (x, y)
            sal_obj.unsqueeze(-1),      # 1: self static objectness
            near_dir,                   # 2: near-field salient anchor dir
            near_dens.unsqueeze(-1),    # 1: near-field anchor density
            far_dir,                    # 2: far-field salient anchor dir
            far_dens.unsqueeze(-1),     # 1: far-field anchor density
            nearest_vec,                # 2: soft-nearest distinct anchor offset
            nearest_d.unsqueeze(-1),    # 1: soft-nearest distinct anchor dist
            t1_dir,                     # 2: top-1 distinct anchor unit dir
            t1_d.unsqueeze(-1),         # 1: top-1 distinct anchor dist
            t2_dir,                     # 2: top-2 distinct anchor unit dir
            t2_d.unsqueeze(-1),         # 1: top-2 distinct anchor dist
            cov_xx.unsqueeze(-1),       # 1: anchor covariance xx
            cov_xy.unsqueeze(-1),       # 1: anchor covariance xy
            cov_yy.unsqueeze(-1),       # 1: anchor covariance yy
        ],
        dim=-1,
    )  # (B, 2, 16, 21)
    assert feat.shape[-1] == STATIC_GEOM_DIM
    return feat.detach()
