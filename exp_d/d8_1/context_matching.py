#!/usr/bin/env python3
"""D8.1 Gradient-Free Frozen-DINO Temporal-Change Context Features & Monotonic DTW Matching.

Strictly gradient-free (`@torch.no_grad()`), purely visual (uses ONLY frozen DINOv2 4x4 patch
features inside each sample's strictly-causal context span `[a_ctx, t_end]`), ZERO trainable params:
  - Builds background-cancelled per-step temporal-change descriptors from `X[0 .. L_b - 1]`:
      1. Instantaneous visual velocity: `dv_t = X_{t+1} - X_t`
      2. Stage-centered evolution:      `de_t = X_{t+1} - mean(X_{0..L_b-1})`
    In both terms, static table/scene background patches cancel identically (`Delta X_bg ~ 0`).
  - Supports spatial pooling modes for Phase 0 comparison:
      * `cam0_2x2_cam1_4x4` (default): 2x2 coarse motion layout on third-person Cam 0 + full
        4x4 gripper-centric patches on wrist Cam 1 (table-position-invariant container geometry).
      * `both_2x2`: 2x2 coarse spatial pooling on both cameras.
      * `both_4x4`: full 4x4 patches on both cameras.
      * `cam1_heavy`: 0.35 Cam 0 (2x2) + 0.65 Cam 1 (4x4).
  - Arm A (`compute_context_compat_rigid`): 3-bin order-preserving uniform temporal summary cosine.
  - Arm B (`compute_context_compat_dtw`): Parameter-free vectorized GPU Symmetric-P0 monotonic DTW
    (exact path weight `T_q + T_d`, anchored at stage start & current 16-frame chunk end, optional
    `start_slack=1` to absorb ±1 s4-frame boundary jitter).
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def _spatial_pool_mode(x: torch.Tensor, cam_idx: int, feat_mode: str) -> torch.Tensor:
    """Pool `(B, T, 16, 768)` patches according to `feat_mode` and flatten to `(B, T, D_cam)`."""
    B, T, P, C = x.shape
    assert P == 16
    use_2x2 = False
    if feat_mode == "both_2x2":
        use_2x2 = True
    elif feat_mode in ("cam0_2x2_cam1_4x4", "cam1_heavy"):
        use_2x2 = (cam_idx == 0)
    elif feat_mode == "both_4x4":
        use_2x2 = False
    else:
        raise ValueError(f"Unsupported feat_mode={feat_mode!r}")

    if use_2x2:
        # Reshape (B, T, 4, 4, C) -> 2x2 block average -> (B, T, 4, C) -> (B, T, 4*C)
        g = x.view(B, T, 2, 2, 2, 2, C).mean(dim=(3, 5))  # (B, T, 2, 2, C)
        return g.reshape(B, T, 4 * C)
    return x.reshape(B, T, 16 * C)


def _camera_weights(feat_mode: str) -> Tuple[float, float]:
    if feat_mode == "cam1_heavy":
        return 0.35, 0.65
    return 0.50, 0.50


@torch.no_grad()
def build_temporal_change_steps(
    ctx_clips: torch.Tensor,
    ctx_lens: torch.Tensor,
    *,
    feat_mode: str = "cam0_2x2_cam1_4x4",
    use_evolution: bool = True,
) -> Dict[str, torch.Tensor]:
    """Build strictly-causal, gradient-free, L2-normalized per-step temporal-change features.

    Args:
        ctx_clips: `(B, L_max, 2, 16, 768)` left-aligned causal context frames (`0..L_b-1` valid,
                   with index `L_b - 1` = exact end of current 16-frame chunk; padded tail zeroed).
        ctx_lens : `(B,)` int64 valid frame lengths in `[4, L_max]`.
    Returns:
        dict with:
          - `vel_c0`, `vel_c1` : `(B, T_max, D_c)` unit-norm per-step instantaneous velocity
          - `evo_c0`, `evo_c1` : `(B, T_max, D_c)` unit-norm per-step stage-centered evolution (if use_evolution)
          - `step_lens`        : `(B,)` int64 valid transition lengths `T_b = L_b - 1` in `[3, L_max - 1]`
          - `step_valid`       : `(B, T_max)` bool valid step mask
          - `ctx_motion_energy`: `(B,)` float32 mean preceding temporal-change energy ratio (for diagnostics)
    """
    B, L_max, n_cam, n_pat, D = ctx_clips.shape
    assert n_cam == 2 and n_pat == 16 and L_max >= 4
    dev = ctx_clips.device
    x = ctx_clips.float()
    lens = ctx_lens.to(device=dev, dtype=torch.long).clamp(min=2, max=L_max)
    T_max = L_max - 1
    step_lens = lens - 1  # (B,) in [3, L_max - 1]

    pos_f = torch.arange(L_max, device=dev)[None, :]  # (1, L_max)
    frame_valid = pos_f < lens[:, None]                # (B, L_max)
    pos_t = torch.arange(T_max, device=dev)[None, :]  # (1, T_max)
    step_valid = pos_t < step_lens[:, None]            # (B, T_max)

    # 1. Instantaneous temporal change: X[t+1] - X[t]
    dv = x[:, 1:] - x[:, :-1]  # (B, T_max, 2, 16, 768)
    dv = dv * step_valid[:, :, None, None, None].to(dtype=dv.dtype)

    # Compute preceding vs current motion energy ratio (diagnostic)
    step_e = dv.norm(dim=-1).mean(dim=(-2, -1))  # (B, T_max)
    curr_mask = (pos_t >= (step_lens[:, None] - 3)) & step_valid
    pre_mask = (pos_t < (step_lens[:, None] - 3)) & step_valid
    curr_e = (step_e * curr_mask.float()).sum(dim=1) / curr_mask.float().sum(dim=1).clamp_min(1.0)
    pre_e = (step_e * pre_mask.float()).sum(dim=1) / pre_mask.float().sum(dim=1).clamp_min(1.0)
    motion_ratio = torch.where(pre_mask.any(dim=1), pre_e / curr_e.clamp_min(1e-5), torch.zeros_like(curr_e))

    v0 = F.normalize(_spatial_pool_mode(dv[:, :, 0], 0, feat_mode), dim=-1, eps=1e-6)
    v1 = F.normalize(_spatial_pool_mode(dv[:, :, 1], 1, feat_mode), dim=-1, eps=1e-6)
    sv_f = step_valid[:, :, None].float()
    v0 = v0 * sv_f
    v1 = v1 * sv_f

    out: Dict[str, torch.Tensor] = {
        "vel_c0": v0,
        "vel_c1": v1,
        "step_lens": step_lens,
        "step_valid": step_valid,
        "ctx_motion_energy": motion_ratio,
    }

    if use_evolution:
        # 2. Stage-centered temporal evolution: X[t+1] - mean(X[0..L_b-1])
        # Static background patches cancel identically (`X_bg - X_bg == 0`), lower noise than single-frame X[0]
        fv_f = frame_valid[:, :, None, None, None].float()
        x_mean = (x * fv_f).sum(dim=1, keepdim=True) / lens[:, None, None, None, None].float().clamp_min(1.0)
        de = (x[:, 1:] - x_mean) * step_valid[:, :, None, None, None].float()
        e0 = F.normalize(_spatial_pool_mode(de[:, :, 0], 0, feat_mode), dim=-1, eps=1e-6) * sv_f
        e1 = F.normalize(_spatial_pool_mode(de[:, :, 1], 1, feat_mode), dim=-1, eps=1e-6) * sv_f
        out["evo_c0"] = e0
        out["evo_c1"] = e1

    return out


@torch.no_grad()
def _pool_to_uniform_bins(
    seq: torch.Tensor,
    step_lens: torch.Tensor,
    n_bins: int = 3,
) -> torch.Tensor:
    """Pool variable-length `(B, T_max, D)` sequences into `n_bins` contiguous uniform temporal bins.

    Uses exact fractional overlap weights so every valid length `T_b >= 3` maps cleanly and
    smoothly into `n_bins` ordered phase bins without elastic warping.
    """
    B, T_max, D = seq.shape
    dev = seq.device
    # Fractional bin assignment: step t covers interval [t / T_b, (t + 1) / T_b]
    # Bin m covers [m / n_bins, (m + 1) / n_bins]
    t_idx = torch.arange(T_max, device=dev, dtype=torch.float32)[None, :, None]  # (1, T_max, 1)
    T_f = step_lens.to(device=dev, dtype=torch.float32)[:, None, None].clamp_min(1.0)  # (B, 1, 1)
    t_lo = t_idx / T_f
    t_hi = (t_idx + 1.0) / T_f
    valid = (t_idx < T_f).float()

    m_idx = torch.arange(n_bins, device=dev, dtype=torch.float32)[None, None, :]  # (1, 1, n_bins)
    b_lo = m_idx / float(n_bins)
    b_hi = (m_idx + 1.0) / float(n_bins)

    overlap = (torch.minimum(t_hi, b_hi) - torch.maximum(t_lo, b_lo)).clamp_min(0.0) * valid  # (B, T_max, n_bins)
    w = overlap / overlap.sum(dim=1, keepdim=True).clamp_min(1e-6)  # (B, T_max, n_bins)
    # Pooled bins: (B, n_bins, D)
    pooled = torch.einsum("btm,btd->bmd", w, seq.float())
    return F.normalize(pooled, dim=-1, eps=1e-6)


@torch.no_grad()
def compute_context_compat_rigid(
    ctx_clips: torch.Tensor,
    ctx_lens: torch.Tensor,
    *,
    feat_mode: str = "cam0_2x2_cam1_4x4",
    use_evolution: bool = True,
    n_bins: int = 3,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Arm A (`D8.1-Context`): Rigid 3-bin order-preserving context compatibility matrix `(B, B)` in `[-1, 1]`.

    Uses ZERO elastic time warping (clean contrast against Arm B's DTW alignment).
    """
    steps = build_temporal_change_steps(ctx_clips, ctx_lens, feat_mode=feat_mode, use_evolution=use_evolution)
    sl = steps["step_lens"]
    w0, w1 = _camera_weights(feat_mode)

    def _bin_sim(feat: torch.Tensor) -> torch.Tensor:
        # (B, n_bins, D) -> average cosine across bins -> (B, B)
        b_f = _pool_to_uniform_bins(feat, sl, n_bins=n_bins)
        B = b_f.shape[0]
        # Compute in bf16 on CUDA for high throughput, accumulate in fp32
        if b_f.is_cuda:
            sim = torch.einsum("bmd,nmd->bn", b_f.to(torch.bfloat16), b_f.to(torch.bfloat16)).float() / float(n_bins)
        else:
            sim = torch.einsum("bmd,nmd->bn", b_f, b_f) / float(n_bins)
        return sim

    sim_v = w0 * _bin_sim(steps["vel_c0"]) + w1 * _bin_sim(steps["vel_c1"])
    if use_evolution:
        sim_e = w0 * _bin_sim(steps["evo_c0"]) + w1 * _bin_sim(steps["evo_c1"])
        compat = 0.5 * sim_v + 0.5 * sim_e
    else:
        compat = sim_v
    compat = compat.clamp(-1.0, 1.0)
    return compat, {"ctx_motion_energy": steps["ctx_motion_energy"], "step_lens": sl}


@torch.no_grad()
def _compute_pairwise_step_sim(
    steps: Dict[str, torch.Tensor],
    *,
    feat_mode: str = "cam0_2x2_cam1_4x4",
    use_evolution: bool = True,
) -> torch.Tensor:
    """Compute exact `(B, B, T_max, T_max)` pairwise step cosine similarity in `[-1, 1]`."""
    v0 = steps["vel_c0"]
    B, T_max, _ = v0.shape
    w0, w1 = _camera_weights(feat_mode)

    def _mat_sim(feat: torch.Tensor) -> torch.Tensor:
        flat = feat.reshape(B * T_max, -1)
        if flat.is_cuda:
            s = (flat.to(torch.bfloat16) @ flat.to(torch.bfloat16).T).float()
        else:
            s = flat @ flat.T
        return s.view(B, T_max, B, T_max).permute(0, 2, 1, 3).contiguous()

    sim = w0 * _mat_sim(steps["vel_c0"]) + w1 * _mat_sim(steps["vel_c1"])
    if use_evolution:
        sim_e = w0 * _mat_sim(steps["evo_c0"]) + w1 * _mat_sim(steps["evo_c1"])
        sim = 0.5 * sim + 0.5 * sim_e
    return sim.clamp(-1.0, 1.0)


@torch.no_grad()
def symmetric_p0_dtw_gpu(
    step_cost: torch.Tensor,
    step_lens: torch.Tensor,
    *,
    start_slack: int = 0,
) -> torch.Tensor:
    """Exact vectorized parameter-free Symmetric-P0 Monotonic DTW on GPU/CPU.

    Recurrence (Sakoe & Chiba 1978, Symmetric-P0):
      `dp[r, c] = min(dp[r-1, c-1] + 2 * D[r, c], dp[r-1, c] + D[r, c], dp[r, c-1] + D[r, c])`
    For EVERY monotonic path from `(r0, c0)` to `(T_q - 1, T_d - 1)`, total step weight is
    EXACTLY `(T_q - r0) + (T_d - c0)` (independent of warping path!), so dividing by exact
    path weight gives an unbiased normalized alignment cost in `[0, 2]` across arbitrary speed
    ratios and sequence durations.

    Uses anti-diagonal wavefront DP (`2*T_max - 1` iterations, e.g., `21` steps for `T_max=11`),
    taking ~1.5ms on GPU for `B=256`.

    Args:
        step_cost  : `(B, B, T_max, T_max)` float32 costs `1 - sim` in `[0, 2]`.
        step_lens  : `(B,)` int64 valid lengths `T_b` in `[3, T_max]`.
        start_slack: `0` = exact anchored `(0,0) -> (T_q-1, T_d-1)`;
                     `1` = also evaluates `(0,1)` and `(1,0)` starts (with exact path weights
                     `T_q + T_d - 1`) to tolerate ±1 s4-frame D4.2 causal boundary jitter.
    Returns:
        dtw_sim    : `(B, B)` float32 aligned similarity `1 - norm_cost` in `[-1, 1]`.
    """
    B, B2, T_max, T_max2 = step_cost.shape
    assert B == B2 and T_max == T_max2
    dev = step_cost.device
    tl = step_lens.to(device=dev, dtype=torch.long)

    def _run_anchored(cost_sub: torch.Tensor, len_q: torch.Tensor, len_d: torch.Tensor) -> torch.Tensor:
        Bq, Bd, Tq_m, Td_m = cost_sub.shape
        inf = 1e6
        dp = torch.full((Bq, Bd, Tq_m, Td_m), inf, device=dev, dtype=torch.float32)
        dp[:, :, 0, 0] = 2.0 * cost_sub[:, :, 0, 0]

        for s in range(1, Tq_m + Td_m - 1):
            r_lo = max(0, s - (Td_m - 1))
            r_hi = min(Tq_m - 1, s)
            rs = torch.arange(r_lo, r_hi + 1, device=dev, dtype=torch.long)
            cs = s - rs
            c_cur = cost_sub[:, :, rs, cs]  # (Bq, Bd, K)

            best = torch.full_like(c_cur, inf)
            # Diagonal (r-1, c-1) + 2*D[r, c]
            m_diag = (rs > 0) & (cs > 0)
            if m_diag.any():
                rd, cd = rs[m_diag], cs[m_diag]
                best[:, :, m_diag] = torch.minimum(
                    best[:, :, m_diag], dp[:, :, rd - 1, cd - 1] + 2.0 * c_cur[:, :, m_diag]
                )
            # Vertical (r-1, c) + D[r, c]
            m_up = rs > 0
            if m_up.any():
                ru, cu = rs[m_up], cs[m_up]
                best[:, :, m_up] = torch.minimum(
                    best[:, :, m_up], dp[:, :, ru - 1, cu] + c_cur[:, :, m_up]
                )
            # Horizontal (r, c-1) + D[r, c]
            m_lt = cs > 0
            if m_lt.any():
                rl, cl = rs[m_lt], cs[m_lt]
                best[:, :, m_lt] = torch.minimum(
                    best[:, :, m_lt], dp[:, :, rl, cl - 1] + c_cur[:, :, m_lt]
                )
            dp[:, :, rs, cs] = best

        iq = (len_q - 1).clamp(0, Tq_m - 1).view(Bq, 1, 1, 1).expand(Bq, Bd, 1, Td_m)
        row_end = dp.gather(2, iq).squeeze(2)  # (Bq, Bd, Td_m)
        id_ = (len_d - 1).clamp(0, Td_m - 1).view(1, Bd, 1).expand(Bq, Bd, 1)
        tot_cost = row_end.gather(2, id_).squeeze(2)  # (Bq, Bd)
        denom = (len_q[:, None] + len_d[None, :]).float().clamp_min(2.0)
        return tot_cost / denom

    norm_cost = _run_anchored(step_cost, tl, tl)

    if int(start_slack) >= 1 and T_max >= 4:
        # Optional ±1 start-offset tolerance (keeps exact endpoint anchor & exact path normalization).
        # Because `step_cost[q, d, r, c] == step_cost[d, q, c, r]` is symmetric, `(1, 0)` is the
        # exact transpose of `(0, 1)`, saving one full DP pass!
        c_01 = _run_anchored(step_cost[:, :, :, 1:], tl, (tl - 1).clamp_min(1))
        ok_01 = (tl[None, :] >= 4).expand(B, B)
        norm_cost = torch.where(ok_01, torch.minimum(norm_cost, c_01), norm_cost)

        c_10 = c_01.T
        ok_10 = (tl[:, None] >= 4).expand(B, B)
        norm_cost = torch.where(ok_10, torch.minimum(norm_cost, c_10), norm_cost)

    return (1.0 - norm_cost).clamp(-1.0, 1.0)


@torch.no_grad()
def compute_context_compat_dtw(
    ctx_clips: torch.Tensor,
    ctx_lens: torch.Tensor,
    *,
    feat_mode: str = "cam0_2x2_cam1_4x4",
    use_evolution: bool = True,
    start_slack: int = 1,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Arm B (`D8.1-Aligned`): Parameter-free monotonic DTW context compatibility `(B, B)` in `[-1, 1]`."""
    steps = build_temporal_change_steps(ctx_clips, ctx_lens, feat_mode=feat_mode, use_evolution=use_evolution)
    sl = steps["step_lens"]
    step_sim = _compute_pairwise_step_sim(steps, feat_mode=feat_mode, use_evolution=use_evolution)
    step_cost = (1.0 - step_sim).clamp(0.0, 2.0)
    compat = symmetric_p0_dtw_gpu(step_cost, sl, start_slack=start_slack)
    return compat, {"ctx_motion_energy": steps["ctx_motion_energy"], "step_lens": sl}


@torch.no_grad()
def compute_context_compat_matrix(
    ctx_clips: torch.Tensor,
    ctx_lens: torch.Tensor,
    *,
    mode: str,
    feat_mode: str = "cam0_2x2_cam1_4x4",
    use_evolution: bool = True,
    n_bins: int = 3,
    dtw_start_slack: int = 1,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Unified dispatcher for Arm A (`context`) and Arm B (`aligned`)."""
    if mode == "context":
        return compute_context_compat_rigid(
            ctx_clips,
            ctx_lens,
            feat_mode=feat_mode,
            use_evolution=use_evolution,
            n_bins=n_bins,
        )
    if mode == "aligned":
        return compute_context_compat_dtw(
            ctx_clips,
            ctx_lens,
            feat_mode=feat_mode,
            use_evolution=use_evolution,
            start_slack=dtw_start_slack,
        )
    raise ValueError(f"Unsupported context matching mode={mode!r}")
