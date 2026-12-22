"""D9 Model: Selective Cross-Demonstration Reuse on Locked D3-CellReuse Base.

Common Design (Identical for Arm A `d9_global` and Arm B `d9_selective`):
  - Exact `D2SpatialBehaviorEncoder` (`42,573,312` params, fixed 16f, W=0, 32x768 `[z_ctx, z_op]`).
  - Full 384D `z_op` preserved (NO Macro/Micro split).
  - ZERO Global Router MLP: direct foreground-weighted aggregated `z_op` normalized cosine
    similarity (`u_i = F.normalize(sum_s a_fg(s) z_op(s))`, 384D) for cross-episode Top-16
    routing + 1 learnable scalar temperature `log_temp` + 1 learnable scalar rejection threshold
    `reject_thresh` (ability to reject ineffective reuse into Null).
  - Single shared 4-subframe Predictor (`D9Shared4FramePredictor`) for Self, Cross, and Null:
      * Query condition strictly limited to frame-0 static context (`E_0(clip_curr[:, :1]).z_op`
        + `clip_curr[:, 0]` DINO patches — ZERO access to `clip_curr[:, 1:]`).
      * Unified current-block 4-subframe visual target (`[curr_1, curr_2, curr_3, fut_0]` vs
        static `curr_0`, preserving 4-subframe temporal structure & adjacent differences):
        `0.40 * L_dino_dyn_curr4f + 0.60 * L_rel3x3_ssm_curr4f` (selected by Phase 0 Val-only).
      * Cleanly separates current-block internal trajectory fidelity & reuse (Reuse Predictor)
        from post-block future prediction (retained D3 LAM `l_future` + Fixed Anchor `E0`).
  - Retains D3 Active-Cell saliency gating (`K_act=8`, `bg_floor=0.05`), LAM, and Fixed Anchor `E0`.
  - Clean export: `encoder_ema.pt` loads natively via `exp_d.d3.model.load_frozen_d3_encoder`.

Single Controlled Variable (Arm A vs Arm B):
  - Arm A (`d9_global`, `selective=False`):
      `w_use(i, k, t, s) = 1.0` (unconditional global Cross-Demo Reuse).
  - Arm B (`d9_selective`, `selective=True`):
      `Delta_ik(t, s) = L_cross(i, j_k, t, s) - L_self(i, t, s)`
      `w_use(i, k, t, s) = sg[exp(-beta_sel * relu(Delta_ik(t, s)) / sigma_ema)]`
      with batch effective-weight normalization, detached routing probabilities in Cross
      prediction loss (preventing low-weight donor gaming), and predictive-utility routing
      supervision `KL(q*_i || p_i)` with Null rejection (`U_{i,0} = 0`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
)
from exp_d.d2.model import D2BehaviorModel, make_static_twin_p4x4
from exp_d.d3 import BG_SALIENCY_FLOOR, CELL_TOP_K_DONORS, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import compute_self_supervised_saliency
from exp_d.d7.interaction_signals import _REL1_D2, _REL1_IDX, _REL1_VAL, _prep_spatial_feats

D9_SSM_DIM = 8
D9_UNIFIED_OUT_DIM = DINO_DIM + D9_SSM_DIM  # 776 (single unified visual prediction target)


_SDP_BACKENDS = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
]


@torch.no_grad()
def extract_d9_unified_curr4f_target(
    clip_curr: torch.Tensor,
    clip_fut: torch.Tensor,
    *,
    rms_dino: torch.Tensor | float = 1.0,
    rms_ssm: torch.Tensor | float = 1.0,
    sigma_ssm: float = 1.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract unified current-block 4-subframe visual target `[curr_1, curr_2, curr_3, fut_0]` vs `curr_0`.

    Strictly pure frozen DINOv2 4x4 features, zero labels, zero test/future-retreat leakage:
      - `y_dino`: `(B, 4, 32, 768)` RMS-normalized L2-normed DINO dynamic change `x_k - x_0`
      - `y_ssm` : `(B, 4, 32, 8)`   RMS-normalized 3x3 relative local spatial affinity change `dA_k`
      - `e_curr`: `(B, 32)`         per-cell current-block motion energy (normalized in `(0, 1]`)
    """
    B = clip_curr.shape[0]
    dev = clip_curr.device
    seq = torch.cat([clip_curr[:, 1:4], clip_fut[:, :1]], dim=1)  # (B, 4, 2, 16, 768)

    # 1. 4-subframe DINO dynamic change (L2-normalized patch delta relative to static frame 0)
    x0_raw = _prep_spatial_feats(clip_curr[:, 0], center_view=False)  # (B, 2, 16, 768)
    xs_raw = _prep_spatial_feats(seq, center_view=False)              # (B, 4, 2, 16, 768)
    d_dino = (xs_raw - x0_raw[:, None]).reshape(B, 4, NUM_SPATIAL_TOKENS, DINO_DIM)

    # Current-block per-cell motion energy (purely self-supervised, strictly within current block)
    e_raw = d_dino.square().mean(dim=(1, 3)).sqrt()  # (B, 32)
    e_curr = e_raw / e_raw.max(dim=-1, keepdim=True).values.clamp_min(1e-6)

    # 2. 4-subframe translation-equivariant 3x3 local SSM difference (view-centered)
    x0_c = _prep_spatial_feats(clip_curr[:, 0], center_view=True)  # (B, 2, 16, 768)
    xs_c = _prep_spatial_feats(seq.permute(0, 2, 1, 3, 4), center_view=True)  # (B, 2, 4, 16, 768)
    A_s = torch.matmul(xs_c, xs_c.transpose(-1, -2))                 # (B, 2, 4, 16, 16)
    A_0 = torch.matmul(x0_c, x0_c.transpose(-1, -2)).unsqueeze(2)    # (B, 2, 1, 16, 16)
    dA_mat = A_s - A_0

    idx = _REL1_IDX.to(dev)
    val = _REL1_VAL.to(dev)
    d2 = _REL1_D2.to(dev)
    w_rel = val * torch.exp(-d2 / (2.0 * float(sigma_ssm) ** 2))     # (16, 8)
    idx_exp = idx.view(1, 1, 1, 16, D9_SSM_DIM).expand(B, 2, 4, 16, D9_SSM_DIM)
    d_ssm = (
        torch.gather(dA_mat, dim=-1, index=idx_exp) * w_rel.view(1, 1, 1, 16, D9_SSM_DIM)
    ).permute(0, 2, 1, 3, 4).reshape(B, 4, NUM_SPATIAL_TOKENS, D9_SSM_DIM)

    rd = rms_dino.clamp_min(1e-4) if torch.is_tensor(rms_dino) else max(float(rms_dino), 1e-4)
    rs = rms_ssm.clamp_min(1e-4) if torch.is_tensor(rms_ssm) else max(float(rms_ssm), 1e-4)
    return (d_dino / rd).detach(), (d_ssm / rs).detach(), e_curr.detach()


def compute_unified_ts_loss(
    pred: torch.Tensor,
    y_dino: torch.Tensor,
    y_ssm: torch.Tensor,
    *,
    w_ssm: float = 0.60,
    diff_weight: float = 0.50,
) -> torch.Tensor:
    """Compute unified per-(..., T=4, S=32) trajectory + adjacent-difference loss.

    Args:
        pred  : `(..., 4, 32, 776)` = `[pred_dino (768), pred_ssm (8)]`
        y_dino: `(..., 4, 32, 768)`
        y_ssm : `(..., 4, 32, 8)`
    Returns:
        loss_ts: `(..., 4, 32)` float32
    """
    p_d = pred[..., :DINO_DIM].float()
    p_s = pred[..., DINO_DIM:].float()
    t_d = y_dino.float()
    t_s = y_ssm.float()

    # Cumulative 4-subframe trajectory MSE
    mse_d = (p_d - t_d).square().mean(dim=-1)
    mse_s = (p_s - t_s).square().mean(dim=-1)

    if diff_weight > 0.0 and p_d.shape[-3] > 1:
        # Exact adjacent sub-frame differences `[y_0 - 0, y_1 - y_0, y_2 - y_1, y_3 - y_2]`
        z_pd = torch.zeros_like(p_d[..., :1, :, :])
        z_td = torch.zeros_like(t_d[..., :1, :, :])
        z_ps = torch.zeros_like(p_s[..., :1, :, :])
        z_ts = torch.zeros_like(t_s[..., :1, :, :])
        dp_d = p_d - torch.cat([z_pd, p_d[..., :-1, :, :]], dim=-3)
        dt_d = t_d - torch.cat([z_td, t_d[..., :-1, :, :]], dim=-3)
        dp_s = p_s - torch.cat([z_ps, p_s[..., :-1, :, :]], dim=-3)
        dt_s = t_s - torch.cat([z_ts, t_s[..., :-1, :, :]], dim=-3)
        mse_d = mse_d + float(diff_weight) * (dp_d - dt_d).square().mean(dim=-1)
        mse_s = mse_s + float(diff_weight) * (dp_s - dt_s).square().mean(dim=-1)

    return (1.0 - float(w_ssm)) * mse_d + float(w_ssm) * mse_s


class D9Shared4FramePredictor(nn.Module):
    """Unified shared 4-subframe x 32-cell FiLM Predictor for Self, Cross, and Null.

    Query conditioning is STRICTLY frame-0 static context (`ctx_e0` + `frame0_dino`).
    Preserves 4-subframe temporal structure & adjacent sub-frame coupling via a factorized
    query/donor encoding + 4-frame temporal mixing block + single unified output head (`776D`).
    Factorized encoding allows fast, low-memory evaluation over all `K=16` cross-demo donors!
    """

    def __init__(
        self,
        ctx_dim: int = OP_DIM,
        dino_dim: int = DINO_DIM,
        z_dim: int = OP_DIM,
        hidden_dim: int = 384,
        out_dim: int = D9_UNIFIED_OUT_DIM,
        num_frames: int = CHUNK_FRAMES_S4,
        num_cells: int = NUM_SPATIAL_TOKENS,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.num_frames = int(num_frames)
        self.num_cells = int(num_cells)

        # Frame-0 static query encoder (computed once per query B)
        self.ctx_proj = nn.Sequential(
            nn.LayerNorm(ctx_dim + dino_dim),
            nn.Linear(ctx_dim + dino_dim, self.hidden_dim),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, self.num_cells, self.hidden_dim) * 0.02)
        self.time_emb = nn.Parameter(torch.randn(1, self.num_frames, 1, self.hidden_dim) * 0.02)

        # Behavior encoder (computed once per donor B — identical for Self, Cross, and Null!)
        self.d_proj = nn.Sequential(
            nn.LayerNorm(z_dim),
            nn.Linear(z_dim, self.hidden_dim),
            nn.GELU(),
        )
        self.d_global = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.film = nn.Linear(self.hidden_dim, 2 * self.hidden_dim)

        # 4-subframe temporal mixing across T=4 (captures adjacent sub-frame transitions!)
        self.temp_conv = nn.Conv1d(
            self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1, groups=8
        )
        self.temp_norm = nn.LayerNorm(self.hidden_dim)
        self.temp_ffn = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        # Single unified visual output head (768D DINO delta + 8D rel3x3 SSM delta = 776D)
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.out_head = nn.Linear(self.hidden_dim, self.out_dim)

    def encode_query_ctx(self, ctx_e0: torch.Tensor, frame0_dino: torch.Tensor) -> torch.Tensor:
        """Encode strictly frame-0 static context `(B, 32, 384)` + `(B, 32, 768)` -> `(B, 32, H)`."""
        x = torch.cat([ctx_e0, frame0_dino], dim=-1)
        return self.ctx_proj(x) + self.pos_emb

    def encode_behavior(
        self, z_op_g: torch.Tensor, a_fg: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode full 384D active-cell gated `z_op_g` `(B, 32, 384)` -> `(hd, gamma, beta)`."""
        hd_loc = self.d_proj(z_op_g)  # (B, 32, H)
        if a_fg is not None:
            hd_g = (hd_loc * a_fg.to(dtype=hd_loc.dtype).unsqueeze(-1)).sum(dim=1, keepdim=True)
        else:
            hd_g = hd_loc.mean(dim=1, keepdim=True)
        hd = hd_loc + self.d_global(hd_g)
        gamma, beta = self.film(hd).chunk(2, dim=-1)
        return hd, gamma, beta

    def decode_from_encoded(
        self,
        hc: torch.Tensor,
        hd: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        """Decode `(..., S=32, H)` -> `(..., T=4, S=32, out_dim)` preserving 4-subframe temporal coupling."""
        lead_shape = hc.shape[:-2]
        S, H = hc.shape[-2], hc.shape[-1]
        N = math.prod(lead_shape)

        h0 = hc * (1.0 + 0.5 * torch.tanh(gamma)) + beta + 0.5 * hd  # (..., S, H)
        h_t = h0.reshape(N, 1, S, H) + self.time_emb.to(dtype=h0.dtype)  # (N, T, S, H)

        # Depthwise-grouped temporal conv along T=4 for each spatial cell (adjacent sub-frame coupling!)
        # (N, T, S, H) -> (N*S, H, T) -> Conv1d(k=3) -> (N, T, S, H)
        h_c = h_t.permute(0, 2, 3, 1).reshape(N * S, H, self.num_frames)
        h_conv = self.temp_conv(h_c).reshape(N, S, H, self.num_frames).permute(0, 3, 1, 2)
        h_t = h_t + self.temp_ffn(self.temp_norm(h_conv))

        out = self.out_head(self.out_norm(h_t))
        return out.reshape(*lead_shape, self.num_frames, S, self.out_dim)

    def forward(
        self,
        ctx_e0: torch.Tensor,
        frame0_dino: torch.Tensor,
        z_op_g: torch.Tensor,
        a_fg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hc = self.encode_query_ctx(ctx_e0, frame0_dino)
        hd, gamma, beta = self.encode_behavior(z_op_g, a_fg)
        return self.decode_from_encoded(hc, hd, gamma, beta)


class D9SelectiveReuseModule(nn.Module):
    """Unified Direct-Cosine Cross-Demo Reuse Module for Arm A (Global) and Arm B (Selective).

    - ZERO Router MLP parameters: routes strictly by foreground-weighted aggregated 384D `z_op`
      normalized cosine similarity + 2 scalars (`log_temp`, `reject_thresh`).
    - Shared 4-subframe Predictor for Self, Cross (all Top-16 donors), and Null.
    - Arm A (`selective=False`): `w_use = 1.0`.
    - Arm B (`selective=True`) : `w_use = sg[exp(-beta_sel * relu(Delta) / sigma_ema)]`.
    """

    def __init__(
        self,
        *,
        selective: bool = True,
        top_k_donors: int = CELL_TOP_K_DONORS,
        init_temp: float = 0.07,
        init_reject_thresh: float = 0.70,
        w_ssm: float = 0.60,
        diff_weight: float = 0.50,
        hidden_dim: int = 384,
        dropout: float = 0.10,
        k_chunk: int = 4,
        use_ckpt: bool = True,
        cov_floor: float = 0.15,
        sigma_min: float = 0.02,
        sigma_ema_decay: float = 0.98,
    ):
        super().__init__()
        self.selective = bool(selective)
        self.top_k_donors = int(top_k_donors)
        self.w_ssm = float(w_ssm)
        self.diff_weight = float(diff_weight)
        self.k_chunk = int(k_chunk)
        self.use_ckpt = bool(use_ckpt)
        self.cov_floor = float(cov_floor)
        self.sigma_min = float(sigma_min)
        self.sigma_ema_decay = float(sigma_ema_decay)

        # ZERO Router MLP! Only 2 learnable scalars for direct cosine softmax + Null rejection
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp), dtype=torch.float32))
        self.reject_thresh = nn.Parameter(torch.tensor(float(init_reject_thresh), dtype=torch.float32))

        # Single shared 4-subframe Predictor
        self.predictor = D9Shared4FramePredictor(
            ctx_dim=OP_DIM,
            dino_dim=DINO_DIM,
            z_dim=OP_DIM,
            hidden_dim=hidden_dim,
            out_dim=D9_UNIFIED_OUT_DIM,
            num_frames=CHUNK_FRAMES_S4,
            num_cells=NUM_SPATIAL_TOKENS,
            dropout=dropout,
        )

        # Smooth stop-gradient EMA of foreground substitution cost scale sigma
        self.register_buffer("sigma_ema", torch.tensor(0.15, dtype=torch.float32))
        self.register_buffer("sigma_initialized", torch.zeros(1, dtype=torch.bool))

    @staticmethod
    def pool_foreground_zop(z_op_raw: torch.Tensor, gate: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute foreground weights `a_fg` `(B, 32)` and normalized pooled 384D `u` `(B, 384)`."""
        g = gate.float()
        a_fg = g / g.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        z_bar = (z_op_raw.float() * a_fg.unsqueeze(-1)).sum(dim=1)
        u = F.normalize(z_bar, dim=-1, eps=1e-6)
        return u, a_fg

    def compute_direct_cosine_routing(
        self,
        z_op_raw_q: torch.Tensor,
        gate_q: torch.Tensor,
        z_op_raw_d: torch.Tensor,
        gate_d: torch.Tensor,
        ep_q: torch.Tensor,
        ep_d: torch.Tensor,
        *,
        top_k_override: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Direct foreground-weighted 384D `z_op` cosine Top-K cross-demo routing + Null rejection."""
        u_q, a_fg_q = self.pool_foreground_zop(z_op_raw_q, gate_q)
        u_d, a_fg_d = self.pool_foreground_zop(z_op_raw_d, gate_d)

        B_q, N_d = u_q.shape[0], u_d.shape[0]
        valid = ep_q.to(u_q.device)[:, None] != ep_d.to(u_d.device)[None, :]
        empty = ~valid.any(dim=1)
        if empty.any():
            fallback = torch.ones_like(valid)
            if B_q == N_d:
                fallback = ~torch.eye(B_q, device=valid.device, dtype=torch.bool)
            valid = torch.where(empty[:, None], fallback, valid)

        cos_mat = u_q @ u_d.T  # (B_q, N_d)
        k_req = int(top_k_override if top_k_override is not None else self.top_k_donors)
        min_valid = int(valid.sum(dim=-1).min().clamp_min(1).item())
        k_eff = min(k_req, min_valid)

        top_cos, top_idx = torch.topk(cos_mat.masked_fill(~valid, -1e9), k=k_eff, dim=-1)  # (B_q, K)
        temp = self.log_temp.exp().clamp(0.05, 0.50)
        theta_null = self.reject_thresh.clamp(-0.20, 0.95)

        logits_cross = top_cos / temp  # (B_q, K)
        logits_null = (theta_null / temp).expand(B_q, 1)  # (B_q, 1)
        logits_all = torch.cat([logits_cross, logits_null], dim=-1)  # (B_q, K+1)
        log_probs_all = F.log_softmax(logits_all, dim=-1)
        probs_all = log_probs_all.exp()

        p_cross = probs_all[:, :k_eff]  # (B_q, K)
        p_null = probs_all[:, k_eff]    # (B_q,)

        # Anti-hubness load balance over cross-demo mass only (does not penalize Null rejection)
        p_cross_cond = p_cross / p_cross.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        col_mass = torch.zeros((N_d,), device=u_q.device, dtype=torch.float32)
        col_mass.scatter_add_(0, top_idx.reshape(-1), p_cross_cond.reshape(-1))
        col_mean = (col_mass / float(B_q)).clamp_min(1e-7)
        l_bal = (col_mean * torch.log(col_mean * float(N_d))).sum()

        return {
            "u_q": u_q,
            "u_d": u_d,
            "a_fg_q": a_fg_q,
            "a_fg_d": a_fg_d,
            "top_cos": top_cos,
            "top_idx": top_idx,
            "logits_all": logits_all,
            "log_probs_all": log_probs_all,
            "probs_all": probs_all,
            "p_cross": p_cross,
            "p_null": p_null,
            "l_bal": l_bal,
            "temp": temp,
            "theta_null": theta_null,
        }

    def _chunk_cross_loss(
        self,
        hc: torch.Tensor,
        hd_k: torch.Tensor,
        gamma_k: torch.Tensor,
        beta_k: torch.Tensor,
        y_dino: torch.Tensor,
        y_ssm: torch.Tensor,
    ) -> torch.Tensor:
        """Compute `(B, kc, 4, 32)` per-(pair, t, s) loss for a chunk of `kc` donors."""
        kc = hd_k.shape[1]
        hc_exp = hc[:, None, :, :].expand(-1, kc, -1, -1)
        pred_k = self.predictor.decode_from_encoded(hc_exp, hd_k, gamma_k, beta_k)  # (B, kc, 4, 32, 776)
        return compute_unified_ts_loss(
            pred_k,
            y_dino[:, None],
            y_ssm[:, None],
            w_ssm=self.w_ssm,
            diff_weight=self.diff_weight,
        )

    def forward_loss(
        self,
        *,
        z_op_raw: torch.Tensor,
        gate: torch.Tensor,
        e_curr: torch.Tensor,
        ep_ids: torch.Tensor,
        ctx_e0: torch.Tensor,
        frame0_dino: torch.Tensor,
        y_dino: torch.Tensor,
        y_ssm: torch.Tensor,
        beta_sel: float = 1.0,
        update_sigma: bool = True,
        task_ids_diag: Optional[torch.Tensor] = None,
        w_self_loss: float = 1.0,
        w_cross_loss: float = 1.0,
        w_route_loss: float = 0.10,
        w_null_loss: float = 0.25,
        w_bal_loss: float = 0.05,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute unified Reuse loss (Arm A: global; Arm B: selective) + detailed telemetry."""
        B = z_op_raw.shape[0]
        T = CHUNK_FRAMES_S4
        S = NUM_SPATIAL_TOKENS
        dev = z_op_raw.device
        use_amp = dev.type == "cuda"

        # 1. Direct foreground-weighted 384D z_op cosine Top-16 routing + Null rejection
        rt = self.compute_direct_cosine_routing(
            z_op_raw, gate, z_op_raw, gate, ep_ids, ep_ids
        )
        a_fg = rt["a_fg_q"]         # (B, 32)
        top_idx = rt["top_idx"]     # (B, K)
        K = top_idx.shape[1]
        p_cross = rt["p_cross"]     # (B, K)
        p_null = rt["p_null"]       # (B,)

        # Active-cell + current-block motion spatial weight for prediction loss (sums to 1 over 32 cells)
        e_norm = e_curr.float() / e_curr.float().sum(dim=-1, keepdim=True).clamp_min(1e-6)
        a_loss = 0.5 * a_fg + 0.5 * e_norm  # (B, 32), sums to 1.0
        a_loss = a_loss.detach()

        # Active-cell gated 384D z_op (matches D3 export!)
        z_op_g = z_op_raw.float() * gate.float().unsqueeze(-1)  # (B, 32, 384)

        # 2. Shared Predictor forward passes (Query ctx strictly frame 0!)
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_amp
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            hc = self.predictor.encode_query_ctx(ctx_e0.float(), frame0_dino.float())  # (B, 32, H)
            hd, gamma, beta = self.predictor.encode_behavior(z_op_g, a_fg)             # (B, 32, H) each

            # (a) Self prediction (FULL supervision!)
            pred_self = self.predictor.decode_from_encoded(hc, hd, gamma, beta)        # (B, 4, 32, 776)
            l_self_ts = compute_unified_ts_loss(
                pred_self, y_dino, y_ssm, w_ssm=self.w_ssm, diff_weight=self.diff_weight
            )  # (B, 4, 32)

            # (b) Calibrated Null prediction (updates ONLY shared predictor, ctx detached!)
            hd_0, gamma_0, beta_0 = self.predictor.encode_behavior(torch.zeros_like(z_op_g), None)
            pred_null = self.predictor.decode_from_encoded(hc.detach(), hd_0, gamma_0, beta_0)
            l_null_ts = compute_unified_ts_loss(
                pred_null, y_dino, y_ssm, w_ssm=self.w_ssm, diff_weight=self.diff_weight
            )  # (B, 4, 32)

            # (c) Per-donor Cross prediction over all K=16 donors (chunked + optional grad checkpoint)
            l_cross_chunks = []
            hc_for_cross = hc
            for ks in range(0, K, self.k_chunk):
                ke = min(ks + self.k_chunk, K)
                idx_c = top_idx[:, ks:ke]  # (B, kc)
                hd_k = hd[idx_c]
                gamma_k = gamma[idx_c]
                beta_k = beta[idx_c]
                if self.use_ckpt and torch.is_grad_enabled() and (hc_for_cross.requires_grad or hd_k.requires_grad):
                    lk = checkpoint(
                        self._chunk_cross_loss,
                        hc_for_cross,
                        hd_k,
                        gamma_k,
                        beta_k,
                        y_dino,
                        y_ssm,
                        use_reentrant=False,
                    )
                else:
                    lk = self._chunk_cross_loss(hc_for_cross, hd_k, gamma_k, beta_k, y_dino, y_ssm)
                l_cross_chunks.append(lk)
            l_cross_ts = torch.cat(l_cross_chunks, dim=1)  # (B, K, 4, 32)

        # 3. Local spatio-temporal substitution cost Delta_ij(t, s) = L_cross(i,j,t,s) - L_self(i,t,s)
        with torch.no_grad():
            delta_ts = l_cross_ts.detach() - l_self_ts.detach()[:, None, :, :]  # (B, K, 4, 32)
            pos_delta = F.relu(delta_ts)

            # Foreground-weighted mean of positive Delta over routed pairs for adaptive sigma_ema
            # fg_w is (B, K, 1, 32) broadcast over T=4, so total weight sum = fg_w.sum() * T
            p_cond_det = p_cross.detach() / p_cross.detach().sum(dim=-1, keepdim=True).clamp_min(1e-6)
            fg_w = p_cond_det[:, :, None, None] * (a_loss[:, None, None, :] / float(T))  # (B, K, 1, 32)
            fg_w_denom = (fg_w.sum() * float(T)).clamp_min(1e-6)
            batch_sigma = (pos_delta * fg_w).sum() / fg_w_denom
            batch_sigma = batch_sigma.clamp_min(self.sigma_min)

            if update_sigma and self.training:
                if not bool(self.sigma_initialized.item()):
                    self.sigma_ema.copy_(batch_sigma)
                    self.sigma_initialized.fill_(True)
                else:
                    self.sigma_ema.mul_(self.sigma_ema_decay).add_(
                        batch_sigma, alpha=1.0 - self.sigma_ema_decay
                    )
            sigma_use = self.sigma_ema.clamp_min(self.sigma_min)

            # Selective weight w_ij(t, s) = exp(-beta_sel * relu(Delta_ij(t, s)) / sigma)
            w_sel_raw = torch.exp(-float(beta_sel) * pos_delta / sigma_use)  # (B, K, 4, 32) in (0, 1]

            # SINGLE ISOLATED DIFFERENCE: Arm A uses w=1.0; Arm B uses stop-grad w_sel_raw!
            if self.selective:
                w_use = w_sel_raw.detach()
            else:
                w_use = torch.ones_like(w_sel_raw)

        # 4. Self loss (full supervision) and Null loss
        a_ts = a_loss[:, None, :] / float(T)  # (B, 1, 32) -> broadcast across T=4, sum_{t,s} = 1
        l_self_loss = (l_self_ts * a_ts).sum(dim=(-2, -1)).mean()
        l_null_loss = (l_null_ts * a_ts).sum(dim=(-2, -1)).mean()

        # 5. Cross prediction loss with detached routing probs + effective-weight normalization (anti-gaming!)
        # c_{i,k,t,s} = sg[p_{i,k}] * (a_loss(i,s) / T) * sg[w_use(i,k,t,s)]
        c_weights = p_cross.detach()[:, :, None, None] * (a_loss[:, None, None, :] / float(T)) * w_use
        eff_cov = c_weights.sum() / float(B)  # scalar in [0, 1]
        denom = eff_cov.detach().clamp_min(self.cov_floor)
        l_cross_loss = ((c_weights * l_cross_ts).sum() / float(B)) / denom

        # 6. Predictive-Utility Routing Loss with Null Rejection: KL(q*_i || p_i)
        with torch.no_grad():
            gain_ts = l_null_ts.detach()[:, None, :, :] - l_cross_ts.detach()  # (B, K, 4, 32)
            # Realized selective gain over Null per candidate donor k=1..K; Null option k=0 has utility 0.0
            u_cross = (w_use * gain_ts * (a_loss[:, None, None, :] / float(T))).sum(dim=(-2, -1))  # (B, K)
            u_null = torch.zeros((B, 1), device=dev, dtype=torch.float32)
            u_all = torch.cat([u_cross, u_null], dim=-1)  # (B, K+1)
            u_scale = (0.5 * u_cross.std().clamp_min(0.02)).clamp(0.015, 0.50)
            q_star = torch.softmax(u_all / u_scale, dim=-1)  # (B, K+1)

        l_route_loss = F.kl_div(rt["log_probs_all"], q_star, reduction="batchmean")
        l_bal_loss = rt["l_bal"]

        total = (
            float(w_self_loss) * l_self_loss
            + float(w_cross_loss) * l_cross_loss
            + float(w_route_loss) * l_route_loss
            + float(w_null_loss) * l_null_loss
            + float(w_bal_loss) * l_bal_loss
        )

        # 7. Detailed diagnostic telemetry (zero grad)
        with torch.no_grad():
            # Unweighted mean R^2 on unified target (weighted 0.40 dino + 0.60 ssm)
            vd = (y_dino.float() - y_dino.float().mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            vs = (y_ssm.float() - y_ssm.float().mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            self_r2 = (
                (1.0 - self.w_ssm) * (1.0 - (pred_self[..., :DINO_DIM].float() - y_dino.float()).square().mean() / vd)
                + self.w_ssm * (1.0 - (pred_self[..., DINO_DIM:].float() - y_ssm.float()).square().mean() / vs)
            )
            null_r2 = (
                (1.0 - self.w_ssm) * (1.0 - (pred_null[..., :DINO_DIM].float() - y_dino.float()).square().mean() / vd)
                + self.w_ssm * (1.0 - (pred_null[..., DINO_DIM:].float() - y_ssm.float()).square().mean() / vs)
            )
            # Cross loss under Top-1 & soft routed donors (unselective raw comparison)
            l_cross_t1 = (l_cross_ts[:, 0].detach() * a_ts).sum(dim=(-2, -1)).mean()
            l_cross_soft_raw = (
                (p_cond_det[:, :, None, None] * (a_loss[:, None, None, :] / float(T)) * l_cross_ts.detach()).sum()
                / float(B)
            )
            gain_over_null = l_null_loss.detach() - l_cross_soft_raw

            # Selective weight & Delta distribution metrics
            w_fg_mean = (w_sel_raw * fg_w).sum() / fg_w_denom
            w_t1 = w_sel_raw[:, 0]  # (B, 4, 32)
            w_within_std = w_t1.reshape(B, -1).std(dim=-1).mean()
            w_cam0 = w_t1[:, :, :16].mean()
            w_cam1 = w_t1[:, :, 16:].mean()
            delta_fg_mean = (delta_ts * fg_w).sum() / fg_w_denom
            delta_t1_flat = pos_delta[:, 0].reshape(B, -1)
            delta_p50 = torch.quantile(delta_t1_flat, 0.50, dim=-1).mean()
            delta_p90 = torch.quantile(delta_t1_flat, 0.90, dim=-1).mean()

            w_ent = -(rt["probs_all"] * rt["probs_all"].clamp_min(1e-8).log()).sum(dim=-1).mean()
            w_max = rt["probs_all"].max(dim=-1).values.mean()
            q_reject_frac = (u_cross.max(dim=-1).values <= 0.0).float().mean()

            if task_ids_diag is not None:
                st_topk = (task_ids_diag[:, None] == task_ids_diag[top_idx]).float()
                same_task_w = (p_cond_det * st_topk).sum(dim=-1).mean()
                same_task_t1 = st_topk[:, 0].mean()
            else:
                same_task_w = z_op_raw.new_zeros(())
                same_task_t1 = z_op_raw.new_zeros(())

        stats = {
            "reuse_total": total.detach(),
            "reuse_self": l_self_loss.detach(),
            "reuse_cross": l_cross_loss.detach(),
            "reuse_cross_raw": l_cross_soft_raw.detach(),
            "reuse_top1": l_cross_t1.detach(),
            "reuse_route": l_route_loss.detach(),
            "reuse_null": l_null_loss.detach(),
            "reuse_bal": l_bal_loss.detach(),
            "reuse_self_r2": self_r2.detach(),
            "reuse_null_r2": null_r2.detach(),
            "reuse_gain_over_null": gain_over_null.detach(),
            "eff_coverage": eff_cov.detach(),
            "w_sel_fg_mean": w_fg_mean.detach(),
            "w_sel_within_std": w_within_std.detach(),
            "w_sel_cam0": w_cam0.detach(),
            "w_sel_cam1": w_cam1.detach(),
            "delta_fg_mean": delta_fg_mean.detach(),
            "delta_p50": delta_p50.detach(),
            "delta_p90": delta_p90.detach(),
            "sigma_ema": sigma_use.detach(),
            "reject_prob": p_null.detach().mean(),
            "q_star_reject_prob": q_star[:, -1].mean(),
            "all_donors_neg_frac": q_reject_frac.detach(),
            "same_task_w_frac": same_task_w.detach(),
            "same_task_top1_frac": same_task_t1.detach(),
            "w_entropy": w_ent.detach(),
            "w_max": w_max.detach(),
            "temp": rt["temp"].detach(),
            "reject_thresh": rt["theta_null"].detach(),
            # Keep raw differentiable components available for exact per-loss grad norm auditing
            "_loss_self_raw": l_self_loss,
            "_loss_cross_raw": l_cross_loss,
            "_loss_route_raw": l_route_loss,
        }
        return total, stats


class D9BehaviorModel(D2BehaviorModel):
    """Complete D9 Behavior Model: Exact D3-CellReuse base + Unified 4-Subframe Selective Reuse."""

    def __init__(
        self,
        *,
        selective: bool = True,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        bg_floor: float = BG_SALIENCY_FLOOR,
        init_seed: int = 42,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        state_dim: int = STATE_DIM,
        top_k_donors: int = CELL_TOP_K_DONORS,
        init_temp: float = 0.07,
        init_reject_thresh: float = 0.70,
        w_ssm: float = 0.60,
        diff_weight: float = 0.50,
        static_alpha: float = STATIC_ALPHA,
        dropout: float = ENC_DROPOUT,
        k_chunk: int = 4,
        use_ckpt: bool = True,
    ):
        super().__init__(
            init_seed=init_seed,
            num_st_layers=num_st_layers,
            state_dim=state_dim,
            top_k_donors=top_k_donors,
            top1_reuse_weight=0.0,
            init_temp=init_temp,
            static_alpha=static_alpha,
            dropout=dropout,
        )
        self.selective = bool(selective)
        self.active_cell_reuse = True
        self.struct_code = False
        self.top_k_active_cells = int(top_k_active_cells)
        self.bg_floor = float(bg_floor)

        # Replace D2 chunk reuse_module with D9SelectiveReuseModule (ZERO Router MLP!)
        self.reuse_module = D9SelectiveReuseModule(
            selective=self.selective,
            top_k_donors=int(top_k_donors),
            init_temp=float(init_temp),
            init_reject_thresh=float(init_reject_thresh),
            w_ssm=float(w_ssm),
            diff_weight=float(diff_weight),
            hidden_dim=384,
            dropout=float(dropout),
            k_chunk=int(k_chunk),
            use_ckpt=bool(use_ckpt),
        )
        # Stop-grad target RMS calibration buffers (calibrated once before step 4,001!)
        self.register_buffer("target_dino_rms", torch.tensor(0.016, dtype=torch.float32))
        self.register_buffer("target_ssm_rms", torch.tensor(0.055, dtype=torch.float32))

    def encode_local_behavior(
        self, clip_patches: torch.Tensor, clip_pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Encode `(B, 4, 2, 16, 768)` -> `(B, 32, 768)` using PyTorch 2.8 cuDNN FlashAttention."""
        use_cudnn = clip_patches.is_cuda and (
            clip_patches.dtype in (torch.bfloat16, torch.float16) or torch.is_autocast_enabled("cuda")
        )
        if use_cudnn:
            with sdpa_kernel(_SDP_BACKENDS):
                return self.local_encoder(clip_patches, clip_pad_mask=clip_pad_mask)
        return self.local_encoder(clip_patches, clip_pad_mask=clip_pad_mask)

    @torch.no_grad()
    def encode_e38b_anchor_signals(
        self,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        clip_fut: torch.Tensor,
        pad_fut: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        enc = self.anchor_encoder
        enc.eval()
        use_cuda = clip_curr.is_cuda
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            if use_cuda:
                with sdpa_kernel(_SDP_BACKENDS):
                    z0_curr = self.extract_z_op(enc(clip_curr, clip_pad_mask=pad_curr)).float()
                    z0_fut = self.extract_z_op(enc(clip_fut, clip_pad_mask=pad_fut)).float()
                    pad_c1 = pad_curr[:, :1] if pad_curr is not None else None
                    ctx_reuse = self.extract_z_op(enc(clip_curr[:, :1], clip_pad_mask=pad_c1)).float()
                    st_fut = make_static_twin_p4x4(clip_fut, pad_fut)
                    c0_fut = self.extract_z_op(enc(st_fut, clip_pad_mask=pad_fut)).float()
            else:
                z0_curr = self.extract_z_op(enc(clip_curr, clip_pad_mask=pad_curr)).float()
                z0_fut = self.extract_z_op(enc(clip_fut, clip_pad_mask=pad_fut)).float()
                pad_c1 = pad_curr[:, :1] if pad_curr is not None else None
                ctx_reuse = self.extract_z_op(enc(clip_curr[:, :1], clip_pad_mask=pad_c1)).float()
                st_fut = make_static_twin_p4x4(clip_fut, pad_fut)
                c0_fut = self.extract_z_op(enc(st_fut, clip_pad_mask=pad_fut)).float()
            y_raw = z0_fut - self.static_alpha * c0_fut
            tgt_reuse = y_raw / self.target_y_rms.clamp_min(1e-3)
        return {
            "z0_curr": z0_curr.detach(),
            "ctx_reuse": ctx_reuse.detach(),
            "tgt_reuse": tgt_reuse.detach(),
        }

    def forward(
        self,
        *,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        clip_fut: torch.Tensor,
        pad_fut: Optional[torch.Tensor],
        clip_neg: torch.Tensor,
        pad_neg: Optional[torch.Tensor],
        ep_local: torch.Tensor,
        task_local_diag: Optional[torch.Tensor] = None,
        w_lam: float,
        w_reuse: float,
        reuse_active: bool,
        reuse_self_weight: float = 1.0,  # Ignored in D9: Self supervision is ALWAYS 1.0!
        w_anchor: float,
        w_reg: float,
        beta_sel: float = 1.0,
        update_sigma: bool = True,
        use_ddp_gather: bool = False,
    ) -> Dict[str, Any]:
        del reuse_self_weight, use_ddp_gather
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            b_curr = self.encode_local_behavior(clip_curr, pad_curr)
        self._last_b_curr = b_curr

        z_op_local = self.extract_z_op(b_curr).float()
        zero = z_op_local.new_zeros(())

        # 1. Retained D3 LAM loss (includes current-block latent state dyn + post-block future `l_future`!)
        if w_lam > 0.0:
            raw_lam, lam_stats = self.compute_lam_loss(
                b_curr, clip_curr, pad_curr, clip_fut, pad_fut, clip_neg, pad_neg, n_rev=48
            )
            weighted_lam = float(w_lam) * raw_lam
        else:
            raw_lam = zero
            weighted_lam = zero
            lam_stats = {"lam_state_tcn": zero, "lam_end_nce": zero, "lam_future": zero}

        raw_reu = zero
        weighted_reu = zero
        raw_anc = zero
        weighted_anc = zero
        raw_reg = zero
        weighted_reg = zero
        reu_stats: Dict[str, torch.Tensor] = {
            "reuse_self": zero,
            "reuse_cross": zero,
            "reuse_route": zero,
            "reuse_null": zero,
            "reuse_gain_over_null": zero,
            "eff_coverage": zero,
            "same_task_w_frac": zero,
        }

        if reuse_active or w_anchor > 0.0:
            assert bool(self.anchor_frozen_ready.item()), "Fixed Anchor E0 must be frozen!"
            anc = self.encode_e38b_anchor_signals(clip_curr, pad_curr, clip_fut, pad_fut)
            z0_local = anc["z0_curr"]
            ctx_e0 = anc["ctx_reuse"]
            tgt_e0 = anc["tgt_reuse"]

            if reuse_active and w_reuse > 0.0:
                gate, _, _, _ = compute_self_supervised_saliency(
                    tgt_e0, top_k=self.top_k_active_cells, bg_floor=self.bg_floor
                )
                y_dino, y_ssm, e_curr = extract_d9_unified_curr4f_target(
                    clip_curr,
                    clip_fut,
                    rms_dino=self.target_dino_rms,
                    rms_ssm=self.target_ssm_rms,
                )
                frame0_dino = clip_curr[:, 0].reshape(
                    clip_curr.shape[0], NUM_SPATIAL_TOKENS, DINO_DIM
                ).detach()

                raw_reu, reu_stats = self.reuse_module.forward_loss(
                    z_op_raw=z_op_local,
                    gate=gate,
                    e_curr=e_curr,
                    ep_ids=ep_local,
                    ctx_e0=ctx_e0,
                    frame0_dino=frame0_dino,
                    y_dino=y_dino,
                    y_ssm=y_ssm,
                    beta_sel=beta_sel,
                    update_sigma=update_sigma,
                    task_ids_diag=task_local_diag,
                )
                weighted_reu = float(w_reuse) * raw_reu

            if w_anchor > 0.0:
                raw_anc = self.compute_anchor_loss(z_op_local, z0_local)
                weighted_anc = float(w_anchor) * raw_anc

        if w_reg > 0.0:
            raw_reg, _ = self.compute_anticollapse_reg(b_curr)
            weighted_reg = float(w_reg) * raw_reg

        total_loss = weighted_lam + weighted_reu + weighted_anc + weighted_reg
        return {
            "total_loss": total_loss,
            "b_curr": b_curr,
            "raw_lam": raw_lam,
            "weighted_lam": weighted_lam,
            "raw_reu": raw_reu,
            "weighted_reu": weighted_reu,
            "raw_anc": raw_anc,
            "weighted_anc": weighted_anc,
            "raw_reg": raw_reg,
            "weighted_reg": weighted_reg,
            "lam_stats": lam_stats,
            "reu_stats": reu_stats,
        }
