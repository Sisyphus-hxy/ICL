"""D11 Behavior Model — Context-Conditioned Compositional Reuse.

Preserves 100% of the locked D2/D3 backbone & export contract:
  - 42.57M `D2SpatialBehaviorEncoder` (`(B, 4, 2, 16, 768)` -> `(B, 32, 768)` `[z_ctx, z_op]`, W=0).
  - Exact D3 LAM self-prediction branch (`compute_lam_loss`), permanently frozen Stage-1 Anchor `E0`
    (`sha=7da3f4dfc0de06bb`), `anchor_proj`, `tgt_reuse = (E0(V_{t+16}) - 0.5 E0(S(V_{t+16}))) / y_rms`,
    and anti-collapse `compute_anticollapse_reg`.
  - Replaces D3's Global Router + Per-Cell FiLM with `D11CompositionalReuseModule`:
      1. `D11ConditionalReuseReader`:
           Q = W_Q q,   K = W_K Z_demo,   V = W_V Z_demo   (single-layer, 4-head, bias-free!)
           R = Softmax(RMSNorm(Q) RMSNorm(K)^T / sqrt(d_head)) V
           - Query `q`: causal 2-frame frozen DINO `query_2f (B, 2, 2, 16, 768)` (64 tokens),
             aligned with downstream `D2CompactPolicy`, with factorized frame/cam/spatial embeddings.
           - Memory `Z_demo`: full `4 x 32 x 768` (128 tokens) candidate representations with
             spatial/cam embeddings + continuous sinusoidal relative-time embedding (ZERO candidate
             slot-order embedding -> exact candidate permutation invariance!).
           - NO Self-Attention, NO FFN, NO auxiliary stage/attention losses, NO heavy dropout.
           - Uses PyTorch 2.8 cuDNN FlashAttention (`SDPBackend.CUDNN_ATTENTION`) on CUDA.
      2. `D11SpatialFuturePredictor`:
           Combines frozen frame-0 Query context `ctx_reuse (B, 32, 384)` with spatially aligned
           Reader output `R_cell (B, 32, 384)` to predict D3's original `tgt_reuse (B, 32, 384)`.
           Because `query_2f` enters ONLY via cross-attention `Q` (not via skip into the predictor),
           Query-only motion shortcuts are architecturally blocked!
      3. Detached diagnostic `q_only_probe`:
           Trained strictly on `query_2f.detach()` (ZERO gradient to Encoder or Reader!) to
           continuously monitor Query-only predictability vs Correct/Shuffled/Null pools.
  - Pretraining Reader & Predictor are completely discarded at export (`+0` inference params,
    clean ungated `32x768` export natively compatible with `load_frozen_d3_encoder`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
)
from exp_d.d2.model import D2BehaviorModel
from exp_d.d3 import BG_SALIENCY_FLOOR, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import compute_self_supervised_saliency

from . import (
    CHUNKS_PER_EPISODE,
    D11_POOL_SIZE,
    D11_READER_DIM,
    D11_READER_HEADS,
)
from .data import build_dual_arm_pools

_SDP_BACKENDS = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]


class ContinuousRelTimeEmbedding(nn.Module):
    """Smooth continuous Fourier encoding of relative trajectory time `t in [0, 1]`.

    Permutation-equivariant across candidate order: carries NO discrete slot index `0..3`.
    """

    def __init__(self, embed_dim: int = DINO_DIM, n_freqs: int = 8):
        super().__init__()
        self.n_freqs = int(n_freqs)
        freqs = (2.0 ** torch.arange(n_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=True)
        self.proj = nn.Linear(2 * n_freqs, int(embed_dim), bias=False)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)

    def forward(self, rel_time: torch.Tensor) -> torch.Tensor:
        """Args: `rel_time (B, K)` in `[0, 1]` -> `(B, K, embed_dim)`."""
        ang = rel_time.float().unsqueeze(-1) * self.freqs.view(1, 1, -1)
        feat = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.proj(feat)


class D11ConditionalReuseReader(nn.Module):
    """Lightweight single-layer 4-head bias-free QKV + QK-RMSNorm conditional cross-attention Reader.

    Q = W_Q q,   K = W_K Z_demo,   V = W_V Z_demo
    R = Softmax(RMSNorm(Q) RMSNorm(K)^T / sqrt(d_head)) V
    """

    def __init__(
        self,
        in_dim: int = DINO_DIM,
        reader_dim: int = D11_READER_DIM,
        num_heads: int = D11_READER_HEADS,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        assert reader_dim % num_heads == 0
        self.in_dim = int(in_dim)
        self.reader_dim = int(reader_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.reader_dim // self.num_heads
        self.scale = self.head_dim ** -0.5

        # Factorized Query embeddings (exact downstream alignment: 2 frames x 2 cams x 16 patches)
        self.q_frame_emb = nn.Parameter(torch.empty(1, 2, 1, 1, self.in_dim))
        self.q_cam_emb = nn.Parameter(torch.empty(1, 1, NUM_CAMERAS, 1, self.in_dim))
        self.q_spatial_emb = nn.Parameter(torch.empty(1, 1, 1, NUM_PATCHES_4X4, self.in_dim))

        # Factorized Memory embeddings (camera + 4x4 spatial + continuous rel_time; ZERO candidate-index emb!)
        self.m_cam_emb = nn.Parameter(torch.empty(1, 1, NUM_CAMERAS, 1, self.in_dim))
        self.m_spatial_emb = nn.Parameter(torch.empty(1, 1, 1, NUM_PATCHES_4X4, self.in_dim))
        self.m_rel_time_emb = ContinuousRelTimeEmbedding(embed_dim=self.in_dim, n_freqs=8)

        for p in (self.q_frame_emb, self.q_cam_emb, self.q_spatial_emb, self.m_cam_emb, self.m_spatial_emb):
            nn.init.normal_(p, mean=0.0, std=0.02)

        # Input LayerNorms (matching downstream `query_in_norm` & `demo_in_norm`, stabilizing z_ctx/z_op scale)
        self.q_in_norm = nn.LayerNorm(self.in_dim)
        self.m_in_norm = nn.LayerNorm(self.in_dim)

        # Strictly bias-free learnable QKV projections + per-head QK-RMSNorm
        self.w_q = nn.Linear(self.in_dim, self.reader_dim, bias=False)
        self.w_k = nn.Linear(self.in_dim, self.reader_dim, bias=False)
        self.w_v = nn.Linear(self.in_dim, self.reader_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=rms_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=rms_eps)

        # Combine 2 query-frame readouts per spatial cell -> (B, 32, reader_dim)
        self.out_proj = nn.Linear(2 * self.reader_dim, self.reader_dim, bias=False)

        for lin in (self.w_q, self.w_k, self.w_v, self.out_proj):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
        nn.init.ones_(self.q_norm.weight)
        nn.init.ones_(self.k_norm.weight)

    def forward(
        self,
        query_2f: torch.Tensor,
        z_demo: torch.Tensor,
        demo_rel_time: torch.Tensor,
        *,
        cand_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            query_2f     : `(B, 2, 2, 16, 768)` causal 2-frame frozen DINO query.
            z_demo       : `(B, K, 32, 768)` full candidate chunk representations (K=4).
            demo_rel_time: `(B, K)` continuous relative time in `[0, 1]`.
            cand_mask    : optional `(B, K)` bool mask where `True` = MASK OUT (ignore) candidate.
            need_weights : if True, return per-head attention probs `(B, H, 64, K*32)` in fp32.
        Returns:
            r_cell       : `(B, 32, reader_dim)` spatially aligned conditional readout.
            attn_probs   : optional `(B, H, 64, K*32)` fp32 attention probabilities.
        """
        B, F_q, C, P, D = query_2f.shape
        assert F_q == 2 and C == NUM_CAMERAS and P == NUM_PATCHES_4X4 and D == self.in_dim
        K = z_demo.shape[1]
        S = NUM_SPATIAL_TOKENS  # 32

        # 1. Embed & normalize Query (B, 64, 768)
        q_emb = (
            query_2f.float()
            + self.q_frame_emb
            + self.q_cam_emb
            + self.q_spatial_emb
        ).reshape(B, 2 * S, D)
        q_in = self.q_in_norm(q_emb)

        # 2. Embed & normalize Memory (B, K*32, 768) — strictly permutation-equivariant in K!
        rt_emb = self.m_rel_time_emb(demo_rel_time)  # (B, K, 768)
        m_cell_pos = (self.m_cam_emb + self.m_spatial_emb).reshape(1, 1, S, D)
        m_emb = (z_demo.float() + m_cell_pos + rt_emb.unsqueeze(2)).reshape(B, K * S, D)
        m_in = self.m_in_norm(m_emb)

        # 3. Single-layer 4-head bias-free QKV + per-head QK-RMSNorm
        q = self.w_q(q_in).view(B, 2 * S, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, 64, dh)
        k = self.w_k(m_in).view(B, K * S, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, K*32, dh)
        v = self.w_v(m_in).view(B, K * S, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, K*32, dh)

        q = self.q_norm(q)
        k = self.k_norm(k)

        tok_mask: Optional[torch.Tensor] = None
        if cand_mask is not None:
            # cand_mask: True = ignore -> expand to (B, K*32)
            tok_mask = cand_mask[:, :, None].expand(B, K, S).reshape(B, K * S)

        if not need_weights:
            sdpa_mask = (~tok_mask)[:, None, None, :] if tok_mask is not None else None
            if q.is_cuda:
                # PyTorch 2.8 cuDNN FlashAttention (bf16) when no arbitrary bool mask blocks it,
                # falling back gracefully in priority order if mask requires efficient/math.
                q_bf, k_bf, v_bf = q.bfloat16(), k.bfloat16(), v.bfloat16()
                with sdpa_kernel(_SDP_BACKENDS, set_priority=True):
                    r = F.scaled_dot_product_attention(q_bf, k_bf, v_bf, attn_mask=sdpa_mask, dropout_p=0.0)
                r = r.float()
            else:
                r = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, dropout_p=0.0)
            attn_probs = None
        else:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale  # (B, H, 64, K*32)
            if tok_mask is not None:
                scores = scores.masked_fill(tok_mask[:, None, None, :], float("-inf"))
            attn_probs = F.softmax(scores, dim=-1)
            r = torch.matmul(attn_probs, v.float())

        # Reshape (B, H, 64, dh) -> (B, 2, 32, reader_dim) -> concat frames -> (B, 32, reader_dim)
        r = r.transpose(1, 2).contiguous().view(B, 2, S, self.reader_dim)
        r_cat = torch.cat([r[:, 0], r[:, 1]], dim=-1)  # (B, 32, 2*reader_dim)
        r_cell = self.out_proj(r_cat)  # (B, 32, reader_dim)
        return r_cell, attn_probs


class D11SpatialFuturePredictor(nn.Module):
    """Per-cell FiLM Future Dynamic Predictor combining frozen `ctx_reuse` and Reader output `R_cell`."""

    def __init__(
        self,
        ctx_dim: int = OP_DIM,
        read_dim: int = D11_READER_DIM,
        out_dim: int = OP_DIM,
        hidden_dim: int = 512,
        num_cells: int = NUM_SPATIAL_TOKENS,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.c_proj = nn.Sequential(
            nn.LayerNorm(int(ctx_dim)),
            nn.Linear(int(ctx_dim), int(hidden_dim)),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.empty(1, int(num_cells), int(hidden_dim)))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        self.r_proj = nn.Sequential(
            nn.LayerNorm(int(read_dim)),
            nn.Linear(int(read_dim), int(hidden_dim)),
            nn.GELU(),
        )
        self.r_global = nn.Linear(int(hidden_dim), int(hidden_dim))
        self.film = nn.Linear(int(hidden_dim), 2 * int(hidden_dim))
        self.head = nn.Sequential(
            nn.LayerNorm(int(hidden_dim)),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.LayerNorm(int(hidden_dim)),
            nn.Linear(int(hidden_dim), int(out_dim)),
        )

    def forward(self, ctx_tok: torch.Tensor, r_cell: torch.Tensor) -> torch.Tensor:
        """Args: `ctx_tok (B, 32, 384)`, `r_cell (B, 32, 384)` -> `(B, 32, 384)`."""
        hc = self.c_proj(ctx_tok.float()) + self.pos_emb
        hr_loc = self.r_proj(r_cell.float())
        hr = hr_loc + self.r_global(hr_loc.mean(dim=1, keepdim=True))
        gamma, beta = self.film(hr).chunk(2, dim=-1)
        h = hc * (1.0 + 0.5 * torch.tanh(gamma)) + beta + 0.5 * hr
        return self.head(h)


class DetachedQueryOnlyProbe(nn.Module):
    """Detached diagnostic Query-only baseline predicting `tgt_reuse` strictly from `query_2f`.

    Receives ONLY `query_2f.detach()` and `ctx_reuse.detach()`: ZERO gradient ever touches
    Encoder, Reader, or FuturePredictor! Used purely for anti-shortcut auditing.
    """

    def __init__(self, in_dim: int = DINO_DIM, out_dim: int = OP_DIM, hidden_dim: int = 384):
        super().__init__()
        self.pos_emb = nn.Parameter(torch.empty(1, NUM_SPATIAL_TOKENS, int(hidden_dim)))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        self.net = nn.Sequential(
            nn.LayerNorm(2 * int(in_dim)),
            nn.Linear(2 * int(in_dim), int(hidden_dim)),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(int(hidden_dim)),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(out_dim)),
        )

    def forward(self, query_2f: torch.Tensor) -> torch.Tensor:
        # query_2f: (B, 2, 2, 16, 768) -> per spatial cell concat [f0, f1] -> (B, 32, 1536)
        B = query_2f.shape[0]
        q = query_2f.detach().float().reshape(B, 2, NUM_SPATIAL_TOKENS, DINO_DIM)
        q_cat = torch.cat([q[:, 0], q[:, 1]], dim=-1)
        h = self.net(q_cat) + self.pos_emb
        return self.head(h)


class D11CompositionalReuseModule(nn.Module):
    """Complete D11 Context-Conditioned Compositional Reuse Module (discarded at export!)."""

    def __init__(
        self,
        *,
        pool_mode: str = "trajectory_group",
        reader_dim: int = D11_READER_DIM,
        reader_heads: int = D11_READER_HEADS,
        hidden_dim: int = 512,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        bg_loss_floor: float = 0.10,
        dropout: float = 0.05,
    ):
        super().__init__()
        assert pool_mode in ("independent", "trajectory_group"), f"Invalid pool_mode={pool_mode!r}"
        self.pool_mode = str(pool_mode)
        self.top_k_active_cells = int(top_k_active_cells)
        self.bg_loss_floor = float(bg_loss_floor)

        self.reader = D11ConditionalReuseReader(
            in_dim=DINO_DIM,
            reader_dim=int(reader_dim),
            num_heads=int(reader_heads),
        )
        self.forward_pred = D11SpatialFuturePredictor(
            ctx_dim=OP_DIM,
            read_dim=int(reader_dim),
            out_dim=OP_DIM,
            hidden_dim=int(hidden_dim),
            num_cells=NUM_SPATIAL_TOKENS,
            dropout=float(dropout),
        )
        self.q_only_probe = DetachedQueryOnlyProbe(in_dim=DINO_DIM, out_dim=OP_DIM, hidden_dim=384)

    def weighted_pred_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        cell_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Saliency-weighted per-cell MSE + 0.25*(1 - cos) over all 32 cells `(B, 32, 384)`."""
        p = pred.float()
        t = target.float()
        mse = (p - t).square().mean(dim=-1)  # (B, 32)
        cos = F.cosine_similarity(p, t, dim=-1, eps=1e-6)  # (B, 32)
        per_cell = mse + 0.25 * (1.0 - cos)
        w = cell_weights / cell_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return (per_cell * w).sum(dim=-1)  # (B,)

    @staticmethod
    def _compute_r2(
        pred: torch.Tensor,
        target: torch.Tensor,
        is_top8: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        p = pred.detach().float()
        t = target.detach().float()
        var_all = (t - t.mean(dim=(0, 1), keepdim=True)).square().mean().clamp_min(1e-8)
        r2_all = 1.0 - (p - t).square().mean() / var_all
        p8 = p[is_top8]
        t8 = t[is_top8]
        var_8 = (t8 - t8.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
        r2_top8 = 1.0 - (p8 - t8).square().mean() / var_8
        return r2_all, r2_top8

    @torch.no_grad()
    def _compute_attention_diagnostics(
        self,
        attn_probs: torch.Tensor,  # (B, H, 64, K*32)
        pool_idx: torch.Tensor,    # (B, K)
        pos_slot: torch.Tensor,    # (B,)
        rel_time: torch.Tensor,    # (B,)
        vis_sim_mat: torch.Tensor, # (B, B)
        fg_w_all: torch.Tensor,    # (B, 32)
    ) -> Dict[str, Any]:
        B, H, Lq, Lm = attn_probs.shape
        K = pool_idx.shape[1]
        S = NUM_SPATIAL_TOKENS
        dev = attn_probs.device

        # 1. Per-head token-level entropy & chunk-level entropy
        tok_ent_h = -(attn_probs * attn_probs.clamp_min(1e-12).log()).sum(dim=-1).mean(dim=(0, 2))  # (H,)
        # Aggregate mass per candidate chunk: (B, H, 64, K, 32) -> (B, H, 64, K)
        cand_w_h = attn_probs.view(B, H, Lq, K, S).sum(dim=-1)  # (B, H, 64, K)
        cand_ent_h = -(cand_w_h * cand_w_h.clamp_min(1e-12).log()).sum(dim=-1).mean(dim=(0, 2))  # (H,)
        cand_w_mean = cand_w_h.mean(dim=(1, 2))  # (B, K) averaged across heads & query tokens

        # 2. Candidate utilization: positive donor, earlier/later chunks, effective #candidates
        row_ar = torch.arange(B, device=dev)
        pos_mass_h = cand_w_h[row_ar, :, :, pos_slot].mean(dim=(0, 2))  # (H,)
        pos_mass = float(cand_w_mean[row_ar, pos_slot].mean().item())
        top1_is_pos = float((cand_w_mean.argmax(dim=-1) == pos_slot).float().mean().item())

        # Relative time of each pool candidate vs positive donor's relative time
        rt_pool = rel_time[pool_idx]  # (B, K)
        rt_pos = rt_pool[row_ar, pos_slot][:, None]  # (B, 1)
        is_pos_m = F.one_hot(pos_slot, num_classes=K).bool()
        is_hist_m = (~is_pos_m) & (rt_pool <= rt_pos)
        is_fut_m = (~is_pos_m) & (rt_pool > rt_pos)
        hist_mass = float((cand_w_mean * is_hist_m.float()).sum(dim=-1).mean().item())
        fut_mass = float((cand_w_mean * is_fut_m.float()).sum(dim=-1).mean().item())
        eff_cands = float(torch.exp(-(cand_w_mean * cand_w_mean.clamp_min(1e-12).log()).sum(dim=-1)).mean().item())

        # 3. Position bias across slots 0..3 (must be ~0.25 each!)
        slot_means = [round(float(cand_w_mean[:, s].mean().item()), 4) for s in range(K)]
        pos_bias_max_dev = float(max(abs(x - 1.0 / K) for x in slot_means))

        # 4. Foreground vs Background spatial attention ratio (active top-8 cells of each candidate!)
        cand_fg = fg_w_all[pool_idx]  # (B, K, 32)
        _, top8_fg = torch.topk(cand_fg, k=8, dim=-1)
        is_fg8 = torch.zeros_like(cand_fg, dtype=torch.bool).scatter_(2, top8_fg, True)  # (B, K, 32)
        tok_w_mean = attn_probs.mean(dim=(1, 2)).view(B, K, S)  # (B, K, 32), sum over K*S = 1
        fg_mass = float(tok_w_mean[is_fg8].sum().item() / max(B, 1))
        bg_mass = float(tok_w_mean[~is_fg8].sum().item() / max(B, 1))
        # Per-cell lift: (fg_mass / (K*8)) / (bg_mass / (K*24)) = 3 * fg_mass / bg_mass
        fg_bg_lift = float(3.0 * fg_mass / max(bg_mass, 1e-8))

        # 5. Background similarity correlation: corr(cand_w, vis_sim(q, cand)) across non-pos or all
        cand_vsim = vis_sim_mat[row_ar[:, None], pool_idx]  # (B, K)
        cw_c = cand_w_mean - cand_w_mean.mean(dim=-1, keepdim=True)
        vs_c = cand_vsim - cand_vsim.mean(dim=-1, keepdim=True)
        bg_corr = float(
            ((cw_c * vs_c).sum(dim=-1) / (cw_c.norm(dim=-1) * vs_c.norm(dim=-1)).clamp_min(1e-6)).mean().item()
        )

        return {
            "tok_ent_per_head": [round(float(x), 4) for x in tok_ent_h.tolist()],
            "cand_ent_per_head": [round(float(x), 4) for x in cand_ent_h.tolist()],
            "pos_mass_per_head": [round(float(x), 4) for x in pos_mass_h.tolist()],
            "pos_mass": round(pos_mass, 4),
            "hist_mass": round(hist_mass, 4),
            "fut_mass": round(fut_mass, 4),
            "top1_is_pos": round(top1_is_pos, 4),
            "eff_num_cands": round(eff_cands, 4),
            "slot_means": slot_means,
            "pos_bias_max_dev": round(pos_bias_max_dev, 4),
            "fg_mass": round(fg_mass, 4),
            "fg_bg_lift": round(fg_bg_lift, 4),
            "bg_vis_sim_corr": round(bg_corr, 4),
        }

    def forward_loss(
        self,
        *,
        b_curr: torch.Tensor,
        query_2f: torch.Tensor,
        z0_curr: torch.Tensor,
        clip_curr: torch.Tensor,
        ctx_reuse: torch.Tensor,
        tgt_reuse: torch.Tensor,
        ep_ids: torch.Tensor,
        rel_time: torch.Tensor,
        quartile_id: torch.Tensor,
        null_weight: float = 0.25,
        perm_seed: Optional[int] = None,
        compute_full_audit: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Compute D11 Compositional Reuse loss (`L_pred + null_weight * L_null`) + anti-shortcut stats."""
        B = b_curr.shape[0]
        dev = b_curr.device
        rt = rel_time.to(device=dev, dtype=torch.float32)

        # Saliency weights from D3's exact future dynamic target (focusing loss on active dynamic cells)
        gate, _, is_top8, _ = compute_self_supervised_saliency(
            tgt_reuse, top_k=self.top_k_active_cells, bg_floor=self.bg_loss_floor
        )

        # Build strictly matched Arm A & Arm B pools using frozen E0 on clip_curr (ZERO clip_fut!)
        pools = build_dual_arm_pools(
            z0_curr=z0_curr,
            clip_curr=clip_curr,
            ep_ids=ep_ids,
            rel_time=rt,
            quartile_id=quartile_id,
            perm_seed=perm_seed,
        )
        active_pool = pools["pool_group"] if self.pool_mode == "trajectory_group" else pools["pool_indep"]
        alt_pool = pools["pool_indep"] if self.pool_mode == "trajectory_group" else pools["pool_group"]

        # Gather full 4 x 32 x 768 candidate representations (differentiable through b_curr!)
        b_f = b_curr.float()
        z_demo = b_f[active_pool]       # (B, 4, 32, 768)
        rt_demo = rt[active_pool]       # (B, 4)

        # 1. Main Conditional Reuse prediction
        r_cell, attn_probs = self.reader(
            query_2f, z_demo, rt_demo, need_weights=compute_full_audit
        )
        pred_main = self.forward_pred(ctx_reuse, r_cell)
        l_main = self.weighted_pred_loss(pred_main, tgt_reuse, gate).mean()

        # 2. Calibrated Null-Donor baseline (updates ONLY forward_pred; ZERO grad to Encoder/Reader!)
        pred_null = self.forward_pred(ctx_reuse.detach(), torch.zeros_like(r_cell))
        l_null = self.weighted_pred_loss(pred_null, tgt_reuse, gate).mean()

        # 3. Detached Query-only diagnostic probe (stepped by separate optimizer; NEVER added to main loss!)
        pred_qonly = self.q_only_probe(query_2f.detach())
        l_qonly = self.weighted_pred_loss(pred_qonly, tgt_reuse.detach(), gate).mean()

        total = l_main + float(null_weight) * l_null

        # Anti-shortcut & ablation metrics (no-grad)
        with torch.no_grad():
            r2_main_all, r2_main_top8 = self._compute_r2(pred_main, tgt_reuse, is_top8)
            r2_null_all, r2_null_top8 = self._compute_r2(pred_null, tgt_reuse, is_top8)
            r2_qonly_all, r2_qonly_top8 = self._compute_r2(pred_qonly, tgt_reuse, is_top8)

            stats: Dict[str, Any] = {
                "reuse_total": total.detach(),
                "reuse_main": l_main.detach(),
                "reuse_null": l_null.detach(),
                "reuse_qonly": l_qonly.detach(),
                "qonly_loss_tensor": l_qonly,
                "reuse_gain_over_null": (l_null - l_main).detach(),
                "reuse_gain_over_qonly": (l_qonly - l_main).detach(),
                "r2_main_all32": r2_main_all,
                "r2_main_top8": r2_main_top8,
                "r2_null_all32": r2_null_all,
                "r2_null_top8": r2_null_top8,
                "r2_qonly_all32": r2_qonly_all,
                "r2_qonly_top8": r2_qonly_top8,
            }

            if compute_full_audit:
                b_det = b_f.detach()
                pos_slot = pools["pos_slot_in_pool"]
                K = active_pool.shape[1]
                row_ar = torch.arange(B, device=dev)

                # (a) Shuffled Pool (4 random distinct episodes != q_ep)
                sh_pool = pools["pool_shuffled"]
                r_sh, _ = self.reader(query_2f, b_det[sh_pool], rt[sh_pool], need_weights=False)
                pred_sh = self.forward_pred(ctx_reuse, r_sh)
                l_sh = self.weighted_pred_loss(pred_sh, tgt_reuse, gate).mean()
                r2_sh_all, r2_sh_top8 = self._compute_r2(pred_sh, tgt_reuse, is_top8)

                # (b) Alternate Arm Pool (Group vs Independent net gain on identical queries!)
                r_alt, _ = self.reader(query_2f, b_det[alt_pool], rt[alt_pool], need_weights=False)
                pred_alt = self.forward_pred(ctx_reuse, r_alt)
                l_alt = self.weighted_pred_loss(pred_alt, tgt_reuse, gate).mean()
                r2_alt_all, r2_alt_top8 = self._compute_r2(pred_alt, tgt_reuse, is_top8)

                # (c) Remove current compatible donor j* (mask out pos_slot)
                mask_no_pos = F.one_hot(pos_slot, num_classes=K).bool()
                r_no_pos, _ = self.reader(query_2f, b_det[active_pool], rt_demo, cand_mask=mask_no_pos)
                pred_no_pos = self.forward_pred(ctx_reuse, r_no_pos)
                l_no_pos = self.weighted_pred_loss(pred_no_pos, tgt_reuse, gate).mean()
                r2_no_pos_all, r2_no_pos_top8 = self._compute_r2(pred_no_pos, tgt_reuse, is_top8)

                # (d) Remove 3 siblings/extra candidates (keep ONLY positive donor j*)
                mask_only_pos = ~mask_no_pos
                r_only_pos, _ = self.reader(query_2f, b_det[active_pool], rt_demo, cand_mask=mask_only_pos)
                pred_only_pos = self.forward_pred(ctx_reuse, r_only_pos)
                l_only_pos = self.weighted_pred_loss(pred_only_pos, tgt_reuse, gate).mean()
                r2_only_pos_all, r2_only_pos_top8 = self._compute_r2(pred_only_pos, tgt_reuse, is_top8)

                # (e) Replace later/future candidate(s) (rel_time > rel_time(j*)) with shuffled chunks
                rt_pos = rt_demo[row_ar, pos_slot][:, None]
                is_fut = (~mask_no_pos) & (rt_demo > rt_pos)
                rep_pool = torch.where(is_fut, sh_pool, active_pool)
                rep_rt = torch.where(is_fut, rt[sh_pool], rt_demo)
                r_rep_fut, _ = self.reader(query_2f, b_det[rep_pool], rep_rt)
                pred_rep_fut = self.forward_pred(ctx_reuse, r_rep_fut)
                l_rep_fut = self.weighted_pred_loss(pred_rep_fut, tgt_reuse, gate).mean()
                r2_rep_fut_all, r2_rep_fut_top8 = self._compute_r2(pred_rep_fut, tgt_reuse, is_top8)

                # Group vs Indep net gain (positive = Trajectory-Group beats Independent-Pool!)
                if self.pool_mode == "trajectory_group":
                    l_group, l_indep = l_main, l_alt
                    r2_group_8, r2_indep_8 = r2_main_top8, r2_alt_top8
                else:
                    l_group, l_indep = l_alt, l_main
                    r2_group_8, r2_indep_8 = r2_alt_top8, r2_main_top8

                assert attn_probs is not None
                attn_diag = self._compute_attention_diagnostics(
                    attn_probs, active_pool, pos_slot, rt, pools["vis_sim_mat"], pools["fg_w_all"]
                )

                stats["audit"] = {
                    "loss_correct": round(float(l_main.item()), 5),
                    "loss_shuffled": round(float(l_sh.item()), 5),
                    "loss_null": round(float(l_null.item()), 5),
                    "loss_qonly": round(float(l_qonly.item()), 5),
                    "loss_no_pos_donor": round(float(l_no_pos.item()), 5),
                    "loss_only_pos_donor": round(float(l_only_pos.item()), 5),
                    "loss_replace_future": round(float(l_rep_fut.item()), 5),
                    "loss_group_pool": round(float(l_group.item()), 5),
                    "loss_indep_pool": round(float(l_indep.item()), 5),
                    "gain_vs_shuffled": round(float((l_sh - l_main).item()), 5),
                    "gain_vs_null": round(float((l_null - l_main).item()), 5),
                    "gain_vs_qonly": round(float((l_qonly - l_main).item()), 5),
                    "delta_remove_pos_donor": round(float((l_no_pos - l_main).item()), 5),
                    "delta_remove_siblings": round(float((l_only_pos - l_main).item()), 5),
                    "delta_replace_future": round(float((l_rep_fut - l_main).item()), 5),
                    "group_vs_indep_loss_gain": round(float((l_indep - l_group).item()), 5),
                    "group_vs_indep_r2_top8_gain": round(float((r2_group_8 - r2_indep_8).item()), 5),
                    "r2_correct_all32": round(float(r2_main_all.item()), 4),
                    "r2_correct_top8": round(float(r2_main_top8.item()), 4),
                    "r2_shuffled_all32": round(float(r2_sh_all.item()), 4),
                    "r2_shuffled_top8": round(float(r2_sh_top8.item()), 4),
                    "r2_null_all32": round(float(r2_null_all.item()), 4),
                    "r2_null_top8": round(float(r2_null_top8.item()), 4),
                    "r2_qonly_all32": round(float(r2_qonly_all.item()), 4),
                    "r2_qonly_top8": round(float(r2_qonly_top8.item()), 4),
                    "r2_no_pos_top8": round(float(r2_no_pos_top8.item()), 4),
                    "r2_only_pos_top8": round(float(r2_only_pos_top8.item()), 4),
                    "r2_replace_future_top8": round(float(r2_rep_fut_top8.item()), 4),
                    "frac_queries_with_future_cand": round(float(is_fut.any(dim=-1).float().mean().item()), 4),
                    "attn": attn_diag,
                    "dist_match": pools["dist_audit"],
                }

        return total, stats


class D11BehaviorModel(D2BehaviorModel):
    """D11 Model: Locked 42.57M Encoder + D3 LAM + Frozen Anchor E0 + Conditional Compositional Reuse."""

    def __init__(
        self,
        *,
        pool_mode: str = "trajectory_group",
        reader_dim: int = D11_READER_DIM,
        reader_heads: int = D11_READER_HEADS,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        bg_loss_floor: float = 0.10,
        init_seed: int = 42,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        state_dim: int = STATE_DIM,
        static_alpha: float = STATIC_ALPHA,
        dropout: float = ENC_DROPOUT,
    ):
        super().__init__(
            init_seed=init_seed,
            num_st_layers=num_st_layers,
            state_dim=state_dim,
            static_alpha=static_alpha,
            dropout=dropout,
        )
        self.pool_mode = str(pool_mode)
        self.reader_dim = int(reader_dim)
        self.reader_heads = int(reader_heads)
        self.top_k_active_cells = int(top_k_active_cells)
        self.bg_loss_floor = float(bg_loss_floor)

        # Replace D2's reuse_module with D11's lightweight Conditional Compositional Reuse module
        self.reuse_module = D11CompositionalReuseModule(
            pool_mode=self.pool_mode,
            reader_dim=self.reader_dim,
            reader_heads=self.reader_heads,
            hidden_dim=512,
            top_k_active_cells=self.top_k_active_cells,
            bg_loss_floor=self.bg_loss_floor,
            dropout=0.05,
        )

    def forward(
        self,
        *,
        clip_curr: torch.Tensor,
        query_2f: torch.Tensor,
        clip_fut: torch.Tensor,
        clip_neg: torch.Tensor,
        ep_ids: torch.Tensor,
        rel_time: torch.Tensor,
        quartile_id: torch.Tensor,
        w_lam: float,
        w_reuse: float,
        reuse_active: bool,
        w_anchor: float,
        w_reg: float,
        perm_seed: Optional[int] = None,
        compute_full_audit: bool = False,
    ) -> Dict[str, Any]:
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        if clip_curr.is_cuda:
            with sdpa_kernel(_SDP_BACKENDS, set_priority=True), amp_ctx:
                b_curr = self.encode_local_behavior(clip_curr, None)
        else:
            with amp_ctx:
                b_curr = self.encode_local_behavior(clip_curr, None)
        self._last_b_curr = b_curr

        z_op_local = self.extract_z_op(b_curr).float()
        zero = z_op_local.new_zeros(())

        # 1. Exact D3 LAM self-prediction branch
        if w_lam > 0.0:
            raw_lam, lam_stats = self.compute_lam_loss(
                b_curr, clip_curr, None, clip_fut, None, clip_neg, None, n_rev=48
            )
            weighted_lam = float(w_lam) * raw_lam
        else:
            raw_lam = zero
            weighted_lam = zero
            lam_stats = {"lam_state_tcn": zero, "lam_end_nce": zero, "lam_future": zero}

        # 2. D11 Context-Conditioned Compositional Reuse + Frozen Anchor E0
        raw_reu = zero
        weighted_reu = zero
        raw_anc = zero
        weighted_anc = zero
        raw_reg = zero
        weighted_reg = zero
        reu_stats: Dict[str, Any] = {}

        if reuse_active or w_anchor > 0.0:
            assert bool(self.anchor_frozen_ready.item()), "Fixed Anchor E0 must be frozen before Reuse/Anchor!"
            anc = self.encode_e38b_anchor_signals(clip_curr, None, clip_fut, None)
            z0_local = anc["z0_curr"]
            ctx_local = anc["ctx_reuse"]
            tgt_local = anc["tgt_reuse"]

            if reuse_active and w_reuse > 0.0:
                raw_reu, reu_stats = self.reuse_module.forward_loss(
                    b_curr=b_curr,
                    query_2f=query_2f,
                    z0_curr=z0_local,
                    clip_curr=clip_curr,
                    ctx_reuse=ctx_local,
                    tgt_reuse=tgt_local,
                    ep_ids=ep_ids,
                    rel_time=rel_time,
                    quartile_id=quartile_id,
                    null_weight=0.25,
                    perm_seed=perm_seed,
                    compute_full_audit=compute_full_audit,
                )
                weighted_reu = float(w_reuse) * raw_reu

            if w_anchor > 0.0:
                raw_anc = self.compute_anchor_loss(z_op_local, z0_local)
                weighted_anc = float(w_anchor) * raw_anc

        # 3. Exact D3 Anti-Collapse Regularization (keeps z_ctx & z_op healthy)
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
