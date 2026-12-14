"""D2 Spatially-Anchored 32-Token DINO Behavior Encoder & E37/E38-B/E41 Self-Supervised Model.

Architecture:
  - `D2SpatialBehaviorEncoder` (~42.6M params):
      * Input : 4-frame stride-4 DINOv2 4x4 patch chunk `V` of shape `(B, L, 2, 16, 768)`, `L in [1, 4]`.
      * Embeddings: `in_norm (LN)` + factorized `temporal_pos_emb (4)` + `camera_emb (2)` + `spatial_pos_emb (16)`.
      * Stage A: 4-layer Pre-LN Spatio-Temporal Transformer over all `L * 32` (`<= 128`) tokens
                 (full space-time & cross-camera attention with strict frame padding mask).
      * Stage B: Spatial-Anchored Temporal Aggregation — for each of the 32 spatial cells `(cam, y, x)`,
                 a dedicated spatial anchor query aggregates its `L` temporal frames via Pre-LN cross-attention + FFN.
      * Stage C: 1-layer Pre-LN Spatial Refinement Transformer across the 32 spatial tokens + `out_norm (LN)`.
      * Output : `(B, 32, 768)` organized as `[z_ctx (384D), z_op (384D)]` per token.

  - `D2BehaviorModel` (strictly in DINO feature space — ZERO CLIP E0, ZERO external teacher):
      * Stage 1 (`0 -> 4K`): E37 Self-Generated Latent Dynamics LAM Bootstrap
        (InternalStateEncoder TCN + 4-step transitions + forward-backward reversal + future latent dynamics).
      * Fixed Anchor `E0`: Permanently frozen copy of Stage-1 EMA encoder (verified via SHA-256).
      * Stage 2-3 (`4K -> 16K`):
          - `dino32_base`     : Reuse OFF (continuous Base LAM).
          - `dino32_e38b`     : E38-B Future Dynamic Target `y_t = sg[E_0(V_{t+16}) - 0.5 E_0(S(V_{t+16}))]`
                                + E38-B Reuse Predictor & Global Router (`K=16`) + Fixed Anchor `E0`.
          - `dino32_e38b_e41` : Exact same E38-B Reuse + Global Router (`K=8`, NO hard task mask;
                                Task-Stratified Sampling handled purely in the data loader).
      * Metric Loss strictly OFF, Dynamic Input OFF, Cycle/Equiv OFF, zero extra supervision heads.
"""

from __future__ import annotations

import copy
import hashlib
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from e5.bpp_compat import import_bpp_components
from e5.train import seed_everything
from e16.video_relations import compute_vicreg_loss
from e37.model import LatentStateDynamicsPredictor, ddp_all_gather_no_grad, ddp_all_gather_with_grad

from . import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    ENC_DROPOUT,
    ENC_FFN_DIM,
    ENC_NUM_HEADS,
    ENC_NUM_ST_LAYERS,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
)

_BPP = import_bpp_components()
bpp_init_weights = _BPP["init_weights"]


def module_sha256(module: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode("utf-8"))
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def make_static_twin_p4x4(
    clip: torch.Tensor, pad: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Construct Static-Twin `S(V)` for 4x4 patch clip `(B, L, 2, 16, 768)` by repeating frame 0."""
    static = clip[:, :1, :, :, :].expand_as(clip).clone()
    if pad is not None and pad.any():
        static = static.masked_fill(pad[:, :, None, None, None], 0.0)
    return static


class TemporalAnchorAggregator(nn.Module):
    """Spatially-anchored temporal cross-attention block: aggregates `L` frames -> 1 token per spatial cell."""

    def __init__(
        self,
        embed_dim: int = DINO_DIM,
        num_heads: int = ENC_NUM_HEADS,
        ffn_dim: int = ENC_FFN_DIM,
        dropout: float = ENC_DROPOUT,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)

        self.norm_q = nn.LayerNorm(self.embed_dim)
        self.norm_kv = nn.LayerNorm(self.embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            dropout=float(dropout),
            batch_first=True,
        )
        self.drop1 = nn.Dropout(float(dropout))

        self.norm_ff = nn.LayerNorm(self.embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.embed_dim, int(ffn_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(ffn_dim), self.embed_dim),
            nn.Dropout(float(dropout)),
        )

    def forward(
        self,
        query: torch.Tensor,
        kv: torch.Tensor,
        *,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            query: `(B * S, 1, D)` spatial anchor query for each `(batch, spatial_cell)`.
            kv   : `(B * S, L, D)` temporal sequence of `L` frames at that exact spatial cell.
            key_padding_mask: optional `(B * S, L)` bool mask (`True` = padded frame).
        Returns:
            out  : `(B * S, 1, D)` temporally aggregated spatial token.
        """
        q_n = self.norm_q(query)
        kv_n = self.norm_kv(kv)
        attn_out, _ = self.cross_attn(
            q_n,
            kv_n,
            kv_n,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = query + self.drop1(attn_out)
        x = x + self.ffn(self.norm_ff(x))
        return x


class D2SpatialBehaviorEncoder(nn.Module):
    """Spatially-anchored 32-token DINO Behavior Encoder outputting `(B, 32, 768)` (`[z_ctx, z_op]`)."""

    def __init__(
        self,
        *,
        embed_dim: int = DINO_DIM,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        num_heads: int = ENC_NUM_HEADS,
        ffn_dim: int = ENC_FFN_DIM,
        max_frames: int = CHUNK_FRAMES_S4,
        num_cameras: int = NUM_CAMERAS,
        num_patches: int = NUM_PATCHES_4X4,
        dropout: float = ENC_DROPOUT,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_st_layers = int(num_st_layers)
        self.num_heads = int(num_heads)
        self.ffn_dim = int(ffn_dim)
        self.max_frames = int(max_frames)
        self.num_cameras = int(num_cameras)
        self.num_patches = int(num_patches)
        self.num_spatial_tokens = self.num_cameras * self.num_patches  # 32

        self.in_norm = nn.LayerNorm(self.embed_dim)
        # Factorized Temporal + Camera ID + 4x4 Spatial Position embeddings
        self.temporal_pos_emb = nn.Parameter(
            torch.zeros(1, self.max_frames, 1, 1, self.embed_dim)
        )
        self.camera_emb = nn.Parameter(
            torch.zeros(1, 1, self.num_cameras, 1, self.embed_dim)
        )
        self.spatial_pos_emb = nn.Parameter(
            torch.zeros(1, 1, 1, self.num_patches, self.embed_dim)
        )
        # Spatial anchor query per cell `(cam, y, x)` for 4-frame temporal aggregation
        self.spatial_anchor_query = nn.Parameter(
            torch.zeros(1, self.num_spatial_tokens, self.embed_dim)
        )

        # Stage A: 4-layer Pre-LN Spatio-Temporal Transformer over (L * 32) patch tokens
        st_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=self.num_heads,
            dim_feedforward=self.ffn_dim,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.st_transformer = nn.TransformerEncoder(
            encoder_layer=st_layer,
            num_layers=self.num_st_layers,
            enable_nested_tensor=False,
        )

        # Stage B: Per-spatial-cell Temporal Aggregation (4 frames -> 1 token per spatial cell)
        self.temporal_pool = TemporalAnchorAggregator(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            ffn_dim=self.ffn_dim,
            dropout=float(dropout),
        )

        # Stage C: 1-layer Spatial Refinement Transformer across the 32 spatial tokens
        self.spatial_refine = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=self.num_heads,
            dim_feedforward=self.ffn_dim,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.out_norm = nn.LayerNorm(self.embed_dim)
        self.init_weights()

    def init_weights(self) -> None:
        self.in_norm.apply(bpp_init_weights)
        self.st_transformer.apply(bpp_init_weights)
        for m in self.temporal_pool.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.MultiheadAttention):
                for name in ("in_proj_weight", "q_proj_weight", "k_proj_weight", "v_proj_weight"):
                    w = getattr(m, name, None)
                    if w is not None:
                        nn.init.normal_(w, mean=0.0, std=0.02)
                for name in ("in_proj_bias", "bias_k", "bias_v"):
                    b = getattr(m, name, None)
                    if b is not None:
                        nn.init.zeros_(b)
                nn.init.normal_(m.out_proj.weight, mean=0.0, std=0.02)
                if m.out_proj.bias is not None:
                    nn.init.zeros_(m.out_proj.bias)
        self.spatial_refine.apply(bpp_init_weights)
        self.out_norm.apply(bpp_init_weights)
        nn.init.normal_(self.temporal_pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.camera_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.spatial_pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.spatial_anchor_query, mean=0.0, std=0.02)

    def forward(
        self,
        clip_patches: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            clip_patches: `(B, L, 2, 16, 768)` DINOv2 4x4 patch chunk (`1 <= L <= 4`).
            clip_pad_mask: optional `(B, L)` bool mask (`True` = padded frame).
        Returns:
            b_t: `(B, 32, 768)` where `z_ctx = b_t[:, :, :384]` and `z_op = b_t[:, :, 384:]`.
        """
        if clip_patches.ndim != 5 or clip_patches.shape[2:] != (
            self.num_cameras,
            self.num_patches,
            self.embed_dim,
        ):
            raise ValueError(
                f"Expected clip_patches (B, L, {self.num_cameras}, {self.num_patches}, {self.embed_dim}), "
                f"got {tuple(clip_patches.shape)}"
            )
        B, L, C, P, D = clip_patches.shape
        S = C * P  # 32
        if L < 1 or L > self.max_frames:
            raise ValueError(f"Clip length L={L} out of range [1, {self.max_frames}]")

        x = self.in_norm(clip_patches)
        x = (
            x
            + self.temporal_pos_emb[:, :L, :, :, :]
            + self.camera_emb
            + self.spatial_pos_emb
        )

        st_pad_mask: Optional[torch.Tensor] = None
        tp_pad_mask: Optional[torch.Tensor] = None
        if clip_pad_mask is not None:
            pad_b = clip_pad_mask.to(device=x.device, dtype=torch.bool)
            if pad_b.shape != (B, L):
                raise ValueError(f"Expected clip_pad_mask ({B}, {L}), got {tuple(pad_b.shape)}")
            if pad_b.all(dim=-1).any():
                raise ValueError("clip_pad_mask contains a clip with zero valid frames")
            x = x.masked_fill(pad_b[:, :, None, None, None], 0.0)
            st_pad_mask = pad_b[:, :, None].expand(B, L, S).reshape(B, L * S)
            tp_pad_mask = pad_b[:, None, :].expand(B, S, L).reshape(B * S, L)

        # Stage A: Spatio-Temporal Transformer over (B, L*32, 768)
        st_seq = x.reshape(B, L * S, D)
        st_out = self.st_transformer(st_seq, src_key_padding_mask=st_pad_mask)

        # Stage B: Per-spatial-cell Temporal Aggregation (B*32, L, 768) -> (B, 32, 768)
        kv = st_out.reshape(B, L, S, D).permute(0, 2, 1, 3).reshape(B * S, L, D)
        cam_sp = (self.camera_emb + self.spatial_pos_emb).reshape(1, S, D)
        q_anchor = (self.spatial_anchor_query + cam_sp).expand(B, S, D).to(dtype=kv.dtype)
        q_flat = q_anchor.reshape(B * S, 1, D)
        pooled = self.temporal_pool(q_flat, kv, key_padding_mask=tp_pad_mask).reshape(B, S, D)

        # Stage C: Spatial Refinement across the 32 anchored tokens + out_norm
        refined = self.spatial_refine(pooled)
        return self.out_norm(refined)

    @torch.inference_mode()
    def encode_s4_episode_to_chunks(
        self,
        s4_feats: torch.Tensor,
        *,
        batch_chunks: int = 128,
        use_bf16: bool = True,
    ) -> torch.Tensor:
        """Encode one episode's `(L_s4, 2, 16, 768)` s4 frames -> `(M, 32, 768)` float32 on encoder device."""
        ln = int(s4_feats.shape[0])
        m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
        base = torch.arange(m, dtype=torch.long)[:, None] * CHUNK_FRAMES_S4 + torch.arange(
            CHUNK_FRAMES_S4, dtype=torch.long
        )[None, :]
        safe = base.clamp_max(ln - 1)
        dev = next(self.parameters()).device
        chunks_all = s4_feats[safe].to(device=dev, dtype=torch.float32)  # (M, 4, 2, 16, 768)
        amp_ctx = (
            torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
            if (use_bf16 and dev.type == "cuda")
            else torch.autocast(device_type="cpu", enabled=False)
        )
        outs = []
        for s in range(0, m, batch_chunks):
            e = min(s + batch_chunks, m)
            with amp_ctx:
                b_m = self.forward(chunks_all[s:e])
            outs.append(b_m.float())
        return torch.cat(outs, dim=0).contiguous()


class D2InternalStateEncoder(nn.Module):
    """Per-frame internal state encoder `S_theta(x_t) -> s_t in R^{256}` from `(..., 2, 16, 768)` patches."""

    def __init__(
        self,
        in_dim: int = DINO_DIM,
        patch_proj_dim: int = 64,
        hidden_dim: int = 512,
        state_dim: int = STATE_DIM,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.patch_proj_dim = int(patch_proj_dim)
        self.state_dim = int(state_dim)
        self.patch_proj = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, self.patch_proj_dim),
            nn.GELU(),
        )
        flat_dim = NUM_SPATIAL_TOKENS * self.patch_proj_dim  # 32 * 64 = 2048
        self.head = nn.Sequential(
            nn.LayerNorm(flat_dim),
            nn.Linear(flat_dim, int(hidden_dim)),
            nn.GELU(),
            nn.LayerNorm(int(hidden_dim)),
            nn.Linear(int(hidden_dim), self.state_dim),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode `(..., 2, 16, 768)` -> `(..., state_dim)`."""
        orig_shape = frames.shape[:-3]
        x = frames.float().reshape(-1, NUM_SPATIAL_TOKENS, self.in_dim)
        h = self.patch_proj(x).reshape(-1, NUM_SPATIAL_TOKENS * self.patch_proj_dim)
        return self.head(h).reshape(*orig_shape, self.state_dim)


class SpatialTokenProjector(nn.Module):
    """Spatial-preserving projector mapping `(B, 32, in_dim)` -> `(B, out_dim)` without parameter bloat."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 256,
        token_hidden: int = 64,
        num_tokens: int = NUM_SPATIAL_TOKENS,
        out_activation: bool = False,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.token_hidden = int(token_hidden)
        self.num_tokens = int(num_tokens)
        self.tok_proj = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, self.token_hidden),
            nn.GELU(),
        )
        flat_dim = self.num_tokens * self.token_hidden
        layers: list[nn.Module] = [nn.LayerNorm(flat_dim), nn.Linear(flat_dim, self.out_dim)]
        if out_activation:
            layers.extend([nn.GELU(), nn.LayerNorm(self.out_dim)])
        self.out_proj = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        h = self.tok_proj(x.float()).reshape(B, self.num_tokens * self.token_hidden)
        return self.out_proj(h)


class D2SpatialFuturePredictor(nn.Module):
    """E38-B FiLM Reuse Predictor operating across all 32 spatially-anchored `z_op` tokens `(B, 32, 384)`.

    Preserves the exact E38-B FiLM conditioning equation:
        `h = hc * (1.0 + 0.5 * tanh(gamma)) + beta + 0.5 * hd`
    while sharing weights across the 32 spatial cells + adding a pooled global donor summary so
    each spatial cell can predict cross-cell motion cleanly with ~3.1M parameters.
    """

    def __init__(
        self,
        tok_dim: int = OP_DIM,
        hidden_dim: int = 512,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.tok_dim = int(tok_dim)
        self.hidden_dim = int(hidden_dim)
        self.c_proj = nn.Sequential(
            nn.LayerNorm(self.tok_dim),
            nn.Linear(self.tok_dim, self.hidden_dim),
            nn.GELU(),
        )
        self.d_proj = nn.Sequential(
            nn.LayerNorm(self.tok_dim),
            nn.Linear(self.tok_dim, self.hidden_dim),
            nn.GELU(),
        )
        self.d_global = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.film = nn.Linear(self.hidden_dim, 2 * self.hidden_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.tok_dim),
        )

    def forward(self, ctx_tok: torch.Tensor, donor_tok: torch.Tensor) -> torch.Tensor:
        """
        Args:
            ctx_tok  : `(B, 32, 384)` query initial-frame static context `E_0(V_{t:t+1}).z_op`.
            donor_tok: `(B, 32, 384)` donor behavior `z_op` (or zeros for Null-Donor baseline).
        Returns:
            pred_y   : `(B, 32, 384)` predicted Future Dynamic Target `y_t`.
        """
        hc = self.c_proj(ctx_tok.float())
        hd_loc = self.d_proj(donor_tok.float())
        hd = hd_loc + self.d_global(hd_loc.mean(dim=1, keepdim=True))
        gamma, beta = self.film(hd).chunk(2, dim=-1)
        h = hc * (1.0 + 0.5 * torch.tanh(gamma)) + beta + 0.5 * hd
        return self.head(h)


class D2SpatialReuseModule(nn.Module):
    """Exact E38-B Directed Global Router (`q_proj`, `k_proj`, `log_temp`) + Reuse Predictor.

    Strictly uses Global Router (`valid = ep_query != ep_donor`, NO hard task mask) for BOTH
    `dino32_e38b` (`top_k_donors=16`) and `dino32_e38b_e41` (`top_k_donors=8`), never taking
    `task_id` as input.
    """

    def __init__(
        self,
        tok_dim: int = OP_DIM,
        num_tokens: int = NUM_SPATIAL_TOKENS,
        proj_dim: int = 256,
        hidden_dim: int = 512,
        top_k_donors: int = 16,
        init_temp: float = 0.07,
        top1_reuse_weight: float = 0.40,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.tok_dim = int(tok_dim)
        self.num_tokens = int(num_tokens)
        self.proj_dim = int(proj_dim)
        self.top_k_donors = int(top_k_donors)
        self.top1_reuse_weight = float(top1_reuse_weight)

        self.q_proj = SpatialTokenProjector(
            in_dim=self.tok_dim, out_dim=self.proj_dim, token_hidden=64, num_tokens=self.num_tokens
        )
        self.k_proj = SpatialTokenProjector(
            in_dim=self.tok_dim, out_dim=self.proj_dim, token_hidden=64, num_tokens=self.num_tokens
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp), dtype=torch.float32))
        self.forward_pred = D2SpatialFuturePredictor(
            tok_dim=self.tok_dim, hidden_dim=hidden_dim, dropout=dropout
        )

    @staticmethod
    def per_sample_pred_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Exact E38-B per-sample MSE + 0.25 * cosine distance in normalized Anchor `y_t` space."""
        p = pred.float()
        t = target.float()
        mse = (p - t).square().mean(dim=(-2, -1))
        cos = F.cosine_similarity(p.flatten(1), t.flatten(1), dim=-1, eps=1e-6)
        return mse + 0.25 * (1.0 - cos)

    def compute_relation_weights(
        self,
        z_query: torch.Tensor,
        z_donor: torch.Tensor,
        ep_query: torch.Tensor,
        ep_donor: torch.Tensor,
        *,
        top_k_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Global Router `(W, W_st, valid, l_bal, top1_idx)` strictly excluding `ep_donor == ep_query`."""
        zq = z_query.float()  # (B_q, 32, 384)
        zd = z_donor.float()  # (N_d, 32, 384)
        B_q, N_d = zq.shape[0], zd.shape[0]
        qn = F.normalize(self.q_proj(zq), dim=-1, eps=1e-6)
        kn = F.normalize(self.k_proj(zd), dim=-1, eps=1e-6)

        valid = ep_query[:, None] != ep_donor[None, :]
        empty = ~valid.any(dim=1)
        if empty.any():
            fallback = torch.ones_like(valid)
            if B_q == N_d:
                fallback = ~torch.eye(B_q, device=valid.device, dtype=torch.bool)
            valid = torch.where(empty[:, None], fallback, valid)

        temp = self.log_temp.exp().clamp(0.05, 0.50)
        scores = (qn @ kn.T) / temp
        scores_masked = scores.masked_fill(~valid, -1e9)

        k_req = int(top_k_override if top_k_override is not None else self.top_k_donors)
        min_valid = int(valid.sum(dim=-1).min().clamp_min(1).item())
        k_eff = min(k_req, min_valid)

        _, topk_idx = torch.topk(scores_masked, k=k_eff, dim=-1)
        topk_mask = torch.zeros_like(valid)
        topk_mask.scatter_(1, topk_idx, True)
        logits_k = scores.masked_fill(~topk_mask, -1e9)
        W = torch.softmax(logits_k, dim=-1)
        W = W * topk_mask.to(dtype=W.dtype)
        W = W / W.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        top1_idx = topk_idx[:, 0]
        one_hot = F.one_hot(top1_idx, num_classes=N_d).to(dtype=W.dtype)
        W_st = one_hot + (W - W.detach())

        col_mean = W.mean(dim=0).clamp_min(1e-7)
        l_bal = (col_mean * torch.log(col_mean * float(N_d))).sum()
        return W, W_st, valid, l_bal, top1_idx

    def forward_loss(
        self,
        z_local: torch.Tensor,
        z_global: torch.Tensor,
        ep_local: torch.Tensor,
        ep_global: torch.Tensor,
        ctx_local: torch.Tensor,
        tgt_local: torch.Tensor,
        *,
        task_local_diag: Optional[torch.Tensor] = None,
        task_global_diag: Optional[torch.Tensor] = None,
        self_weight: float = 0.0,
        null_weight: float = 0.25,
        bal_weight: float = 0.05,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Exact E38-B Reuse Loss (`0.80*L_soft + 0.40*L_top1 + w_self*L_self + 0.25*L_null + 0.05*L_bal`).

        Note: `task_*_diag` is used ONLY inside `torch.no_grad()` for logging `same_task_w_frac`;
        it is NEVER used in routing, masking, encoder, or loss!
        """
        zl = z_local.float()   # (B_loc, 32, 384)
        zg = z_global.float()  # (B_glob, 32, 384)
        cl = ctx_local.float()
        tgt = tgt_local.float()

        W, W_st, _, l_bal, top1_idx = self.compute_relation_weights(zl, zg, ep_local, ep_global)
        z_tilde_soft = torch.einsum("bn,nsd->bsd", W, zg)

        # 1. Soft Top-K cross-demo reuse loss
        pred_soft = self.forward_pred(cl, z_tilde_soft)
        l_soft = self.per_sample_pred_loss(pred_soft, tgt).mean()

        # 2. Hard Top-1 straight-through single-donor reuse loss
        l_top1 = zl.new_zeros(())
        if self.top1_reuse_weight > 0.0:
            z_tilde_t1 = torch.einsum("bn,nsd->bsd", W_st, zg)
            pred_t1 = self.forward_pred(cl, z_tilde_t1)
            l_top1 = self.per_sample_pred_loss(pred_t1, tgt).mean()

        # 3. Calibrated Null-Donor prior L(i | 0) — updates ONLY forward_pred
        pred_null = self.forward_pred(cl.detach(), torch.zeros_like(zl))
        l_null = self.per_sample_pred_loss(pred_null, tgt).mean()

        # 4. Stage-2 self-transition warmup (strictly 0.0 in Stage 3!)
        if self_weight > 0.0:
            pred_self = self.forward_pred(cl, zl)
            l_self = self.per_sample_pred_loss(pred_self, tgt).mean()
        else:
            with torch.no_grad():
                pred_self = self.forward_pred(cl, zl.detach())
                l_self_diag = self.per_sample_pred_loss(pred_self, tgt).mean()
            l_self = zl.new_zeros(())

        term_pred = 0.80 * l_soft + self.top1_reuse_weight * l_top1
        term_self = self_weight * l_self if self_weight > 0.0 else zl.new_zeros(())
        term_null = null_weight * l_null
        term_bal = bal_weight * l_bal
        total = term_pred + term_self + term_null + term_bal

        with torch.no_grad():
            w_ent = -(W * W.clamp_min(1e-8).log()).sum(dim=-1).mean()
            w_max = W.max(dim=-1).values.mean()
            tgt_var = (tgt - tgt.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            soft_r2 = 1.0 - (pred_soft - tgt).square().mean() / tgt_var
            null_r2 = 1.0 - (pred_null - tgt).square().mean() / tgt_var
            if task_local_diag is not None and task_global_diag is not None:
                st_mat = (task_local_diag[:, None] == task_global_diag[None, :]).float()
                same_task_w = (W * st_mat).sum(dim=-1).mean()
                same_task_t1 = (task_local_diag == task_global_diag[top1_idx]).float().mean()
            else:
                same_task_w = zl.new_zeros(())
                same_task_t1 = zl.new_zeros(())

        stats = {
            "reuse_total": total.detach(),
            "reuse_soft": l_soft.detach(),
            "reuse_top1": l_top1.detach(),
            "reuse_null": l_null.detach(),
            "reuse_self": l_self.detach() if self_weight > 0.0 else l_self_diag.detach(),
            "reuse_bal": l_bal.detach(),
            "reuse_soft_r2": soft_r2.detach(),
            "reuse_null_r2": null_r2.detach(),
            "reuse_gain_over_null": (l_null - l_soft).detach(),
            "same_task_w_frac": same_task_w.detach(),
            "same_task_top1_frac": same_task_t1.detach(),
            "w_entropy": w_ent.detach(),
            "w_max": w_max.detach(),
            "temp": self.log_temp.exp().detach(),
        }
        return total, stats


class D2BehaviorModel(nn.Module):
    """Complete D2 Model: 32-Token DINO Spatial Behavior Encoder + E37 LAM + E38-B Reuse + Fixed Anchor E0."""

    def __init__(
        self,
        *,
        init_seed: int = 42,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        state_dim: int = STATE_DIM,
        top_k_donors: int = 16,
        top1_reuse_weight: float = 0.40,
        init_temp: float = 0.07,
        static_alpha: float = STATIC_ALPHA,
        dropout: float = ENC_DROPOUT,
    ):
        super().__init__()
        self.ctx_dim = int(CTX_DIM)
        self.op_dim = int(OP_DIM)
        self.state_dim = int(state_dim)
        self.static_alpha = float(static_alpha)

        # 1. Spatially-Anchored 32-Token DINO Behavior Encoder
        seed_everything(int(init_seed))
        self.local_encoder = D2SpatialBehaviorEncoder(
            embed_dim=DINO_DIM,
            num_st_layers=int(num_st_layers),
            num_heads=ENC_NUM_HEADS,
            ffn_dim=ENC_FFN_DIM,
            max_frames=CHUNK_FRAMES_S4,
            num_cameras=NUM_CAMERAS,
            num_patches=NUM_PATCHES_4X4,
            dropout=float(dropout),
        )

        # 2. E37 Self-Generated Latent Dynamics LAM heads (strictly DINO space, ZERO CLIP)
        self.state_encoder = D2InternalStateEncoder(
            in_dim=DINO_DIM, patch_proj_dim=64, hidden_dim=512, state_dim=self.state_dim
        )
        self.lam_full_bot = SpatialTokenProjector(
            in_dim=DINO_DIM, out_dim=256, token_hidden=64, num_tokens=NUM_SPATIAL_TOKENS, out_activation=True
        )
        self.lam_full_pred = LatentStateDynamicsPredictor(
            z_dim=256, state_dim=self.state_dim, hidden_dim=768, num_segments=4
        )
        self.lam_op_bot = SpatialTokenProjector(
            in_dim=self.op_dim, out_dim=256, token_hidden=64, num_tokens=NUM_SPATIAL_TOKENS, out_activation=True
        )
        self.lam_op_pred = LatentStateDynamicsPredictor(
            z_dim=256, state_dim=self.state_dim, hidden_dim=768, num_segments=4
        )
        # Future-window latent dynamics predictor: `(s0, z_op_bot)` + spatial tok emb -> `(B, 32, 384)`
        self.lam_future_spatial_emb = nn.Parameter(torch.zeros(1, NUM_SPATIAL_TOKENS, 256))
        nn.init.normal_(self.lam_future_spatial_emb, mean=0.0, std=0.02)
        self.lam_future_cond = nn.Sequential(
            nn.LayerNorm(256 + self.state_dim),
            nn.Linear(256 + self.state_dim, 512),
            nn.GELU(),
        )
        self.lam_future_head = nn.Sequential(
            nn.LayerNorm(512 + 256),
            nn.Linear(512 + 256, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Linear(512, self.op_dim),
        )

        # 3. Exact E38-B Reuse Module (Global Router + FiLM Future Dynamic Predictor)
        self.reuse_module = D2SpatialReuseModule(
            tok_dim=self.op_dim,
            num_tokens=NUM_SPATIAL_TOKENS,
            proj_dim=256,
            hidden_dim=512,
            top_k_donors=int(top_k_donors),
            init_temp=float(init_temp),
            top1_reuse_weight=float(top1_reuse_weight),
            dropout=float(dropout),
        )

        # 4. Token-wise Anchor Projection P(z_op_theta) -> z_op_0 (initialized strictly to Identity!)
        self.anchor_proj = nn.Linear(self.op_dim, self.op_dim, bias=True)
        nn.init.eye_(self.anchor_proj.weight)
        nn.init.zeros_(self.anchor_proj.bias)

        # 5. Internal EMA targets (NOT in optimizer parameters!)
        self.state_encoder_ema = copy.deepcopy(self.state_encoder)
        self.local_encoder_ema = copy.deepcopy(self.local_encoder)
        for p in self.state_encoder_ema.parameters():
            p.requires_grad_(False)
        for p in self.local_encoder_ema.parameters():
            p.requires_grad_(False)
        self.state_encoder_ema.eval()
        self.local_encoder_ema.eval()

        # 6. Permanently Frozen DINO Fixed Anchor E0 (populated at end of Stage 1 = step 4,000!)
        self.anchor_encoder = copy.deepcopy(self.local_encoder)
        for p in self.anchor_encoder.parameters():
            p.requires_grad_(False)
        self.anchor_encoder.eval()
        self.register_buffer("anchor_frozen_ready", torch.zeros(1, dtype=torch.bool))
        self.register_buffer("target_y_rms", torch.ones(1, dtype=torch.float32))

    def extract_z_ctx(self, b_t: torch.Tensor) -> torch.Tensor:
        return b_t[:, :, : self.ctx_dim]

    def extract_z_op(self, b_t: torch.Tensor) -> torch.Tensor:
        return b_t[:, :, self.ctx_dim :]

    def encode_local_behavior(
        self, clip_patches: torch.Tensor, clip_pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.local_encoder(clip_patches, clip_pad_mask=clip_pad_mask)

    @torch.no_grad()
    def update_internal_ema(self, decay: float = 0.996) -> None:
        for p_ema, p in zip(self.state_encoder_ema.parameters(), self.state_encoder.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for p_ema, p in zip(self.local_encoder_ema.parameters(), self.local_encoder.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

    @torch.no_grad()
    def freeze_anchor_from_encoder(self, src_state_dict: Dict[str, torch.Tensor]) -> str:
        """Copy Stage-1 EMA DINO encoder into Fixed Anchor E0 and permanently freeze it."""
        self.anchor_encoder.load_state_dict(src_state_dict, strict=True)
        for p in self.anchor_encoder.parameters():
            p.requires_grad_(False)
        self.anchor_encoder.eval()
        self.anchor_frozen_ready.fill_(True)
        nn.init.eye_(self.anchor_proj.weight)
        nn.init.zeros_(self.anchor_proj.bias)
        return module_sha256(self.anchor_encoder)

    @torch.no_grad()
    def encode_e38b_anchor_signals(
        self,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        clip_fut: torch.Tensor,
        pad_fut: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Compute stop-gradient frozen DINO E0 signals for E38-B:
          - `z0_curr`  : `E_0(V_t).z_op`                                        (Anchor Loss)
          - `ctx_reuse`: `E_0(V_{t:t+1}).z_op`                                  (Initial static context)
          - `tgt_reuse`: `(E_0(V_{t+16}) - 0.5 E_0(S(V_{t+16}))).z_op / y_rms`  (E38-B Future Dynamic Target)
        """
        enc = self.anchor_encoder
        enc.eval()
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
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

    def compute_lam_loss(
        self,
        b_curr: torch.Tensor,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        clip_fut: torch.Tensor,
        pad_fut: Optional[torch.Tensor],
        clip_neg: torch.Tensor,
        pad_neg: Optional[torch.Tensor],
        *,
        n_rev: int = 48,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """E37 Self-Generated Latent Dynamics LAM Loss on 4-frame stride-4 DINO 4x4 patch chunks."""
        B, L, C, P, D = clip_curr.shape
        assert L == CHUNK_FRAMES_S4, f"Expected L={CHUNK_FRAMES_S4}, got {L}"
        dev = clip_curr.device

        # ---- 1. Internal State Encoder TCN (updates state_encoder ONLY) ----
        # Concatenate 4 frames of V_t + first frame of V_{t+16} -> 5 frames `[t, t+4, t+8, t+12, t+16]`
        frames_5 = torch.cat([clip_curr, clip_fut[:, :1]], dim=1)  # (B, 5, 2, 16, 768)
        s_online_5 = self.state_encoder(frames_5)  # (B, 5, 256)
        with torch.no_grad():
            s_ema_5 = self.state_encoder_ema(frames_5)  # (B, 5, 256)
            s_neg_ema = self.state_encoder_ema(clip_neg[:, 1])  # (B, 256) same-ep distant frame

        s_neg_n = F.normalize(s_neg_ema, dim=-1, eps=1e-6)
        l_tcn_acc = b_curr.new_zeros(())
        for tau in (0, 1, 2, 3):
            q_s = F.normalize(s_online_5[:, tau], dim=-1, eps=1e-6)
            k_pos = F.normalize(s_ema_5[:, tau + 1], dim=-1, eps=1e-6)
            far_tau = (tau + 3) % 5
            k_far = F.normalize(s_ema_5[:, far_tau], dim=-1, eps=1e-6)
            logits_b = (q_s @ k_pos.T) / 0.10
            logit_far = (q_s * k_far).sum(dim=-1, keepdim=True) / 0.10
            logit_epneg = (q_s * s_neg_n).sum(dim=-1, keepdim=True) / 0.10
            logits_all = torch.cat([logits_b, logit_far, logit_epneg], dim=1)
            l_tcn_acc = l_tcn_acc + F.cross_entropy(logits_all, torch.arange(B, device=dev))
        l_state_tcn = l_tcn_acc / 4.0
        l_state_vic, _, _ = compute_vicreg_loss(
            s_online_5[:, :4].reshape(B * 4, self.state_dim),
            std_target=0.80,
            cov_weight=0.04,
        )
        l_state = 0.50 * l_state_tcn + 0.25 * l_state_vic

        # ---- 2. 4-Step Self-Generated Latent State Transition Targets `[t+4, t+8, t+12, t+16] - t` ----
        with torch.no_grad():
            s0 = s_ema_5[:, 0]  # (B, 256)
            s_steps = s_ema_5[:, 1:5]  # (B, 4, 256)
            ds_raw = s_steps - s0[:, None, :]
            ds_rms = ds_raw.square().mean().sqrt().clamp_min(0.05)
            ds_tgt = ds_raw / ds_rms
            s_end_n = F.normalize(s_steps[:, 3], dim=-1, eps=1e-6)
            s0_n = F.normalize(s0, dim=-1, eps=1e-6)

        def _dyn_pred_loss(pred_ds: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            mse = (pred_ds - ds_tgt).square().mean()
            cos_l = (1.0 - F.cosine_similarity(pred_ds, ds_tgt, dim=-1, eps=1e-6)).mean()
            pred_end_n = F.normalize(s0 + ds_rms * pred_ds[:, 3], dim=-1, eps=1e-6)
            logits_b = (pred_end_n @ s_end_n.T) / 0.12
            logit_s0 = (pred_end_n * s0_n).sum(dim=-1, keepdim=True) / 0.12
            logit_neg = (pred_end_n * s_neg_n).sum(dim=-1, keepdim=True) / 0.12
            logits_end = torch.cat([logits_b, logit_s0, logit_neg], dim=1)
            l_nce = F.cross_entropy(logits_end, torch.arange(B, device=dev))
            return mse + 0.35 * cos_l + 0.25 * l_nce, l_nce.detach()

        z_full_bot = self.lam_full_bot(b_curr.float())
        pred_ds_full = self.lam_full_pred(s0, z_full_bot)
        l_dyn_full, _ = _dyn_pred_loss(pred_ds_full)

        z_ctx = self.extract_z_ctx(b_curr).float()
        z_op = self.extract_z_op(b_curr).float()
        z_op_bot = self.lam_op_bot(z_op)
        pred_ds_op = self.lam_op_pred(s0, z_op_bot)
        l_dyn_op, nce_op = _dyn_pred_loss(pred_ds_op)

        # ---- 3. Forward-Backward Temporal Reversal Latent Dynamics ----
        l_rev = b_curr.new_zeros(())
        m_rev = min(int(n_rev), B)
        if m_rev >= 8:
            sub_clip = clip_curr[:m_rev].flip(dims=[1])
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if clip_curr.is_cuda
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with amp_ctx:
                b_rev = self.local_encoder(sub_clip, clip_pad_mask=None)
            z_rev_op = self.lam_op_bot(self.extract_z_op(b_rev).float())
            with torch.no_grad():
                # Reversed 4 frames `[3, 2, 1, 0]` transitions relative to frame 3: `[2, 1, 0, 0] - 3`
                s_rev = s_ema_5[:m_rev, :4].flip(dims=[1])  # (m_rev, 4, 256): [f3, f2, f1, f0]
                s0_r = s_rev[:, 0]  # frame 3
                s_rev_tgt_seq = torch.stack([s_rev[:, 1], s_rev[:, 2], s_rev[:, 3], s_rev[:, 3]], dim=1)
                ds_r_tgt = (s_rev_tgt_seq - s0_r[:, None, :]) / ds_rms
                s_end_rn = F.normalize(s_rev[:, 3], dim=-1, eps=1e-6)
                s0_rn = F.normalize(s0_r, dim=-1, eps=1e-6)
            pred_ds_r = self.lam_op_pred(s0_r, z_rev_op)
            mse_r = (pred_ds_r[:, :3] - ds_r_tgt[:, :3]).square().mean()
            cos_r = (1.0 - F.cosine_similarity(pred_ds_r[:, :3], ds_r_tgt[:, :3], dim=-1, eps=1e-6)).mean()
            pred_end_rn = F.normalize(s0_r + ds_rms * pred_ds_r[:, 2], dim=-1, eps=1e-6)
            logits_r = torch.cat(
                [(pred_end_rn @ s_end_rn.T) / 0.12, (pred_end_rn * s0_rn).sum(dim=-1, keepdim=True) / 0.12],
                dim=1,
            )
            nce_r = F.cross_entropy(logits_r, torch.arange(m_rev, device=dev))
            l_rev = mse_r + 0.35 * cos_r + 0.25 * nce_r

        # ---- 4. Future-Window Latent Dynamics (prepares smooth DINO E0 for Stage 2-3!) ----
        with torch.no_grad():
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if clip_curr.is_cuda
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with amp_ctx:
                z_ema_curr = self.extract_z_op(self.local_encoder_ema(clip_curr, clip_pad_mask=pad_curr)).float()
                z_ema_fut = self.extract_z_op(self.local_encoder_ema(clip_fut, clip_pad_mask=pad_fut)).float()
                z_ema_neg = self.extract_z_op(self.local_encoder_ema(clip_neg, clip_pad_mask=pad_neg)).float()
            dz_ema = z_ema_fut - z_ema_curr  # (B, 32, 384)
            dz_rms = dz_ema.square().mean().sqrt().clamp_min(0.05)
            dz_ema_tgt = dz_ema / dz_rms
            z_fut_n = F.normalize(z_ema_fut.flatten(1), dim=-1, eps=1e-6)
            z_cur_n = F.normalize(z_ema_curr.flatten(1), dim=-1, eps=1e-6)
            z_neg_n = F.normalize(z_ema_neg.flatten(1), dim=-1, eps=1e-6)

        h_fut = self.lam_future_cond(torch.cat([s0, z_op_bot], dim=-1))[:, None, :].expand(
            B, NUM_SPATIAL_TOKENS, -1
        )
        sp_emb = self.lam_future_spatial_emb.expand(B, -1, -1)
        pred_dz_fut = self.lam_future_head(torch.cat([h_fut, sp_emb], dim=-1))  # (B, 32, 384)

        l_fut_mse = (pred_dz_fut - dz_ema_tgt).square().mean()
        l_fut_cos = (1.0 - F.cosine_similarity(pred_dz_fut.flatten(1), dz_ema_tgt.flatten(1), dim=-1, eps=1e-6)).mean()
        pred_z_fut_n = F.normalize((z_ema_curr + dz_rms * pred_dz_fut).flatten(1), dim=-1, eps=1e-6)
        logits_fut = torch.cat(
            [
                (pred_z_fut_n @ z_fut_n.T) / 0.12,
                (pred_z_fut_n * z_cur_n).sum(dim=-1, keepdim=True) / 0.12,
                (pred_z_fut_n * z_neg_n).sum(dim=-1, keepdim=True) / 0.12,
            ],
            dim=1,
        )
        l_fut_nce = F.cross_entropy(logits_fut, torch.arange(B, device=dev))
        l_future = 0.50 * l_fut_mse + 0.25 * l_fut_cos + 0.20 * l_fut_nce

        # ---- 5. Compact Manifold Regularization (VICReg on both z_op and z_ctx so all 32x768 stay healthy) ----
        l_vic_op, _, _ = compute_vicreg_loss(z_op.reshape(B * NUM_SPATIAL_TOKENS, self.op_dim), std_target=0.50, cov_weight=0.005)
        l_vic_ctx, _, _ = compute_vicreg_loss(z_ctx.reshape(B * NUM_SPATIAL_TOKENS, self.ctx_dim), std_target=0.50, cov_weight=0.005)
        l_vic = l_vic_op + 0.50 * l_vic_ctx
        l_ctx_l2 = 0.003 * z_ctx.square().mean()
        l_op_l2 = 0.003 * z_op.square().mean()

        total = (
            l_state
            + 0.70 * l_dyn_full
            + 0.70 * l_dyn_op
            + 0.35 * l_rev
            + 0.35 * l_future
            + 0.04 * l_vic
            + l_ctx_l2
            + l_op_l2
        )
        stats = {
            "lam_total": total.detach(),
            "lam_state_tcn": l_state_tcn.detach(),
            "lam_dyn_full": l_dyn_full.detach(),
            "lam_dyn_op": l_dyn_op.detach(),
            "lam_end_nce": nce_op.detach(),
            "lam_rev": l_rev.detach(),
            "lam_future": l_future.detach(),
            "lam_vic": l_vic.detach(),
            "lam_ds_rms": ds_rms.detach(),
            "lam_dz_rms": dz_rms.detach(),
        }
        return total, stats

    def compute_anchor_loss(self, z_op: torch.Tensor, z0: torch.Tensor) -> torch.Tensor:
        """Token-wise projection anchor loss: ||P(z_op_theta) - sg(z_op_0)||^2."""
        pred = self.anchor_proj(z_op.float())
        return (pred - z0.detach().float()).square().mean()

    def compute_anticollapse_reg(self, b_curr: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Variance / Covariance Anti-Collapse Regularization (`L_reg`) on both `z_op` and `z_ctx`."""
        B = b_curr.shape[0]
        z_ctx = self.extract_z_ctx(b_curr).float()
        z_op = self.extract_z_op(b_curr).float()
        l_vic_op, l_var, l_cov = compute_vicreg_loss(
            z_op.reshape(B * NUM_SPATIAL_TOKENS, self.op_dim), std_target=0.50, cov_weight=0.01
        )
        l_vic_ctx, _, _ = compute_vicreg_loss(
            z_ctx.reshape(B * NUM_SPATIAL_TOKENS, self.ctx_dim), std_target=0.50, cov_weight=0.01
        )
        l_l2 = 0.003 * (z_op.square().mean() + z_ctx.square().mean())
        total = l_vic_op + 0.50 * l_vic_ctx + l_l2
        return total, {
            "reg_vic": l_vic_op.detach(),
            "reg_var": l_var.detach(),
            "reg_cov": l_cov.detach(),
            "reg_ctx": l_vic_ctx.detach(),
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
        reuse_self_weight: float,
        w_anchor: float,
        w_reg: float,
        use_ddp_gather: bool = True,
    ) -> Dict[str, Any]:
        """Full DDP-safe forward pass (Metric Loss strictly OFF, Dynamic Input OFF, Global Router)."""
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
        reu_stats = {
            "reuse_soft": zero,
            "reuse_null": zero,
            "reuse_gain_over_null": zero,
            "reuse_soft_r2": zero,
            "same_task_w_frac": zero,
            "same_task_top1_frac": zero,
        }

        if reuse_active or w_anchor > 0.0:
            assert bool(self.anchor_frozen_ready.item()), "Fixed Anchor E0 must be frozen before Reuse/Anchor!"
            anc = self.encode_e38b_anchor_signals(clip_curr, pad_curr, clip_fut, pad_fut)
            z0_local = anc["z0_curr"]
            ctx_local = anc["ctx_reuse"]
            tgt_local = anc["tgt_reuse"]

            if reuse_active and w_reuse > 0.0:
                if use_ddp_gather:
                    z_global = ddp_all_gather_with_grad(z_op_local)
                    ep_global = ddp_all_gather_no_grad(ep_local)
                    t_glob = (
                        ddp_all_gather_no_grad(task_local_diag)
                        if task_local_diag is not None
                        else None
                    )
                else:
                    z_global = z_op_local
                    ep_global = ep_local
                    t_glob = task_local_diag
                raw_reu, reu_stats = self.reuse_module.forward_loss(
                    z_op_local,
                    z_global,
                    ep_local,
                    ep_global,
                    ctx_local,
                    tgt_local,
                    task_local_diag=task_local_diag,
                    task_global_diag=t_glob,
                    self_weight=reuse_self_weight,
                    null_weight=0.25,
                    bal_weight=0.05,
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
