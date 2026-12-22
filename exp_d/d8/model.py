"""D8 Variable-Duration Spatial Behavior Encoder & Cross-Demo Reuse Models.

Three controlled arms on identical frozen purely-visual variable-duration segments (`d42_mid_cap12`,
`L in [1, 12]` s4-frames = `4..48` raw frames @ 20Hz), initialized from exact D2 Stage-1 Bootstrap
(`stage1_4000.pt`, frozen Anchor E0 `sha=7da3f4dfc0de06bb`, `target_y_rms=0.725292`):
  - `d8_lam`     : Adaptive variable-duration segments, Reuse OFF (`mode="lam_only"`).
  - `d8_reuse`   : Adaptive variable-duration segments, full `D3-CellReuse` Active-Cell Reuse ON.
  - `d8_aligned` : `d8_reuse` + Within-Segment Relative Temporal Progress Alignment (canonical
                   progress coordinates `tau in [0, 1]`, `P=4` progress-anchored aggregation, and
                   cross-demo progress-aligned routing + monotonic-prior soft progress warping so
                   behaviors executed at different speeds can cleanly reuse each other).

Strict invariants:
  - Per-segment output is ALWAYS `(32, 768)` (`[z_ctx (384D), z_op (384D)]`), so a full demo with
    N automatically-determined segments outputs `(N, 32, 768)` -> 100% compatible with unmodified
    37.54M `D2CompactPolicy`.
  - Padding masks strictly isolate padded frames (zero effect on valid frames).
  - Preserves original temporal ordering (`temporal_pos_emb`) AND segment duration (`duration_mlp`).
  - Frozen Anchor `E0` computes dynamic target on the fixed 16 raw frames (= 4 s4-frames) strictly
    AFTER segment end `[k_end .. k_end + 3]` — zero future leakage!
  - Zero D4/D6/D7 auxiliary losses; zero segmentation network.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from e16.video_relations import compute_vicreg_loss
from exp_d.d2 import (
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
from exp_d.d2.model import (
    D2BehaviorModel,
    D2SpatialBehaviorEncoder,
    TemporalAnchorAggregator,
    bpp_init_weights,
    make_static_twin_p4x4,
    module_sha256,
)
from exp_d.d3 import BG_SALIENCY_FLOOR, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import (
    D3CellFuturePredictor,
    D3CellReuseModule,
    compute_self_supervised_saliency,
    detrend_2d_spatial_position,
)
from exp_d.d8 import DEFAULT_MAX_SEG_FRAMES_S4, NUM_PROGRESS_ANCHORS


def _build_fourier_progress(tau: torch.Tensor) -> torch.Tensor:
    """Map relative temporal progress `tau: (B, L)` in `[0, 1]` -> `(B, L, 9)` Fourier features."""
    freqs = (1.0, 2.0, 4.0, 8.0)
    feats = [tau.unsqueeze(-1)]
    for f in freqs:
        ang = tau.unsqueeze(-1) * (f * math.pi)
        feats.append(torch.sin(ang))
        feats.append(torch.cos(ang))
    return torch.cat(feats, dim=-1)


def compute_relative_progress(
    L: int,
    seg_lens: torch.Tensor,
    pad_mask: Optional[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Compute per-frame normalized progress `tau_{b,k} = k / max(L_b - 1, 1)` in `[0, 1]` (`0.5` if L_b==1)."""
    B = int(seg_lens.shape[0])
    ks = torch.arange(L, device=device, dtype=torch.float32)[None, :].expand(B, L)
    denom = (seg_lens.float() - 1.0).clamp_min(1.0)[:, None]
    tau = (ks / denom).clamp(0.0, 1.0)
    single = (seg_lens <= 1)[:, None]
    tau = torch.where(single, torch.full_like(tau, 0.5), tau)
    if pad_mask is not None:
        tau = tau.masked_fill(pad_mask, 0.0)
    return tau


def resample_variable_clips_to_4(
    clip_patches: torch.Tensor,
    pad_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """Uniformly sample 4 progress-spaced frames `[0, 1/3, 2/3, 1]` from each valid segment -> `(B, 4, 2, 16, 768)`.

    Note: when `L == 4` and `pad_mask` is all-False, indices are `[0, 1, 2, 3]` (bit-exact identity!).
    Strictly uses ONLY valid frames `< seg_len_b` inside `clip_curr` (zero future leakage!).
    """
    B, L = clip_patches.shape[:2]
    dev = clip_patches.device
    if pad_mask is None:
        seg_lens = torch.full((B,), L, device=dev, dtype=torch.long)
    else:
        seg_lens = (~pad_mask).long().sum(dim=1).clamp_min(1)
    fracs = torch.tensor([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], device=dev, dtype=torch.float32)[None, :]  # (1, 4)
    idx = torch.round((seg_lens.float() - 1.0)[:, None] * fracs).long().clamp(0, L - 1)  # (B, 4)
    b_ar = torch.arange(B, device=dev, dtype=torch.long)[:, None].expand(B, CHUNK_FRAMES_S4)
    return clip_patches[b_ar, idx]


def reverse_valid_segments(
    clip_patches: torch.Tensor,
    pad_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Reverse ONLY valid prefix `[0 .. L_b - 1]` of each segment while keeping padding on the right."""
    B, L = clip_patches.shape[:2]
    dev = clip_patches.device
    if pad_mask is None or not bool(pad_mask.any()):
        return clip_patches.flip(dims=[1]), pad_mask
    seg_lens = (~pad_mask).long().sum(dim=1).clamp_min(1)  # (B,)
    pos = torch.arange(L, device=dev, dtype=torch.long)[None, :].expand(B, L)
    rev_idx = (seg_lens[:, None] - 1 - pos).clamp(0, L - 1)
    rev_idx = torch.where(pad_mask, pos, rev_idx)
    b_ar = torch.arange(B, device=dev, dtype=torch.long)[:, None].expand(B, L)
    rev_clip = clip_patches[b_ar, rev_idx]
    rev_clip = rev_clip.masked_fill(pad_mask[:, :, None, None, None], 0.0)
    return rev_clip, pad_mask


class ProgressAlignedTemporalResampler(nn.Module):
    """Resamples variable-length `(B*S, L, D)` cell frames onto `P=4` canonical progress anchors `tau_bar=[0,1/3,2/3,1]`.

    Uses progress-Gaussian-biased per-cell cross-attention so fast (L=3) and slow (L=12) executions
    of the same manipulation behavior map to aligned canonical progress phases `U: (B, P, 32, D)`.
    """

    def __init__(
        self,
        embed_dim: int = DINO_DIM,
        num_anchors: int = NUM_PROGRESS_ANCHORS,
        num_heads: int = ENC_NUM_HEADS,
        dropout: float = ENC_DROPOUT,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_anchors = int(num_anchors)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        assert self.head_dim * self.num_heads == self.embed_dim

        anchors = torch.linspace(0.0, 1.0, self.num_anchors, dtype=torch.float32)
        self.register_buffer("anchor_taus", anchors)  # (P,)
        # Learnable per-anchor Gaussian width (init sigma = 0.22 -> crisp phase localization)
        self.log_sigma = nn.Parameter(torch.full((self.num_anchors,), math.log(0.22), dtype=torch.float32))
        self.phase_query = nn.Parameter(torch.zeros(1, self.num_anchors, self.embed_dim))
        nn.init.normal_(self.phase_query, mean=0.0, std=0.02)

        self.norm_q = nn.LayerNorm(self.embed_dim)
        self.norm_kv = nn.LayerNorm(self.embed_dim)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        # Zero-init Q/K so at initialization attention equals the exact Gaussian progress kernel!
        nn.init.zeros_(self.q_proj.weight)
        nn.init.zeros_(self.q_proj.bias)
        nn.init.zeros_(self.k_proj.weight)
        nn.init.zeros_(self.k_proj.bias)

        self.v_delta = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.embed_dim, self.embed_dim),
        )
        # Zero-init residual delta so at step 4K the resampled values start cleanly in Stage-A space
        nn.init.zeros_(self.v_delta[-1].weight)
        nn.init.zeros_(self.v_delta[-1].bias)

    def forward(
        self,
        st_out: torch.Tensor,
        tau: torch.Tensor,
        cam_sp: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            st_out  : `(B, L, S, D)` Stage-A spatio-temporal features.
            tau     : `(B, L)` normalized relative progress in `[0, 1]`.
            cam_sp  : `(1, S, D)` camera + spatial positional embeddings.
            pad_mask: optional `(B, L)` bool mask (`True` = padded frame).
        Returns:
            U       : `(B, P, S, D)` canonical progress-aligned features (`P = 4`).
        """
        B, L, S, D = st_out.shape
        P = self.num_anchors
        H, hd = self.num_heads, self.head_dim

        # Per-cell frame sequence: (B*S, L, D)
        kv = st_out.permute(0, 2, 1, 3).reshape(B * S, L, D)
        # Phase queries conditioned on spatial cell identity: (B*S, P, D)
        q_in = (self.phase_query[:, None, :, :] + cam_sp[:, :, None, :]).expand(B, S, P, D).reshape(B * S, P, D)

        q = self.q_proj(self.norm_q(q_in)).reshape(B * S, P, H, hd).transpose(1, 2)  # (BS, H, P, hd)
        k = self.k_proj(self.norm_kv(kv)).reshape(B * S, L, H, hd).transpose(1, 2)   # (BS, H, L, hd)

        # Content affinity + monotonic Gaussian progress prior -(tau_k - tau_bar_p)^2 / (2 sigma_p^2)
        attn_logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(float(hd))  # (BS, H, P, L)
        sigma = self.log_sigma.exp().clamp(0.08, 0.80)  # (P,)
        dist2 = (tau[:, None, :] - self.anchor_taus[None, :, None]).square()  # (B, P, L)
        prior = -dist2 / (2.0 * sigma[None, :, None].square())  # (B, P, L)
        prior_bs = prior[:, None, None, :, :].expand(B, S, H, P, L).reshape(B * S, H, P, L)
        logits = attn_logits + prior_bs

        if pad_mask is not None:
            pm = pad_mask[:, None, None, None, :].expand(B, S, H, P, L).reshape(B * S, H, P, L)
            logits = logits.masked_fill(pm, -1e9)

        weights = torch.softmax(logits, dim=-1).to(dtype=kv.dtype)  # (BS, H, P, L)
        v_h = kv.reshape(B * S, L, H, hd).transpose(1, 2)           # (BS, H, L, hd)
        aligned = torch.matmul(weights, v_h).transpose(1, 2).reshape(B * S, P, D)
        aligned = aligned + self.v_delta(aligned).to(dtype=aligned.dtype)
        return aligned.reshape(B, S, P, D).permute(0, 2, 1, 3).contiguous()  # (B, P, S, D)


class D8SpatialBehaviorEncoder(nn.Module):
    """Variable-Duration 32-Token DINO Spatial Behavior Encoder outputting `(B, 32, 768)` per segment.

    Preserves exact parameter naming of `D2SpatialBehaviorEncoder` for clean Stage-1 warm-start:
      - `in_norm`, `temporal_pos_emb`, `camera_emb`, `spatial_pos_emb`, `spatial_anchor_query`,
        `st_transformer`, `temporal_pool`, `spatial_refine`, `out_norm`.
    Additions:
      - `max_frames = 12` (variable duration with strict `clip_pad_mask`).
      - `duration_mlp`: preserves raw segment duration (`[log(L/4), (L-4)/12]`, zero-init at L=4).
      - When `progress_aligned=True` (`D8-Aligned`):
          * `progress_emb_mlp`: continuous Fourier relative progress encoding `phi(tau_k)` (zero-init).
          * `progress_resampler`: resamples variable `L` frames -> `P=4` canonical progress phases
            before `temporal_pool`, also returning `U_op: (B, 4, 32, 384)` for cross-demo alignment.
    """

    def __init__(
        self,
        *,
        embed_dim: int = DINO_DIM,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        num_heads: int = ENC_NUM_HEADS,
        ffn_dim: int = ENC_FFN_DIM,
        max_frames: int = DEFAULT_MAX_SEG_FRAMES_S4,
        num_cameras: int = NUM_CAMERAS,
        num_patches: int = NUM_PATCHES_4X4,
        dropout: float = ENC_DROPOUT,
        progress_aligned: bool = False,
        num_progress_anchors: int = NUM_PROGRESS_ANCHORS,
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
        self.progress_aligned = bool(progress_aligned)
        self.num_progress_anchors = int(num_progress_anchors)

        self.in_norm = nn.LayerNorm(self.embed_dim)
        self.temporal_pos_emb = nn.Parameter(
            torch.zeros(1, self.max_frames, 1, 1, self.embed_dim)
        )
        self.camera_emb = nn.Parameter(
            torch.zeros(1, 1, self.num_cameras, 1, self.embed_dim)
        )
        self.spatial_pos_emb = nn.Parameter(
            torch.zeros(1, 1, 1, self.num_patches, self.embed_dim)
        )
        self.spatial_anchor_query = nn.Parameter(
            torch.zeros(1, self.num_spatial_tokens, self.embed_dim)
        )

        # Segment duration embedding (preserves raw duration info; zero-init for exact L=4 parity)
        self.duration_mlp = nn.Sequential(
            nn.Linear(2, 128),
            nn.GELU(),
            nn.Linear(128, self.embed_dim),
        )

        if self.progress_aligned:
            self.progress_emb_mlp = nn.Sequential(
                nn.Linear(9, 128),
                nn.GELU(),
                nn.Linear(128, self.embed_dim),
            )
            self.progress_resampler = ProgressAlignedTemporalResampler(
                embed_dim=self.embed_dim,
                num_anchors=self.num_progress_anchors,
                num_heads=self.num_heads,
                dropout=float(dropout),
            )
        else:
            self.progress_emb_mlp = None
            self.progress_resampler = None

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
        self.temporal_pool = TemporalAnchorAggregator(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            ffn_dim=self.ffn_dim,
            dropout=float(dropout),
        )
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

        # Zero-init duration_mlp and progress_emb_mlp output layers for exact D2 Stage-1 warm-start parity
        nn.init.normal_(self.duration_mlp[0].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.duration_mlp[0].bias)
        nn.init.zeros_(self.duration_mlp[2].weight)
        nn.init.zeros_(self.duration_mlp[2].bias)
        if self.progress_emb_mlp is not None:
            nn.init.normal_(self.progress_emb_mlp[0].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.progress_emb_mlp[0].bias)
            nn.init.zeros_(self.progress_emb_mlp[2].weight)
            nn.init.zeros_(self.progress_emb_mlp[2].bias)

    @torch.no_grad()
    def load_from_d2_encoder_sd(self, d2_sd: Dict[str, torch.Tensor]) -> None:
        """Warm-start shared layers from D2 4-frame `encoder_state_dict`, extending `temporal_pos_emb` cleanly."""
        own_sd = self.state_dict()
        for k, v in d2_sd.items():
            if k == "temporal_pos_emb":
                n_src = int(v.shape[1])
                own_sd[k][:, :n_src].copy_(v)
                if self.max_frames > n_src:
                    # Smooth continuation from last D2 frame + small orthogonal sinusoidal progression
                    step_vec = (v[:, -1:] - v[:, -2:-1]) * 0.25
                    for t in range(n_src, self.max_frames):
                        own_sd[k][:, t : t + 1].copy_(v[:, -1:] + step_vec * math.log1p(t - n_src + 1))
            elif k in own_sd and own_sd[k].shape == v.shape:
                own_sd[k].copy_(v)
        self.load_state_dict(own_sd, strict=True)

    def _encode_core(
        self,
        clip_patches: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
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
            raise ValueError(f"Segment length L={L} out of range [1, {self.max_frames}]")

        pad_b: Optional[torch.Tensor] = None
        if clip_pad_mask is not None:
            pad_b = clip_pad_mask.to(device=clip_patches.device, dtype=torch.bool)
            if pad_b.shape != (B, L):
                raise ValueError(f"Expected clip_pad_mask ({B}, {L}), got {tuple(pad_b.shape)}")
            if pad_b.all(dim=-1).any():
                raise ValueError("clip_pad_mask contains a segment with zero valid frames")
            seg_lens = (~pad_b).long().sum(dim=1).clamp_min(1)
        else:
            seg_lens = torch.full((B,), L, device=clip_patches.device, dtype=torch.long)

        # Duration embedding: `[log(L/4), (L-4)/12]` -> `(B, 1, 1, 1, D)`
        dur_in = torch.stack(
            [torch.log(seg_lens.float() / 4.0), (seg_lens.float() - 4.0) / float(max(self.max_frames, 1))],
            dim=-1,
        )
        dur_emb = self.duration_mlp(dur_in).to(dtype=clip_patches.dtype)  # (B, D)

        x = self.in_norm(clip_patches)
        x = (
            x
            + self.temporal_pos_emb[:, :L, :, :, :]
            + self.camera_emb
            + self.spatial_pos_emb
            + dur_emb[:, None, None, None, :]
        )

        tau: Optional[torch.Tensor] = None
        if self.progress_aligned and self.progress_emb_mlp is not None:
            tau = compute_relative_progress(L, seg_lens, pad_b, x.device)
            p_feat = _build_fourier_progress(tau)  # (B, L, 9)
            p_emb = self.progress_emb_mlp(p_feat).to(dtype=x.dtype)  # (B, L, D)
            x = x + p_emb[:, :, None, None, :]

        st_pad_mask: Optional[torch.Tensor] = None
        tp_pad_mask: Optional[torch.Tensor] = None
        if pad_b is not None:
            x = x.masked_fill(pad_b[:, :, None, None, None], 0.0)
            st_pad_mask = pad_b[:, :, None].expand(B, L, S).reshape(B, L * S)
            tp_pad_mask = pad_b[:, None, :].expand(B, S, L).reshape(B * S, L)

        # Stage A: 4-layer Pre-LN Spatio-Temporal Transformer over (B, L*32, 768)
        st_seq = x.reshape(B, L * S, D)
        use_cudnn_sdpa = x.is_cuda and (
            x.dtype in (torch.bfloat16, torch.float16) or torch.is_autocast_enabled("cuda")
        )
        if use_cudnn_sdpa:
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                st_out = self.st_transformer(st_seq, src_key_padding_mask=st_pad_mask)
        else:
            st_out = self.st_transformer(st_seq, src_key_padding_mask=st_pad_mask)

        st_4d = st_out.reshape(B, L, S, D)
        cam_sp = (self.camera_emb + self.spatial_pos_emb).reshape(1, S, D)
        u_prog_op: Optional[torch.Tensor] = None

        # Stage B: Per-spatial-cell Temporal Aggregation -> (B, 32, 768)
        if self.progress_aligned and self.progress_resampler is not None:
            assert tau is not None
            u_prog = self.progress_resampler(st_4d, tau, cam_sp, pad_mask=pad_b)  # (B, P=4, S, D)
            P_a = u_prog.shape[1]
            kv = u_prog.permute(0, 2, 1, 3).reshape(B * S, P_a, D)
            q_anchor = (self.spatial_anchor_query + cam_sp + dur_emb[:, None, :]).expand(B, S, D).to(dtype=kv.dtype)
            q_flat = q_anchor.reshape(B * S, 1, D)
            # All P=4 canonical progress anchors are valid (no padding mask needed!)
            pooled = self.temporal_pool(q_flat, kv, key_padding_mask=None).reshape(B, S, D)
            # Export normalized progress-aligned `z_op` trajectory `(B, P=4, 32, 384)` for cross-demo alignment
            u_prog_op = self.out_norm(u_prog)[..., CTX_DIM:].float()
        else:
            kv = st_4d.permute(0, 2, 1, 3).reshape(B * S, L, D)
            q_anchor = (self.spatial_anchor_query + cam_sp + dur_emb[:, None, :]).expand(B, S, D).to(dtype=kv.dtype)
            q_flat = q_anchor.reshape(B * S, 1, D)
            pooled = self.temporal_pool(q_flat, kv, key_padding_mask=tp_pad_mask).reshape(B, S, D)

        # Stage C: 1-layer Spatial Refinement Transformer across 32 anchored spatial tokens + out_norm
        refined = self.spatial_refine(pooled)
        b_out = self.out_norm(refined)
        return b_out, u_prog_op

    def forward(
        self,
        clip_patches: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
        *,
        return_progress: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b_out, u_prog_op = self._encode_core(clip_patches, clip_pad_mask)
        if return_progress:
            return b_out, u_prog_op
        return b_out


class D8AlignedCellReuseModule(D3CellReuseModule):
    """D8-Aligned Active-Cell Reuse: extends exact `D3CellReuseModule` with relative temporal progress alignment.

    Enables cross-demo reuse across different execution speeds & internal pacing:
      1. Progress-aligned routing combines segment active-cell `z_op` with canonical `P=4` progress profile `u_op`.
      2. Differentiable monotonic-prior `4x4` cross-progress alignment warps routed Donor's progress phases
         onto Query's canonical progress phases (100% Donor values; strict zeros for Null -> zero leakage!).
      3. Preserves exact `K=16` Global Router, 2D spatial detrending, `cam_emb`, and per-cell FiLM `forward_pred`.
    """

    def __init__(
        self,
        router_dim: int = OP_DIM,
        num_progress_anchors: int = NUM_PROGRESS_ANCHORS,
        proj_dim: int = 256,
        hidden_dim: int = 512,
        top_k_donors: int = 16,
        init_temp: float = 0.07,
        top1_reuse_weight: float = 0.40,
        dropout: float = 0.10,
    ):
        super().__init__(
            router_dim=router_dim,
            geom_dim=0,
            proj_dim=proj_dim,
            hidden_dim=hidden_dim,
            top_k_donors=top_k_donors,
            init_temp=init_temp,
            top1_reuse_weight=top1_reuse_weight,
            dropout=dropout,
        )
        self.num_progress_anchors = int(num_progress_anchors)
        self.prog_d = 64

        # Per-phase bottleneck for progress-aligned routing
        self.prog_tok_q = nn.Sequential(nn.LayerNorm(self.router_dim), nn.Linear(self.router_dim, self.prog_d), nn.GELU())
        self.prog_tok_k = nn.Sequential(nn.LayerNorm(self.router_dim), nn.Linear(self.router_dim, self.prog_d), nn.GELU())
        self.prog_q_out = nn.Linear(self.num_progress_anchors * self.prog_d, self.proj_dim)
        self.prog_k_out = nn.Linear(self.num_progress_anchors * self.prog_d, self.proj_dim)
        self.prog_route_alpha = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

        # Monotonic-prior 4x4 soft cross-progress alignment between Query & Donor phases
        self.align_q = nn.Sequential(nn.LayerNorm(self.router_dim), nn.Linear(self.router_dim, self.prog_d))
        self.align_k = nn.Sequential(nn.LayerNorm(self.router_dim), nn.Linear(self.router_dim, self.prog_d))
        p_idx = torch.arange(self.num_progress_anchors, dtype=torch.float32)
        # Diagonal prior encourages monotonic phase correspondence while allowing local speed warps
        diag_dist2 = (p_idx[:, None] - p_idx[None, :]).square()  # (P, P)
        self.register_buffer("align_diag_dist2", diag_dist2)
        self.log_align_beta = nn.Parameter(torch.tensor(math.log(2.0), dtype=torch.float32))

        # Fuse aligned P=4 donor phases into residual on donor payload (strictly zero when Donor == 0!)
        self.prog_fuse_in = nn.Linear(self.router_dim, self.prog_d, bias=False)
        self.prog_fuse_out = nn.Linear(self.num_progress_anchors * self.prog_d, self.router_dim, bias=False)
        nn.init.zeros_(self.prog_fuse_out.weight)

    def _detrend_progress_cells(self, u_cell: torch.Tensor, sp_idx: torch.Tensor) -> torch.Tensor:
        """Strip static 2D `(row, col)` positional bias independently at each canonical progress phase `p`."""
        P = u_cell.shape[1]
        parts = [detrend_2d_spatial_position(u_cell[:, p], sp_idx) for p in range(P)]
        return torch.stack(parts, dim=1)

    def compute_aligned_relation_weights(
        self,
        z_query: torch.Tensor,
        z_donor: torch.Tensor,
        u_query: torch.Tensor,
        u_donor: torch.Tensor,
        cell_query: torch.Tensor,
        cell_donor: torch.Tensor,
        ep_query: torch.Tensor,
        ep_donor: torch.Tensor,
        *,
        top_k_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sp_q = cell_query % NUM_PATCHES_4X4
        sp_d = cell_donor % NUM_PATCHES_4X4
        cam_q = cell_query // NUM_PATCHES_4X4
        cam_d = cell_donor // NUM_PATCHES_4X4

        zq_det = detrend_2d_spatial_position(z_query, sp_q)
        zd_det = detrend_2d_spatial_position(z_donor, sp_d)
        uq_det = self._detrend_progress_cells(u_query, sp_q)
        ud_det = self._detrend_progress_cells(u_donor, sp_d)

        alpha = self.prog_route_alpha.clamp(0.0, 1.0)
        pq = self.prog_q_out(self.prog_tok_q(uq_det).flatten(1))
        pk = self.prog_k_out(self.prog_tok_k(ud_det).flatten(1))

        qn = F.normalize(self.q_proj(zq_det) + alpha * pq + self.cam_emb(cam_q), dim=-1, eps=1e-6)
        kn = F.normalize(self.k_proj(zd_det) + alpha * pk + self.cam_emb(cam_d), dim=-1, eps=1e-6)

        valid = ep_query.to(qn.device)[:, None] != ep_donor.to(kn.device)[None, :]
        empty = ~valid.any(dim=1)
        if empty.any():
            fallback = torch.ones_like(valid)
            if z_query.shape[0] == z_donor.shape[0]:
                fallback = ~torch.eye(z_query.shape[0], device=valid.device, dtype=torch.bool)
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
        one_hot = F.one_hot(top1_idx, num_classes=z_donor.shape[0]).to(dtype=W.dtype)
        W_st = one_hot + (W - W.detach())

        col_mean = W.mean(dim=0).clamp_min(1e-7)
        l_bal = (col_mean * torch.log(col_mean * float(z_donor.shape[0]))).sum()
        return W, W_st, valid, l_bal, top1_idx

    def warp_and_fuse_donor(
        self,
        z_donor_tilde: torch.Tensor,
        u_query: torch.Tensor,
        u_donor_tilde: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Softly align routed Donor progress phases `u_donor_tilde` onto Query's progress phases `u_query`.

        Strictly pure convex combination of Donor's own phases (`bias=False` fusion -> exact 0 if Donor == 0!).
        """
        aq = self.align_q(u_query)        # (N, P, d)
        ak = self.align_k(u_donor_tilde)  # (N, P, d)
        beta = self.log_align_beta.exp().clamp(0.2, 10.0)
        logits = torch.bmm(aq, ak.transpose(1, 2)) / math.sqrt(float(self.prog_d))
        logits = logits - beta * self.align_diag_dist2[None, :, :]
        A = torch.softmax(logits, dim=-1)  # (N, P_q, P_d)
        u_warped = torch.bmm(A, u_donor_tilde)  # (N, P_q, 384) — 100% Donor values!
        delta = self.prog_fuse_out(F.gelu(self.prog_fuse_in(u_warped)).flatten(1))
        return z_donor_tilde + delta, A

    def forward_loss_aligned(
        self,
        z_local: torch.Tensor,
        z_global: torch.Tensor,
        u_local: torch.Tensor,
        u_global: torch.Tensor,
        cell_local: torch.Tensor,
        cell_global: torch.Tensor,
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
        zl = z_local.float()
        zg = z_global.float()
        ul = u_local.float()
        ug = u_global.float()
        cl = ctx_local.float()
        tgt = tgt_local.float()

        W, W_st, _, l_bal, top1_idx = self.compute_aligned_relation_weights(
            zl, zg, ul, ug, cell_local, cell_global, ep_local, ep_global
        )
        z_tilde_soft = W @ zg
        u_tilde_soft = torch.einsum("bn,npd->bpd", W, ug)
        z_aligned_soft, A_soft = self.warp_and_fuse_donor(z_tilde_soft, ul, u_tilde_soft)

        pred_soft = self.forward_pred(cl, z_aligned_soft, cell_local)
        l_soft = self.per_cell_pred_loss(pred_soft, tgt).mean()

        l_top1 = zl.new_zeros(())
        if self.top1_reuse_weight > 0.0:
            z_tilde_t1 = W_st @ zg
            u_tilde_t1 = torch.einsum("bn,npd->bpd", W_st, ug)
            z_aligned_t1, _ = self.warp_and_fuse_donor(z_tilde_t1, ul, u_tilde_t1)
            pred_t1 = self.forward_pred(cl, z_aligned_t1, cell_local)
            l_top1 = self.per_cell_pred_loss(pred_t1, tgt).mean()

        # Strict Null donor: exact zero donor payload -> zero leakage!
        pred_null = self.forward_pred(cl.detach(), torch.zeros_like(zl), cell_local)
        l_null = self.per_cell_pred_loss(pred_null, tgt).mean()

        if self_weight > 0.0:
            z_self_al, _ = self.warp_and_fuse_donor(zl, ul, ul)
            pred_self = self.forward_pred(cl, z_self_al, cell_local)
            l_self = self.per_cell_pred_loss(pred_self, tgt).mean()
        else:
            with torch.no_grad():
                z_self_al, _ = self.warp_and_fuse_donor(zl.detach(), ul.detach(), ul.detach())
                pred_self = self.forward_pred(cl, z_self_al, cell_local)
                l_self_diag = self.per_cell_pred_loss(pred_self, tgt).mean()
            l_self = zl.new_zeros(())

        term_pred = 0.80 * l_soft + self.top1_reuse_weight * l_top1
        term_self = self_weight * l_self if self_weight > 0.0 else zl.new_zeros(())
        total = term_pred + term_self + null_weight * l_null + bal_weight * l_bal

        with torch.no_grad():
            w_ent = -(W * W.clamp_min(1e-8).log()).sum(dim=-1).mean()
            w_max = W.max(dim=-1).values.mean()
            tgt_var = (tgt - tgt.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            soft_r2 = 1.0 - (pred_soft - tgt).square().mean() / tgt_var
            null_r2 = 1.0 - (pred_null - tgt).square().mean() / tgt_var
            align_diag_mass = torch.diagonal(A_soft, dim1=-2, dim2=-1).mean()
            sp_q = cell_local % NUM_PATCHES_4X4
            sp_d = cell_global % NUM_PATCHES_4X4
            cam_q = cell_local // NUM_PATCHES_4X4
            cam_d = cell_global // NUM_PATCHES_4X4
            cross_pos_frac = (sp_q != sp_d[top1_idx]).float().mean()
            same_cam_frac = (cam_q == cam_d[top1_idx]).float().mean()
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
            "cross_pos_top1_frac": cross_pos_frac.detach(),
            "same_cam_top1_frac": same_cam_frac.detach(),
            "w_entropy": w_ent.detach(),
            "w_max": w_max.detach(),
            "temp": self.log_temp.exp().detach(),
            "align_diag_mass": align_diag_mass.detach(),
            "prog_route_alpha": self.prog_route_alpha.detach(),
        }
        return total, stats


class D8BehaviorModel(D2BehaviorModel):
    """D8 Variable-Duration Behavior Model supporting `d8_lam`, `d8_reuse`, and `d8_aligned`."""

    def __init__(
        self,
        *,
        active_cell_reuse: bool = True,
        progress_aligned: bool = False,
        max_seg_frames: int = DEFAULT_MAX_SEG_FRAMES_S4,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        init_seed: int = 42,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        state_dim: int = STATE_DIM,
        top_k_donors: int = 16,
        top1_reuse_weight: float = 0.40,
        init_temp: float = 0.07,
        static_alpha: float = STATIC_ALPHA,
        dropout: float = ENC_DROPOUT,
    ):
        super().__init__(
            init_seed=init_seed,
            num_st_layers=num_st_layers,
            state_dim=state_dim,
            top_k_donors=top_k_donors,
            top1_reuse_weight=top1_reuse_weight,
            init_temp=init_temp,
            static_alpha=static_alpha,
            dropout=dropout,
        )
        self.active_cell_reuse = bool(active_cell_reuse)
        self.progress_aligned = bool(progress_aligned)
        self.max_seg_frames = int(max_seg_frames)
        self.top_k_active_cells = int(top_k_active_cells)

        # Replace 4-frame local_encoder with variable-duration D8SpatialBehaviorEncoder
        # Note: `self.anchor_encoder` stays the EXACT 4-frame frozen D2 Fixed Anchor E0!
        self.local_encoder = D8SpatialBehaviorEncoder(
            embed_dim=DINO_DIM,
            num_st_layers=int(num_st_layers),
            num_heads=ENC_NUM_HEADS,
            ffn_dim=ENC_FFN_DIM,
            max_frames=self.max_seg_frames,
            num_cameras=NUM_CAMERAS,
            num_patches=NUM_PATCHES_4X4,
            dropout=float(dropout),
            progress_aligned=self.progress_aligned,
            num_progress_anchors=NUM_PROGRESS_ANCHORS,
        )
        self.local_encoder_ema = copy.deepcopy(self.local_encoder)
        for p in self.local_encoder_ema.parameters():
            p.requires_grad_(False)
        self.local_encoder_ema.eval()

        # Replace reuse_module with exact D3CellReuseModule or D8AlignedCellReuseModule
        if self.active_cell_reuse:
            if self.progress_aligned:
                self.reuse_module = D8AlignedCellReuseModule(
                    router_dim=OP_DIM,
                    num_progress_anchors=NUM_PROGRESS_ANCHORS,
                    proj_dim=256,
                    hidden_dim=512,
                    top_k_donors=int(top_k_donors),
                    init_temp=float(init_temp),
                    top1_reuse_weight=float(top1_reuse_weight),
                    dropout=float(dropout),
                )
            else:
                self.reuse_module = D3CellReuseModule(
                    router_dim=OP_DIM,
                    geom_dim=0,
                    proj_dim=256,
                    hidden_dim=512,
                    top_k_donors=int(top_k_donors),
                    init_temp=float(init_temp),
                    top1_reuse_weight=float(top1_reuse_weight),
                    dropout=float(dropout),
                )

    @torch.no_grad()
    def encode_d8_anchor_signals(
        self,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        clip_fut: torch.Tensor,
        pad_fut: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Frozen 4-frame Anchor E0 signals for variable-duration `clip_curr` + fixed-16 `clip_fut`:
          - `z0_curr`  : `E_0(resample4(clip_curr)).z_op`                           (Anchor Loss)
          - `ctx_reuse`: `E_0(clip_curr[:, :1]).z_op`                               (Initial static context, zero leakage)
          - `tgt_reuse`: `(E_0(clip_fut) - 0.5 E_0(S(clip_fut))).z_op / y_rms`      (Fixed 16 frames after segment end)
        """
        enc = self.anchor_encoder
        enc.eval()
        assert clip_fut.shape[1] == CHUNK_FRAMES_S4, f"clip_fut must be 4 s4-frames (16 raw), got {clip_fut.shape[1]}"
        c4_curr = resample_variable_clips_to_4(clip_curr, pad_curr)
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            z0_curr = self.extract_z_op(enc(c4_curr, clip_pad_mask=None)).float()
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
        """Variable-duration E37 LAM Loss: exact 4-progress-step state transitions + valid-prefix reversal + future dynamics.

        When `L == 4` and unpadded, `resample_variable_clips_to_4` is identity -> bit-exact match to D2/D3!
        """
        B = clip_curr.shape[0]
        dev = clip_curr.device
        c4_curr = resample_variable_clips_to_4(clip_curr, pad_curr)  # (B, 4, 2, 16, 768)

        # ---- 1. Internal State Encoder TCN on 5 milestone frames [seg 0%, 33%, 67%, 100%, fut_0] ----
        frames_5 = torch.cat([c4_curr, clip_fut[:, :1]], dim=1)  # (B, 5, 2, 16, 768)
        s_online_5 = self.state_encoder(frames_5)
        with torch.no_grad():
            s_ema_5 = self.state_encoder_ema(frames_5)
            s_neg_ema = self.state_encoder_ema(clip_neg[:, 1])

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

        # ---- 2. 4-Step Latent State Transition Targets across segment + immediate next frame ----
        with torch.no_grad():
            s0 = s_ema_5[:, 0]
            s_steps = s_ema_5[:, 1:5]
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

        # ---- 3. Forward-Backward Temporal Reversal on Valid Prefix ----
        l_rev = b_curr.new_zeros(())
        m_rev = min(int(n_rev), B)
        if m_rev >= 8:
            sub_pad = pad_curr[:m_rev] if pad_curr is not None else None
            sub_clip, sub_pad_r = reverse_valid_segments(clip_curr[:m_rev], sub_pad)
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if clip_curr.is_cuda
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with amp_ctx:
                b_rev = self.local_encoder(sub_clip, clip_pad_mask=sub_pad_r)
            z_rev_op = self.lam_op_bot(self.extract_z_op(b_rev).float())
            with torch.no_grad():
                s_rev = s_ema_5[:m_rev, :4].flip(dims=[1])  # [end, 67%, 33%, start]
                s0_r = s_rev[:, 0]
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

        # ---- 4. Future-Window Latent Dynamics (anchored to fixed-16 clip_fut after segment end) ----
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
            dz_ema = z_ema_fut - z_ema_curr
            dz_rms = dz_ema.square().mean().sqrt().clamp_min(0.05)
            dz_ema_tgt = dz_ema / dz_rms
            z_fut_n = F.normalize(z_ema_fut.flatten(1), dim=-1, eps=1e-6)
            z_cur_n = F.normalize(z_ema_curr.flatten(1), dim=-1, eps=1e-6)
            z_neg_n = F.normalize(z_ema_neg.flatten(1), dim=-1, eps=1e-6)

        h_fut = self.lam_future_cond(torch.cat([s0, z_op_bot], dim=-1))[:, None, :].expand(
            B, NUM_SPATIAL_TOKENS, -1
        )
        sp_emb = self.lam_future_spatial_emb.expand(B, -1, -1)
        pred_dz_fut = self.lam_future_head(torch.cat([h_fut, sp_emb], dim=-1))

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

        # ---- 5. Compact Manifold Regularization ----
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
        }
        return total, stats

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
        use_ddp_gather: bool = False,
    ) -> Dict[str, Any]:
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            b_curr, u_prog_op = self.local_encoder(clip_curr, clip_pad_mask=pad_curr, return_progress=True)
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
        reu_stats: Dict[str, torch.Tensor] = {
            "reuse_soft": zero,
            "reuse_null": zero,
            "reuse_gain_over_null": zero,
            "reuse_soft_r2": zero,
            "same_task_w_frac": zero,
            "same_task_top1_frac": zero,
        }

        if reuse_active or w_anchor > 0.0:
            assert bool(self.anchor_frozen_ready.item()), "Fixed Anchor E0 must be frozen before Reuse/Anchor!"
            anc = self.encode_d8_anchor_signals(clip_curr, pad_curr, clip_fut, pad_fut)
            z0_local = anc["z0_curr"]
            ctx_local = anc["ctx_reuse"]
            tgt_local = anc["tgt_reuse"]

            if reuse_active and w_reuse > 0.0 and self.active_cell_reuse:
                gate, top_idx, _, _ = compute_self_supervised_saliency(
                    tgt_local, top_k=self.top_k_active_cells, bg_floor=BG_SALIENCY_FLOOR
                )
                B, K_act = top_idx.shape
                z_op_g = z_op_local * gate.unsqueeze(-1)
                z_route_cells = z_op_g.gather(
                    1, top_idx[..., None].expand(B, K_act, OP_DIM)
                ).reshape(B * K_act, OP_DIM)
                ctx_cells = ctx_local.gather(
                    1, top_idx[..., None].expand(B, K_act, OP_DIM)
                ).reshape(B * K_act, OP_DIM)
                tgt_cells = tgt_local.gather(
                    1, top_idx[..., None].expand(B, K_act, OP_DIM)
                ).reshape(B * K_act, OP_DIM)
                cell_local = top_idx.reshape(B * K_act)
                ep_cells = ep_local[:, None].expand(B, K_act).reshape(B * K_act)
                task_cells = (
                    task_local_diag[:, None].expand(B, K_act).reshape(B * K_act)
                    if task_local_diag is not None
                    else None
                )

                if self.progress_aligned:
                    assert u_prog_op is not None and isinstance(self.reuse_module, D8AlignedCellReuseModule)
                    P_a = u_prog_op.shape[1]
                    # Apply exact same Active-Cell saliency gate to canonical progress phases
                    u_op_g = u_prog_op.float() * gate[:, None, :, None]  # (B, P, 32, 384)
                    # Gather active cells -> (B, K_act, P, 384) -> (B*K_act, P, 384)
                    u_perm = u_op_g.permute(0, 2, 1, 3)  # (B, 32, P, 384)
                    u_cells = u_perm.gather(
                        1, top_idx[:, :, None, None].expand(B, K_act, P_a, OP_DIM)
                    ).reshape(B * K_act, P_a, OP_DIM)

                    raw_reu, reu_stats = self.reuse_module.forward_loss_aligned(
                        z_route_cells,
                        z_route_cells,
                        u_cells,
                        u_cells,
                        cell_local,
                        cell_local,
                        ep_cells,
                        ep_cells,
                        ctx_cells,
                        tgt_cells,
                        task_local_diag=task_cells,
                        task_global_diag=task_cells,
                        self_weight=reuse_self_weight,
                        null_weight=0.25,
                        bal_weight=0.05,
                    )
                else:
                    raw_reu, reu_stats = self.reuse_module.forward_loss(
                        z_route_cells,
                        z_route_cells,
                        cell_local,
                        cell_local,
                        ep_cells,
                        ep_cells,
                        ctx_cells,
                        tgt_cells,
                        geom_local=None,
                        task_local_diag=task_cells,
                        task_global_diag=task_cells,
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


class D8FrozenBehaviorEncoder(nn.Module):
    """Inference-only wrapper for D8 `encoder_ema.pt` encoding full demos into `(N, 32, 768)` variable segments."""

    def __init__(
        self,
        local_encoder: D8SpatialBehaviorEncoder,
        *,
        active_cell_reuse: bool = False,
        anchor_encoder: Optional[D2SpatialBehaviorEncoder] = None,
        target_y_rms: float = 1.0,
        static_alpha: float = STATIC_ALPHA,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        bg_floor: float = BG_SALIENCY_FLOOR,
    ):
        super().__init__()
        self.local_encoder = local_encoder
        self.active_cell_reuse = bool(active_cell_reuse)
        self.anchor_encoder = anchor_encoder
        self.target_y_rms = float(target_y_rms)
        self.static_alpha = float(static_alpha)
        self.top_k_active_cells = int(top_k_active_cells)
        self.bg_floor = float(bg_floor)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def forward_segments(
        self,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor] = None,
        clip_fut: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Encode padded variable-length segments `(B, L, 2, 16, 768)` -> dict with `b_full`, `z_ctx`, `z_op`, `gate`, `top_idx`."""
        dev = next(self.local_encoder.parameters()).device
        cc = clip_curr.to(device=dev, dtype=torch.float32)
        pc = pad_curr.to(device=dev, dtype=torch.bool) if pad_curr is not None else None
        amp_ctx = (
            torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
            if dev.type == "cuda"
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            b_raw, u_prog = self.local_encoder(cc, clip_pad_mask=pc, return_progress=True)
        b_raw = b_raw.float()
        z_ctx = b_raw[:, :, :CTX_DIM]
        z_op = b_raw[:, :, CTX_DIM:]

        gate: Optional[torch.Tensor] = None
        top_idx: Optional[torch.Tensor] = None
        if self.active_cell_reuse and self.anchor_encoder is not None and clip_fut is not None:
            cf = clip_fut.to(device=dev, dtype=torch.float32)
            sf = make_static_twin_p4x4(cf, None)
            with amp_ctx:
                z0_fut = self.anchor_encoder(cf)[:, :, CTX_DIM:].float()
                c0_fut = self.anchor_encoder(sf)[:, :, CTX_DIM:].float()
            tgt = (z0_fut - self.static_alpha * c0_fut) / max(self.target_y_rms, 1e-3)
            gate, top_idx, _, _ = compute_self_supervised_saliency(
                tgt, top_k=self.top_k_active_cells, bg_floor=self.bg_floor
            )
            z_op = z_op * gate.unsqueeze(-1)
            if u_prog is not None:
                u_prog = u_prog.float() * gate[:, None, :, None]

        b_full = torch.cat([z_ctx, z_op], dim=-1)
        return {
            "b_full": b_full,
            "z_ctx": z_ctx,
            "z_op": z_op,
            "u_prog": u_prog,
            "gate": gate,
            "top_idx": top_idx,
        }

    @torch.inference_mode()
    def encode_s4_episode_to_segments(
        self,
        s4_feats: torch.Tensor,
        spans: Sequence[Tuple[int, int]],
        *,
        batch_segs: int = 64,
        use_bf16: bool = True,
    ) -> torch.Tensor:
        """Encode one full demo `(L_s4, 2, 16, 768)` according to `N` spans -> `(N, 32, 768)` float32 on encoder device."""
        ln = int(s4_feats.shape[0])
        N = len(spans)
        assert N >= 1
        max_l = max(int(b - a) for a, b in spans)
        assert max_l <= self.local_encoder.max_frames, (
            f"Span length {max_l} exceeds encoder max_frames={self.local_encoder.max_frames}"
        )

        dev = next(self.local_encoder.parameters()).device
        s4_dev = s4_feats.to(device=dev, dtype=torch.float32)
        cc_all = torch.zeros((N, max_l, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), device=dev, dtype=torch.float32)
        pad_all = torch.ones((N, max_l), device=dev, dtype=torch.bool)
        cf_all = (
            torch.zeros((N, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), device=dev, dtype=torch.float32)
            if self.active_cell_reuse
            else None
        )
        fut_steps = torch.arange(CHUNK_FRAMES_S4, device=dev, dtype=torch.long)

        for i, (a, b) in enumerate(spans):
            sl = int(b - a)
            cc_all[i, :sl] = s4_dev[a:b]
            pad_all[i, :sl] = False
            if cf_all is not None:
                f_idx = (int(b) + fut_steps).clamp_max(ln - 1)
                cf_all[i] = s4_dev[f_idx]

        outs: List[torch.Tensor] = []
        for s in range(0, N, batch_segs):
            e = min(s + batch_segs, N)
            cf_b = cf_all[s:e] if cf_all is not None else None
            res = self.forward_segments(cc_all[s:e], pad_all[s:e], cf_b)
            outs.append(res["b_full"].float())
        return torch.cat(outs, dim=0).contiguous()


def load_frozen_d8_encoder(
    ckpt_path: Any,
    device: torch.device | str = "cuda",
) -> Tuple[D8FrozenBehaviorEncoder, Dict[str, Any]]:
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    local_enc = D8SpatialBehaviorEncoder(
        embed_dim=DINO_DIM,
        num_st_layers=int(cfg.get("num_st_layers", ENC_NUM_ST_LAYERS)),
        num_heads=ENC_NUM_HEADS,
        ffn_dim=ENC_FFN_DIM,
        max_frames=int(cfg.get("max_seg_frames", DEFAULT_MAX_SEG_FRAMES_S4)),
        num_cameras=NUM_CAMERAS,
        num_patches=NUM_PATCHES_4X4,
        dropout=0.0,
        progress_aligned=bool(cfg.get("progress_aligned", False)),
        num_progress_anchors=int(cfg.get("num_progress_anchors", NUM_PROGRESS_ANCHORS)),
    )
    local_enc.load_state_dict(pl["encoder_state_dict"], strict=True)

    active_cell_reuse = bool(cfg.get("active_cell_reuse", False))
    anchor_enc = None
    if active_cell_reuse and "anchor_encoder_state_dict" in pl:
        anchor_enc = D2SpatialBehaviorEncoder(
            embed_dim=DINO_DIM,
            num_st_layers=int(cfg.get("num_st_layers", ENC_NUM_ST_LAYERS)),
            num_heads=ENC_NUM_HEADS,
            ffn_dim=ENC_FFN_DIM,
            max_frames=CHUNK_FRAMES_S4,
            num_cameras=NUM_CAMERAS,
            num_patches=NUM_PATCHES_4X4,
            dropout=0.0,
        )
        anchor_enc.load_state_dict(pl["anchor_encoder_state_dict"], strict=True)

    wrapper = D8FrozenBehaviorEncoder(
        local_encoder=local_enc,
        active_cell_reuse=active_cell_reuse,
        anchor_encoder=anchor_enc,
        target_y_rms=float(pl.get("target_y_rms", 1.0)),
        static_alpha=float(cfg.get("static_alpha", STATIC_ALPHA)),
        top_k_active_cells=int(cfg.get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        bg_floor=BG_SALIENCY_FLOOR,
    )
    wrapper.to(torch.device(device)).eval()
    return wrapper, pl
