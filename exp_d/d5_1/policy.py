#!/usr/bin/env python3
"""D5.1 Dual-Scale Query Conditioning Policy (`exp_d/d5_1/policy.py`).

Unified controlled policy supporting:
  - `arch_mode="q4_parity"` : Exact D3 (`D2CompactPolicy`) 4x4 Reader + 4x4 Visual Skip parity mode.
  - `arch_mode="d5_full16"` : Exact D5 (`D5AsymmetricPolicy`) 16x16 Reader + 16x16 Visual Skip mode.
  - `arch_mode="arm_a"`     : HighRes Reader Only (16x16 Reader + Conv4x4 z_proj; 4x4 Visual Skip + Linear h_proj).
  - `arch_mode="arm_b"`     : HighRes Skip Only (4x4 Reader + Linear z_proj; 16x16 Visual Skip + Conv4x4 h_proj).
  - `arch_mode="arm_c"`     : Demo-Conditioned Local Detail (exact 4x4 Reader + 4x4 Visual Skip +
                              shared 64D local Cross-Attention reading zero-mean high-res detail
                              inside each coarse cell conditioned on `z_ref`, injected as gated
                              normalized residual into `z_ref` before original `z_projs`).

All modes share identical:
  - Frozen D3-CellReuse Demo Encoder (`chunk_cache_32x768.pt`, `demo_mode="chunk_32"`).
  - Input 16x16 DINOv2 query features (`(B, 2, 2, 256, 768)`), with Q4 strictly derived via
    exact original `F.adaptive_avg_pool2d(..., (4, 4))`.
  - Unmodified 27.34M `ConditionalUnet1D([128, 256, 512], global_cond_dim=1536)` & DDIM-16 head.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5 import MAX_DEMO_LEN, NUM_ATTENTION_SINKS
from e5.actions import ActionNormalizer
from e5.bpp_compat import import_bpp_components
from e5.diffusion import DDIMScheduler

from exp_d.d5.policy import (
    FastQKNormTransformerDecoderLayer,
    OnlineDINOv2P16x16Encoder,
    _interp_2d_pos_grid,
)

from . import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    BASE_GRID_4,
    COND_PROJ_DIM,
    DEFAULT_ALPHA_M_INIT,
    DINO_DIM,
    GLOBAL_COND_DIM,
    LOCAL_DETAIL_DIM,
    LOCAL_DETAIL_GATE_INIT,
    LOCAL_DETAIL_HEADS,
    MAX_PARAMS_LIMIT,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_PATCHES_16X16,
    NUM_QUERY_TOKENS_4X4,
    NUM_QUERY_TOKENS_16X16,
    NUM_SPATIAL_TOKENS,
    QUERY_FRAMES,
    QUERY_VIEWS,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    SRC_GRID_16,
    UNET_DIFFUSION_STEP_DIM,
    UNET_DOWN_DIMS,
    UNET_KERNEL_SIZE,
    UNET_N_GROUPS,
)

ConditionalUnet1D = import_bpp_components()["ConditionalUnet1D"]

VALID_ARCH_MODES = ("q4_parity", "d5_full16", "arm_a", "arm_b", "arm_c")

# Fixed derangement over the 16 macro-cells (no cell maps to itself) for deterministic query-shuffle ablation
_CELL_DERANGEMENT_16 = (5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11, 0)


def pool_16x16_to_4x4(obs_16x16: torch.Tensor) -> torch.Tensor:
    """Exact original 4x4 adaptive average pooling: `(B, 2, 2, 256, 768) -> (B, 2, 2, 16, 768)`."""
    B, Tf, C, P, D = obs_16x16.shape
    assert P == NUM_PATCHES_16X16, f"Expected 256 patches, got {P}"
    grid = (
        obs_16x16.float()
        .reshape(B * Tf * C, SRC_GRID_16, SRC_GRID_16, D)
        .permute(0, 3, 1, 2)
    )
    pooled = F.adaptive_avg_pool2d(grid, (BASE_GRID_4, BASE_GRID_4))
    return (
        pooled.permute(0, 2, 3, 1)
        .reshape(B, Tf, C, NUM_PATCHES_4X4, D)
        .to(dtype=obs_16x16.dtype)
    )


def split_16x16_to_cells(obs_16x16: torch.Tensor) -> torch.Tensor:
    """Partition `(B, 2, 2, 256, 768)` into `(B, 64 coarse cells, 16 sub-patches, 768)`.

    Preserves exact `(frame, cam, macro_y, macro_x)` coarse-cell order matching `obs_4x4.reshape(B, 64, D)`
    and `(sub_y, sub_x)` row-major order inside each 4x4 macro-cell.
    """
    B, Tf, C, P, D = obs_16x16.shape
    assert P == NUM_PATCHES_16X16, f"Expected 256 patches, got {P}"
    sub_k = SRC_GRID_16 // BASE_GRID_4  # 4
    x = obs_16x16.reshape(B, Tf * C, BASE_GRID_4, sub_k, BASE_GRID_4, sub_k, D)
    return (
        x.permute(0, 1, 2, 4, 3, 5, 6)
        .contiguous()
        .reshape(B, Tf * C * NUM_PATCHES_4X4, sub_k * sub_k, D)
    )


def _make_2d_subcell_sincos_init(grid: int, dim: int, scale: float = 0.02) -> torch.Tensor:
    """Zero-mean 2D sinusoidal positional init of shape `(1, 1, grid*grid, dim)`."""
    assert dim % 4 == 0, f"dim={dim} must be divisible by 4 for 2D sincos"
    coords = torch.linspace(-1.0, 1.0, grid, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    yy = yy.reshape(-1, 1)  # (16, 1)
    xx = xx.reshape(-1, 1)  # (16, 1)
    half = dim // 2
    n_freq = half // 2
    omega = torch.exp(torch.linspace(0.0, math.log(10.0), n_freq, dtype=torch.float32))[None, :]
    emb = torch.cat(
        [
            torch.sin(yy * omega * math.pi),
            torch.cos(yy * omega * math.pi),
            torch.sin(xx * omega * math.pi),
            torch.cos(xx * omega * math.pi),
        ],
        dim=-1,
    )
    emb = emb - emb.mean(dim=0, keepdim=True)
    emb = emb / emb.std().clamp_min(1e-6) * scale
    return emb.view(1, 1, grid * grid, dim)


class FactorizedQKNormReferenceReaderDualScale(nn.Module):
    """4-layer Pre-LN QK-RMSNorm ReferenceReader supporting `query_grid in {4, 16}`.

    When `query_grid == 4`, `get_query_pos_emb()` returns `prompt_current_obs_pos_emb_4x4.reshape(1, 64, D)`
    with ZERO interpolation — bit-identical to D3's `FactorizedQKNormReferenceReader`.
    When `query_grid == 16`, `get_query_pos_emb()` applies D5's 2D bicubic interpolation `(4,4)->(16,16)`.
    """

    def __init__(
        self,
        embed_dim: int = READER_DIM,
        num_layers: int = READER_LAYERS,
        num_heads: int = READER_HEADS,
        max_chunks: int = MAX_DEMO_LEN,
        tokens_per_step: int = NUM_SPATIAL_TOKENS,
        query_views: int = QUERY_VIEWS,
        query_grid: int = BASE_GRID_4,
        dropout: float = 0.1,
        use_attention_sink: bool = True,
        num_attention_sink_tokens: int = NUM_ATTENTION_SINKS,
        use_qk_rmsnorm: bool = True,
    ):
        super().__init__()
        assert query_grid in (BASE_GRID_4, SRC_GRID_16), f"Unsupported query_grid={query_grid}"
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.max_chunks = int(max_chunks)
        self.tokens_per_step = int(tokens_per_step)
        self.query_views = int(query_views)
        self.query_grid = int(query_grid)
        self.num_query_tokens = self.query_views * self.query_grid * self.query_grid
        self.use_attention_sink = bool(use_attention_sink)
        self.num_attention_sink_tokens = int(num_attention_sink_tokens) if self.use_attention_sink else 0
        self.use_qk_rmsnorm = bool(use_qk_rmsnorm)

        self.layers = nn.ModuleList(
            [
                FastQKNormTransformerDecoderLayer(
                    d_model=self.embed_dim,
                    nhead=self.num_heads,
                    dim_feedforward=4 * self.embed_dim,
                    dropout=float(dropout),
                    use_qk_rmsnorm=self.use_qk_rmsnorm,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.chunk_pos_emb = nn.Parameter(torch.empty(1, self.max_chunks, 1, self.embed_dim))
        self.prompt_current_obs_pos_emb_4x4 = nn.Parameter(
            torch.empty(self.query_views, BASE_GRID_4, BASE_GRID_4, self.embed_dim)
        )
        if self.use_attention_sink:
            self.attention_sink_tokens = nn.Parameter(
                torch.empty(1, self.num_attention_sink_tokens, self.embed_dim)
            )
        else:
            self.attention_sink_tokens = None

        self.init_weights()

    def init_weights(self) -> None:
        for layer in self.layers:
            layer.init_weights()
        nn.init.normal_(self.chunk_pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.prompt_current_obs_pos_emb_4x4, mean=0.0, std=0.02)
        if self.attention_sink_tokens is not None:
            nn.init.normal_(self.attention_sink_tokens, mean=0.0, std=0.02)

    def get_query_pos_emb(self) -> torch.Tensor:
        if self.query_grid == BASE_GRID_4:
            return self.prompt_current_obs_pos_emb_4x4.reshape(1, self.num_query_tokens, self.embed_dim)
        interp = _interp_2d_pos_grid(self.prompt_current_obs_pos_emb_4x4, target_grid=self.query_grid)
        return interp.reshape(1, self.num_query_tokens, self.embed_dim)

    def forward(
        self,
        M_d: torch.Tensor,
        h_q: torch.Tensor,
        *,
        demo_pad_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
        average_attn_weights: bool = True,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]] | Tuple[torch.Tensor, Optional[torch.Tensor], List[Dict[str, float]]]:
        B, P, D = M_d.shape
        K = self.tokens_per_step
        assert P % K == 0, f"Memory len {P} not divisible by tokens_per_step={K}"
        T_steps = P // K
        if T_steps > self.max_chunks:
            raise ValueError(f"Demo chunks {T_steps} exceeds max_chunks {self.max_chunks}")
        if h_q.shape != (B, self.num_query_tokens, D):
            raise ValueError(f"Expected h_q ({B}, {self.num_query_tokens}, {D}), got {tuple(h_q.shape)}")

        t_pos = self.chunk_pos_emb[:, :T_steps, :, :].expand(1, T_steps, K, D).reshape(1, P, D)
        memory = M_d + t_pos
        mask = demo_pad_mask
        n_sinks = self.num_attention_sink_tokens
        if self.attention_sink_tokens is not None:
            sink = self.attention_sink_tokens.expand(B, n_sinks, D)
            memory = torch.cat([sink, memory], dim=1)
            if mask is not None:
                sink_mask = torch.zeros((B, n_sinks), device=mask.device, dtype=torch.bool)
                mask = torch.cat([sink_mask, mask], dim=1)

        x = h_q + self.get_query_pos_emb()
        attn_list: List[torch.Tensor] = []
        diag_list: List[Dict[str, float]] = []

        for l_idx, layer in enumerate(self.layers):
            x, ca_w, diag = layer(
                x,
                memory,
                memory_key_padding_mask=mask,
                need_weights=need_weights,
                average_attn_weights=average_attn_weights,
                return_diagnostics=return_diagnostics,
                num_sink_tokens=n_sinks,
            )
            if need_weights and ca_w is not None:
                attn_list.append(ca_w[..., n_sinks:] if n_sinks > 0 else ca_w)
            if return_diagnostics and diag is not None:
                diag["layer"] = l_idx
                diag_list.append(diag)

        attn_out = torch.stack(attn_list, dim=0) if need_weights else None
        if return_diagnostics:
            return x, attn_out, diag_list
        return x, attn_out


class DualScaleVisualSkipConditioner(nn.Module):
    """Unified visual skip conditioner supporting independent `(z_grid, h_grid) in {4, 16}^2`.

    - `grid == 4`: exact D3 `SlimSpatialVisualSkipConditioner` per-view `Linear(C, 12)`.
    - `grid == 16`: exact D5 `DenseSpatialVisualSkipConditioner` per-view `Conv2d(C, 12, k=4, s=4)`.
    Always outputs `global_cond` of shape `(B, 1536)` = `cat([z_part (768), h_part (768)])`.
    """

    def __init__(
        self,
        *,
        num_views: int = QUERY_VIEWS,
        z_grid: int = BASE_GRID_4,
        h_grid: int = BASE_GRID_4,
        macro_grid: int = BASE_GRID_4,
        z_dim: int = READER_DIM,
        h_dim: int = DINO_DIM,
        proj_dim: int = COND_PROJ_DIM,
    ):
        super().__init__()
        assert z_grid in (BASE_GRID_4, SRC_GRID_16)
        assert h_grid in (BASE_GRID_4, SRC_GRID_16)
        self.num_views = int(num_views)
        self.z_grid = int(z_grid)
        self.h_grid = int(h_grid)
        self.macro_grid = int(macro_grid)
        self.z_dim = int(z_dim)
        self.h_dim = int(h_dim)
        self.proj_dim = int(proj_dim)
        self.out_dim = 2 * self.num_views * (self.macro_grid * self.macro_grid) * self.proj_dim  # 1536

        if self.z_grid == BASE_GRID_4:
            self.z_projs = nn.ModuleList(
                [nn.Linear(self.z_dim, self.proj_dim) for _ in range(self.num_views)]
            )
        else:
            zk = self.z_grid // self.macro_grid
            self.z_projs = nn.ModuleList(
                [
                    nn.Conv2d(self.z_dim, self.proj_dim, kernel_size=zk, stride=zk, bias=True)
                    for _ in range(self.num_views)
                ]
            )

        self.h_norm = nn.LayerNorm(self.h_dim)
        if self.h_grid == BASE_GRID_4:
            self.h_projs = nn.ModuleList(
                [nn.Linear(self.h_dim, self.proj_dim) for _ in range(self.num_views)]
            )
        else:
            hk = self.h_grid // self.macro_grid
            self.h_projs = nn.ModuleList(
                [
                    nn.Conv2d(self.h_dim, self.proj_dim, kernel_size=hk, stride=hk, bias=True)
                    for _ in range(self.num_views)
                ]
            )
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in (*self.z_projs, *self.h_projs):
            w_flat = mod.weight.view(self.proj_dim, -1)
            nn.init.orthogonal_(w_flat)
            nn.init.zeros_(mod.bias)

    def forward(
        self,
        z_ref: torch.Tensor,
        h_q_raw: torch.Tensor,
        *,
        h_scale: float = 1.0,
        return_parts: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = z_ref.shape[0]
        if self.z_grid == BASE_GRID_4:
            z_v = z_ref.view(B, self.num_views, BASE_GRID_4 * BASE_GRID_4, self.z_dim)
            z_parts = [proj(z_v[:, k]).reshape(B, -1) for k, proj in enumerate(self.z_projs)]
        else:
            G = self.z_grid
            z_v = z_ref.view(B, self.num_views, G, G, self.z_dim).permute(0, 1, 4, 2, 3).contiguous()
            z_parts = [
                proj(z_v[:, k]).permute(0, 2, 3, 1).reshape(B, -1)
                for k, proj in enumerate(self.z_projs)
            ]

        h_normed = self.h_norm(h_q_raw)
        if self.h_grid == BASE_GRID_4:
            h_v = h_normed.view(B, self.num_views, BASE_GRID_4 * BASE_GRID_4, self.h_dim)
            h_parts = [proj(h_v[:, k]).reshape(B, -1) for k, proj in enumerate(self.h_projs)]
        else:
            G = self.h_grid
            h_v = h_normed.view(B, self.num_views, G, G, self.h_dim).permute(0, 1, 4, 2, 3).contiguous()
            h_parts = [
                proj(h_v[:, k]).permute(0, 2, 3, 1).reshape(B, -1)
                for k, proj in enumerate(self.h_projs)
            ]

        z_part = torch.cat(z_parts, dim=-1)  # (B, 768)
        h_part = torch.cat(h_parts, dim=-1)  # (B, 768)
        if float(h_scale) != 1.0:
            h_part = h_part * float(h_scale)
        global_cond = torch.cat([z_part, h_part], dim=-1)  # (B, 1536)
        if return_parts:
            return global_cond, z_part, h_part
        return global_cond


class DemoConditionedLocalDetailReader(nn.Module):
    """Arm C: Shared low-dimensional local Cross-Attention reading sub-cell high-res detail.

    Strict design constraints:
      1. Query = per-coarse-cell Demo-conditioned `z_ref` `(B, 64, 384)`.
      2. Strictly local scope: each coarse cell `(frame, cam, macro_y, macro_x)` attends ONLY to
         its own 16 high-res sub-patches in the same frame and camera (`(B, 64, 16, 768)`).
      3. Shared low-dimensional projection (`d_local=64`, `num_heads=4`, `head_dim=16`) with
         2D local relative positional embeddings (`4x4` sub-grid) preserving sub-cell offsets.
      4. Value uses zero-mean high-res detail relative to the coarse cell mean
         (`p_detail = p_norm - p_norm.mean(dim=2, keepdim=True)`) + zero-mean centered `rel_pos_v`
         so global coarse semantics are NOT redundantly injected and uniform attention yields 0.
      5. Output is normalized (`LayerNorm(384)`) and multiplied by a small-init learnable scalar gate
         (`init=0.05`) before residual addition into `z_ref`.
    """

    def __init__(
        self,
        *,
        z_dim: int = READER_DIM,
        h_dim: int = DINO_DIM,
        local_dim: int = LOCAL_DETAIL_DIM,
        num_heads: int = LOCAL_DETAIL_HEADS,
        sub_grid: int = 4,
        gate_init: float = LOCAL_DETAIL_GATE_INIT,
    ):
        super().__init__()
        assert local_dim % num_heads == 0
        self.z_dim = int(z_dim)
        self.h_dim = int(h_dim)
        self.local_dim = int(local_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.local_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.sub_grid = int(sub_grid)
        self.num_sub_patches = self.sub_grid * self.sub_grid  # 16
        self.gate_init = float(gate_init)

        self.q_norm = nn.LayerNorm(self.z_dim)
        self.patch_norm = nn.LayerNorm(self.h_dim)
        self.q_proj = nn.Linear(self.z_dim, self.local_dim, bias=False)
        self.k_proj = nn.Linear(self.h_dim, self.local_dim, bias=False)
        self.v_proj = nn.Linear(self.h_dim, self.local_dim, bias=False)
        self.q_rms_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_rms_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        self.rel_pos_k = nn.Parameter(torch.empty(1, 1, self.num_sub_patches, self.local_dim))
        self.rel_pos_v = nn.Parameter(torch.empty(1, 1, self.num_sub_patches, self.local_dim))

        self.out_proj = nn.Linear(self.local_dim, self.z_dim, bias=False)
        self.out_norm = nn.LayerNorm(self.z_dim)
        self.detail_gate = nn.Parameter(torch.tensor(self.gate_init, dtype=torch.float32))

        self.register_buffer(
            "_cell_perm_16",
            torch.tensor(_CELL_DERANGEMENT_16, dtype=torch.long),
            persistent=False,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for lin in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
        nn.init.ones_(self.q_rms_norm.weight)
        nn.init.ones_(self.k_rms_norm.weight)
        with torch.no_grad():
            self.rel_pos_k.copy_(_make_2d_subcell_sincos_init(self.sub_grid, self.local_dim, scale=0.02))
            self.rel_pos_v.copy_(_make_2d_subcell_sincos_init(self.sub_grid, self.local_dim, scale=0.02))

    def forward(
        self,
        z_ref: torch.Tensor,
        obs_16x16: torch.Tensor,
        *,
        no_demo: bool = False,
        disable_detail: bool = False,
        shuffle_query: Optional[str] = None,
        return_stats: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, float]]]:
        """
        Args:
            z_ref: `(B, 64, 384)` Demo-conditioned coarse-cell features from Q4 Reader.
            obs_16x16: `(B, 2, 2, 256, 768)` raw high-res DINO query patches.
        Returns:
            gated_delta: `(B, 64, 384)` residual to add to `z_ref`.
            stats: optional dict of gate magnitude, residual contribution ratio, and local attn stats.
        """
        B, N_cells, D_z = z_ref.shape
        assert N_cells == NUM_QUERY_TOKENS_4X4 and D_z == self.z_dim

        if no_demo or disable_detail:
            zero = torch.zeros_like(z_ref)
            stats = None
            if return_stats:
                stats = {
                    "detail_gate": float(self.detail_gate.detach().item()),
                    "detail_abs_gate": float(self.detail_gate.detach().abs().item()),
                    "delta_std": 0.0,
                    "z_ref_std": float(z_ref.detach().float().std().item()),
                    "delta_to_z_std_ratio": 0.0,
                    "delta_to_z_norm_ratio": 0.0,
                    "local_attn_entropy": 0.0,
                    "local_attn_max_w": 0.0,
                }
            return zero, stats

        q_src = z_ref
        if shuffle_query is not None:
            if shuffle_query == "cell":
                # Permute the 16 spatial cells within each (frame, cam) view using fixed derangement
                q_src = q_src.view(B, QUERY_VIEWS, NUM_PATCHES_4X4, D_z)[
                    :, :, self._cell_perm_16, :
                ].reshape(B, N_cells, D_z)
            elif shuffle_query == "batch":
                if B > 1:
                    q_src = torch.roll(q_src, shifts=1, dims=0)
            else:
                raise ValueError(f"Unknown shuffle_query={shuffle_query!r}")

        p_cells = split_16x16_to_cells(obs_16x16).to(dtype=z_ref.dtype)  # (B, 64, 16, 768)
        p_norm = self.patch_norm(p_cells)  # (B, 64, 16, 768)
        # Strictly zero-mean high-res local detail relative to the coarse cell mean
        p_detail = p_norm - p_norm.mean(dim=2, keepdim=True)  # (B, 64, 16, 768)

        q = self.q_proj(self.q_norm(q_src))  # (B, 64, d_local)
        k = self.k_proj(p_norm) + self.rel_pos_k  # (B, 64, 16, d_local)
        rel_v_centered = self.rel_pos_v - self.rel_pos_v.mean(dim=-2, keepdim=True)
        v = self.v_proj(p_detail) + rel_v_centered  # (B, 64, 16, d_local)

        # Reshape for per-cell multi-head attention: (B, 64, H, 1/16, head_dim)
        qh = q.view(B, N_cells, self.num_heads, 1, self.head_dim)
        kh = k.view(B, N_cells, self.num_sub_patches, self.num_heads, self.head_dim).permute(
            0, 1, 3, 2, 4
        )
        vh = v.view(B, N_cells, self.num_sub_patches, self.num_heads, self.head_dim).permute(
            0, 1, 3, 2, 4
        )

        qh = self.q_rms_norm(qh)
        kh = self.k_rms_norm(kh)

        logits = torch.matmul(qh.float(), kh.float().transpose(-2, -1)) * self.scale  # (B, 64, H, 1, 16)
        attn = F.softmax(logits, dim=-1)  # fp32
        ctx = torch.matmul(attn.to(dtype=vh.dtype), vh)  # (B, 64, H, 1, head_dim)
        ctx = ctx.squeeze(3).reshape(B, N_cells, self.local_dim)  # (B, 64, d_local)

        delta_normed = self.out_norm(self.out_proj(ctx))
        gated_delta = self.detail_gate.to(dtype=delta_normed.dtype) * delta_normed

        stats = None
        if return_stats:
            ent = -(attn * torch.log(attn.clamp_min(1e-12))).sum(dim=-1).mean().item()
            max_w = attn.max(dim=-1).values.mean().item()
            d_f = gated_delta.detach().float()
            z_f = z_ref.detach().float()
            d_std = float(d_f.std().item())
            z_std = float(z_f.std().item())
            d_norm = float(d_f.norm(dim=-1).mean().item())
            z_norm = float(z_f.norm(dim=-1).mean().item())
            stats = {
                "detail_gate": float(self.detail_gate.detach().item()),
                "detail_abs_gate": float(self.detail_gate.detach().abs().item()),
                "delta_std": round(d_std, 5),
                "z_ref_std": round(z_std, 5),
                "delta_to_z_std_ratio": round(d_std / max(z_std, 1e-8), 5),
                "delta_to_z_norm_ratio": round(d_norm / max(z_norm, 1e-8), 5),
                "local_attn_entropy": round(float(ent), 4),
                "local_attn_max_w": round(float(max_w), 4),
            }
        return gated_delta, stats


class D51DualScalePolicy(nn.Module):
    """Unified Dual-Scale Query Conditioning Policy for D5.1 (Q4 parity, Arm A, Arm B, Arm C, D5 full16)."""

    def __init__(
        self,
        *,
        action_normalizer: ActionNormalizer,
        arch_mode: str = "arm_c",
        latent_slots: int = NUM_SPATIAL_TOKENS,
        reader_dim: int = READER_DIM,
        reader_heads: int = READER_HEADS,
        reader_layers: int = READER_LAYERS,
        cond_proj_dim: int = COND_PROJ_DIM,
        local_detail_dim: int = LOCAL_DETAIL_DIM,
        local_detail_heads: int = LOCAL_DETAIL_HEADS,
        local_detail_gate_init: float = LOCAL_DETAIL_GATE_INIT,
        unet_down_dims: Sequence[int] = UNET_DOWN_DIMS,
        diffusion_step_embed_dim: int = UNET_DIFFUSION_STEP_DIM,
        kernel_size: int = UNET_KERNEL_SIZE,
        n_groups: int = UNET_N_GROUPS,
        dropout: float = 0.1,
        num_train_timesteps: int = 50,
        num_inference_steps: int = 16,
        input_pertub: float = 0.1,
        use_query_in_norm: bool = True,
        use_demo_in_norm: bool = True,
        demo_alpha_init: Optional[float] = DEFAULT_ALPHA_M_INIT,
        use_qk_rmsnorm: bool = True,
        max_params_limit: Optional[int] = MAX_PARAMS_LIMIT,
    ):
        super().__init__()
        assert arch_mode in VALID_ARCH_MODES, f"Unknown arch_mode={arch_mode!r}"
        self.action_normalizer = action_normalizer
        self.arch_mode = str(arch_mode)
        self.demo_mode = "chunk_32"
        self.latent_slots = int(latent_slots)
        self.reader_dim = int(reader_dim)
        self.reader_heads = int(reader_heads)
        self.reader_layers = int(reader_layers)
        self.cond_proj_dim = int(cond_proj_dim)
        self.local_detail_dim = int(local_detail_dim)
        self.local_detail_heads = int(local_detail_heads)
        self.local_detail_gate_init = float(local_detail_gate_init)
        self.unet_down_dims = tuple(int(x) for x in unet_down_dims)
        self.num_train_timesteps = int(num_train_timesteps)
        self.num_inference_steps = int(num_inference_steps)
        self.input_pertub = float(input_pertub)
        self.use_query_in_norm = bool(use_query_in_norm)
        self.use_demo_in_norm = bool(use_demo_in_norm)
        self.demo_alpha_init = float(demo_alpha_init) if demo_alpha_init is not None else None
        self.use_qk_rmsnorm = bool(use_qk_rmsnorm)

        if self.arch_mode == "q4_parity":
            self.reader_grid = BASE_GRID_4
            self.skip_grid = BASE_GRID_4
            self.use_local_detail = False
        elif self.arch_mode == "d5_full16":
            self.reader_grid = SRC_GRID_16
            self.skip_grid = SRC_GRID_16
            self.use_local_detail = False
        elif self.arch_mode == "arm_a":
            self.reader_grid = SRC_GRID_16
            self.skip_grid = BASE_GRID_4
            self.use_local_detail = False
        elif self.arch_mode == "arm_b":
            self.reader_grid = BASE_GRID_4
            self.skip_grid = SRC_GRID_16
            self.use_local_detail = False
        elif self.arch_mode == "arm_c":
            self.reader_grid = BASE_GRID_4
            self.skip_grid = BASE_GRID_4
            self.use_local_detail = True

        # 1a. Unbound query-side factorized positional embeddings (exact D3 parameter shapes)
        self.query_frame_pos_emb = nn.Parameter(torch.empty(1, QUERY_FRAMES, 1, 1, DINO_DIM))
        self.query_cam_pos_emb = nn.Parameter(torch.empty(1, 1, NUM_CAMERAS, 1, DINO_DIM))
        self.query_spatial_pos_emb = nn.Parameter(torch.empty(1, 1, 1, NUM_PATCHES_4X4, DINO_DIM))
        for p in (self.query_frame_pos_emb, self.query_cam_pos_emb, self.query_spatial_pos_emb):
            nn.init.normal_(p, mean=0.0, std=0.02)

        # 1b. Shared demo spatial slot pos emb `(1, 1, 32, 768)`
        self.slot_pos_emb = nn.Parameter(torch.empty(1, 1, self.latent_slots, DINO_DIM))
        nn.init.normal_(self.slot_pos_emb, mean=0.0, std=0.02)

        # 2. Query / Demo projections (768 -> 384) + learnable scalar `alpha_m`
        self.query_in_norm: nn.Module = nn.LayerNorm(DINO_DIM) if self.use_query_in_norm else nn.Identity()
        self.demo_in_norm: nn.Module = nn.LayerNorm(DINO_DIM) if self.use_demo_in_norm else nn.Identity()
        self.query_in_proj = nn.Linear(DINO_DIM, self.reader_dim)
        self.demo_in_proj = nn.Linear(DINO_DIM, self.reader_dim)
        for lin in (self.query_in_proj, self.demo_in_proj):
            nn.init.orthogonal_(lin.weight)
            nn.init.zeros_(lin.bias)

        if self.demo_alpha_init is not None:
            self.alpha_m: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor(self.demo_alpha_init, dtype=torch.float32)
            )
        else:
            self.register_parameter("alpha_m", None)

        # 3. 4-layer Factorized QK-RMSNorm ReferenceReader (`query_grid` in {4, 16})
        self.reference_reader = FactorizedQKNormReferenceReaderDualScale(
            embed_dim=self.reader_dim,
            num_layers=self.reader_layers,
            num_heads=self.reader_heads,
            max_chunks=MAX_DEMO_LEN,
            tokens_per_step=self.latent_slots,
            query_views=QUERY_VIEWS,
            query_grid=self.reader_grid,
            dropout=float(dropout),
            use_attention_sink=True,
            num_attention_sink_tokens=NUM_ATTENTION_SINKS,
            use_qk_rmsnorm=self.use_qk_rmsnorm,
        )

        # 3b. Arm C Demo-Conditioned Local Detail Reader (strictly inside z_ref stream)
        if self.use_local_detail:
            self.local_detail_reader: Optional[DemoConditionedLocalDetailReader] = (
                DemoConditionedLocalDetailReader(
                    z_dim=self.reader_dim,
                    h_dim=DINO_DIM,
                    local_dim=self.local_detail_dim,
                    num_heads=self.local_detail_heads,
                    sub_grid=SRC_GRID_16 // BASE_GRID_4,
                    gate_init=self.local_detail_gate_init,
                )
            )
        else:
            self.local_detail_reader = None

        # 4. Dual-scale visual skip conditioner -> exact global_cond_dim = 1536
        self.visual_skip_cond = DualScaleVisualSkipConditioner(
            num_views=QUERY_VIEWS,
            z_grid=self.reader_grid,
            h_grid=self.skip_grid,
            macro_grid=BASE_GRID_4,
            z_dim=self.reader_dim,
            h_dim=DINO_DIM,
            proj_dim=self.cond_proj_dim,
        )
        self.global_cond_dim = int(self.visual_skip_cond.out_dim)
        if self.cond_proj_dim == COND_PROJ_DIM:
            assert self.global_cond_dim == GLOBAL_COND_DIM

        # 5. Unmodified ConditionalUnet1D ([128, 256, 512], global_cond_dim=1536)
        self.action_decoder = ConditionalUnet1D(
            input_dim=ACTION_DIM_10D,
            local_cond_dim=None,
            global_cond_dim=self.global_cond_dim,
            diffusion_step_embed_dim=int(diffusion_step_embed_dim),
            down_dims=list(self.unet_down_dims),
            kernel_size=int(kernel_size),
            n_groups=int(n_groups),
            cond_predict_scale=True,
        )

        self.noise_scheduler = DDIMScheduler(
            num_train_timesteps=self.num_train_timesteps,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            set_alpha_to_one=True,
            steps_offset=0,
            prediction_type="epsilon",
        )

        if max_params_limit is not None:
            tot = self.parameter_summary()["total_trainable"]
            assert tot <= int(max_params_limit), (
                f"D51DualScalePolicy({self.arch_mode}) trainable params {tot:,} exceeds {int(max_params_limit):,}!"
            )

    def parameter_summary(self) -> Dict[str, Any]:
        q_pos_n = sum(
            p.numel()
            for p in (
                self.query_frame_pos_emb,
                self.query_cam_pos_emb,
                self.query_spatial_pos_emb,
                self.slot_pos_emb,
            )
            if p is not None and p.requires_grad
        )
        proj_n = sum(
            p.numel()
            for m in (self.query_in_norm, self.query_in_proj, self.demo_in_norm, self.demo_in_proj)
            for p in m.parameters()
            if p.requires_grad
        ) + (self.alpha_m.numel() if (self.alpha_m is not None and self.alpha_m.requires_grad) else 0)
        read_n = sum(p.numel() for p in self.reference_reader.parameters() if p.requires_grad)
        local_n = (
            sum(p.numel() for p in self.local_detail_reader.parameters() if p.requires_grad)
            if self.local_detail_reader is not None
            else 0
        )
        cond_n = sum(p.numel() for p in self.visual_skip_cond.parameters() if p.requires_grad)
        z_proj_n = sum(p.numel() for p in self.visual_skip_cond.z_projs.parameters() if p.requires_grad)
        h_proj_n = sum(p.numel() for p in self.visual_skip_cond.h_projs.parameters() if p.requires_grad)
        unet_n = sum(p.numel() for p in self.action_decoder.parameters() if p.requires_grad)
        tot = q_pos_n + proj_n + read_n + local_n + cond_n + unet_n
        actual_tot = sum(p.numel() for p in self.parameters() if p.requires_grad)
        assert tot == actual_tot, f"Param accounting mismatch: {tot} != {actual_tot}"
        return {
            "query_and_slot_pos_emb": q_pos_n,
            "reader_in_proj": proj_n,
            "reference_reader": read_n,
            "local_detail_reader": local_n,
            "visual_skip_cond": cond_n,
            "visual_skip_z_projs": z_proj_n,
            "visual_skip_h_projs": h_proj_n,
            "action_decoder": unet_n,
            "total_trainable": tot,
        }

    def format_parameter_table(self) -> str:
        ps = self.parameter_summary()
        tot = ps["total_trainable"]
        rows = [
            ("query_and_slot_pos_emb (frame/cam/4x4 + slot32)", ps["query_and_slot_pos_emb"]),
            (
                f"reader_in_proj (qLN={self.use_query_in_norm}, dLN={self.use_demo_in_norm}, alpha_m={self.demo_alpha_init})",
                ps["reader_in_proj"],
            ),
            (
                f"reference_reader ({self.reader_layers}L, d={self.reader_dim}, grid={self.reader_grid}x{self.reader_grid})",
                ps["reference_reader"],
            ),
            (
                f"local_detail_reader (d={self.local_detail_dim}, h={self.local_detail_heads}, gate0={self.local_detail_gate_init})",
                ps["local_detail_reader"],
            ),
            (
                f"visual_skip_cond (z={self.reader_grid}x{self.reader_grid}, h={self.skip_grid}x{self.skip_grid}; z_p={ps['visual_skip_z_projs']:,}, h_p={ps['visual_skip_h_projs']:,})",
                ps["visual_skip_cond"],
            ),
            (
                f"action_decoder (ConditionalUnet1D {list(self.unet_down_dims)}, cond={self.global_cond_dim})",
                ps["action_decoder"],
            ),
        ]
        lines = [f"[D5.1 Policy Parameter Breakdown | arch_mode={self.arch_mode}]"]
        for label, n in rows:
            lines.append(f"  - {label:78s}: {n:11,d} ({n/1e6:6.3f}M, {100.0*n/max(tot,1):5.1f}%)")
        lines.append(f"  => {'TOTAL TRAINABLE':77s}: {tot:11,d} ({tot/1e6:6.3f}M)")
        return "\n".join(lines)

    def get_query_spatial_pos_16x16(self) -> torch.Tensor:
        base = self.query_spatial_pos_emb.view(1, BASE_GRID_4, BASE_GRID_4, DINO_DIM)
        interp = _interp_2d_pos_grid(base, target_grid=SRC_GRID_16)
        return interp.view(1, 1, 1, NUM_PATCHES_16X16, DINO_DIM)

    def _encode_query_4x4(self, obs_4x4: torch.Tensor) -> torch.Tensor:
        B = obs_4x4.shape[0]
        return (
            obs_4x4
            + self.query_frame_pos_emb
            + self.query_cam_pos_emb
            + self.query_spatial_pos_emb
        ).reshape(B, NUM_QUERY_TOKENS_4X4, DINO_DIM)

    def _encode_query_16x16(self, obs_16x16: torch.Tensor) -> torch.Tensor:
        B = obs_16x16.shape[0]
        sp_pos = self.get_query_spatial_pos_16x16()
        return (
            obs_16x16
            + self.query_frame_pos_emb
            + self.query_cam_pos_emb
            + sp_pos
        ).reshape(B, NUM_QUERY_TOKENS_16X16, DINO_DIM)

    def encode_query(
        self,
        obs_16x16: Optional[torch.Tensor] = None,
        *,
        obs_4x4: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(h_q_skip_raw, h_q_reader)` matching `(skip_grid, reader_grid)`."""
        need_4 = (self.reader_grid == BASE_GRID_4) or (self.skip_grid == BASE_GRID_4)
        need_16 = (self.reader_grid == SRC_GRID_16) or (self.skip_grid == SRC_GRID_16)

        h4_raw: Optional[torch.Tensor] = None
        h16_raw: Optional[torch.Tensor] = None

        if need_4:
            if obs_4x4 is None:
                assert obs_16x16 is not None
                obs_4x4 = pool_16x16_to_4x4(obs_16x16)
            h4_raw = self._encode_query_4x4(obs_4x4)
        if need_16:
            assert obs_16x16 is not None
            h16_raw = self._encode_query_16x16(obs_16x16)

        h_reader_raw = h4_raw if self.reader_grid == BASE_GRID_4 else h16_raw
        h_skip_raw = h4_raw if self.skip_grid == BASE_GRID_4 else h16_raw
        assert h_reader_raw is not None and h_skip_raw is not None
        h_q_reader = self.query_in_proj(self.query_in_norm(h_reader_raw))
        return h_skip_raw, h_q_reader

    def project_demo_tokens(
        self,
        m_d_768: torch.Tensor,
        demo_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        m_d_in = m_d_768 + self.slot_pos_emb
        m_d = self.demo_in_proj(self.demo_in_norm(m_d_in))
        if self.alpha_m is not None:
            m_d = m_d * self.alpha_m
        if demo_pad_mask is not None:
            m_d = m_d.masked_fill(demo_pad_mask[:, :, None, None], 0.0)
        return m_d

    def read_demo(
        self,
        h_q_reader: torch.Tensor,
        *,
        demo_pad_mask: Optional[torch.Tensor] = None,
        precomputed_demo_768: Optional[torch.Tensor] = None,
        precomputed_demo: Optional[torch.Tensor] = None,
        no_demo: bool = False,
        need_weights: bool = False,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Dict[str, float]]]:
        B = h_q_reader.shape[0]
        if no_demo:
            T = demo_pad_mask.shape[1] if demo_pad_mask is not None else 1
            z_ref = torch.zeros_like(h_q_reader)
            weights = torch.zeros((B, T), device=h_q_reader.device, dtype=torch.float32)
            sink_mass = torch.zeros((B,), device=h_q_reader.device, dtype=torch.float32)
            if return_diagnostics:
                return z_ref, weights, sink_mass, []
            return z_ref, weights, sink_mass

        if precomputed_demo is not None:
            m_d = precomputed_demo
        else:
            assert precomputed_demo_768 is not None
            m_d = self.project_demo_tokens(precomputed_demo_768, demo_pad_mask=demo_pad_mask)

        T_steps = m_d.shape[1]
        K = self.latent_slots
        m_flat = m_d.reshape(B, T_steps * K, self.reader_dim)
        pad_flat = (
            demo_pad_mask[:, :, None].expand(B, T_steps, K).reshape(B, T_steps * K)
            if demo_pad_mask is not None
            else None
        )

        rr_out = self.reference_reader(
            m_flat,
            h_q_reader,
            demo_pad_mask=pad_flat,
            need_weights=need_weights,
            average_attn_weights=True,
            return_diagnostics=return_diagnostics,
        )
        if return_diagnostics:
            z_ref, attn, diag_list = rr_out
        else:
            z_ref, attn = rr_out
            diag_list = []

        if attn is not None:
            raw_slot = attn[-1].float().mean(dim=1)  # (B, T_steps*K)
            demo_mass = raw_slot.sum(dim=-1)
            sink_mass = (1.0 - demo_mass).clamp(0.0, 1.0)
            step_w = raw_slot.reshape(B, T_steps, K).sum(dim=-1)
            weights = step_w / step_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            sink_mass = torch.zeros((B,), device=h_q_reader.device, dtype=torch.float32)
            if demo_pad_mask is not None:
                valid = (~demo_pad_mask).float()
                weights = valid / valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
            else:
                weights = torch.full(
                    (B, T_steps), 1.0 / max(T_steps, 1), device=h_q_reader.device, dtype=torch.float32
                )

        if return_diagnostics:
            return z_ref, weights, sink_mass, diag_list
        return z_ref, weights, sink_mass

    def build_global_cond(
        self,
        z_ref: torch.Tensor,
        h_q_skip_raw: torch.Tensor,
        obs_16x16: Optional[torch.Tensor] = None,
        *,
        no_demo: bool = False,
        h_scale: float = 1.0,
        disable_local_detail: bool = False,
        shuffle_local_query: Optional[str] = None,
        return_aux: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, Any]]:
        z_fused = z_ref
        local_stats: Optional[Dict[str, float]] = None
        if self.local_detail_reader is not None:
            assert obs_16x16 is not None, "Arm C requires obs_16x16 for local detail reading"
            gated_delta, local_stats = self.local_detail_reader(
                z_ref,
                obs_16x16,
                no_demo=no_demo,
                disable_detail=disable_local_detail,
                shuffle_query=shuffle_local_query,
                return_stats=return_aux,
            )
            z_fused = z_ref + gated_delta

        if return_aux:
            global_cond, z_part, h_part = self.visual_skip_cond(
                z_fused.to(dtype=h_q_skip_raw.dtype),
                h_q_skip_raw,
                h_scale=h_scale,
                return_parts=True,
            )
            z_std = float(z_part.detach().float().std().item())
            h_std = float(h_part.detach().float().std().item())
            aux: Dict[str, Any] = {
                "z_part_std": round(z_std, 5),
                "h_part_std": round(h_std, 5),
                "h_to_z_std_ratio": round(h_std / max(z_std, 1e-8), 5),
                "local_detail_stats": local_stats,
            }
            return global_cond, aux

        return self.visual_skip_cond(
            z_fused.to(dtype=h_q_skip_raw.dtype),
            h_q_skip_raw,
            h_scale=h_scale,
            return_parts=False,
        )

    def diffusion_loss(
        self,
        z_ref: torch.Tensor,
        h_q_skip_raw: torch.Tensor,
        actions_10d: torch.Tensor,
        *,
        obs_16x16: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        pertub: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        h_scale: float = 1.0,
        disable_local_detail: bool = False,
        shuffle_local_query: Optional[str] = None,
    ) -> torch.Tensor:
        B = actions_10d.shape[0]
        device = actions_10d.device
        a_norm = self.action_normalizer.normalize(actions_10d.float())
        if noise is None:
            noise = torch.randn_like(a_norm)
        if pertub is None:
            pertub = torch.randn_like(a_norm)
        if timesteps is None:
            timesteps = torch.randint(
                0, self.num_train_timesteps, (B,), device=device, dtype=torch.long
            )

        noisy = self.noise_scheduler.add_noise(a_norm, noise + self.input_pertub * pertub, timesteps)
        global_cond = self.build_global_cond(
            z_ref,
            h_q_skip_raw,
            obs_16x16=obs_16x16,
            no_demo=False,
            h_scale=h_scale,
            disable_local_detail=disable_local_detail,
            shuffle_local_query=shuffle_local_query,
            return_aux=False,
        ).to(dtype=noisy.dtype)
        pred = self.action_decoder(noisy, timesteps, global_cond=global_cond)
        return F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=(1, 2))

    def compute_loss(
        self,
        *,
        obs_16x16: Optional[torch.Tensor] = None,
        obs_4x4: Optional[torch.Tensor] = None,
        actions_10d: torch.Tensor,
        demo_pad_mask: Optional[torch.Tensor] = None,
        precomputed_demo_768: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        pertub: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        need_weights: bool = False,
        disable_local_detail: bool = False,
        shuffle_local_query: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        h_q_skip_raw, h_q_reader = self.encode_query(obs_16x16=obs_16x16, obs_4x4=obs_4x4)
        z_ref, weights, sink_mass = self.read_demo(
            h_q_reader,
            demo_pad_mask=demo_pad_mask,
            precomputed_demo_768=precomputed_demo_768,
            need_weights=need_weights,
        )
        per_sample = self.diffusion_loss(
            z_ref,
            h_q_skip_raw,
            actions_10d,
            obs_16x16=obs_16x16,
            noise=noise,
            pertub=pertub,
            timesteps=timesteps,
            disable_local_detail=disable_local_detail,
            shuffle_local_query=shuffle_local_query,
        )
        loss = per_sample.mean()
        return {
            "loss": loss,
            "action_loss": loss,
            "weights": weights,
            "chunk_weights": weights,
            "sink_mass": sink_mass,
        }

    def forward(self, **kwargs: Any) -> Dict[str, torch.Tensor]:
        return self.compute_loss(**kwargs)

    def diagnose_reader(
        self,
        *,
        obs_16x16: torch.Tensor,
        actions_10d: torch.Tensor,
        demo_pad_mask: Optional[torch.Tensor] = None,
        precomputed_demo_768: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Compute per-layer Q/K/V norms, attention entropy, sink mass, h_part/z_part ratio, and Arm C stats."""
        was_training = self.training
        self.eval()
        self.zero_grad(set_to_none=True)
        with torch.enable_grad():
            h_q_skip_raw, h_q_reader = self.encode_query(obs_16x16=obs_16x16)
            assert precomputed_demo_768 is not None
            m_d = self.project_demo_tokens(precomputed_demo_768, demo_pad_mask=demo_pad_mask)
            valid_md = (
                m_d[~demo_pad_mask] if demo_pad_mask is not None else m_d.reshape(-1, self.reader_dim)
            )
            md_std = float(valid_md.detach().float().std().item())
            hq_std = float(h_q_reader.detach().float().std().item())

            z_ref, weights, sink_mass, layer_diags = self.read_demo(
                h_q_reader,
                demo_pad_mask=demo_pad_mask,
                precomputed_demo=m_d,
                need_weights=True,
                return_diagnostics=True,
            )
            global_cond, cond_aux = self.build_global_cond(
                z_ref,
                h_q_skip_raw,
                obs_16x16=obs_16x16,
                no_demo=False,
                return_aux=True,
            )
            B = actions_10d.shape[0]
            a_norm = self.action_normalizer.normalize(actions_10d.float())
            noise = torch.randn_like(a_norm)
            pertub = torch.randn_like(a_norm)
            timesteps = torch.randint(
                0, self.num_train_timesteps, (B,), device=actions_10d.device, dtype=torch.long
            )
            noisy = self.noise_scheduler.add_noise(a_norm, noise + self.input_pertub * pertub, timesteps)
            pred = self.action_decoder(noisy, timesteps, global_cond=global_cond.to(dtype=noisy.dtype))
            loss = F.mse_loss(pred.float(), noise.float())
            loss.backward()

            sink_grad_norm = 0.0
            sink_param_norm = 0.0
            if self.reference_reader.attention_sink_tokens is not None:
                st = self.reference_reader.attention_sink_tokens
                sink_param_norm = float(st.detach().float().norm().item())
                if st.grad is not None:
                    sink_grad_norm = float(st.grad.detach().float().norm().item())

            alpha_val = float(self.alpha_m.detach().item()) if self.alpha_m is not None else None
            alpha_grad = (
                float(self.alpha_m.grad.detach().item())
                if (self.alpha_m is not None and self.alpha_m.grad is not None)
                else None
            )
        self.zero_grad(set_to_none=True)
        if was_training:
            self.train()

        mean_ent = (
            float(sum(d["attn_entropy"] for d in layer_diags) / len(layer_diags))
            if layer_diags
            else 0.0
        )
        last_ent = float(layer_diags[-1]["attn_entropy"]) if layer_diags else 0.0
        return {
            "arch_mode": self.arch_mode,
            "reader_grid": self.reader_grid,
            "skip_grid": self.skip_grid,
            "use_local_detail": self.use_local_detail,
            "num_reader_query_tokens": self.reference_reader.num_query_tokens,
            "sample_demo_steps": int(precomputed_demo_768.shape[1]),
            "sample_demo_tokens": int(precomputed_demo_768.shape[1] * self.latent_slots),
            "hq_reader_std": round(hq_std, 4),
            "md_reader_std": round(md_std, 4),
            "z_part_std": cond_aux["z_part_std"],
            "h_part_std": cond_aux["h_part_std"],
            "h_to_z_std_ratio": cond_aux["h_to_z_std_ratio"],
            "local_detail_stats": cond_aux["local_detail_stats"],
            "alpha_m": round(alpha_val, 5) if alpha_val is not None else None,
            "alpha_m_grad": round(alpha_grad, 6) if alpha_grad is not None else None,
            "sink_param_norm": round(sink_param_norm, 5),
            "sink_grad_norm": round(sink_grad_norm, 6),
            "last_layer_sink_mass": round(float(sink_mass.mean().item()), 5),
            "last_layer_max_w": round(float(weights.max(dim=-1).values.mean().item()), 5),
            "mean_attn_entropy": round(mean_ent, 4),
            "last_layer_attn_entropy": round(last_ent, 4),
            "layers": layer_diags,
        }

    @torch.inference_mode()
    def predict_action(
        self,
        obs_16x16: Optional[torch.Tensor] = None,
        *,
        obs_4x4: Optional[torch.Tensor] = None,
        demo_pad_mask: Optional[torch.Tensor] = None,
        precomputed_demo_768: Optional[torch.Tensor] = None,
        precomputed_demo: Optional[torch.Tensor] = None,
        init_noise: Optional[torch.Tensor] = None,
        no_demo: bool = False,
        need_weights: bool = False,
        h_scale: float = 1.0,
        disable_local_detail: bool = False,
        shuffle_local_query: Optional[str] = None,
        return_aux: bool = False,
    ) -> Dict[str, Any]:
        ref_t = obs_16x16 if obs_16x16 is not None else obs_4x4
        assert ref_t is not None
        B = ref_t.shape[0]
        device = ref_t.device
        h_q_skip_raw, h_q_reader = self.encode_query(obs_16x16=obs_16x16, obs_4x4=obs_4x4)
        z_ref, weights, sink_mass = self.read_demo(
            h_q_reader,
            demo_pad_mask=demo_pad_mask,
            precomputed_demo_768=precomputed_demo_768,
            precomputed_demo=precomputed_demo,
            no_demo=no_demo,
            need_weights=need_weights,
        )
        if return_aux:
            global_cond, aux = self.build_global_cond(
                z_ref,
                h_q_skip_raw,
                obs_16x16=obs_16x16,
                no_demo=no_demo,
                h_scale=h_scale,
                disable_local_detail=disable_local_detail,
                shuffle_local_query=shuffle_local_query,
                return_aux=True,
            )
        else:
            global_cond = self.build_global_cond(
                z_ref,
                h_q_skip_raw,
                obs_16x16=obs_16x16,
                no_demo=no_demo,
                h_scale=h_scale,
                disable_local_detail=disable_local_detail,
                shuffle_local_query=shuffle_local_query,
                return_aux=False,
            )
            aux = None

        traj = (
            init_noise.to(device=device, dtype=torch.float32).clone()
            if init_noise is not None
            else torch.randn(
                (B, ACTION_HORIZON, ACTION_DIM_10D), device=device, dtype=torch.float32
            )
        )
        self.noise_scheduler.set_timesteps(self.num_inference_steps, device=device)
        for t in self.noise_scheduler.timesteps:
            t_b = t.expand(B) if t.ndim == 0 else t
            eps = self.action_decoder(
                traj.to(dtype=global_cond.dtype), t_b, global_cond=global_cond
            ).float()
            traj = self.noise_scheduler.step(eps, t, traj).prev_sample

        action_10d = self.action_normalizer.unnormalize(traj)
        out: Dict[str, Any] = {
            "action_10d": action_10d,
            "weights": weights,
            "chunk_weights": weights,
            "sink_mass": sink_mass,
        }
        if return_aux:
            out["aux"] = aux
        return out


def convert_d3_state_dict_to_d51_q4(d3_state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Map exact D3 (`D2CompactPolicy`) state_dict into `D51DualScalePolicy(arch_mode='q4_parity')`."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in d3_state_dict.items():
        if k == "reference_reader.prompt_current_obs_pos_emb":
            out["reference_reader.prompt_current_obs_pos_emb_4x4"] = v.view(
                QUERY_VIEWS, BASE_GRID_4, BASE_GRID_4, -1
            ).clone()
        else:
            out[k] = v.clone()
    return out


def load_d51_policy_from_ckpt(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
) -> Tuple[D51DualScalePolicy, Dict[str, Any]]:
    pl = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    an = pl["action_normalizer"]
    normalizer = ActionNormalizer(scale=an["scale"], offset=an["offset"])
    policy = D51DualScalePolicy(
        action_normalizer=normalizer,
        arch_mode=str(cfg["arch_mode"]),
        latent_slots=int(cfg.get("latent_slots", NUM_SPATIAL_TOKENS)),
        reader_dim=int(cfg.get("reader_dim", READER_DIM)),
        reader_heads=int(cfg.get("reader_heads", READER_HEADS)),
        reader_layers=int(cfg.get("reader_layers", READER_LAYERS)),
        cond_proj_dim=int(cfg.get("cond_proj_dim", COND_PROJ_DIM)),
        local_detail_dim=int(cfg.get("local_detail_dim", LOCAL_DETAIL_DIM)),
        local_detail_heads=int(cfg.get("local_detail_heads", LOCAL_DETAIL_HEADS)),
        local_detail_gate_init=float(cfg.get("local_detail_gate_init", LOCAL_DETAIL_GATE_INIT)),
        unet_down_dims=tuple(cfg.get("unet_down_dims", UNET_DOWN_DIMS)),
        dropout=float(cfg.get("dropout", 0.1)),
        use_query_in_norm=bool(cfg.get("use_query_in_norm", True)),
        use_demo_in_norm=bool(cfg.get("use_demo_in_norm", True)),
        demo_alpha_init=cfg.get("demo_alpha_init", DEFAULT_ALPHA_M_INIT),
        use_qk_rmsnorm=bool(cfg.get("use_qk_rmsnorm", True)),
    )
    policy.load_state_dict(pl["policy_state_dict"], strict=True)
    policy.to(torch.device(device)).eval()
    return policy, pl


__all__ = [
    "D51DualScalePolicy",
    "DemoConditionedLocalDetailReader",
    "DualScaleVisualSkipConditioner",
    "FactorizedQKNormReferenceReaderDualScale",
    "OnlineDINOv2P16x16Encoder",
    "convert_d3_state_dict_to_d51_q4",
    "load_d51_policy_from_ckpt",
    "pool_16x16_to_4x4",
    "split_16x16_to_cells",
]
