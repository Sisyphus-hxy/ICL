"""Shared, codebook-free Finite Scalar Quantization (FSQ) for D3-StructCode.

References:
  Mentzer et al., "Finite Scalar Quantization: VQ-VAE Made Simple", ICLR 2024.
  - Zero learnable codebook parameters.
  - Shared across all cameras, spatial cells, and episodes.
  - Straight-Through Estimator (STE) for end-to-end gradient flow.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn


class FiniteScalarQuantizer(nn.Module):
    """Codebook-free Finite Scalar Quantizer with STE and usage diagnostics."""

    def __init__(self, levels: Tuple[int, ...] = (8, 5, 5, 5), eps: float = 1e-3):
        super().__init__()
        assert len(levels) >= 1 and all(int(l) >= 2 for l in levels), f"Invalid levels={levels}"
        self.levels: Tuple[int, ...] = tuple(int(l) for l in levels)
        self.dim: int = len(self.levels)
        self.num_codes: int = int(math.prod(self.levels))
        self.eps: float = float(eps)

        levels_t = torch.tensor(self.levels, dtype=torch.float32)
        half_l = (levels_t - 1.0) * (1.0 - self.eps) / 2.0
        offset = torch.where(levels_t % 2 == 0, 0.5, 0.0)
        shift = torch.tan(offset / half_l)
        half_width = (levels_t - 1.0) / 2.0

        basis = []
        acc = 1
        for l_val in self.levels:
            basis.append(acc)
            acc *= l_val

        self.register_buffer("levels_t", levels_t)
        self.register_buffer("half_l", half_l)
        self.register_buffer("offset", offset)
        self.register_buffer("shift", shift)
        self.register_buffer("half_width", half_width)
        self.register_buffer("basis", torch.tensor(basis, dtype=torch.long))
        self.register_buffer("int_offset", (levels_t // 2).long())

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize `(..., D_fsq)` -> `(z_q in [-1, 1], flat_indices in [0, num_codes-1])`."""
        zf = z.float()
        z_bounded = torch.tanh(zf + self.shift) * self.half_l - self.offset
        z_rounded = torch.round(z_bounded)
        z_q_raw = z_bounded + (z_rounded - z_bounded).detach()
        z_q = (z_q_raw + self.offset) / self.half_width

        per_dim_idx = (z_rounded.long() + self.int_offset).clamp(
            min=torch.zeros_like(self.int_offset),
            max=(self.levels_t.long() - 1),
        )
        flat_idx = (per_dim_idx * self.basis).sum(dim=-1)
        return z_q, flat_idx

    @torch.no_grad()
    def compute_code_stats(self, flat_idx: torch.Tensor) -> Dict[str, float]:
        """Compute active code usage, perplexity, and top-1 collapse rate."""
        flat = flat_idx.reshape(-1)
        n_tot = max(int(flat.numel()), 1)
        counts = torch.bincount(flat, minlength=self.num_codes).float()
        used = int((counts > 0).sum().item())
        probs = counts / float(n_tot)
        nz = probs[probs > 0]
        entropy = float(-(nz * nz.log()).sum().item())
        perplexity = float(math.exp(entropy))
        top1_frac = float(probs.max().item())
        return {
            "fsq_used_codes": float(used),
            "fsq_code_usage": float(used) / float(self.num_codes),
            "fsq_perplexity": perplexity,
            "fsq_norm_perplexity": perplexity / float(self.num_codes),
            "fsq_top1_frac": top1_frac,
        }


class D3StructCodeBottleneck(nn.Module):
    """Factorizes raw `z_op (384D)` into `[z_proto (192D, FSQ), z_geom (192D, continuous)]`."""

    def __init__(
        self,
        proto_dim: int = 192,
        geom_dim: int = 192,
        levels: Tuple[int, ...] = (8, 5, 5, 5),
    ):
        super().__init__()
        self.proto_dim = int(proto_dim)
        self.geom_dim = int(geom_dim)
        self.fsq = FiniteScalarQuantizer(levels=levels)
        self.to_fsq = nn.Linear(self.proto_dim, self.fsq.dim)
        self.from_fsq = nn.Linear(self.fsq.dim, self.proto_dim)
        self.norm_out = nn.LayerNorm(self.proto_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.to_fsq.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.to_fsq.bias)
        nn.init.normal_(self.from_fsq.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.from_fsq.bias)
        nn.init.ones_(self.norm_out.weight)
        nn.init.zeros_(self.norm_out.bias)

    def forward(
        self, z_op_raw: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z_op_raw: `(..., 384)` raw operator tensor from `D2SpatialBehaviorEncoder`.
        Returns:
            z_op_struct: `(..., 384)` `[z_proto, z_geom]`
            z_proto    : `(..., 192)` quantized prototype embedding
            z_geom     : `(..., 192)` continuous geometry residual
            code_idx   : `(...)` integer FSQ code index in `[0, num_codes-1]`
        """
        raw_proto = z_op_raw[..., : self.proto_dim]
        z_geom = z_op_raw[..., self.proto_dim :]
        u = self.to_fsq(raw_proto.float())
        u_q, code_idx = self.fsq(u)
        z_proto = self.norm_out(self.from_fsq(u_q)).to(dtype=z_op_raw.dtype)
        z_op_struct = torch.cat([z_proto, z_geom], dim=-1)
        return z_op_struct, z_proto, z_geom, code_idx
