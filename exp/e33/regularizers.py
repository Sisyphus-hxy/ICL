"""E33 Global Geometric Regularizers acting strictly on `z_op` (1536D).

All three regularizers operate ONLY on the `z_op = b_u[:, :, :384]` slice reshaped to
`(B, 1536)` in float32, without modifying `LocalBehaviorEncoder`, `UnifiedReuseModule`,
or any downstream predictor:

  1. `mean_centering`:
       L_mean = || mean(z_op_normalized) ||^2
  2. `uniformity` (Wang & Isola, ICML 2020):
       L_uni = log E_{i != j}[ exp(-t * || z_i - z_j ||^2) ],  t = 2.0
  3. `vicreg` (Bardes et al., ICLR 2022, full 1536x1536 covariance):
       L_var = (1 / D) * sum_d ReLU(gamma - sqrt(Var(z_d) + eps))
       L_cov = (1 / D) * sum_{i != j} Cov(z)_{ij}^2
       L_vic = L_var + cov_weight * L_cov
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def compute_mean_centering_loss(
    z_op: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Batch mean-centering loss on L2-normalized `z_op` (1536D)."""
    B = z_op.shape[0]
    zf = z_op.float().reshape(B, -1)
    zn = F.normalize(zf, dim=-1, eps=eps)
    mu = zn.mean(dim=0)
    loss = mu.square().sum()
    with torch.no_grad():
        # Exact relation: ||mean(zn)||^2 = (1 + (B-1)*mean_offdiag_cos) / B
        off_cos = (loss * float(B) - 1.0) / max(float(B - 1), 1.0)
    return loss, {
        "geo_reg_loss": loss.detach(),
        "geo_reg_mean_sq": loss.detach(),
        "geo_reg_mean_norm": mu.norm().detach(),
        "geo_reg_batch_aniso": off_cos.detach(),
    }


def compute_uniformity_loss(
    z_op: torch.Tensor,
    *,
    t: float = 2.0,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Hyperspherical Uniformity loss (Wang & Isola 2020) on L2-normalized `z_op` (1536D).

    Computes `log E_{i != j}[exp(-t * ||z_i - z_j||^2)]` using exact log-sum-exp over all
    `B * (B - 1)` off-diagonal pairs in the batch.
    """
    B = z_op.shape[0]
    zf = z_op.float().reshape(B, -1)
    zn = F.normalize(zf, dim=-1, eps=eps)
    sim = zn @ zn.T
    sq_dist = (2.0 - 2.0 * sim).clamp_min(0.0)
    off = ~torch.eye(B, device=zn.device, dtype=torch.bool)
    neg_t_d2 = -float(t) * sq_dist[off]
    loss = torch.logsumexp(neg_t_d2, dim=0) - math.log(int(neg_t_d2.numel()))
    with torch.no_grad():
        off_cos = sim[off].mean()
        # Shifted positive proxy for monitoring only (zero effect on gradient)
        unif_val = loss.detach()
    return loss, {
        "geo_reg_loss": unif_val,
        "geo_reg_unif_t2": unif_val,
        "geo_reg_batch_aniso": off_cos.detach(),
    }


def compute_vicreg_zop_loss(
    z_op: torch.Tensor,
    *,
    std_target: float = 1.0,
    cov_weight: float = 0.04,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Full-1536D VICReg-style Variance + Covariance Regularization on `z_op`.

    Unlike the weak block-512D anti-collapse helper in `compute_vicreg_loss` (which ignored
    cross-token / cross-block correlations and divided by `D*(D-1)` with weight `0.005`),
    this computes the exact full `(1536, 1536)` covariance matrix per Bardes et al. (2022):
      - `l_var = mean_d ReLU(std_target - sqrt(Var(z_d) + eps))`
      - `l_cov = (1 / D) * sum_{i != j} C_{ij}^2`
      - `loss = l_var + cov_weight * l_cov` (default `cov_weight = 1/25 = 0.04`).
    """
    B = z_op.shape[0]
    x = z_op.float().reshape(B, -1)
    D = x.shape[1]
    xc = x - x.mean(dim=0, keepdim=True)
    std = torch.sqrt(xc.var(dim=0, unbiased=False) + eps)
    l_var = F.relu(float(std_target) - std).mean()

    cov = (xc.T @ xc) / max(float(B - 1), 1.0)
    off = ~torch.eye(D, device=x.device, dtype=torch.bool)
    l_cov = cov[off].square().sum() / float(D)

    loss = l_var + float(cov_weight) * l_cov
    with torch.no_grad():
        zn = F.normalize(x, dim=-1, eps=1e-6)
        off_b = ~torch.eye(B, device=x.device, dtype=torch.bool)
        aniso = (zn @ zn.T)[off_b].mean()
        cov_off_rms = cov[off].square().mean().sqrt()
    return loss, {
        "geo_reg_loss": loss.detach(),
        "geo_reg_vic_var": l_var.detach(),
        "geo_reg_vic_cov": l_cov.detach(),
        "geo_reg_zop_std_mean": std.mean().detach(),
        "geo_reg_zop_std_min": std.min().detach(),
        "geo_reg_cov_off_rms": cov_off_rms.detach(),
        "geo_reg_batch_aniso": aniso.detach(),
    }


def compute_e33_geo_reg_loss(
    reg_type: str,
    z_op: torch.Tensor,
    *,
    unif_t: float = 2.0,
    vic_std_target: float = 1.0,
    vic_cov_weight: float = 0.04,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Unified dispatcher for E33 global geometric regularizers on `z_op`."""
    if reg_type in ("none", "none_base"):
        return z_op.new_zeros(()), {}
    if reg_type == "mean_centering":
        return compute_mean_centering_loss(z_op)
    if reg_type == "uniformity":
        return compute_uniformity_loss(z_op, t=unif_t)
    if reg_type == "vicreg":
        return compute_vicreg_zop_loss(
            z_op, std_target=vic_std_target, cov_weight=vic_cov_weight
        )
    raise ValueError(f"Unknown E33 reg_type: {reg_type}")
