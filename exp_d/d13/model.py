"""D13 Multi-Source Behavior Model (Strictly Inheriting 42.57M D2/D3 Backbone + cuDNN FlashAttention).

Strictly preserves every architectural invariant of D2 (`LAM_Base`) & D3 (`D3-CellReuse`):
  - Exact 42,573,312-parameter `D2SpatialBehaviorEncoder` (`(B, 4, 2, 16, 768) -> (B, 32, 768)`).
  - Exact `W=0` chunk-independent encoding, `[z_ctx (384D), z_op (384D)]` split.
  - Exact D2 LAM self-supervised latent dynamics objective (`compute_lam_loss`).
  - Exact D3-CellReuse mechanism when `active_cell_reuse=True`:
      Active-Cell Top-8, Global Router `K=16`, Per-Cell FiLM `D3CellFuturePredictor`,
      and export-time `bg_floor=0.05` soft saliency gating.
  - ZERO D10 diff loss, ZERO D11 Reader, ZERO FSQ/StructCode, ZERO metric loss, ZERO extra
    encoder parameters or domain-specific encoders.

Multi-source additions (purely calibration, acceleration & monitoring — zero architectural bloat):
  1. PyTorch 2.8 built-in cuDNN FlashAttention (`SDPBackend.CUDNN_ATTENTION` primary backend).
  2. Per-domain frozen `target_y_rms` buffers (`target_y_rms_libero`, `target_y_rms_droid`)
     calibrated at multi-source Stage-1 freeze (`y_rms_mode in {"per_domain", "shared", "auto"}`).
  3. Proper DDP active-cell `all_gather` when `use_ddp_gather=True`.
  4. Detailed per-domain monitoring stats: raw/normed target scale, Active-Cell camera/spatial
     distribution, Router donor coverage/Gini/cross-pos/same-cam, and LAM/Reuse future metrics.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from e37.model import ddp_all_gather_no_grad, ddp_all_gather_with_grad
from exp_d.d2.model import make_static_twin_p4x4, module_sha256
from exp_d.d3.model import (
    D3BehaviorModel,
    D3FrozenBehaviorEncoder,
    compute_self_supervised_saliency,
    load_frozen_d3_encoder,
)

from . import (
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    CTX_DIM,
    DINO_DIM,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    EXPECTED_ENCODER_PARAMS,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
    TOP_K_ACTIVE_CELLS,
)

_CUDNN_SDPA_BACKENDS = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]


def sdpa_cudnn_context(is_cuda: bool):
    """Enable PyTorch 2.8 cuDNN FlashAttention with safe fallback on non-CUDA / unsupported shapes."""
    return sdpa_kernel(_CUDNN_SDPA_BACKENDS) if is_cuda else nullcontext()


def compute_router_coverage_stats(W: torch.Tensor) -> Dict[str, float]:
    """Compute donor coverage, effective donor pool size, and column Gini from Router weights `(Q, D)`."""
    with torch.no_grad():
        wf = W.detach().float()
        D = int(wf.shape[1])
        col_mass = wf.mean(dim=0)  # sums to 1.0 over D donors
        active_donors = float((col_mass > (1.0 / (10.0 * max(D, 1)))).float().mean().item())
        # Top-1 unique donor fraction
        top1_ids = wf.argmax(dim=-1)
        unique_top1_frac = float(torch.unique(top1_ids).numel() / max(D, 1))
        # Effective donor pool size exp(H(col_mass))
        p = col_mass.clamp_min(1e-12)
        eff_pool = float(torch.exp(-(p * p.log()).sum()).item())
        # Gini coefficient of donor usage
        sorted_c, _ = torch.sort(col_mass)
        idx = torch.arange(1, D + 1, device=wf.device, dtype=torch.float32)
        gini = float(((2.0 * idx - D - 1.0) * sorted_c).sum().item() / max(D * sorted_c.sum().item(), 1e-12))
    return {
        "active_donor_frac": round(active_donors, 4),
        "unique_top1_donor_frac": round(unique_top1_frac, 4),
        "eff_donor_pool": round(eff_pool, 2),
        "eff_donor_pool_frac": round(eff_pool / max(D, 1), 4),
        "donor_col_gini": round(gini, 4),
    }


def compute_active_cell_distribution(
    tgt_reuse: torch.Tensor,
    *,
    top_k: int = TOP_K_ACTIVE_CELLS,
    bg_floor: float = BG_SALIENCY_FLOOR,
) -> Dict[str, Any]:
    """Summarize Active-Cell Top-8 spatial & camera distribution on `(B, 32, 384)` target."""
    with torch.no_grad():
        gate, top_idx, is_top, s_norm = compute_self_supervised_saliency(
            tgt_reuse, top_k=top_k, bg_floor=bg_floor
        )
        s_raw = tgt_reuse.float().norm(dim=-1)  # (B, 32)
        cam_of_top = top_idx // NUM_PATCHES_4X4  # 0 = ext, 1 = wrist
        cam0_frac = float((cam_of_top == 0).float().mean().item())
        cam1_frac = 1.0 - cam0_frac

        top_energy = s_raw[is_top].square().sum()
        tot_energy = s_raw.square().sum().clamp_min(1e-12)
        top8_energy_share = float((top_energy / tot_energy).item())

        top8_mean_sal = float(s_norm[is_top].mean().item())
        bot24_mean_sal = float(s_norm[~is_top].mean().item())
        bot24_over_top8_raw = bot24_mean_sal / max(top8_mean_sal, 1e-8)

        gate_top = float(gate[is_top].mean().item())
        gate_bot = float(gate[~is_top].mean().item())
        bot24_over_top8_gated = gate_bot / max(gate_top, 1e-8)

        # Selection histogram across all 32 cells
        counts = torch.bincount(top_idx.reshape(-1), minlength=NUM_SPATIAL_TOKENS).float()
        probs = (counts / counts.sum().clamp_min(1.0)).clamp_min(1e-12)
        spatial_ent = float(-(probs * probs.log()).sum().item())
        spatial_eff_cells = float(torch.exp(torch.tensor(spatial_ent)).item())

    return {
        "cam0_top8_frac": round(cam0_frac, 4),
        "cam1_top8_frac": round(cam1_frac, 4),
        "top8_energy_share": round(top8_energy_share, 4),
        "bot24_over_top8_raw_sal": round(bot24_over_top8_raw, 4),
        "bot24_over_top8_gated": round(bot24_over_top8_gated, 4),
        "spatial_entropy": round(spatial_ent, 4),
        "spatial_eff_cells": round(spatial_eff_cells, 2),
        "cell_selection_probs": [round(float(x), 4) for x in probs.cpu().tolist()],
    }


class D13MultiSourceModel(D3BehaviorModel):
    """D13 Multi-Source Model (`D13-LAM` & `D13-Reuse`) with cuDNN SDPA & per-domain target RMS."""

    def __init__(
        self,
        *,
        active_cell_reuse: bool = True,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        top_k_donors: int = CELL_TOP_K_DONORS,
        y_rms_mode: str = "per_domain",
        init_seed: int = 42,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        state_dim: int = STATE_DIM,
        top1_reuse_weight: float = 0.40,
        init_temp: float = 0.07,
        static_alpha: float = STATIC_ALPHA,
        dropout: float = ENC_DROPOUT,
    ):
        assert y_rms_mode in ("per_domain", "shared", "auto"), f"Invalid y_rms_mode={y_rms_mode!r}"
        super().__init__(
            active_cell_reuse=active_cell_reuse,
            struct_code=False,  # Strictly OFF in D13 (no FSQ)
            top_k_active_cells=top_k_active_cells,
            init_seed=init_seed,
            num_st_layers=num_st_layers,
            state_dim=state_dim,
            top_k_donors=top_k_donors,
            top1_reuse_weight=top1_reuse_weight,
            init_temp=init_temp,
            static_alpha=static_alpha,
            dropout=dropout,
        )
        # Hard-assert exact 42.57M encoder parameter count!
        enc_n = sum(p.numel() for p in self.local_encoder.parameters())
        assert enc_n == EXPECTED_ENCODER_PARAMS, (
            f"Encoder param count mismatch: got {enc_n:,}, expected {EXPECTED_ENCODER_PARAMS:,}"
        )

        self.y_rms_mode = str(y_rms_mode)
        self.register_buffer("target_y_rms_libero", torch.ones(1, dtype=torch.float32))
        self.register_buffer("target_y_rms_droid", torch.ones(1, dtype=torch.float32))
        self.register_buffer("target_y_rms_pooled", torch.ones(1, dtype=torch.float32))
        self.register_buffer("use_per_domain_y_rms", torch.tensor([y_rms_mode == "per_domain"], dtype=torch.bool))

    def get_domain_y_rms(self, domain: Optional[str] = None) -> torch.Tensor:
        if bool(self.use_per_domain_y_rms.item()) and domain is not None:
            if domain.startswith("libero"):
                return self.target_y_rms_libero.clamp_min(1e-3)
            if domain.startswith("droid"):
                return self.target_y_rms_droid.clamp_min(1e-3)
        return self.target_y_rms.clamp_min(1e-3)

    @torch.no_grad()
    def set_calibrated_y_rms(
        self,
        *,
        rms_libero: float,
        rms_droid: float,
        auto_ratio_threshold: float = 1.10,
    ) -> Dict[str, Any]:
        """Set frozen per-domain & pooled `target_y_rms` buffers at Stage-1 completion."""
        rl = max(float(rms_libero), 1e-3)
        rd = max(float(rms_droid), 1e-3)
        rp = max(float(((rl ** 2 + rd ** 2) * 0.5) ** 0.5), 1e-3)
        ratio = max(rl / rd, rd / rl)

        self.target_y_rms_libero.fill_(rl)
        self.target_y_rms_droid.fill_(rd)
        self.target_y_rms_pooled.fill_(rp)

        if self.y_rms_mode == "per_domain":
            use_pd = True
        elif self.y_rms_mode == "shared":
            use_pd = False
        else:
            use_pd = ratio > float(auto_ratio_threshold)
        self.use_per_domain_y_rms.fill_(use_pd)
        # Keep base `target_y_rms` aligned with LIBERO (or pooled when shared) for export compatibility
        self.target_y_rms.fill_(rl if use_pd else rp)
        return {
            "y_rms_mode": self.y_rms_mode,
            "use_per_domain_y_rms": bool(use_pd),
            "target_y_rms_libero": round(rl, 6),
            "target_y_rms_droid": round(rd, 6),
            "target_y_rms_pooled": round(rp, 6),
            "droid_over_libero_ratio": round(rd / rl, 4),
        }

    def encode_local_behavior(
        self, clip_patches: torch.Tensor, clip_pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        with sdpa_cudnn_context(clip_patches.is_cuda):
            return self.local_encoder(clip_patches, clip_pad_mask=clip_pad_mask)

    @torch.no_grad()
    def encode_e38b_anchor_signals(
        self,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        clip_fut: torch.Tensor,
        pad_fut: Optional[torch.Tensor],
        *,
        domain: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute stop-gradient frozen multi-source E0 signals with per-domain y_rms normalization."""
        enc = self.anchor_encoder
        enc.eval()
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with sdpa_cudnn_context(clip_curr.is_cuda), amp_ctx:
            z0_curr = self.extract_z_op(enc(clip_curr, clip_pad_mask=pad_curr)).float()
            z0_fut = self.extract_z_op(enc(clip_fut, clip_pad_mask=pad_fut)).float()
            pad_c1 = pad_curr[:, :1] if pad_curr is not None else None
            ctx_reuse = self.extract_z_op(enc(clip_curr[:, :1], clip_pad_mask=pad_c1)).float()
            st_fut = make_static_twin_p4x4(clip_fut, pad_fut)
            c0_fut = self.extract_z_op(enc(st_fut, clip_pad_mask=pad_fut)).float()

        y_raw = z0_fut - self.static_alpha * c0_fut
        y_raw_rms = y_raw.square().mean().sqrt().clamp_min(1e-6)
        denom = self.get_domain_y_rms(domain)
        tgt_reuse = y_raw / denom
        return {
            "z0_curr": z0_curr.detach(),
            "ctx_reuse": ctx_reuse.detach(),
            "tgt_reuse": tgt_reuse.detach(),
            "y_raw_rms": y_raw_rms.detach(),
            "y_norm_rms": tgt_reuse.square().mean().sqrt().detach(),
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
        domain: Optional[str] = None,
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
            b_curr = self.encode_local_behavior(clip_curr, pad_curr)
        self._last_b_curr = b_curr

        z_op_local = self.extract_z_op(b_curr).float()
        zero = z_op_local.new_zeros(())

        if w_lam > 0.0:
            with sdpa_cudnn_context(clip_curr.is_cuda):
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
            "cross_pos_top1_frac": zero,
            "same_cam_top1_frac": zero,
            "w_entropy": zero,
            "w_max": zero,
            "temp": zero,
        }
        domain_diag: Dict[str, float] = {}

        if reuse_active or w_anchor > 0.0:
            assert bool(self.anchor_frozen_ready.item()), "Multi-source Fixed Anchor E0 must be frozen first!"
            anc = self.encode_e38b_anchor_signals(clip_curr, pad_curr, clip_fut, pad_fut, domain=domain)
            z0_local = anc["z0_curr"]
            ctx_local = anc["ctx_reuse"]
            tgt_local = anc["tgt_reuse"]
            domain_diag["y_raw_rms"] = float(anc["y_raw_rms"].item())
            domain_diag["y_norm_rms"] = float(anc["y_norm_rms"].item())

            if reuse_active and w_reuse > 0.0 and self.active_cell_reuse:
                gate, top_idx, is_top, _ = compute_self_supervised_saliency(
                    tgt_local, top_k=self.top_k_active_cells, bg_floor=BG_SALIENCY_FLOOR
                )
                B, K_act = top_idx.shape
                z_op_g = z_op_local * gate.unsqueeze(-1)
                z_route_local = z_op_g.gather(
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

                if use_ddp_gather:
                    z_route_global = ddp_all_gather_with_grad(z_route_local)
                    cell_global = ddp_all_gather_no_grad(cell_local)
                    ep_global = ddp_all_gather_no_grad(ep_cells)
                    task_global = (
                        ddp_all_gather_no_grad(task_cells) if task_cells is not None else None
                    )
                else:
                    z_route_global = z_route_local
                    cell_global = cell_local
                    ep_global = ep_cells
                    task_global = task_cells

                raw_reu, reu_stats = self.reuse_module.forward_loss(
                    z_route_local,
                    z_route_global,
                    cell_local,
                    cell_global,
                    ep_cells,
                    ep_global,
                    ctx_cells,
                    tgt_cells,
                    geom_local=None,
                    task_local_diag=task_cells,
                    task_global_diag=task_global,
                    self_weight=reuse_self_weight,
                    null_weight=0.25,
                    bal_weight=0.05,
                )
                weighted_reu = float(w_reuse) * raw_reu

                with torch.no_grad():
                    cam0_frac = float(((top_idx // NUM_PATCHES_4X4) == 0).float().mean().item())
                    domain_diag["active_cam0_frac"] = round(cam0_frac, 4)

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
            "domain_diag": domain_diag,
        }


def save_d13_encoder_ema(
    raw_model: D13MultiSourceModel,
    config: Dict[str, Any],
    step: int,
    val_metrics: Dict[str, Any],
    out_path: Any,
) -> None:
    """Save `encoder_ema.pt` 100% compatible with unmodified `load_frozen_d3_encoder`."""
    from e5.train import atomic_torch_save

    payload: Dict[str, Any] = {
        "encoder_state_dict": {k: v.detach().cpu() for k, v in raw_model.local_encoder.state_dict().items()},
        "config": config,
        "step": int(step),
        "val_metrics": val_metrics,
        "target_y_rms": float(raw_model.target_y_rms.item()),
        "target_y_rms_by_domain": {
            "libero": float(raw_model.target_y_rms_libero.item()),
            "droid": float(raw_model.target_y_rms_droid.item()),
            "pooled": float(raw_model.target_y_rms_pooled.item()),
            "use_per_domain": bool(raw_model.use_per_domain_y_rms.item()),
        },
        "anchor_e0_sha256": module_sha256(raw_model.anchor_encoder) if bool(raw_model.anchor_frozen_ready.item()) else "",
    }
    if raw_model.active_cell_reuse and bool(raw_model.anchor_frozen_ready.item()):
        payload["anchor_encoder_state_dict"] = {
            k: v.detach().cpu() for k, v in raw_model.anchor_encoder.state_dict().items()
        }
    atomic_torch_save(payload, out_path)


def load_d13_frozen_encoder(
    ckpt_path: Any,
    device: torch.device | str = "cuda",
) -> Tuple[D3FrozenBehaviorEncoder, Dict[str, Any]]:
    """Load D13 `encoder_ema.pt` through unmodified `load_frozen_d3_encoder` (verifies exact contract)."""
    return load_frozen_d3_encoder(ckpt_path, device=device)
