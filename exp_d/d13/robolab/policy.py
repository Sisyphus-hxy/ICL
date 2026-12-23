#!/usr/bin/env python3
"""DROID 8D Joint-Position-Delta Compact Policy (`DroidCompactPolicy`, ~37.6M trainable).

Minimal, strictly controlled adaptation of `D2CompactPolicy` (`exp_d/d2/policy.py`, 37.54M)
for DROID / RoboLab Franka+Robotiq 15 Hz joint-position control:
  - Identical frozen `(M, 32, 768)` demo token reader (`FactorizedQKNormReferenceReader`,
    `demo_in_norm`, `alpha_m=0.1`, per-head QK-RMSNorm, 4 attention sinks).
  - Identical `SlimSpatialVisualSkipConditioner` (`global_cond_vis = 1536D`).
  - Adds a lightweight 8D proprioception MLP (`8 -> 128 -> 128`, +17.7K params) encoding
    current `[arm_joint_pos (7 rad), gripper_pos (0..1)]`, concatenated with `global_cond_vis`
    -> `global_cond_dim = 1664`.
  - Exact `ConditionalUnet1D([128, 256, 512])` action decoder with `input_dim = 8`:
      `actions_8d[:, :, :7]` = relative joint-position delta `q_target(t+k) - q_cur(t)` (rad)
      `actions_8d[:, :, 7]`  = absolute binary gripper target in `[0, 1]` (`0=open, 1=closed`).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5 import MAX_DEMO_LEN, NUM_ATTENTION_SINKS
from e5.bpp_compat import import_bpp_components
from e5.diffusion import DDIMScheduler
from exp_d.d0_2_fix.policy import FixedSlimSpatialBPPPolicy
from exp_d.d2 import (
    COND_PROJ_DIM,
    DEFAULT_ALPHA_M_INIT,
    NUM_QUERY_TOKENS_4X4,
    NUM_SPATIAL_TOKENS,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    UNET_DIFFUSION_STEP_DIM,
    UNET_DOWN_DIMS,
    UNET_KERNEL_SIZE,
    UNET_N_GROUPS,
)
from exp_d.d2.policy import FactorizedQKNormReferenceReader

from exp_d.d13.robolab import (
    ROBOLAB_ACTION_DIM,
    ROBOLAB_ACTION_HORIZON,
    ROBOLAB_PROPRIO_DIM,
)

ConditionalUnet1D = import_bpp_components()["ConditionalUnet1D"]
PROPRIO_COND_DIM: int = 128


class LinearNormalizerND(nn.Module):
    """Per-dimension affine normalizer mapping `x -> scale * x + offset` into `[-1, 1]`."""

    def __init__(self, dim: int, scale: Optional[torch.Tensor] = None, offset: Optional[torch.Tensor] = None):
        super().__init__()
        self.dim = int(dim)
        if scale is None:
            scale = torch.ones(self.dim, dtype=torch.float32)
        if offset is None:
            offset = torch.zeros(self.dim, dtype=torch.float32)
        self.register_buffer("scale", scale.detach().clone().float().view(self.dim))
        self.register_buffer("offset", offset.detach().clone().float().view(self.dim))

    @classmethod
    def fit_minmax(
        cls,
        arr: np.ndarray,
        *,
        fixed_unit_cols: Sequence[int] = (),
        clip_q: Tuple[float, float] = (0.1, 99.9),
        range_eps: float = 1e-5,
    ) -> "LinearNormalizerND":
        flat = arr.reshape(-1, arr.shape[-1]).astype(np.float32)
        D = flat.shape[-1]
        lo = np.percentile(flat, clip_q[0], axis=0).astype(np.float32)
        hi = np.percentile(flat, clip_q[1], axis=0).astype(np.float32)
        rng = np.maximum(hi - lo, range_eps)
        scale = 2.0 / rng
        offset = -1.0 - scale * lo
        for c in fixed_unit_cols:
            # Map [0, 1] -> [-1, 1]
            scale[c] = 2.0
            offset[c] = -1.0
        return cls(D, torch.from_numpy(scale), torch.from_numpy(offset))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale.to(device=x.device, dtype=x.dtype) + self.offset.to(device=x.device, dtype=x.dtype)

    def unnormalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.offset.to(device=x.device, dtype=x.dtype)) / self.scale.to(device=x.device, dtype=x.dtype)

    def state_payload(self) -> Dict[str, Any]:
        return {"dim": self.dim, "scale": self.scale.cpu(), "offset": self.offset.cpu()}


class DroidCompactPolicy(FixedSlimSpatialBPPPolicy):
    """~37.6M Compact Frozen-Demo Policy for DROID / RoboLab 8D Joint-Delta Control."""

    def __init__(
        self,
        *,
        action_normalizer: LinearNormalizerND,
        proprio_normalizer: LinearNormalizerND,
        action_dim: int = ROBOLAB_ACTION_DIM,
        proprio_dim: int = ROBOLAB_PROPRIO_DIM,
        proprio_cond_dim: int = PROPRIO_COND_DIM,
        latent_slots: int = NUM_SPATIAL_TOKENS,
        reader_dim: int = READER_DIM,
        reader_heads: int = READER_HEADS,
        reader_layers: int = READER_LAYERS,
        cond_proj_dim: int = COND_PROJ_DIM,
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
    ):
        # Pass dummy 10D normalizer to super(), then replace action_normalizer & decoder cleanly
        from e5.actions import ActionNormalizer as _Dummy10D

        super().__init__(
            action_normalizer=_Dummy10D(),
            latent_slots=int(latent_slots),
            reader_dim=int(reader_dim),
            reader_heads=int(reader_heads),
            reader_layers=int(reader_layers),
            cond_proj_dim=int(cond_proj_dim),
            unet_down_dims=unet_down_dims,
            diffusion_step_embed_dim=int(diffusion_step_embed_dim),
            kernel_size=int(kernel_size),
            n_groups=int(n_groups),
            dropout=float(dropout),
            num_train_timesteps=int(num_train_timesteps),
            num_inference_steps=int(num_inference_steps),
            input_pertub=float(input_pertub),
            use_query_in_norm=bool(use_query_in_norm),
            use_demo_in_norm=bool(use_demo_in_norm),
            demo_alpha_init=demo_alpha_init,
            use_qk_rmsnorm=bool(use_qk_rmsnorm),
            frozen_demo_encoder=True,
            max_params_limit=None,
        )
        self.action_dim = int(action_dim)
        self.proprio_dim = int(proprio_dim)
        self.proprio_cond_dim = int(proprio_cond_dim)
        self.action_normalizer = action_normalizer
        self.proprio_normalizer = proprio_normalizer

        self.reference_reader = FactorizedQKNormReferenceReader(
            embed_dim=self.reader_dim,
            num_layers=self.reader_layers,
            num_heads=self.reader_heads,
            max_chunks=MAX_DEMO_LEN,
            tokens_per_chunk=self.latent_slots,
            num_query_tokens=NUM_QUERY_TOKENS_4X4,
            dropout=float(dropout),
            use_attention_sink=True,
            num_attention_sink_tokens=NUM_ATTENTION_SINKS,
            use_qk_rmsnorm=self.use_qk_rmsnorm,
        )

        self.proprio_proj = nn.Sequential(
            nn.Linear(self.proprio_dim, self.proprio_cond_dim),
            nn.SiLU(),
            nn.Linear(self.proprio_cond_dim, self.proprio_cond_dim),
        )
        self.global_cond_dim = int(self.visual_skip_cond.out_dim) + self.proprio_cond_dim

        self.action_decoder = ConditionalUnet1D(
            input_dim=self.action_dim,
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

    def _build_global_cond(
        self,
        z_ref: torch.Tensor,
        h_q_raw: torch.Tensor,
        proprio_8d: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        vis_cond = self.visual_skip_cond(z_ref.to(dtype=h_q_raw.dtype), h_q_raw)
        p_norm = self.proprio_normalizer.normalize(proprio_8d.float()).to(dtype=vis_cond.dtype)
        p_emb = self.proprio_proj(p_norm)
        return torch.cat([vis_cond, p_emb], dim=-1).to(dtype=out_dtype)

    def compute_loss_droid(
        self,
        *,
        obs_4x4: torch.Tensor,
        proprio_8d: torch.Tensor,
        actions_8d: torch.Tensor,
        precomputed_demo_768: torch.Tensor,
        chunk_pad_mask: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        pertub: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        h_q_raw, h_q_reader = self.encode_query(obs_4x4)
        z_ref, weights, sink_mass = self.read_demo(
            h_q_reader,
            precomputed_demo_768=precomputed_demo_768,
            chunk_pad_mask=chunk_pad_mask,
            need_weights=need_weights,
        )
        B = actions_8d.shape[0]
        device = actions_8d.device
        a_norm = self.action_normalizer.normalize(actions_8d.float())
        if noise is None:
            noise = torch.randn_like(a_norm)
        if pertub is None:
            pertub = torch.randn_like(a_norm)
        if timesteps is None:
            timesteps = torch.randint(0, self.num_train_timesteps, (B,), device=device, dtype=torch.long)

        noisy = self.noise_scheduler.add_noise(a_norm, noise + self.input_pertub * pertub, timesteps)
        global_cond = self._build_global_cond(z_ref, h_q_raw, proprio_8d, noisy.dtype)
        pred = self.action_decoder(noisy, timesteps, global_cond=global_cond)
        per_sample = F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=(1, 2))
        return {
            "loss": per_sample.mean(),
            "act_loss": per_sample.mean(),
            "per_sample_loss": per_sample,
            "weights": weights,
            "sink_mass": sink_mass,
        }

    @torch.inference_mode()
    def predict_action_droid(
        self,
        *,
        obs_4x4: torch.Tensor,
        proprio_8d: torch.Tensor,
        precomputed_demo_768: Optional[torch.Tensor] = None,
        precomputed_demo: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
        no_demo: bool = False,
        init_noise: Optional[torch.Tensor] = None,
        need_weights: bool = False,
        action_horizon: int = ROBOLAB_ACTION_HORIZON,
    ) -> Dict[str, torch.Tensor]:
        h_q_raw, h_q_reader = self.encode_query(obs_4x4)
        z_ref, weights, sink_mass = self.read_demo(
            h_q_reader,
            precomputed_demo_768=precomputed_demo_768,
            precomputed_demo=precomputed_demo,
            chunk_pad_mask=chunk_pad_mask,
            no_demo=no_demo,
            need_weights=need_weights,
        )
        B = obs_4x4.shape[0]
        device = obs_4x4.device
        if init_noise is None:
            sample = torch.randn((B, action_horizon, self.action_dim), device=device, dtype=torch.float32)
        else:
            sample = init_noise.to(device=device, dtype=torch.float32).clone()

        global_cond = self._build_global_cond(z_ref, h_q_raw, proprio_8d, sample.dtype)
        self.noise_scheduler.set_timesteps(self.num_inference_steps, device=device)
        for t in self.noise_scheduler.timesteps:
            t_b = torch.full((B,), int(t.item()), device=device, dtype=torch.long)
            eps = self.action_decoder(sample, t_b, global_cond=global_cond)
            sample = self.noise_scheduler.step(eps, t, sample).prev_sample

        act_8d = self.action_normalizer.unnormalize(sample.float())
        return {
            "action_8d": act_8d,
            "weights": weights,
            "sink_mass": sink_mass,
        }

    def total_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def load_droid_policy_from_ckpt(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
) -> Tuple[DroidCompactPolicy, Dict[str, Any]]:
    pl = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    an = pl["action_normalizer"]
    pn = pl["proprio_normalizer"]
    a_norm = LinearNormalizerND(int(an["dim"]), an["scale"], an["offset"])
    p_norm = LinearNormalizerND(int(pn["dim"]), pn["scale"], pn["offset"])
    policy = DroidCompactPolicy(
        action_normalizer=a_norm,
        proprio_normalizer=p_norm,
        action_dim=int(cfg.get("action_dim", ROBOLAB_ACTION_DIM)),
        proprio_dim=int(cfg.get("proprio_dim", ROBOLAB_PROPRIO_DIM)),
        proprio_cond_dim=int(cfg.get("proprio_cond_dim", PROPRIO_COND_DIM)),
        latent_slots=int(cfg.get("latent_slots", NUM_SPATIAL_TOKENS)),
        reader_dim=int(cfg.get("reader_dim", READER_DIM)),
        reader_heads=int(cfg.get("reader_heads", READER_HEADS)),
        reader_layers=int(cfg.get("reader_layers", READER_LAYERS)),
        cond_proj_dim=int(cfg.get("cond_proj_dim", COND_PROJ_DIM)),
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
