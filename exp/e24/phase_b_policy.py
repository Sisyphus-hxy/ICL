"""E24 Phase B — Minimal Auxiliary Local-Clip Reader Extension for `X_Res_Vis`.

Core Principle:
  Keep the intact original Demo `(h_mem, b_mem)` 100% untouched inside `demo_context` so
  complete task temporal ordering (Step-1 -> Step-2) is preserved. Attach retrieved 16-frame
  local behavior clips `b_aug` (shape `(B, M, 4, 768)`) from V100 as auxiliary keys/values
  alongside the original Demo tokens in `CrossAttnBehaviorReader`.

Complexity Discipline:
  - ZERO new Transformer layers, ZERO new MLPs, ZERO new fusion heads.
  - Adds ONLY a single zero-initialized 768-D type-offset vector `aug_key_emb`
    (+768 parameters out of 156,095,370 = +0.00049%).
  - Preserves strict zero `h_mem` value leakage & zero `h_q` shortcut invariants.
  - Exposes exact `aug_attn_mass` diagnostic measuring how much attention the Reader allocates
    to the auxiliary local clips vs the original Demo.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from e5.actions import ActionNormalizer
from e21 import ARCH_REGISTRY, EMBED_DIM
from e21.policy import E21Policy, _sinusoidal_pos_encoding
from e20.policy import compute_fair_alignment_loss


class E24PhaseBPolicy(E21Policy):
    """Exact E21 `X_Res_Vis` policy with minimal (+768 param) auxiliary local-clip reading."""

    def __init__(
        self,
        *,
        z_mean: torch.Tensor,
        latent_std_s_c: float,
        action_normalizer: ActionNormalizer,
        lambda_align: float = 0.1,
        dropout: float = 0.1,
    ):
        super().__init__(
            arch_spec=ARCH_REGISTRY["X_Res_Vis"],
            z_mean=z_mean,
            latent_std_s_c=latent_std_s_c,
            action_normalizer=action_normalizer,
            lambda_align=lambda_align,
            dropout=dropout,
        )
        # Single learnable type-offset vector distinguishing auxiliary local clips from original Demo tokens
        self.aug_key_emb = nn.Parameter(torch.zeros(1, 1, 1, EMBED_DIM))

    def encode_demo_with_aug(
        self,
        h_mem: torch.Tensor,
        b_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
        b_aug: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute `(k_demo, v_demo)` of shape `(B, 4*M, D)` (or `(B, 8*M, D)` when `b_aug` is given)."""
        b_mem_norm = self.normalize_z(b_mem)
        reader = self.reader
        B, M, K, D = b_mem_norm.shape

        # 1. Temporal context runs EXCLUSIVELY on the intact original Demo `h_mem`
        x = reader.k_in_proj(reader.k_in_norm(h_mem.reshape(B, M, reader.in_dim)))
        pe = _sinusoidal_pos_encoding(M, reader.embed_dim, x.device).to(dtype=x.dtype)
        x = x + pe
        if mem_pad_mask is not None:
            mask_b = mem_pad_mask.to(device=x.device, dtype=torch.bool)
            k_vis = reader.demo_context(x, src_key_padding_mask=mask_b)
        else:
            k_vis = reader.demo_context(x)

        b_key_orig = reader.b_key_proj(reader.b_key_norm(b_mem_norm))
        k_orig = reader.k_tok_norm(k_vis.unsqueeze(2) + reader.tok_key_emb + b_key_orig).reshape(B, M * K, D)
        v_orig = b_mem_norm.reshape(B, M * K, D)

        if b_aug is None:
            return k_orig, v_orig

        b_aug_norm = self.normalize_z(b_aug)
        b_key_aug = reader.b_key_proj(reader.b_key_norm(b_aug_norm))
        k_aug = reader.k_tok_norm(
            k_vis.unsqueeze(2) + reader.tok_key_emb + self.aug_key_emb + b_key_aug
        ).reshape(B, M * K, D)
        v_aug = b_aug_norm.reshape(B, M * K, D)

        return torch.cat([k_orig, k_aug], dim=1), torch.cat([v_orig, v_aug], dim=1)

    def predict_latent_with_aug(
        self,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
        b_aug: Optional[torch.Tensor] = None,
        *,
        precomputed_demo: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        apply_adapter: bool = True,
    ) -> Dict[str, torch.Tensor]:
        B, M, K, _ = b_mem.shape
        if precomputed_demo is not None:
            k_demo, v_demo = precomputed_demo
        else:
            k_demo, v_demo = self.encode_demo_with_aug(h_mem, b_mem, mem_pad_mask=mem_pad_mask, b_aug=b_aug)

        has_aug = k_demo.shape[1] == 2 * M * K
        tok_pad_mask: Optional[torch.Tensor] = None
        if mem_pad_mask is not None:
            base_mask = (
                mem_pad_mask.to(device=h_q.device, dtype=torch.bool)
                .unsqueeze(-1)
                .expand(B, M, K)
                .reshape(B, M * K)
            )
            tok_pad_mask = torch.cat([base_mask, base_mask], dim=1) if has_aug else base_mask

        reader = self.reader
        u: Optional[torch.Tensor] = None
        last_attn: Optional[torch.Tensor] = None
        for layer in reader.layers:
            u, last_attn = layer(u, h_q, reader.q_pos_emb, k_demo, v_demo, tok_pad_mask=tok_pad_mask)
        assert u is not None and last_attn is not None

        # Slot-level weights & auxiliary attention mass diagnostic
        attn_mean = last_attn.mean(dim=(1, 2))  # (B, L_demo)
        if has_aug:
            orig_w = attn_mean[:, : M * K].reshape(B, M, K).sum(dim=-1)
            aug_w = attn_mean[:, M * K :].reshape(B, M, K).sum(dim=-1)
            slot_weights = orig_w + aug_w
            aug_attn_mass = aug_w.sum(dim=-1)  # (B,) fraction of attention on retrieved local clips
        else:
            slot_weights = attn_mean.reshape(B, M, K).sum(dim=-1)
            aug_attn_mass = torch.zeros(B, device=h_q.device, dtype=attn_mean.dtype)

        z_c_norm = u
        if apply_adapter and self.spatial_adapter is not None:
            delta_z = self.spatial_adapter(z_c_norm, h_q)
            z_hat_norm = z_c_norm + delta_z
        else:
            delta_z = torch.zeros_like(z_c_norm)
            z_hat_norm = z_c_norm

        return {
            "z_c_norm": z_c_norm,
            "delta_z": delta_z,
            "z_hat_norm": z_hat_norm,
            "weights": slot_weights,
            "aug_attn_mass": aug_attn_mass,
        }

    def compute_loss_with_aug(
        self,
        *,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor],
        actions_10d: torch.Tensor,
        b_aug: Optional[torch.Tensor] = None,
        z_self: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        pertub: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        compute_align_diag: bool = False,
    ) -> Dict[str, torch.Tensor]:
        lat = self.predict_latent_with_aug(
            h_q=h_q,
            h_mem=h_mem,
            b_mem=b_mem,
            mem_pad_mask=mem_pad_mask,
            b_aug=b_aug,
            apply_adapter=True,
        )
        act_loss = self.diffusion_loss(
            lat["z_hat_norm"], h_q, actions_10d, noise=noise, pertub=pertub, timesteps=timesteps
        ).mean()

        if self.use_align_loss and z_self is not None:
            z_self_norm = self.normalize_z(z_self.detach())
            align_dict = compute_fair_alignment_loss(lat["z_hat_norm"], z_self_norm)
            aln_loss = align_dict["align_loss"]
            aln_mse = align_dict["align_mse"]
            aln_cos = align_dict["align_cos_sim"]
            total_loss = act_loss + self.lambda_align * aln_loss
        else:
            aln_loss = act_loss.new_zeros(())
            aln_mse = act_loss.new_zeros(())
            aln_cos = act_loss.new_zeros(())
            total_loss = act_loss

        out = {
            "loss": total_loss,
            "action_loss": act_loss,
            "align_loss": aln_loss,
            "align_mse": aln_mse,
            "align_cos_sim": aln_cos,
            "aug_attn_mass": lat["aug_attn_mass"].mean(),
            "weights": lat["weights"],
        }
        if compute_align_diag:
            out["delta_rms"] = lat["delta_z"].float().pow(2).mean().sqrt()
            out["z_c_rms"] = lat["z_c_norm"].float().pow(2).mean().sqrt()
            out["z_hat_rms"] = lat["z_hat_norm"].float().pow(2).mean().sqrt()
        return out

    @torch.inference_mode()
    def predict_action_with_aug(
        self,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
        b_aug: Optional[torch.Tensor] = None,
        *,
        precomputed_demo: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        init_noise: Optional[torch.Tensor] = None,
        apply_adapter: bool = True,
        no_demo: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if no_demo:
            z_cond = torch.zeros_like(h_q)
            weights = torch.zeros((h_q.shape[0], h_mem.shape[1]), device=h_q.device)
            aug_mass = torch.zeros(h_q.shape[0], device=h_q.device)
        else:
            lat = self.predict_latent_with_aug(
                h_q=h_q,
                h_mem=h_mem,
                b_mem=b_mem,
                mem_pad_mask=mem_pad_mask,
                b_aug=b_aug,
                precomputed_demo=precomputed_demo,
                apply_adapter=apply_adapter,
            )
            z_cond = lat["z_hat_norm"]
            weights = lat["weights"]
            aug_mass = lat["aug_attn_mass"]

        actions_10d = self.sample_actions_from_latent(z_cond, h_q, init_noise=init_noise)
        return {
            "actions_10d": actions_10d,
            "weights": weights,
            "aug_attn_mass": aug_mass,
        }
