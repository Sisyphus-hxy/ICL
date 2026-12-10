"""E35 Multi-Dataset Pretrainer: Group A (Multi-LAM + Reuse) vs Group B (Multi-Reuse-Dominant, LAM-Free).

Strict Experimental Controls:
  1. Data: LIBERO Goal Chain (13,995) + Spatial Combination (6,090) + RLBench-18 (1,800).
     Strictly train-only RGB CLIP + 2D optical flow (ZERO actions, ZERO task/layout IDs, ZERO depth).
  2. Sampling: Dataset-balanced 86 / 86 / 84 (B=256), bit-identical minibatch stream per seed.
  3. Model: Unmodified 42.55M `LocalBehaviorEncoder` (4x768 tokens, `compact_manifold=True`,
     `op_dim=384`, `use_reuse=True`), Frozen CLIP ViT-B/16, RGB-only.
  4. Initialization: Bit-identical RANDOM initialization per seed (verified via SHA-256 hash).
  5. Budget & Optimizer: 32,184 steps, AdamW (lr=2e-4, betas=(0.95, 0.999), wd=1e-5),
     Cosine LR + 5% warmup, grad_clip=0.5, EMA=0.999. NO Global Mean Centering.
  6. Two Groups ONLY:
       - A (`A_multi_lam_reuse`): L = L_LAM + 0.25 * L_CVGeo + 0.25 * L_reuse
       - B (`B_multi_reuse_dom`): L = 0.25 * L_CVGeo + 1.0 * L_reuse (+ non-predictive Op/Res L2 reg)
         * Completely removes LAM self-dynamics (`l_dv=0`, `l_bot=0`) AND removes `l_self`
           inside `L_reuse` (`self_weight=0.0`), so ZERO single-video `(v0_i, z_i) -> dv_i`
           predictive supervision backpropagates into `LocalBehaviorEncoder`.
  7. Gradient Contribution Audit: Records exact L2 norms, norm shares, projection shares
     (`dot(g_k, g_tot) / ||g_tot||^2`), and pairwise cosines on `LocalBehaviorEncoder`
     at 11 checkpoints across training (steps 100, 600, 2000, and every 4,023 steps).
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e16.video_relations import (
    compute_clip_state_change_targets,
    compute_vicreg_loss,
    compute_video_derived_displacement_loss,
)
from e18.geometry_relations import LinearCVCCAEncoder, compute_weighted_displacement_loss
from e18.models import UnifiedReuseModule, _off_diag_mask
from e29.model import E29BehaviorModel
from e34 import (
    E5_CACHE_DIR,
    E9_DENSE_CACHE_DIR,
    E16_MOTION_CACHE_DIR,
    E18_RLBENCH_CACHE_DIR,
    E30_COMBO_CACHE_DIR,
)
from e34.build_multidata_cache import (
    COMBO_MOTION_DIR,
    CV_GEO_CCA_MULTI_CKPT,
    RLBENCH_TRAIN1800_DIR,
)
from e34.pretrain_multidata import UnlabeledVideoDatasetBank

from . import (
    E35_GROUPS,
    EMBED_DIM,
    FULL_PRETRAIN_STEPS,
    OP_DIM,
    encoder_dir,
    ensure_dirs,
)

GROUP_SPECS: Dict[str, Dict[str, Any]] = {
    "A_multi_lam_reuse": {
        "use_lam": True,
        "lambda_vid": 0.25,
        "lambda_reuse": 0.25,
        "reuse_self_weight": 0.50,
        "warmup_reuse": True,
        "description": "L_LAM + 0.25*L_CVGeo + 0.25*L_reuse",
    },
    "B_multi_reuse_dom": {
        "use_lam": False,
        "lambda_vid": 0.25,
        "lambda_reuse": 1.00,
        "reuse_self_weight": 0.00,  # Strictly ZERO single-video predictive supervision!
        "warmup_reuse": False,  # Reuse is the primary objective from step 1
        "description": "0.25*L_CVGeo + 1.0*L_reuse (LAM-Free, zero self-dynamics)",
    },
}


def _module_sha256(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode("utf-8"))
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def compute_reuse_loss_decomposed(
    reuse_mod: UnifiedReuseModule,
    z_route: torch.Tensor,
    z_pred: torch.Tensor,
    clip_rgb: torch.Tensor,
    clip_pad_mask: Optional[torch.Tensor],
    ep_ids: torch.Tensor,
    *,
    encoder_fn: Optional[Any] = None,
    extract_pred_fn: Optional[Any] = None,
    use_cycle: bool = True,
    use_equiv: bool = True,
    self_weight: float = 0.50,
    cycle_weight: float = 0.15,
    equiv_weight: float = 0.35,
    bal_weight: float = 0.05,
    vic_weight: float = 0.03,
    use_bf16_cycle: bool = True,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Exact `UnifiedReuseModule.forward_loss` with configurable `self_weight` and sub-term breakdown.

    When `self_weight == 0.50`, this is mathematically identical to `UnifiedReuseModule.forward_loss`.
    When `self_weight == 0.00` (Group B, LAM-free), `l_self` is computed ONLY under `torch.no_grad()`
    as a read-only diagnostic and NEVER contributes any gradient to `LocalBehaviorEncoder` or `forward_pred`.
    """
    B = z_route.shape[0]
    zr = z_route.float().reshape(B, -1)
    zp = z_pred.float().reshape(B, -1)

    tgts = compute_clip_state_change_targets(clip_rgb, clip_pad_mask, None)
    v0 = tgts["v0"]
    dv_tgt = tgts["delta_v_seg"]
    seg_valid = tgts["seg_valid"]

    qn = F.normalize(reuse_mod.q_proj(zr), dim=-1)
    kn_all = F.normalize(reuse_mod.k_proj(zr), dim=-1)
    zp_all = zp
    ep_all = ep_ids
    N_don = kn_all.shape[0]

    valid_mask, s_scene_batch = reuse_mod._build_candidate_mask(
        v0, ep_ids, ep_all, task_ids=None, donor_task_ids=None
    )

    temp = reuse_mod.log_temp.exp().clamp(0.05, 0.5)
    logits = (qn @ kn_all.T) / temp
    logits = logits.masked_fill(~valid_mask, -1e4)
    if reuse_mod.top_k_donors is not None:
        min_valid = int(valid_mask.sum(dim=-1).min().clamp_min(1).item())
        k_eff = min(int(reuse_mod.top_k_donors), min_valid)
        if k_eff < N_don - 1:
            topk_val, _ = torch.topk(logits, k=k_eff, dim=-1)
            logits = logits.masked_fill(logits < topk_val[:, -1:].detach(), -1e4)

    W = torch.softmax(logits, dim=-1)
    col_mean = W.mean(dim=0).clamp_min(1e-7)
    l_bal = (col_mean * torch.log(col_mean * float(N_don))).sum()

    # Soft Top-K cross-demo donor substitution (strictly ep_j != ep_i)
    z_tilde_soft = W @ zp_all

    # 1. Self state-change prediction (ONLY active if self_weight > 0.0!)
    if self_weight > 0.0:
        pred_dv_self, _ = reuse_mod.forward_pred(v0, zp)
        l_self = reuse_mod._masked_pred_loss(pred_dv_self, dv_tgt, seg_valid)
    else:
        with torch.no_grad():
            pred_dv_self, _ = reuse_mod.forward_pred(v0, zp.detach())
            l_self_diag = reuse_mod._masked_pred_loss(pred_dv_self, dv_tgt, seg_valid)
        l_self = zp.new_zeros(())

    # 2a. Soft cross-demo reuse loss
    pred_dv_soft, _ = reuse_mod.forward_pred(v0, z_tilde_soft)
    l_reuse_soft = reuse_mod._masked_pred_loss(pred_dv_soft, dv_tgt, seg_valid)

    # 2b. Hard Top-1 straight-through single-donor reuse loss
    l_reuse_top1 = zp.new_zeros(())
    if reuse_mod.top1_reuse_weight > 0.0:
        top1_idx = torch.argmax(W, dim=-1)
        one_hot = F.one_hot(top1_idx, num_classes=N_don).to(dtype=W.dtype)
        W_st = one_hot + (W - W.detach())
        z_tilde_top1 = W_st @ zp_all
        pred_dv_t1, _ = reuse_mod.forward_pred(v0, z_tilde_top1)
        l_reuse_top1 = reuse_mod._masked_pred_loss(pred_dv_t1, dv_tgt, seg_valid)

    # 3. Counterfactual cross-scene cycle consistency (cross-demo donor j != ep_i)
    l_cycle = zp.new_zeros(())
    if use_cycle and encoder_fn is not None and extract_pred_fn is not None:
        n_cyc = min(B, 64)
        with torch.no_grad():
            v_sub = valid_mask[:n_cyc, :B]
            empty_c = ~v_sub.any(dim=1)
            if empty_c.any():
                v_sub = torch.where(empty_c[:, None], _off_diag_mask(B, v0.device)[:n_cyc], v_sub)
            probs = v_sub.float() / v_sub.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            donor_j = torch.multinomial(probs, num_samples=1).squeeze(-1)
        v0_sub = v0[:n_cyc]
        z_donor = zp[donor_j].detach()
        dv_cf, _ = reuse_mod.forward_pred(v0_sub, z_donor)
        v_cf = v0_sub[:, None, :, :] + dv_cf.repeat_interleave(4, dim=1)
        if use_bf16_cycle and v0.is_cuda:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                b_cf = encoder_fn(v_cf.to(dtype=clip_rgb.dtype), None)
        else:
            b_cf = encoder_fn(v_cf.to(dtype=clip_rgb.dtype), None)
        z_cf = extract_pred_fn(b_cf).float().reshape(n_cyc, -1)
        l_cycle = (1.0 - F.cosine_similarity(z_cf, z_donor, dim=-1)).mean()

    # 4. Self-supervised displacement equivariance via scene-canonicalized forward effects
    l_equiv = zp.new_zeros(())
    if use_equiv and B >= 8:
        with torch.no_grad():
            ref_idx = torch.linspace(0, B - 1, 4, device=zp.device).long()
            v_refs = v0[ref_idx][:, None, :, :].expand(4, B, 2, 768).reshape(4 * B, 2, 768)
            z_rep = zp.detach()[None, :, :].expand(4, B, -1).reshape(4 * B, -1)
            e_dv, _ = reuse_mod.forward_pred(v_refs, z_rep)
            e_canon = e_dv.reshape(4, B, -1).mean(dim=0)
        l_equiv, _ = compute_video_derived_displacement_loss(z_pred, e_canon, norm_weight=0.25)

    # 5. Anti-collapse variance floor (Compact Manifold)
    l_vic, _, _ = compute_vicreg_loss(
        z_pred, std_target=reuse_mod.vic_std_target, cov_weight=reuse_mod.vic_cov_weight
    )

    term_self = self_weight * l_self if self_weight > 0.0 else zp.new_zeros(())
    term_pred = 0.8 * l_reuse_soft + reuse_mod.top1_reuse_weight * l_reuse_top1
    term_cyceq = (cycle_weight * l_cycle if use_cycle else zp.new_zeros(())) + (
        equiv_weight * l_equiv if use_equiv else zp.new_zeros(())
    )
    term_balvic = bal_weight * l_bal + vic_weight * l_vic
    total = term_self + term_pred + term_cyceq + term_balvic

    with torch.no_grad():
        w_ent = -(W * W.clamp_min(1e-8).log()).sum(dim=-1).mean()
        w_max_mean = W.max(dim=-1).values.mean()
        w_batch = W[:, :B]
        w_scene = (w_batch * s_scene_batch).sum(dim=-1).mean() / w_batch.sum(dim=-1).clamp_min(1e-5).mean()
        valid_mean = valid_mask.float().sum(dim=-1).mean()

    stats = {
        "rel_loss": total.detach(),
        "reuse_soft": l_reuse_soft.detach(),
        "reuse_top1": l_reuse_top1.detach(),
        "fwd_self": l_self.detach() if self_weight > 0.0 else l_self_diag.detach(),
        "cycle_loss": l_cycle.detach(),
        "equiv_loss": l_equiv.detach(),
        "bal_loss": l_bal.detach(),
        "vic_loss": l_vic.detach(),
        "w_entropy": w_ent.detach(),
        "w_scene_cos": w_scene.detach(),
        "w_max": w_max_mean.detach(),
        "n_valid_donors": valid_mean.detach(),
        "temp": reuse_mod.log_temp.exp().detach(),
    }
    terms = {
        "reuse_self": term_self,
        "reuse_pred": term_pred,
        "reuse_cyceq": term_cyceq,
        "reuse_balvic": term_balvic,
        "reuse_total": total,
    }
    return total, stats, terms


def _flat_encoder_grad(
    params: List[torch.nn.Parameter], loss: torch.Tensor
) -> torch.Tensor:
    if (not loss.requires_grad) or float(loss.detach().abs().item()) == 0.0:
        return torch.zeros(sum(p.numel() for p in params), device=params[0].device, dtype=torch.float32)
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    parts = [
        (g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
        for g, p in zip(grads, params)
    ]
    return torch.cat(parts, dim=0)


def measure_step_gradient_audit(
    model: E29BehaviorModel,
    b_u: torch.Tensor,
    *,
    lam_term: torch.Tensor,
    cvgeo_term: torch.Tensor,
    reuse_term: torch.Tensor,
    compact_reg_term: torch.Tensor,
    reuse_subterms: Dict[str, torch.Tensor],
    cur_lreu: float,
) -> Dict[str, Any]:
    """Measure exact gradient norms, projection shares, and cosines on `LocalBehaviorEncoder`."""
    enc_params = [p for p in model.local_encoder.parameters() if p.requires_grad]

    g_lam = _flat_encoder_grad(enc_params, lam_term)
    g_cvgeo = _flat_encoder_grad(enc_params, cvgeo_term)
    g_reuse = _flat_encoder_grad(enc_params, reuse_term)
    g_creg = _flat_encoder_grad(enc_params, compact_reg_term)
    g_tot = g_lam + g_cvgeo + g_reuse + g_creg

    # Decompose reuse gradient into cross-demo prediction, cycle+equiv, bal+vic, and self
    g_r_pred = _flat_encoder_grad(enc_params, cur_lreu * reuse_subterms["reuse_pred"])
    g_r_cyceq = _flat_encoder_grad(enc_params, cur_lreu * reuse_subterms["reuse_cyceq"])
    g_r_balvic = _flat_encoder_grad(enc_params, cur_lreu * reuse_subterms["reuse_balvic"])
    g_r_self = _flat_encoder_grad(enc_params, cur_lreu * reuse_subterms["reuse_self"])

    # Also measure gradient norms directly at b_u (z_op vs z_res slices)
    g_bu = torch.autograd.grad(lam_term + cvgeo_term + reuse_term + compact_reg_term, b_u, retain_graph=True)[0].detach().float()
    g_zop_norm = float(g_bu[:, :, :OP_DIM].norm().item())
    g_zres_norm = float(g_bu[:, :, OP_DIM:].norm().item())

    vecs = {
        "lam": g_lam,
        "cvgeo": g_cvgeo,
        "reuse": g_reuse,
        "compact_reg": g_creg,
        "total": g_tot,
        "reuse_pred": g_r_pred,
        "reuse_cyceq": g_r_cyceq,
        "reuse_balvic": g_r_balvic,
        "reuse_self": g_r_self,
    }
    norms = {k: float(v.norm().item()) for k, v in vecs.items()}
    tot_sq = max(norms["total"] ** 2, 1e-12)
    sum_main = max(norms["lam"] + norms["cvgeo"] + norms["reuse"] + norms["compact_reg"], 1e-12)

    norm_shares = {
        k: round(100.0 * norms[k] / sum_main, 2)
        for k in ("lam", "cvgeo", "reuse", "compact_reg")
    }
    # Projection shares: dot(g_k, g_tot) / ||g_tot||^2 — algebraically sum to 100.0%!
    proj_shares = {
        k: round(100.0 * float(torch.dot(vecs[k], g_tot).item()) / tot_sq, 2)
        for k in ("lam", "cvgeo", "reuse", "compact_reg")
    }
    reuse_sub_proj_shares = {
        k: round(100.0 * float(torch.dot(vecs[k], g_tot).item()) / tot_sq, 2)
        for k in ("reuse_pred", "reuse_cyceq", "reuse_balvic", "reuse_self")
    }

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        na, nb = float(a.norm().item()), float(b.norm().item())
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return round(float(torch.dot(a, b).item() / (na * nb)), 4)

    return {
        "encoder_grad_norms": {k: round(v, 5) for k, v in norms.items()},
        "norm_share_pct": norm_shares,
        "proj_share_pct": proj_shares,
        "reuse_subterm_proj_share_pct": reuse_sub_proj_shares,
        "reuse_vs_cvgeo_norm_ratio": round(norms["reuse"] / max(norms["cvgeo"], 1e-12), 3),
        "pairwise_cosines": {
            "reuse_vs_cvgeo": _cos(g_reuse, g_cvgeo),
            "lam_vs_reuse": _cos(g_lam, g_reuse),
            "lam_vs_cvgeo": _cos(g_lam, g_cvgeo),
            "reuse_pred_vs_cvgeo": _cos(g_r_pred, g_cvgeo),
            "reuse_pred_vs_cyceq": _cos(g_r_pred, g_r_cyceq),
        },
        "latent_grad_norms": {
            "z_op": round(g_zop_norm, 6),
            "z_res": round(g_zres_norm, 6),
            "z_res_to_z_op_ratio": round(g_zres_norm / max(g_zop_norm, 1e-12), 4),
        },
    }


@torch.inference_mode()
def evaluate_e35_validation(
    model: E29BehaviorModel,
    banks: List[UnlabeledVideoDatasetBank],
    device: torch.device,
    val_clips_per_ds: int = 1536,
) -> Dict[str, Any]:
    """Read-only held-out validation across all 3 datasets (fair for both LAM+Reuse and LAM-Free)."""
    model.eval()
    per_ds: Dict[str, Any] = {}
    all_zop = []
    all_ep = []
    all_ds = []
    ds_mus = []

    def _erank(x: torch.Tensor) -> float:
        xc = x.float() - x.float().mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(xc)
        p = (s * s) / (s * s).sum().clamp_min(1e-12)
        return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item())

    for bank in banks:
        rgb, pad, ep_ids = bank.gather_val_clips(max_clips=val_clips_per_ds, seed=12345)
        N = rgb.shape[0]
        bs_l = []
        v0_l, dv_l, sv_l = [], [], []
        lam_sq = 0.0
        dv_sum = 0.0
        dv_sq = 0.0
        n_elem = 0.0

        for s in range(0, N, 256):
            e = min(s + 256, N)
            r_b, p_b = rgb[s:e], pad[s:e]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_t = model.encode_local_behavior(r_b, p_b)
                tg = compute_clip_state_change_targets(r_b, p_b, None)
                pdv_lam, _ = model.predict_state_change_from_b(tg["v0"], b_t)
            bs_l.append(b_t.float())
            v0_l.append(tg["v0"].float())
            dv_l.append(tg["delta_v_seg"].float())
            sv_l.append(tg["seg_valid"].float())

            w = tg["seg_valid"].float()[:, :, None, None]
            lam_sq += float(((pdv_lam.float() - tg["delta_v_seg"].float()) * w).square().sum().item())
            dv_w = tg["delta_v_seg"].float() * w
            dv_sum += float(dv_w.sum().item())
            dv_sq += float(dv_w.square().sum().item())
            n_elem += float(w.sum().item()) * 2.0 * 768.0

        B_all = torch.cat(bs_l, dim=0)
        V0_all = torch.cat(v0_l, dim=0)
        DV_all = torch.cat(dv_l, dim=0)
        SV_all = torch.cat(sv_l, dim=0)

        z_full = B_all.reshape(N, -1)
        z_op = B_all[:, :, :OP_DIM].reshape(N, -1)
        z_res = B_all[:, :, OP_DIM:].reshape(N, -1)

        zn = F.normalize(z_op, dim=-1, eps=1e-6)
        aniso = float((zn.mean(dim=0).square().sum().item() * N - 1.0) / max(N - 1, 1))
        ds_mus.append(zn.mean(dim=0))

        mean_dv = dv_sum / max(n_elem, 1.0)
        var_dv = max(dv_sq / max(n_elem, 1.0) - mean_dv * mean_dv, 1e-12)
        lam_mse = lam_sq / max(n_elem, 1.0)
        lam_r2 = 1.0 - lam_mse / var_dv

        # Evaluate reuse_module.forward_pred on both cross-ep donor and self (fair across A & B!)
        assert model.reuse_module is not None
        valid_same = ep_ids[:, None] != ep_ids[None, :]
        W_same, _, _ = model.reuse_module.compute_relation_weights(z_op, valid_same)
        z_don = W_same @ z_op
        don_sq = 0.0
        self_sq = 0.0
        for s in range(0, N, 256):
            e = min(s + 256, N)
            pdv_d, _ = model.reuse_module.forward_pred(V0_all[s:e], z_don[s:e])
            pdv_s, _ = model.reuse_module.forward_pred(V0_all[s:e], z_op[s:e])
            w = SV_all[s:e, :, None, None]
            don_sq += float(((pdv_d - DV_all[s:e]) * w).square().sum().item())
            self_sq += float(((pdv_s - DV_all[s:e]) * w).square().sum().item())

        don_mse = don_sq / max(n_elem, 1.0)
        don_r2 = 1.0 - don_mse / var_dv
        self_mse = self_sq / max(n_elem, 1.0)
        self_r2 = 1.0 - self_mse / var_dv

        z_op_rms = float(z_op.square().mean().sqrt().item())
        z_res_rms = float(z_res.square().mean().sqrt().item())
        res_energy = float(z_res.square().sum().item() / max(z_full.square().sum().item(), 1e-12))

        per_ds[bank.name] = {
            "reuse_donor_dv_mse": round(don_mse, 6),
            "reuse_donor_dv_r2": round(don_r2, 4),
            "reuse_self_dv_mse": round(self_mse, 6),
            "reuse_self_dv_r2": round(self_r2, 4),
            "lam_dv_mse": round(lam_mse, 6),
            "lam_dv_r2": round(lam_r2, 4),
            "erank_full": round(_erank(z_full), 2),
            "erank_op": round(_erank(z_op), 2),
            "erank_res": round(_erank(z_res), 2),
            "aniso_op": round(aniso, 5),
            "z_op_rms": round(z_op_rms, 4),
            "z_res_rms": round(z_res_rms, 4),
            "z_res_energy_ratio": round(res_energy, 4),
        }
        all_zop.append(z_op[:128])
        all_ep.append(ep_ids[:128])
        all_ds.append(torch.full((min(128, N),), bank.dataset_id, dtype=torch.long, device=device))

    # Pooled 3-dataset geometry & 3x3 cross-dataset donor routing matrix
    z_pool = torch.cat(all_zop, dim=0)
    ep_pool = torch.cat(all_ep, dim=0)
    ds_pool = torch.cat(all_ds, dim=0)
    Np = z_pool.shape[0]
    zpn = F.normalize(z_pool, dim=-1, eps=1e-6)
    pooled_aniso = float((zpn.mean(dim=0).square().sum().item() * Np - 1.0) / max(Np - 1, 1))
    pooled_erank_op = _erank(z_pool)

    donor_matrix = np.zeros((3, 3), dtype=np.float64)
    valid_mask = ep_pool[:, None] != ep_pool[None, :]
    W_pool, _, _ = model.reuse_module.compute_relation_weights(z_pool, valid_mask)
    for qd in range(3):
        qm = ds_pool == qd
        for dd in range(3):
            dm = ds_pool == dd
            donor_matrix[qd, dd] = float(W_pool[qm][:, dm].sum(dim=-1).mean().item())
    cross_ds_frac = float(1.0 - np.trace(donor_matrix) / 3.0)

    c01 = float(F.cosine_similarity(ds_mus[0][None], ds_mus[1][None]).item())
    c02 = float(F.cosine_similarity(ds_mus[0][None], ds_mus[2][None]).item())
    c12 = float(F.cosine_similarity(ds_mus[1][None], ds_mus[2][None]).item())

    mean_don_mse = float(np.mean([per_ds[b.name]["reuse_donor_dv_mse"] for b in banks]))
    mean_don_r2 = float(np.mean([per_ds[b.name]["reuse_donor_dv_r2"] for b in banks]))
    mean_self_r2 = float(np.mean([per_ds[b.name]["reuse_self_dv_r2"] for b in banks]))
    mean_lam_r2 = float(np.mean([per_ds[b.name]["lam_dv_r2"] for b in banks]))

    return {
        "per_dataset": per_ds,
        "mean_reuse_donor_dv_mse": round(mean_don_mse, 6),
        "mean_reuse_donor_dv_r2": round(mean_don_r2, 4),
        "mean_reuse_self_dv_r2": round(mean_self_r2, 4),
        "mean_lam_dv_r2": round(mean_lam_r2, 4),
        "pooled_erank_op": round(pooled_erank_op, 2),
        "pooled_aniso_op": round(pooled_aniso, 5),
        "pairwise_centroid_cos": {
            "chain_combo": round(c01, 4),
            "chain_rlbench": round(c02, 4),
            "combo_rlbench": round(c12, 4),
        },
        "cross_dataset_donor_matrix": [[round(float(x), 4) for x in row] for row in donor_matrix.tolist()],
        "cross_dataset_donor_frac": round(cross_ds_frac, 4),
    }


def _save_e35_snapshot(
    model: E29BehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "stage": f"e35_{config['group']}_s{config['seed']}",
        "step": int(step),
        "local_encoder": {k: v.detach().cpu() for k, v in model.local_encoder.state_dict().items()},
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": config,
        "val_metrics": val_m,
    }
    if model.reuse_module is not None:
        payload["reuse_module"] = {
            k: v.detach().cpu()
            for k, v in model.reuse_module.state_dict().items()
            if not k.startswith("queue_")
        }
    atomic_torch_save(payload, out_path)


def run_e35_pretraining(args: argparse.Namespace) -> Path:
    ensure_dirs()
    group = str(args.group)
    assert group in GROUP_SPECS, f"Unknown E35 group: {group}"
    spec = GROUP_SPECS[group]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir) if args.output_dir is not None else encoder_dir(group, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E35 Pretrain] Skipping completed run: {run_dir}", flush=True)
        return run_dir / "last_ema.pt"

    seed_everything(args.seed)
    t0 = time.monotonic()

    # Load all 3 strictly unlabeled train-only dataset banks (identical to E34!)
    bank_chain = UnlabeledVideoDatasetBank(
        name="chain",
        dataset_id=0,
        ep_id_offset=0,
        episodes_json=E5_CACHE_DIR / "episodes.json",
        frame_features_npy=E9_DENSE_CACHE_DIR / "frame_features.npy",
        frame_offsets_npy=E9_DENSE_CACHE_DIR / "frame_offsets.npy",
        ep_lengths_npy=E9_DENSE_CACHE_DIR / "ep_lengths.npy",
        motion_features_npy=E16_MOTION_CACHE_DIR / "motion_features.npy",
        motion_mean_npy=E16_MOTION_CACHE_DIR / "motion_mean.npy",
        motion_std_npy=E16_MOTION_CACHE_DIR / "motion_std.npy",
        device=device,
        resident_on_device=bool(args.gpu_resident_cache),
    )
    bank_combo = UnlabeledVideoDatasetBank(
        name="combination",
        dataset_id=1,
        ep_id_offset=100_000,
        episodes_json=E30_COMBO_CACHE_DIR / "episodes.json",
        frame_features_npy=E30_COMBO_CACHE_DIR / "frame_features.npy",
        frame_offsets_npy=E30_COMBO_CACHE_DIR / "frame_offsets.npy",
        ep_lengths_npy=E30_COMBO_CACHE_DIR / "ep_lengths.npy",
        motion_features_npy=COMBO_MOTION_DIR / "motion_features.npy",
        motion_mean_npy=COMBO_MOTION_DIR / "motion_mean.npy",
        motion_std_npy=COMBO_MOTION_DIR / "motion_std.npy",
        device=device,
        resident_on_device=bool(args.gpu_resident_cache),
    )
    bank_rlb = UnlabeledVideoDatasetBank(
        name="rlbench",
        dataset_id=2,
        ep_id_offset=200_000,
        episodes_json=RLBENCH_TRAIN1800_DIR / "episodes.json",
        frame_features_npy=RLBENCH_TRAIN1800_DIR / "frame_features.npy",
        frame_offsets_npy=RLBENCH_TRAIN1800_DIR / "frame_offsets.npy",
        ep_lengths_npy=RLBENCH_TRAIN1800_DIR / "ep_lengths.npy",
        motion_features_npy=RLBENCH_TRAIN1800_DIR / "motion_features.npy",
        motion_mean_npy=RLBENCH_TRAIN1800_DIR / "motion_mean.npy",
        motion_std_npy=RLBENCH_TRAIN1800_DIR / "motion_std.npy",
        device=device,
        resident_on_device=bool(args.gpu_resident_cache),
        val_episodes_json=E18_RLBENCH_CACHE_DIR / "episodes.json",
        val_frame_features_npy=E18_RLBENCH_CACHE_DIR / "frame_features.npy",
        val_frame_offsets_npy=E18_RLBENCH_CACHE_DIR / "frame_offsets.npy",
        val_ep_lengths_npy=E18_RLBENCH_CACHE_DIR / "ep_lengths.npy",
    )
    banks = [bank_chain, bank_combo, bank_rlb]
    batch_splits = (86, 86, 84)
    assert sum(batch_splits) == args.batch_size

    # Shared 3-dataset LinearCVCCAEncoder (unlabeled 2D optical flow only)
    cv_ckpt = Path(args.cv_geo_ckpt)
    assert cv_ckpt.is_file(), f"Missing CV-Geo CCA checkpoint: {cv_ckpt}"
    cv_pl = torch.load(cv_ckpt, map_location="cpu", weights_only=False)
    cv_geo_enc = LinearCVCCAEncoder(**cv_pl["config"]).to(device).eval()
    cv_geo_enc.load_state_dict(cv_pl["state_dict"], strict=True)
    for p in cv_geo_enc.parameters():
        p.requires_grad_(False)

    # Bit-identical RANDOM initialization across Group A and Group B for a given seed!
    model = E29BehaviorModel(
        use_reuse=True,
        use_compat=False,
        init_seed=args.seed,
        top_k_donors=16,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        max_skew_alpha=0.06,
        dropout=0.10,
    ).to(device)
    assert model.compat_head is None
    assert model.reuse_module is not None
    enc_init_sha = _module_sha256(model.local_encoder)
    reuse_init_sha = _module_sha256(model.reuse_module)

    # Reset RNG after model construction so training randomness is strictly seeded identically!
    seed_everything(args.seed + 35000)

    print(
        f"[E35:{group}/s{args.seed}] Loaded 3 banks in {time.monotonic()-t0:.1f}s | "
        f"Chain={bank_chain.num_train_episodes:,}, Combo={bank_combo.num_train_episodes:,}, "
        f"RLB={bank_rlb.num_train_episodes:,} | RANDOM INIT sha(enc={enc_init_sha}, reuse={reuse_init_sha}) | "
        f"use_lam={spec['use_lam']} l_vid={spec['lambda_vid']} l_reu={spec['lambda_reuse']} "
        f"reuse_self_w={spec['reuse_self_weight']} | dev={torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(args.lr_warmup_proportion * total_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = EMAModel(
        model.parameters(),
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "experiment": "e35_multi_dataset_lam_free_reuse",
        "group": group,
        "description": spec["description"],
        "init_mode": "random_from_scratch",
        "init_seed": int(args.seed),
        "enc_init_sha256": enc_init_sha,
        "reuse_init_sha256": reuse_init_sha,
        "use_lam": bool(spec["use_lam"]),
        "use_reuse": True,
        "use_compat": False,
        "lambda_vid": float(spec["lambda_vid"]),
        "lambda_reuse": float(spec["lambda_reuse"]),
        "reuse_self_weight": float(spec["reuse_self_weight"]),
        "warmup_reuse": bool(spec["warmup_reuse"]),
        "use_global_mean_centering": False,
        "compact_manifold": True,
        "op_dim": int(OP_DIM),
        "cv_geo_ckpt": str(cv_ckpt.resolve()),
        "uses_actions": False,
        "uses_task_or_layout_ids": False,
        "uses_language": False,
        "uses_depth": False,
        "batch_size": int(args.batch_size),
        "batch_splits": {"chain": batch_splits[0], "combination": batch_splits[1], "rlbench": batch_splits[2]},
        "allow_cross_dataset_donors": True,
        "train_episodes": {
            "chain": bank_chain.num_train_episodes,
            "combination": bank_combo.num_train_episodes,
            "rlbench": bank_rlb.num_train_episodes,
            "total": sum(b.num_train_episodes for b in banks),
        },
        "total_steps": total_steps,
        "eval_every": int(args.eval_every),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "lr_warmup_proportion": float(args.lr_warmup_proportion),
        "rel_warmup_steps": int(args.rel_warmup_steps),
        "clip_grad_norm": float(args.clip_grad_norm),
        "ema_decay": float(args.ema_decay),
        "seed": int(args.seed),
        "encoder_params": sum(p.numel() for p in model.local_encoder.parameters()),
        "total_pretrain_params": sum(p.numel() for p in model.parameters()),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    init_val = evaluate_e35_validation(model, banks, device)
    print(
        f"[E35:{group}/s{args.seed} step     0/{total_steps}] INIT "
        f"don_r2(ch/co/rl)={init_val['per_dataset']['chain']['reuse_donor_dv_r2']:.4f}/"
        f"{init_val['per_dataset']['combination']['reuse_donor_dv_r2']:.4f}/"
        f"{init_val['per_dataset']['rlbench']['reuse_donor_dv_r2']:.4f} | "
        f"erank_op={init_val['pooled_erank_op']:.1f} xds={100*init_val['cross_dataset_donor_frac']:.1f}%",
        flush=True,
    )

    # Bit-identical data sampling RNG stream across Group A and Group B!
    rngs = [np.random.default_rng(args.seed + 3500 + i) for i in range(3)]
    grad_audit_steps = {100, 600, 2000}
    for st in range(args.eval_every, total_steps + 1, args.eval_every):
        grad_audit_steps.add(st)
    grad_audit_steps.add(total_steps)
    if total_steps < 100:
        grad_audit_steps = {max(1, total_steps // 2), total_steps}

    best_don_mse = float("inf")
    best_step = 0
    history: List[Dict[str, Any]] = [{"step": 0, "train": None, "val": init_val}]
    grad_history: List[Dict[str, Any]] = []

    wt0 = time.monotonic()
    t_train_start = time.monotonic()
    acc = {
        "lam": 0.0,
        "vid": 0.0,
        "reu": 0.0,
        "reu_soft": 0.0,
        "reu_top1": 0.0,
        "reu_self_diag": 0.0,
        "reu_cyc": 0.0,
        "reu_eq": 0.0,
        "creg": 0.0,
        "tot": 0.0,
    }
    acc_n = 0

    for step in range(1, total_steps + 1):
        model.train()
        parts = [
            b.sample_paired_batch(bs, r, within_ep_frac=0.5)
            for b, bs, r in zip(banks, batch_splits, rngs)
        ]
        for pt in parts:
            assert pt["actions_10d"] is None, "Action leaked into unlabeled multi-dataset stream!"

        clip_rgb = torch.cat([pt["clip_rgb"] for pt in parts], dim=0)
        clip_pad_mask = torch.cat([pt["clip_pad_mask"] for pt in parts], dim=0)
        clip_motion = torch.cat([pt["clip_motion"] for pt in parts], dim=0)
        ep_ids = torch.cat([pt["ep_ids"] for pt in parts], dim=0)

        warm = (
            step / float(args.rel_warmup_steps)
            if (args.rel_warmup_steps > 0 and step <= args.rel_warmup_steps)
            else 1.0
        )
        cur_lvid = float(spec["lambda_vid"]) * warm
        cur_lreu = float(spec["lambda_reuse"]) * (warm if spec["warmup_reuse"] else 1.0)

        optimizer.zero_grad(set_to_none=True)

        with amp_ctx:
            b_u = model.encode_local_behavior(clip_rgb, clip_pad_mask)

        z_op_u = b_u[:, :, : model.op_dim]
        z_res_u = b_u[:, :, model.op_dim :]

        # 1. LAM loss (ONLY in Group A; COMPLETELY REMOVED in Group B!)
        if spec["use_lam"]:
            lam_loss, stats = model.urbe.compute_lam_loss(b_u, clip_rgb, clip_pad_mask, None)
            compact_reg_loss = b_u.new_zeros(())
        else:
            lam_loss = b_u.new_zeros(())
            stats = {}
            # Retain non-predictive Compact Manifold / Op-Res Split scale regularization
            # (exact same coefficients as URBEModel.compute_lam_loss, ZERO future prediction!)
            l_res_reg = 0.015 * z_res_u.float().square().mean() if model.op_dim < EMBED_DIM else b_u.new_zeros(())
            l_op_l2 = 0.003 * z_op_u.float().square().mean()
            compact_reg_loss = l_res_reg + l_op_l2

        # 2. CV-Geo canonical motion geometry loss (0.25 in both A and B)
        vid_loss = b_u.new_zeros(())
        if cur_lvid > 0.0:
            with torch.no_grad():
                u_cv, agree = cv_geo_enc.encode_canonical(clip_motion, clip_pad_mask)
                pw = torch.sigmoid((agree - 0.15) / 0.20)
            vid_loss, vs = compute_weighted_displacement_loss(z_op_u, u_cv, pair_weights=pw)
            stats.update({f"geo_{k}": v for k, v in vs.items()})

        # 3. Cross-Demonstration Reuse loss (0.25 w/ self=0.5 in A; 1.0 w/ self=0.0 in B!)
        do_cyc = step > args.rel_warmup_steps
        do_eq = step > args.rel_warmup_steps
        z_reuse = b_u[:, :, : model.urbe.reuse_dim]
        reu_loss, rs, reu_terms = compute_reuse_loss_decomposed(
            model.reuse_module,
            z_reuse,
            z_reuse,
            clip_rgb,
            clip_pad_mask,
            ep_ids,
            encoder_fn=model.encode_local_behavior if do_cyc else None,
            extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
            use_cycle=do_cyc,
            use_equiv=do_eq,
            self_weight=float(spec["reuse_self_weight"]),
        )
        stats.update(rs)

        weighted_vid = cur_lvid * vid_loss
        weighted_reu = cur_lreu * reu_loss
        total_loss = lam_loss + weighted_vid + weighted_reu + compact_reg_loss

        # Record exact gradient contribution audit at scheduled steps BEFORE backward()
        if step in grad_audit_steps:
            g_diag = measure_step_gradient_audit(
                model,
                b_u,
                lam_term=lam_loss,
                cvgeo_term=weighted_vid,
                reuse_term=weighted_reu,
                compact_reg_term=compact_reg_loss,
                reuse_subterms=reu_terms,
                cur_lreu=cur_lreu,
            )
            g_entry = {
                "step": step,
                "warm": round(warm, 4),
                "cur_lvid": round(cur_lvid, 4),
                "cur_lreu": round(cur_lreu, 4),
                "do_cycle_equiv": bool(do_cyc),
                "grad_audit": g_diag,
            }
            grad_history.append(g_entry)
            ps = g_diag["proj_share_pct"]
            ns = g_diag["norm_share_pct"]
            cs = g_diag["pairwise_cosines"]
            print(
                f"  [GradAudit {group} step {step:5d}] "
                f"norm(lam/cvg/reu/creg)={g_diag['encoder_grad_norms']['lam']:.3f}/"
                f"{g_diag['encoder_grad_norms']['cvgeo']:.3f}/"
                f"{g_diag['encoder_grad_norms']['reuse']:.3f}/"
                f"{g_diag['encoder_grad_norms']['compact_reg']:.3f} | "
                f"proj%(lam/cvg/reu/creg)={ps['lam']:.1f}/{ps['cvgeo']:.1f}/{ps['reuse']:.1f}/{ps['compact_reg']:.1f} | "
                f"norm%(reu/cvg)={ns['reuse']:.1f}/{ns['cvgeo']:.1f} ratio={g_diag['reuse_vs_cvgeo_norm_ratio']:.2f}x | "
                f"cos(reu,cvg)={cs['reuse_vs_cvgeo']:+.3f}",
                flush=True,
            )
            atomic_write_json(
                {"group": group, "seed": int(args.seed), "audits": grad_history},
                run_dir / "grad_audit.json",
            )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(model.parameters())

        acc["lam"] += float(lam_loss.item())
        acc["vid"] += float(vid_loss.item())
        acc["reu"] += float(reu_loss.item())
        acc["reu_soft"] += float(rs["reuse_soft"].item())
        acc["reu_top1"] += float(rs["reuse_top1"].item())
        acc["reu_self_diag"] += float(rs["fwd_self"].item())
        acc["reu_cyc"] += float(rs["cycle_loss"].item())
        acc["reu_eq"] += float(rs["equiv_loss"].item())
        acc["creg"] += float(compact_reg_loss.item())
        acc["tot"] += float(total_loss.item())
        acc_n += 1

        need_eval = (step % args.eval_every == 0) or (step == total_steps)
        if need_eval:
            dt = time.monotonic() - wt0
            ema.store(model.parameters())
            ema.copy_to(model.parameters())
            val_m = evaluate_e35_validation(model, banks, device)
            if val_m["mean_reuse_donor_dv_mse"] < best_don_mse or best_step == 0:
                best_don_mse = val_m["mean_reuse_donor_dv_mse"]
                best_step = step
                _save_e35_snapshot(model, config, step, val_m, run_dir / "best.pt")
            if step == total_steps:
                _save_e35_snapshot(model, config, step, val_m, run_dir / "last_ema.pt")
            ema.restore(model.parameters())

            rec = {
                "step": step,
                "elapsed_sec": round(time.monotonic() - t_train_start, 1),
                "train": {
                    "lam_loss": round(acc["lam"] / max(acc_n, 1), 6),
                    "vid_loss": round(acc["vid"] / max(acc_n, 1), 6),
                    "reuse_loss": round(acc["reu"] / max(acc_n, 1), 6),
                    "reuse_soft": round(acc["reu_soft"] / max(acc_n, 1), 6),
                    "reuse_top1": round(acc["reu_top1"] / max(acc_n, 1), 6),
                    "reuse_self_diag": round(acc["reu_self_diag"] / max(acc_n, 1), 6),
                    "reuse_cycle": round(acc["reu_cyc"] / max(acc_n, 1), 6),
                    "reuse_equiv": round(acc["reu_eq"] / max(acc_n, 1), 6),
                    "compact_reg_loss": round(acc["creg"] / max(acc_n, 1), 6),
                    "total_loss": round(acc["tot"] / max(acc_n, 1), 6),
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                    "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
                },
                "val": val_m,
            }
            history.append(rec)
            atomic_write_json(
                {
                    "config": config,
                    "best_step": best_step,
                    "best_mean_reuse_donor_dv_mse": best_don_mse,
                    "total_elapsed_sec": round(time.monotonic() - t_train_start, 1),
                    "history": history,
                    "grad_audit_history": grad_history,
                },
                run_dir / "metrics.json",
            )
            p_ch = val_m["per_dataset"]["chain"]
            p_co = val_m["per_dataset"]["combination"]
            p_rl = val_m["per_dataset"]["rlbench"]
            print(
                f"[E35:{group}/s{args.seed} {step:5d}/{total_steps}] "
                f"lam={rec['train']['lam_loss']:.4f} vid={rec['train']['vid_loss']:.4f} "
                f"reu={rec['train']['reuse_loss']:.4f}(sft={rec['train']['reuse_soft']:.4f},t1={rec['train']['reuse_top1']:.4f}) | "
                f"don_r2(ch/co/rl)={p_ch['reuse_donor_dv_r2']:.4f}/{p_co['reuse_donor_dv_r2']:.4f}/{p_rl['reuse_donor_dv_r2']:.4f} "
                f"erank={val_m['pooled_erank_op']:.1f} aniso={val_m['pooled_aniso_op']:.4f} "
                f"xds={100*val_m['cross_dataset_donor_frac']:.1f}% | {rec['train']['steps_per_sec']:.2f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            for k in acc:
                acc[k] = 0.0
            acc_n = 0

    print(
        f"[E35:{group}/s{args.seed} DONE] -> {run_dir / 'last_ema.pt'} in {time.monotonic()-t_train_start:.1f}s",
        flush=True,
    )
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", type=str, required=True, choices=list(E35_GROUPS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--cv-geo-ckpt", type=Path, default=CV_GEO_CCA_MULTI_CKPT)
    p.add_argument("--rel-warmup-steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--eval-every", type=int, default=4023)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-5)
    p.add_argument("--lr-warmup-proportion", type=float, default=0.05)
    p.add_argument("--clip-grad-norm", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--gpu-resident-cache", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_e35_pretraining(parse_args())
