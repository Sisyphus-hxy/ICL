"""E37 Dual-GPU DDP 3-Stage Pretrainer: Self-Supervised In-Context Behavioral Metric Learning.

Supports all 4 experimental configurations with bit-identical Stage 1 `E0` handoff:
  - `full`      (`e37_full_metric`):        LAM + Reuse + Fixed Anchor + Behavioral Metric Learning
  - `lam_only`  (`e37_ablation_lam_only`):  LAM Only (continuous Stage 1 objective, no Reuse/Metric)
  - `lam_reuse` (`e37_ablation_lam_reuse`): LAM + Reuse + Fixed Anchor (no Behavioral Metric)
  - `no_anchor` (`e37_ablation_no_anchor`): LAM + Reuse + Behavioral Metric WITHOUT Fixed Anchor
                                            (lambda_A = 0, moving EMA target instead of frozen E0)

Launch on Physical GPUs 0 & 1 (RTX A6000 x2):
  CUDA_VISIBLE_DEVICES=GPU-e0914423-1b44-589b-fdb3-0360e8f79b43,GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272 \
    torchrun --standalone --nproc_per_node=2 -m e37.pretrain --mode full --seed 42
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything

from . import (
    EMBED_DIM,
    FULL_PRETRAIN_STEPS,
    OP_DIM,
    RUN_FULL,
    RUN_LAM_ONLY,
    RUN_LAM_REUSE,
    RUN_NO_ANCHOR,
    STAGE1_END,
    STAGE2_END,
    Z_OP_DIM,
    encoder_dir,
    ensure_dirs,
)
from .data import (
    DATASET_NAMES,
    DEFAULT_PER_RANK_SPLITS,
    E37MultiSourceDataBank,
)
from .model import (
    E37BehaviorMetricModel,
    ddp_all_gather_no_grad,
    ddp_all_gather_with_grad,
    module_sha256,
)

MODE_TO_RUN_NAME = {
    "full": RUN_FULL,
    "lam_only": RUN_LAM_ONLY,
    "lam_reuse": RUN_LAM_REUSE,
    "no_anchor": RUN_NO_ANCHOR,
}


@dataclass(frozen=True)
class E37Schedule:
    step: int
    stage: str
    w_lam: float
    w_reuse: float
    reuse_active: bool
    reuse_self_weight: float
    w_anchor: float
    w_reg: float
    w_metric: float
    metric_active: bool


def get_e37_schedule(
    step: int,
    *,
    mode: str,
    stage1_end: int = STAGE1_END,
    stage2_end: int = STAGE2_END,
    lambda_anchor: float = 0.25,
    lambda_reg: float = 0.05,
    lambda_metric: float = 0.50,
    metric_warmup_steps: int = 1000,
) -> E37Schedule:
    """Compute exact 3-stage loss weights for a 1-indexed step."""
    use_reuse = mode in ("full", "lam_reuse", "no_anchor")
    use_anchor = mode in ("full", "lam_reuse")
    use_metric = mode in ("full", "no_anchor")

    if step <= stage1_end or not use_reuse:
        return E37Schedule(
            step=step,
            stage="stage1_lam_bootstrap" if step <= stage1_end else "lam_only_cont",
            w_lam=1.0,
            w_reuse=0.0,
            reuse_active=False,
            reuse_self_weight=0.0,
            w_anchor=0.0,
            w_reg=0.0,
            w_metric=0.0,
            metric_active=False,
        )

    if step <= stage2_end:
        t = (step - stage1_end) / float(max(stage2_end - stage1_end, 1))
        w_lam = 1.0 - 0.9 * t  # 1.0 -> 0.1
        w_reuse = 0.25 + 0.75 * t  # 0.25 -> 1.0
        self_w = 0.25 * (1.0 - t)  # Smooth transition 0.25 -> 0.0
        w_anchor = (lambda_anchor * t) if use_anchor else 0.0
        w_reg = lambda_reg * t
        return E37Schedule(
            step=step,
            stage="stage2_reuse_transition",
            w_lam=w_lam,
            w_reuse=w_reuse,
            reuse_active=True,
            reuse_self_weight=self_w,
            w_anchor=w_anchor,
            w_reg=w_reg,
            w_metric=0.0,
            metric_active=False,
        )

    # Stage 3: Reuse-Dominant + Anchor + Anti-Collapse + Implicit Behavioral Metric Learning
    mw = (
        min(1.0, (step - stage2_end) / float(max(metric_warmup_steps, 1)))
        if use_metric
        else 0.0
    )
    w_metric = lambda_metric * mw
    return E37Schedule(
        step=step,
        stage="stage3_reuse_dominant",
        w_lam=0.1,
        w_reuse=1.0,
        reuse_active=True,
        reuse_self_weight=0.0,
        w_anchor=lambda_anchor if use_anchor else 0.0,
        w_reg=lambda_reg,
        w_metric=w_metric,
        metric_active=bool(use_metric and w_metric > 0.0),
    )


def _setup_ddp() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dev = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend="nccl", init_method="env://", device_id=dev)
        return rank, world_size, local_rank, dev
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, dev


def _flat_grad(params: List[nn.Parameter], loss: torch.Tensor) -> torch.Tensor:
    if (not loss.requires_grad) or float(loss.detach().abs().item()) == 0.0:
        return torch.zeros(sum(p.numel() for p in params), device=params[0].device, dtype=torch.float32)
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    parts = [
        (g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
        for g, p in zip(grads, params)
    ]
    return torch.cat(parts, dim=0)


def measure_e37_gradient_audit(
    raw_model: E37BehaviorMetricModel,
    b_curr: torch.Tensor,
    *,
    lam_term: torch.Tensor,
    reuse_term: torch.Tensor,
    anchor_term: torch.Tensor,
    raw_anchor_loss: torch.Tensor,
    reg_term: torch.Tensor,
    metric_term: torch.Tensor,
) -> Dict[str, Any]:
    """Measure exact encoder gradient norms, projection shares, and pairwise cosines."""
    enc_params = [p for p in raw_model.local_encoder.parameters() if p.requires_grad]

    g_lam = _flat_grad(enc_params, lam_term)
    g_reu = _flat_grad(enc_params, reuse_term)
    g_anc = _flat_grad(enc_params, anchor_term)
    g_anc_raw = _flat_grad(enc_params, raw_anchor_loss)
    g_reg = _flat_grad(enc_params, reg_term)
    g_met = _flat_grad(enc_params, metric_term)
    g_tot = g_lam + g_reu + g_anc + g_reg + g_met

    total_loss = lam_term + reuse_term + anchor_term + reg_term + metric_term
    b_ref = getattr(raw_model, "_last_b_curr", b_curr)
    g_b_tup = torch.autograd.grad(total_loss, b_ref, retain_graph=True, allow_unused=True)
    if g_b_tup[0] is not None:
        g_b = g_b_tup[0].detach().float()
        g_zop = float(g_b[:, :, :OP_DIM].norm().item())
        g_zres = float(g_b[:, :, OP_DIM:].norm().item())
    else:
        g_zop = 0.0
        g_zres = 0.0

    reuse_params = [p for p in raw_model.reuse_module.parameters() if p.requires_grad]
    g_reuse_head = _flat_grad(reuse_params, total_loss)

    vecs = {
        "lam": g_lam,
        "reuse": g_reu,
        "anchor": g_anc,
        "anchor_raw": g_anc_raw,
        "reg": g_reg,
        "metric": g_met,
        "total": g_tot,
    }
    norms = {k: float(v.norm().item()) for k, v in vecs.items()}
    tot_sq = max(norms["total"] ** 2, 1e-12)
    sum_main = max(norms["lam"] + norms["reuse"] + norms["anchor"] + norms["reg"] + norms["metric"], 1e-12)

    norm_shares = {
        k: round(100.0 * norms[k] / sum_main, 2)
        for k in ("lam", "reuse", "anchor", "reg", "metric")
    }
    proj_shares = {
        k: round(100.0 * float(torch.dot(vecs[k], g_tot).item()) / tot_sq, 2)
        for k in ("lam", "reuse", "anchor", "reg", "metric")
    }

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        na, nb = float(a.norm().item()), float(b.norm().item())
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return round(float(torch.dot(a, b).item() / (na * nb)), 4)

    return {
        "encoder_grad_norms": {k: round(v, 5) for k, v in norms.items()},
        "head_grad_norms": {"reuse_module": round(float(g_reuse_head.norm().item()), 6)},
        "norm_share_pct": norm_shares,
        "proj_share_pct": proj_shares,
        "pairwise_cosines": {
            "reuse_vs_lam": _cos(g_reu, g_lam),
            "reuse_vs_anchor": _cos(g_reu, g_anc),
            "reuse_vs_metric": _cos(g_reu, g_met),
            "lam_vs_metric": _cos(g_lam, g_met),
            "anchor_vs_metric": _cos(g_anc, g_met),
            "lam_vs_anchor": _cos(g_lam, g_anc),
        },
        "latent_grad_norms": {
            "z_op": round(g_zop, 6),
            "z_res": round(g_zres, 6),
            "z_res_to_z_op_ratio": round(g_zres / max(g_zop, 1e-12), 4),
        },
    }


def _compute_geom_torch(Z: torch.Tensor) -> Dict[str, float]:
    """Effective Rank, Anisotropy (raw cosine), Uniformity (t=2 raw & centered) on GPU."""
    zt = Z.float()
    N = zt.shape[0]
    zc = zt - zt.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(zc)
    ev = s * s
    p = (ev / ev.sum().clamp_min(1e-12)).clamp_min(1e-12)
    erank = float(torch.exp(-(p * p.log()).sum()).item())

    zn = F.normalize(zt, dim=-1, eps=1e-6)
    aniso = float((zn.mean(dim=0).square().sum().item() * N - 1.0) / max(N - 1, 1))

    off = ~torch.eye(N, device=zt.device, dtype=torch.bool)
    sqd_raw = (2.0 - 2.0 * (zn @ zn.T)).clamp_min(0.0)
    unif_raw = float((torch.logsumexp(-2.0 * sqd_raw[off], dim=0) - math.log(int(off.sum().item()))).item())

    zcn = F.normalize(zc, dim=-1, eps=1e-6)
    sqd_c = (2.0 - 2.0 * (zcn @ zcn.T)).clamp_min(0.0)
    unif_cent = float((torch.logsumexp(-2.0 * sqd_c[off], dim=0) - math.log(int(off.sum().item()))).item())
    return {
        "erank": round(erank, 2),
        "aniso": round(aniso, 5),
        "unif_raw": round(unif_raw, 4),
        "unif_cent": round(unif_cent, 4),
    }


def _eval_dataset_identity_probe(Z: torch.Tensor, ds_ids: torch.Tensor, ep_ids: torch.Tensor) -> float:
    """Episode-disjoint 50/50 closed-form Ridge linear probe for 4-way Dataset Identity (%)."""
    X = Z.float()
    y = ds_ids.long()
    # Deterministic episode-level 50/50 split via parity of hashed ep_id
    tr_mask = ((ep_ids * 2654435761) & 1) == 0
    va_mask = ~tr_mask
    if int(tr_mask.sum().item()) < 32 or int(va_mask.sum().item()) < 32:
        n2 = X.shape[0] // 2
        tr_mask = torch.arange(X.shape[0], device=X.device) < n2
        va_mask = ~tr_mask

    X_tr = X[tr_mask]
    X_va = X[va_mask]
    mu = X_tr.mean(dim=0, keepdim=True)
    sd = X_tr.std(dim=0, keepdim=True).clamp_min(1e-4)
    X_tr = (X_tr - mu) / sd
    X_va = (X_va - mu) / sd
    # Dual ridge (N_tr x N_tr) for fast exact solve
    Y_tr = F.one_hot(y[tr_mask], num_classes=4).float()
    K = X_tr @ X_tr.T
    K.diagonal().add_(10.0)
    alpha = torch.linalg.solve(K, Y_tr)
    logits = (X_va @ X_tr.T) @ alpha
    acc = float((logits.argmax(dim=-1) == y[va_mask]).float().mean().item()) * 100.0
    return round(acc, 2)


@torch.inference_mode()
def evaluate_e37_validation(
    raw_model: E37BehaviorMetricModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
    *,
    use_fixed_anchor: bool = True,
) -> Dict[str, Any]:
    """Comprehensive read-only held-out validation across all 4 sources (DROID, Chain, Combo, RLBench)."""
    raw_model.eval()
    per_ds: Dict[str, Any] = {}
    all_zop: List[torch.Tensor] = []
    all_ep: List[torch.Tensor] = []
    all_ds: List[torch.Tensor] = []
    all_ctx: List[torch.Tensor] = []
    all_dz: List[torch.Tensor] = []
    ds_means_raw: List[torch.Tensor] = []
    ds_means_unit: List[torch.Tensor] = []

    use_e0 = bool(use_fixed_anchor and bool(raw_model.anchor_frozen_ready.item()))

    for ds_name in DATASET_NAMES:
        pack = val_packs[ds_name]
        cc = pack["clip_curr"].to(device).float()
        pc = pack["pad_curr"].to(device)
        cf = pack["clip_fut"].to(device).float()
        pf = pack["pad_fut"].to(device)
        ep = pack["ep_ids"].to(device)
        ds = pack["ds_ids"].to(device)
        N = cc.shape[0]

        zop_l, zres_l, ctx_l, dz_l = [], [], [], []
        for s in range(0, N, 256):
            e = min(s + 256, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_t = raw_model.encode_local_behavior(cc[s:e], pc[s:e])
            zop_l.append(b_t[:, :, :OP_DIM].float().reshape(e - s, Z_OP_DIM))
            zres_l.append(b_t[:, :, OP_DIM:].float().reshape(e - s, Z_OP_DIM))
            _, ctx_b, dz_b = raw_model.encode_anchor_targets(
                cc[s:e], pc[s:e], cf[s:e], pf[s:e], use_fixed_anchor=use_e0
            )
            ctx_l.append(ctx_b)
            dz_l.append(dz_b)

        Z_op = torch.cat(zop_l, dim=0)
        Z_res = torch.cat(zres_l, dim=0)
        CTX = torch.cat(ctx_l, dim=0)
        DZ = torch.cat(dz_l, dim=0)

        gm = _compute_geom_torch(Z_op)
        z_op_rms = float(Z_op.square().mean().sqrt().item())
        z_res_rms = float(Z_res.square().mean().sqrt().item())
        res_ratio = float(Z_res.square().sum().item() / max((Z_op.square().sum() + Z_res.square().sum()).item(), 1e-12))

        # Within-dataset Reuse evaluation in Anchor Δz^0 space
        W, _, _ = raw_model.reuse_module.compute_relation_weights(Z_op, Z_op, ep, ep)
        z_soft = W @ Z_op
        top1_i = torch.argmax(W, dim=-1)
        z_top1 = Z_op[top1_i]
        pred_soft = raw_model.reuse_module.forward_pred(CTX, z_soft)
        pred_top1 = raw_model.reuse_module.forward_pred(CTX, z_top1)
        pred_null = raw_model.reuse_module.forward_pred(CTX, torch.zeros_like(Z_op))
        pred_self = raw_model.reuse_module.forward_pred(CTX, Z_op)

        var_dz = (DZ - DZ.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
        soft_r2 = float(1.0 - (pred_soft - DZ).square().mean().item() / var_dz.item())
        top1_r2 = float(1.0 - (pred_top1 - DZ).square().mean().item() / var_dz.item())
        null_r2 = float(1.0 - (pred_null - DZ).square().mean().item() / var_dz.item())
        self_r2 = float(1.0 - (pred_self - DZ).square().mean().item() / var_dz.item())
        l_soft = float(raw_model.reuse_module.per_sample_pred_loss(pred_soft, DZ).mean().item())
        l_null = float(raw_model.reuse_module.per_sample_pred_loss(pred_null, DZ).mean().item())

        per_ds[ds_name] = {
            **gm,
            "z_op_rms": round(z_op_rms, 4),
            "z_res_rms": round(z_res_rms, 4),
            "z_res_energy_ratio": round(res_ratio, 4),
            "mean_norm": round(float(Z_op.mean(dim=0).norm().item()), 4),
            "reuse_soft_r2": round(soft_r2, 4),
            "reuse_top1_r2": round(top1_r2, 4),
            "reuse_null_r2": round(null_r2, 4),
            "reuse_self_r2": round(self_r2, 4),
            "reuse_soft_loss": round(l_soft, 5),
            "reuse_null_loss": round(l_null, 5),
            "reuse_gain_over_null": round(l_null - l_soft, 5),
        }

        ds_means_raw.append(Z_op.mean(dim=0))
        ds_means_unit.append(F.normalize(Z_op, dim=-1, eps=1e-6).mean(dim=0))
        # Take balanced 256 clips/ds for pooled 4-dataset geometry & routing
        k_sub = min(256, N)
        all_zop.append(Z_op[:k_sub])
        all_ep.append(ep[:k_sub])
        all_ds.append(ds[:k_sub])
        all_ctx.append(CTX[:k_sub])
        all_dz.append(DZ[:k_sub])

    Z_pool = torch.cat(all_zop, dim=0)
    ep_pool = torch.cat(all_ep, dim=0)
    ds_pool = torch.cat(all_ds, dim=0)
    pooled_geom = _compute_geom_torch(Z_pool)
    ds_id_acc = _eval_dataset_identity_probe(Z_pool, ds_pool, ep_pool)

    # Cross-domain mean drift diagnostics (centroid cosines & linear MMD^2)
    centroid_cos: Dict[str, float] = {}
    mmd2_pairs: Dict[str, float] = {}
    for i in range(4):
        for j in range(i + 1, 4):
            key = f"{DATASET_NAMES[i]}_vs_{DATASET_NAMES[j]}"
            c_ij = float(F.cosine_similarity(ds_means_raw[i][None], ds_means_raw[j][None], eps=1e-8).item())
            m_ij = float((ds_means_unit[i] - ds_means_unit[j]).square().sum().item())
            centroid_cos[key] = round(c_ij, 4)
            mmd2_pairs[key] = round(m_ij, 4)

    # 4x4 Cross-Dataset Donor Routing Matrix
    W_pool, _, _ = raw_model.reuse_module.compute_relation_weights(Z_pool, Z_pool, ep_pool, ep_pool)
    routing_mat = np.zeros((4, 4), dtype=np.float64)
    for qi in range(4):
        qm = ds_pool == qi
        for dj in range(4):
            dm = ds_pool == dj
            routing_mat[qi, dj] = float(W_pool[qm][:, dm].sum(dim=-1).mean().item())
    xds_donor_frac = float(1.0 - np.trace(routing_mat) / 4.0)

    # Pooled kNN cross-dataset top-1 rate on raw cosine z_op
    zpn = F.normalize(Z_pool, dim=-1, eps=1e-6)
    sim_p = (zpn @ zpn.T).masked_fill(ep_pool[:, None] == ep_pool[None, :], -1e9)
    nn1 = sim_p.argmax(dim=-1)
    xds_knn1 = float((ds_pool[nn1] != ds_pool).float().mean().item()) * 100.0

    mean_soft_loss = float(np.mean([per_ds[d]["reuse_soft_loss"] for d in DATASET_NAMES]))
    mean_soft_r2 = float(np.mean([per_ds[d]["reuse_soft_r2"] for d in DATASET_NAMES]))
    return {
        "per_dataset": per_ds,
        "pooled_erank_op": pooled_geom["erank"],
        "pooled_aniso_op": pooled_geom["aniso"],
        "pooled_unif_raw": pooled_geom["unif_raw"],
        "pooled_unif_cent": pooled_geom["unif_cent"],
        "dataset_identity_probe_4way_pct": ds_id_acc,
        "pooled_xds_knn1_pct": round(xds_knn1, 2),
        "cross_dataset_donor_frac": round(xds_donor_frac, 4),
        "routing_matrix_4x4": [[round(float(x), 4) for x in row] for row in routing_mat],
        "centroid_cosines": centroid_cos,
        "linear_mmd2": mmd2_pairs,
        "mean_reuse_soft_loss": round(mean_soft_loss, 6),
        "mean_reuse_soft_r2": round(mean_soft_r2, 4),
    }


@torch.inference_mode()
def calibrate_delta_z0_rms(
    raw_model: E37BehaviorMetricModel,
    bank: E37MultiSourceDataBank,
    device: torch.device,
    rank: int,
    world_size: int,
    seed: int = 37000,
) -> float:
    """Compute exact RMS scale of `Δz_i^0 = E_0(I_{t+H}) - E_0(I_t)` on train clips once at Stage 1 end."""
    rngs = [np.random.default_rng(seed + rank * 17 + i) for i in range(4)]
    sq_sum = torch.zeros(1, device=device, dtype=torch.float64)
    n_el = torch.zeros(1, device=device, dtype=torch.float64)
    raw_model.anchor_encoder.eval()
    for _ in range(8):
        batch = bank.sample_batch(DEFAULT_PER_RANK_SPLITS, rngs, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            z_c = raw_model.extract_z_op(raw_model.anchor_encoder(batch["clip_curr"].float(), batch["pad_curr"])).float()
            z_f = raw_model.extract_z_op(raw_model.anchor_encoder(batch["clip_fut"].float(), batch["pad_fut"])).float()
        dz = z_f - z_c
        sq_sum += dz.double().square().sum()
        n_el += float(dz.numel())
    if world_size > 1:
        dist.all_reduce(sq_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(n_el, op=dist.ReduceOp.SUM)
    rms = float(torch.sqrt(sq_sum / n_el.clamp_min(1.0)).clamp_min(1e-3).item())
    raw_model.delta_z0_rms.fill_(rms)
    return rms


def _collect_rng_state(data_rngs: List[np.random.Generator]) -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "data_rngs": [r.bit_generator.state for r in data_rngs],
    }


def _restore_rng_state(state: Dict[str, Any], data_rngs: List[np.random.Generator]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        try:
            torch.cuda.set_rng_state_all(state["torch_cuda"])
        except Exception:
            pass
    if state.get("data_rngs") is not None and len(state["data_rngs"]) == len(data_rngs):
        for r, st in zip(data_rngs, state["data_rngs"]):
            r.bit_generator.state = st


def _save_ema_snapshot(
    raw_model: E37BehaviorMetricModel,
    config: Dict[str, Any],
    step: int,
    stage: str,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "stage": f"e37_{config['mode']}_{stage}_s{config['seed']}",
        "step": int(step),
        "local_encoder": {k: v.detach().cpu() for k, v in raw_model.local_encoder.state_dict().items()},
        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "reuse_module": {k: v.detach().cpu() for k, v in raw_model.reuse_module.state_dict().items()},
        "config": config,
        "val_metrics": val_m,
    }
    atomic_torch_save(payload, out_path)


def _save_full_checkpoint(
    raw_model: E37BehaviorMetricModel,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    data_rngs: List[np.random.Generator],
    config: Dict[str, Any],
    step: int,
    stage: str,
    val_m: Dict[str, Any],
    extra_state: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "stage": stage,
        "step": int(step),
        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "local_encoder": {k: v.detach().cpu() for k, v in raw_model.local_encoder.state_dict().items()},
        "reuse_module": {k: v.detach().cpu() for k, v in raw_model.reuse_module.state_dict().items()},
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "rng_state": _collect_rng_state(data_rngs),
        "extra_state": extra_state,
        "config": config,
        "val_metrics": val_m,
    }
    atomic_torch_save(payload, out_path)


def run_e37_pretraining(args: argparse.Namespace) -> Path:
    rank, world_size, local_rank, device = _setup_ddp()
    is_main = rank == 0
    ensure_dirs()

    run_name = args.run_name or MODE_TO_RUN_NAME[args.mode]
    run_dir = Path(args.output_dir) if args.output_dir is not None else encoder_dir(run_name, args.seed)
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        if is_main:
            print(f"[E37 Pretrain] Skipping completed run: {run_dir}", flush=True)
        if world_size > 1:
            dist.destroy_process_group()
        return run_dir / "last_ema.pt"

    t0 = time.monotonic()
    # Warm OS page cache sequentially ONLY on rank 0 so both ranks share warm RAM pages!
    if is_main:
        bank = E37MultiSourceDataBank(warm_page_cache=bool(args.warm_page_cache))
    if world_size > 1:
        dist.barrier()
    if not is_main:
        bank = E37MultiSourceDataBank(warm_page_cache=False)

    # Determine per-rank batch splits summing to global batch_size (default 256)
    if world_size == 2 and args.batch_size == 256:
        per_rank_splits = DEFAULT_PER_RANK_SPLITS  # (106, 12, 6, 4) -> global (212, 24, 12, 8)
    elif world_size == 1 and args.batch_size == 256:
        per_rank_splits = (212, 24, 12, 8)
    else:
        local_bs = args.batch_size // world_size
        assert local_bs * world_size == args.batch_size
        n_rl = max(2, int(round(local_bs * 1800 / 60000)))
        n_co = max(2, int(round(local_bs * 2486 / 60000)))
        n_ch = max(2, int(round(local_bs * 5714 / 60000)))
        n_dr = local_bs - n_rl - n_co - n_ch
        per_rank_splits = (n_dr, n_ch, n_co, n_rl)

    # Fixed held-out validation packs (built on rank 0 only!)
    val_packs: Optional[Dict[str, Dict[str, torch.Tensor]]] = None
    if is_main:
        val_packs = {
            b.name: b.gather_val_clips(max_clips=args.val_clips_per_ds, seed=37123, device=torch.device("cpu"))
            for b in bank.banks
        }

    # Build model with identical random seed across ranks
    raw_model = E37BehaviorMetricModel(
        init_seed=args.seed,
        state_dim=256,
        top_k_donors=16,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        dropout=0.10,
    ).to(device)
    enc_init_sha = module_sha256(raw_model.local_encoder)
    reuse_init_sha = module_sha256(raw_model.reuse_module)

    # Trainable parameters ONLY (never include frozen anchor_encoder or EMA target encoders!)
    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(args.lr_warmup_proportion * total_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = EMAModel(
        trainable_params,
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    seed_everything(args.seed + 37000 + rank * 1009)
    rngs = [np.random.default_rng(args.seed + 37500 + rank * 100 + i) for i in range(4)]

    start_step = 0
    anchor_sha: Optional[str] = None
    lambda_anchor_calib = float(args.lambda_anchor_init)
    lambda_metric_calib = float(args.lambda_metric)
    history: List[Dict[str, Any]] = []
    grad_history: List[Dict[str, Any]] = []
    best_val_loss = float("inf")
    best_step = 0

    # Optional resume / branch from shared Stage 1 checkpoint (ZERO optimizer reset!)
    if args.resume_from is not None:
        ckpt_path = Path(args.resume_from)
        assert ckpt_path.is_file(), f"Missing resume checkpoint: {ckpt_path}"
        pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(pl["model"], strict=True)
        ema.load_state_dict(pl["ema"])
        ema.to(device)
        optimizer.load_state_dict(pl["optimizer"])
        lr_scheduler.load_state_dict(pl["lr_scheduler"])
        start_step = int(pl["step"])
        ext = pl.get("extra_state", {})
        anchor_sha = ext.get("anchor_e0_sha256")
        if anchor_sha is None and bool(raw_model.anchor_frozen_ready.item()):
            anchor_sha = module_sha256(raw_model.anchor_encoder)
        lambda_anchor_calib = float(ext.get("lambda_anchor_calib", lambda_anchor_calib))
        if rank == 0 and "rng_state" in pl:
            _restore_rng_state(pl["rng_state"], rngs)
        # Re-assert anchor parameters are strictly frozen!
        for p in raw_model.anchor_encoder.parameters():
            p.requires_grad_(False)
        raw_model.anchor_encoder.eval()
        if is_main:
            print(
                f"[E37:{run_name}] Resumed cleanly from {ckpt_path} at step {start_step} | "
                f"anchor_ready={bool(raw_model.anchor_frozen_ready.item())} sha={anchor_sha} "
                f"dz0_rms={float(raw_model.delta_z0_rms.item()):.4f} | optimizer/scheduler/EMA preserved!",
                flush=True,
            )

    # Wrap with DDP if multi-GPU
    if world_size > 1:
        ddp_model: nn.Module = DDP(
            raw_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
            broadcast_buffers=False,
        )
    else:
        ddp_model = raw_model

    use_fixed_anchor = args.mode in ("full", "lam_reuse")
    config: Dict[str, Any] = {
        "experiment": "e37_self_supervised_in_context_behavioral_metric_learning",
        "mode": str(args.mode),
        "run_name": str(run_name),
        "seed": int(args.seed),
        "world_size": int(world_size),
        "init_mode": "resume_stage1" if args.resume_from is not None else "random_from_scratch",
        "resume_from": str(args.resume_from) if args.resume_from is not None else None,
        "enc_init_sha256": enc_init_sha,
        "reuse_init_sha256": reuse_init_sha,
        "stage1_end": int(args.stage1_end),
        "stage2_end": int(args.stage2_end),
        "total_steps": total_steps,
        "eval_every": int(args.eval_every),
        "batch_size_global": int(args.batch_size),
        "per_rank_splits": {
            DATASET_NAMES[i]: int(per_rank_splits[i]) for i in range(4)
        },
        "global_batch_splits": {
            DATASET_NAMES[i]: int(per_rank_splits[i] * world_size) for i in range(4)
        },
        "train_samples": {b.name: b.num_train_samples for b in bank.banks},
        "total_train_samples": bank.total_train_samples,
        "op_dim": int(OP_DIM),
        "z_op_dim": int(Z_OP_DIM),
        "uses_clip_dv_target": False,
        "uses_external_teacher": False,
        "uses_actions_or_labels": False,
        "uses_cvgeo": False,
        "uses_cycle_or_equiv": False,
        "use_fixed_anchor": use_fixed_anchor,
        "anchor_grad_ratio_target": float(args.anchor_grad_ratio),
        "lambda_reg": float(args.lambda_reg),
        "lambda_metric": float(args.lambda_metric),
        "metric_subpool_size": int(args.metric_subpool),
        "metric_pos_quantile": float(args.metric_pos_q),
        "metric_neg_quantile": float(args.metric_neg_q),
        "metric_margin": float(args.metric_margin),
        "metric_beta": float(args.metric_beta),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "lr_warmup_proportion": float(args.lr_warmup_proportion),
        "clip_grad_norm": float(args.clip_grad_norm),
        "ema_decay": float(args.ema_decay),
        "encoder_params": sum(p.numel() for p in raw_model.local_encoder.parameters()),
        "total_trainable_params": sum(p.numel() for p in trainable_params),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }

    if is_main:
        atomic_write_json(config, run_dir / "config.json")
        print(
            f"[E37:{run_name}/s{args.seed}] Ready in {time.monotonic()-t0:.1f}s | "
            f"world={world_size}x {config['device_name']} | 60K samples={config['train_samples']} | "
            f"global_splits={config['global_batch_splits']} | steps={start_step}->{total_steps} | "
            f"S1={args.stage1_end} S2={args.stage2_end} | enc_params={config['encoder_params']:,}",
            flush=True,
        )

    if start_step == 0 and is_main and val_packs is not None:
        init_val = evaluate_e37_validation(raw_model, val_packs, device, use_fixed_anchor=use_fixed_anchor)
        history.append({"step": 0, "stage": "init", "train": None, "val": init_val})
        print(
            f"[E37:{run_name} step     0/{total_steps}] INIT "
            f"erank={init_val['pooled_erank_op']:.1f} aniso={init_val['pooled_aniso_op']:.4f} "
            f"ds_id={init_val['dataset_identity_probe_4way_pct']:.1f}% xds_knn1={init_val['pooled_xds_knn1_pct']:.1f}%",
            flush=True,
        )
    if world_size > 1:
        dist.barrier()

    eval_steps = {100, args.stage1_end, args.stage2_end, total_steps}
    for st in range(args.eval_every, total_steps + 1, args.eval_every):
        eval_steps.add(st)
    # Also calibrate anchor grad norm at 250-step granularity during Stage 2
    calib_steps = set(eval_steps)
    for st in range(args.stage1_end + 250, min(args.stage2_end, total_steps) + 1, 250):
        calib_steps.add(st)

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )

    acc: Dict[str, float] = {
        "lam": 0.0,
        "lam_tcn": 0.0,
        "lam_nce": 0.0,
        "lam_fut": 0.0,
        "reu": 0.0,
        "reu_soft": 0.0,
        "reu_null": 0.0,
        "reu_gain": 0.0,
        "reu_r2": 0.0,
        "anc": 0.0,
        "reg": 0.0,
        "met": 0.0,
        "met_acc": 0.0,
        "met_pos": 0.0,
        "met_neg": 0.0,
        "met_asym": 0.0,
        "tot": 0.0,
    }
    acc_n = 0
    wt0 = time.monotonic()
    t_train_start = time.monotonic()

    # Overlap CPU batch gathering with GPU compute via 1-thread prefetcher
    def _fetch_cpu_batch() -> Dict[str, torch.Tensor]:
        return bank.sample_batch(per_rank_splits, rngs, torch.device("cpu"))

    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    next_batch_fut = prefetch_pool.submit(_fetch_cpu_batch)

    stop_step = int(args.stop_after_step) if args.stop_after_step is not None else total_steps
    for step in range(start_step + 1, stop_step + 1):
        ddp_model.train()
        raw_model.state_encoder_ema.eval()
        raw_model.local_encoder_ema.eval()
        raw_model.anchor_encoder.eval()

        sched = get_e37_schedule(
            step,
            mode=args.mode,
            stage1_end=args.stage1_end,
            stage2_end=args.stage2_end,
            lambda_anchor=lambda_anchor_calib,
            lambda_reg=args.lambda_reg,
            lambda_metric=lambda_metric_calib,
            metric_warmup_steps=args.metric_warmup_steps,
        )

        cpu_batch = next_batch_fut.result()
        if step < stop_step:
            next_batch_fut = prefetch_pool.submit(_fetch_cpu_batch)
        batch = {k: v.to(device, non_blocking=True) for k, v in cpu_batch.items()}
        clip_curr = batch["clip_curr"].float()
        pad_curr = batch["pad_curr"]
        clip_fut = batch["clip_fut"].float()
        pad_fut = batch["pad_fut"]
        clip_neg = batch["clip_neg"].float()
        pad_neg = batch["pad_neg"]
        ep_local = batch["ep_ids"]
        ds_local = batch["ds_ids"]

        optimizer.zero_grad(set_to_none=True)

        out = ddp_model(
            clip_curr=clip_curr,
            pad_curr=pad_curr,
            clip_fut=clip_fut,
            pad_fut=pad_fut,
            clip_neg=clip_neg,
            pad_neg=pad_neg,
            ep_local=ep_local,
            ds_local=ds_local,
            w_lam=sched.w_lam,
            w_reuse=sched.w_reuse,
            reuse_active=sched.reuse_active,
            reuse_self_weight=sched.reuse_self_weight,
            w_anchor=sched.w_anchor,
            w_reg=sched.w_reg,
            w_metric=sched.w_metric,
            metric_active=sched.metric_active,
            use_fixed_anchor=use_fixed_anchor,
            metric_subpool=args.metric_subpool,
            metric_pos_q=args.metric_pos_q,
            metric_neg_q=args.metric_neg_q,
            metric_margin=args.metric_margin,
            metric_beta=args.metric_beta,
        )
        total_loss = out["total_loss"]
        b_curr = out["b_curr"]
        raw_lam = out["raw_lam"]
        weighted_lam = out["weighted_lam"]
        raw_reu = out["raw_reu"]
        weighted_reu = out["weighted_reu"]
        raw_anc = out["raw_anc"]
        weighted_anc = out["weighted_anc"]
        raw_reg = out["raw_reg"]
        weighted_reg = out["weighted_reg"]
        raw_met = out["raw_met"]
        weighted_met = out["weighted_met"]
        lam_stats = out["lam_stats"]
        reu_stats = out["reu_stats"]
        met_stats = out["met_stats"]

        # Gradient audit & gradient-norm calibration of lambda_A (on rank 0, synced to all ranks!)
        if step in calib_steps:
            g_diag = measure_e37_gradient_audit(
                raw_model,
                b_curr,
                lam_term=weighted_lam,
                reuse_term=weighted_reu,
                anchor_term=weighted_anc,
                raw_anchor_loss=raw_anc,
                reg_term=weighted_reg,
                metric_term=weighted_met,
            )
            # Calibrate lambda_A so lambda_A * ||g_anchor_raw|| ≈ anchor_grad_ratio * ||g_reuse||
            if use_fixed_anchor and sched.reuse_active and sched.w_anchor > 0.0:
                gn_reu = g_diag["encoder_grad_norms"]["reuse"]
                gn_anc_raw = g_diag["encoder_grad_norms"]["anchor_raw"]
                if gn_reu > 1e-6 and gn_anc_raw > 1e-6:
                    target_la = float(args.anchor_grad_ratio) * gn_reu / gn_anc_raw
                    target_la = float(np.clip(target_la, 0.01, 2.0))
                    new_la = 0.5 * lambda_anchor_calib + 0.5 * target_la
                else:
                    new_la = lambda_anchor_calib
                la_t = torch.tensor([new_la], device=device, dtype=torch.float32)
                if world_size > 1:
                    dist.broadcast(la_t, src=0)
                lambda_anchor_calib = float(la_t.item())

            # Gently calibrate lambda_metric so Behavioral Metric Learning stays harmonious
            # (~metric_grad_ratio * ||g_reuse||) and NEVER drowns out Reuse!
            if sched.metric_active and sched.w_metric > 0.0:
                gn_reu = g_diag["encoder_grad_norms"]["reuse"]
                gn_met_w = g_diag["encoder_grad_norms"]["metric"]
                if gn_reu > 1e-6 and gn_met_w > 1e-6:
                    gn_met_raw = gn_met_w / max(sched.w_metric, 1e-6)
                    target_lm = float(args.metric_grad_ratio) * gn_reu / gn_met_raw
                    target_lm = float(np.clip(target_lm, 0.005, 0.50))
                    new_lm = 0.5 * lambda_metric_calib + 0.5 * target_lm
                else:
                    new_lm = lambda_metric_calib
                lm_t = torch.tensor([new_lm], device=device, dtype=torch.float32)
                if world_size > 1:
                    dist.broadcast(lm_t, src=0)
                lambda_metric_calib = float(lm_t.item())

            if step in eval_steps and is_main:
                g_entry = {
                    "step": step,
                    "stage": sched.stage,
                    "weights": {
                        "w_lam": round(sched.w_lam, 4),
                        "w_reuse": round(sched.w_reuse, 4),
                        "w_anchor": round(sched.w_anchor, 4),
                        "lambda_anchor_calib": round(lambda_anchor_calib, 4),
                        "w_reg": round(sched.w_reg, 4),
                        "w_metric": round(sched.w_metric, 4),
                    },
                    "grad_audit": g_diag,
                }
                grad_history.append(g_entry)
                ps = g_diag["proj_share_pct"]
                cs = g_diag["pairwise_cosines"]
                gn = g_diag["encoder_grad_norms"]
                print(
                    f"  [GradAudit {sched.stage} step {step:5d}] "
                    f"w(lam/reu/anc/met)={sched.w_lam:.2f}/{sched.w_reuse:.2f}/{sched.w_anchor:.3f}/{sched.w_metric:.2f} | "
                    f"||g||(lam/reu/anc/met)={gn['lam']:.3f}/{gn['reuse']:.3f}/{gn['anchor']:.3f}/{gn['metric']:.3f} | "
                    f"proj%={ps['lam']:.1f}/{ps['reuse']:.1f}/{ps['anchor']:.1f}/{ps['metric']:.1f} | "
                    f"cos(reu,lam)={cs['reuse_vs_lam']:+.3f} cos(reu,met)={cs['reuse_vs_metric']:+.3f} cos(reu,anc)={cs['reuse_vs_anchor']:+.3f}",
                    flush=True,
                )
                atomic_write_json(
                    {"run_name": run_name, "mode": args.mode, "seed": int(args.seed), "audits": grad_history},
                    run_dir / "grad_audit.json",
                )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(trainable_params)
        raw_model.update_internal_ema(decay=0.996)

        acc["lam"] += float(raw_lam.item())
        acc["lam_tcn"] += float(lam_stats["lam_state_tcn"].item())
        acc["lam_nce"] += float(lam_stats["lam_end_nce"].item())
        acc["lam_fut"] += float(lam_stats["lam_future"].item())
        acc["reu"] += float(raw_reu.item())
        acc["reu_soft"] += float(reu_stats["reuse_soft"].item())
        acc["reu_null"] += float(reu_stats["reuse_null"].item())
        acc["reu_gain"] += float(reu_stats["reuse_gain_over_null"].item())
        acc["reu_r2"] += float(reu_stats["reuse_soft_r2"].item())
        acc["anc"] += float(raw_anc.item())
        acc["reg"] += float(raw_reg.item())
        acc["met"] += float(raw_met.item())
        acc["met_acc"] += float(met_stats["metric_rank_acc"].item())
        acc["met_pos"] += float(met_stats["metric_pos_frac"].item())
        acc["met_neg"] += float(met_stats["metric_neg_frac"].item())
        acc["met_asym"] += float(met_stats["metric_asym_masked_frac"].item())
        acc["tot"] += float(total_loss.item())
        acc_n += 1

        # Exact Stage 1 -> Stage 2 handoff: freeze EMA LocalBehaviorEncoder as Fixed LAM Anchor E0!
        if step == args.stage1_end:
            ema.store(trainable_params)
            ema.copy_to(trainable_params)
            e0_state = {k: v.detach().clone() for k, v in raw_model.local_encoder.state_dict().items()}
            ema.restore(trainable_params)
            anchor_sha = raw_model.freeze_anchor_from_encoder(e0_state)
            rms_dz0 = calibrate_delta_z0_rms(raw_model, bank, device, rank, world_size, seed=args.seed + 37000)
            if world_size > 1:
                dist.barrier()
            if is_main:
                print(
                    f"  [E37 Stage 1 DONE step {step}] Froze Fixed LAM Anchor E0 (sha={anchor_sha}) | "
                    f"calibrated delta_z0_rms={rms_dz0:.4f}",
                    flush=True,
                )

        # Periodic validation & checkpointing
        if step in eval_steps:
            # Verify Fixed Anchor E0 has ZERO drift!
            if anchor_sha is not None:
                cur_sha = module_sha256(raw_model.anchor_encoder)
                assert cur_sha == anchor_sha, f"FIXED ANCHOR E0 MUTATED! {cur_sha} != {anchor_sha}"

            if world_size > 1:
                dist.barrier()
            if is_main and val_packs is not None:
                dt = time.monotonic() - wt0
                ema.store(trainable_params)
                ema.copy_to(trainable_params)
                val_m = evaluate_e37_validation(
                    raw_model, val_packs, device, use_fixed_anchor=use_fixed_anchor
                )

                if (step > args.stage1_end or total_steps <= args.stage1_end) and (
                    val_m["mean_reuse_soft_loss"] < best_val_loss or best_step == 0
                ):
                    best_val_loss = val_m["mean_reuse_soft_loss"]
                    best_step = step
                    _save_ema_snapshot(raw_model, config, step, sched.stage, val_m, run_dir / "best.pt")

                if step == args.stage1_end:
                    _save_ema_snapshot(raw_model, config, step, sched.stage, val_m, run_dir / f"stage1_{args.stage1_end}_ema.pt")
                if step == total_steps:
                    _save_ema_snapshot(raw_model, config, step, sched.stage, val_m, run_dir / "last_ema.pt")

                ema.restore(trainable_params)

                extra_state = {
                    "anchor_e0_sha256": anchor_sha,
                    "lambda_anchor_calib": float(lambda_anchor_calib),
                    "delta_z0_rms": float(raw_model.delta_z0_rms.item()),
                }
                if step == args.stage1_end:
                    _save_full_checkpoint(
                        raw_model, ema, optimizer, lr_scheduler, rngs, config, step, sched.stage, val_m,
                        extra_state, run_dir / f"stage1_{args.stage1_end}.pt",
                    )
                if step == args.stage2_end:
                    _save_full_checkpoint(
                        raw_model, ema, optimizer, lr_scheduler, rngs, config, step, sched.stage, val_m,
                        extra_state, run_dir / f"stage2_{args.stage2_end}.pt",
                    )
                if step == total_steps:
                    _save_full_checkpoint(
                        raw_model, ema, optimizer, lr_scheduler, rngs, config, step, sched.stage, val_m,
                        extra_state, run_dir / "last_full.pt",
                    )

                rec = {
                    "step": step,
                    "stage": sched.stage,
                    "weights": {
                        "w_lam": round(sched.w_lam, 4),
                        "w_reuse": round(sched.w_reuse, 4),
                        "w_anchor": round(sched.w_anchor, 4),
                        "lambda_anchor_calib": round(lambda_anchor_calib, 4),
                        "w_reg": round(sched.w_reg, 4),
                        "w_metric": round(sched.w_metric, 4),
                    },
                    "elapsed_sec": round(time.monotonic() - t_train_start, 1),
                    "train": {
                        "lam_loss": round(acc["lam"] / max(acc_n, 1), 5),
                        "lam_tcn": round(acc["lam_tcn"] / max(acc_n, 1), 5),
                        "lam_nce": round(acc["lam_nce"] / max(acc_n, 1), 5),
                        "lam_future": round(acc["lam_fut"] / max(acc_n, 1), 5),
                        "reuse_loss": round(acc["reu"] / max(acc_n, 1), 5),
                        "reuse_soft": round(acc["reu_soft"] / max(acc_n, 1), 5),
                        "reuse_null": round(acc["reu_null"] / max(acc_n, 1), 5),
                        "reuse_gain_over_null": round(acc["reu_gain"] / max(acc_n, 1), 5),
                        "reuse_soft_r2": round(acc["reu_r2"] / max(acc_n, 1), 4),
                        "anchor_loss": round(acc["anc"] / max(acc_n, 1), 5),
                        "reg_loss": round(acc["reg"] / max(acc_n, 1), 5),
                        "metric_loss": round(acc["met"] / max(acc_n, 1), 5),
                        "metric_rank_acc": round(acc["met_acc"] / max(acc_n, 1), 4),
                        "metric_pos_frac": round(acc["met_pos"] / max(acc_n, 1), 4),
                        "metric_neg_frac": round(acc["met_neg"] / max(acc_n, 1), 4),
                        "metric_asym_masked_frac": round(acc["met_asym"] / max(acc_n, 1), 4),
                        "total_loss": round(acc["tot"] / max(acc_n, 1), 5),
                        "lr": float(lr_scheduler.get_last_lr()[0]),
                        "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
                    },
                    "sampling_rank0": bank.sampling_summary(),
                    "val": val_m,
                }
                history.append(rec)
                atomic_write_json(
                    {
                        "config": config,
                        "anchor_e0_sha256": anchor_sha,
                        "best_step": best_step,
                        "best_mean_reuse_soft_loss": best_val_loss,
                        "total_elapsed_sec": round(time.monotonic() - t_train_start, 1),
                        "history": history,
                        "grad_audit_history": grad_history,
                    },
                    run_dir / "metrics.json",
                )
                print(
                    f"[E37:{run_name} {step:5d}/{total_steps} {sched.stage}] "
                    f"lam={rec['train']['lam_loss']:.3f} reu={rec['train']['reuse_soft']:.3f}(+{rec['train']['reuse_gain_over_null']:.3f}) "
                    f"anc={rec['train']['anchor_loss']:.3f} met={rec['train']['metric_loss']:.3f}(acc={rec['train']['metric_rank_acc']:.3f}) | "
                    f"valR2={val_m['mean_reuse_soft_r2']:.3f} eRank={val_m['pooled_erank_op']:.1f} "
                    f"aniso={val_m['pooled_aniso_op']:.4f} dsID={val_m['dataset_identity_probe_4way_pct']:.1f}% "
                    f"xDS={100*val_m['cross_dataset_donor_frac']:.1f}% | {rec['train']['steps_per_sec']:.2f}it/s",
                    flush=True,
                )
                wt0 = time.monotonic()
            for k in acc:
                acc[k] = 0.0
            acc_n = 0
            if world_size > 1:
                dist.barrier()

    prefetch_pool.shutdown(wait=False)
    if is_main:
        print(
            f"[E37:{run_name}/s{args.seed} DONE] -> {run_dir / 'last_ema.pt'} in {time.monotonic()-t_train_start:.1f}s",
            flush=True,
        )
    if world_size > 1:
        dist.destroy_process_group()
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", type=str, default="full", choices=("full", "lam_only", "lam_reuse", "no_anchor"))
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--resume-from", type=Path, default=None)
    p.add_argument("--stage1-end", type=int, default=STAGE1_END)
    p.add_argument("--stage2-end", type=int, default=STAGE2_END)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--stop-after-step", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--val-clips-per-ds", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-5)
    p.add_argument("--lr-warmup-proportion", type=float, default=0.05)
    p.add_argument("--clip-grad-norm", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--lambda-anchor-init", type=float, default=0.25)
    p.add_argument("--anchor-grad-ratio", type=float, default=0.25)
    p.add_argument("--lambda-reg", type=float, default=0.05)
    p.add_argument("--lambda-metric", type=float, default=0.08)
    p.add_argument("--metric-grad-ratio", type=float, default=0.50)
    p.add_argument("--metric-warmup-steps", type=int, default=1000)
    p.add_argument("--metric-subpool", type=int, default=96)
    p.add_argument("--metric-pos-q", type=float, default=0.80)
    p.add_argument("--metric-neg-q", type=float, default=0.35)
    p.add_argument("--metric-margin", type=float, default=0.25)
    p.add_argument("--metric-beta", type=float, default=6.0)
    p.add_argument("--warm-page-cache", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_e37_pretraining(parse_args())
