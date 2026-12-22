#!/usr/bin/env python3
"""D8.1 Pretrainer: Long-Range Context-Assisted Cross-Demo Pairing on Fixed-16 D3-CellReuse.

Trains two controlled fixed-16 (`W=0`) arms branching identically from D2 Stage-1 Bootstrap
(`stage1_4000.pt`, frozen Anchor `E0 sha=7da3f4dfc0de06bb`, `target_y_rms=0.725291`) for
`4,000 -> 16,000` steps (`12K` steps, `B=256 = 176 Chain + 80 Combo`, exact D3 random sampling,
exact D3 seed/RNG stream, exact D3 Anchor GradCalib `{4250, 5000, 8500}`):

  - `d81_context` (Arm A): Strictly-causal D4.2 context (`<=48f`) + gradient-free frozen-DINO
                           temporal-change rigid 3-bin compatibility + local-first Top-M->Top-16 re-ranking.
  - `d81_aligned` (Arm B): Arm A + parameter-free Symmetric-P0 monotonic DTW temporal alignment.

Strict invariants:
  - Fixed 16-frame input (`4 s4-frames`, stride=4, `W=0`), `D2SpatialBehaviorEncoder` (`42,573,312` params).
  - Exact `D3-CellReuse` hyperparameters: `K_act=8`, `bg_floor=0.05`, `Router K=16`, zero extra params/losses.
  - Strictly causal context ending at `t_end = min(k_curr + 3, L - 1)`; fallback to D3 when unreliable/short.
  - Export completely discards context matching; exported `encoder_ema.pt` & `chunk_cache_32x768.pt`
    are 100% architecturally & interface-wise identical to `D3-CellReuse`.
  - PyTorch 2.8 cuDNN FlashAttention (`SDPBackend.CUDNN_ATTENTION`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e37.pretrain import get_e37_schedule

from exp_d.d2.model import module_sha256
from exp_d.d2.pretrain import _compute_token_geom
from exp_d.d3.model import compute_self_supervised_saliency, load_frozen_d3_encoder
from exp_d.d3.pretrain import (
    _load_d2_stage1_into_d3,
    _save_d3_encoder_ema,
    _save_full_ckpt,
    export_frozen_chunk_cache,
)

from exp_d.d8_1 import (
    ANCHOR_GRAD_RATIO_TARGET,
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    CHUNK_FRAMES_S4,
    D2_STAGE1_CKPT,
    DEFAULT_CAUSAL_CTX_CACHE,
    DEFAULT_SEED,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    FULL_PRETRAIN_STEPS,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
    OP_DIM,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_LR,
    PRETRAIN_WARMUP_PROPORTION,
    PRETRAIN_WEIGHT_DECAY,
    STAGE1_END,
    STAGE2_END,
    STATE_DIM,
    STATIC_ALPHA,
    TOP_K_ACTIVE_CELLS,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d8_1.context_matching import compute_context_compat_matrix
from exp_d.d8_1.data import D81ContextDataPool
from exp_d.d8_1.model import D81BehaviorModel


def _sdpa_ctx(device: torch.device):
    if device.type == "cuda":
        return sdpa_kernel(
            [
                SDPBackend.CUDNN_ATTENTION,
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.MATH,
            ]
        )
    return torch.no_grad() if False else _NullCtx()


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


@torch.inference_mode()
def evaluate_d81_validation(
    raw_model: D81BehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
    *,
    context_mode: str,
    feat_mode: str,
    dtw_start_slack: int,
) -> Dict[str, Any]:
    """Evaluate BOTH pure-local Router (exact D3 eval, context discarded) AND context-assisted val Reuse."""
    raw_model.eval()
    per_bm: Dict[str, Any] = {}
    all_zop: List[torch.Tensor] = []
    all_zctx: List[torch.Tensor] = []

    for bm, pack in val_packs.items():
        cc = pack["clip_curr"].to(device).float()
        cf = pack["clip_fut"].to(device).float()
        ep = pack["ep_ids"].to(device)
        tid = pack["task_ids"].to(device)
        N = cc.shape[0]

        zctx_l, zop_l, ctx_l, tgt_l = [], [], [], []
        for s in range(0, N, 128):
            e = min(s + 128, N)
            with _sdpa_ctx(device):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    b_t = raw_model.encode_local_behavior(cc[s:e])
            zctx_l.append(raw_model.extract_z_ctx(b_t).float())
            zop_l.append(raw_model.extract_z_op(b_t).float())
            anc_b = raw_model.encode_e38b_anchor_signals(cc[s:e], None, cf[s:e], None)
            ctx_l.append(anc_b["ctx_reuse"])
            tgt_l.append(anc_b["tgt_reuse"])

        Z_ctx = torch.cat(zctx_l, dim=0)
        Z_op = torch.cat(zop_l, dim=0)
        CTX = torch.cat(ctx_l, dim=0)
        TGT = torch.cat(tgt_l, dim=0)

        gate, top_idx, _, _ = compute_self_supervised_saliency(
            TGT, top_k=raw_model.top_k_active_cells, bg_floor=raw_model.bg_floor
        )
        K_act = top_idx.shape[1]
        zr = (Z_op * gate.unsqueeze(-1)).gather(
            1, top_idx[..., None].expand(N, K_act, OP_DIM)
        ).reshape(N * K_act, OP_DIM)
        ctx_c = CTX.gather(1, top_idx[..., None].expand(N, K_act, OP_DIM)).reshape(N * K_act, OP_DIM)
        tgt_c = TGT.gather(1, top_idx[..., None].expand(N, K_act, OP_DIM)).reshape(N * K_act, OP_DIM)
        cell_id = top_idx.reshape(N * K_act)
        ep_c = ep[:, None].expand(N, K_act).reshape(N * K_act)
        tid_c = tid[:, None].expand(N, K_act).reshape(N * K_act)
        clip_c = torch.arange(N, device=device, dtype=torch.long).repeat_interleave(K_act)

        var_t = (tgt_c - tgt_c.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
        pred_null = raw_model.reuse_module.forward_pred(ctx_c, torch.zeros_like(zr), cell_id)
        pred_self = raw_model.reuse_module.forward_pred(ctx_c, zr, cell_id)
        perm = torch.randperm(N * K_act, device=device)
        pred_shuf = raw_model.reuse_module.forward_pred(ctx_c, zr[perm], cell_id)

        null_r2 = float(1.0 - (pred_null - tgt_c).square().mean().item() / var_t.item())
        self_r2 = float(1.0 - (pred_self - tgt_c).square().mean().item() / var_t.item())
        shuf_r2 = float(1.0 - (pred_shuf - tgt_c).square().mean().item() / var_t.item())
        l_null = float(raw_model.reuse_module.per_cell_pred_loss(pred_null, tgt_c).mean().item())

        # 1. Pure-Local Router evaluation (context discarded — exact D3 eval!)
        W_loc, _, _, _, t1_loc = raw_model.reuse_module.compute_relation_weights(
            zr, zr, cell_id, cell_id, ep_c, ep_c, ctx_compat=None, ctx_rel=None
        )
        pred_soft_loc = raw_model.reuse_module.forward_pred(ctx_c, W_loc @ zr, cell_id)
        pred_t1_loc = raw_model.reuse_module.forward_pred(ctx_c, zr[t1_loc], cell_id)
        soft_r2 = float(1.0 - (pred_soft_loc - tgt_c).square().mean().item() / var_t.item())
        t1_r2 = float(1.0 - (pred_t1_loc - tgt_c).square().mean().item() / var_t.item())
        l_soft = float(raw_model.reuse_module.per_cell_pred_loss(pred_soft_loc, tgt_c).mean().item())
        st_mat = (tid_c[:, None] == tid_c[None, :]).float()
        same_task_w = float((W_loc * st_mat).sum(dim=-1).mean().item())
        cross_pos_t1 = float(((cell_id % 16) != (cell_id[t1_loc] % 16)).float().mean().item())
        same_cam_t1 = float(((cell_id // 16) == (cell_id[t1_loc] // 16)).float().mean().item())

        # 2. Context-Assisted Router evaluation (diagnostic on held-out val clips)
        ctx_compat, _ = compute_context_compat_matrix(
            pack["ctx_clips"].to(device),
            pack["ctx_lens"].to(device),
            mode=context_mode,
            feat_mode=feat_mode,
            dtw_start_slack=dtw_start_slack,
        )
        ctx_rel = pack["ctx_rel"].to(device)
        W_ctx, _, _, _, t1_ctx = raw_model.reuse_module.compute_relation_weights(
            zr,
            zr,
            cell_id,
            cell_id,
            ep_c,
            ep_c,
            ctx_compat=ctx_compat,
            ctx_rel=ctx_rel,
            clip_idx_query=clip_c,
            clip_idx_donor=clip_c,
        )
        rr_diag = raw_model.reuse_module._last_rerank_diag
        pred_soft_ctx = raw_model.reuse_module.forward_pred(ctx_c, W_ctx @ zr, cell_id)
        pred_t1_ctx = raw_model.reuse_module.forward_pred(ctx_c, zr[t1_ctx], cell_id)
        ctx_soft_r2 = float(1.0 - (pred_soft_ctx - tgt_c).square().mean().item() / var_t.item())
        ctx_t1_r2 = float(1.0 - (pred_t1_ctx - tgt_c).square().mean().item() / var_t.item())
        l_soft_ctx = float(raw_model.reuse_module.per_cell_pred_loss(pred_soft_ctx, tgt_c).mean().item())
        ctx_same_task_w = float((W_ctx * st_mat).sum(dim=-1).mean().item())

        per_bm[bm] = {
            "z_op": _compute_token_geom(Z_op),
            "z_ctx": _compute_token_geom(Z_ctx),
            "reuse_soft_r2": round(soft_r2, 4),
            "reuse_top1_r2": round(t1_r2, 4),
            "reuse_null_r2": round(null_r2, 4),
            "reuse_self_r2": round(self_r2, 4),
            "reuse_shuf_r2": round(shuf_r2, 4),
            "reuse_soft_loss": round(l_soft, 5),
            "reuse_null_loss": round(l_null, 5),
            "reuse_gain_over_null": round(l_null - l_soft, 5),
            "val_same_task_w_frac": round(same_task_w, 4),
            "cross_pos_top1_frac": round(cross_pos_t1, 4),
            "same_cam_top1_frac": round(same_cam_t1, 4),
            "ctx_reuse_soft_r2": round(ctx_soft_r2, 4),
            "ctx_reuse_top1_r2": round(ctx_t1_r2, 4),
            "ctx_reuse_gain_over_null": round(l_null - l_soft_ctx, 5),
            "ctx_val_same_task_w_frac": round(ctx_same_task_w, 4),
            "ctx_donor_change_top1": round(float(rr_diag["donor_change_top1_frac"].item()), 4),
            "ctx_donor_change_top16": round(float(rr_diag["donor_change_topk_frac"].item()), 4),
        }
        all_zop.append(Z_op)
        all_zctx.append(Z_ctx)

    bms = list(val_packs.keys())
    return {
        "per_benchmark": per_bm,
        "pooled_z_op": _compute_token_geom(torch.cat(all_zop, dim=0)),
        "pooled_z_ctx": _compute_token_geom(torch.cat(all_zctx, dim=0)),
        "mean_reuse_soft_r2": round(float(np.mean([per_bm[b]["reuse_soft_r2"] for b in bms])), 4),
        "mean_reuse_top1_r2": round(float(np.mean([per_bm[b]["reuse_top1_r2"] for b in bms])), 4),
        "mean_reuse_null_r2": round(float(np.mean([per_bm[b]["reuse_null_r2"] for b in bms])), 4),
        "mean_reuse_shuf_r2": round(float(np.mean([per_bm[b]["reuse_shuf_r2"] for b in bms])), 4),
        "mean_reuse_gain_over_null": round(
            float(np.mean([per_bm[b]["reuse_gain_over_null"] for b in bms])), 5
        ),
        "mean_ctx_reuse_soft_r2": round(float(np.mean([per_bm[b]["ctx_reuse_soft_r2"] for b in bms])), 4),
        "mean_ctx_reuse_gain_over_null": round(
            float(np.mean([per_bm[b]["ctx_reuse_gain_over_null"] for b in bms])), 5
        ),
    }


def _calibrate_anchor_grad_ratio(
    raw_model: D81BehaviorModel,
    batch_gpu: Dict[str, torch.Tensor],
    ctx_compat: torch.Tensor,
    sched: Any,
    device: torch.device,
    *,
    target_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
    min_lambda: float = 0.05,
    max_lambda: float = 4.0,
) -> Tuple[float, Dict[str, float]]:
    raw_model.train()
    raw_model.state_encoder_ema.eval()
    raw_model.local_encoder_ema.eval()
    raw_model.anchor_encoder.eval()
    enc_params = [p for p in raw_model.local_encoder.parameters() if p.requires_grad]

    with _sdpa_ctx(device):
        out = raw_model(
            clip_curr=batch_gpu["clip_curr"],
            pad_curr=None,
            clip_fut=batch_gpu["clip_fut"],
            pad_fut=None,
            clip_neg=batch_gpu["clip_neg"],
            pad_neg=None,
            ep_local=batch_gpu["ep_ids"],
            task_local_diag=batch_gpu["task_ids_diag"],
            w_lam=0.0,
            w_reuse=sched.w_reuse,
            reuse_active=True,
            reuse_self_weight=sched.reuse_self_weight,
            w_anchor=1.0,
            w_reg=0.0,
            use_ddp_gather=False,
            ctx_compat=ctx_compat,
            ctx_rel=batch_gpu["ctx_rel"],
        )
    g_reu = torch.autograd.grad(out["weighted_reu"], enc_params, retain_graph=True, allow_unused=True)
    g_anc = torch.autograd.grad(out["raw_anc"], enc_params, retain_graph=False, allow_unused=True)
    n_reu = math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in g_reu if g is not None))
    n_anc = math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in g_anc if g is not None))
    if n_anc > 1e-8 and n_reu > 1e-8:
        lam_new = float(np.clip(target_ratio * n_reu / n_anc, min_lambda, max_lambda))
    else:
        lam_new = LAMBDA_ANCHOR_INIT
    raw_model.zero_grad(set_to_none=True)
    return lam_new, {
        "grad_norm_reuse": round(n_reu, 5),
        "grad_norm_anchor_raw": round(n_anc, 5),
        "calibrated_lambda_anchor": round(lam_new, 5),
    }


def train_variant(args: argparse.Namespace) -> None:
    ensure_dirs()
    spec = dict(VARIANT_SPECS[args.variant])
    context_mode = str(spec["context_mode"])
    shortlist_m = int(args.shortlist_m if args.shortlist_m is not None else spec["shortlist_m"])
    rerank_beta = float(args.rerank_beta if args.rerank_beta is not None else spec["rerank_beta"])
    soft_beta = float(args.soft_beta if args.soft_beta is not None else spec["soft_beta"])
    sigma_floor = float(spec["sigma_floor"])
    feat_mode = str(args.feat_mode if args.feat_mode is not None else spec["feat_mode"])
    dtw_start_slack = int(
        args.dtw_start_slack if args.dtw_start_slack is not None else spec.get("dtw_start_slack", 1)
    )
    ctx_span_mode = str(args.ctx_span_mode)
    min_ctx_s4 = int(spec["min_ctx_s4"])
    min_bnd_conf = float(spec["min_bnd_conf"])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    storage_dev = "cuda:0" if (args.gpu_resident and device.type == "cuda") else "cpu"
    pool = D81ContextDataPool(
        causal_ctx_cache=args.causal_cache,
        ctx_span_mode=ctx_span_mode,
        min_ctx_s4=min_ctx_s4,
        min_bnd_conf=min_bnd_conf,
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        share_memory=False,
        storage_device=storage_dev,
    )

    run_dir = variant_pretrain_dir(args.variant, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    raw_model = D81BehaviorModel(
        top_k_active_cells=TOP_K_ACTIVE_CELLS,
        bg_floor=BG_SALIENCY_FLOOR,
        init_seed=args.seed,
        num_st_layers=ENC_NUM_ST_LAYERS,
        state_dim=STATE_DIM,
        top_k_donors=CELL_TOP_K_DONORS,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        static_alpha=STATIC_ALPHA,
        dropout=ENC_DROPOUT,
        shortlist_m=shortlist_m,
        rerank_beta=rerank_beta,
        soft_beta=soft_beta,
        sigma_floor=sigma_floor,
    ).to(device)

    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    tot_train_n = sum(p.numel() for p in trainable_params)
    assert enc_params_n == 42_573_312, f"Encoder param mismatch vs D3: {enc_params_n}"
    assert tot_train_n == 53_933_377, f"Total trainable param mismatch vs D3: {tot_train_n}"

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(PRETRAIN_WARMUP_PROPORTION * total_steps))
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

    resume_ckpt = run_dir / "latest_full.pt"
    prior_metrics: Dict[str, Any] = {}
    if args.resume and resume_ckpt.is_file():
        pl = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(pl["model"], strict=True)
        for p in raw_model.anchor_encoder.parameters():
            p.requires_grad_(False)
        raw_model.anchor_encoder.eval()
        assert bool(raw_model.anchor_frozen_ready.item()), "Resume ckpt missing frozen Anchor E0!"
        anchor_sha = module_sha256(raw_model.anchor_encoder)
        optimizer.load_state_dict(pl["optimizer"])
        for st in optimizer.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    st[k] = v.to(device=device)
        lr_scheduler.load_state_dict(pl["lr_scheduler"])
        for idx, sh in enumerate(pl["ema"]["shadow_params"]):
            ema.shadow_params[idx].copy_(sh.to(device=device, dtype=trainable_params[idx].dtype))
        ema.decay = float(pl["ema"].get("decay", ema.decay))
        ema.optimization_step = int(pl["ema"].get("optimization_step", int(pl["step"])))
        start_step = int(pl["step"])
        lambda_anchor_calib = float(pl.get("extra_state", {}).get("lambda_anchor_calib", LAMBDA_ANCHOR_INIT))
        if (run_dir / "metrics.json").is_file():
            prior_metrics = json.loads((run_dir / "metrics.json").read_text())
        print(
            f"[D8.1Resume] Resumed {args.variant} from {resume_ckpt.name} @step={start_step} | "
            f"lambda_anchor={lambda_anchor_calib:.4f} | E0={anchor_sha}",
            flush=True,
        )
    else:
        start_step, lambda_anchor_calib, anchor_sha = _load_d2_stage1_into_d3(
            raw_model, trainable_params, ema, optimizer, lr_scheduler, Path(args.stage1_ckpt), device
        )

    stop_step = min(int(args.stop_step), total_steps)
    # Exact D3 seed & RNG stream (`seed + 2000`, `seed + 20000`) when starting at step 4000
    if start_step == STAGE1_END:
        seed_everything(args.seed + 2000)
        data_rng = np.random.default_rng(args.seed + 20000)
    else:
        seed_everything(args.seed + 2000 + start_step)
        data_rng = np.random.default_rng(args.seed + 20000 + start_step)

    config: Dict[str, Any] = {
        "experiment": "d8_1_context_assisted_fixed16_reuse",
        "variant": str(args.variant),
        "label": spec["label"],
        "arm": spec["arm"],
        "context_mode": context_mode,
        "feat_mode": feat_mode,
        "ctx_span_mode": ctx_span_mode,
        "shortlist_m": shortlist_m,
        "rerank_beta": rerank_beta,
        "soft_beta": soft_beta,
        "sigma_floor": sigma_floor,
        "dtw_start_slack": dtw_start_slack,
        "min_ctx_s4": min_ctx_s4,
        "min_bnd_conf": min_bnd_conf,
        "causal_cache_path": str(args.causal_cache),
        "active_cell_reuse": True,
        "struct_code": False,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
        "top_k_donors": CELL_TOP_K_DONORS,
        "chunk_frames_s4": CHUNK_FRAMES_S4,
        "history_chunks_W": 0,
        "sampling": "random",
        "global_router_only": True,
        "hard_task_mask": False,
        "metric_loss_enabled": False,
        "extra_pred_branch": False,
        "extra_aux_loss": False,
        "strictly_causal_context": True,
        "seed": int(args.seed),
        "start_step": start_step,
        "stop_step": stop_step,
        "total_steps": total_steps,
        "stage1_end": int(STAGE1_END),
        "stage2_end": int(STAGE2_END),
        "batch_size_global": int(PRETRAIN_BATCH_SIZE),
        "encoder_params": int(enc_params_n),
        "total_trainable_params": int(tot_train_n),
        "anchor_e0_sha256": anchor_sha,
        "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "ema_decay": float(args.ema_decay),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[D8.1:{args.variant}/s{args.seed}] enc={enc_params_n/1e6:.2f}M tot={tot_train_n/1e6:.2f}M (+0 vs D3) | "
        f"mode={context_mode} feat={feat_mode} span={ctx_span_mode} M={shortlist_m} beta={rerank_beta} "
        f"soft_b={soft_beta} slack={dtw_start_slack} | K_act={TOP_K_ACTIVE_CELLS} bg={BG_SALIENCY_FLOOR} "
        f"K={CELL_TOP_K_DONORS} | steps {start_step}->{stop_step}/{total_steps} | E0={anchor_sha} | "
        f"{config['device_name']}",
        flush=True,
    )

    is_gpu_pool = pool.storage_device.type == "cuda"

    def _prefetch_batch() -> Dict[str, torch.Tensor]:
        b = pool.gather_batch_with_context(data_rng)
        if device.type == "cuda" and (not is_gpu_pool):
            return {k: v.pin_memory() for k, v in b.items()}
        return b

    prefetch_ex = None if is_gpu_pool else ThreadPoolExecutor(max_workers=1)
    next_fut = None if is_gpu_pool else prefetch_ex.submit(_prefetch_batch)

    eval_steps = {stop_step}
    for st in range(args.eval_every, stop_step + 1, args.eval_every):
        if st > start_step:
            eval_steps.add(st)
    # Exact D3 anchor calibration schedule: {4250, 5000, 8500}
    calib_steps = {STAGE1_END + 250, STAGE1_END + 1000, STAGE2_END + 500}

    acc_keys = (
        "tot",
        "lam",
        "reu",
        "reu_soft",
        "reu_null",
        "reu_gain",
        "reu_r2",
        "st_w",
        "chg_t1",
        "chg_t16",
        "act_ctx",
        "anc",
        "reg",
    )
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    history: List[Dict[str, Any]] = list(prior_metrics.get("history", []))
    grad_history: List[Dict[str, float]] = list(prior_metrics.get("grad_calib_history", []))
    elapsed_offset = float(prior_metrics.get("elapsed_sec", 0.0))
    t_start = time.monotonic() - elapsed_offset
    t_win = time.monotonic()

    try:
        for step in range(start_step + 1, stop_step + 1):
            sched = get_e37_schedule(
                step,
                mode="lam_reuse",
                stage1_end=STAGE1_END,
                stage2_end=STAGE2_END,
                lambda_anchor=lambda_anchor_calib,
                lambda_reg=LAMBDA_REG,
                lambda_metric=0.0,
            )

            if is_gpu_pool:
                batch_gpu = {
                    k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                    for k, v in pool.gather_batch_with_context(data_rng).items()
                }
            else:
                batch_cpu = next_fut.result()
                if step < stop_step:
                    next_fut = prefetch_ex.submit(_prefetch_batch)
                batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}

            # Gradient-free causal context compatibility matrix (strictly no-grad!)
            ctx_compat, _ = compute_context_compat_matrix(
                batch_gpu["ctx_clips"],
                batch_gpu["ctx_lens"],
                mode=context_mode,
                feat_mode=feat_mode,
                dtw_start_slack=dtw_start_slack,
            )

            if step in calib_steps and sched.reuse_active:
                lam_new, ginfo = _calibrate_anchor_grad_ratio(raw_model, batch_gpu, ctx_compat, sched, device)
                ginfo["step"] = step
                grad_history.append(ginfo)
                print(
                    f"[D8.1:{args.variant}] GradCalib @step={step}: reuse_g={ginfo['grad_norm_reuse']:.4f} "
                    f"anc_g={ginfo['grad_norm_anchor_raw']:.4f} -> lambda_anchor={lam_new:.4f}",
                    flush=True,
                )
                lambda_anchor_calib = lam_new
                sched = get_e37_schedule(
                    step,
                    mode="lam_reuse",
                    stage1_end=STAGE1_END,
                    stage2_end=STAGE2_END,
                    lambda_anchor=lambda_anchor_calib,
                    lambda_reg=LAMBDA_REG,
                    lambda_metric=0.0,
                )

            raw_model.train()
            raw_model.state_encoder_ema.eval()
            raw_model.local_encoder_ema.eval()
            raw_model.anchor_encoder.eval()

            optimizer.zero_grad(set_to_none=True)
            with _sdpa_ctx(device):
                out = raw_model(
                    clip_curr=batch_gpu["clip_curr"],
                    pad_curr=None,
                    clip_fut=batch_gpu["clip_fut"],
                    pad_fut=None,
                    clip_neg=batch_gpu["clip_neg"],
                    pad_neg=None,
                    ep_local=batch_gpu["ep_ids"],
                    task_local_diag=batch_gpu["task_ids_diag"],
                    w_lam=sched.w_lam,
                    w_reuse=sched.w_reuse,
                    reuse_active=sched.reuse_active,
                    reuse_self_weight=sched.reuse_self_weight,
                    w_anchor=sched.w_anchor,
                    w_reg=sched.w_reg,
                    use_ddp_gather=False,
                    ctx_compat=ctx_compat,
                    ctx_rel=batch_gpu["ctx_rel"],
                )
            loss = out["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()
            lr_scheduler.step()
            ema.step(trainable_params)
            raw_model.update_internal_ema(decay=0.996)

            rs = out["reu_stats"]
            acc["tot"] += float(loss.detach().item())
            acc["lam"] += float(out["raw_lam"].detach().item())
            acc["reu"] += float(out["raw_reu"].detach().item())
            acc["reu_soft"] += float(rs["reuse_soft"].item())
            acc["reu_null"] += float(rs["reuse_null"].item())
            acc["reu_gain"] += float(rs["reuse_gain_over_null"].item())
            acc["reu_r2"] += float(rs["reuse_soft_r2"].item())
            acc["st_w"] += float(rs["same_task_w_frac"].item())
            acc["chg_t1"] += float(rs["donor_change_top1_frac"].item())
            acc["chg_t16"] += float(rs["donor_change_topk_frac"].item())
            acc["act_ctx"] += float(rs["active_ctx_query_frac"].item())
            acc["anc"] += float(out["raw_anc"].detach().item())
            acc["reg"] += float(out["raw_reg"].detach().item())
            acc_n += 1

            if (step % args.log_every == 0) and (step not in eval_steps):
                dt = max(time.monotonic() - t_win, 1e-6)
                ips = acc_n / dt
                print(
                    f"[D8.1:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"tot={acc['tot']/acc_n:.4f} lam={acc['lam']/acc_n:.4f} "
                    f"reu={acc['reu']/acc_n:.4f} gain={acc['reu_gain']/acc_n:+.4f} "
                    f"r2={acc['reu_r2']/acc_n:.3f} sT_w={acc['st_w']/acc_n:.3f} "
                    f"chgT1={acc['chg_t1']/acc_n*100:.1f}% chg16={acc['chg_t16']/acc_n*100:.1f}% "
                    f"anc={acc['anc']/acc_n:.4f} lr={lr_scheduler.get_last_lr()[0]:.2e} "
                    f"({time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

            if step in eval_steps:
                train_sec = time.monotonic() - t_win
                ips = acc_n / max(train_sec, 1e-6)
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)

                val_m = evaluate_d81_validation(
                    raw_model,
                    pool.val_packs,
                    device,
                    context_mode=context_mode,
                    feat_mode=feat_mode,
                    dtw_start_slack=dtw_start_slack,
                )
                peak_gb = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                )
                rec_h = {
                    "step": step,
                    "stage": sched.stage,
                    "elapsed_sec": round(time.monotonic() - t_start, 1),
                    "it_per_sec": round(ips, 2),
                    "peak_vram_gib": round(peak_gb, 2),
                    "train_avg": {k: round(acc[k] / max(acc_n, 1), 5) for k in acc_keys},
                    "lambda_anchor_calib": round(lambda_anchor_calib, 5),
                    "val": val_m,
                }
                history.append(rec_h)

                gop = val_m["pooled_z_op"]
                gctx = val_m["pooled_z_ctx"]
                print(
                    f"[D8.1 Val:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"z_op(eRank={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) "
                    f"z_ctx(eRank={gctx['erank_tok']}, std={gctx['std_mean']}) | "
                    f"loc_r2={val_m['mean_reuse_soft_r2']:.3f} (ctx_r2={val_m['mean_ctx_reuse_soft_r2']:.3f}, "
                    f"null={val_m['mean_reuse_null_r2']:.3f}, shuf={val_m['mean_reuse_shuf_r2']:.3f}, "
                    f"gain={val_m['mean_reuse_gain_over_null']:+.4f}) VRAM={peak_gb:.1f}GiB",
                    flush=True,
                )

                if step == stop_step:
                    # Export strictly in D3 format (context matching completely discarded!)
                    _save_d3_encoder_ema(raw_model, config, step, val_m, run_dir / "encoder_ema.pt")

                for p, b in zip(trainable_params, backup):
                    p.data.copy_(b)

                _save_full_ckpt(
                    raw_model,
                    ema,
                    optimizer,
                    lr_scheduler,
                    config,
                    step,
                    val_m,
                    {"lambda_anchor_calib": lambda_anchor_calib},
                    run_dir / "latest_full.pt",
                )
                cur_sha = module_sha256(raw_model.anchor_encoder)
                assert cur_sha == anchor_sha, f"Anchor E0 drifted! {cur_sha} != {anchor_sha}"

                ips_vals = [h["it_per_sec"] for h in history if "it_per_sec" in h]
                mean_ips = round(float(np.mean(ips_vals)), 2) if ips_vals else round(ips, 2)
                atomic_write_json(
                    {
                        "config": config,
                        "peak_vram_gib": round(peak_gb, 2),
                        "elapsed_sec": round(time.monotonic() - t_start, 1),
                        "mean_it_per_sec": mean_ips,
                        "mean_step_ms": round(1000.0 / max(mean_ips, 1e-6), 2),
                        "grad_calib_history": grad_history,
                        "history": history,
                    },
                    run_dir / "metrics.json",
                )
                acc = {k: 0.0 for k in acc_keys}
                acc_n = 0
                t_win = time.monotonic()

        if not args.skip_export:
            # Verify exported encoder loads seamlessly via UNMODIFIED D3 loader & exports 1.25Hz fixed-16 chunks!
            enc_eval, _ = load_frozen_d3_encoder(run_dir / "encoder_ema.pt", device=device)
            exp_info = export_frozen_chunk_cache(
                enc_eval,
                run_dir / "chunk_cache_32x768.pt",
                device,
                p4x4_cache_dir=args.p4x4_cache_dir,
                s4_cache_dir=args.s4_cache_dir,
            )
            m_path = run_dir / "metrics.json"
            m_data = json.loads(m_path.read_text())
            m_data["export_info"] = exp_info
            atomic_write_json(m_data, m_path)
    finally:
        if prefetch_ex is not None:
            prefetch_ex.shutdown(wait=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="D8.1 Pretrainer (4K->16K from D2 Stage-1 Bootstrap)")
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--causal-cache", type=Path, default=DEFAULT_CAUSAL_CTX_CACHE)
    p.add_argument("--ctx-span-mode", type=str, default="clamp", choices=("clamp", "vsplit"))
    p.add_argument("--feat-mode", type=str, default=None)
    p.add_argument("--shortlist-m", type=int, default=None)
    p.add_argument("--rerank-beta", type=float, default=None)
    p.add_argument("--soft-beta", type=float, default=None)
    p.add_argument("--dtw-start-slack", type=int, default=None)
    p.add_argument("--stage1-ckpt", type=Path, default=D2_STAGE1_CKPT)
    p.add_argument("--p4x4-cache-dir", type=Path, default=DINOV2_P4X4_CACHE_DIR)
    p.add_argument("--s4-cache-dir", type=Path, default=DINOV2_S4_CACHE_DIR)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--stop-step", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--lr", type=float, default=PRETRAIN_LR)
    p.add_argument("--weight-decay", type=float, default=PRETRAIN_WEIGHT_DECAY)
    p.add_argument("--grad-clip", type=float, default=PRETRAIN_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=PRETRAIN_EMA_DECAY)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--gpu-resident", action="store_true")
    p.add_argument("--skip-export", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_variant(parse_args())
