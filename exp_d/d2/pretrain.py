#!/usr/bin/env python3
"""D2 Dual-GPU DDP Pretrainer: Stage-1 LAM Bootstrap + DINO-32 Base / E38-B / E38-B+E41.

Shares ONE 53.7 GB FP16 `D2P4x4DataPool` in shared CPU RAM across 2x RTX A6000 DDP workers
(`mp.spawn`), with background pinned-memory prefetching and exact global Batch=256 (`128/GPU`).

Execution modes:
  1. `--stage stage1`:
       Trains shared Stage-1 LAM Bootstrap (`0 -> 4,000` steps, random episode sampling),
       freezes DINO Fixed Anchor `E0` from EMA encoder (SHA-256 verified), calibrates
       `target_y_rms` on `y_t = E_0(V_{t+16}) - 0.5 E_0(S(V_{t+16}))`, and saves `stage1_4000.pt`.
  2. `--variant dino32_base | dino32_e38b | dino32_e38b_e41`:
       Branches cleanly from `stage1_4000.pt` (zero optimizer/EMA reset, exact same `E0`),
       runs `4,000 -> 16,000` steps with exact E37/E38-B 3-stage schedule (Metric Loss OFF),
       runs held-out validation + offline health gate, and exports frozen `(32, 768)` FP16
       chunk caches for all S5 + Val + Test episodes of Combination and Goal Chain.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e37.pretrain import get_e37_schedule

from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex

from exp_d.d2 import (
    ANCHOR_GRAD_RATIO_TARGET,
    CHUNK_FRAMES_S4,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    FULL_PRETRAIN_STEPS,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
    NUM_SPATIAL_TOKENS,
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
    VARIANT_SPECS,
    ensure_dirs,
    stage1_dir,
    variant_pretrain_dir,
)
from exp_d.d2.data import D2P4x4DataPool
from exp_d.d2.model import (
    D2BehaviorModel,
    D2SpatialBehaviorEncoder,
    make_static_twin_p4x4,
    module_sha256,
)


def _compute_token_geom(Z: torch.Tensor) -> Dict[str, float]:
    """Compute effective rank (covariance), anisotropy, and channel std on `(N, 32, C)`."""
    zf = Z.detach().float()
    N, S, C = zf.shape
    flat_tok = zf.reshape(N * S, C)
    std_mean = float(flat_tok.std(dim=0, unbiased=True).mean().item())
    std_min = float(flat_tok.std(dim=0, unbiased=True).min().item())

    # Mean-pooled across 32 tokens for clip-level anisotropy & clip-level eRank, plus per-token eRank
    zc = flat_tok - flat_tok.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(float(N * S - 1), 1.0)
    ev = torch.linalg.eigvalsh(cov.double()).clamp_min(0.0)
    p = (ev / ev.sum().clamp_min(1e-12)).clamp_min(1e-12)
    erank_tok = float(torch.exp(-(p * torch.log(p)).sum()).item())

    # Clip-level flattened `(N, S*C)` cosine anisotropy & SVD eRank
    clip_vec = zf.reshape(N, S * C)
    zn = F.normalize(clip_vec, dim=-1, eps=1e-6)
    aniso = float((zn.mean(dim=0).square().sum().item() * N - 1.0) / max(N - 1, 1))
    cc = clip_vec - clip_vec.mean(dim=0, keepdim=True)
    svals = torch.linalg.svdvals(cc.double())
    ev_c = (svals * svals).clamp_min(0.0)
    pc = (ev_c / ev_c.sum().clamp_min(1e-12)).clamp_min(1e-12)
    erank_clip = float(torch.exp(-(pc * torch.log(pc)).sum()).item())

    return {
        "std_mean": round(std_mean, 4),
        "std_min": round(std_min, 4),
        "erank_tok": round(erank_tok, 2),
        "erank_clip": round(erank_clip, 2),
        "aniso": round(aniso, 4),
    }


@torch.inference_mode()
def calibrate_target_y_rms(
    raw_model: D2BehaviorModel,
    pool: D2P4x4DataPool,
    device: torch.device,
    seed: int = 38000,
) -> float:
    """Calibrate fixed scalar RMS of DINO Future Dynamic Target `y_t = E_0(V_{t+16}) - 0.5 E_0(S(V_{t+16}))`."""
    rng = np.random.default_rng(seed)
    enc = raw_model.anchor_encoder
    enc.eval()
    sq_sum = 0.0
    n_el = 0.0
    for _ in range(8):
        batch = pool.gather_rank_batch("random", rng, rank=0, world_size=1)
        cf = batch["clip_fut"].to(device, non_blocking=True).float()
        sf = make_static_twin_p4x4(cf, None)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            zf = raw_model.extract_z_op(enc(cf)).float()
            csf = raw_model.extract_z_op(enc(sf)).float()
        y_raw = zf - raw_model.static_alpha * csf
        sq_sum += float(y_raw.double().square().sum().item())
        n_el += float(y_raw.numel())
    rms = max(math.sqrt(sq_sum / max(n_el, 1.0)), 1e-3)
    raw_model.target_y_rms.fill_(rms)
    return rms


@torch.inference_mode()
def evaluate_d2_validation(
    raw_model: D2BehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """Read-only held-out validation on Chain val (512) + Combo val (512)."""
    raw_model.eval()
    per_bm: Dict[str, Any] = {}
    all_zop: List[torch.Tensor] = []
    all_zctx: List[torch.Tensor] = []

    has_anchor = bool(raw_model.anchor_frozen_ready.item())
    for bm, pack in val_packs.items():
        cc = pack["clip_curr"].to(device).float()
        cf = pack["clip_fut"].to(device).float()
        ep = pack["ep_ids"].to(device)
        tid = pack["task_ids"].to(device)
        N = cc.shape[0]

        zctx_l, zop_l, ctx_l, tgt_l = [], [], [], []
        for s in range(0, N, 128):
            e = min(s + 128, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_t = raw_model.encode_local_behavior(cc[s:e])
            zctx_l.append(raw_model.extract_z_ctx(b_t).float())
            zop_l.append(raw_model.extract_z_op(b_t).float())
            if has_anchor:
                anc_b = raw_model.encode_e38b_anchor_signals(cc[s:e], None, cf[s:e], None)
                ctx_l.append(anc_b["ctx_reuse"])
                tgt_l.append(anc_b["tgt_reuse"])

        Z_ctx = torch.cat(zctx_l, dim=0)
        Z_op = torch.cat(zop_l, dim=0)
        g_ctx = _compute_token_geom(Z_ctx)
        g_op = _compute_token_geom(Z_op)

        bm_stat: Dict[str, Any] = {
            "z_op": g_op,
            "z_ctx": g_ctx,
        }
        if has_anchor:
            CTX = torch.cat(ctx_l, dim=0)
            TGT = torch.cat(tgt_l, dim=0)
            W, _, _, _, top1_idx = raw_model.reuse_module.compute_relation_weights(Z_op, Z_op, ep, ep)
            z_soft = torch.einsum("bn,nsd->bsd", W, Z_op)
            z_t1 = Z_op[top1_idx]
            pred_soft = raw_model.reuse_module.forward_pred(CTX, z_soft)
            pred_t1 = raw_model.reuse_module.forward_pred(CTX, z_t1)
            pred_null = raw_model.reuse_module.forward_pred(CTX, torch.zeros_like(Z_op))
            pred_self = raw_model.reuse_module.forward_pred(CTX, Z_op)

            var_t = (TGT - TGT.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            soft_r2 = float(1.0 - (pred_soft - TGT).square().mean().item() / var_t.item())
            t1_r2 = float(1.0 - (pred_t1 - TGT).square().mean().item() / var_t.item())
            null_r2 = float(1.0 - (pred_null - TGT).square().mean().item() / var_t.item())
            self_r2 = float(1.0 - (pred_self - TGT).square().mean().item() / var_t.item())
            l_soft = float(raw_model.reuse_module.per_sample_pred_loss(pred_soft, TGT).mean().item())
            l_null = float(raw_model.reuse_module.per_sample_pred_loss(pred_null, TGT).mean().item())
            st_mat = (tid[:, None] == tid[None, :]).float()
            same_task_w = float((W * st_mat).sum(dim=-1).mean().item())
            bm_stat.update(
                {
                    "reuse_soft_r2": round(soft_r2, 4),
                    "reuse_top1_r2": round(t1_r2, 4),
                    "reuse_null_r2": round(null_r2, 4),
                    "reuse_self_r2": round(self_r2, 4),
                    "reuse_soft_loss": round(l_soft, 5),
                    "reuse_null_loss": round(l_null, 5),
                    "reuse_gain_over_null": round(l_null - l_soft, 5),
                    "val_same_task_w_frac": round(same_task_w, 4),
                }
            )
        per_bm[bm] = bm_stat
        all_zop.append(Z_op)
        all_zctx.append(Z_ctx)

    g_op_pool = _compute_token_geom(torch.cat(all_zop, dim=0))
    g_ctx_pool = _compute_token_geom(torch.cat(all_zctx, dim=0))
    out: Dict[str, Any] = {
        "per_benchmark": per_bm,
        "pooled_z_op": g_op_pool,
        "pooled_z_ctx": g_ctx_pool,
    }
    if has_anchor:
        bms = list(val_packs.keys())
        out["mean_reuse_soft_r2"] = round(float(np.mean([per_bm[b]["reuse_soft_r2"] for b in bms])), 4)
        out["mean_reuse_null_r2"] = round(float(np.mean([per_bm[b]["reuse_null_r2"] for b in bms])), 4)
        out["mean_reuse_gain_over_null"] = round(
            float(np.mean([per_bm[b]["reuse_gain_over_null"] for b in bms])), 5
        )
    return out


def _calibrate_anchor_grad_ratio(
    raw_model: D2BehaviorModel,
    batch_gpu: Dict[str, torch.Tensor],
    sched: Any,
    *,
    target_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
    min_lambda: float = 0.05,
    max_lambda: float = 4.0,
) -> Tuple[float, Dict[str, float]]:
    """Measure `||grad_enc(w_reuse * L_reuse)|| / ||grad_enc(raw_anchor)||` on rank 0 to keep Anchor ~0.25x."""
    raw_model.train()
    raw_model.state_encoder_ema.eval()
    raw_model.local_encoder_ema.eval()
    raw_model.anchor_encoder.eval()
    enc_params = [p for p in raw_model.local_encoder.parameters() if p.requires_grad]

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


@torch.inference_mode()
def export_frozen_chunk_cache(
    encoder: D2SpatialBehaviorEncoder,
    out_path: Path,
    device: torch.device,
    *,
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
) -> Dict[str, Any]:
    """Export frozen `(M, 32, 768)` FP16 chunk latents for all S5 + Val + Test episodes (Combo & Chain)."""
    t0 = time.monotonic()
    encoder.eval().to(device)

    needed_recs: Dict[int, Dict[str, Any]] = {}
    bm_counts: Dict[str, int] = {}
    for bm in ("combination", "chain"):
        bm_meta = load_benchmark_metadata_and_actions(bm)
        ep_base = int(bm_meta["ep_id_base"])
        idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, s4_cache_dir=s4_cache_dir, benchmark=bm)
        # S5 train + Val + ALL Test episodes
        s5_val_gids = {ep_base + int(e) for e in bm_meta["s5_local_eps"]} | {
            ep_base + int(e) for e in bm_meta["val_local_eps"]
        }
        test_gids = {gid for gid, r in idx.records_by_gid.items() if r["split"] == "test"}
        all_bm_gids = s5_val_gids | test_gids
        bm_counts[bm] = len(all_bm_gids)
        for gid in all_bm_gids:
            needed_recs[gid] = idx.records_by_gid[gid]

    ordered = sorted(
        needed_recs.keys(),
        key=lambda g: (needed_recs[g]["patches_file"], int(needed_recs[g]["offset"])),
    )
    total_chunks = sum(
        (int(needed_recs[g]["length"]) + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4 for g in ordered
    )
    chunk_latents = torch.empty((total_chunks, NUM_SPATIAL_TOKENS, DINO_DIM), dtype=torch.float16)
    ep_chunk_spans: Dict[int, Tuple[int, int]] = {}

    by_shard: Dict[str, List[int]] = defaultdict(list)
    for g in ordered:
        by_shard[needed_recs[g]["patches_file"]].append(g)

    cur = 0
    for pf in sorted(by_shard.keys()):
        mm = np.load(p4x4_cache_dir / pf, mmap_mode="r")
        for gid in by_shard[pf]:
            rec = needed_recs[gid]
            off, ln = int(rec["offset"]), int(rec["length"])
            arr = np.array(mm[off : off + ln], dtype=np.float16, copy=True)
            p_m = encoder.encode_s4_episode_to_chunks(torch.from_numpy(arr), batch_chunks=128, use_bf16=True)
            m = int(p_m.shape[0])
            chunk_latents[cur : cur + m] = p_m.half().cpu()
            ep_chunk_spans[gid] = (cur, m)
            cur += m
        del mm
    assert cur == total_chunks

    payload = {
        "chunk_latents": chunk_latents,
        "ep_chunk_spans": ep_chunk_spans,
        "num_tokens": NUM_SPATIAL_TOKENS,
        "embed_dim": DINO_DIM,
        "bm_counts": bm_counts,
    }
    atomic_torch_save(payload, out_path)
    dt = time.monotonic() - t0
    gb = chunk_latents.nbytes / 1e9
    print(
        f"[D2Export] Saved {out_path.name} ({total_chunks:,} chunks, {gb:.2f} GB FP16, "
        f"eps={bm_counts}) in {dt:.1f}s",
        flush=True,
    )
    return {"total_chunks": total_chunks, "size_gb": round(gb, 3), "bm_counts": bm_counts, "sec": round(dt, 1)}


def _save_encoder_ema(
    raw_model: D2BehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload = {
        "step": int(step),
        "encoder_state_dict": {k: v.detach().cpu() for k, v in raw_model.local_encoder.state_dict().items()},
        "anchor_state_dict": {k: v.detach().cpu() for k, v in raw_model.anchor_encoder.state_dict().items()},
        "model_state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "config": config,
        "val_metrics": val_m,
    }
    atomic_torch_save(payload, out_path)


def _save_full_ckpt(
    raw_model: D2BehaviorModel,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    extra_state: Dict[str, Any],
    out_path: Path,
) -> None:
    payload = {
        "step": int(step),
        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "local_encoder": {k: v.detach().cpu() for k, v in raw_model.local_encoder.state_dict().items()},
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "extra_state": extra_state,
        "config": config,
        "val_metrics": val_m,
    }
    atomic_torch_save(payload, out_path)


def _ddp_worker(
    rank: int,
    world_size: int,
    init_file: str,
    pool: D2P4x4DataPool,
    args: argparse.Namespace,
    cuda_device_idx: Optional[int] = None,
) -> None:
    is_ddp = world_size > 1
    is_main = rank == 0
    if is_ddp:
        torch.cuda.set_device(rank)
        dist.init_process_group(
            backend="nccl",
            init_method=f"file://{init_file}",
            world_size=world_size,
            rank=rank,
        )
        device = torch.device(f"cuda:{rank}")
    else:
        dev_i = int(cuda_device_idx) if cuda_device_idx is not None else 0
        if torch.cuda.is_available():
            torch.cuda.set_device(dev_i)
            device = torch.device(f"cuda:{dev_i}")
        else:
            device = torch.device("cpu")

    try:
        is_stage1 = args.stage == "stage1"
        if is_stage1:
            run_name = "stage1_shared"
            sampling = "random"
            reuse_enabled = False
            top_k_donors = 16
            run_dir = Path(args.output_dir) if args.output_dir else stage1_dir(args.seed)
            stop_step = int(args.stage1_steps)
        else:
            spec = VARIANT_SPECS[args.variant]
            run_name = str(args.variant)
            sampling = str(spec["sampling"])
            reuse_enabled = bool(spec["reuse_active"])
            top_k_donors = int(spec["top_k_donors"])
            run_dir = Path(args.output_dir) if args.output_dir else variant_pretrain_dir(args.variant, args.seed)
            stop_step = int(args.total_steps)

        if is_main:
            run_dir.mkdir(parents=True, exist_ok=True)
        if is_ddp:
            dist.barrier()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        t_start = time.monotonic()
        raw_model = D2BehaviorModel(
            init_seed=args.seed,
            num_st_layers=ENC_NUM_ST_LAYERS,
            state_dim=STATE_DIM,
            top_k_donors=top_k_donors,
            top1_reuse_weight=0.40,
            init_temp=0.07,
            static_alpha=STATIC_ALPHA,
            dropout=ENC_DROPOUT,
        ).to(device)

        trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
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

        start_step = 0
        lambda_anchor_calib = float(LAMBDA_ANCHOR_INIT)
        anchor_sha = ""
        if not is_stage1:
            resume_path = Path(args.stage1_ckpt) if args.stage1_ckpt else (stage1_dir(args.seed) / "stage1_4000.pt")
            assert resume_path.is_file(), f"Missing Stage-1 checkpoint: {resume_path}"
            pl = torch.load(resume_path, map_location="cpu", weights_only=False)
            raw_model.load_state_dict(pl["model"], strict=True)
            ema.load_state_dict(pl["ema"])
            ema.to(device)
            optimizer.load_state_dict(pl["optimizer"])
            lr_scheduler.load_state_dict(pl["lr_scheduler"])
            start_step = int(pl["step"])
            for p in raw_model.anchor_encoder.parameters():
                p.requires_grad_(False)
            raw_model.anchor_encoder.eval()
            assert bool(raw_model.anchor_frozen_ready.item()), "Stage-1 ckpt missing frozen Anchor E0!"
            anchor_sha = module_sha256(raw_model.anchor_encoder)
            lambda_anchor_calib = float(pl.get("extra_state", {}).get("lambda_anchor_calib", LAMBDA_ANCHOR_INIT))

        # Keep identical global data stream per step across all ranks (different per-variant seed only if requested)
        seed_everything(args.seed + 2000 + rank)
        data_rng = np.random.default_rng(args.seed + (10000 if is_stage1 else 20000))

        enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
        tot_train_n = sum(p.numel() for p in trainable_params)

        # Wrap with DDP (find_unused_parameters=True because reuse/anchor heads are inactive in Stage 1 / Base)
        model_mod: nn.Module = (
            DDP(raw_model, device_ids=[rank], output_device=rank, find_unused_parameters=True)
            if is_ddp
            else raw_model
        )

        config: Dict[str, Any] = {
            "experiment": "d2_dino_spatial_behavior_encoder",
            "run_name": run_name,
            "stage": str(args.stage),
            "variant": None if is_stage1 else str(args.variant),
            "sampling": sampling,
            "reuse_active": reuse_enabled,
            "top_k_donors": top_k_donors,
            "global_router_only": True,
            "hard_task_mask": False,
            "metric_loss_enabled": False,
            "dynamic_input_enabled": False,
            "dynamic_target_enabled": True,
            "static_alpha": float(STATIC_ALPHA),
            "uses_clip_e0": False,
            "seed": int(args.seed),
            "start_step": start_step,
            "stop_step": stop_step,
            "total_steps": total_steps,
            "stage1_end": int(args.stage1_steps),
            "stage2_end": int(STAGE2_END),
            "batch_size_global": int(PRETRAIN_BATCH_SIZE),
            "world_size": int(world_size),
            "encoder_params": int(enc_params_n),
            "total_trainable_params": int(tot_train_n),
            "num_spatial_tokens": int(NUM_SPATIAL_TOKENS),
            "embed_dim": int(DINO_DIM),
            "anchor_e0_sha256": anchor_sha,
            "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "ema_decay": float(args.ema_decay),
            "device_name": f"{world_size}x {torch.cuda.get_device_name(device)}" if device.type == "cuda" else "cpu",
        }
        if is_main:
            atomic_write_json(config, run_dir / "config.json")
            print(
                f"[D2:{run_name}/s{args.seed}] enc={enc_params_n/1e6:.2f}M tot={tot_train_n/1e6:.2f}M | "
                f"sampling={sampling} reuse={reuse_enabled} K={top_k_donors} | "
                f"steps {start_step}->{stop_step}/{total_steps} | E0={anchor_sha or 'pending'} | "
                f"y_rms={config['target_y_rms']:.4f} | {config['device_name']}",
                flush=True,
            )

        is_gpu_pool = pool.storage_device.type == "cuda"

        def _prefetch_batch() -> Dict[str, torch.Tensor]:
            b = pool.gather_rank_batch(sampling, data_rng, rank=rank, world_size=world_size)
            if device.type == "cuda" and (not is_gpu_pool):
                return {k: v.pin_memory() for k, v in b.items()}
            return b

        prefetch_ex = None if is_gpu_pool else ThreadPoolExecutor(max_workers=1)
        next_fut = None if is_gpu_pool else prefetch_ex.submit(_prefetch_batch)

        eval_steps = {stop_step}
        for st in range(args.eval_every, stop_step + 1, args.eval_every):
            if st > start_step:
                eval_steps.add(st)
        calib_steps = {start_step + 250, start_step + 1000, STAGE2_END} if (not is_stage1 and reuse_enabled) else set()

        history: List[Dict[str, Any]] = []
        grad_history: List[Dict[str, Any]] = []
        acc_keys = ("tot", "lam", "reu", "reu_soft", "reu_null", "reu_gain", "reu_r2", "st_w", "anc", "reg")
        acc = {k: 0.0 for k in acc_keys}
        acc_n = 0
        t_win = time.monotonic()

        try:
            for step in range(start_step + 1, stop_step + 1):
                if is_gpu_pool:
                    batch_cpu = _prefetch_batch()
                else:
                    batch_cpu = next_fut.result()
                    if step < stop_step:
                        next_fut = prefetch_ex.submit(_prefetch_batch)

                batch_gpu = {
                    "clip_curr": batch_cpu["clip_curr"].to(device, non_blocking=True).float(),
                    "clip_fut": batch_cpu["clip_fut"].to(device, non_blocking=True).float(),
                    "clip_neg": batch_cpu["clip_neg"].to(device, non_blocking=True).float(),
                    "ep_ids": batch_cpu["ep_ids"].to(device, non_blocking=True),
                    "task_ids_diag": batch_cpu["task_ids_diag"].to(device, non_blocking=True),
                }

                sched = get_e37_schedule(
                    step,
                    mode="lam_reuse" if reuse_enabled else "lam_only",
                    stage1_end=int(args.stage1_steps),
                    stage2_end=STAGE2_END,
                    lambda_anchor=lambda_anchor_calib,
                    lambda_reg=LAMBDA_REG,
                    lambda_metric=0.0,
                )

                # Dynamic Anchor gradient ratio calibration (rank 0 -> broadcast)
                if step in calib_steps and sched.reuse_active:
                    if is_main:
                        lam_new, ginfo = _calibrate_anchor_grad_ratio(raw_model, batch_gpu, sched)
                        ginfo["step"] = step
                        grad_history.append(ginfo)
                        print(
                            f"[D2:{run_name}] GradCalib @step={step}: reuse_g={ginfo['grad_norm_reuse']:.4f} "
                            f"anc_g={ginfo['grad_norm_anchor_raw']:.4f} -> lambda_anchor={lam_new:.4f}",
                            flush=True,
                        )
                    else:
                        lam_new = lambda_anchor_calib
                    if is_ddp:
                        t_lam = torch.tensor([lam_new], device=device, dtype=torch.float32)
                        dist.broadcast(t_lam, src=0)
                        lam_new = float(t_lam.item())
                    lambda_anchor_calib = lam_new
                    sched = get_e37_schedule(
                        step,
                        mode="lam_reuse",
                        stage1_end=int(args.stage1_steps),
                        stage2_end=STAGE2_END,
                        lambda_anchor=lambda_anchor_calib,
                        lambda_reg=LAMBDA_REG,
                        lambda_metric=0.0,
                    )

                model_mod.train()
                raw_model.state_encoder_ema.eval()
                raw_model.local_encoder_ema.eval()
                raw_model.anchor_encoder.eval()

                optimizer.zero_grad(set_to_none=True)
                out = model_mod(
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
                )
                loss = out["total_loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                optimizer.step()
                lr_scheduler.step()
                ema.step(trainable_params)
                raw_model.update_internal_ema(decay=0.996)

                acc["tot"] += float(loss.detach().item())
                acc["lam"] += float(out["raw_lam"].detach().item())
                acc["reu"] += float(out["raw_reu"].detach().item())
                acc["reu_soft"] += float(out["reu_stats"]["reuse_soft"].item())
                acc["reu_null"] += float(out["reu_stats"]["reuse_null"].item())
                acc["reu_gain"] += float(out["reu_stats"]["reuse_gain_over_null"].item())
                acc["reu_r2"] += float(out["reu_stats"]["reuse_soft_r2"].item())
                acc["st_w"] += float(out["reu_stats"]["same_task_w_frac"].item())
                acc["anc"] += float(out["raw_anc"].detach().item())
                acc["reg"] += float(out["raw_reg"].detach().item())
                acc_n += 1

                if is_main and (step % args.log_every == 0) and (step not in eval_steps):
                    dt = max(time.monotonic() - t_win, 1e-6)
                    ips = acc_n / dt
                    if reuse_enabled:
                        print(
                            f"[D2:{run_name}] step={step}/{stop_step} ({ips:.2f} it/s) "
                            f"tot={acc['tot']/acc_n:.4f} lam={acc['lam']/acc_n:.4f} "
                            f"reu={acc['reu']/acc_n:.4f} gain={acc['reu_gain']/acc_n:+.4f} "
                            f"r2={acc['reu_r2']/acc_n:.3f} sT_w={acc['st_w']/acc_n:.3f} "
                            f"anc={acc['anc']/acc_n:.4f} lr={lr_scheduler.get_last_lr()[0]:.2e} "
                            f"({time.monotonic()-t_start:.0f}s)",
                            flush=True,
                        )
                    else:
                        print(
                            f"[D2:{run_name}] step={step}/{stop_step} ({ips:.2f} it/s) "
                            f"tot={acc['tot']/acc_n:.4f} lam={acc['lam']/acc_n:.4f} "
                            f"lr={lr_scheduler.get_last_lr()[0]:.2e} ({time.monotonic()-t_start:.0f}s)",
                            flush=True,
                        )

                if step in eval_steps:
                    if is_ddp:
                        dist.barrier()
                    if is_main:
                        train_sec = time.monotonic() - t_win
                        ips = acc_n / max(train_sec, 1e-6)
                        backup = [p.detach().clone() for p in trainable_params]
                        ema.copy_to(trainable_params)

                        # At exact Stage-1 completion: freeze DINO Fixed Anchor E0 from EMA & calibrate target_y_rms!
                        if is_stage1 and step == stop_step:
                            ema_enc_sd = {
                                k: v.detach().clone() for k, v in raw_model.local_encoder.state_dict().items()
                            }
                            anchor_sha = raw_model.freeze_anchor_from_encoder(ema_enc_sd)
                            y_rms = calibrate_target_y_rms(raw_model, pool, device, seed=38000)
                            config["anchor_e0_sha256"] = anchor_sha
                            config["target_y_rms"] = round(y_rms, 6)
                            atomic_write_json(config, run_dir / "config.json")
                            print(
                                f"[D2:stage1] Froze DINO Fixed Anchor E0 sha={anchor_sha} | "
                                f"calibrated target_y_rms={y_rms:.5f}",
                                flush=True,
                            )

                        val_m = evaluate_d2_validation(raw_model, pool.val_packs, device)
                        peak_gb = (
                            torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                            if device.type == "cuda"
                            else 0.0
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
                        extra_s = ""
                        if "mean_reuse_gain_over_null" in val_m:
                            extra_s = (
                                f" | val_r2={val_m['mean_reuse_soft_r2']:.3f} "
                                f"(null={val_m['mean_reuse_null_r2']:.3f}, gain={val_m['mean_reuse_gain_over_null']:+.4f})"
                            )
                        print(
                            f"[D2 Val:{run_name}] step={step}/{stop_step} ({ips:.2f} it/s) "
                            f"z_op(eRank_tok={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) "
                            f"z_ctx(eRank_tok={gctx['erank_tok']}, std={gctx['std_mean']}){extra_s} "
                            f"VRAM={peak_gb:.1f}GiB",
                            flush=True,
                        )

                        # Save EMA encoder snapshot
                        if step == stop_step:
                            _save_encoder_ema(raw_model, config, step, val_m, run_dir / "encoder_ema.pt")

                        # Restore online weights before saving full resumable checkpoint (keeping frozen E0 & target_y_rms!)
                        for p, b in zip(trainable_params, backup):
                            p.data.copy_(b)

                        if is_stage1 and step == stop_step:
                            _save_full_ckpt(
                                raw_model,
                                ema,
                                optimizer,
                                lr_scheduler,
                                config,
                                step,
                                val_m,
                                {"lambda_anchor_calib": lambda_anchor_calib},
                                run_dir / f"stage1_{step}.pt",
                            )
                        elif not is_stage1:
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

                        # Verify Anchor E0 zero drift on Reuse arms!
                        if not is_stage1:
                            cur_sha = module_sha256(raw_model.anchor_encoder)
                            assert cur_sha == anchor_sha, f"Anchor E0 drifted! {cur_sha} != {anchor_sha}"

                        atomic_write_json(
                            {
                                "config": config,
                                "peak_vram_gib": round(peak_gb, 2),
                                "elapsed_sec": round(time.monotonic() - t_start, 1),
                                "grad_calib_history": grad_history,
                                "history": history,
                            },
                            run_dir / "metrics.json",
                        )

                    if is_ddp:
                        dist.barrier()
                    acc = {k: 0.0 for k in acc_keys}
                    acc_n = 0
                    t_win = time.monotonic()

            # Export frozen (32, 768) chunk cache for downstream 40M policy on variant completion!
            if (not is_stage1) and is_main and (not args.skip_export):
                enc_pl = torch.load(run_dir / "encoder_ema.pt", map_location="cpu", weights_only=False)
                enc_eval = D2SpatialBehaviorEncoder(
                    embed_dim=DINO_DIM,
                    num_st_layers=ENC_NUM_ST_LAYERS,
                    dropout=0.0,
                )
                enc_eval.load_state_dict(enc_pl["encoder_state_dict"], strict=True)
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
            if is_ddp:
                dist.barrier()
        finally:
            if prefetch_ex is not None:
                prefetch_ex.shutdown(wait=False)
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


def _parallel_variant_worker(
    proc_idx: int,
    variants: List[str],
    pool: D2P4x4DataPool,
    base_args: argparse.Namespace,
) -> None:
    import copy as _copy
    a = _copy.copy(base_args)
    a.stage = "variant"
    a.variant = str(variants[proc_idx])
    a.output_dir = None
    _ddp_worker(0, 1, "", pool, a, cuda_device_idx=proc_idx)


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=str, default="variant", choices=("stage1", "variant", "parallel_variants"))
    p.add_argument("--variant", type=str, default=None, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--parallel-variants", nargs="+", default=None, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--stage1-steps", type=int, default=STAGE1_END)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--stage1-ckpt", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--p4x4-cache-dir", type=Path, default=DINOV2_P4X4_CACHE_DIR)
    p.add_argument("--s4-cache-dir", type=Path, default=DINOV2_S4_CACHE_DIR)
    p.add_argument("--lr", type=float, default=PRETRAIN_LR)
    p.add_argument("--weight-decay", type=float, default=PRETRAIN_WEIGHT_DECAY)
    p.add_argument("--grad-clip", type=float, default=PRETRAIN_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=PRETRAIN_EMA_DECAY)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--skip-export", action="store_true")
    p.add_argument("--gpu-resident", action="store_true")
    p.add_argument("--nproc", type=int, default=None)
    args = p.parse_args()

    if args.stage == "variant":
        assert args.variant is not None, "--variant is required when --stage=variant"
    if args.stage == "parallel_variants":
        assert args.parallel_variants and len(args.parallel_variants) >= 1, (
            "--parallel-variants is required when --stage=parallel_variants"
        )
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        assert n_gpus >= len(args.parallel_variants), (
            f"Need {len(args.parallel_variants)} GPUs for parallel_variants, got {n_gpus}"
        )
        pool = D2P4x4DataPool(
            p4x4_cache_dir=args.p4x4_cache_dir,
            s4_cache_dir=args.s4_cache_dir,
            share_memory=True,
            storage_device="cpu",
        )
        mp.spawn(
            _parallel_variant_worker,
            args=(list(args.parallel_variants), pool, args),
            nprocs=len(args.parallel_variants),
            join=True,
        )
        return

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    world_size = int(args.nproc) if args.nproc is not None else max(1, n_gpus)
    if world_size > 1:
        assert n_gpus >= world_size, f"Requested world_size={world_size} > visible GPUs={n_gpus}"
        assert not args.gpu_resident, "--gpu-resident is for single-GPU (85GB+ VRAM)"

    pool = D2P4x4DataPool(
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        share_memory=(world_size > 1),
        storage_device=("cuda:0" if args.gpu_resident else "cpu"),
    )

    if world_size > 1:
        init_file = f"/tmp/d2_ddp_{os.getpid()}_{int(time.time())}.init"
        if os.path.exists(init_file):
            os.unlink(init_file)
        try:
            mp.spawn(
                _ddp_worker,
                args=(world_size, init_file, pool, args),
                nprocs=world_size,
                join=True,
            )
        finally:
            if os.path.exists(init_file):
                try:
                    os.unlink(init_file)
                except OSError:
                    pass
    else:
        _ddp_worker(0, 1, "", pool, args)


if __name__ == "__main__":
    main()
