#!/usr/bin/env python3
"""D11 Pretrainer: Strict Dual-Arm Context-Conditioned Compositional Reuse (`4K -> 16K`).

Branches from the exact shared D2 Stage-1 4K Bootstrap (`stage1_4000.pt`, frozen Anchor E0
`sha=7da3f4dfc0de06bb`, `target_y_rms=0.725292`) and trains `4,000 -> 16,000` steps with
64x4 time-dispersed quartile sampling (`44 Chain + 20 Combo = 64 eps x 4 chunks = 256`,
`seed=42`, pure visual self-supervision):
  - Arm A (`d11_indep`, D11-A Independent-Pool Reuse):
      Candidate pool = 1 cross-trajectory positive donor `j*` + 3 distribution-matched
      independent chunks from 3 other trajectories.
  - Arm B (`d11_group`, D11-B Trajectory-Group Reuse, Primary):
      Candidate pool = the EXACT same positive donor `j*` + its 3 cross-stage sibling chunks
      from the SAME donor trajectory.

Strict Dual-Arm Parity & Anti-Shortcut Guarantees:
  - Identical Encoder init, Reader/Predictor init, 64x4 batch stream, positive donor `j*`,
    candidate permutation, target `tgt_reuse`, loss weights, Anchor calibration (`{4250, 5000, 8500}`),
    schedule, and optimizer.
  - PyTorch 2.8 cuDNN FlashAttention (`SDPBackend.CUDNN_ATTENTION`).
  - Detached `q_only_probe` stepped by its own separate optimizer (ZERO gradient to Encoder/Reader/Pred).
  - Pretraining Reader & Predictor completely discarded on export (`+0` inference params, clean
    ungated `32x768` interface natively compatible with `load_frozen_d3_encoder` & `D2CompactPolicy`).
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

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e37.pretrain import get_e37_schedule

from exp_d.d2.model import D2BehaviorModel, module_sha256
from exp_d.d2.pretrain import _compute_token_geom
from exp_d.d3.model import load_frozen_d3_encoder
from exp_d.d3.pretrain import export_frozen_chunk_cache

from exp_d.d11 import (
    ANCHOR_GRAD_RATIO_TARGET,
    D2_STAGE1_CKPT,
    D11_READER_DIM,
    D11_READER_HEADS,
    DEFAULT_SEED,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    FULL_PRETRAIN_STEPS,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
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
from exp_d.d11.data import D11DataPool
from exp_d.d11.model import D11BehaviorModel


def _main_trainable_named_params(raw_model: D11BehaviorModel) -> List[Tuple[str, nn.Parameter]]:
    """All trainable parameters EXCEPT the detached diagnostic `q_only_probe`."""
    return [
        (n, p)
        for n, p in raw_model.named_parameters()
        if p.requires_grad and not n.startswith("reuse_module.q_only_probe.")
    ]


def _save_d11_encoder_ema(
    raw_model: D11BehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_metrics: Dict[str, Any],
    out_path: Path,
) -> None:
    """Export clean ungated D3/D2-compatible `encoder_ema.pt` (Reader discarded -> +0 inference params)."""
    export_cfg = dict(config)
    export_cfg["active_cell_reuse"] = False
    export_cfg["struct_code"] = False
    payload: Dict[str, Any] = {
        "encoder_state_dict": raw_model.local_encoder.state_dict(),
        "config": export_cfg,
        "step": int(step),
        "val_metrics": val_metrics,
        "target_y_rms": float(raw_model.target_y_rms.item()),
        "anchor_e0_sha256": module_sha256(raw_model.anchor_encoder),
    }
    atomic_torch_save(payload, out_path)


def _save_full_ckpt(
    raw_model: D11BehaviorModel,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    qonly_optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    config: Dict[str, Any],
    step: int,
    val_metrics: Dict[str, Any],
    extra_state: Dict[str, Any],
    out_path: Path,
) -> None:
    atomic_torch_save(
        {
            "model": raw_model.state_dict(),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "qonly_optimizer": qonly_optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "config": config,
            "step": int(step),
            "val_metrics": val_metrics,
            "extra_state": extra_state,
        },
        out_path,
    )


def _load_d2_stage1_into_d11(
    raw_model: D11BehaviorModel,
    named_trainable: List[Tuple[str, nn.Parameter]],
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    stage1_ckpt: Path,
    device: torch.device,
) -> Tuple[int, float, str]:
    """Load exact shared D2 Stage-1 4K Bootstrap into D11BehaviorModel (continuous EMA & AdamW)."""
    assert stage1_ckpt.is_file(), f"Missing D2 Stage-1 ckpt: {stage1_ckpt}"
    pl = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    src_sd = pl["model"]

    filtered_sd = {k: v for k, v in src_sd.items() if not k.startswith("reuse_module.")}
    incomp = raw_model.load_state_dict(filtered_sd, strict=False)
    for k in incomp.missing_keys:
        assert k.startswith("reuse_module."), f"Unexpected missing key loading Stage-1: {k}"
    assert not incomp.unexpected_keys, f"Unexpected keys loading Stage-1: {incomp.unexpected_keys}"

    for p in raw_model.anchor_encoder.parameters():
        p.requires_grad_(False)
    raw_model.anchor_encoder.eval()
    assert bool(raw_model.anchor_frozen_ready.item()), "Stage-1 ckpt missing frozen Anchor E0!"
    anchor_sha = module_sha256(raw_model.anchor_encoder)

    # Restore EMA shadow & AdamW moments for shared encoder / LAM / anchor_proj params
    tmp_d2 = D2BehaviorModel()
    d2_names = [n for n, p in tmp_d2.named_parameters() if p.requires_grad]
    del tmp_d2
    src_ema_shadow = pl["ema"]["shadow_params"]
    assert len(d2_names) == len(src_ema_shadow)
    d2_ema_by_name = {n: s for n, s in zip(d2_names, src_ema_shadow)}

    src_opt_state = pl["optimizer"]["state"]
    src_param_groups = pl["optimizer"]["param_groups"][0]["params"]
    d2_opt_by_name = {}
    for idx, pid in enumerate(src_param_groups):
        if pid in src_opt_state:
            d2_opt_by_name[d2_names[idx]] = src_opt_state[pid]

    for idx, (name, p) in enumerate(named_trainable):
        if (not name.startswith("reuse_module.")) and (name in d2_ema_by_name):
            ema.shadow_params[idx].copy_(d2_ema_by_name[name].to(device=device, dtype=p.dtype))
            if name in d2_opt_by_name:
                st = d2_opt_by_name[name]
                optimizer.state[p] = {
                    k: (v.to(device=device) if torch.is_tensor(v) else v) for k, v in st.items()
                }

    ema.decay = float(pl["ema"].get("decay", ema.decay))
    ema.optimization_step = int(pl["ema"].get("optimization_step", int(pl["step"])))
    lr_scheduler.load_state_dict(pl["lr_scheduler"])

    start_step = int(pl["step"])
    lambda_anchor_calib = float(pl.get("extra_state", {}).get("lambda_anchor_calib", LAMBDA_ANCHOR_INIT))
    return start_step, lambda_anchor_calib, anchor_sha


def _avg_nested_audit(audits: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Average numeric scalar and list fields across multiple Val batch audit dicts."""
    if not audits:
        return {}
    out: Dict[str, Any] = {}
    for k, v0 in audits[0].items():
        if isinstance(v0, dict):
            out[k] = _avg_nested_audit([a[k] for a in audits])
        elif isinstance(v0, list):
            arr = np.mean([[float(x) for x in a[k]] for a in audits], axis=0)
            out[k] = [round(float(x), 4) for x in arr.tolist()]
        elif isinstance(v0, (int, float)):
            out[k] = round(float(np.mean([float(a[k]) for a in audits])), 5)
    return out


@torch.inference_mode()
def evaluate_d11_validation(
    raw_model: D11BehaviorModel,
    d11_val_packs: Dict[str, List[Dict[str, torch.Tensor]]],
    device: torch.device,
) -> Dict[str, Any]:
    """Comprehensive anti-shortcut & representation health evaluation on held-out 64x4 Val packs."""
    raw_model.eval()
    per_split: Dict[str, Any] = {}
    all_zop: List[torch.Tensor] = []
    all_zctx: List[torch.Tensor] = []

    for split_name, batches in d11_val_packs.items():
        audits: List[Dict[str, Any]] = []
        zop_l, zctx_l = [], []
        for bi, bcpu in enumerate(batches):
            cc = bcpu["clip_curr"].to(device=device, dtype=torch.float32)
            cf = bcpu["clip_fut"].to(device=device, dtype=torch.float32)
            q2f = bcpu["query_2f"].to(device=device, dtype=torch.float32)
            rt = bcpu["rel_time"].to(device=device, dtype=torch.float32)
            qid = bcpu["quartile_id"].to(device=device)
            ep = bcpu["ep_ids"].to(device=device)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_curr = raw_model.encode_local_behavior(cc)
            anc = raw_model.encode_e38b_anchor_signals(cc, None, cf, None)
            _, st = raw_model.reuse_module.forward_loss(
                b_curr=b_curr,
                query_2f=q2f,
                z0_curr=anc["z0_curr"],
                clip_curr=cc,
                ctx_reuse=anc["ctx_reuse"],
                tgt_reuse=anc["tgt_reuse"],
                ep_ids=ep,
                rel_time=rt,
                quartile_id=qid,
                perm_seed=99000 + bi,
                compute_full_audit=True,
            )
            audits.append(st["audit"])
            if split_name in ("chain", "combination") and bi < 2:
                zctx_l.append(raw_model.extract_z_ctx(b_curr).float())
                zop_l.append(raw_model.extract_z_op(b_curr).float())

        avg_aud = _avg_nested_audit(audits)
        entry: Dict[str, Any] = {"audit": avg_aud}
        if zop_l:
            Z_op = torch.cat(zop_l, dim=0)
            Z_ctx = torch.cat(zctx_l, dim=0)
            g_op = _compute_token_geom(Z_op)
            g_ctx = _compute_token_geom(Z_ctx)
            op_norm = float(Z_op.norm(dim=-1).mean().item())
            ctx_norm = float(Z_ctx.norm(dim=-1).mean().item())
            entry["z_op"] = g_op
            entry["z_ctx"] = g_ctx
            entry["z_op_to_z_ctx_norm_ratio"] = round(op_norm / max(ctx_norm, 1e-6), 4)
            all_zop.append(Z_op)
            all_zctx.append(Z_ctx)
        per_split[split_name] = entry

    Z_op_all = torch.cat(all_zop, dim=0)
    Z_ctx_all = torch.cat(all_zctx, dim=0)
    op_n = float(Z_op_all.norm(dim=-1).mean().item())
    ctx_n = float(Z_ctx_all.norm(dim=-1).mean().item())

    mx = per_split["mixed"]["audit"]
    return {
        "per_split": per_split,
        "pooled_z_op": _compute_token_geom(Z_op_all),
        "pooled_z_ctx": _compute_token_geom(Z_ctx_all),
        "pooled_z_op_to_z_ctx_norm_ratio": round(op_n / max(ctx_n, 1e-6), 4),
        "mixed_r2_correct_top8": mx["r2_correct_top8"],
        "mixed_r2_shuffled_top8": mx["r2_shuffled_top8"],
        "mixed_r2_null_top8": mx["r2_null_top8"],
        "mixed_r2_qonly_top8": mx["r2_qonly_top8"],
        "mixed_gain_vs_shuffled": mx["gain_vs_shuffled"],
        "mixed_gain_vs_null": mx["gain_vs_null"],
        "mixed_gain_vs_qonly": mx["gain_vs_qonly"],
        "mixed_group_vs_indep_loss_gain": mx["group_vs_indep_loss_gain"],
        "mixed_pos_mass": mx["attn"]["pos_mass"],
        "mixed_top1_is_pos": mx["attn"]["top1_is_pos"],
        "mixed_pos_bias_max_dev": mx["attn"]["pos_bias_max_dev"],
        "mixed_fg_bg_lift": mx["attn"]["fg_bg_lift"],
    }


def _audit_and_optionally_calibrate_grads(
    raw_model: D11BehaviorModel,
    batch_gpu: Dict[str, torch.Tensor],
    sched: Any,
    *,
    perm_seed: int,
    calibrate_anchor: bool,
    target_ratio: float = ANCHOR_GRAD_RATIO_TARGET,
    min_lambda: float = 0.05,
    max_lambda: float = 4.0,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Audit Encoder vs Reader/Pred gradients & calibrate Anchor strictly against Reuse Encoder grad."""
    raw_model.train()
    raw_model.state_encoder_ema.eval()
    raw_model.local_encoder_ema.eval()
    raw_model.anchor_encoder.eval()

    enc_params = [p for p in raw_model.local_encoder.parameters() if p.requires_grad]
    reader_params = [p for p in raw_model.reuse_module.reader.parameters() if p.requires_grad]
    pred_params = [p for p in raw_model.reuse_module.forward_pred.parameters() if p.requires_grad]

    out = raw_model(
        clip_curr=batch_gpu["clip_curr"],
        query_2f=batch_gpu["query_2f"],
        clip_fut=batch_gpu["clip_fut"],
        clip_neg=batch_gpu["clip_neg"],
        ep_ids=batch_gpu["ep_ids"],
        rel_time=batch_gpu["rel_time"],
        quartile_id=batch_gpu["quartile_id"],
        w_lam=max(float(sched.w_lam), 1e-6),
        w_reuse=float(sched.w_reuse),
        reuse_active=True,
        w_anchor=1.0,
        w_reg=max(float(sched.w_reg), 1e-6),
        perm_seed=perm_seed,
        compute_full_audit=False,
    )

    def _gnorm(loss_t: torch.Tensor, params: List[nn.Parameter], retain: bool = True) -> float:
        if (not torch.is_tensor(loss_t)) or (not loss_t.requires_grad):
            return 0.0
        gs = torch.autograd.grad(loss_t, params, retain_graph=retain, allow_unused=True)
        return math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in gs if g is not None))

    n_reu_enc = _gnorm(out["weighted_reu"], enc_params)
    n_reu_reader = _gnorm(out["weighted_reu"], reader_params)
    n_reu_pred = _gnorm(out["weighted_reu"], pred_params)
    n_lam_enc = _gnorm(out["weighted_lam"], enc_params)
    n_reg_enc = _gnorm(out["weighted_reg"], enc_params)

    # Check z_ctx vs z_op gradient balance inside b_curr from Reuse loss!
    g_b = torch.autograd.grad(out["weighted_reu"], out["b_curr"], retain_graph=True, allow_unused=True)[0]
    if g_b is not None:
        g_zctx = float(g_b[:, :, :384].detach().float().norm().item())
        g_zop = float(g_b[:, :, 384:].detach().float().norm().item())
    else:
        g_zctx, g_zop = 0.0, 0.0

    n_anc_raw = _gnorm(out["raw_anc"], enc_params, retain=False)
    raw_model.zero_grad(set_to_none=True)

    lam_new: Optional[float] = None
    if calibrate_anchor:
        if n_anc_raw > 1e-8 and n_reu_enc > 1e-8:
            lam_new = float(np.clip(target_ratio * n_reu_enc / n_anc_raw, min_lambda, max_lambda))
        else:
            lam_new = LAMBDA_ANCHOR_INIT

    lam_eff = lam_new if lam_new is not None else float(sched.w_anchor)
    tot_reu_sq = n_reu_enc ** 2 + n_reu_reader ** 2 + n_reu_pred ** 2
    enc_share_reuse = (n_reu_enc ** 2) / max(tot_reu_sq, 1e-12)
    tot_enc_sq = n_reu_enc ** 2 + n_lam_enc ** 2 + (lam_eff * n_anc_raw) ** 2 + n_reg_enc ** 2
    reuse_share_of_enc = (n_reu_enc ** 2) / max(tot_enc_sq, 1e-12)

    info: Dict[str, Any] = {
        "calibrated": bool(calibrate_anchor),
        "grad_norm_reuse_enc": round(n_reu_enc, 5),
        "grad_norm_reuse_reader": round(n_reu_reader, 5),
        "grad_norm_reuse_pred": round(n_reu_pred, 5),
        "enc_grad_share_within_reuse": round(enc_share_reuse, 4),
        "reuse_grad_share_of_enc": round(reuse_share_of_enc, 4),
        "reuse_grad_b_zctx": round(g_zctx, 5),
        "reuse_grad_b_zop": round(g_zop, 5),
        "reuse_grad_zctx_frac": round(g_zctx / max(g_zctx + g_zop, 1e-8), 4),
        "grad_norm_lam_enc": round(n_lam_enc, 5),
        "grad_norm_reg_enc": round(n_reg_enc, 5),
        "grad_norm_anchor_raw": round(n_anc_raw, 5),
        "grad_norm_anchor_weighted": round(lam_eff * n_anc_raw, 5),
        "lambda_anchor": round(lam_eff, 5),
    }
    return lam_new, info


def train_variant(args: argparse.Namespace) -> None:
    ensure_dirs()
    spec = VARIANT_SPECS[args.variant]
    pool_mode = str(spec["pool_mode"])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    storage_dev = "cuda:0" if (args.gpu_resident and device.type == "cuda") else "cpu"
    pool = D11DataPool(
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        val_batches_per_bm=int(args.val_batches_per_bm),
        share_memory=False,
        storage_device=storage_dev,
    )

    run_dir = Path(args.run_dir) if args.run_dir is not None else variant_pretrain_dir(args.variant, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    raw_model = D11BehaviorModel(
        pool_mode=pool_mode,
        reader_dim=int(args.reader_dim),
        reader_heads=int(args.reader_heads),
        top_k_active_cells=TOP_K_ACTIVE_CELLS,
        bg_loss_floor=float(args.bg_loss_floor),
        init_seed=args.seed,
        num_st_layers=ENC_NUM_ST_LAYERS,
        state_dim=STATE_DIM,
        static_alpha=STATIC_ALPHA,
        dropout=ENC_DROPOUT,
    ).to(device)

    named_trainable = _main_trainable_named_params(raw_model)
    trainable_params = [p for _, p in named_trainable]
    qonly_params = list(raw_model.reuse_module.q_only_probe.parameters())

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    qonly_optimizer = torch.optim.AdamW(qonly_params, lr=1e-3, weight_decay=1e-4)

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

    latest_ckpt = run_dir / "latest_full.pt"
    history: List[Dict[str, Any]] = []
    grad_history: List[Dict[str, Any]] = []
    data_rng = np.random.default_rng(args.seed + 20000)

    if args.resume and latest_ckpt.is_file():
        pl = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(pl["model"], strict=True)
        ema.load_state_dict(pl["ema"])
        ema.to(device)
        optimizer.load_state_dict(pl["optimizer"])
        if "qonly_optimizer" in pl:
            qonly_optimizer.load_state_dict(pl["qonly_optimizer"])
        lr_scheduler.load_state_dict(pl["lr_scheduler"])
        start_step = int(pl["step"])
        ext = pl.get("extra_state", {})
        lambda_anchor_calib = float(ext.get("lambda_anchor_calib", LAMBDA_ANCHOR_INIT))
        if "data_rng_state" in ext:
            data_rng.bit_generator.state = ext["data_rng_state"]
        anchor_sha = module_sha256(raw_model.anchor_encoder)
        if (run_dir / "metrics.json").is_file():
            old_m = json.loads((run_dir / "metrics.json").read_text())
            history = old_m.get("history", [])
            grad_history = old_m.get("grad_calibration", [])
        print(f"[D11:{args.variant}] Resumed from step={start_step} (lambda_anc={lambda_anchor_calib:.4f})", flush=True)
    else:
        start_step, lambda_anchor_calib, anchor_sha = _load_d2_stage1_into_d11(
            raw_model, named_trainable, ema, optimizer, lr_scheduler, Path(args.stage1_ckpt), device
        )

    stop_step = min(int(args.stop_step), total_steps)
    seed_everything(args.seed + 2000 + start_step)

    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    reader_params_n = sum(p.numel() for p in raw_model.reuse_module.reader.parameters())
    pred_params_n = sum(p.numel() for p in raw_model.reuse_module.forward_pred.parameters())
    tot_train_n = sum(p.numel() for p in trainable_params)

    config: Dict[str, Any] = {
        "experiment": "d11_context_conditioned_compositional_reuse",
        "variant": str(args.variant),
        "label": spec["label"],
        "arm": spec["arm"],
        "pool_mode": pool_mode,
        "reader_dim": int(args.reader_dim),
        "reader_heads": int(args.reader_heads),
        "bg_loss_floor": float(args.bg_loss_floor),
        "active_cell_reuse": False,
        "struct_code": False,
        "sampling": "64x4_quartile_uniform",
        "donor_matcher": "frozen_e0_view_detrend",
        "query_alignment": "causal_2f_kprev_k",
        "seed": int(args.seed),
        "start_step": start_step,
        "stop_step": stop_step,
        "total_steps": total_steps,
        "stage1_end": int(STAGE1_END),
        "stage2_end": int(STAGE2_END),
        "batch_size_global": int(PRETRAIN_BATCH_SIZE),
        "encoder_params": int(enc_params_n),
        "reader_params_train_only": int(reader_params_n),
        "predictor_params_train_only": int(pred_params_n),
        "total_trainable_params": int(tot_train_n),
        "anchor_e0_sha256": anchor_sha,
        "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
        "anchor_calib_steps": [4250, 5000, 8500],
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "ema_decay": float(args.ema_decay),
        "storage_device": str(storage_dev),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[D11:{args.variant}/s{args.seed}] pool_mode={pool_mode} | enc={enc_params_n/1e6:.2f}M "
        f"reader={reader_params_n/1e6:.2f}M pred={pred_params_n/1e6:.2f}M tot={tot_train_n/1e6:.2f}M | "
        f"steps {start_step}->{stop_step}/{total_steps} | storage={storage_dev} | "
        f"E0={anchor_sha} | {config['device_name']}",
        flush=True,
    )

    is_gpu_pool = pool.storage_device.type == "cuda"

    def _prefetch_batch() -> Dict[str, torch.Tensor]:
        b = pool.sample_64x4_batch(data_rng)
        if device.type == "cuda" and (not is_gpu_pool):
            return {k: v.pin_memory() for k, v in b.items()}
        return b

    prefetch_ex = None if is_gpu_pool else ThreadPoolExecutor(max_workers=1)
    next_fut = None if is_gpu_pool else prefetch_ex.submit(_prefetch_batch)

    eval_steps = {stop_step}
    for st in range(args.eval_every, stop_step + 1, args.eval_every):
        if st > start_step:
            eval_steps.add(st)

    calib_steps = {4250, 5000, 8500}
    grad_audit_only_steps = {12000, 16000}

    acc_keys = ("tot", "lam", "reu", "reu_main", "reu_null", "reu_qonly", "gain_null", "gain_qo", "r2_8", "r2_n8", "r2_q8", "anc", "reg")
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    t_start = time.monotonic()
    t_win = t_start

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
            perm_seed = int(args.seed) * 100000 + int(step)

            if is_gpu_pool:
                batch_gpu = {
                    k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                    for k, v in pool.sample_64x4_batch(data_rng).items()
                }
            else:
                batch_cpu = next_fut.result()
                if step < stop_step:
                    next_fut = prefetch_ex.submit(_prefetch_batch)
                batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}

            if (step in calib_steps or step in grad_audit_only_steps) and sched.reuse_active:
                do_cal = step in calib_steps
                lam_new, ginfo = _audit_and_optionally_calibrate_grads(
                    raw_model, batch_gpu, sched, perm_seed=perm_seed, calibrate_anchor=do_cal
                )
                ginfo["step"] = step
                grad_history.append(ginfo)
                tag = "GradCalib" if do_cal else "GradAudit(NoRecalib)"
                print(
                    f"[D11:{args.variant}] {tag} @step={step}: reu_enc={ginfo['grad_norm_reuse_enc']:.4f} "
                    f"(share={ginfo['enc_grad_share_within_reuse']:.2f}, zctx_f={ginfo['reuse_grad_zctx_frac']:.2f}) "
                    f"rd={ginfo['grad_norm_reuse_reader']:.4f} pr={ginfo['grad_norm_reuse_pred']:.4f} "
                    f"lam={ginfo['grad_norm_lam_enc']:.4f} anc_raw={ginfo['grad_norm_anchor_raw']:.4f} -> "
                    f"lam_anc={ginfo['lambda_anchor']:.4f}",
                    flush=True,
                )
                if do_cal and lam_new is not None:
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
            qonly_optimizer.zero_grad(set_to_none=True)

            out = raw_model(
                clip_curr=batch_gpu["clip_curr"],
                query_2f=batch_gpu["query_2f"],
                clip_fut=batch_gpu["clip_fut"],
                clip_neg=batch_gpu["clip_neg"],
                ep_ids=batch_gpu["ep_ids"],
                rel_time=batch_gpu["rel_time"],
                quartile_id=batch_gpu["quartile_id"],
                w_lam=sched.w_lam,
                w_reuse=sched.w_reuse,
                reuse_active=sched.reuse_active,
                w_anchor=sched.w_anchor,
                w_reg=sched.w_reg,
                perm_seed=perm_seed,
                compute_full_audit=False,
            )
            loss = out["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()
            lr_scheduler.step()
            ema.step(trainable_params)
            raw_model.update_internal_ema(decay=0.996)

            # Separately step detached Query-only diagnostic probe (ZERO interaction with main grads!)
            rs = out["reu_stats"]
            if "qonly_loss_tensor" in rs and rs["qonly_loss_tensor"].requires_grad:
                rs["qonly_loss_tensor"].backward()
                qonly_optimizer.step()

            acc["tot"] += float(loss.detach().item())
            acc["lam"] += float(out["raw_lam"].detach().item())
            acc["reu"] += float(out["raw_reu"].detach().item())
            acc["reu_main"] += float(rs["reuse_main"].item())
            acc["reu_null"] += float(rs["reuse_null"].item())
            acc["reu_qonly"] += float(rs["reuse_qonly"].item())
            acc["gain_null"] += float(rs["reuse_gain_over_null"].item())
            acc["gain_qo"] += float(rs["reuse_gain_over_qonly"].item())
            acc["r2_8"] += float(rs["r2_main_top8"].item())
            acc["r2_n8"] += float(rs["r2_null_top8"].item())
            acc["r2_q8"] += float(rs["r2_qonly_top8"].item())
            acc["anc"] += float(out["raw_anc"].detach().item())
            acc["reg"] += float(out["raw_reg"].detach().item())
            acc_n += 1

            if (step % args.log_every == 0) and (step not in eval_steps):
                dt = max(time.monotonic() - t_win, 1e-6)
                ips = acc_n / dt
                print(
                    f"[D11:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"tot={acc['tot']/acc_n:.4f} lam={acc['lam']/acc_n:.4f} "
                    f"reu={acc['reu_main']/acc_n:.4f} (gN={acc['gain_null']/acc_n:+.4f}, gQ={acc['gain_qo']/acc_n:+.4f}) "
                    f"R2_8(M/N/Q)={acc['r2_8']/acc_n:.3f}/{acc['r2_n8']/acc_n:.3f}/{acc['r2_q8']/acc_n:.3f} "
                    f"anc={acc['anc']/acc_n:.4f} lr={lr_scheduler.get_last_lr()[0]:.2e} "
                    f"({time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

            if step in eval_steps:
                train_sec = time.monotonic() - t_win
                ips = acc_n / max(train_sec, 1e-6)
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)

                assert module_sha256(raw_model.anchor_encoder) == anchor_sha, "Anchor E0 SHA drifted!"
                val_m = evaluate_d11_validation(raw_model, pool.d11_val_packs, device)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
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
                ma = val_m["per_split"]["mixed"]["audit"]
                at = ma["attn"]
                print(
                    f"[D11 Val:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"z_op(eR={gop['erank_tok']},std={gop['std_mean']},an={gop['aniso']}) "
                    f"z_ctx(eR={gctx['erank_tok']},std={gctx['std_mean']}) op/ctx={val_m['pooled_z_op_to_z_ctx_norm_ratio']:.2f} | "
                    f"R2_8(C/Sh/N/Q)={ma['r2_correct_top8']:.3f}/{ma['r2_shuffled_top8']:.3f}/"
                    f"{ma['r2_null_top8']:.3f}/{ma['r2_qonly_top8']:.3f} | "
                    f"dNoPos={ma['delta_remove_pos_donor']:+.4f} dNoSib={ma['delta_remove_siblings']:+.4f} "
                    f"dRepF={ma['delta_replace_future']:+.4f} Grp>Ind={ma['group_vs_indep_loss_gain']:+.4f} | "
                    f"posM={at['pos_mass']:.3f}(t1={at['top1_is_pos']:.2f}) effC={at['eff_num_cands']:.2f} "
                    f"pBias={at['pos_bias_max_dev']:.3f} fgLift={at['fg_bg_lift']:.2f} bgC={at['bg_vis_sim_corr']:+.3f} "
                    f"VRAM={peak_gb:.1f}GiB",
                    flush=True,
                )

                if step == stop_step:
                    _save_d11_encoder_ema(raw_model, config, step, val_m, run_dir / "encoder_ema.pt")

                for p, b in zip(trainable_params, backup):
                    p.data.copy_(b)

                _save_full_ckpt(
                    raw_model,
                    ema,
                    optimizer,
                    qonly_optimizer,
                    lr_scheduler,
                    config,
                    step,
                    val_m,
                    {
                        "lambda_anchor_calib": lambda_anchor_calib,
                        "data_rng_state": data_rng.bit_generator.state,
                    },
                    latest_ckpt,
                )
                atomic_write_json(
                    {
                        "config": config,
                        "history": history,
                        "grad_calibration": grad_history,
                        "elapsed_sec": round(time.monotonic() - t_start, 1),
                        "peak_vram_gib": round(peak_gb, 2),
                    },
                    run_dir / "metrics.json",
                )
                acc = {k: 0.0 for k in acc_keys}
                acc_n = 0
                t_win = time.monotonic()
    finally:
        if prefetch_ex is not None:
            prefetch_ex.shutdown(wait=False)

    if (not args.skip_export) and (run_dir / "encoder_ema.pt").is_file():
        del pool, raw_model, optimizer, qonly_optimizer, ema
        if device.type == "cuda":
            torch.cuda.empty_cache()
        enc, _ = load_frozen_d3_encoder(run_dir / "encoder_ema.pt", device=device)
        exp_info = export_frozen_chunk_cache(
            enc,
            run_dir / "chunk_cache_32x768.pt",
            device=device,
            p4x4_cache_dir=args.p4x4_cache_dir,
            s4_cache_dir=args.s4_cache_dir,
        )
        m_path = run_dir / "metrics.json"
        if m_path.is_file():
            m = json.loads(m_path.read_text())
            m["export_info"] = exp_info
            atomic_write_json(m, m_path)
    print(f"[D11:{args.variant}] Done up to step={stop_step} ({time.monotonic()-t_start:.1f}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="D11 Dual-Arm Context-Conditioned Compositional Reuse Pretrainer")
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--stage1-ckpt", type=Path, default=D2_STAGE1_CKPT)
    p.add_argument("--p4x4-cache-dir", type=Path, default=DINOV2_P4X4_CACHE_DIR)
    p.add_argument("--s4-cache-dir", type=Path, default=DINOV2_S4_CACHE_DIR)
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--stop-step", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--val-batches-per-bm", type=int, default=8)
    p.add_argument("--reader-dim", type=int, default=D11_READER_DIM)
    p.add_argument("--reader-heads", type=int, default=D11_READER_HEADS)
    p.add_argument("--bg-loss-floor", type=float, default=0.10)
    p.add_argument("--lr", type=float, default=PRETRAIN_LR)
    p.add_argument("--weight-decay", type=float, default=PRETRAIN_WEIGHT_DECAY)
    p.add_argument("--ema-decay", type=float, default=PRETRAIN_EMA_DECAY)
    p.add_argument("--grad-clip", type=float, default=PRETRAIN_GRAD_CLIP)
    p.add_argument("--gpu-resident", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-export", action="store_true")
    args = p.parse_args()
    train_variant(args)


if __name__ == "__main__":
    main()
