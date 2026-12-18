#!/usr/bin/env python3
"""Native-5Hz Behavior Encoder Pretrainer (`exp_d/d5_2/native5hz/pretrain.py`).

Two strictly controlled Native-5Hz arms branching from ONE shared Native-5Hz Stage-1 Bootstrap:
  - `--stage stage1` (`0 -> 4,000` steps):
      Shared LAM + lightweight per-frame dynamic reconstruction (`w_frame_dyn=0.25`) + VICReg.
      At step 4,000: freezes `anchor_encoder` (E0) and calibrates `target_y_rms`.
  - `--stage variant --arm native5hz_lam` (`4,000 -> 16,000` steps):
      Plain LAM (`Reuse OFF`, `w_frame_dyn=0.25`), matching D2 `dino32_base`.
  - `--stage variant --arm native5hz_cell_reuse` (`4,000 -> 16,000` steps):
      Full D3-CellReuse (`Active Cell Reuse ON`, `top_k_active_cells=8, bg_floor=0.05, K=16`,
      dynamic Anchor grad-ratio calibration, `w_frame_dyn=0.25`), matching `d3_cell_reuse`.
  - `--stage export --arm <arm>` :
      Non-overlapping 5Hz export (`(L_s4, 32, 768)` FP16) for Combination & Goal Chain S5+Val,
      discarding `frame_dyn_head` and recording exact encoding latency / throughput.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e37.pretrain import get_e37_schedule

from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2.data import D2P4x4DataPool
from exp_d.d2.model import module_sha256
from exp_d.d2.pretrain import _compute_token_geom, calibrate_target_y_rms
from exp_d.d3.model import compute_self_supervised_saliency

from exp_d.d5_2.native5hz import (
    ANCHOR_GRAD_RATIO_TARGET,
    BG_SALIENCY_FLOOR,
    CHUNK_FRAMES_S4,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    FULL_PRETRAIN_STEPS,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_FRAME_DYN,
    LAMBDA_REG,
    NATIVE5HZ_ARMS,
    NUM_SPATIAL_TOKENS,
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
    arm_5hz_cache_path,
    arm_pretrain_dir,
    ensure_native5hz_dirs,
    stage1_dir,
)
from exp_d.d5_2.native5hz.model import (
    Native5HzBehaviorModel,
    Native5HzFrozenBehaviorEncoder,
    load_frozen_native5hz_encoder,
)


def _save_native5hz_encoder_ema(
    raw_model: Native5HzBehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_metrics: Dict[str, Any],
    out_path: Path,
) -> None:
    """Save ONLY exportable encoder weights (`frame_dyn_head` is strictly discarded!)."""
    payload: Dict[str, Any] = {
        "encoder_state_dict": raw_model.local_encoder.state_dict(),
        "config": config,
        "step": int(step),
        "val_metrics": val_metrics,
        "target_y_rms": float(raw_model.target_y_rms.item()),
        "anchor_e0_sha256": module_sha256(raw_model.anchor_encoder),
    }
    if raw_model.active_cell_reuse:
        payload["anchor_encoder_state_dict"] = raw_model.anchor_encoder.state_dict()
    atomic_torch_save(payload, out_path)


def _save_full_ckpt(
    raw_model: Native5HzBehaviorModel,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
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
            "lr_scheduler": lr_scheduler.state_dict(),
            "config": config,
            "step": int(step),
            "val_metrics": val_metrics,
            "extra_state": extra_state,
        },
        out_path,
    )


def _load_stage1_into_arm(
    raw_model: Native5HzBehaviorModel,
    trainable_params: List[nn.Parameter],
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    ckpt_path: Path,
    device: torch.device,
) -> Tuple[int, float, str]:
    assert ckpt_path.is_file(), f"Missing Native-5Hz Stage-1 ckpt: {ckpt_path}"
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_sd = pl["model"]

    # Both stage1 and variant have identical Native5HzBehaviorModel structure (active_cell_reuse=True in stage1)
    # Exclude reuse_module.* if loading into native5hz_lam (active_cell_reuse=False)
    if not raw_model.active_cell_reuse:
        filtered_sd = {k: v for k, v in src_sd.items() if not k.startswith("reuse_module.")}
        incomp = raw_model.load_state_dict(filtered_sd, strict=False)
        for k in incomp.missing_keys:
            assert k.startswith("reuse_module."), f"Unexpected missing key: {k}"
        assert not incomp.unexpected_keys, f"Unexpected keys: {incomp.unexpected_keys}"
    else:
        raw_model.load_state_dict(src_sd, strict=True)

    for p in raw_model.anchor_encoder.parameters():
        p.requires_grad_(False)
    raw_model.anchor_encoder.eval()
    assert bool(raw_model.anchor_frozen_ready.item()), "Stage-1 ckpt missing frozen Anchor E0!"
    anchor_sha = module_sha256(raw_model.anchor_encoder)

    # Restore exact EMA shadows & AdamW states by parameter name
    tmp_s1 = Native5HzBehaviorModel(active_cell_reuse=True)
    s1_names = [n for n, p in tmp_s1.named_parameters() if p.requires_grad]
    del tmp_s1
    src_ema_shadow = pl["ema"]["shadow_params"]
    assert len(s1_names) == len(src_ema_shadow), f"EMA len mismatch: {len(s1_names)} vs {len(src_ema_shadow)}"
    s1_ema_by_name = {n: s for n, s in zip(s1_names, src_ema_shadow)}

    src_opt_state = pl["optimizer"]["state"]
    src_param_groups = pl["optimizer"]["param_groups"][0]["params"]
    s1_opt_by_name = {}
    for idx, pid in enumerate(src_param_groups):
        if pid in src_opt_state:
            s1_opt_by_name[s1_names[idx]] = src_opt_state[pid]

    cur_names = [n for n, p in raw_model.named_parameters() if p.requires_grad]
    assert len(cur_names) == len(trainable_params)
    for idx, (name, p) in enumerate(zip(cur_names, trainable_params)):
        if name in s1_ema_by_name and (raw_model.active_cell_reuse or not name.startswith("reuse_module.")):
            ema.shadow_params[idx].copy_(s1_ema_by_name[name].to(device=device, dtype=p.dtype))
            if name in s1_opt_by_name:
                st = s1_opt_by_name[name]
                optimizer.state[p] = {
                    k: (v.to(device=device) if torch.is_tensor(v) else v) for k, v in st.items()
                }

    ema.decay = float(pl["ema"].get("decay", ema.decay))
    ema.optimization_step = int(pl["ema"].get("optimization_step", int(pl["step"])))
    lr_scheduler.load_state_dict(pl["lr_scheduler"])

    start_step = int(pl["step"])
    lambda_anchor_calib = float(pl.get("extra_state", {}).get("lambda_anchor_calib", LAMBDA_ANCHOR_INIT))
    return start_step, lambda_anchor_calib, anchor_sha


@torch.inference_mode()
def evaluate_native5hz_validation(
    raw_model: Native5HzBehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    raw_model.eval()
    per_bm: Dict[str, Any] = {}
    all_zop_chunk: List[torch.Tensor] = []
    all_zctx_chunk: List[torch.Tensor] = []
    all_zop_frame: List[torch.Tensor] = []
    all_zctx_frame: List[torch.Tensor] = []

    for bm, pack in val_packs.items():
        cc = pack["clip_curr"].to(device).float()
        cf = pack["clip_fut"].to(device).float()
        ep = pack["ep_ids"].to(device)
        tid = pack["task_ids"].to(device)
        N = cc.shape[0]

        zctx_f_l, zop_f_l, ctx_l, tgt_l = [], [], [], []
        fdyn_r2_sum, adj_cos_sum, pair_cos_sum, temp_var_sum, temp_ratio_sum = 0.0, 0.0, 0.0, 0.0, 0.0

        for s in range(0, N, 128):
            e = min(s + 128, N)
            nb = e - s
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_frames = raw_model.local_encoder.forward_frames(cc[s:e])  # (b, 4, 32, 768)
            _, fd_st = raw_model.compute_frame_dyn_loss(b_frames, cc[s:e], None)
            fdyn_r2_sum += float(fd_st["frame_dyn_r2"].item()) * nb
            adj_cos_sum += float(fd_st["zop_adj_cos"].item()) * nb
            temp_var_sum += float(fd_st["zop_temp_var"].item()) * nb
            temp_ratio_sum += float(fd_st["zop_temp_var_ratio"].item()) * nb

            zop_b = b_frames[:, :, :, raw_model.ctx_dim :].float()  # (b, 4, 32, 384)
            zn = F.normalize(zop_b, dim=-1, eps=1e-6)
            # Off-diagonal mean pairwise cosine across the 4 frames
            sim4 = torch.einsum("bisd,bjsd->bijs", zn, zn)  # (b, 4, 4, 32)
            off_mask = ~torch.eye(4, device=device, dtype=torch.bool)[None, :, :, None]
            pair_cos_sum += float(sim4.masked_select(off_mask).mean().item()) * nb

            zctx_f_l.append(b_frames[:, :, :, : raw_model.ctx_dim].float())
            zop_f_l.append(zop_b)

            if bool(raw_model.anchor_frozen_ready.item()):
                anc_b = raw_model.encode_e38b_anchor_signals(cc[s:e], None, cf[s:e], None)
                ctx_l.append(anc_b["ctx_reuse"])
                tgt_l.append(anc_b["tgt_reuse"])

        Z_ctx_f = torch.cat(zctx_f_l, dim=0)  # (N, 4, 32, 384)
        Z_op_f = torch.cat(zop_f_l, dim=0)    # (N, 4, 32, 384)
        Z_ctx_c = Z_ctx_f.mean(dim=1)         # (N, 32, 384)
        Z_op_c = Z_op_f.mean(dim=1)           # (N, 32, 384)

        bm_stat: Dict[str, Any] = {
            "z_op_chunk": _compute_token_geom(Z_op_c),
            "z_ctx_chunk": _compute_token_geom(Z_ctx_c),
            "z_op_frame": _compute_token_geom(Z_op_f.reshape(N * CHUNK_FRAMES_S4, NUM_SPATIAL_TOKENS, OP_DIM)),
            "frame_dyn_r2": round(fdyn_r2_sum / N, 4),
            "zop_adj_cos": round(adj_cos_sum / N, 4),
            "zop_pair_cos": round(pair_cos_sum / N, 4),
            "zop_temp_var": round(temp_var_sum / N, 5),
            "zop_temp_var_ratio": round(temp_ratio_sum / N, 4),
        }

        if raw_model.active_cell_reuse and bool(raw_model.anchor_frozen_ready.item()):
            CTX = torch.cat(ctx_l, dim=0)
            TGT = torch.cat(tgt_l, dim=0)
            gate, top_idx, _, _ = compute_self_supervised_saliency(
                TGT, top_k=raw_model.top_k_active_cells, bg_floor=BG_SALIENCY_FLOOR
            )
            K_act = top_idx.shape[1]
            zr = (Z_op_c * gate.unsqueeze(-1)).gather(
                1, top_idx[..., None].expand(N, K_act, OP_DIM)
            ).reshape(N * K_act, OP_DIM)
            ctx_c = CTX.gather(1, top_idx[..., None].expand(N, K_act, OP_DIM)).reshape(N * K_act, OP_DIM)
            tgt_c = TGT.gather(1, top_idx[..., None].expand(N, K_act, OP_DIM)).reshape(N * K_act, OP_DIM)
            cell_id = top_idx.reshape(N * K_act)
            ep_c = ep[:, None].expand(N, K_act).reshape(N * K_act)
            tid_c = tid[:, None].expand(N, K_act).reshape(N * K_act)

            W, _, _, _, top1_idx = raw_model.reuse_module.compute_relation_weights(
                zr, zr, cell_id, cell_id, ep_c, ep_c
            )
            z_soft = W @ zr
            z_t1 = zr[top1_idx]
            # Donor Shuffle diagnostic: deterministic random permutation of donor rows
            shuf_gen = torch.Generator(device=device).manual_seed(777)
            perm = torch.randperm(zr.shape[0], generator=shuf_gen, device=device)
            z_shuf = z_soft[perm]

            pred_soft = raw_model.reuse_module.forward_pred(ctx_c, z_soft, cell_id, None)
            pred_t1 = raw_model.reuse_module.forward_pred(ctx_c, z_t1, cell_id, None)
            pred_null = raw_model.reuse_module.forward_pred(ctx_c, torch.zeros_like(zr), cell_id, None)
            pred_shuf = raw_model.reuse_module.forward_pred(ctx_c, z_shuf, cell_id, None)
            pred_self = raw_model.reuse_module.forward_pred(ctx_c, zr, cell_id, None)

            var_t = (tgt_c - tgt_c.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            soft_r2 = float(1.0 - (pred_soft - tgt_c).square().mean().item() / var_t.item())
            t1_r2 = float(1.0 - (pred_t1 - tgt_c).square().mean().item() / var_t.item())
            null_r2 = float(1.0 - (pred_null - tgt_c).square().mean().item() / var_t.item())
            shuf_r2 = float(1.0 - (pred_shuf - tgt_c).square().mean().item() / var_t.item())
            self_r2 = float(1.0 - (pred_self - tgt_c).square().mean().item() / var_t.item())

            l_soft = float(raw_model.reuse_module.per_cell_pred_loss(pred_soft, tgt_c).mean().item())
            l_null = float(raw_model.reuse_module.per_cell_pred_loss(pred_null, tgt_c).mean().item())
            l_shuf = float(raw_model.reuse_module.per_cell_pred_loss(pred_shuf, tgt_c).mean().item())
            st_mat = (tid_c[:, None] == tid_c[None, :]).float()
            same_task_w = float((W * st_mat).sum(dim=-1).mean().item())

            bm_stat.update(
                {
                    "reuse_soft_r2": round(soft_r2, 4),
                    "reuse_top1_r2": round(t1_r2, 4),
                    "reuse_null_r2": round(null_r2, 4),
                    "reuse_shuf_r2": round(shuf_r2, 4),
                    "reuse_self_r2": round(self_r2, 4),
                    "reuse_soft_loss": round(l_soft, 5),
                    "reuse_null_loss": round(l_null, 5),
                    "reuse_shuf_loss": round(l_shuf, 5),
                    "reuse_gain_over_null": round(l_null - l_soft, 5),
                    "donor_shuffle_r2_drop": round(soft_r2 - shuf_r2, 4),
                    "donor_shuffle_loss_rise": round(l_shuf - l_soft, 5),
                    "val_same_task_w_frac": round(same_task_w, 4),
                }
            )

        per_bm[bm] = bm_stat
        all_zop_chunk.append(Z_op_c)
        all_zctx_chunk.append(Z_ctx_c)
        all_zop_frame.append(Z_op_f.reshape(N * CHUNK_FRAMES_S4, NUM_SPATIAL_TOKENS, OP_DIM))
        all_zctx_frame.append(Z_ctx_f.reshape(N * CHUNK_FRAMES_S4, NUM_SPATIAL_TOKENS, OP_DIM))

    bms = list(val_packs.keys())
    out: Dict[str, Any] = {
        "per_benchmark": per_bm,
        "pooled_z_op": _compute_token_geom(torch.cat(all_zop_chunk, dim=0)),
        "pooled_z_ctx": _compute_token_geom(torch.cat(all_zctx_chunk, dim=0)),
        "pooled_z_op_frame": _compute_token_geom(torch.cat(all_zop_frame, dim=0)),
        "pooled_z_ctx_frame": _compute_token_geom(torch.cat(all_zctx_frame, dim=0)),
        "mean_frame_dyn_r2": round(float(np.mean([per_bm[b]["frame_dyn_r2"] for b in bms])), 4),
        "mean_zop_adj_cos": round(float(np.mean([per_bm[b]["zop_adj_cos"] for b in bms])), 4),
        "mean_zop_pair_cos": round(float(np.mean([per_bm[b]["zop_pair_cos"] for b in bms])), 4),
        "mean_zop_temp_var": round(float(np.mean([per_bm[b]["zop_temp_var"] for b in bms])), 5),
        "mean_zop_temp_var_ratio": round(float(np.mean([per_bm[b]["zop_temp_var_ratio"] for b in bms])), 4),
    }
    if all("reuse_soft_r2" in per_bm[b] for b in bms):
        out.update(
            {
                "mean_reuse_soft_r2": round(float(np.mean([per_bm[b]["reuse_soft_r2"] for b in bms])), 4),
                "mean_reuse_null_r2": round(float(np.mean([per_bm[b]["reuse_null_r2"] for b in bms])), 4),
                "mean_reuse_shuf_r2": round(float(np.mean([per_bm[b]["reuse_shuf_r2"] for b in bms])), 4),
                "mean_reuse_gain_over_null": round(
                    float(np.mean([per_bm[b]["reuse_gain_over_null"] for b in bms])), 5
                ),
                "mean_donor_shuffle_r2_drop": round(
                    float(np.mean([per_bm[b]["donor_shuffle_r2_drop"] for b in bms])), 4
                ),
            }
        )
    return out


def _calibrate_anchor_grad_ratio(
    raw_model: Native5HzBehaviorModel,
    batch_gpu: Dict[str, torch.Tensor],
    sched: Any,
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
        w_frame_dyn=0.0,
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
def export_native5hz_cache(
    arm: str,
    benchmark: str,
    *,
    seed: int = DEFAULT_SEED,
    device: torch.device,
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Export non-overlapping Native-5Hz `(total_s4, 32, 768)` FP16 cache for S5+Val and measure encoding cost."""
    out_path = arm_5hz_cache_path(arm, benchmark, seed)
    if out_path.is_file() and not overwrite:
        return {"path": str(out_path), "skipped": True}

    ckpt = arm_pretrain_dir(arm, seed) / "encoder_ema.pt"
    assert ckpt.is_file(), f"Missing encoder_ema.pt: {ckpt}"
    encoder, _ = load_frozen_native5hz_encoder(ckpt, device=device)

    bm_meta = load_benchmark_metadata_and_actions(benchmark)
    ep_id_base = int(bm_meta["ep_id_base"])
    needed_eps = sorted(set(bm_meta["s5_local_eps"]) | set(bm_meta["val_local_eps"]))

    idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, benchmark=benchmark)
    s4_feats, loc_gid = idx.load_episodes_to_gpu(
        [ep_id_base + e for e in needed_eps], device=torch.device("cpu")
    )

    total_s4 = int(s4_feats.shape[0])
    out_buf = torch.empty((total_s4, NUM_SPATIAL_TOKENS, DINO_DIM), dtype=torch.float16)
    ep_spans: Dict[int, Tuple[int, int]] = {}

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_enc0 = time.monotonic()
    for ei, ep in enumerate(needed_eps):
        gid = ep_id_base + ep
        off, ln = loc_gid[gid]
        ep_s4 = s4_feats[off : off + ln]
        enc_5hz = encoder.encode_s4_episode_to_5hz(ep_s4, batch_chunks=128, use_bf16=True)
        assert enc_5hz.shape == (ln, NUM_SPATIAL_TOKENS, DINO_DIM)
        out_buf[off : off + ln] = enc_5hz.half().cpu()
        ep_spans[gid] = (int(off), int(ln))
        if (ei + 1) % 300 == 0 or (ei + 1) == len(needed_eps):
            print(
                f"[ExportNative5Hz:{arm}/{benchmark}] {ei+1}/{len(needed_eps)} eps ({time.monotonic()-t_enc0:.1f}s)",
                flush=True,
            )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    enc_sec = time.monotonic() - t_enc0

    del encoder, s4_feats
    if device.type == "cuda":
        torch.cuda.empty_cache()

    atomic_torch_save(
        {
            "arm": arm,
            "benchmark": benchmark,
            "encoder_ckpt": str(ckpt),
            "feats_5hz": out_buf,
            "ep_spans": ep_spans,
            "encode_sec": round(enc_sec, 3),
            "ms_per_episode": round(enc_sec / max(len(needed_eps), 1) * 1000.0, 3),
            "s4_frames_per_sec": round(total_s4 / max(enc_sec, 1e-6), 1),
        },
        out_path,
    )
    info = {
        "path": str(out_path),
        "n_episodes": len(needed_eps),
        "total_s4_frames": total_s4,
        "size_gb": round(out_buf.nbytes / 1e9, 3),
        "encode_sec": round(enc_sec, 3),
        "ms_per_episode": round(enc_sec / max(len(needed_eps), 1) * 1000.0, 3),
        "s4_frames_per_sec": round(total_s4 / max(enc_sec, 1e-6), 1),
    }
    print(
        f"[ExportNative5Hz DONE] {arm}/{benchmark} -> {out_path.name} "
        f"({info['size_gb']} GB, {info['encode_sec']}s, {info['ms_per_episode']} ms/ep)",
        flush=True,
    )
    return info


def run_pretrain(args: argparse.Namespace) -> None:
    ensure_native5hz_dirs()
    is_stage1 = args.stage == "stage1"
    if is_stage1:
        run_name = "stage1_shared"
        run_dir = stage1_dir(args.seed)
        reuse_enabled = False
        active_cell_reuse = True  # Keep CellReuse module ready in stage1 checkpoint
        top_k_active_cells = TOP_K_ACTIVE_CELLS
        top_k_donors = 16
        stop_step = int(args.stage1_steps)
    else:
        assert args.arm in NATIVE5HZ_ARMS, f"Unknown arm={args.arm!r}"
        spec = NATIVE5HZ_ARMS[args.arm]
        run_name = args.arm
        run_dir = arm_pretrain_dir(args.arm, args.seed)
        reuse_enabled = bool(spec["reuse_enabled"])
        active_cell_reuse = bool(spec["active_cell_reuse"])
        top_k_active_cells = int(spec["top_k_active_cells"])
        top_k_donors = int(spec["top_k_donors"])
        stop_step = int(args.stop_step)

    run_dir.mkdir(parents=True, exist_ok=True)
    if is_stage1 and (run_dir / f"stage1_{stop_step}.pt").is_file() and not args.overwrite:
        print(f"[Native5Hz:stage1] Already completed ({run_dir / f'stage1_{stop_step}.pt'})", flush=True)
        return
    if (not is_stage1) and (run_dir / "encoder_ema.pt").is_file() and not args.overwrite:
        print(f"[Native5Hz:{run_name}] Already completed ({run_dir / 'encoder_ema.pt'})", flush=True)
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    storage_dev = "cuda:0" if (args.gpu_resident and device.type == "cuda") else "cpu"
    pool = D2P4x4DataPool(
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        share_memory=False,
        storage_device=storage_dev,
    )

    seed_everything(args.seed)
    raw_model = Native5HzBehaviorModel(
        active_cell_reuse=active_cell_reuse,
        top_k_active_cells=top_k_active_cells,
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
        s1_ckpt = args.stage1_ckpt if args.stage1_ckpt is not None else (stage1_dir(args.seed) / f"stage1_{args.stage1_steps}.pt")
        start_step, lambda_anchor_calib, anchor_sha = _load_stage1_into_arm(
            raw_model, trainable_params, ema, optimizer, lr_scheduler, Path(s1_ckpt), device
        )

    stop_step = min(stop_step, total_steps)
    seed_everything(args.seed + (0 if is_stage1 else 2000))
    data_rng = np.random.default_rng(args.seed + (10000 if is_stage1 else 20000))

    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    fdyn_params_n = sum(p.numel() for p in raw_model.frame_dyn_head.parameters())
    tot_train_n = sum(p.numel() for p in trainable_params)

    config: Dict[str, Any] = {
        "experiment": "d5_2_native_5hz",
        "stage": args.stage,
        "arm": run_name,
        "reuse_enabled": reuse_enabled,
        "active_cell_reuse": active_cell_reuse if not is_stage1 else False,
        "top_k_active_cells": top_k_active_cells,
        "top_k_donors": top_k_donors,
        "w_frame_dyn": float(args.w_frame_dyn),
        "sampling": "random",
        "strict_video_only": True,
        "seed": int(args.seed),
        "start_step": start_step,
        "stop_step": stop_step,
        "total_steps": total_steps,
        "stage1_end": int(args.stage1_steps),
        "stage2_end": int(STAGE2_END),
        "batch_size_global": int(PRETRAIN_BATCH_SIZE),
        "encoder_params": int(enc_params_n),
        "frame_dyn_aux_params": int(fdyn_params_n),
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
        f"[Native5Hz:{run_name}/s{args.seed}] enc={enc_params_n/1e6:.2f}M (+aux={fdyn_params_n/1e6:.2f}M, tot={tot_train_n/1e6:.2f}M) | "
        f"reuse={reuse_enabled} (K_act={top_k_active_cells}) w_fdyn={args.w_frame_dyn} | "
        f"steps {start_step}->{stop_step}/{total_steps} | E0={anchor_sha or 'pending'} | "
        f"y_rms={config['target_y_rms']:.4f} | {config['device_name']}",
        flush=True,
    )

    is_gpu_pool = pool.storage_device.type == "cuda"

    def _prefetch_batch() -> Dict[str, torch.Tensor]:
        b = pool.gather_rank_batch("random", data_rng, rank=0, world_size=1)
        if device.type == "cuda" and (not is_gpu_pool):
            return {k: v.pin_memory() for k, v in b.items()}
        return b

    prefetch_ex = None if is_gpu_pool else ThreadPoolExecutor(max_workers=1)
    next_fut = None if is_gpu_pool else prefetch_ex.submit(_prefetch_batch)

    eval_steps = {stop_step}
    for st in range(args.eval_every, stop_step + 1, args.eval_every):
        if st > start_step:
            eval_steps.add(st)
    calib_steps = {start_step + 250, start_step + 1000, STAGE2_END + 500} if ((not is_stage1) and reuse_enabled) else set()

    acc_keys = (
        "tot", "lam", "fdyn", "fdyn_r2", "adj_cos", "temp_ratio",
        "reu", "reu_soft", "reu_null", "reu_gain", "reu_r2", "st_w", "anc", "reg",
    )
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    history: List[Dict[str, Any]] = []
    grad_history: List[Dict[str, float]] = []
    t_start = time.monotonic()
    t_win = t_start

    try:
        for step in range(start_step + 1, stop_step + 1):
            sched = get_e37_schedule(
                step,
                mode="lam_reuse" if reuse_enabled else "lam_only",
                stage1_end=int(args.stage1_steps),
                stage2_end=STAGE2_END,
                lambda_anchor=lambda_anchor_calib,
                lambda_reg=LAMBDA_REG,
                lambda_metric=0.0,
            )

            if is_gpu_pool:
                batch_gpu = {
                    k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                    for k, v in pool.gather_rank_batch("random", data_rng, rank=0, world_size=1).items()
                }
            else:
                batch_cpu = next_fut.result()
                if step < stop_step:
                    next_fut = prefetch_ex.submit(_prefetch_batch)
                batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}

            if step in calib_steps and sched.reuse_active:
                lam_new, ginfo = _calibrate_anchor_grad_ratio(raw_model, batch_gpu, sched)
                ginfo["step"] = step
                grad_history.append(ginfo)
                print(
                    f"[Native5Hz:{run_name}] GradCalib @step={step}: reuse_g={ginfo['grad_norm_reuse']:.4f} "
                    f"anc_g={ginfo['grad_norm_anchor_raw']:.4f} -> lambda_anchor={lam_new:.4f}",
                    flush=True,
                )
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

            raw_model.train()
            raw_model.state_encoder_ema.eval()
            raw_model.local_encoder_ema.eval()
            raw_model.anchor_encoder.eval()

            optimizer.zero_grad(set_to_none=True)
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
                w_frame_dyn=float(args.w_frame_dyn),
                use_ddp_gather=False,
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
            acc["fdyn"] += float(out["raw_fdyn"].detach().item())
            acc["fdyn_r2"] += float(out["fdyn_stats"]["frame_dyn_r2"].item())
            acc["adj_cos"] += float(out["fdyn_stats"]["zop_adj_cos"].item())
            acc["temp_ratio"] += float(out["fdyn_stats"]["zop_temp_var_ratio"].item())
            acc["reu"] += float(out["raw_reu"].detach().item())
            acc["reu_soft"] += float(out["reu_stats"]["reuse_soft"].item())
            acc["reu_null"] += float(out["reu_stats"]["reuse_null"].item())
            acc["reu_gain"] += float(out["reu_stats"]["reuse_gain_over_null"].item())
            acc["reu_r2"] += float(out["reu_stats"]["reuse_soft_r2"].item())
            acc["st_w"] += float(out["reu_stats"]["same_task_w_frac"].item())
            acc["anc"] += float(out["raw_anc"].detach().item())
            acc["reg"] += float(out["raw_reg"].detach().item())
            acc_n += 1

            if (step % args.log_every == 0) and (step not in eval_steps):
                dt = max(time.monotonic() - t_win, 1e-6)
                ips = acc_n / dt
                reu_s = (
                    f" reu={acc['reu']/acc_n:.4f} gain={acc['reu_gain']/acc_n:+.4f} "
                    f"r2={acc['reu_r2']/acc_n:.3f} sT_w={acc['st_w']/acc_n:.3f} anc={acc['anc']/acc_n:.4f}"
                    if reuse_enabled
                    else ""
                )
                print(
                    f"[Native5Hz:{run_name}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"tot={acc['tot']/acc_n:.4f} lam={acc['lam']/acc_n:.4f} "
                    f"fdyn_r2={acc['fdyn_r2']/acc_n:.3f} adjCos={acc['adj_cos']/acc_n:.3f} "
                    f"tVarR={acc['temp_ratio']/acc_n:.3f}{reu_s} "
                    f"lr={lr_scheduler.get_last_lr()[0]:.2e} ({time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

            if step in eval_steps:
                train_sec = time.monotonic() - t_win
                ips = acc_n / max(train_sec, 1e-6)
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)

                if is_stage1 and step == stop_step:
                    ema_enc_sd = {k: v.detach().clone() for k, v in raw_model.local_encoder.state_dict().items()}
                    anchor_sha = raw_model.freeze_anchor_from_encoder(ema_enc_sd)
                    y_rms = calibrate_target_y_rms(raw_model, pool, device, seed=38000)
                    config["anchor_e0_sha256"] = anchor_sha
                    config["target_y_rms"] = round(y_rms, 6)
                    atomic_write_json(config, run_dir / "config.json")
                    print(
                        f"[Native5Hz:stage1] Froze Anchor E0 sha={anchor_sha} | target_y_rms={y_rms:.5f}",
                        flush=True,
                    )

                val_m = evaluate_native5hz_validation(raw_model, pool.val_packs, device)
                peak_gb = (
                    torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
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

                gop_c = val_m["pooled_z_op"]
                gop_f = val_m["pooled_z_op_frame"]
                extra_s = ""
                if "mean_reuse_soft_r2" in val_m:
                    extra_s = (
                        f" | reuse_r2={val_m['mean_reuse_soft_r2']:.3f} "
                        f"(null={val_m['mean_reuse_null_r2']:.3f}, shuf={val_m['mean_reuse_shuf_r2']:.3f}, "
                        f"gain={val_m['mean_reuse_gain_over_null']:+.4f}, shufDrop={val_m['mean_donor_shuffle_r2_drop']:+.3f})"
                    )
                print(
                    f"[Native5Hz Val:{run_name}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"z_op(eRank_c={gop_c['erank_tok']}, eRank_f={gop_f['erank_tok']}, std={gop_f['std_mean']}) "
                    f"fdyn_r2={val_m['mean_frame_dyn_r2']:.3f} adjCos={val_m['mean_zop_adj_cos']:.3f} "
                    f"tVarR={val_m['mean_zop_temp_var_ratio']:.3f}{extra_s} VRAM={peak_gb:.1f}GiB",
                    flush=True,
                )

                if step == stop_step:
                    _save_native5hz_encoder_ema(raw_model, config, step, val_m, run_dir / "encoder_ema.pt")

                for p, b in zip(trainable_params, backup):
                    p.data.copy_(b)

                if is_stage1 and step == stop_step:
                    _save_full_ckpt(
                        raw_model, ema, optimizer, lr_scheduler, config, step, val_m,
                        {"lambda_anchor_calib": lambda_anchor_calib},
                        run_dir / f"stage1_{step}.pt",
                    )
                elif not is_stage1:
                    _save_full_ckpt(
                        raw_model, ema, optimizer, lr_scheduler, config, step, val_m,
                        {"lambda_anchor_calib": lambda_anchor_calib},
                        run_dir / "latest_full.pt",
                    )
                    cur_sha = module_sha256(raw_model.anchor_encoder)
                    assert cur_sha == anchor_sha, f"Anchor E0 drifted! {cur_sha} != {anchor_sha}"

                atomic_write_json(
                    {"config": config, "history": history, "grad_calibration": grad_history},
                    run_dir / "metrics.json",
                )
                acc = {k: 0.0 for k in acc_keys}
                acc_n = 0
                t_win = time.monotonic()
    finally:
        if prefetch_ex is not None:
            prefetch_ex.shutdown(wait=False)

    # Free pretrain pool before cache export to keep VRAM/RAM clean
    del raw_model, optimizer, ema, pool
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if (not is_stage1) and args.export_after:
        export_stats = {}
        for bm in ("combination", "chain"):
            export_stats[bm] = export_native5hz_cache(
                args.arm, bm, seed=args.seed, device=device, p4x4_cache_dir=args.p4x4_cache_dir, overwrite=True
            )
        atomic_write_json(export_stats, run_dir / "export_stats.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=str, required=True, choices=("stage1", "variant", "export"))
    p.add_argument("--arm", type=str, default=None, choices=tuple(NATIVE5HZ_ARMS.keys()))
    p.add_argument("--benchmark", type=str, default="combination", choices=("combination", "chain", "both"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--stage1-steps", type=int, default=STAGE1_END)
    p.add_argument("--stop-step", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--stage1-ckpt", type=Path, default=None)
    p.add_argument("--lr", type=float, default=PRETRAIN_LR)
    p.add_argument("--weight-decay", type=float, default=PRETRAIN_WEIGHT_DECAY)
    p.add_argument("--ema-decay", type=float, default=PRETRAIN_EMA_DECAY)
    p.add_argument("--grad-clip", type=float, default=PRETRAIN_GRAD_CLIP)
    p.add_argument("--w-frame-dyn", type=float, default=LAMBDA_FRAME_DYN)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--gpu-resident", action="store_true", default=True)
    p.add_argument("--no-gpu-resident", dest="gpu_resident", action="store_false")
    p.add_argument("--export-after", action="store_true", default=True)
    p.add_argument("--no-export-after", dest="export_after", action="store_false")
    p.add_argument("--p4x4-cache-dir", type=Path, default=DINOV2_P4X4_CACHE_DIR)
    p.add_argument("--s4-cache-dir", type=Path, default=DINOV2_S4_CACHE_DIR)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.stage == "export":
        ensure_native5hz_dirs()
        assert args.arm is not None
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        bms = ("combination", "chain") if args.benchmark == "both" else (args.benchmark,)
        for bm in bms:
            export_native5hz_cache(
                args.arm, bm, seed=args.seed, device=device, p4x4_cache_dir=args.p4x4_cache_dir, overwrite=args.overwrite
            )
        return

    run_pretrain(args)


if __name__ == "__main__":
    main()
