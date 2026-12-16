#!/usr/bin/env python3
"""D3 Pretrainer: Active-Cell Reuse & StructCode FSQ branching from D2 Stage-1 Bootstrap.

Loads the exact D2 Stage-1 Bootstrap (`exp_d/d2/outputs/pretrain/stage1_shared/seed42/stage1_4000.pt`,
frozen Anchor E0 sha=7da3f4dfc0de06bb) and trains `4,000 -> 16,000` steps with random sampling,
Global Router (K=16), zero task/action labels, zero metric loss.

Variants:
  - `d3_cell_reuse`  : Active Cell Reuse ON,  StructCode OFF
  - `d3_struct_code` : Active Cell Reuse OFF, StructCode ON
  - `d3_full`        : Active Cell Reuse ON,  StructCode ON
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
from exp_d.d2.data import D2P4x4DataPool
from exp_d.d2.model import module_sha256
from exp_d.d2.pretrain import _compute_token_geom

from exp_d.d3 import (
    ANCHOR_GRAD_RATIO_TARGET,
    BG_SALIENCY_FLOOR,
    CHUNK_FRAMES_S4,
    D2_STAGE1_CKPT,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    FSQ_LEVELS,
    FULL_PRETRAIN_STEPS,
    GEOM_DIM,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_LR,
    PRETRAIN_WARMUP_PROPORTION,
    PRETRAIN_WEIGHT_DECAY,
    PROTO_DIM,
    STAGE1_END,
    STAGE2_END,
    STATE_DIM,
    STATIC_ALPHA,
    TOP_K_ACTIVE_CELLS,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d3.model import (
    D3BehaviorModel,
    D3FrozenBehaviorEncoder,
    compute_self_supervised_saliency,
    load_frozen_d3_encoder,
)


def _save_d3_encoder_ema(
    raw_model: D3BehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_metrics: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "encoder_state_dict": raw_model.local_encoder.state_dict(),
        "config": config,
        "step": int(step),
        "val_metrics": val_metrics,
        "target_y_rms": float(raw_model.target_y_rms.item()),
        "anchor_e0_sha256": module_sha256(raw_model.anchor_encoder),
    }
    if raw_model.struct_code and raw_model.struct_bottleneck is not None:
        payload["struct_bottleneck_state_dict"] = raw_model.struct_bottleneck.state_dict()
    if raw_model.active_cell_reuse:
        payload["anchor_encoder_state_dict"] = raw_model.anchor_encoder.state_dict()
    atomic_torch_save(payload, out_path)


def _save_full_ckpt(
    raw_model: D3BehaviorModel,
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


def _load_d2_stage1_into_d3(
    raw_model: D3BehaviorModel,
    trainable_params: List[nn.Parameter],
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    stage1_ckpt: Path,
    device: torch.device,
) -> Tuple[int, float, str]:
    """Load D2 Stage-1 Bootstrap into D3BehaviorModel with continuous encoder/LAM EMA & optimizer."""
    assert stage1_ckpt.is_file(), f"Missing D2 Stage-1 ckpt: {stage1_ckpt}"
    pl = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    src_sd = pl["model"]

    # Exclude D2 reuse_module.* (replaced by D3CellReuseModule / D3StructChunkReuseModule)
    filtered_sd = {k: v for k, v in src_sd.items() if not k.startswith("reuse_module.")}
    incomp = raw_model.load_state_dict(filtered_sd, strict=False)
    for k in incomp.missing_keys:
        assert k.startswith(("reuse_module.", "struct_bottleneck.", "struct_bottleneck_ema.")), (
            f"Unexpected missing key loading Stage-1: {k}"
        )
    assert not incomp.unexpected_keys, f"Unexpected keys loading Stage-1: {incomp.unexpected_keys}"

    for p in raw_model.anchor_encoder.parameters():
        p.requires_grad_(False)
    raw_model.anchor_encoder.eval()
    assert bool(raw_model.anchor_frozen_ready.item()), "Stage-1 ckpt missing frozen Anchor E0!"
    anchor_sha = module_sha256(raw_model.anchor_encoder)

    # Restore EMA shadow & optimizer state for shared encoder/LAM/anchor_proj params
    # Identify shared params by ordering in D2BehaviorModel (before reuse_module/struct_bottleneck)
    d2_shared_names = [
        n
        for n, p in raw_model.named_parameters()
        if p.requires_grad and not n.startswith(("reuse_module.", "struct_bottleneck."))
    ]
    d2_shared_set = set(d2_shared_names)
    src_ema_shadow = pl["ema"]["shadow_params"]
    # In D2, trainable_params were ordered: local_encoder, state_encoder, lam_*, reuse_module, anchor_proj
    # Map by parameter shape/name from src_sd for exactness:
    src_opt_state = pl["optimizer"]["state"]
    src_param_groups = pl["optimizer"]["param_groups"][0]["params"]

    # Build ordered list of D2 trainable parameter names from src_sd
    # Note: in D2, trainable params are all non-ema/non-anchor params in model.named_parameters()
    d2_trainable_keys = [
        k
        for k in src_sd.keys()
        if not k.startswith(("state_encoder_ema.", "local_encoder_ema.", "anchor_encoder."))
        and k in dict(raw_model.named_parameters()) or k.startswith("reuse_module.")
    ]
    # Filter to actual Parameters (exclude buffers like anchor_frozen_ready, target_y_rms, and non-param buffers)
    # Safer: match via a temporary D2BehaviorModel's named_parameters()
    from exp_d.d2.model import D2BehaviorModel

    tmp_d2 = D2BehaviorModel()
    d2_names = [n for n, p in tmp_d2.named_parameters() if p.requires_grad]
    del tmp_d2
    assert len(d2_names) == len(src_ema_shadow), (
        f"D2 EMA len mismatch: {len(d2_names)} vs {len(src_ema_shadow)}"
    )
    d2_ema_by_name = {n: s for n, s in zip(d2_names, src_ema_shadow)}
    d2_opt_by_name = {}
    for idx, pid in enumerate(src_param_groups):
        if pid in src_opt_state:
            d2_opt_by_name[d2_names[idx]] = src_opt_state[pid]

    d3_names = [n for n, p in raw_model.named_parameters() if p.requires_grad]
    assert len(d3_names) == len(trainable_params)
    for idx, (name, p) in enumerate(zip(d3_names, trainable_params)):
        if name in d2_shared_set and name in d2_ema_by_name:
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


@torch.inference_mode()
def evaluate_d3_validation(
    raw_model: D3BehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    raw_model.eval()
    per_bm: Dict[str, Any] = {}
    all_zop: List[torch.Tensor] = []
    all_zctx: List[torch.Tensor] = []
    all_codes: List[torch.Tensor] = []

    for bm, pack in val_packs.items():
        cc = pack["clip_curr"].to(device).float()
        cf = pack["clip_fut"].to(device).float()
        ep = pack["ep_ids"].to(device)
        tid = pack["task_ids"].to(device)
        N = cc.shape[0]

        zctx_l, zop_l, zproto_l, zgeom_l, ctx_l, tgt_l, code_l = [], [], [], [], [], [], []
        for s in range(0, N, 128):
            e = min(s + 128, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_raw = raw_model.encode_local_behavior(cc[s:e])
            b_t, zp, zg, cidx = raw_model.apply_struct_code(b_raw)
            zctx_l.append(raw_model.extract_z_ctx(b_t).float())
            zop_l.append(raw_model.extract_z_op(b_t).float())
            if zp is not None:
                zproto_l.append(zp.float())
            if zg is not None:
                zgeom_l.append(zg.float())
            if cidx is not None:
                code_l.append(cidx)
            anc_b = raw_model.encode_e38b_anchor_signals(cc[s:e], None, cf[s:e], None)
            ctx_l.append(anc_b["ctx_reuse"])
            tgt_l.append(anc_b["tgt_reuse"])

        Z_ctx = torch.cat(zctx_l, dim=0)
        Z_op = torch.cat(zop_l, dim=0)
        CTX = torch.cat(ctx_l, dim=0)
        TGT = torch.cat(tgt_l, dim=0)

        bm_stat: Dict[str, Any] = {
            "z_op": _compute_token_geom(Z_op),
            "z_ctx": _compute_token_geom(Z_ctx),
        }

        if raw_model.struct_code:
            Z_proto = torch.cat(zproto_l, dim=0)
            Z_geom = torch.cat(zgeom_l, dim=0)
            codes = torch.cat(code_l, dim=0)
            all_codes.append(codes)
            bm_stat["z_proto"] = _compute_token_geom(Z_proto)
            bm_stat["z_geom"] = _compute_token_geom(Z_geom)
            assert raw_model.struct_bottleneck is not None
            bm_stat["fsq"] = raw_model.struct_bottleneck.fsq.compute_code_stats(codes)

        if raw_model.active_cell_reuse:
            gate, top_idx, _, _ = compute_self_supervised_saliency(
                TGT, top_k=raw_model.top_k_active_cells, bg_floor=BG_SALIENCY_FLOOR
            )
            K_act = top_idx.shape[1]
            if raw_model.struct_code:
                zr = (Z_proto * gate.unsqueeze(-1)).gather(
                    1, top_idx[..., None].expand(N, K_act, PROTO_DIM)
                ).reshape(N * K_act, PROTO_DIM)
                zg_c = (Z_geom * gate.unsqueeze(-1)).gather(
                    1, top_idx[..., None].expand(N, K_act, GEOM_DIM)
                ).reshape(N * K_act, GEOM_DIM)
            else:
                zr = (Z_op * gate.unsqueeze(-1)).gather(
                    1, top_idx[..., None].expand(N, K_act, OP_DIM)
                ).reshape(N * K_act, OP_DIM)
                zg_c = None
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
            pred_soft = raw_model.reuse_module.forward_pred(ctx_c, z_soft, cell_id, zg_c)
            pred_t1 = raw_model.reuse_module.forward_pred(ctx_c, z_t1, cell_id, zg_c)
            pred_null = raw_model.reuse_module.forward_pred(ctx_c, torch.zeros_like(zr), cell_id, zg_c)
            pred_self = raw_model.reuse_module.forward_pred(ctx_c, zr, cell_id, zg_c)

            var_t = (tgt_c - tgt_c.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            soft_r2 = float(1.0 - (pred_soft - tgt_c).square().mean().item() / var_t.item())
            t1_r2 = float(1.0 - (pred_t1 - tgt_c).square().mean().item() / var_t.item())
            null_r2 = float(1.0 - (pred_null - tgt_c).square().mean().item() / var_t.item())
            self_r2 = float(1.0 - (pred_self - tgt_c).square().mean().item() / var_t.item())
            l_soft = float(raw_model.reuse_module.per_cell_pred_loss(pred_soft, tgt_c).mean().item())
            l_null = float(raw_model.reuse_module.per_cell_pred_loss(pred_null, tgt_c).mean().item())
            st_mat = (tid_c[:, None] == tid_c[None, :]).float()
            same_task_w = float((W * st_mat).sum(dim=-1).mean().item())
            cross_pos_t1 = float(((cell_id % 16) != (cell_id[top1_idx] % 16)).float().mean().item())
            same_cam_t1 = float(((cell_id // 16) == (cell_id[top1_idx] // 16)).float().mean().item())
            bm_stat.update(
                {
                    "cross_pos_top1_frac": round(cross_pos_t1, 4),
                    "same_cam_top1_frac": round(same_cam_t1, 4),
                }
            )
        else:
            W, _, _, _, top1_idx = raw_model.reuse_module.compute_relation_weights(
                Z_proto, Z_proto, ep, ep
            )
            z_soft = torch.einsum("bn,nsd->bsd", W, Z_proto)
            z_t1 = Z_proto[top1_idx]
            pred_soft = raw_model.reuse_module.forward_pred(CTX, Z_geom, z_soft)
            pred_t1 = raw_model.reuse_module.forward_pred(CTX, Z_geom, z_t1)
            pred_null = raw_model.reuse_module.forward_pred(CTX, Z_geom, torch.zeros_like(Z_proto))
            pred_self = raw_model.reuse_module.forward_pred(CTX, Z_geom, Z_proto)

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

    bms = list(val_packs.keys())
    out: Dict[str, Any] = {
        "per_benchmark": per_bm,
        "pooled_z_op": _compute_token_geom(torch.cat(all_zop, dim=0)),
        "pooled_z_ctx": _compute_token_geom(torch.cat(all_zctx, dim=0)),
        "mean_reuse_soft_r2": round(float(np.mean([per_bm[b]["reuse_soft_r2"] for b in bms])), 4),
        "mean_reuse_null_r2": round(float(np.mean([per_bm[b]["reuse_null_r2"] for b in bms])), 4),
        "mean_reuse_gain_over_null": round(
            float(np.mean([per_bm[b]["reuse_gain_over_null"] for b in bms])), 5
        ),
    }
    if all_codes and raw_model.struct_bottleneck is not None:
        out["pooled_fsq"] = raw_model.struct_bottleneck.fsq.compute_code_stats(torch.cat(all_codes, dim=0))
    return out


def _calibrate_anchor_grad_ratio(
    raw_model: D3BehaviorModel,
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
    if raw_model.struct_bottleneck_ema is not None:
        raw_model.struct_bottleneck_ema.eval()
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
    encoder: D3FrozenBehaviorEncoder,
    out_path: Path,
    device: torch.device,
    *,
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    encoder.eval().to(device)

    needed_recs: Dict[int, Dict[str, Any]] = {}
    bm_counts: Dict[str, int] = {}
    for bm in ("combination", "chain"):
        bm_meta = load_benchmark_metadata_and_actions(bm)
        ep_base = int(bm_meta["ep_id_base"])
        idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, s4_cache_dir=s4_cache_dir, benchmark=bm)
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
        f"[D3Export] Saved {out_path.name} ({total_chunks:,} chunks, {gb:.2f} GB FP16, "
        f"eps={bm_counts}) in {dt:.1f}s",
        flush=True,
    )
    return {"total_chunks": total_chunks, "size_gb": round(gb, 3), "bm_counts": bm_counts, "sec": round(dt, 1)}


def train_variant(args: argparse.Namespace) -> None:
    ensure_dirs()
    spec = VARIANT_SPECS[args.variant]
    active_cell_reuse = bool(spec["active_cell_reuse"])
    struct_code = bool(spec["struct_code"])
    top_k_donors = int(spec["top_k_donors"])
    top_k_active_cells = int(spec["top_k_active_cells"])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    storage_dev = "cuda:0" if (args.gpu_resident and device.type == "cuda") else "cpu"
    pool = D2P4x4DataPool(
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        share_memory=False,
        storage_device=storage_dev,
    )

    run_dir = variant_pretrain_dir(args.variant, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    raw_model = D3BehaviorModel(
        active_cell_reuse=active_cell_reuse,
        struct_code=struct_code,
        top_k_active_cells=top_k_active_cells,
        fsq_levels=FSQ_LEVELS,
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

    start_step, lambda_anchor_calib, anchor_sha = _load_d2_stage1_into_d3(
        raw_model, trainable_params, ema, optimizer, lr_scheduler, Path(args.stage1_ckpt), device
    )
    stop_step = min(int(args.stop_step), total_steps)

    seed_everything(args.seed + 2000)
    data_rng = np.random.default_rng(args.seed + 20000)

    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    tot_train_n = sum(p.numel() for p in trainable_params)

    config: Dict[str, Any] = {
        "experiment": "d3_factorized_spatial_interaction_reuse",
        "variant": str(args.variant),
        "label": spec["label"],
        "active_cell_reuse": active_cell_reuse,
        "struct_code": struct_code,
        "top_k_active_cells": top_k_active_cells,
        "fsq_levels": list(FSQ_LEVELS),
        "sampling": "random",
        "top_k_donors": top_k_donors,
        "global_router_only": True,
        "hard_task_mask": False,
        "metric_loss_enabled": False,
        "dynamic_input_enabled": False,
        "uses_clip_e0": False,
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
        f"[D3:{args.variant}/s{args.seed}] enc={enc_params_n/1e6:.2f}M tot={tot_train_n/1e6:.2f}M | "
        f"cell_reuse={active_cell_reuse} (K_act={top_k_active_cells}) struct_code={struct_code} | "
        f"steps {start_step}->{stop_step}/{total_steps} | E0={anchor_sha} | y_rms={config['target_y_rms']:.4f} | "
        f"{config['device_name']}",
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
    calib_steps = {start_step + 250, start_step + 1000, STAGE2_END + 500}

    acc_keys = ("tot", "lam", "reu", "reu_soft", "reu_null", "reu_gain", "reu_r2", "st_w", "anc", "reg")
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
                    f"[D3:{args.variant}] GradCalib @step={step}: reuse_g={ginfo['grad_norm_reuse']:.4f} "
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
            if raw_model.struct_bottleneck_ema is not None:
                raw_model.struct_bottleneck_ema.eval()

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
                fsq_s = ""
                if out["fsq_stats"]:
                    fsq_s = (
                        f" fsq_u={out['fsq_stats']['fsq_code_usage']*100:.1f}%"
                        f"(ppl={out['fsq_stats']['fsq_perplexity']:.0f})"
                    )
                print(
                    f"[D3:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"tot={acc['tot']/acc_n:.4f} lam={acc['lam']/acc_n:.4f} "
                    f"reu={acc['reu']/acc_n:.4f} gain={acc['reu_gain']/acc_n:+.4f} "
                    f"r2={acc['reu_r2']/acc_n:.3f} sT_w={acc['st_w']/acc_n:.3f}{fsq_s} "
                    f"anc={acc['anc']/acc_n:.4f} lr={lr_scheduler.get_last_lr()[0]:.2e} "
                    f"({time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

            if step in eval_steps:
                train_sec = time.monotonic() - t_win
                ips = acc_n / max(train_sec, 1e-6)
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)

                val_m = evaluate_d3_validation(raw_model, pool.val_packs, device)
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
                fsq_val_s = ""
                if "pooled_fsq" in val_m:
                    pf = val_m["pooled_fsq"]
                    fsq_val_s = f" | fsq_use={pf['fsq_code_usage']*100:.1f}% ppl={pf['fsq_perplexity']:.1f}"
                print(
                    f"[D3 Val:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"z_op(eRank_tok={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) "
                    f"z_ctx(eRank_tok={gctx['erank_tok']}, std={gctx['std_mean']}) | "
                    f"val_r2={val_m['mean_reuse_soft_r2']:.3f} "
                    f"(null={val_m['mean_reuse_null_r2']:.3f}, gain={val_m['mean_reuse_gain_over_null']:+.4f})"
                    f"{fsq_val_s} VRAM={peak_gb:.1f}GiB",
                    flush=True,
                )

                if step == stop_step:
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
                acc = {k: 0.0 for k in acc_keys}
                acc_n = 0
                t_win = time.monotonic()

        if not args.skip_export:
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
    p = argparse.ArgumentParser(description="D3 Pretrainer (4K->16K from D2 Stage-1 Bootstrap)")
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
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
    return p.parse_args()


if __name__ == "__main__":
    train_variant(parse_args())
