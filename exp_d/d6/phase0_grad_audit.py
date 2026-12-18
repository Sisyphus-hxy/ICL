#!/usr/bin/env python3
"""D6 Phase 0 (Items 1 & 2): Computation Graph Audit & Per-Cell Gradient Conflict Diagnostics.

Runs strictly on the frozen existing `d3_cell_reuse` 16K checkpoint (zero retraining):
  1. Audits the exact computation graph of `D3BehaviorModel(active_cell_reuse=True, struct_code=False)`
     and verifies bit-exact gradient path decomposition on `z_op (B, 32, 384)`:
       - `g_self` (`∇_{z_op} L_LAM`) decomposed into `dyn_full`, `dyn_op`, `future`, `vic_l2`
         (and verifies `l_state` and `l_rev` have zero gradient wrt forward `z_op`).
       - `g_reuse` (`∇_{z_op} L_reuse`) decomposed into:
           * `g_reuse_payload` (`0.80 * l_soft + 0.40 * l_top1` through donor payload `z_payload`)
           * `g_reuse_router_q` (through `q_proj(z_local)` -> `W, W_st, l_bal`)
           * `g_reuse_router_k` (through `k_proj(z_global)` -> `W, W_st, l_bal`)
         and verifies that all 24 background cells receive IDENTICALLY ZERO `L_reuse` gradient.
       - `g_anchor` (`∇_{z_op} L_anchor`) and `g_reg` (`∇_{z_op} L_reg`).
  2. Computes per-cell statistics of `g_self` vs `g_reuse_payload`, `g_reuse_total`, `g_reuse_router`,
     and `g_anchor`:
       - cosine similarity (mean / median / quantiles)
       - conflict fraction `P(dot < 0)` and conditional negative cosine
       - gradient norm ratios (both raw unweighted and Stage-3 weighted `w_lam=0.1, w_reuse=1.0`)
       - conflict-projection retention `||g_proj|| / ||g_reuse_payload||`
       - sliced by:
           * Active Top-8 cells vs Background 24 cells (and Top-1 vs Top-2..8)
           * Donor in-degree bins (unselected / low / medium / high hub donors)
           * 4 macro stages (`approach`, `grasp`, `carry`, `release`) + 7 fine stages (`closed_sign=+1`)
           * Combination `BiB (套碗)` vs `Non-BiB (非套碗)` (overall and × 4 stages)
           * Benchmark (`chain` vs `combination`)
     on BOTH real training-distribution mixed batches (`176 Chain + 80 Combo = 256`) and
     Combination-stratified batches (`256 Combo` balanced BiB/Non-BiB).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHAIN_CLIPS_PER_BATCH,
    CHUNK_FRAMES_S4,
    COMBO_CLIPS_PER_BATCH,
    CTX_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d3 import BG_SALIENCY_FLOOR, CELL_TOP_K_DONORS, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import D3BehaviorModel, compute_self_supervised_saliency
from exp_d.d4_4.stage_audit import STAGE7_NAMES, classify_kinematic_stage_and_grip
from exp_d.d6 import BASELINE_MODELS, D6_PHASE0_DIR, ensure_dirs

MACRO_STAGE_NAMES = ("approach", "grasp", "carry", "release", "retreat")


def stage7_to_macro(ms7: np.ndarray) -> np.ndarray:
    """Map 7-class corrected LIBERO `manip_stage_7` to 5 macro stages:
      0: approach (0)
      1: grasp (1)
      2: carry (2_lift_up, 3_transport_closed, 4_place_down)
      3: release (5_release_open)
      4: retreat (6_retreat_up)
    """
    out = np.zeros_like(ms7)
    out[ms7 == 0] = 0
    out[ms7 == 1] = 1
    out[(ms7 == 2) | (ms7 == 3) | (ms7 == 4)] = 2
    out[ms7 == 5] = 3
    out[ms7 == 6] = 4
    return out


class LabeledDiagnosticPool:
    """Loads s5+val episodes with exact 4x4 DINO features + 10D actions for offline diagnostic slicing.

    NOTE: Stage and BiB labels are strictly offline diagnostic annotations; never fed to the model.
    """

    def __init__(self, device: torch.device):
        t0 = time.monotonic()
        self.device = device
        self.data: Dict[str, Dict[str, Any]] = {}

        for bm in ("chain", "combination"):
            bm_meta = load_benchmark_metadata_and_actions(bm)
            ep_base = int(bm_meta["ep_id_base"])
            acts = bm_meta["actions_10d_strict"]
            offs = bm_meta["act_offsets"]
            lens_raw = bm_meta["ep_lengths"]
            eps = bm_meta["episodes"]
            idx = P4x4ShardIndex(
                p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
                s4_cache_dir=DINOV2_S4_CACHE_DIR,
                benchmark=bm,
            )

            valid_local = sorted(set(bm_meta["s5_local_eps"]) | set(bm_meta["val_local_eps"]))
            keep_gids: List[int] = []
            ep_info: Dict[int, Dict[str, Any]] = {}
            for ei in valid_local:
                gid = ep_base + int(ei)
                if gid not in idx.records_by_gid:
                    continue
                rec = idx.records_by_gid[gid]
                s4_ln = int(rec["length"])
                if s4_ln < CHUNK_FRAMES_S4 + 1:
                    continue
                ao, al = int(offs[ei]), int(lens_raw[ei])
                a_ep = acts[ao : ao + al]
                if al < 20 or np.isnan(a_ep).any():
                    continue
                task = str(eps[ei]["task"])
                is_bib = bool(bm == "combination" and ("_and_place_it_in_the_black_bowl" in task))
                keep_gids.append(gid)
                ep_info[gid] = {
                    "gid": gid,
                    "local_ei": int(ei),
                    "s4_len": s4_ln,
                    "raw_len": al,
                    "act_off": ao,
                    "task": task,
                    "is_bib": is_bib,
                    "split": str(rec["split"]),
                }

            # Load compact FP16 features onto CPU (only ~4.5 GB total for s5+val!)
            feats_cpu, loc_gid = idx.load_episodes_to_gpu(keep_gids, device=torch.device("cpu"))
            gids_arr = np.array(keep_gids, dtype=np.int64)
            s4_offs = np.array([loc_gid[g][0] for g in keep_gids], dtype=np.int64)
            s4_lens = np.array([loc_gid[g][1] for g in keep_gids], dtype=np.int64)
            is_bib_arr = np.array([ep_info[g]["is_bib"] for g in keep_gids], dtype=np.bool_)
            act_offs_arr = np.array([ep_info[g]["act_off"] for g in keep_gids], dtype=np.int64)
            raw_lens_arr = np.array([ep_info[g]["raw_len"] for g in keep_gids], dtype=np.int64)

            self.data[bm] = {
                "feats": feats_cpu,  # (T_s4, 2, 16, 768) fp16 on CPU
                "gids": gids_arr,
                "s4_offs": s4_offs,
                "s4_lens": s4_lens,
                "is_bib": is_bib_arr,
                "act_offs": act_offs_arr,
                "raw_lens": raw_lens_arr,
                "acts": acts,
                "ep_info": ep_info,
            }
        print(
            f"[Phase0Pool] Ready in {time.monotonic()-t0:.1f}s | "
            f"chain={len(self.data['chain']['gids'])} eps, "
            f"combo={len(self.data['combination']['gids'])} eps "
            f"(BiB={int(self.data['combination']['is_bib'].sum())}, "
            f"NonBiB={int((~self.data['combination']['is_bib']).sum())})",
            flush=True,
        )

    def sample_batch(
        self,
        rng: np.random.Generator,
        *,
        mode: str = "train_mix",
        batch_size: int = 256,
    ) -> Dict[str, Any]:
        """Sample a B=256 batch with exact offline stage7/macro-stage/BiB annotations."""
        assert mode in ("train_mix", "combo_balanced")
        parts_cc, parts_cf, parts_cn = [], [], []
        parts_ep, parts_bm, parts_bib, parts_dpos, parts_grip = [], [], [], [], []

        if mode == "train_mix":
            specs = [("chain", CHAIN_CLIPS_PER_BATCH, None), ("combination", COMBO_CLIPS_PER_BATCH, None)]
        else:
            # 128 BiB + 128 Non-BiB from combination (with replacement if BiB eps < 128, distinct start frames)
            specs = [("combination", batch_size // 2, True), ("combination", batch_size - batch_size // 2, False)]

        step_s4 = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)[None, :]
        step_raw = np.arange(CHUNK_FRAMES_S4 * TEMPORAL_STRIDE_S4, dtype=np.int64)[None, :]

        for bm, n_clips, bib_filter in specs:
            d = self.data[bm]
            if bib_filter is None:
                cand_idx = np.arange(len(d["gids"]), dtype=np.int64)
            else:
                cand_idx = np.where(d["is_bib"] == bool(bib_filter))[0]
            replace = len(cand_idx) < n_clips
            sel = rng.choice(cand_idx, size=n_clips, replace=replace)

            s4_offs = d["s4_offs"][sel]
            s4_lens = d["s4_lens"][sel]
            gids = d["gids"][sel]
            is_bib = d["is_bib"][sel]
            act_offs = d["act_offs"][sel]
            raw_lens = d["raw_lens"][sel]

            # Exact D2 _sample_s4_triplets logic
            max_curr = np.maximum(s4_lens - CHUNK_FRAMES_S4 - 1, 0)
            k_curr = (rng.random(n_clips) * (max_curr + 1)).astype(np.int64)
            k_fut = np.minimum(k_curr + CHUNK_FRAMES_S4, np.maximum(s4_lens - 1, 0))
            max_any = np.maximum(s4_lens - CHUNK_FRAMES_S4, 0)
            k_neg = (rng.random(n_clips) * (max_any + 1)).astype(np.int64)
            too_close = np.abs(k_neg - k_curr) < CHUNK_FRAMES_S4
            if too_close.any():
                alt = (k_curr + np.maximum(s4_lens // 2, CHUNK_FRAMES_S4)) % np.maximum(max_any + 1, 1)
                k_neg = np.where(too_close, alt, k_neg)

            def _gather(starts: np.ndarray) -> torch.Tensor:
                safe = np.minimum(starts[:, None] + step_s4, np.maximum(s4_lens - 1, 0)[:, None])
                flat = torch.from_numpy((s4_offs[:, None] + safe).reshape(-1))
                return d["feats"][flat].reshape(n_clips, CHUNK_FRAMES_S4, 2, 16, 768)

            parts_cc.append(_gather(k_curr))
            parts_cf.append(_gather(k_fut))
            parts_cn.append(_gather(k_neg))
            parts_ep.append(gids)
            parts_bm.append(np.full((n_clips,), 0 if bm == "chain" else 1, dtype=np.int64))
            parts_bib.append(is_bib.astype(np.int64))

            # Raw 16-frame kinematics aligned with k_curr * 4
            r0 = k_curr * TEMPORAL_STRIDE_S4
            r_idx = np.minimum(r0[:, None] + step_raw, np.maximum(raw_lens - 1, 0)[:, None])
            a_win = d["acts"][act_offs[:, None] + r_idx]  # (n_clips, 16, 10)
            parts_dpos.append(a_win[:, :, :3])
            parts_grip.append(a_win[:, :, 9])

        cc = torch.cat(parts_cc, dim=0)
        cf = torch.cat(parts_cf, dim=0)
        cn = torch.cat(parts_cn, dim=0)
        ep = np.concatenate(parts_ep, axis=0)
        bm_id = np.concatenate(parts_bm, axis=0)
        bib = np.concatenate(parts_bib, axis=0)
        dpos = np.concatenate(parts_dpos, axis=0)
        grip = np.concatenate(parts_grip, axis=0)

        perm = rng.permutation(len(ep))
        cc, cf, cn = cc[perm], cf[perm], cn[perm]
        ep, bm_id, bib, dpos, grip = ep[perm], bm_id[perm], bib[perm], dpos[perm], grip[perm]

        _, _, ms6, ms7 = classify_kinematic_stage_and_grip(dpos, grip, closed_sign=+1)
        macro = stage7_to_macro(ms7)

        return {
            "clip_curr": cc.to(self.device, non_blocking=True),
            "clip_fut": cf.to(self.device, non_blocking=True),
            "clip_neg": cn.to(self.device, non_blocking=True),
            "ep_ids": torch.from_numpy(ep).to(self.device),
            "bm_id": bm_id,        # 0=chain, 1=combination
            "is_bib": bib,         # 1=combo BiB, 0=non-BiB
            "stage6": ms6,
            "stage7": ms7,
            "macro_stage": macro,  # 0=approach, 1=grasp, 2=carry, 3=release, 4=retreat
        }


def compute_decomposed_grads_on_batch(
    model: D3BehaviorModel,
    batch: Dict[str, Any],
    *,
    w_lam: float = 0.1,
    w_reuse: float = 1.0,
    w_anchor: float = 0.4517,
    w_reg: float = 0.05,
    reuse_self_weight: float = 0.0,
    verify_additivity: bool = False,
) -> Dict[str, Any]:
    """Compute exact per-cell gradients wrt `z_op (B, 32, 384)` from every loss & sub-path."""
    model.eval()  # deterministic (no dropout noise between additivity checks); weights identical
    cc = batch["clip_curr"]
    cf = batch["clip_fut"]
    cn = batch["clip_neg"]
    ep = batch["ep_ids"]
    B = cc.shape[0]
    K_act = model.top_k_active_cells

    # 1. Single encoder forward
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            b_raw_det = model.encode_local_behavior(cc, None)
        anc = model.encode_e38b_anchor_signals(cc, None, cf, None)
        z0_local = anc["z0_curr"]
        ctx_local = anc["ctx_reuse"]
        tgt_local = anc["tgt_reuse"]
        gate, top_idx, is_top, s_norm = compute_self_supervised_saliency(
            tgt_local, top_k=K_act, bg_floor=BG_SALIENCY_FLOOR
        )

    z_ctx_det = b_raw_det[:, :, :CTX_DIM].float().detach()
    z_op = b_raw_det[:, :, CTX_DIM:].float().detach().requires_grad_(True)
    b_curr = torch.cat([z_ctx_det, z_op], dim=-1)

    # 2. LAM loss & exact sub-term gradients wrt z_op
    raw_lam, lam_stats = model.compute_lam_loss(b_curr, cc, None, cf, None, cn, None, n_rev=48)
    g_lam_full = torch.autograd.grad(raw_lam, z_op, retain_graph=True)[0].detach()

    # Also decompose LAM sub-terms (dyn_full, dyn_op+future, vic+l2)
    z_op2 = b_raw_det[:, :, CTX_DIM:].float().detach().requires_grad_(True)
    b_curr2 = torch.cat([z_ctx_det, z_op2], dim=-1)
    # Recompute exact LAM dynamics components without VICReg/L2 using exact same EMA targets
    with torch.no_grad():
        frames_5 = torch.cat([cc, cf[:, :1]], dim=1)
        s_ema_5 = model.state_encoder_ema(frames_5)
        s_neg_ema = model.state_encoder_ema(cn[:, 1])
        s_neg_n = F.normalize(s_neg_ema, dim=-1, eps=1e-6)
        s0 = s_ema_5[:, 0]
        s_steps = s_ema_5[:, 1:5]
        ds_raw = s_steps - s0[:, None, :]
        ds_rms = ds_raw.square().mean().sqrt().clamp_min(0.05)
        ds_tgt = ds_raw / ds_rms
        s_end_n = F.normalize(s_steps[:, 3], dim=-1, eps=1e-6)
        s0_n = F.normalize(s0, dim=-1, eps=1e-6)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z_ema_curr = model.extract_z_op(model.local_encoder_ema(cc, None)).float()
            z_ema_fut = model.extract_z_op(model.local_encoder_ema(cf, None)).float()
            z_ema_neg = model.extract_z_op(model.local_encoder_ema(cn, None)).float()
        dz_ema = z_ema_fut - z_ema_curr
        dz_rms = dz_ema.square().mean().sqrt().clamp_min(0.05)
        dz_ema_tgt = dz_ema / dz_rms
        z_fut_n = F.normalize(z_ema_fut.flatten(1), dim=-1, eps=1e-6)
        z_cur_n = F.normalize(z_ema_curr.flatten(1), dim=-1, eps=1e-6)
        z_neg_n = F.normalize(z_ema_neg.flatten(1), dim=-1, eps=1e-6)

    def _dyn_l(pred_ds: torch.Tensor) -> torch.Tensor:
        mse = (pred_ds - ds_tgt).square().mean()
        cos_l = (1.0 - F.cosine_similarity(pred_ds, ds_tgt, dim=-1, eps=1e-6)).mean()
        pred_end_n = F.normalize(s0 + ds_rms * pred_ds[:, 3], dim=-1, eps=1e-6)
        logits_end = torch.cat(
            [
                (pred_end_n @ s_end_n.T) / 0.12,
                (pred_end_n * s0_n).sum(dim=-1, keepdim=True) / 0.12,
                (pred_end_n * s_neg_n).sum(dim=-1, keepdim=True) / 0.12,
            ],
            dim=1,
        )
        l_nce = F.cross_entropy(logits_end, torch.arange(B, device=cc.device))
        return mse + 0.35 * cos_l + 0.25 * l_nce

    l_dyn_full = 0.70 * _dyn_l(model.lam_full_pred(s0, model.lam_full_bot(b_curr2)))
    z_op_bot2 = model.lam_op_bot(z_op2)
    l_dyn_op = 0.70 * _dyn_l(model.lam_op_pred(s0, z_op_bot2))
    h_fut = model.lam_future_cond(torch.cat([s0, z_op_bot2], dim=-1))[:, None, :].expand(B, NUM_SPATIAL_TOKENS, -1)
    pred_dz = model.lam_future_head(torch.cat([h_fut, model.lam_future_spatial_emb.expand(B, -1, -1)], dim=-1))
    l_fut_mse = (pred_dz - dz_ema_tgt).square().mean()
    l_fut_cos = (1.0 - F.cosine_similarity(pred_dz.flatten(1), dz_ema_tgt.flatten(1), dim=-1, eps=1e-6)).mean()
    pred_z_fut_n = F.normalize((z_ema_curr + dz_rms * pred_dz).flatten(1), dim=-1, eps=1e-6)
    l_fut_nce = F.cross_entropy(
        torch.cat(
            [
                (pred_z_fut_n @ z_fut_n.T) / 0.12,
                (pred_z_fut_n * z_cur_n).sum(dim=-1, keepdim=True) / 0.12,
                (pred_z_fut_n * z_neg_n).sum(dim=-1, keepdim=True) / 0.12,
            ],
            dim=1,
        ),
        torch.arange(B, device=cc.device),
    )
    l_future = 0.35 * (0.50 * l_fut_mse + 0.25 * l_fut_cos + 0.20 * l_fut_nce)
    from exp_d.d2.model import compute_vicreg_loss
    l_vic_op, _, _ = compute_vicreg_loss(z_op2.reshape(B * NUM_SPATIAL_TOKENS, OP_DIM), std_target=0.50, cov_weight=0.005)
    l_vic_l2 = 0.04 * l_vic_op + 0.003 * z_op2.square().mean()

    g_lam_dyn_full = torch.autograd.grad(l_dyn_full, z_op2, retain_graph=True)[0].detach()
    g_lam_dyn_op = torch.autograd.grad(l_dyn_op, z_op2, retain_graph=True)[0].detach()
    g_lam_future = torch.autograd.grad(l_future, z_op2, retain_graph=True)[0].detach()
    g_lam_vic_l2 = torch.autograd.grad(l_vic_l2, z_op2, retain_graph=False)[0].detach()
    g_lam_dyn_only = g_lam_dyn_full + g_lam_dyn_op + g_lam_future

    # 3. Reuse loss & exact sub-path decomposition on z_op
    z_op_r = b_raw_det[:, :, CTX_DIM:].float().detach().requires_grad_(True)
    z_op_g = z_op_r * gate.unsqueeze(-1)
    idx_exp = top_idx[..., None].expand(B, K_act, OP_DIM)
    z_cells = z_op_g.gather(1, idx_exp).reshape(B * K_act, OP_DIM)
    ctx_cells = ctx_local.gather(1, idx_exp).reshape(B * K_act, OP_DIM)
    tgt_cells = tgt_local.gather(1, idx_exp).reshape(B * K_act, OP_DIM)
    cell_local = top_idx.reshape(B * K_act)
    ep_cells = ep[:, None].expand(B, K_act).reshape(B * K_act)

    raw_reu, reu_stats = model.reuse_module.forward_loss(
        z_cells,
        z_cells,
        cell_local,
        cell_local,
        ep_cells,
        ep_cells,
        ctx_cells,
        tgt_cells,
        geom_local=None,
        self_weight=reuse_self_weight,
        null_weight=0.25,
        bal_weight=0.05,
    )
    g_reuse_total = torch.autograd.grad(raw_reu, z_op_r, retain_graph=False)[0].detach()

    # Exact sub-path isolation in z_cells space (mapped back via * gate + scatter to (B, 32, 384))
    zq_r = z_cells.detach().requires_grad_(True)
    zk_r = z_cells.detach().requires_grad_(True)
    zd_p = z_cells.detach().requires_grad_(True)
    W, W_st, _, l_bal, top1_idx = model.reuse_module.compute_relation_weights(
        zq_r, zk_r, cell_local, cell_local, ep_cells, ep_cells
    )
    pred_soft = model.reuse_module.forward_pred(ctx_cells, W @ zd_p, cell_local, None)
    l_soft = model.reuse_module.per_cell_pred_loss(pred_soft, tgt_cells).mean()
    pred_t1 = model.reuse_module.forward_pred(ctx_cells, W_st @ zd_p, cell_local, None)
    l_top1 = model.reuse_module.per_cell_pred_loss(pred_t1, tgt_cells).mean()

    loss_soft_w = 0.80 * l_soft
    loss_top1_w = model.reuse_module.top1_reuse_weight * l_top1
    loss_bal_w = 0.05 * l_bal
    loss_decomp = loss_soft_w + loss_top1_w + loss_bal_w

    if reuse_self_weight > 0.0:
        zs_p = z_cells.detach().requires_grad_(True)
        pred_self = model.reuse_module.forward_pred(ctx_cells, zs_p, cell_local, None)
        l_self_w = reuse_self_weight * model.reuse_module.per_cell_pred_loss(pred_self, tgt_cells).mean()
        loss_decomp = loss_decomp + l_self_w
        gq_c, gk_c, gp_c, gs_c = torch.autograd.grad(loss_decomp, (zq_r, zk_r, zd_p, zs_p), retain_graph=True)
    else:
        gq_c, gk_c, gp_c = torch.autograd.grad(loss_decomp, (zq_r, zk_r, zd_p), retain_graph=True)
        gs_c = torch.zeros_like(gp_c)

    gp_soft_c = torch.autograd.grad(loss_soft_w, zd_p, retain_graph=True)[0].detach()
    gp_top1_c = torch.autograd.grad(loss_top1_w, zd_p, retain_graph=False)[0].detach()

    def _cells_to_zop(gc: torch.Tensor) -> torch.Tensor:
        gc_3 = gc.detach().reshape(B, K_act, OP_DIM)
        gate_k = gate.gather(1, top_idx).unsqueeze(-1)
        out_z = torch.zeros((B, NUM_SPATIAL_TOKENS, OP_DIM), device=gc.device, dtype=torch.float32)
        out_z.scatter_add_(1, idx_exp, gc_3 * gate_k)
        return out_z

    g_reuse_payload = _cells_to_zop(gp_c)
    g_reuse_payload_soft = _cells_to_zop(gp_soft_c)
    g_reuse_payload_top1 = _cells_to_zop(gp_top1_c)
    g_reuse_router_q = _cells_to_zop(gq_c)
    g_reuse_router_k = _cells_to_zop(gk_c)
    g_reuse_router = g_reuse_router_q + g_reuse_router_k
    g_reuse_self = _cells_to_zop(gs_c)

    # Donor selection statistics per active cell
    with torch.no_grad():
        donor_soft_in = W.sum(dim=0).reshape(B, K_act)  # expected times selected as soft donor
        donor_top1_cnt = torch.bincount(top1_idx, minlength=B * K_act).float().reshape(B, K_act)
        in_deg_zop = torch.zeros((B, NUM_SPATIAL_TOKENS), device=cc.device)
        t1_cnt_zop = torch.zeros((B, NUM_SPATIAL_TOKENS), device=cc.device)
        in_deg_zop.scatter_(1, top_idx, donor_soft_in)
        t1_cnt_zop.scatter_(1, top_idx, donor_top1_cnt)
        # Rank within top_idx: 0..7 for active cells, -1 for background
        active_rank = torch.full((B, NUM_SPATIAL_TOKENS), -1, device=cc.device, dtype=torch.long)
        ranks_k = torch.arange(K_act, device=cc.device, dtype=torch.long)[None, :].expand(B, K_act)
        active_rank.scatter_(1, top_idx, ranks_k)

    # 4. Anchor & Anti-collapse Reg gradients
    z_op_a = b_raw_det[:, :, CTX_DIM:].float().detach().requires_grad_(True)
    raw_anc = model.compute_anchor_loss(z_op_a, z0_local)
    g_anchor = torch.autograd.grad(raw_anc, z_op_a)[0].detach()

    z_op_reg = b_raw_det[:, :, CTX_DIM:].float().detach().requires_grad_(True)
    raw_reg, _ = model.compute_anticollapse_reg(torch.cat([z_ctx_det, z_op_reg], dim=-1))
    g_reg = torch.autograd.grad(raw_reg, z_op_reg)[0].detach()

    audit_checks: Dict[str, Any] = {}
    if verify_additivity:
        lam_sum = g_lam_dyn_full + g_lam_dyn_op + g_lam_future + g_lam_vic_l2
        reu_sum = g_reuse_payload + g_reuse_router_q + g_reuse_router_k + g_reuse_self
        bg_mask = ~is_top
        # Verify exact match with full D3BehaviorModel.forward (no detached z_op)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            b_full_orig = model.encode_local_behavior(cc, None)
        b_full_orig_f = b_full_orig.float()
        b_full_orig_f.retain_grad()
        raw_lam_orig, _ = model.compute_lam_loss(b_full_orig_f, cc, None, cf, None, cn, None, n_rev=48)
        g_lam_orig = torch.autograd.grad(raw_lam_orig, b_full_orig_f, retain_graph=False)[0][:, :, CTX_DIM:].detach()
        audit_checks = {
            "lam_decomp_max_abs_err": float((g_lam_full - lam_sum).abs().max().item()),
            "lam_vs_orig_bcurr_max_abs_err": float((g_lam_full - g_lam_orig).abs().max().item()),
            "reuse_decomp_max_abs_err": float((g_reuse_total - reu_sum).abs().max().item()),
            "payload_soft_plus_top1_max_abs_err": float(
                (g_reuse_payload - (g_reuse_payload_soft + g_reuse_payload_top1)).abs().max().item()
            ),
            "bg_cells_g_reuse_total_max_abs": float(g_reuse_total[bg_mask].abs().max().item()),
            "bg_cells_g_reuse_payload_max_abs": float(g_reuse_payload[bg_mask].abs().max().item()),
            "bg_cells_g_lam_mean_norm": float(g_lam_full[bg_mask].norm(dim=-1).mean().item()),
            "active_cells_g_lam_mean_norm": float(g_lam_full[is_top].norm(dim=-1).mean().item()),
            "active_cells_g_reuse_total_mean_norm": float(g_reuse_total[is_top].norm(dim=-1).mean().item()),
            "active_cells_g_reuse_payload_mean_norm": float(g_reuse_payload[is_top].norm(dim=-1).mean().item()),
            "active_cells_g_reuse_router_q_mean_norm": float(g_reuse_router_q[is_top].norm(dim=-1).mean().item()),
            "active_cells_g_reuse_router_k_mean_norm": float(g_reuse_router_k[is_top].norm(dim=-1).mean().item()),
            "active_cells_g_anchor_mean_norm": float(g_anchor[is_top].norm(dim=-1).mean().item()),
            "active_cells_g_reg_mean_norm": float(g_reg[is_top].norm(dim=-1).mean().item()),
            "active_cells_g_lam_dyn_full_mean_norm": float(g_lam_dyn_full[is_top].norm(dim=-1).mean().item()),
            "active_cells_g_lam_dyn_op_mean_norm": float(g_lam_dyn_op[is_top].norm(dim=-1).mean().item()),
            "active_cells_g_lam_future_mean_norm": float(g_lam_future[is_top].norm(dim=-1).mean().item()),
            "active_cells_g_lam_vic_l2_mean_norm": float(g_lam_vic_l2[is_top].norm(dim=-1).mean().item()),
            "active_cells_g_payload_soft_mean_norm": float(g_reuse_payload_soft[is_top].norm(dim=-1).mean().item()),
            "active_cells_g_payload_top1_mean_norm": float(g_reuse_payload_top1[is_top].norm(dim=-1).mean().item()),
            "reuse_soft_r2": float(reu_stats["reuse_soft_r2"].item()),
            "reuse_null_r2": float(reu_stats["reuse_null_r2"].item()),
            "reuse_gain_over_null": float(reu_stats["reuse_gain_over_null"].item()),
            "w_max": float(reu_stats["w_max"].item()),
            "w_entropy": float(reu_stats["w_entropy"].item()),
        }

    return {
        "g_self": g_lam_full,
        "g_self_dyn": g_lam_dyn_only,
        "g_reuse_payload": g_reuse_payload,
        "g_reuse_payload_soft": g_reuse_payload_soft,
        "g_reuse_payload_top1": g_reuse_payload_top1,
        "g_reuse_router": g_reuse_router,
        "g_reuse_router_q": g_reuse_router_q,
        "g_reuse_router_k": g_reuse_router_k,
        "g_reuse_total": g_reuse_total,
        "g_anchor": g_anchor,
        "g_reg": g_reg,
        "is_top": is_top,
        "active_rank": active_rank,
        "gate": gate,
        "in_deg": in_deg_zop,
        "top1_cnt": t1_cnt_zop,
        "audit_checks": audit_checks,
    }


def pair_cell_metrics(
    g_a: torch.Tensor,
    g_b: torch.Tensor,
    *,
    w_a: float = 1.0,
    w_b: float = 1.0,
    eps: float = 1e-12,
) -> Dict[str, np.ndarray]:
    """Compute per-cell cosine, dot<0, norm ratios, and projection retention for `(N, D)` tensors."""
    na = g_a.norm(dim=-1)
    nb = g_b.norm(dim=-1)
    dot = (g_a * g_b).sum(dim=-1)
    valid = (na > 1e-10) & (nb > 1e-10)
    cos = torch.where(valid, dot / (na * nb).clamp_min(eps), torch.zeros_like(dot))
    conflict = valid & (dot < 0.0)
    # Conflict projection of g_a wrt g_b: g_a' = g_a - min(0, dot)/(||g_b||^2 + eps) * g_b
    # ||g_a'|| / ||g_a|| = sqrt(1 - cos^2) if cos < 0 else 1.0
    retain = torch.where(conflict, (1.0 - cos.square()).clamp_min(0.0).sqrt(), torch.ones_like(cos))
    norm_ratio_raw = torch.where(nb > 1e-10, na / nb.clamp_min(eps), torch.zeros_like(na))
    norm_ratio_weighted = norm_ratio_raw * (w_a / max(w_b, 1e-12))
    return {
        "valid": valid.cpu().numpy(),
        "na": na.cpu().numpy(),
        "nb": nb.cpu().numpy(),
        "cos": cos.cpu().numpy(),
        "conflict": conflict.cpu().numpy(),
        "retain": retain.cpu().numpy(),
        "norm_ratio_raw": norm_ratio_raw.cpu().numpy(),
        "norm_ratio_stage3": norm_ratio_weighted.cpu().numpy(),
    }


def summarize_slice(m: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, Any]:
    n_tot = int(mask.sum())
    if n_tot == 0:
        return {"n_cells": 0, "n_nonzero": 0}
    v = mask & m["valid"]
    n_nz = int(v.sum())
    if n_nz == 0:
        return {
            "n_cells": n_tot,
            "n_nonzero": 0,
            "nonzero_pct": 0.0,
            "mean_na": round(float(m["na"][mask].mean()), 6),
            "mean_nb": round(float(m["nb"][mask].mean()), 6),
        }
    cos_v = m["cos"][v]
    conf_v = m["conflict"][v]
    ret_v = m["retain"][v]
    nr_raw = m["norm_ratio_raw"][v]
    nr_s3 = m["norm_ratio_stage3"][v]
    neg_cos = cos_v[conf_v]
    return {
        "n_cells": n_tot,
        "n_nonzero": n_nz,
        "nonzero_pct": round(100.0 * n_nz / n_tot, 2),
        "cos_mean": round(float(cos_v.mean()), 4),
        "cos_median": round(float(np.median(cos_v)), 4),
        "cos_p10": round(float(np.percentile(cos_v, 10)), 4),
        "cos_p90": round(float(np.percentile(cos_v, 90)), 4),
        "conflict_pct": round(100.0 * float(conf_v.mean()), 2),
        "cond_neg_cos_mean": round(float(neg_cos.mean()), 4) if len(neg_cos) > 0 else 0.0,
        "proj_retain_mean": round(float(ret_v.mean()), 4),
        "proj_removed_pct": round(100.0 * float((1.0 - ret_v).mean()), 3),
        "proj_retain_on_conflict": round(float(ret_v[conf_v].mean()), 4) if len(neg_cos) > 0 else 1.0,
        "norm_ratio_raw_mean": round(float(nr_raw.mean()), 4),
        "norm_ratio_raw_median": round(float(np.median(nr_raw)), 4),
        "norm_ratio_stage3_mean": round(float(nr_s3.mean()), 4),
        "norm_ratio_stage3_median": round(float(np.median(nr_s3)), 4),
        "mean_na": round(float(m["na"][v].mean()), 6),
        "mean_nb": round(float(m["nb"][v].mean()), 6),
    }


def run_suite(
    model: D3BehaviorModel,
    pool: LabeledDiagnosticPool,
    *,
    mode: str,
    n_batches: int,
    seed: int,
    w_lam: float = 0.1,
    w_reuse: float = 1.0,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    pair_names = (
        ("payload_vs_lam", "g_reuse_payload", "g_self"),
        ("payload_vs_lam_dyn", "g_reuse_payload", "g_self_dyn"),
        ("payload_soft_vs_lam", "g_reuse_payload_soft", "g_self"),
        ("payload_top1_vs_lam", "g_reuse_payload_top1", "g_self"),
        ("reuse_total_vs_lam", "g_reuse_total", "g_self"),
        ("router_vs_lam", "g_reuse_router", "g_self"),
        ("router_q_vs_lam", "g_reuse_router_q", "g_self"),
        ("router_k_vs_lam", "g_reuse_router_k", "g_self"),
        ("anchor_vs_lam", "g_anchor", "g_self"),
        ("payload_vs_anchor", "g_reuse_payload", "g_anchor"),
    )
    acc: Dict[str, Dict[str, List[np.ndarray]]] = {
        pn: defaultdict(list) for pn, _, _ in pair_names
    }
    meta_acc: Dict[str, List[np.ndarray]] = defaultdict(list)
    audit_checks = None

    for bi in range(n_batches):
        batch = pool.sample_batch(rng, mode=mode, batch_size=256)
        res = compute_decomposed_grads_on_batch(
            model,
            batch,
            w_lam=w_lam,
            w_reuse=w_reuse,
            verify_additivity=(bi == 0),
        )
        if bi == 0:
            audit_checks = res["audit_checks"]

        B = batch["clip_curr"].shape[0]
        S = NUM_SPATIAL_TOKENS
        # Flatten (B, 32) -> (B*32,)
        meta_acc["is_top"].append(res["is_top"].cpu().numpy().reshape(-1))
        meta_acc["active_rank"].append(res["active_rank"].cpu().numpy().reshape(-1))
        meta_acc["in_deg"].append(res["in_deg"].cpu().numpy().reshape(-1))
        meta_acc["top1_cnt"].append(res["top1_cnt"].cpu().numpy().reshape(-1))
        meta_acc["bm_id"].append(np.repeat(batch["bm_id"], S))
        meta_acc["is_bib"].append(np.repeat(batch["is_bib"], S))
        meta_acc["stage7"].append(np.repeat(batch["stage7"], S))
        meta_acc["macro_stage"].append(np.repeat(batch["macro_stage"], S))

        for pn, ka, kb in pair_names:
            ga = res[ka].reshape(B * S, OP_DIM)
            gb = res[kb].reshape(B * S, OP_DIM)
            pm = pair_cell_metrics(ga, gb, w_a=w_reuse, w_b=w_lam)
            for mk, mv in pm.items():
                acc[pn][mk].append(mv)

    meta = {k: np.concatenate(v, axis=0) for k, v in meta_acc.items()}
    pairs = {pn: {mk: np.concatenate(mv, axis=0) for mk, mv in acc[pn].items()} for pn, _, _ in pair_names}

    is_top = meta["is_top"].astype(bool)
    is_bg = ~is_top
    is_chain = meta["bm_id"] == 0
    is_combo = meta["bm_id"] == 1
    is_bib = is_combo & (meta["is_bib"] == 1)
    is_nonbib = is_combo & (meta["is_bib"] == 0)

    out: Dict[str, Any] = {
        "mode": mode,
        "n_batches": n_batches,
        "total_clips": int(len(is_top) // NUM_SPATIAL_TOKENS),
        "total_cells": int(len(is_top)),
        "audit_checks": audit_checks,
        "all_pairs_active_summary": {
            pn: summarize_slice(pairs[pn], is_top) for pn, _, _ in pair_names
        },
        "all_pairs_bg_summary": {
            pn: summarize_slice(pairs[pn], is_bg) for pn, _, _ in pair_names
        },
    }

    # Detailed slicing for key pairs: `payload_vs_lam`, `reuse_total_vs_lam`, `router_vs_lam`, `payload_vs_lam_dyn`
    for focus in ("payload_vs_lam", "reuse_total_vs_lam", "router_vs_lam", "payload_vs_lam_dyn"):
        pm = pairs[focus]
        sec: Dict[str, Any] = {}
        sec["active_vs_bg"] = {
            "active_top8": summarize_slice(pm, is_top),
            "active_top1": summarize_slice(pm, meta["active_rank"] == 0),
            "active_rank2_8": summarize_slice(pm, (meta["active_rank"] >= 1) & (meta["active_rank"] <= 7)),
            "bg_24": summarize_slice(pm, is_bg),
        }
        sec["by_donor_indegree_active"] = {
            "indeg_0_unselected": summarize_slice(pm, is_top & (meta["in_deg"] < 1e-6)),
            "indeg_0_to_0.5": summarize_slice(pm, is_top & (meta["in_deg"] >= 1e-6) & (meta["in_deg"] < 0.5)),
            "indeg_0.5_to_2.0": summarize_slice(pm, is_top & (meta["in_deg"] >= 0.5) & (meta["in_deg"] < 2.0)),
            "indeg_ge_2.0_hub": summarize_slice(pm, is_top & (meta["in_deg"] >= 2.0)),
            "top1_selected_ge1": summarize_slice(pm, is_top & (meta["top1_cnt"] >= 1.0)),
            "top1_selected_0": summarize_slice(pm, is_top & (meta["top1_cnt"] < 1.0)),
        }
        sec["by_benchmark_active"] = {
            "chain": summarize_slice(pm, is_top & is_chain),
            "combination": summarize_slice(pm, is_top & is_combo),
            "combo_bib": summarize_slice(pm, is_top & is_bib),
            "combo_non_bib": summarize_slice(pm, is_top & is_nonbib),
        }
        sec["by_macro_stage_active"] = {
            name: summarize_slice(pm, is_top & (meta["macro_stage"] == si))
            for si, name in enumerate(MACRO_STAGE_NAMES)
        }
        sec["by_stage7_active"] = {
            name: summarize_slice(pm, is_top & (meta["stage7"] == si))
            for si, name in enumerate(STAGE7_NAMES)
        }
        sec["combo_bib_vs_nonbib_by_stage_active"] = {
            grp_name: {
                st_name: summarize_slice(pm, is_top & grp_mask & (meta["macro_stage"] == si))
                for si, st_name in enumerate(MACRO_STAGE_NAMES[:4])
            }
            for grp_name, grp_mask in (("combo_bib", is_bib), ("combo_non_bib", is_nonbib))
        }
        out[f"detailed_{focus}"] = sec

    # Donor in-degree distribution summary on active cells
    ind_act = meta["in_deg"][is_top]
    t1_act = meta["top1_cnt"][is_top]
    out["donor_selection_stats_active"] = {
        "indeg_zero_pct": round(100.0 * float((ind_act < 1e-6).mean()), 2),
        "indeg_mean": round(float(ind_act.mean()), 4),
        "indeg_median": round(float(np.median(ind_act)), 4),
        "indeg_p90": round(float(np.percentile(ind_act, 90)), 4),
        "indeg_p99": round(float(np.percentile(ind_act, 99)), 4),
        "indeg_max": round(float(ind_act.max()), 4),
        "top1_selected_pct": round(100.0 * float((t1_act >= 1.0).mean()), 2),
        "top1_max_cnt": round(float(t1_act.max()), 1),
    }
    return out


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D6 Phase 0: D3 Computation Graph & Gradient Conflict Audit")
    p.add_argument("--ckpt", type=Path, default=BASELINE_MODELS["d3_cell_reuse"]["full_ckpt"])
    p.add_argument("--n-batches-mix", type=int, default=20)
    p.add_argument("--n-batches-combo", type=int, default=16)
    p.add_argument("--seed", type=int, default=6001)
    p.add_argument("--out", type=Path, default=D6_PHASE0_DIR / "phase0_grad_audit.json")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    print(f"[Phase0Grad] Loading D3-CellReuse checkpoint: {args.ckpt}", flush=True)
    pl = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = D3BehaviorModel(
        active_cell_reuse=True,
        struct_code=False,
        top_k_active_cells=TOP_K_ACTIVE_CELLS,
        init_seed=42,
        num_st_layers=ENC_NUM_ST_LAYERS,
        state_dim=STATE_DIM,
        top_k_donors=CELL_TOP_K_DONORS,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        static_alpha=STATIC_ALPHA,
        dropout=ENC_DROPOUT,
    ).to(device)
    model.load_state_dict(pl["model"], strict=True)
    model.eval()

    pool = LabeledDiagnosticPool(device=device)

    t0 = time.monotonic()
    res_mix = run_suite(
        model, pool, mode="train_mix", n_batches=args.n_batches_mix, seed=args.seed
    )
    res_combo = run_suite(
        model, pool, mode="combo_balanced", n_batches=args.n_batches_combo, seed=args.seed + 100
    )

    out = {
        "ckpt": str(args.ckpt),
        "ckpt_step": int(pl.get("step", -1)),
        "lambda_anchor_calib": float(pl.get("extra_state", {}).get("lambda_anchor_calib", 0.4517)),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "train_mix": res_mix,
        "combo_balanced": res_combo,
    }
    atomic_write_json(out, args.out)
    print(f"\n[Phase0Grad] Saved -> {args.out} ({out['elapsed_sec']}s)", flush=True)

    # Concise console summary
    ac = res_mix["audit_checks"]
    print("\n=== 1. Computation Graph Additivity & Path Norm Audit (train_mix batch 0) ===")
    for k, v in ac.items():
        print(f"  {k}: {v}")
    print("\n=== 2. Active-Cell Gradient Conflict Summary (train_mix) ===")
    for pn, st in res_mix["all_pairs_active_summary"].items():
        print(
            f"  {pn:22s}: cos={st.get('cos_mean',0):+.4f} (med={st.get('cos_median',0):+.4f}) | "
            f"conflict={st.get('conflict_pct',0):5.1f}% | retain={st.get('proj_retain_mean',0):.4f} "
            f"(rm={st.get('proj_removed_pct',0):.2f}%) | ||a||/||b|| raw={st.get('norm_ratio_raw_median',0):.3f} "
            f"s3={st.get('norm_ratio_stage3_median',0):.3f}"
        )
    print("\n=== 3. Payload vs LAM by Macro Stage (train_mix, active cells) ===")
    for st_name, st in res_mix["detailed_payload_vs_lam"]["by_macro_stage_active"].items():
        print(
            f"  {st_name:10s} (n={st.get('n_nonzero',0):6d}): cos={st.get('cos_mean',0):+.4f} | "
            f"conflict={st.get('conflict_pct',0):5.1f}% | neg_cos={st.get('cond_neg_cos_mean',0):+.4f} | "
            f"s3_ratio_med={st.get('norm_ratio_stage3_median',0):.3f}"
        )
    print("\n=== 4. Payload vs LAM: Combo BiB vs Non-BiB x Stage (combo_balanced, active cells) ===")
    for grp, d_st in res_combo["detailed_payload_vs_lam"]["combo_bib_vs_nonbib_by_stage_active"].items():
        print(f"  [{grp}]")
        for st_name, st in d_st.items():
            print(
                f"    {st_name:10s} (n={st.get('n_nonzero',0):5d}): cos={st.get('cos_mean',0):+.4f} | "
                f"conflict={st.get('conflict_pct',0):5.1f}% | neg_cos={st.get('cond_neg_cos_mean',0):+.4f} | "
                f"s3_ratio_med={st.get('norm_ratio_stage3_median',0):.3f}"
            )


if __name__ == "__main__":
    main()
