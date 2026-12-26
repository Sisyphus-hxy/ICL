#!/usr/bin/env python3
"""D13.3 Phase 0 — Training-Free Diagnostics:
  Part 0.1: Audit of D13.2-A's L_lam, L_reg, InfoNCE, VICReg, detrend_2d_spatial_position,
            and same-domain candidate masks (mixed B=256 vs split full-domain B=256).
  Part 0.2: Frozen D13.2-A Pure-LIBERO In-Domain Candidate Pool Size Sweep M={127, 255, 511},
            fixed K=16, excluding same-trajectory donors, decomposed into:
              - Combo
              - Chain Stage 1 (第一阶段)
              - Chain Stage Transition (阶段转换)
              - Chain Stage 2 (第二阶段)
            (Reusable in Phase 2 to evaluate D13.3 and D3 under the exact same protocol!)
  Part 0.3: D13.2-A vs D3 Goal Chain per-task paired analysis, `both_step1`, Step-1 completion
            time, remaining execution time, and `step1_only_timeout` failure decomposition
            (combining official CSVs + instrumented deterministic replay results).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from e16.video_relations import compute_vicreg_loss
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DEFAULT_SEED,
    DINO_DIM,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d3 import CELL_TOP_K_DONORS, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import D3BehaviorModel, detrend_2d_spatial_position
from exp_d.d12.stats_utils import chain_both_step1_decomp, load_eval_run, paired_episode_test
from exp_d.d13.eval_diagnostics import _build_lightweight_val_packs
from exp_d.d13.model import compute_router_coverage_stats
from exp_d.d13_2.diagnostics import _load_full_d13_2_model_ema
from exp_d.d13_2.model import D13_2MultiSourceModel, sdpa_cudnn_context

from exp_d.d13_3 import (
    D13_3_PHASE0_DIR,
    DOMAIN_DROID,
    DOMAIN_LIBERO,
    LIBERO_P4X4_CACHE_DIR,
    LIBERO_S4_CACHE_DIR,
    ensure_dirs,
    resolve_model_artifacts,
)


# ===========================================================================
# Part 0.1: Audit of D13.2-A Batch Statistics Scope & Same-Domain Mask
# ===========================================================================

@torch.inference_mode()
def run_part01_batch_stat_audit(
    device: torch.device,
    *,
    seed: int = DEFAULT_SEED,
    droid_cache_dir: Optional[Path] = None,
    n_batches: int = 8,
) -> Dict[str, Any]:
    """Quantify mixed-domain batch contamination across L_lam, L_reg, InfoNCE, VICReg, detrend & CellReuse."""
    t0 = time.monotonic()
    art = resolve_model_artifacts("d13_2_a", seed=seed)
    model = _load_full_d13_2_model_ema(Path(art["full_ckpt"]), device=device)
    model.eval()

    val_packs = _build_lightweight_val_packs(droid_cache_dir=droid_cache_dir, val_clips=512)
    ch_p = val_packs["libero_chain"]
    co_p = val_packs["libero_combination"]
    dr_p = val_packs["droid"]

    rng = np.random.default_rng(13301 + seed)

    def _slice_pack(pk: Dict[str, torch.Tensor], idx: np.ndarray) -> Dict[str, torch.Tensor]:
        idx_t = torch.from_numpy(idx).long()
        return {
            "clip_curr": pk["clip_curr"][idx_t].to(device).float(),
            "clip_fut": pk["clip_fut"][idx_t].to(device).float(),
            "clip_neg": pk["clip_neg"][idx_t].to(device).float(),
            "ep_ids": pk["ep_ids"][idx_t].to(device),
        }

    def _make_libero_batch(n_ch: int, n_co: int) -> Dict[str, torch.Tensor]:
        ic = rng.choice(len(ch_p["clip_curr"]), size=n_ch, replace=False)
        ik = rng.choice(len(co_p["clip_curr"]), size=n_co, replace=False)
        bc = _slice_pack(ch_p, ic)
        bk = _slice_pack(co_p, ik)
        perm = torch.from_numpy(rng.permutation(n_ch + n_co)).to(device)
        out = {k: torch.cat([bc[k], bk[k]], dim=0)[perm] for k in bc}
        out["domain_ids"] = torch.full((n_ch + n_co,), DOMAIN_LIBERO, device=device, dtype=torch.long)
        return out

    def _make_droid_batch(n_d: int) -> Dict[str, torch.Tensor]:
        id_ = rng.choice(len(dr_p["clip_curr"]), size=n_d, replace=False)
        bd = _slice_pack(dr_p, id_)
        bd["domain_ids"] = torch.full((n_d,), DOMAIN_DROID, device=device, dtype=torch.long)
        return bd

    def _make_mixed_batch() -> Dict[str, torch.Tensor]:
        bl = _make_libero_batch(88, 40)
        bd = _make_droid_batch(128)
        B = 256
        out = {}
        for k in ("clip_curr", "clip_fut", "clip_neg", "ep_ids", "domain_ids"):
            t = torch.empty((B,) + bl[k].shape[1:], dtype=bl[k].dtype, device=device)
            t[0::2] = bl[k]
            t[1::2] = bd[k]
            out[k] = t
        return out

    def _eval_batch_stats(b: Dict[str, torch.Tensor]) -> Dict[str, float]:
        cc, cf, cn = b["clip_curr"], b["clip_fut"], b["clip_neg"]
        dom = b["domain_ids"]
        ep = b["ep_ids"]
        B = cc.shape[0]
        with sdpa_cudnn_context(device.type == "cuda"), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            b_curr = model.encode_local_behavior(cc)
        z_ctx = model.extract_z_ctx(b_curr).float()
        z_op = model.extract_z_op(b_curr).float()

        with sdpa_cudnn_context(device.type == "cuda"):
            l_lam, lam_st = model.compute_lam_loss(b_curr, cc, None, cf, None, cn, None, n_rev=48)
        l_reg, reg_st = model.compute_anticollapse_reg(b_curr)

        # Measure channel-wise std and off-diagonal covariance explicitly
        zo_flat = z_op.reshape(B * NUM_SPATIAL_TOKENS, OP_DIM)
        zc_flat = z_ctx.reshape(B * NUM_SPATIAL_TOKENS, CTX_DIM)
        zo_std = float(zo_flat.std(dim=0, unbiased=False).mean().item())
        zc_std = float(zc_flat.std(dim=0, unbiased=False).mean().item())
        zo_std_min = float(zo_flat.std(dim=0, unbiased=False).min().item())

        # Check between-domain variance fraction if mixed
        m_l = dom == DOMAIN_LIBERO
        m_d = dom == DOMAIN_DROID
        between_var_frac_op = 0.0
        between_var_frac_ctx = 0.0
        within_std_L_op = zo_std
        within_std_D_op = zo_std
        xdom_neg_prob_tcn = 0.0
        xdom_neg_prob_fut = 0.0
        if m_l.any() and m_d.any():
            zo_l = z_op[m_l].reshape(-1, OP_DIM)
            zo_d = z_op[m_d].reshape(-1, OP_DIM)
            zc_l = z_ctx[m_l].reshape(-1, CTX_DIM)
            zc_d = z_ctx[m_d].reshape(-1, CTX_DIM)
            tot_var_op = float(zo_flat.var(dim=0, unbiased=False).mean().item())
            bet_var_op = float(0.25 * (zo_l.mean(0) - zo_d.mean(0)).square().mean().item())
            between_var_frac_op = bet_var_op / max(tot_var_op, 1e-8)
            tot_var_ctx = float(zc_flat.var(dim=0, unbiased=False).mean().item())
            bet_var_ctx = float(0.25 * (zc_l.mean(0) - zc_d.mean(0)).square().mean().item())
            between_var_frac_ctx = bet_var_ctx / max(tot_var_ctx, 1e-8)
            within_std_L_op = float(zo_l.std(dim=0, unbiased=False).mean().item())
            within_std_D_op = float(zo_d.std(dim=0, unbiased=False).mean().item())

            # Measure cross-domain negative softmax probability mass in TCN InfoNCE and Future InfoNCE
            frames_5 = torch.cat([cc, cf[:, :1]], dim=1)
            s_on = model.state_encoder(frames_5)
            s_em = model.state_encoder_ema(frames_5)
            q_s = F.normalize(s_on[:, 0], dim=-1, eps=1e-6)
            k_p = F.normalize(s_em[:, 1], dim=-1, eps=1e-6)
            probs_tcn = torch.softmax((q_s @ k_p.T) / 0.10, dim=-1)
            xdom_mat = (dom[:, None] != dom[None, :]).float()
            xdom_neg_prob_tcn = float((probs_tcn * xdom_mat).sum(dim=-1).mean().item())

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ze_c = model.extract_z_op(model.local_encoder_ema(cc)).float()
                ze_f = model.extract_z_op(model.local_encoder_ema(cf)).float()
            z_fn = F.normalize(ze_f.flatten(1), dim=-1, eps=1e-6)
            z_cn = F.normalize(ze_c.flatten(1), dim=-1, eps=1e-6)
            probs_fut = torch.softmax((z_cn @ z_fn.T) / 0.12, dim=-1)
            xdom_neg_prob_fut = float((probs_fut * xdom_mat).sum(dim=-1).mean().item())

        # Anchor & Reuse & detrend audit
        anc = model.encode_e38b_anchor_signals_mixed(cc, None, cf, None, domain_ids=dom)
        ctx_b, tgt_b = anc["ctx_reuse"], anc["tgt_reuse"]
        gate, top_idx, _, _ = model.compute_saliency_and_cells(cc, tgt_b)
        K_act = top_idx.shape[1]
        Q = B * K_act
        zr = (z_op * gate.unsqueeze(-1)).gather(1, top_idx[..., None].expand(B, K_act, OP_DIM)).reshape(Q, OP_DIM)
        ctx_c = ctx_b.gather(1, top_idx[..., None].expand(B, K_act, OP_DIM)).reshape(Q, OP_DIM)
        tgt_c = tgt_b.gather(1, top_idx[..., None].expand(B, K_act, OP_DIM)).reshape(Q, OP_DIM)
        cell_c = top_idx.reshape(Q)
        ep_c = ep[:, None].expand(B, K_act).reshape(Q)
        dom_c = dom[:, None].expand(B, K_act).reshape(Q)

        W, _, valid, l_bal, top1_idx, _ = model.reuse_module.compute_relation_weights(
            zr, zr, cell_c, cell_c, ep_c, ep_c,
            domain_query=dom_c, domain_donor=dom_c,
            routing_scope="same_domain", return_topk_idx=True,
        )
        valid_cells_mean = float(valid.sum(dim=-1).float().mean().item())
        valid_clips_mean = valid_cells_mean / float(K_act)
        same_ep_matches = int((ep_c == ep_c[top1_idx]).sum().item())
        xdom_matches = int((dom_c != dom_c[top1_idx]).sum().item())

        pred_soft = model.reuse_module.forward_pred(ctx_c, W @ zr, cell_c, None)
        pred_null = model.reuse_module.forward_pred(ctx_c, torch.zeros_like(zr), cell_c, None)
        l_soft = model.reuse_module.per_cell_pred_loss(pred_soft, tgt_c)
        l_null = model.reuse_module.per_cell_pred_loss(pred_null, tgt_c)

        # Measure detrend_2d_spatial_position shift when mixed vs pure-LIBERO
        detrend_shift_rel_L = 0.0
        detrend_top1_disagree_L = 0.0
        detrend_r2_diff_L = 0.0
        if m_l.any() and m_d.any():
            ml_c = dom_c == DOMAIN_LIBERO
            sp_all = cell_c % NUM_PATCHES_4X4
            zr_det_mix = detrend_2d_spatial_position(zr, sp_all)[ml_c]
            zr_det_pure = detrend_2d_spatial_position(zr[ml_c], sp_all[ml_c])
            detrend_shift_rel_L = float(
                (zr_det_mix - zr_det_pure).norm(dim=-1).mean().item()
                / zr_det_pure.norm(dim=-1).mean().clamp_min(1e-6).item()
            )
            # Re-route LIBERO-only with pure-LIBERO detrending on the EXACT same 128 LIBERO clips!
            W_pure, _, _, _, top1_pure = model.reuse_module.compute_relation_weights(
                zr[ml_c], zr[ml_c], cell_c[ml_c], cell_c[ml_c], ep_c[ml_c], ep_c[ml_c],
                domain_query=dom_c[ml_c], domain_donor=dom_c[ml_c], routing_scope="same_domain",
            )
            # Map mixed top1_idx for LIBERO queries to local LIBERO index space
            lib_orig_indices = torch.where(ml_c)[0]
            top1_mix_global = top1_idx[ml_c]
            top1_pure_global = lib_orig_indices[top1_pure]
            detrend_top1_disagree_L = float((top1_mix_global != top1_pure_global).float().mean().item())
            p_pure = model.reuse_module.forward_pred(ctx_c[ml_c], W_pure @ zr[ml_c], cell_c[ml_c], None)
            tv_l = (tgt_c[ml_c] - tgt_c[ml_c].mean(0, keepdim=True)).square().mean().clamp_min(1e-8)
            r2_mix_l = float(1.0 - (pred_soft[ml_c] - tgt_c[ml_c]).square().mean().item() / tv_l.item())
            r2_pure_l = float(1.0 - (p_pure - tgt_c[ml_c]).square().mean().item() / tv_l.item())
            detrend_r2_diff_L = r2_pure_l - r2_mix_l

        res = {
            "lam_total": float(l_lam.item()),
            "lam_state_tcn": float(lam_st["lam_state_tcn"].item()),
            "lam_end_nce": float(lam_st["lam_end_nce"].item()),
            "lam_rev": float(lam_st["lam_rev"].item()),
            "lam_future": float(lam_st["lam_future"].item()),
            "lam_vic": float(lam_st["lam_vic"].item()),
            "lam_ds_rms": float(lam_st["lam_ds_rms"].item()),
            "lam_dz_rms": float(lam_st["lam_dz_rms"].item()),
            "reg_total": float(l_reg.item()),
            "reg_var": float(reg_st["reg_var"].item()),
            "reg_cov": float(reg_st["reg_cov"].item()),
            "reg_ctx": float(reg_st["reg_ctx"].item()),
            "z_op_std_mean": zo_std,
            "z_op_std_min": zo_std_min,
            "z_ctx_std_mean": zc_std,
            "between_domain_var_frac_z_op": between_var_frac_op,
            "between_domain_var_frac_z_ctx": between_var_frac_ctx,
            "within_std_L_z_op": within_std_L_op,
            "within_std_D_z_op": within_std_D_op,
            "xdom_neg_prob_tcn": xdom_neg_prob_tcn,
            "xdom_neg_prob_fut": xdom_neg_prob_fut,
            "valid_donor_clips_mean": valid_clips_mean,
            "valid_donor_cells_mean": valid_cells_mean,
            "same_ep_matches": float(same_ep_matches),
            "xdom_matches": float(xdom_matches),
            "reuse_bal": float(l_bal.item()),
            "detrend_shift_rel_L": detrend_shift_rel_L,
            "detrend_top1_disagree_L": detrend_top1_disagree_L,
            "detrend_r2_pure_minus_mix_L": detrend_r2_diff_L,
        }
        if m_l.any():
            ml_c = dom_c == DOMAIN_LIBERO
            tv_l = (tgt_c[ml_c] - tgt_c[ml_c].mean(0, keepdim=True)).square().mean().clamp_min(1e-8)
            res["libero_r2"] = float(1.0 - (pred_soft[ml_c] - tgt_c[ml_c]).square().mean().item() / tv_l.item())
            res["libero_gain_null"] = float((l_null[ml_c] - l_soft[ml_c]).mean().item())
        if m_d.any():
            md_c = dom_c == DOMAIN_DROID
            tv_d = (tgt_c[md_c] - tgt_c[md_c].mean(0, keepdim=True)).square().mean().clamp_min(1e-8)
            res["droid_r2"] = float(1.0 - (pred_soft[md_c] - tgt_c[md_c]).square().mean().item() / tv_d.item())
            res["droid_gain_null"] = float((l_null[md_c] - l_soft[md_c]).mean().item())
        return res

    accum = {"mixed_b256": [], "libero_pure_b256": [], "droid_pure_b256": []}
    for _ in range(n_batches):
        accum["mixed_b256"].append(_eval_batch_stats(_make_mixed_batch()))
        accum["libero_pure_b256"].append(_eval_batch_stats(_make_libero_batch(176, 80)))
        accum["droid_pure_b256"].append(_eval_batch_stats(_make_droid_batch(256)))

    summary = {
        mode: {k: round(float(np.mean([d[k] for d in lst])), 5) for k in lst[0]}
        for mode, lst in accum.items()
    }

    code_audit = {
        "L_lam_state_tcn_InfoNCE": {
            "d13_2_a_scope": "MIXED B=256 (128 LIBERO + 128 DROID); 128/255 in-batch negatives are cross-domain",
            "d13_3_scope": "PER-DOMAIN B=256 (all 255 in-batch negatives are same-domain)",
            "source_ref": "exp_d/d2/model.py:compute_lam_loss (lines 839-856)",
        },
        "L_lam_state_VICReg": {
            "d13_2_a_scope": "MIXED (B*4, 256); variance/covariance computed over pooled LIBERO+DROID states",
            "d13_3_scope": "PER-DOMAIN (256*4, 256) strictly within LIBERO or DROID",
            "source_ref": "exp_d/d2/model.py:compute_lam_loss (lines 857-861)",
        },
        "L_lam_dyn_end_InfoNCE_and_ds_rms": {
            "d13_2_a_scope": "MIXED B=256 for ds_rms and End-State InfoNCE logits (l_dyn_full & l_dyn_op)",
            "d13_3_scope": "PER-DOMAIN B=256 for both ds_rms and End-State InfoNCE",
            "source_ref": "exp_d/d2/model.py:compute_lam_loss (lines 865-895)",
        },
        "L_lam_reversal_InfoNCE": {
            "d13_2_a_scope": "MIXED n_rev=48 (24 LIBERO + 24 DROID interleaved) + mixed ds_rms",
            "d13_3_scope": "PER-DOMAIN n_rev=48 (48 LIBERO or 48 DROID) + per-domain ds_rms",
            "source_ref": "exp_d/d2/model.py:compute_lam_loss (lines 897-925)",
        },
        "L_lam_future_InfoNCE_and_dz_rms": {
            "d13_2_a_scope": "MIXED B=256 for dz_rms and Future-Window InfoNCE logits",
            "d13_3_scope": "PER-DOMAIN B=256 for dz_rms and Future-Window InfoNCE",
            "source_ref": "exp_d/d2/model.py:compute_lam_loss (lines 927-961)",
        },
        "L_lam_manifold_VICReg": {
            "d13_2_a_scope": "MIXED (B*32, 384) on z_op and z_ctx",
            "d13_3_scope": "PER-DOMAIN (256*32, 384) on z_op and z_ctx",
            "source_ref": "exp_d/d2/model.py:compute_lam_loss (lines 963-966)",
        },
        "L_reg_anticollapse_VICReg": {
            "d13_2_a_scope": "MIXED (B*32, 384) on z_op and z_ctx (between-domain centroid shift inflates total variance)",
            "d13_3_scope": "PER-DOMAIN (256*32, 384) strictly within LIBERO or DROID",
            "source_ref": "exp_d/d2/model.py:compute_anticollapse_reg (lines 1001-1017)",
        },
        "L_reuse_detrend_2d_spatial_position": {
            "d13_2_a_scope": "MIXED (256*8=2048 active cells pooled across LIBERO+DROID BEFORE same_domain masking!)",
            "d13_3_scope": "PER-DOMAIN (256*8=2048 active cells strictly within LIBERO or DROID)",
            "source_ref": "exp_d/d13_2/model.py:D13_2CellReuseModule.compute_relation_weights (lines 222-223)",
        },
        "L_reuse_candidate_mask_and_pool_size": {
            "d13_2_a_scope": "same_domain mask: domain_q == domain_d & ep_q != ep_d -> ONLY 127 clips (1,016 cells) per domain (87 Chain + 40 Combo for LIBERO)",
            "d13_3_scope": "full-batch in-domain: ep_q != ep_d -> FULL 255 clips (2,040 cells) per domain (175 Chain + 80 Combo for LIBERO; 255 distinct physical eps for DROID)",
            "source_ref": "exp_d/d13_2/model.py:D13_2CellReuseModule.compute_relation_weights (lines 228-235)",
        },
        "L_anchor_and_target_y_rms": {
            "d13_2_a_scope": "Already per-sample elementwise MSE & per-domain target_y_rms (LIBERO=0.734011, DROID=0.788586)",
            "d13_3_scope": "Identical (unchanged)",
            "source_ref": "exp_d/d13_2/model.py:encode_e38b_anchor_signals_mixed (lines 486-491)",
        },
    }

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out = {
        "n_batches": n_batches,
        "code_audit": code_audit,
        "numerical_audit": summary,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    print(
        f"[Phase0.1 Audit] Mixed vs Pure-L256 | "
        f"valid_clips={summary['mixed_b256']['valid_donor_clips_mean']:.1f}->{summary['libero_pure_b256']['valid_donor_clips_mean']:.1f} | "
        f"z_op bet_dom_var_frac={summary['mixed_b256']['between_domain_var_frac_z_op']*100:.1f}% | "
        f"detrend_rel_shift_L={summary['mixed_b256']['detrend_shift_rel_L']*100:.1f}% "
        f"(top1_disagree={summary['mixed_b256']['detrend_top1_disagree_L']*100:.1f}%, dR2={summary['mixed_b256']['detrend_r2_pure_minus_mix_L']:+.4f}) | "
        f"LIBERO R2(127->255)={summary['mixed_b256']['libero_r2']:.4f}->{summary['libero_pure_b256']['libero_r2']:.4f}",
        flush=True,
    )
    return out


# ===========================================================================
# Part 0.2: Pure-LIBERO In-Domain Pool Size Sweep M={127, 255, 511}, K=16
#           Decomposed by Combo, Chain Stage 1, Chain Transition, Chain Stage 2
# ===========================================================================

def _segment_2step_chain_episode(act_10d: np.ndarray, proc: str) -> Tuple[int, int]:
    """Return physical `(s1_end, s2_start)` frame boundaries for a 2-step LIBERO Chain episode.

    - For 2-grasp tasks (`Grasp`, `Turnon`): `s1_end` = end of 1st closed-gripper interval,
      `s2_start` = start of 2nd closed-gripper interval.
    - For 1-grasp tasks (`Open`, `Touch`): `s2_start` = start of Step-2 grasp closed interval,
      `s1_end` = first upward retreat frame (`dz > 0.3`) before `s2_start` (fallback `0.55 * s2_start`).
    """
    T = len(act_10d)
    g_closed = act_10d[:, -1] > 0.0
    diff = np.diff(np.concatenate([[0], g_closed.astype(np.int8), [0]]))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    runs = [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= 5]
    if len(runs) >= 2:
        s1_end = runs[0][1]
        s2_start = runs[1][0]
    elif len(runs) == 1:
        s2_start = runs[0][0]
        dz = act_10d[:s2_start, 2]
        # Retreat after open/push typically happens after 20% of episode
        lo = max(16, int(0.20 * T))
        up = np.where(dz[lo:] > 0.30)[0]
        s1_end = int(lo + up[0]) if len(up) > 0 else int(round(0.55 * s2_start))
    else:
        s1_end = int(round(0.35 * T))
        s2_start = int(round(0.65 * T))
    # Clamp cleanly so all three phases are non-degenerate when possible
    s1_end = max(16, min(s1_end, T - 32))
    s2_start = max(s1_end + 16, min(s2_start, T - 16))
    return s1_end, s2_start


def build_libero_stratified_val_bank(
    *,
    seed: int = 13302,
    n_combo_clips: int = 360,
    n_chain_2step_per_phase: int = 240,
    n_chain_1step_clips: int = 120,
) -> Dict[str, Any]:
    """Build deterministic held-out pure-LIBERO val clip bank with physical phase & action metadata.

    Strata:
      0 = `combo`            (LIBERO Combination val episodes)
      1 = `chain_stage1`     (LIBERO Chain 2-step val episodes, Step 1: `t_mid < s1_end`)
      2 = `chain_transition` (LIBERO Chain 2-step val episodes, Transition: `s1_end <= t_mid < s2_start`)
      3 = `chain_stage2`     (LIBERO Chain 2-step val episodes, Step 2: `t_mid >= s2_start`)
      4 = `chain_1step`      (LIBERO Chain 1-step val episodes for realistic donor pool mix)
    """
    rng = np.random.default_rng(seed)
    step_c = torch.arange(CHUNK_FRAMES_S4, dtype=torch.long)[None, :]

    clip_curr_l, clip_fut_l = [], []
    ep_id_l, task_id_l, source_l, stratum_l = [], [], [], []
    grip_bin_l, act_flat_l = [], []

    # --- 1. LIBERO Combination val episodes ---
    co_meta = load_benchmark_metadata_and_actions("combination")
    co_base = int(co_meta["ep_id_base"])
    co_val_idx = [int(i) for i in co_meta["val_local_eps"]]
    co_tasks = sorted({co_meta["episodes"][i]["task"] for i in co_val_idx})
    co_t2id = {t: i for i, t in enumerate(co_tasks)}
    co_idx = P4x4ShardIndex(p4x4_cache_dir=LIBERO_P4X4_CACHE_DIR, s4_cache_dir=LIBERO_S4_CACHE_DIR, benchmark="combination")

    chosen_co = rng.choice(co_val_idx, size=min(n_combo_clips, len(co_val_idx)), replace=False).tolist()
    co_gids = [co_base + i for i in chosen_co]
    co_s4, co_loc = co_idx.load_episodes_to_gpu(co_gids, device=torch.device("cpu"))

    for loc_i in chosen_co:
        gid = co_base + loc_i
        off, ln_s4 = co_loc[gid]
        if ln_s4 < 2 * CHUNK_FRAMES_S4 + 1:
            continue
        k0 = int(rng.integers(0, ln_s4 - 2 * CHUNK_FRAMES_S4))
        kc = k0 + step_c[0]
        kf = torch.clamp(k0 + CHUNK_FRAMES_S4 + step_c[0], max=ln_s4 - 1)
        ep_s4 = co_s4[off : off + ln_s4]
        clip_curr_l.append(ep_s4[kc])
        clip_fut_l.append(ep_s4[kf])
        ep_id_l.append(gid)
        task_id_l.append(co_t2id[co_meta["episodes"][loc_i]["task"]])
        source_l.append(1)   # combo
        stratum_l.append(0)  # combo
        # Action chunk (16 frames starting at k0 * 4)
        a_off = int(co_meta["act_offsets"][loc_i])
        a_ln = int(co_meta["ep_lengths"][loc_i])
        t0 = min(k0 * TEMPORAL_STRIDE_S4, a_ln - 1)
        t_idx = np.minimum(t0 + np.arange(16), a_ln - 1)
        act_c = co_meta["actions_10d_strict"][a_off + t_idx]  # (16, 10)
        grip_bin_l.append(int(act_c[:, -1].mean() > 0.0))
        act_flat_l.append(act_c[:, :7].reshape(-1).astype(np.float32))

    del co_s4

    # --- 2. LIBERO Goal Chain val episodes (2-step segmented + 1-step) ---
    ch_meta = load_benchmark_metadata_and_actions("chain")
    ch_base = int(ch_meta["ep_id_base"])
    ch_val_idx = [int(i) for i in ch_meta["val_local_eps"]]
    ch_tasks = sorted({ch_meta["episodes"][i]["task"] for i in ch_val_idx})
    ch_t2id = {t: 10000 + i for i, t in enumerate(ch_tasks)}
    ch_2step = [i for i in ch_val_idx if int(ch_meta["episodes"][i].get("steps", 1)) == 2]
    ch_1step = [i for i in ch_val_idx if int(ch_meta["episodes"][i].get("steps", 1)) == 1]

    # Sample disjoint episodes for each 2-step phase so EVERY clip in the bank has a DISTINCT ep_id!
    rng.shuffle(ch_2step)
    n_p = min(n_chain_2step_per_phase, len(ch_2step) // 3)
    ep_s1 = ch_2step[0:n_p]
    ep_tr = ch_2step[n_p : 2 * n_p]
    ep_s2 = ch_2step[2 * n_p : 3 * n_p]
    rng.shuffle(ch_1step)
    ep_1s = ch_1step[: min(n_chain_1step_clips, len(ch_1step))]

    all_ch_sel = [(i, 1) for i in ep_s1] + [(i, 2) for i in ep_tr] + [(i, 3) for i in ep_s2] + [(i, 4) for i in ep_1s]
    ch_idx = P4x4ShardIndex(p4x4_cache_dir=LIBERO_P4X4_CACHE_DIR, s4_cache_dir=LIBERO_S4_CACHE_DIR, benchmark="chain")
    ch_gids = [ch_base + i for i, _ in all_ch_sel]
    ch_s4, ch_loc = ch_idx.load_episodes_to_gpu(ch_gids, device=torch.device("cpu"))

    for loc_i, st_id in all_ch_sel:
        gid = ch_base + loc_i
        off, ln_s4 = ch_loc[gid]
        if ln_s4 < 2 * CHUNK_FRAMES_S4 + 1:
            continue
        a_off = int(ch_meta["act_offsets"][loc_i])
        a_ln = int(ch_meta["ep_lengths"][loc_i])
        act_ep = ch_meta["actions_10d_strict"][a_off : a_off + a_ln]
        max_k0 = ln_s4 - 2 * CHUNK_FRAMES_S4 - 1

        if st_id in (1, 2, 3):
            s1_end, s2_start = _segment_2step_chain_episode(act_ep, ch_meta["episodes"][loc_i]["procedure"])
            k_s1_end = max(1, s1_end // TEMPORAL_STRIDE_S4)
            k_s2_start = max(k_s1_end + 2, s2_start // TEMPORAL_STRIDE_S4)
            if st_id == 1:
                lo_k, hi_k = 0, min(max_k0, max(1, k_s1_end - 2))
            elif st_id == 2:
                lo_k = min(max_k0, max(0, k_s1_end - 1))
                hi_k = min(max_k0, max(lo_k, k_s2_start - 2))
            else:
                lo_k = min(max_k0, max(0, k_s2_start))
                hi_k = max_k0
            k0 = int(rng.integers(lo_k, hi_k + 1)) if hi_k > lo_k else int(lo_k)
        else:
            k0 = int(rng.integers(0, max_k0 + 1))

        kc = k0 + step_c[0]
        kf = torch.clamp(k0 + CHUNK_FRAMES_S4 + step_c[0], max=ln_s4 - 1)
        ep_s4 = ch_s4[off : off + ln_s4]
        clip_curr_l.append(ep_s4[kc])
        clip_fut_l.append(ep_s4[kf])
        ep_id_l.append(gid)
        task_id_l.append(ch_t2id[ch_meta["episodes"][loc_i]["task"]])
        source_l.append(0)  # chain
        stratum_l.append(st_id)
        t0 = min(k0 * TEMPORAL_STRIDE_S4, a_ln - 1)
        t_idx = np.minimum(t0 + np.arange(16), a_ln - 1)
        act_c = act_ep[t_idx]
        grip_bin_l.append(int(act_c[:, -1].mean() > 0.0))
        act_flat_l.append(act_c[:, :7].reshape(-1).astype(np.float32))

    del ch_s4

    # Verify all episode IDs are distinct!
    assert len(set(ep_id_l)) == len(ep_id_l), "Duplicate episode IDs in stratified LIBERO val bank!"

    return {
        "clip_curr": torch.stack(clip_curr_l, dim=0),  # (N, 4, 2, 16, 768) fp16
        "clip_fut": torch.stack(clip_fut_l, dim=0),
        "ep_ids": torch.tensor(ep_id_l, dtype=torch.long),
        "task_ids": torch.tensor(task_id_l, dtype=torch.long),
        "source_ids": torch.tensor(source_l, dtype=torch.long),   # 0=chain, 1=combo
        "stratum_ids": torch.tensor(stratum_l, dtype=torch.long), # 0=combo, 1=s1, 2=trans, 3=s2, 4=1step
        "grip_bin": torch.tensor(grip_bin_l, dtype=torch.long),
        "act_flat": torch.from_numpy(np.stack(act_flat_l, axis=0)),  # (N, 112)
        "stratum_names": {0: "combo", 1: "chain_stage1", 2: "chain_transition", 3: "chain_stage2", 4: "chain_1step"},
    }


def _load_reuse_model_any(model_key: str, seed: int, device: torch.device) -> Tuple[Any, str]:
    """Load full EMA reuse model for `d13_2_*`, `d13_3`, or `d3_cell_reuse`."""
    art = resolve_model_artifacts(model_key, seed=seed)
    full_ckpt = Path(art["full_ckpt"]) if "full_ckpt" in art else (Path(art["encoder_ckpt"]).parent / "latest_full.pt")
    assert full_ckpt.is_file(), f"Missing full checkpoint for {model_key}: {full_ckpt}"
    if model_key == "d3_cell_reuse":
        pl = torch.load(full_ckpt, map_location="cpu", weights_only=False)
        model = D3BehaviorModel(
            active_cell_reuse=True,
            struct_code=False,
            top_k_active_cells=TOP_K_ACTIVE_CELLS,
            top_k_donors=CELL_TOP_K_DONORS,
        ).to(device)
        model.load_state_dict(pl["model"], strict=True)
        if "ema" in pl:
            tr_params = [p for p in model.parameters() if p.requires_grad]
            for p, sh in zip(tr_params, pl["ema"]["shadow_params"]):
                p.data.copy_(sh.to(device=device, dtype=p.dtype))
        model.eval()
        return model, "d3"
    else:
        model = _load_full_d13_2_model_ema(full_ckpt, device=device)
        return model, "d13_2"


@torch.inference_mode()
def evaluate_libero_pool_size_sweep(
    model_key: str,
    bank: Dict[str, Any],
    device: torch.device,
    *,
    pool_sizes: Sequence[int] = (127, 255, 511),
    n_repeats: int = 8,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Evaluate frozen model on identical LIBERO val queries under pure-LIBERO candidate pools M={127, 255, 511}, K=16."""
    t0 = time.monotonic()
    model, kind = _load_reuse_model_any(model_key, seed=seed, device=device)
    rm = model.reuse_module

    cc_all = bank["clip_curr"].to(device).float()
    cf_all = bank["clip_fut"].to(device).float()
    ep_all = bank["ep_ids"].to(device)
    task_all = bank["task_ids"].to(device)
    src_all = bank["source_ids"].to(device)
    strat_all = bank["stratum_ids"].to(device)
    grip_all = bank["grip_bin"].to(device)
    act_n_all = F.normalize(bank["act_flat"].to(device).float(), dim=-1, eps=1e-6)
    N = int(cc_all.shape[0])

    # Pre-encode all N LIBERO validation clips ONCE (exact frozen encoder + frozen E0 + native saliency)
    zr_l, ctx_l, tgt_l, top_l = [], [], [], []
    for s in range(0, N, 128):
        e = min(s + 128, N)
        cc, cf = cc_all[s:e], cf_all[s:e]
        with sdpa_cudnn_context(device.type == "cuda"), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            b_t = model.encode_local_behavior(cc)
        z_op = model.extract_z_op(b_t).float()
        if kind == "d3":
            anc = model.encode_e38b_anchor_signals(cc, None, cf, None)
            from exp_d.d3.model import compute_self_supervised_saliency
            gate, top_idx, _, _ = compute_self_supervised_saliency(anc["tgt_reuse"], top_k=TOP_K_ACTIVE_CELLS)
        else:
            dom_vec = torch.full((e - s,), DOMAIN_LIBERO, device=device, dtype=torch.long)
            anc = model.encode_e38b_anchor_signals_mixed(cc, None, cf, None, domain_ids=dom_vec)
            gate, top_idx, _, _ = model.compute_saliency_and_cells(cc, anc["tgt_reuse"])
        B_s, K_act = top_idx.shape
        zr_l.append((z_op * gate.unsqueeze(-1)).gather(1, top_idx[..., None].expand(B_s, K_act, OP_DIM)))
        ctx_l.append(anc["ctx_reuse"].gather(1, top_idx[..., None].expand(B_s, K_act, OP_DIM)))
        tgt_l.append(anc["tgt_reuse"].gather(1, top_idx[..., None].expand(B_s, K_act, OP_DIM)))
        top_l.append(top_idx)

    ZR = torch.cat(zr_l, dim=0)     # (N, 8, 384)
    CTX = torch.cat(ctx_l, dim=0)   # (N, 8, 384)
    TGT = torch.cat(tgt_l, dim=0)   # (N, 8, 384)
    TOP = torch.cat(top_l, dim=0)   # (N, 8)
    K_act = TOP.shape[1]

    # Select fixed query set: 120 clips per main stratum (combo, chain_s1, chain_trans, chain_s2) = 480 queries!
    rng = np.random.default_rng(13310 + seed)
    q_clip_list = []
    for st_id in (0, 1, 2, 3):
        idxs = torch.where(strat_all == st_id)[0].cpu().numpy()
        sel = rng.choice(idxs, size=min(120, len(idxs)), replace=False)
        q_clip_list.append(sel)
    q_clips = np.concatenate(q_clip_list, axis=0)
    q_clips_t = torch.from_numpy(q_clips).to(device)
    Q_clips = len(q_clips)
    Q = Q_clips * K_act

    zr_q = ZR[q_clips_t].reshape(Q, OP_DIM)
    ctx_q = CTX[q_clips_t].reshape(Q, OP_DIM)
    tgt_q = TGT[q_clips_t].reshape(Q, OP_DIM)
    cell_q = TOP[q_clips_t].reshape(Q)
    ep_q = ep_all[q_clips_t][:, None].expand(Q_clips, K_act).reshape(Q)
    task_q = task_all[q_clips_t][:, None].expand(Q_clips, K_act).reshape(Q)
    src_q = src_all[q_clips_t][:, None].expand(Q_clips, K_act).reshape(Q)
    strat_q = strat_all[q_clips_t][:, None].expand(Q_clips, K_act).reshape(Q)
    grip_q = grip_all[q_clips_t][:, None].expand(Q_clips, K_act).reshape(Q)
    act_q = act_n_all[q_clips_t][:, None, :].expand(Q_clips, K_act, -1).reshape(Q, -1)
    cam_q = cell_q // NUM_PATCHES_4X4
    sp_q = cell_q % NUM_PATCHES_4X4

    # Null baseline (invariant to M!)
    pred_null = rm.forward_pred(ctx_q, torch.zeros_like(zr_q), cell_q, None)
    l_null_v = rm.per_cell_pred_loss(pred_null, tgt_q)

    # Pre-split all N clips into Chain (src=0) and Combo (src=1) so every candidate pool M matches 176:80 ratio!
    all_chain_clips = torch.where(src_all == 0)[0].cpu().numpy()
    all_combo_clips = torch.where(src_all == 1)[0].cpu().numpy()

    stratum_masks = {
        "all_queries": torch.ones(Q, device=device, dtype=torch.bool),
        "combo": strat_q == 0,
        "chain_all": strat_q != 0,
        "chain_stage1": strat_q == 1,
        "chain_transition": strat_q == 2,
        "chain_stage2": strat_q == 3,
    }

    results_by_M: Dict[str, Any] = {}
    for M in pool_sizes:
        # Target Chain:Combo composition = 176:80 = 68.75% : 31.25%
        # Sample M+1 clips into donor pool (if a query is in the pool, exclude its own ep; if not, mask 1 extra clip so EXACT M clips!)
        n_d_ch = min(len(all_chain_clips), int(round((M + 1) * (176.0 / 256.0))))
        n_d_co = min(len(all_combo_clips), (M + 1) - n_d_ch)
        if n_d_ch + n_d_co < M + 1:
            n_d_ch = min(len(all_chain_clips), (M + 1) - n_d_co)
        D_clips = n_d_ch + n_d_co

        rep_stats: Dict[str, List[Dict[str, float]]] = {sn: [] for sn in stratum_masks}
        for r_i in range(n_repeats):
            d_ch = rng.choice(all_chain_clips, size=n_d_ch, replace=False)
            d_co = rng.choice(all_combo_clips, size=n_d_co, replace=False)
            d_clips = np.concatenate([d_ch, d_co], axis=0)
            rng.shuffle(d_clips)
            d_clips_t = torch.from_numpy(d_clips).to(device)
            D = D_clips * K_act

            zr_d = ZR[d_clips_t].reshape(D, OP_DIM)
            cell_d = TOP[d_clips_t].reshape(D)
            ep_d = ep_all[d_clips_t][:, None].expand(D_clips, K_act).reshape(D)
            task_d = task_all[d_clips_t][:, None].expand(D_clips, K_act).reshape(D)
            src_d = src_all[d_clips_t][:, None].expand(D_clips, K_act).reshape(D)
            strat_d = strat_all[d_clips_t][:, None].expand(D_clips, K_act).reshape(D)
            grip_d = grip_all[d_clips_t][:, None].expand(D_clips, K_act).reshape(D)
            act_d = act_n_all[d_clips_t][:, None, :].expand(D_clips, K_act, -1).reshape(D, -1)
            cam_d = cell_d // NUM_PATCHES_4X4
            sp_d = cell_d % NUM_PATCHES_4X4

            # Enforce EXACT M candidate clips (M*8 cells) per query by masking 1 extra donor if query not in d_clips
            ep_valid_clip = ep_all[q_clips_t][:, None] != ep_all[d_clips_t][None, :]  # (Q_clips, D_clips)
            # For any query row with D_clips valid donors (not in d_clips), drop the last donor column so exact M!
            extra_drop = ep_valid_clip.sum(dim=1) > M
            if extra_drop.any():
                ep_valid_clip[extra_drop, -1] = False
            valid_cell_mask = ep_valid_clip[:, None, :, None].expand(Q_clips, K_act, D_clips, K_act).reshape(Q, D)

            # Compute router weights with pure-LIBERO 2D detrending and fixed K=16
            zq_det = detrend_2d_spatial_position(zr_q, sp_q)
            zd_det = detrend_2d_spatial_position(zr_d, sp_d)
            qn = F.normalize(rm.q_proj(zq_det) + rm.cam_emb(cam_q), dim=-1, eps=1e-6)
            kn = F.normalize(rm.k_proj(zd_det) + rm.cam_emb(cam_d), dim=-1, eps=1e-6)
            temp = rm.log_temp.exp().clamp(0.05, 0.50)
            scores = (qn @ kn.T) / temp
            scores_m = scores.masked_fill(~valid_cell_mask, -1e9)
            _, topk_idx = torch.topk(scores_m, k=CELL_TOP_K_DONORS, dim=-1)  # (Q, 16)
            topk_mask = torch.zeros_like(valid_cell_mask).scatter_(1, topk_idx, True)
            W = torch.softmax(scores.masked_fill(~topk_mask, -1e9), dim=-1)
            W = W * topk_mask.to(dtype=W.dtype)
            W = W / W.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            top1_idx = topk_idx[:, 0]

            assert int((ep_q == ep_d[top1_idx]).sum().item()) == 0, "Same-trajectory donor leaked!"
            assert int(valid_cell_mask.sum(dim=-1).min().item()) == M * K_act, (
                f"Expected exact {M*K_act} valid donor cells, got {valid_cell_mask.sum(dim=-1).min().item()}"
            )

            z_soft = W @ zr_d
            pred_soft = rm.forward_pred(ctx_q, z_soft, cell_q, None)
            l_soft_v = rm.per_cell_pred_loss(pred_soft, tgt_q)
            mse_v = (pred_soft - tgt_q).square().mean(dim=-1)
            w_ent_v = -(W * W.clamp_min(1e-8).log()).sum(dim=-1)
            w_max_v = W.max(dim=-1).values

            # Top-K compatibility arrays (Q, 16)
            tk_same_src = (src_d[topk_idx] == src_q[:, None]).float().mean(dim=-1)
            tk_same_task = (task_d[topk_idx] == task_q[:, None]).float().mean(dim=-1)
            tk_same_strat = (strat_d[topk_idx] == strat_q[:, None]).float().mean(dim=-1)
            tk_same_grip = (grip_d[topk_idx] == grip_q[:, None]).float().mean(dim=-1)
            tk_same_cam = (cam_d[topk_idx] == cam_q[:, None]).float().mean(dim=-1)
            tk_cross_pos = (sp_d[topk_idx] != sp_q[:, None]).float().mean(dim=-1)
            # Action cosine between query clip and each Top-K donor clip
            tk_act_cos = (act_q[:, None, :] * act_d[topk_idx]).sum(dim=-1)  # (Q, 16)
            tk_behav_compat = ((grip_d[topk_idx] == grip_q[:, None]) & (tk_act_cos > 0.30)).float().mean(dim=-1)
            tk_act_cos_mean = tk_act_cos.mean(dim=-1)

            cov_all = compute_router_coverage_stats(W)

            for sn, sm in stratum_masks.items():
                tv = (tgt_q[sm] - tgt_q[sm].mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
                r2 = float(1.0 - mse_v[sm].mean().item() / tv.item())
                null_mse = (pred_null[sm] - tgt_q[sm]).square().mean().item()
                null_r2 = float(1.0 - null_mse / tv.item())
                rep_stats[sn].append({
                    "r2": r2,
                    "null_r2": null_r2,
                    "r2_gain_over_null": r2 - null_r2,
                    "soft_loss": float(l_soft_v[sm].mean().item()),
                    "null_loss": float(l_null_v[sm].mean().item()),
                    "gain_vs_null": float((l_null_v[sm] - l_soft_v[sm]).mean().item()),
                    "pos_gain_null_frac": float((l_soft_v[sm] < l_null_v[sm]).float().mean().item()),
                    "topk_same_source_frac": float(tk_same_src[sm].mean().item()),
                    "topk_same_task_frac": float(tk_same_task[sm].mean().item()),
                    "topk_same_phase_frac": float(tk_same_strat[sm].mean().item()),
                    "topk_same_grip_frac": float(tk_same_grip[sm].mean().item()),
                    "topk_act_cos": float(tk_act_cos_mean[sm].mean().item()),
                    "topk_behav_compat_frac": float(tk_behav_compat[sm].mean().item()),
                    "topk_same_cam_frac": float(tk_same_cam[sm].mean().item()),
                    "topk_cross_pos_frac": float(tk_cross_pos[sm].mean().item()),
                    "w_entropy": float(w_ent_v[sm].mean().item()),
                    "w_eff_k": float(torch.exp(w_ent_v[sm]).mean().item()),
                    "w_max": float(w_max_v[sm].mean().item()),
                    "active_donor_frac": cov_all["active_donor_frac"],
                    "eff_donor_pool_frac": cov_all["eff_donor_pool_frac"],
                })

        results_by_M[f"M_{M}"] = {
            "M_clips": int(M),
            "M_cells": int(M * K_act),
            "K_donors": CELL_TOP_K_DONORS,
            "n_repeats": int(n_repeats),
            "strata": {
                sn: {k: round(float(np.mean([d[k] for d in lst])), 5) for k in lst[0]}
                for sn, lst in rep_stats.items()
            },
        }

    # Compute explicit pool-size deltas: M=255 vs 127 and M=511 vs 127 per stratum
    deltas: Dict[str, Any] = {}
    if "M_127" in results_by_M and "M_255" in results_by_M:
        for pair_nm, hi_k, lo_k in (
            ("255_minus_127", "M_255", "M_127"),
            ("511_minus_255", "M_511", "M_255"),
            ("511_minus_127", "M_511", "M_127"),
        ):
            if hi_k not in results_by_M or lo_k not in results_by_M:
                continue
            deltas[pair_nm] = {}
            for sn in stratum_masks:
                hi = results_by_M[hi_k]["strata"][sn]
                lo = results_by_M[lo_k]["strata"][sn]
                deltas[pair_nm][sn] = {
                    "delta_r2": round(hi["r2"] - lo["r2"], 5),
                    "delta_gain_vs_null": round(hi["gain_vs_null"] - lo["gain_vs_null"], 5),
                    "delta_topk_same_phase": round(hi["topk_same_phase_frac"] - lo["topk_same_phase_frac"], 5),
                    "delta_topk_same_task": round(hi["topk_same_task_frac"] - lo["topk_same_task_frac"], 5),
                    "delta_topk_behav_compat": round(hi["topk_behav_compat_frac"] - lo["topk_behav_compat_frac"], 5),
                    "delta_w_entropy": round(hi["w_entropy"] - lo["w_entropy"], 5),
                }

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out = {
        "model": model_key,
        "label": resolve_model_artifacts(model_key)["label"],
        "n_query_clips": Q_clips,
        "n_query_cells": Q,
        "query_counts_by_stratum": {sn: int(sm.sum().item() // K_act) for sn, sm in stratum_masks.items()},
        "by_pool_size": results_by_M,
        "pool_size_deltas": deltas,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    print(f"[PoolSweep:{model_key}] ({out['elapsed_sec']}s)", flush=True)
    for sn in ("all_queries", "combo", "chain_stage1", "chain_transition", "chain_stage2"):
        vals = [f"M={M}: R2={results_by_M[f'M_{M}']['strata'][sn]['r2']:.4f} Gain={results_by_M[f'M_{M}']['strata'][sn]['gain_vs_null']:+.4f} Compat={results_by_M[f'M_{M}']['strata'][sn]['topk_behav_compat_frac']*100:.1f}% H={results_by_M[f'M_{M}']['strata'][sn]['w_entropy']:.3f}" for M in pool_sizes]
        print(f"  {sn:16s} | " + " || ".join(vals), flush=True)
    return out


# ===========================================================================
# Part 0.3: D13.2-A vs D3 Goal Chain Per-Task Paired Analysis, both_step1,
#           Step-1 Timing, Remaining Time & s1_only_timeout Failure Decomposition
# ===========================================================================

def _load_replay_rows(replay_dir: Path) -> Optional[List[Dict[str, Any]]]:
    p_def = replay_dir / "default" / "timing_results.csv"
    p_shf = replay_dir / "shifted" / "timing_results.csv"
    if not (p_def.is_file() and p_shf.is_file()):
        return None
    rows: List[Dict[str, Any]] = []
    for proto, p in (("default", p_def), ("shifted", p_shf)):
        with open(p, newline="") as f:
            r_list = list(csv.DictReader(f))
        r_list.sort(key=lambda r: (r["task"], int(r["layout"])))
        for r in r_list:
            r["prompt_mode"] = proto
            rows.append(r)
    return rows


def run_part03_chain_d13_2_a_vs_d3(
    *,
    seed: int = DEFAULT_SEED,
    replay_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Full paired analysis of D13.2-A vs D3 on LIBERO Goal Chain (N=1,000) + timing/timeout breakdown."""
    art_a = resolve_model_artifacts("d13_2_a", seed=seed)
    art_d3 = resolve_model_artifacts("d3_cell_reuse", seed=seed)
    run_a = load_eval_run(Path(art_a["s42_eval"]["chain"]), "chain")
    run_d3 = load_eval_run(Path(art_d3["s42_eval"]["chain"]), "chain")
    assert run_a is not None and run_d3 is not None

    # 1. Overall & protocol-split paired stats
    overall = paired_episode_test(run_a["succ_vec"], run_d3["succ_vec"], seed=13350)
    is_def = run_a["is_def"]
    def_pair = paired_episode_test(run_a["succ_vec"][is_def], run_d3["succ_vec"][is_def], seed=13351)
    shf_pair = paired_episode_test(run_a["succ_vec"][~is_def], run_d3["succ_vec"][~is_def], seed=13352)

    # Step-1 ever paired test
    s1_pair = paired_episode_test(run_a["step1_vec"], run_d3["step1_vec"], seed=13353)
    s1_def_pair = paired_episode_test(run_a["step1_vec"][is_def], run_d3["step1_vec"][is_def], seed=13354)
    s1_shf_pair = paired_episode_test(run_a["step1_vec"][~is_def], run_d3["step1_vec"][~is_def], seed=13355)

    # Exact both_step1 decomposition (D13.2-A relative to Ref D3)
    both_s1_all = chain_both_step1_decomp(run_d3, run_a)
    both_s1_def = chain_both_step1_decomp(
        {"step1_vec": run_d3["step1_vec"][is_def], "succ_vec": run_d3["succ_vec"][is_def]},
        {"step1_vec": run_a["step1_vec"][is_def], "succ_vec": run_a["succ_vec"][is_def]},
    )
    both_s1_shf = chain_both_step1_decomp(
        {"step1_vec": run_d3["step1_vec"][~is_def], "succ_vec": run_d3["succ_vec"][~is_def]},
        {"step1_vec": run_a["step1_vec"][~is_def], "succ_vec": run_a["succ_vec"][~is_def]},
    )

    # 2. Failure-type paired transition matrix (D3 -> D13.2-A)
    trans_counts = Counter(zip(run_d3["ftype_list"], run_a["ftype_list"]))
    ft_order = [
        "success", "step1_only_timeout", "step1_regressed",
        "grasped_no_subgoal", "never_grasped_or_approach_fail", "wrong_task_executed",
    ]
    trans_matrix = {
        f_d3: {f_a: int(trans_counts.get((f_d3, f_a), 0)) for f_a in ft_order}
        for f_d3 in ft_order
    }
    # Specifically inspect the D3=success -> D13.2-A=fail ("lost episodes") and D3=fail -> D13.2-A=success ("gained")
    lost_breakdown = Counter(
        fa for fd3, fa in zip(run_d3["ftype_list"], run_a["ftype_list"]) if fd3 == "success" and fa != "success"
    )
    gained_breakdown = Counter(
        fd3 for fd3, fa in zip(run_d3["ftype_list"], run_a["ftype_list"]) if fd3 != "success" and fa == "success"
    )

    # 3. Per-task paired breakdown (all 10 Chain tasks)
    tasks_arr = np.array(run_a["task_list"])
    ft_a = np.array(run_a["ftype_list"])
    ft_d3 = np.array(run_d3["ftype_list"])
    per_task_rows = []
    for t in sorted(set(run_a["task_list"])):
        m = tasks_arr == t
        pt_sr = paired_episode_test(run_a["succ_vec"][m], run_d3["succ_vec"][m], seed=13360)
        pt_s1 = paired_episode_test(run_a["step1_vec"][m], run_d3["step1_vec"][m], seed=13361)
        both_m = (run_d3["step1_vec"][m] == 1) & (run_a["step1_vec"][m] == 1)
        bs1_pt = (
            paired_episode_test(run_a["succ_vec"][m][both_m], run_d3["succ_vec"][m][both_m], seed=13362)
            if int(both_m.sum()) > 0 else None
        )
        per_task_rows.append({
            "task": t,
            "n": int(m.sum()),
            "d3_sr_pct": pt_sr["b_pct"],
            "d13_2_a_sr_pct": pt_sr["a_pct"],
            "delta_sr_pp": pt_sr["diff_pp"],
            "sr_mcnemar_p": pt_sr["mcnemar_p"],
            "d3_def_sr_pct": round(float(run_d3["succ_vec"][m & is_def].mean() * 100.0), 1),
            "d13_2_a_def_sr_pct": round(float(run_a["succ_vec"][m & is_def].mean() * 100.0), 1),
            "d3_shf_sr_pct": round(float(run_d3["succ_vec"][m & (~is_def)].mean() * 100.0), 1),
            "d13_2_a_shf_sr_pct": round(float(run_a["succ_vec"][m & (~is_def)].mean() * 100.0), 1),
            "d3_s1_pct": pt_s1["b_pct"],
            "d13_2_a_s1_pct": pt_s1["a_pct"],
            "delta_s1_pp": pt_s1["diff_pp"],
            "d3_s2_given_s1_pct": run_d3["per_task"][t]["s2_given_s1_pct"],
            "d13_2_a_s2_given_s1_pct": run_a["per_task"][t]["s2_given_s1_pct"],
            "both_s1_n": int(both_m.sum()),
            "both_s1_d3_pct": bs1_pt["b_pct"] if bs1_pt else None,
            "both_s1_d13_2_a_pct": bs1_pt["a_pct"] if bs1_pt else None,
            "both_s1_delta_pp": bs1_pt["diff_pp"] if bs1_pt else None,
            "d3_s1_to": int((ft_d3[m] == "step1_only_timeout").sum()),
            "d13_2_a_s1_to": int((ft_a[m] == "step1_only_timeout").sum()),
            "delta_s1_to": int((ft_a[m] == "step1_only_timeout").sum() - (ft_d3[m] == "step1_only_timeout").sum()),
            "d3_grasp_no_sg": int((ft_d3[m] == "grasped_no_subgoal").sum()),
            "d13_2_a_grasp_no_sg": int((ft_a[m] == "grasped_no_subgoal").sum()),
        })
    per_task_rows.sort(key=lambda r: r["delta_sr_pp"])

    # 4. Instrumented Timing & s1_only_timeout Failure Decomposition (if replay available)
    timing_analysis: Optional[Dict[str, Any]] = None
    if replay_root is None:
        replay_root = D13_3_PHASE0_DIR / "chain_timing_replay"
    rows_d3_t = _load_replay_rows(replay_root / "d3_cell_reuse")
    rows_a_t = _load_replay_rows(replay_root / "d13_2_a")
    if rows_d3_t is not None and rows_a_t is not None and len(rows_d3_t) == 1000 and len(rows_a_t) == 1000:
        def _summarize_timing(rows: List[Dict[str, Any]], ref_run: Dict[str, Any]) -> Dict[str, Any]:
            succ = np.array([1 if str(r["demo_following_success"]).lower() == "true" else 0 for r in rows])
            s1_ever = np.array([1 if str(r["step1_ever"]).lower() == "true" else 0 for r in rows])
            s1_step = np.array([int(r["step1_first_step"]) for r in rows], dtype=np.int64)
            rem_step = np.array([int(r["remaining_steps"]) for r in rows], dtype=np.int64)
            tot_step = np.array([int(r["steps"]) for r in rows], dtype=np.int64)
            ft = np.array([r["failure_type"] for r in rows])
            sub_ft = np.array([r["s1_to_subtype"] for r in rows])
            post_eef = np.array([float(r["post_s1_eef_path_m"]) for r in rows])
            post_obj = np.array([float(r["post_s1_max_obj_disp_m"]) for r in rows])
            post_s2_obj = np.array([float(r["post_s1_step2_obj_disp_m"]) for r in rows])
            post_grip = np.array([int(r["post_s1_grip_closed_steps"]) for r in rows])

            exact_match_sr = float((succ == ref_run["succ_vec"]).mean())
            m_s1 = s1_ever == 1
            m_succ = ft == "success"
            m_to = ft == "step1_only_timeout"

            def _qstats(arr: np.ndarray) -> Dict[str, float]:
                if len(arr) == 0:
                    return {"n": 0}
                return {
                    "n": int(len(arr)),
                    "mean": round(float(arr.mean()), 1),
                    "median": round(float(np.median(arr)), 1),
                    "p25": round(float(np.percentile(arr, 25)), 1),
                    "p75": round(float(np.percentile(arr, 75)), 1),
                    "p90": round(float(np.percentile(arr, 90)), 1),
                }

            to_sub_counts = Counter(sub_ft[m_to].tolist())
            return {
                "replay_sr_pct": round(float(succ.mean() * 100.0), 2),
                "official_sr_pct": ref_run["sr_pct"],
                "episode_match_vs_official_pct": round(100.0 * exact_match_sr, 2),
                "step1_first_step_all_s1": _qstats(s1_step[m_s1]),
                "remaining_steps_all_s1": _qstats(rem_step[m_s1]),
                "step1_first_step_success": _qstats(s1_step[m_succ]),
                "remaining_steps_success": _qstats(rem_step[m_succ]),
                "step2_exec_duration_success": _qstats(tot_step[m_succ] - s1_step[m_succ]),
                "step1_first_step_s1_to": _qstats(s1_step[m_to]),
                "remaining_steps_s1_to": _qstats(rem_step[m_to]),
                "s1_to_count": int(m_to.sum()),
                "s1_to_subtypes": dict(to_sub_counts),
                "s1_to_post_s1_eef_path_med_m": round(float(np.median(post_eef[m_to])), 3) if m_to.any() else 0.0,
                "s1_to_post_s1_max_obj_disp_med_m": round(float(np.median(post_obj[m_to])), 3) if m_to.any() else 0.0,
                "s1_to_post_s1_s2_obj_disp_med_m": round(float(np.median(post_s2_obj[m_to])), 3) if m_to.any() else 0.0,
                "s1_to_post_s1_grip_closed_med_steps": round(float(np.median(post_grip[m_to])), 1) if m_to.any() else 0.0,
                "s1_to_frac_rem_lt_180": round(float((rem_step[m_to] < 180).mean() * 100.0), 1) if m_to.any() else 0.0,
                "s1_to_frac_rem_ge_250": round(float((rem_step[m_to] >= 250).mean() * 100.0), 1) if m_to.any() else 0.0,
            }

        # Paired timing comparison on `both_step1` episodes!
        s1_d3 = np.array([int(r["step1_first_step"]) for r in rows_d3_t])
        s1_a = np.array([int(r["step1_first_step"]) for r in rows_a_t])
        rem_d3 = np.array([int(r["remaining_steps"]) for r in rows_d3_t])
        rem_a = np.array([int(r["remaining_steps"]) for r in rows_a_t])
        ft_d3_r = np.array([r["failure_type"] for r in rows_d3_t])
        ft_a_r = np.array([r["failure_type"] for r in rows_a_t])
        sub_a_r = np.array([r["s1_to_subtype"] for r in rows_a_t])
        both_s1_r = (s1_d3 >= 0) & (s1_a >= 0)
        # Subset where D3 succeeded AND D13.2-A got s1_only_timeout!
        d3_succ_a_to = (ft_d3_r == "success") & (ft_a_r == "step1_only_timeout")

        # Remaining-time binned conditional P(Step2 | Step1, remaining_steps in bin)
        rem_bins = [(0, 150), (150, 250), (250, 350), (350, 551)]
        binned_cond = {}
        for lo, hi in rem_bins:
            mb_d3 = (s1_d3 >= 0) & (rem_d3 >= lo) & (rem_d3 < hi)
            mb_a = (s1_a >= 0) & (rem_a >= lo) & (rem_a < hi)
            binned_cond[f"rem_{lo}_{hi}"] = {
                "d3_n": int(mb_d3.sum()),
                "d3_s2_sr_pct": round(float((ft_d3_r[mb_d3] == "success").mean() * 100.0), 1) if mb_d3.any() else None,
                "d13_2_a_n": int(mb_a.sum()),
                "d13_2_a_s2_sr_pct": round(float((ft_a_r[mb_a] == "success").mean() * 100.0), 1) if mb_a.any() else None,
            }

        timing_analysis = {
            "d3_cell_reuse": _summarize_timing(rows_d3_t, run_d3),
            "d13_2_a": _summarize_timing(rows_a_t, run_a),
            "paired_both_step1_timing": {
                "n_both_s1": int(both_s1_r.sum()),
                "d3_s1_step_mean": round(float(s1_d3[both_s1_r].mean()), 1),
                "d13_2_a_s1_step_mean": round(float(s1_a[both_s1_r].mean()), 1),
                "delta_s1_step_mean_A_minus_D3": round(float((s1_a[both_s1_r] - s1_d3[both_s1_r]).mean()), 1),
                "d3_rem_step_mean": round(float(rem_d3[both_s1_r].mean()), 1),
                "d13_2_a_rem_step_mean": round(float(rem_a[both_s1_r].mean()), 1),
                "delta_rem_step_mean_A_minus_D3": round(float((rem_a[both_s1_r] - rem_d3[both_s1_r]).mean()), 1),
                "delta_s1_step_median_A_minus_D3": round(float(np.median(s1_a[both_s1_r] - s1_d3[both_s1_r])), 1),
            },
            "d3_success_but_d13_2_a_s1_timeout": {
                "n": int(d3_succ_a_to.sum()),
                "d3_s1_step_mean": round(float(s1_d3[d3_succ_a_to].mean()), 1) if d3_succ_a_to.any() else None,
                "d13_2_a_s1_step_mean": round(float(s1_a[d3_succ_a_to].mean()), 1) if d3_succ_a_to.any() else None,
                "d13_2_a_rem_step_mean": round(float(rem_a[d3_succ_a_to].mean()), 1) if d3_succ_a_to.any() else None,
                "d13_2_a_rem_step_median": round(float(np.median(rem_a[d3_succ_a_to])), 1) if d3_succ_a_to.any() else None,
                "subtypes": dict(Counter(sub_a_r[d3_succ_a_to].tolist())),
            },
            "s2_sr_by_remaining_time_bin": binned_cond,
        }

    out = {
        "overall_paired": overall,
        "default_paired": def_pair,
        "shifted_paired": shf_pair,
        "step1_ever_paired": {"pooled": s1_pair, "default": s1_def_pair, "shifted": s1_shf_pair},
        "both_step1_decomp_A_vs_D3": {"pooled": both_s1_all, "default": both_s1_def, "shifted": both_s1_shf},
        "failure_transition_D3_to_A": trans_matrix,
        "lost_episodes_D3succ_Afail": dict(lost_breakdown),
        "gained_episodes_D3fail_Asucc": dict(gained_breakdown),
        "per_task": per_task_rows,
        "timing_and_s1_timeout_decomp": timing_analysis,
    }
    print(
        f"[Phase0.3 Chain D13.2-A vs D3] Overall={overall['diff_pp']:+.2f}pp (p={overall['mcnemar_p']:.4f}) | "
        f"Def={def_pair['diff_pp']:+.2f}pp, Shf={shf_pair['diff_pp']:+.2f}pp | "
        f"Step1={s1_pair['diff_pp']:+.2f}pp | both_s1({both_s1_all['both_s1']}) ΔS2={both_s1_all['both_s1_paired']['diff_pp']:+.2f}pp "
        f"(p={both_s1_all['both_s1_paired']['mcnemar_p']:.4f}) | "
        f"Lost={dict(lost_breakdown)}",
        flush=True,
    )
    if timing_analysis:
        ta_d3 = timing_analysis["d3_cell_reuse"]
        ta_a = timing_analysis["d13_2_a"]
        pb = timing_analysis["paired_both_step1_timing"]
        print(
            f"  [Timing] Replay match vs official: D3={ta_d3['episode_match_vs_official_pct']}%, A={ta_a['episode_match_vs_official_pct']}% | "
            f"both_s1 Δs1_step(A-D3)={pb['delta_s1_step_mean_A_minus_D3']:+.1f} steps | "
            f"s1_to subtypes: D3={ta_d3['s1_to_subtypes']} vs A={ta_a['s1_to_subtypes']}",
            flush=True,
        )
    return out


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--parts", nargs="+", default=["all"],
        choices=("all", "audit", "pool_sweep", "chain_decomp"),
    )
    p.add_argument("--models", nargs="+", default=["d13_2_a"])
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--droid-cache-dir", type=Path, default=None)
    p.add_argument("--pool-repeats", type=int, default=8)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    parts = ["audit", "pool_sweep", "chain_decomp"] if "all" in args.parts else list(args.parts)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_path = args.out or (D13_3_PHASE0_DIR / f"phase0_diagnostics_s{args.seed}.json")
    data: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"seed": int(args.seed)}

    if "audit" in parts:
        data["part01_batch_stat_audit"] = run_part01_batch_stat_audit(
            device, seed=args.seed, droid_cache_dir=args.droid_cache_dir
        )
        atomic_write_json(data, out_path)

    if "pool_sweep" in parts:
        bank = build_libero_stratified_val_bank(seed=13302)
        if "part02_pool_size_sweep" not in data:
            data["part02_pool_size_sweep"] = {}
        for mk in args.models:
            data["part02_pool_size_sweep"][mk] = evaluate_libero_pool_size_sweep(
                mk, bank, device, pool_sizes=(127, 255, 511), n_repeats=args.pool_repeats, seed=args.seed
            )
            atomic_write_json(data, out_path)

    if "chain_decomp" in parts:
        data["part03_chain_d13_2_a_vs_d3"] = run_part03_chain_d13_2_a_vs_d3(seed=args.seed)
        atomic_write_json(data, out_path)

    print(f"[Phase0 DONE] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
