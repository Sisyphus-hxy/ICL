#!/usr/bin/env python3
"""D4.2 Unified Pairwise Dynamics Graph, Donor Precision@K / NDCG@K & Same-BG Stage Margin Diagnostics.

Evaluates ALL arms (`d2_e38b`, `d2_continue`, `d41_full`, `d42_l`, `d42_ln`) on the exact same
held-out Chain Val kinematics (500 eps) & Combination Unseen-10 Test kinematics (`N=1,024` clips,
seed=4204, 100% aligned with D4 and D4.1):
  1. Same-BG Stage Margin (`cos`, `d2_router`, `u_ij`, `hybrid`, `pz`).
  2. Cross-Scene / Cross-Object / Cross-Position / Cross-Task mAP & R@1.
  3. Donor Precision@1/4/8/16 (`P@1`, `P@4`, `P@8`, `P@16`) & `NDCG@4/8/16` (for `cosine`,
     `d2_router`, `u_ij`, `hybrid`, and spatial student `pz`).
  4. Held-out Pair Predictive Gain (Bilinear & Full 32x384 Spatial FiLM, Local & Stage).
  5. `z_op` Geometry (`eRank_tok`, `eRank_clip`, `std`, `Anisotropy`) & Graph Health.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from e34.eval_repr_multidata import _extract_combo_test_3d_kinematics
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d2.pretrain import _compute_token_geom
from exp_d.d3.model import detrend_2d_spatial_position
from exp_d.d4.model import build_cross_episode_mask, compute_dynamics_distribution
from exp_d.d4.pretrain import _gini
from exp_d.d4_1.model import compute_hybrid_edge_distribution
from exp_d.d4_2.model import D42BehaviorModel, load_d2_and_d4_warmup_into_d42

from exp_d.d4_2 import (
    BILINEAR_NULL_MARGIN,
    BILINEAR_TAU_U,
    CHUNK_FRAMES_S4,
    D2_E38B_ENCODER_EMA_CKPT,
    D41_FULL_ENCODER_EMA_CKPT,
    D42_DIAG_DIR,
    D4_WARMUP_CKPT,
    DEFAULT_SEED,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    HYBRID_GAMMA_DYN,
    HYBRID_NULL_PRIOR_RATIO,
    HYBRID_TOP_K,
    TEMPORAL_STRIDE_S4,
    ensure_dirs,
    variant_pretrain_dir,
)

ALL_DIAG_ARMS = ("d2_e38b", "d2_continue", "d41_full", "d42_l", "d42_l_v2", "d42_l_v3", "d42_ln", "d42_ln_s0", "d42_ln_lite")


def _rank_metrics_full(
    score_mat: torch.Tensor,
    cand_mask: torch.Tensor,
    pos_mask: torch.Tensor,
    ks: tuple[int, ...] = (1, 4, 8, 16),
) -> Dict[str, float]:
    """Compute mAP, R@1, R@5, Precision@1/4/8/16, and NDCG@4/8/16 for directed score matrix `(Q, N)`."""
    sm = score_mat.masked_fill(~cand_mask, -1e9)
    order = torch.argsort(sm, dim=-1, descending=True)
    ps = torch.gather(pos_mask, 1, order).float()
    n_pos = ps.sum(dim=-1)
    valid_q = n_pos > 0
    if not valid_q.any():
        out = {"map_pct": 0.0, "r1_pct": 0.0, "r5_pct": 0.0, "n_valid_q": 0}
        for k in ks:
            out[f"p@{k}_pct"] = 0.0
        for k in (4, 8, 16):
            out[f"ndcg@{k}_pct"] = 0.0
        return out

    ps_v = ps[valid_q]
    np_v = n_pos[valid_q]
    N = ps_v.shape[1]
    dev = ps_v.device

    r1 = float(ps_v[:, 0].mean().item())
    r5 = float((ps_v[:, : min(5, N)].sum(dim=-1) > 0).float().mean().item())
    ranks = torch.arange(1, N + 1, device=dev, dtype=torch.float32)[None, :]
    ap = float(((torch.cumsum(ps_v, dim=-1) / ranks * ps_v).sum(dim=-1) / np_v).mean().item())

    out: Dict[str, Any] = {
        "map_pct": round(100.0 * ap, 2),
        "r1_pct": round(100.0 * r1, 2),
        "r5_pct": round(100.0 * r5, 2),
        "n_valid_q": int(valid_q.sum().item()),
    }

    # Precision@K for K in (1, 4, 8, 16)
    for k in ks:
        ke = min(int(k), N)
        pk = float(ps_v[:, :ke].mean(dim=-1).mean().item())
        out[f"p@{k}_pct"] = round(100.0 * pk, 2)

    # Binary NDCG@K for K in (4, 8, 16)
    discounts = 1.0 / torch.log2(torch.arange(2, N + 2, device=dev, dtype=torch.float32))
    cum_disc = torch.cumsum(discounts, dim=0)  # cum_disc[m-1] = ideal DCG for m positives
    for k in (4, 8, 16):
        ke = min(int(k), N)
        dcg = (ps_v[:, :ke] * discounts[:ke][None, :]).sum(dim=-1)
        ideal_cnt = np_v.long().clamp(1, ke)
        idcg = cum_disc[ideal_cnt - 1].clamp_min(1e-8)
        ndcg = float((dcg / idcg).mean().item())
        out[f"ndcg@{k}_pct"] = round(100.0 * ndcg, 2)

    return out


def _load_model_for_diag(arm: str, seed: int, device: torch.device) -> D42BehaviorModel:
    if arm == "d2_e38b":
        model = D42BehaviorModel(init_seed=seed, rel_distill_enabled=False, stage_enabled=False, cf_enabled=False)
        load_d2_and_d4_warmup_into_d42(model, D2_E38B_ENCODER_EMA_CKPT, D4_WARMUP_CKPT)
        return model.to(device).eval()

    if arm == "d2_continue":
        ckpt = variant_pretrain_dir("d2_continue", seed) / "encoder_ema.pt"
        assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"
        model = D42BehaviorModel(init_seed=seed, rel_distill_enabled=False, stage_enabled=False, cf_enabled=False)
        load_d2_and_d4_warmup_into_d42(model, ckpt, D4_WARMUP_CKPT)
        return model.to(device).eval()

    if arm == "d41_full":
        ckpt = D41_FULL_ENCODER_EMA_CKPT
        assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"
        pl = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = pl.get("config") or {}
        model = D42BehaviorModel(
            init_seed=seed,
            rel_distill_enabled=True,
            stage_enabled=False,
            cf_enabled=False,
            gamma_dyn=float(cfg.get("gamma_dyn", HYBRID_GAMMA_DYN)),
            null_prior_ratio=float(cfg.get("null_prior_ratio", HYBRID_NULL_PRIOR_RATIO)),
            top_k_donors=int(cfg.get("top_k_donors", HYBRID_TOP_K)),
        )
        missing, unexpected = model.load_state_dict(pl["model_state_dict"], strict=False)
        bad_m = [k for k in missing if k != "target_y_stage_rms"]
        if bad_m or unexpected:
            raise RuntimeError(f"D4.1-Full load mismatch: bad_missing={bad_m}, unexpected={unexpected}")
        return model.to(device).eval()

    ckpt = variant_pretrain_dir(arm, seed) / "encoder_ema.pt"
    assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"
    pl = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = pl.get("config") or {}
    model = D42BehaviorModel(
        init_seed=seed,
        rel_distill_enabled=bool(cfg.get("rel_distill", True)),
        stage_enabled=bool(cfg.get("stage_target", True)),
        stage_bilinear_enabled=bool(cfg.get("stage_bilinear", False)),
        stage_horizon_cond=bool(cfg.get("stage_horizon_cond", False)),
        cf_enabled=bool(cfg.get("process_cf", False)),
        gamma_dyn=float(cfg.get("gamma_dyn", HYBRID_GAMMA_DYN)),
        null_prior_ratio=float(cfg.get("null_prior_ratio", HYBRID_NULL_PRIOR_RATIO)),
        top_k_donors=int(cfg.get("top_k_donors", HYBRID_TOP_K)),
    )
    model.load_state_dict(pl["model_state_dict"], strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def run_diagnostics_for_arm(
    arm: str,
    *,
    chain_kin: Dict[str, np.ndarray],
    combo_kin: Dict[str, np.ndarray],
    seed: int,
    device: torch.device,
    max_clips: int = 1024,
) -> Dict[str, Any]:
    model = _load_model_for_diag(arm, seed, device)
    out: Dict[str, Any] = {"arm": arm, "benchmarks": {}}

    for bm, kin in (("chain", chain_kin), ("combination", combo_kin)):
        bm_meta = load_benchmark_metadata_and_actions(bm)
        ep_base = int(bm_meta["ep_id_base"])
        idx = P4x4ShardIndex(
            p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
            s4_cache_dir=DINOV2_S4_CACHE_DIR,
            benchmark=bm,
        )
        N_all = len(kin["ep_arr"])
        rng = np.random.default_rng(4204)
        sel = np.sort(rng.choice(N_all, size=min(max_clips, N_all), replace=False))
        ep_arr = kin["ep_arr"][sel]
        fr_arr = kin["fr_arr"][sel]
        stage_arr = kin["manip_stage"][sel].astype(np.int64)
        grip_arr = kin["grip_bin"][sel].astype(np.int64)
        act_arr = kin["a7_seq"][sel].reshape(len(sel), -1).astype(np.float32)

        need_gids = sorted({ep_base + int(e) for e in np.unique(ep_arr).tolist()})
        s4_feats, loc_gid = idx.load_episodes_to_gpu(need_gids, device=device)

        N = len(sel)
        ep_t = torch.from_numpy(ep_arr.astype(np.int64)).to(device)
        fr_t = torch.from_numpy(fr_arr.astype(np.int64)).to(device)
        offs_map = torch.empty((max(int(ep_arr.max()) + 1, 1),), dtype=torch.long, device=device)
        lens_map = torch.empty_like(offs_map)
        for e in np.unique(ep_arr).tolist():
            o, ln = loc_gid[ep_base + int(e)]
            offs_map[int(e)] = o
            lens_map[int(e)] = ln

        step_c = torch.arange(CHUNK_FRAMES_S4, device=device, dtype=torch.long)[None, :]
        zop_l, ctx_l, tgt_l, top_cell_l = [], [], [], []
        for s in range(0, N, 128):
            e = min(s + 128, N)
            eb = ep_t[s:e]
            k0 = fr_t[s:e] // TEMPORAL_STRIDE_S4
            kc = torch.minimum(k0[:, None] + step_c, (lens_map[eb] - 1)[:, None])
            kf = torch.minimum(k0[:, None] + CHUNK_FRAMES_S4 + step_c, (lens_map[eb] - 1)[:, None])
            cc = s4_feats[offs_map[eb][:, None] + kc].float()
            cf = s4_feats[offs_map[eb][:, None] + kf].float()

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_t = model.encode_local_behavior(cc)
            zop_l.append(model.extract_z_op(b_t).float())
            anc = model.encode_e38b_anchor_signals(cc, None, cf, None)
            ctx_l.append(anc["ctx_reuse"])
            tgt_l.append(anc["tgt_reuse"])
            raw_motion = (cf - cc).norm(dim=-1).mean(dim=1).reshape(e - s, 32)
            top_cell_l.append(raw_motion.argmax(dim=-1))

        Z_op = torch.cat(zop_l, dim=0)
        CTX = torch.cat(ctx_l, dim=0)
        TGT = torch.cat(tgt_l, dim=0)
        top_c1 = torch.cat(top_cell_l, dim=0)
        g_op = _compute_token_geom(Z_op)

        pw = model.bilinear_pred.compute_pairwise_matrix(CTX, TGT, Z_op, z_op_self_detached=Z_op)
        E_null, E_ij, u_ij, E_self = pw["E_null"], pw["E_ij"], pw["u_ij"], pw["E_self"]
        valid = build_cross_episode_mask(ep_t, ep_t)
        P_dyn, W_don = compute_dynamics_distribution(u_ij, valid, tau_u=BILINEAR_TAU_U, null_margin=BILINEAR_NULL_MARGIN)

        hyb = compute_hybrid_edge_distribution(
            model.reuse_module, Z_op, Z_op, u_ij, ep_t, ep_t,
            gamma_dyn=model.gamma_dyn, null_prior_ratio=model.null_prior_ratio, top_k=model.top_k_donors,
        )
        s_beh, s_hyb = hyb["s_beh"], hyb["s_hyb"]
        W_d2, _, _, _, d2_t1_idx = model.reuse_module.compute_relation_weights(Z_op, Z_op, ep_t, ep_t)

        zn = F.normalize(Z_op.reshape(N, -1), dim=-1, eps=1e-6)
        cos_mat = zn @ zn.T

        has_pz = model.rel_distill_enabled and (model.rel_distill is not None)
        if has_pz:
            logits_all, logits_d, _, alpha = model.rel_distill.compute_student_logits(Z_op, Z_op, valid)
            valid_ext = torch.cat([valid, torch.ones((N, 1), device=device, dtype=torch.bool)], dim=-1)
            P_z = torch.softmax(logits_all.masked_fill(~valid_ext, -1e9), dim=-1)
            pz_scores = logits_d
        else:
            P_z = pz_scores = alpha = None

        # 1. Pair Predictive Gain (Bilinear & Full 32x384 Spatial FiLM)
        var_t = float((TGT - TGT.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
        e_null_m = float(E_null.mean().item())
        e_self_m = float(E_self.mean().item())
        e_rand = float(((E_ij * valid.float()).sum(dim=-1) / valid.float().sum(dim=-1).clamp_min(1.0)).mean().item())
        e_pair_exp = float(((P_dyn[:, :N] * E_ij).sum(dim=-1) + P_dyn[:, N] * E_null).mean().item())
        u_top1_idx = u_ij.masked_fill(~valid, -1e9).argmax(dim=-1)
        cos_top1_idx = cos_mat.masked_fill(~valid, -1e9).argmax(dim=-1)
        e_cos_top1 = float(E_ij.gather(1, cos_top1_idx[:, None]).squeeze(-1).mean().item())
        e_d2_top1 = float(E_ij.gather(1, d2_t1_idx[:, None]).squeeze(-1).mean().item())
        e_hyb_top1 = float(E_ij.gather(1, hyb["top1_don_idx"][:, None]).squeeze(-1).mean().item())

        pred_film_null = model.reuse_module.forward_pred(CTX, torch.zeros_like(Z_op))
        pred_film_d2_soft = model.reuse_module.forward_pred(CTX, torch.einsum("bn,nsd->bsd", W_d2, Z_op))
        pred_film_d2_t1 = model.reuse_module.forward_pred(CTX, Z_op[d2_t1_idx])
        pred_film_hyb_don = model.reuse_module.forward_pred(CTX, torch.einsum("bn,nsd->bsd", hyb["W_cond"], Z_op))
        pred_film_hyb_t1 = model.reuse_module.forward_pred(CTX, Z_op[hyb["top1_don_idx"]])

        pred_gain: Dict[str, Any] = {
            "null_r2": round(1.0 - e_null_m / var_t, 4),
            "self_r2": round(1.0 - e_self_m / var_t, 4),
            "rand_donor_r2": round(1.0 - e_rand / var_t, 4),
            "cos_top1_r2": round(1.0 - e_cos_top1 / var_t, 4),
            "d2_router_top1_r2": round(1.0 - e_d2_top1 / var_t, 4),
            "hyb_top1_r2": round(1.0 - e_hyb_top1 / var_t, 4),
            "dyn_exp_r2": round(1.0 - e_pair_exp / var_t, 4),
            "film_null_r2": round(float(1.0 - (pred_film_null - TGT).square().mean().item() / var_t), 4),
            "film_d2_soft_r2": round(float(1.0 - (pred_film_d2_soft - TGT).square().mean().item() / var_t), 4),
            "film_d2_top1_r2": round(float(1.0 - (pred_film_d2_t1 - TGT).square().mean().item() / var_t), 4),
            "film_hyb_soft_r2": round(float(1.0 - (pred_film_hyb_don - TGT).square().mean().item() / var_t), 4),
            "film_hyb_top1_r2": round(float(1.0 - (pred_film_hyb_t1 - TGT).square().mean().item() / var_t), 4),
        }
        if has_pz and P_z is not None:
            pz_t1_idx = P_z[:, :N].argmax(dim=-1)
            e_pz_t1 = float(E_ij.gather(1, pz_t1_idx[:, None]).squeeze(-1).mean().item())
            pred_film_pz_t1 = model.reuse_module.forward_pred(CTX, Z_op[pz_t1_idx])
            pred_gain.update({
                "pz_top1_r2": round(1.0 - e_pz_t1 / var_t, 4),
                "film_pz_top1_r2": round(float(1.0 - (pred_film_pz_t1 - TGT).square().mean().item() / var_t), 4),
            })

        # 2. Ground-truth behavior compatibility & Donor Precision@1/4/8/16, NDCG@4/8/16
        stage_t = torch.from_numpy(stage_arr).to(device)
        grip_t = torch.from_numpy(grip_arr).to(device)
        act_n = F.normalize(torch.from_numpy(act_arr).to(device), dim=-1, eps=1e-6)
        acos = act_n @ act_n.T
        beh_match = (stage_t[:, None] == stage_t[None, :]) & (grip_t[:, None] == grip_t[None, :]) & (acos > 0.5)
        beh_mismatch = (stage_t[:, None] != stage_t[None, :]) & (acos < 0.0)

        compat_mask = valid & beh_match
        incompat_mask = valid & beh_mismatch
        u_compat = float(u_ij[compat_mask].mean().item()) if compat_mask.any() else 0.0
        u_incompat = float(u_ij[incompat_mask].mean().item()) if incompat_mask.any() else 0.0

        rel_quality: Dict[str, Any] = {
            "gt_compat_mean_u": round(u_compat, 4),
            "gt_incompat_mean_u": round(u_incompat, 4),
            "gt_u_separation": round(u_compat - u_incompat, 4),
            "donor_gt_beh_w_d2": round(float((W_d2 * beh_match.float()).sum(dim=-1).mean().item()), 4),
            "donor_gt_beh_w_hyb": round(float((hyb["W_cond"] * beh_match.float()).sum(dim=-1).mean().item()), 4),
            "donor_gt_beh_t1_d2": round(float(beh_match[torch.arange(N, device=device), d2_t1_idx].float().mean().item()), 4),
            "donor_gt_beh_t1_hyb": round(float(beh_match[torch.arange(N, device=device), hyb["top1_don_idx"]].float().mean().item()), 4),
            "cross_ep_by_cosine": _rank_metrics_full(cos_mat, valid, valid & beh_match),
            "cross_ep_by_d2_router": _rank_metrics_full(s_beh, valid, valid & beh_match),
            "cross_ep_by_u_ij": _rank_metrics_full(u_ij, valid, valid & beh_match),
            "cross_ep_by_hybrid": _rank_metrics_full(s_hyb, valid, valid & beh_match),
        }
        if has_pz and pz_scores is not None:
            rel_quality["cross_ep_by_pz"] = _rank_metrics_full(pz_scores, valid, valid & beh_match)

        # 3. Cross-Scene / Cross-Object / Cross-Position / Cross-Task
        if bm == "chain":
            layout_t = torch.from_numpy(kin["layout_arr"][sel]).to(device)
            obj_t = torch.from_numpy(kin["obj_cat_arr"][sel]).to(device)
            cam_c1 = top_c1 // 16
            sp_c1 = top_c1 % 16
            cand_xsc = valid & (layout_t[:, None] != layout_t[None, :])
            cand_xobj = valid & (obj_t[:, None] != obj_t[None, :])
            cand_xpos = cand_xsc & (sp_c1[:, None] != sp_c1[None, :]) & (cam_c1[:, None] == cam_c1[None, :])
            for name, mat in (("cosine", cos_mat), ("d2_router", s_beh), ("u_ij", u_ij), ("hybrid", s_hyb)):
                rel_quality[f"xsc_by_{name}"] = _rank_metrics_full(mat, cand_xsc, cand_xsc & beh_match)
                rel_quality[f"xobj_by_{name}"] = _rank_metrics_full(mat, cand_xobj, cand_xobj & beh_match)
                rel_quality[f"xpos_by_{name}"] = _rank_metrics_full(mat, cand_xpos, cand_xpos & beh_match)
            z_c1 = Z_op[torch.arange(N, device=device), top_c1]
            z_c1_det = F.normalize(detrend_2d_spatial_position(z_c1, sp_c1), dim=-1, eps=1e-6)
            rel_quality["xpos_d3_cell_detrend"] = _rank_metrics_full(z_c1_det @ z_c1_det.T, cand_xpos, cand_xpos & beh_match)
            if has_pz and pz_scores is not None:
                rel_quality["xsc_by_pz"] = _rank_metrics_full(pz_scores, cand_xsc, cand_xsc & beh_match)
                rel_quality["xobj_by_pz"] = _rank_metrics_full(pz_scores, cand_xobj, cand_xobj & beh_match)
                rel_quality["xpos_by_pz"] = _rank_metrics_full(pz_scores, cand_xpos, cand_xpos & beh_match)
        else:
            tid_t = torch.from_numpy(kin["tid_arr"][sel]).to(device)
            cand_xtask = valid & (tid_t[:, None] != tid_t[None, :])
            for name, mat in (("cosine", cos_mat), ("d2_router", s_beh), ("u_ij", u_ij), ("hybrid", s_hyb)):
                rel_quality[f"xtask_by_{name}"] = _rank_metrics_full(mat, cand_xtask, cand_xtask & beh_match)
            if has_pz and pz_scores is not None:
                rel_quality["xtask_by_pz"] = _rank_metrics_full(pz_scores, cand_xtask, cand_xtask & beh_match)

        # 4. Same-Background, Different-Stage Discriminability (Cosine, D2 Router, u_ij, Hybrid, P^z)
        same_ep = (ep_t[:, None] == ep_t[None, :]) & (~torch.eye(N, device=device, dtype=torch.bool))
        same_st = same_ep & (stage_t[:, None] == stage_t[None, :])
        diff_st = same_ep & (stage_t[:, None] != stage_t[None, :])

        def _margin(mat: torch.Tensor) -> tuple[float, float, float]:
            a = float(mat[same_st].mean().item()) if same_st.any() else 0.0
            b = float(mat[diff_st].mean().item()) if diff_st.any() else 0.0
            return round(a, 4), round(b, 4), round(a - b, 4)

        cs_a, cs_b, cs_m = _margin(cos_mat)
        sb_a, sb_b, sb_m = _margin(s_beh)
        u_a, u_b, u_m = _margin(u_ij)
        h_a, h_b, h_m = _margin(s_hyb)
        same_bg_stage: Dict[str, Any] = {
            "cos_same_stage": cs_a,
            "cos_diff_stage": cs_b,
            "cos_stage_margin": cs_m,
            "d2_router_stage_margin": sb_m,
            "u_same_stage": u_a,
            "u_diff_stage": u_b,
            "u_stage_margin": u_m,
            "hyb_stage_margin": h_m,
        }
        if has_pz and pz_scores is not None:
            pz_a, pz_b, pz_m = _margin(pz_scores)
            same_bg_stage.update({
                "pz_same_stage": pz_a,
                "pz_diff_stage": pz_b,
                "pz_stage_margin": pz_m,
            })

        # 5. Graph Health & Hubness
        hyb_col_sum = hyb["W"].sum(dim=0)
        hyb_col_mean = hyb["W_cond"].mean(dim=0).clamp_min(1e-7)
        hyb_t1_cnt = torch.bincount(hyb["top1_don_idx"], minlength=N).float()
        graph_health: Dict[str, Any] = {
            "hyb_null_prob_mean": round(float(hyb["p_null"].mean().item()), 4),
            "hyb_null_top1_frac": round(float(hyb["top1_is_null"].mean().item()), 4),
            "hyb_max_in_deg": round(float(hyb_col_sum.max().item()), 3),
            "hyb_top1_hub_max_frac": round(float(hyb_t1_cnt.max().item() / N), 4),
            "hyb_gini": round(_gini(hyb_col_sum), 4),
            "hyb_col_ent_norm": round(
                float(-(hyb_col_mean * hyb_col_mean.log()).sum().item() / max(math.log(float(N)), 1e-6)), 4
            ),
        }
        if has_pz and P_z is not None and alpha is not None:
            pz_col_sum = P_z[:, :N].sum(dim=0)
            pz_t1_cnt = torch.bincount(P_z[:, :N].argmax(dim=-1), minlength=N).float()
            cell_ent = float(-(alpha * alpha.clamp_min(1e-8).log()).sum(dim=-1).mean().item() / math.log(32.0))
            graph_health.update({
                "pz_null_prob_mean": round(float(P_z[:, N].mean().item()), 4),
                "pz_max_in_deg": round(float(pz_col_sum.max().item()), 3),
                "pz_top1_hub_max_frac": round(float(pz_t1_cnt.max().item() / N), 4),
                "pz_cell_ent_norm": round(cell_ent, 4),
            })

        out["benchmarks"][bm] = {
            "n_clips": N,
            "z_op_geom": g_op,
            "predictive_gain": pred_gain,
            "relation_quality": rel_quality,
            "same_bg_stage": same_bg_stage,
            "graph_health": graph_health,
        }
        cr_c = rel_quality["cross_ep_by_cosine"]
        cr_h = rel_quality["cross_ep_by_hybrid"]
        pz_s = ""
        if "cross_ep_by_pz" in rel_quality:
            cr_p = rel_quality["cross_ep_by_pz"]
            pz_s = (
                f" | P^z P@1/4/8/16={cr_p['p@1_pct']:.1f}/{cr_p['p@4_pct']:.1f}/{cr_p['p@8_pct']:.1f}/{cr_p['p@16_pct']:.1f} "
                f"NDCG@8={cr_p['ndcg@8_pct']:.1f} bgM={same_bg_stage.get('pz_stage_margin', 0.0):+.3f}"
            )
        print(
            f"[D4.2Diag:{arm}/{bm}] eRank={g_op['erank_tok']} aniso={g_op['aniso']} | "
            f"SameBG(cos={same_bg_stage['cos_stage_margin']:+.4f}, u={same_bg_stage['u_stage_margin']:+.4f}) | "
            f"Cos P@1/4/8/16={cr_c['p@1_pct']:.1f}/{cr_c['p@4_pct']:.1f}/{cr_c['p@8_pct']:.1f}/{cr_c['p@16_pct']:.1f} "
            f"NDCG@8={cr_c['ndcg@8_pct']:.1f} | Hyb P@1={cr_h['p@1_pct']:.1f} NDCG@8={cr_h['ndcg@8_pct']:.1f}{pz_s}",
            flush=True,
        )
    return out


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", default=["d41_full"], choices=ALL_DIAG_ARMS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--max-clips", type=int, default=1024)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    chain_kin = extract_chain_val_kinematics(max_eps=500, seed=42)
    combo_kin_raw = _extract_combo_test_3d_kinematics()
    combo_kin = {k: v[(combo_kin_raw["fr_arr"] % 16) == 0] for k, v in combo_kin_raw.items()}

    out_path = D42_DIAG_DIR / f"graph_diag_seed{args.seed}.json"
    for arm in args.arms:
        t0 = time.monotonic()
        res = run_diagnostics_for_arm(
            arm, chain_kin=chain_kin, combo_kin=combo_kin, seed=args.seed, device=device, max_clips=args.max_clips
        )
        res["elapsed_sec"] = round(time.monotonic() - t0, 1)
        atomic_write_json(res, D42_DIAG_DIR / f"graph_diag_{arm}_seed{args.seed}.json")

        lock_path = D42_DIAG_DIR / f".graph_diag_seed{args.seed}.lock"
        with open(lock_path, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            cur = json.loads(out_path.read_text()) if out_path.is_file() else {}
            cur[arm] = res
            atomic_write_json(cur, out_path)
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    print(f"[D4.2Diag] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
