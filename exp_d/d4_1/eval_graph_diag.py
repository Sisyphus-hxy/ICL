#!/usr/bin/env python3
"""D4.1 Pairwise Dynamics Graph, Hybrid Donor Selection & Spatial Behavior Geometry Diagnostics.

Evaluates on held-out Chain Val kinematics (500 eps) & Combination Test kinematics (`N=1,024` clips,
identical random seed 4204 to D4 for 100% apples-to-apples comparison):
  1. Held-out Pair Predictive Gain (BOTH Bilinear Predictor AND Full D2 32x384 Spatial FiLM Predictor):
       - Null vs Random Donor vs Cosine Top-1/Top-5 vs D2 Global Router vs Hybrid Graph vs Spatial P^z
  2. Donor Selection & Cross-Object / Cross-Position / Cross-Scene / Cross-Task mAP & R@1:
       - Compares raw `z_op` Cosine, D2 Router `s_beh`, Bilinear `u_ij`, Hybrid `s_beh + gamma*u_ij`,
         and Spatial Student `P^z`.
  3. Same-Background, Different-Stage Discriminability (Cosine, Router, u_ij, Hybrid).
  4. `z_op` Token-level Effective Rank (`eRank_tok`, `eRank_clip`), std, Anisotropy.
  5. Graph Hubness (`max_in_deg`, `top1_hub_max_frac`, Gini, normalized col entropy) & Null Edge Ratio.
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
from exp_d.d4.eval_graph_diag import _rank_metrics
from exp_d.d4.model import build_cross_episode_mask, compute_dynamics_distribution
from exp_d.d4.pretrain import _gini

from exp_d.d4_1 import (
    BILINEAR_NULL_MARGIN,
    BILINEAR_TAU_U,
    CHUNK_FRAMES_S4,
    D2_E38B_ENCODER_EMA_CKPT,
    D41_DIAG_DIR,
    D4_WARMUP_CKPT,
    DEFAULT_SEED,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    HYBRID_GAMMA_DYN,
    HYBRID_NULL_PRIOR_RATIO,
    HYBRID_TOP_K,
    TEMPORAL_STRIDE_S4,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d4_1.model import (
    D41BehaviorModel,
    compute_hybrid_edge_distribution,
    load_d2_and_d4_warmup_into_d41,
)


def _load_model_for_diag(arm: str, seed: int, device: torch.device) -> D41BehaviorModel:
    if arm == "d2_e38b":
        model = D41BehaviorModel(init_seed=seed, rel_distill_enabled=False)
        load_d2_and_d4_warmup_into_d41(model, D2_E38B_ENCODER_EMA_CKPT, D4_WARMUP_CKPT)
        return model.to(device).eval()

    rel_enabled = bool(VARIANT_SPECS[arm]["rel_distill"])
    ckpt = variant_pretrain_dir(arm, seed) / "encoder_ema.pt"
    assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"
    pl = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = pl.get("config") or {}
    model = D41BehaviorModel(
        init_seed=seed,
        rel_distill_enabled=rel_enabled,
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

        # Pairwise dynamics matrix (Bilinear) & D2 Router & Hybrid Graph
        pw = model.bilinear_pred.compute_pairwise_matrix(CTX, TGT, Z_op, z_op_self_detached=Z_op)
        E_null = pw["E_null"]
        E_ij = pw["E_ij"]
        u_ij = pw["u_ij"]
        E_self = pw["E_self"]
        valid = build_cross_episode_mask(ep_t, ep_t)
        P_dyn, W_don = compute_dynamics_distribution(
            u_ij, valid, tau_u=BILINEAR_TAU_U, null_margin=BILINEAR_NULL_MARGIN
        )

        hyb = compute_hybrid_edge_distribution(
            model.reuse_module,
            Z_op,
            Z_op,
            u_ij,
            ep_t,
            ep_t,
            gamma_dyn=model.gamma_dyn,
            null_prior_ratio=model.null_prior_ratio,
            top_k=model.top_k_donors,
        )
        s_beh = hyb["s_beh"]
        s_hyb = hyb["s_hyb"]

        # D2 pure router weights (gamma=0)
        W_d2, _, _, _, d2_t1_idx = model.reuse_module.compute_relation_weights(Z_op, Z_op, ep_t, ep_t)

        # Raw z_op cosine similarity
        zn = F.normalize(Z_op.reshape(N, -1), dim=-1, eps=1e-6)
        cos_mat = zn @ zn.T

        # Spatial Student P^z (D4.1-Full only)
        has_pz = model.rel_distill_enabled and (model.rel_distill is not None)
        if has_pz:
            logits_all, logits_d, _, alpha = model.rel_distill.compute_student_logits(Z_op, Z_op, valid)
            valid_ext = torch.cat([valid, torch.ones((N, 1), device=device, dtype=torch.bool)], dim=-1)
            P_z = torch.softmax(logits_all.masked_fill(~valid_ext, -1e9), dim=-1)
            pz_scores = logits_d
        else:
            P_z = None
            pz_scores = None
            alpha = None

        # 1. Held-out Pair Predictive Gain (Bilinear & Full 32x384 Spatial FiLM)
        var_t = float((TGT - TGT.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
        e_null_m = float(E_null.mean().item())
        e_self_m = float(E_self.mean().item())
        e_rand = float(((E_ij * valid.float()).sum(dim=-1) / valid.float().sum(dim=-1).clamp_min(1.0)).mean().item())
        e_pair_exp = float(((P_dyn[:, :N] * E_ij).sum(dim=-1) + P_dyn[:, N] * E_null).mean().item())
        u_top1_idx = u_ij.masked_fill(~valid, -1e9).argmax(dim=-1)
        e_u_top1 = float(E_ij.gather(1, u_top1_idx[:, None]).squeeze(-1).mean().item())

        cos_top1_idx = cos_mat.masked_fill(~valid, -1e9).argmax(dim=-1)
        e_cos_top1 = float(E_ij.gather(1, cos_top1_idx[:, None]).squeeze(-1).mean().item())
        _, cos_top5_idx = torch.topk(cos_mat.masked_fill(~valid, -1e9), k=5, dim=-1)
        e_cos_top5 = float(E_ij.gather(1, cos_top5_idx).mean().item())

        e_d2_top1 = float(E_ij.gather(1, d2_t1_idx[:, None]).squeeze(-1).mean().item())
        e_hyb_top1 = float(E_ij.gather(1, hyb["top1_don_idx"][:, None]).squeeze(-1).mean().item())

        # Full 32x384 Spatial FiLM predictive R^2 (Non-Oracle D2 Router vs Hybrid Graph vs Null)
        pred_film_null = model.reuse_module.forward_pred(CTX, torch.zeros_like(Z_op))
        pred_film_d2_soft = model.reuse_module.forward_pred(CTX, torch.einsum("bn,nsd->bsd", W_d2, Z_op))
        pred_film_d2_t1 = model.reuse_module.forward_pred(CTX, Z_op[d2_t1_idx])
        pred_film_hyb_don = model.reuse_module.forward_pred(CTX, torch.einsum("bn,nsd->bsd", hyb["W_cond"], Z_op))
        pred_film_hyb_t1 = model.reuse_module.forward_pred(CTX, Z_op[hyb["top1_don_idx"]])

        pred_gain: Dict[str, Any] = {
            "null_r2": round(1.0 - e_null_m / var_t, 4),
            "null_mse": round(e_null_m, 5),
            "self_r2": round(1.0 - e_self_m / var_t, 4),
            "rand_donor_r2": round(1.0 - e_rand / var_t, 4),
            "cos_top1_r2": round(1.0 - e_cos_top1 / var_t, 4),
            "cos_top1_gain_over_null": round(e_null_m - e_cos_top1, 5),
            "cos_top5_r2": round(1.0 - e_cos_top5 / var_t, 4),
            "d2_router_top1_r2": round(1.0 - e_d2_top1 / var_t, 4),
            "hyb_top1_r2": round(1.0 - e_hyb_top1 / var_t, 4),
            "dyn_exp_r2": round(1.0 - e_pair_exp / var_t, 4),
            "dyn_top1_oracle_r2": round(1.0 - e_u_top1 / var_t, 4),
            "film_null_r2": round(float(1.0 - (pred_film_null - TGT).square().mean().item() / var_t), 4),
            "film_d2_soft_r2": round(float(1.0 - (pred_film_d2_soft - TGT).square().mean().item() / var_t), 4),
            "film_d2_top1_r2": round(float(1.0 - (pred_film_d2_t1 - TGT).square().mean().item() / var_t), 4),
            "film_hyb_soft_r2": round(float(1.0 - (pred_film_hyb_don - TGT).square().mean().item() / var_t), 4),
            "film_hyb_top1_r2": round(float(1.0 - (pred_film_hyb_t1 - TGT).square().mean().item() / var_t), 4),
        }
        if has_pz and P_z is not None:
            pz_t1_idx = P_z[:, :N].argmax(dim=-1)
            e_pz_t1 = float(E_ij.gather(1, pz_t1_idx[:, None]).squeeze(-1).mean().item())
            _, pz_t5_idx = torch.topk(P_z[:, :N], k=5, dim=-1)
            e_pz_t5 = float(E_ij.gather(1, pz_t5_idx).mean().item())
            e_pz_exp = float(((P_z[:, :N] * E_ij).sum(dim=-1) + P_z[:, N] * E_null).mean().item())
            pred_film_pz_t1 = model.reuse_module.forward_pred(CTX, Z_op[pz_t1_idx])
            pred_gain.update(
                {
                    "pz_top1_r2": round(1.0 - e_pz_t1 / var_t, 4),
                    "pz_top1_gain_over_null": round(e_null_m - e_pz_t1, 5),
                    "pz_top1_gain_over_cos": round(e_cos_top1 - e_pz_t1, 5),
                    "pz_top5_r2": round(1.0 - e_pz_t5 / var_t, 4),
                    "pz_exp_r2": round(1.0 - e_pz_exp / var_t, 4),
                    "film_pz_top1_r2": round(float(1.0 - (pred_film_pz_t1 - TGT).square().mean().item() / var_t), 4),
                }
            )

        # 2. Ground-truth behavior compatibility & donor selection comparison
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
            "donor_gt_beh_t1_hyb": round(
                float(beh_match[torch.arange(N, device=device), hyb["top1_don_idx"]].float().mean().item()), 4
            ),
            "cross_ep_by_cosine": _rank_metrics(cos_mat, valid, valid & beh_match),
            "cross_ep_by_d2_router": _rank_metrics(s_beh, valid, valid & beh_match),
            "cross_ep_by_u_ij": _rank_metrics(u_ij, valid, valid & beh_match),
            "cross_ep_by_hybrid": _rank_metrics(s_hyb, valid, valid & beh_match),
        }
        if has_pz and pz_scores is not None:
            rel_quality["cross_ep_by_pz"] = _rank_metrics(pz_scores, valid, valid & beh_match)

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
                rel_quality[f"xsc_by_{name}"] = _rank_metrics(mat, cand_xsc, cand_xsc & beh_match)
                rel_quality[f"xobj_by_{name}"] = _rank_metrics(mat, cand_xobj, cand_xobj & beh_match)
                rel_quality[f"xpos_by_{name}"] = _rank_metrics(mat, cand_xpos, cand_xpos & beh_match)

            z_c1 = Z_op[torch.arange(N, device=device), top_c1]
            z_c1_det = F.normalize(detrend_2d_spatial_position(z_c1, sp_c1), dim=-1, eps=1e-6)
            rel_quality["xpos_d3_cell_detrend"] = _rank_metrics(z_c1_det @ z_c1_det.T, cand_xpos, cand_xpos & beh_match)

            if has_pz and pz_scores is not None:
                rel_quality["xsc_by_pz"] = _rank_metrics(pz_scores, cand_xsc, cand_xsc & beh_match)
                rel_quality["xobj_by_pz"] = _rank_metrics(pz_scores, cand_xobj, cand_xobj & beh_match)
                rel_quality["xpos_by_pz"] = _rank_metrics(pz_scores, cand_xpos, cand_xpos & beh_match)
        else:
            tid_t = torch.from_numpy(kin["tid_arr"][sel]).to(device)
            cand_xtask = valid & (tid_t[:, None] != tid_t[None, :])
            for name, mat in (("cosine", cos_mat), ("d2_router", s_beh), ("u_ij", u_ij), ("hybrid", s_hyb)):
                rel_quality[f"xtask_by_{name}"] = _rank_metrics(mat, cand_xtask, cand_xtask & beh_match)
            if has_pz and pz_scores is not None:
                rel_quality["xtask_by_pz"] = _rank_metrics(pz_scores, cand_xtask, cand_xtask & beh_match)

        # 4. Same-Background, Different-Stage Discriminability
        same_ep = (ep_t[:, None] == ep_t[None, :]) & (~torch.eye(N, device=device, dtype=torch.bool))
        same_st = same_ep & (stage_t[:, None] == stage_t[None, :])
        diff_st = same_ep & (stage_t[:, None] != stage_t[None, :])
        cos_same = float(cos_mat[same_st].mean().item()) if same_st.any() else 0.0
        cos_diff = float(cos_mat[diff_st].mean().item()) if diff_st.any() else 0.0
        u_same = float(u_ij[same_st].mean().item()) if same_st.any() else 0.0
        u_diff = float(u_ij[diff_st].mean().item()) if diff_st.any() else 0.0
        hyb_same = float(s_hyb[same_st].mean().item()) if same_st.any() else 0.0
        hyb_diff = float(s_hyb[diff_st].mean().item()) if diff_st.any() else 0.0
        same_bg_stage = {
            "cos_same_stage": round(cos_same, 4),
            "cos_diff_stage": round(cos_diff, 4),
            "cos_stage_margin": round(cos_same - cos_diff, 4),
            "u_same_stage": round(u_same, 4),
            "u_diff_stage": round(u_diff, 4),
            "u_stage_margin": round(u_same - u_diff, 4),
            "hyb_stage_margin": round(hyb_same - hyb_diff, 4),
        }

        # 5. Graph Hubness & Null Edge Ratio (BOTH Hybrid Edge Graph & Pure Dynamics Graph)
        hyb_col_sum = hyb["W"].sum(dim=0)
        hyb_col_mean = hyb["W_cond"].mean(dim=0).clamp_min(1e-7)
        hyb_t1_cnt = torch.bincount(hyb["top1_don_idx"], minlength=N).float()
        dyn_col_sum = P_dyn[:, :N].sum(dim=0)
        dyn_col_mean = W_don.mean(dim=0).clamp_min(1e-7)
        dyn_t1_cnt = torch.bincount(u_top1_idx, minlength=N).float()
        graph_health: Dict[str, Any] = {
            "hyb_null_prob_mean": round(float(hyb["p_null"].mean().item()), 4),
            "hyb_null_top1_frac": round(float(hyb["top1_is_null"].mean().item()), 4),
            "hyb_max_in_deg": round(float(hyb_col_sum.max().item()), 3),
            "hyb_top1_hub_max_frac": round(float(hyb_t1_cnt.max().item() / N), 4),
            "hyb_gini": round(_gini(hyb_col_sum), 4),
            "hyb_col_ent_norm": round(
                float(-(hyb_col_mean * hyb_col_mean.log()).sum().item() / max(math.log(float(N)), 1e-6)), 4
            ),
            "dyn_null_prob_mean": round(float(P_dyn[:, N].mean().item()), 4),
            "dyn_max_in_deg": round(float(dyn_col_sum.max().item()), 3),
            "dyn_top1_hub_max_frac": round(float(dyn_t1_cnt.max().item() / N), 4),
            "dyn_col_ent_norm": round(
                float(-(dyn_col_mean * dyn_col_mean.log()).sum().item() / max(math.log(float(N)), 1e-6)), 4
            ),
        }
        if has_pz and P_z is not None and alpha is not None:
            pz_col_sum = P_z[:, :N].sum(dim=0)
            pz_t1_cnt = torch.bincount(P_z[:, :N].argmax(dim=-1), minlength=N).float()
            pz_w = P_z[:, :N] / P_z[:, :N].sum(dim=-1, keepdim=True).clamp_min(1e-8)
            pz_cm = pz_w.mean(dim=0).clamp_min(1e-7)
            cell_ent = float(
                -(alpha * alpha.clamp_min(1e-8).log()).sum(dim=-1).mean().item() / math.log(32.0)
            )
            graph_health.update(
                {
                    "pz_null_prob_mean": round(float(P_z[:, N].mean().item()), 4),
                    "pz_null_top1_frac": round(float((P_z.argmax(dim=-1) == N).float().mean().item()), 4),
                    "pz_max_in_deg": round(float(pz_col_sum.max().item()), 3),
                    "pz_top1_hub_max_frac": round(float(pz_t1_cnt.max().item() / N), 4),
                    "pz_gini": round(_gini(pz_col_sum), 4),
                    "pz_col_ent_norm": round(
                        float(-(pz_cm * pz_cm.log()).sum().item() / max(math.log(float(N)), 1e-6)), 4
                    ),
                    "pz_cell_ent_norm": round(cell_ent, 4),
                }
            )

        out["benchmarks"][bm] = {
            "n_clips": N,
            "z_op_geom": g_op,
            "predictive_gain": pred_gain,
            "relation_quality": rel_quality,
            "same_bg_stage": same_bg_stage,
            "graph_health": graph_health,
        }
    return out


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D4.1 Pairwise Dynamics & Spatial Reuse Diagnostics")
    p.add_argument(
        "--arms",
        nargs="+",
        default=["d2_e38b", "d41_graph", "d41_full"],
        choices=("d2_e38b", "d41_graph", "d41_full"),
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--max-clips", type=int, default=1024)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    chain_kin = extract_chain_val_kinematics(max_eps=500, seed=42)
    combo_kin_raw = _extract_combo_test_3d_kinematics()
    co_keep = (combo_kin_raw["fr_arr"] % 16) == 0
    combo_kin = {k: v[co_keep] for k, v in combo_kin_raw.items()}

    out_path = D41_DIAG_DIR / f"graph_diag_seed{args.seed}.json"

    for arm in args.arms:
        t0 = time.monotonic()
        res = run_diagnostics_for_arm(
            arm, chain_kin=chain_kin, combo_kin=combo_kin, seed=args.seed, device=device, max_clips=args.max_clips
        )
        res["elapsed_sec"] = round(time.monotonic() - t0, 1)
        atomic_write_json(res, D41_DIAG_DIR / f"graph_diag_{arm}_seed{args.seed}.json")
        lock_path = D41_DIAG_DIR / f".graph_diag_seed{args.seed}.lock"
        with open(lock_path, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            cur = json.loads(out_path.read_text()) if out_path.is_file() else {}
            cur[arm] = res
            atomic_write_json(cur, out_path)
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        ch = res["benchmarks"]["chain"]
        pg = ch["predictive_gain"]
        rq = ch["relation_quality"]
        sb = ch["same_bg_stage"]
        gh = ch["graph_health"]
        print(
            f"[D4.1Diag:{arm}/chain] FiLM(d2={pg['film_d2_soft_r2']:.4f}, hyb={pg['film_hyb_soft_r2']:.4f}, "
            f"null={pg['film_null_r2']:.4f}) | Bilin(cos_t1={pg['cos_top1_r2']:.4f}, d2_t1={pg['d2_router_top1_r2']:.4f}, "
            f"hyb_t1={pg['hyb_top1_r2']:.4f}) | GT_beh(d2={rq['donor_gt_beh_w_d2']:.3f}->hyb={rq['donor_gt_beh_w_hyb']:.3f}) | "
            f"xObj(cos={rq['xobj_by_cosine']['map_pct']:.2f}%, hyb={rq['xobj_by_hybrid']['map_pct']:.2f}%) | "
            f"stage_m={sb['cos_stage_margin']:.4f} p_null={gh['hyb_null_prob_mean']:.3f} max_in={gh['hyb_max_in_deg']:.2f}",
            flush=True,
        )
    print(f"[D4.1Diag] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
