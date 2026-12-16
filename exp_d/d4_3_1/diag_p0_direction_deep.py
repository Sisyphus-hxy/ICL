#!/usr/bin/env python3
"""D4.3.1 P0 Core Addendum: Router-Neighbor & Displacement-Stratified Direction Conflict Diagnosis.

Directly addresses two critical questions uncovered in the first pass:
  1. On ACTUAL router-retrieved carrying neighbors (Hybrid Top-K & Pure D2 Router Top-K,
     where Reuse Gain is strongly POSITIVE!), how do Prediction MSE, Reuse Gain, and ΔMSE vs Fixed
     depend on `cos(r_i, r_j)` ∈ {Aligned (>0.5), Near-Ortho ([-0.5,0.5]), Opposite (<-0.5)},
     both overall AND strictly cross-position (`cell_q != cell_d`), controlling for stage,
     spatial displacement Δpos, pNull, and effective weight?
  2. Within-query matched triplets stratified by spatial displacement `Δpos_src` (`<0.15m` near vs
     `>=0.15m` far) AND selecting best router-compatible donor per direction group (so Reuse Gain
     is in the realistic positive operating regime rather than random unrelated episodes!), PLUS
     direct kinematic readout: does transported `z_tilde_{j->i}` still encode donor `j`'s original
     world-frame velocity direction `v_j` (proving geometry-blind direction conflict)?
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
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

from e5.train import atomic_write_json
from e34.eval_repr_multidata import _extract_combo_test_3d_kinematics
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d4.model import build_cross_episode_mask
from exp_d.d4_1.model import compute_hybrid_edge_distribution
from exp_d.d4_3 import (
    CHUNK_FRAMES_S4,
    DEFAULT_SEED,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    HYBRID_GAMMA_DYN,
    HYBRID_NULL_PRIOR_RATIO,
    HYBRID_TOP_K,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d4_3.correspondence import (
    CorrespondenceConfig,
    compute_dino_correspondence_topk,
    extract_frozen_dino_cell_descriptors,
    remap_donor_payloads_topk,
)
from exp_d.d4_3.eval_oracle_diag import _build_anchor_cell_mask
from exp_d.d4_3.model import D43BehaviorModel, load_d41_full_into_d43
from exp_d.d4_3.oracle import build_oracle_correspondence_matrix

from exp_d.d4_3_1 import D431_P0_DIR_DIR, MODEL_REGISTRY, ensure_dirs
from exp_d.d4_3_1.diag_p0_direction_conflict import (
    _bootstrap_ci_mean,
    _paired_wilcoxon_p,
    build_weight_controlled_oracle_matrix,
    load_or_extract_carrying_oracle,
)


def _eval_pair_list(
    model: D43BehaviorModel,
    CC: torch.Tensor,
    Z_op: torch.Tensor,
    CTX: torch.Tensor,
    TGT: torch.Tensor,
    null_mse_g: np.ndarray,
    null_mse_a: np.ndarray,
    anchor_mask: torch.Tensor,
    annos: List[Dict[str, Any]],
    q_idx: np.ndarray,
    d_idx: np.ndarray,
    dino_cfg: CorrespondenceConfig,
    dino_desc: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Evaluate Fixed, DINO-Role, Oracle-Null, Oracle-Blend, and Oracle-WeightMatched on arbitrary `(q_idx, d_idx)` pairs."""
    M = len(q_idx)
    if M == 0:
        return {}
    q_t = torch.from_numpy(q_idx).to(device)
    d_t = torch.from_numpy(d_idx).to(device)[:, None]
    ones_w = torch.ones((M, 1), device=device, dtype=torch.float32)

    # Compute DINO correspondence
    c_dn = compute_dino_correspondence_topk(
        CC[q_t], CC, d_t, dino_cfg,
        desc_query={k: v[q_t] for k, v in dino_desc.items()},
        desc_donor=dino_desc,
    )
    A_dn, pn_dn = c_dn["A"], c_dn["p_null"]
    eye_A = torch.eye(NUM_PATCHES_4X4, device=device).view(1, 1, 1, 16, 16).expand(M, 1, 2, 16, 16).contiguous()
    pn_zero = torch.zeros_like(pn_dn)

    # Compute Oracle matrices (null, blend, weight_matched)
    A_on_np = np.zeros((M, 1, 2, 16, 16), dtype=np.float32)
    pn_on_np = np.zeros((M, 1, 2, 16), dtype=np.float32)
    A_ob_np = np.zeros_like(A_on_np)
    pn_ob_np = np.zeros_like(pn_on_np)
    A_ow_np = np.zeros_like(A_on_np)
    for ii in range(M):
        qi, di = int(q_idx[ii]), int(d_idx[ii])
        for c in range(NUM_CAMERAS):
            A_on_np[ii, 0, c], pn_on_np[ii, 0, c] = build_oracle_correspondence_matrix(annos[qi]["cams"][c], annos[di]["cams"][c], bg_mode="null")
            A_ob_np[ii, 0, c], pn_ob_np[ii, 0, c] = build_oracle_correspondence_matrix(annos[qi]["cams"][c], annos[di]["cams"][c], bg_mode="identity_blend")
            A_ow_np[ii, 0, c], _ = build_weight_controlled_oracle_matrix(annos[qi]["cams"][c], annos[di]["cams"][c])

    A_on, pn_on = torch.from_numpy(A_on_np).to(device), torch.from_numpy(pn_on_np).to(device)
    A_ob, pn_ob = torch.from_numpy(A_ob_np).to(device), torch.from_numpy(pn_ob_np).to(device)
    A_ow = torch.from_numpy(A_ow_np).to(device)

    ctx_q = CTX[q_t]
    tgt_q = TGT[q_t]
    am_q = anchor_mask[q_t]
    ng_q = null_mse_g[q_idx]
    na_q = null_mse_a[q_idx]

    out: Dict[str, Dict[str, np.ndarray]] = {}
    for m_name, (A_m, pn_m) in (
        ("fixed", (eye_A, pn_zero)),
        ("dino_role", (A_dn, pn_dn)),
        ("oracle_null", (A_on, pn_on)),
        ("oracle_blend", (A_ob, pn_ob)),
        ("oracle_weight_matched", (A_ow, pn_zero)),
    ):
        z_tilde, _ = remap_donor_payloads_topk(Z_op, d_t, A_m, ones_w)
        # Batched forward_pred in chunks of 512 to keep VRAM low
        mse_g_l, mse_a_l = [], []
        for s in range(0, M, 512):
            e = min(s + 512, M)
            pred = model.reuse_module.forward_pred(ctx_q[s:e], z_tilde[s:e])
            sq = (pred - tgt_q[s:e]).square().mean(dim=-1)  # (b, 32)
            mse_g_l.append(sq.mean(dim=-1).cpu().numpy())
            am_sub = am_q[s:e]
            mse_a_l.append(
                np.array([float(sq[k][am_sub[k]].mean().item()) for k in range(e - s)], dtype=np.float64)
            )
        mg = np.concatenate(mse_g_l)
        ma = np.concatenate(mse_a_l)
        out[m_name] = {
            "mse_g": mg,
            "mse_a": ma,
            "gain_g": ng_q - mg,
            "gain_a": na_q - ma,
            "p_null": float(pn_m.mean().item()),
            "eff_w": float(A_m.sum(dim=-1).mean().item()),
        }
    return out


@torch.inference_mode()
def run_deep_for_benchmark(
    benchmark: str,
    kin: Dict[str, np.ndarray],
    arm_names: List[str],
    device: torch.device,
) -> Dict[str, Any]:
    sel_raw, annos_raw = load_or_extract_carrying_oracle(benchmark, kin, max_clips=1500, workers=12)
    keep_mask = np.array(
        [
            (a["predicate"] in ("On", "In"))
            and (a["ee_src_dist"] <= 0.11)
            and (a["ee_src_fut_dist"] <= 0.12)
            and (a["v_src_norm"] >= 0.02)
            and (a["r_norm"] >= 0.06)
            for a in annos_raw
        ],
        dtype=bool,
    )
    keep_idx = np.where(keep_mask)[0]
    sel = sel_raw[keep_idx]
    annos = [annos_raw[i] for i in keep_idx.tolist()]

    ep_arr = kin["ep_arr"][sel].astype(np.int64)
    fr_arr = kin["fr_arr"][sel].astype(np.int64)
    a7_seq = kin["a7_seq"][sel].astype(np.float32)
    a_disp = a7_seq[:, :, :3].sum(axis=1)
    N = len(sel)

    p_src = np.stack([a["p_src"] for a in annos], axis=0)
    p_goal = np.stack([a["p_goal"] for a in annos], axis=0)
    r_3d = np.stack([a["r_3d"] for a in annos], axis=0)
    v_src = np.stack([a["v_src_3d"] for a in annos], axis=0)
    src_cell_ag = np.array([a["cams"][0]["src"]["cell"] for a in annos], dtype=np.int64)
    goal_cell_ag = np.array([a["cams"][0]["goal"]["cell"] for a in annos], dtype=np.int64)

    v_dxy = np.linalg.norm(v_src[:, :2], axis=-1)
    v_dz = v_src[:, 2]
    stage_arr = np.full((N,), 3, dtype=np.int64)
    stage_arr[v_dz > 0.35 * np.maximum(v_dxy, 0.015)] = 2
    stage_arr[v_dz < -0.35 * np.maximum(v_dxy, 0.015)] = 4

    r_3d_u = r_3d / np.maximum(np.linalg.norm(r_3d, axis=-1, keepdims=True), 1e-8)
    v_src_u = v_src / np.maximum(np.linalg.norm(v_src, axis=-1, keepdims=True), 1e-8)
    cos_r3d = r_3d_u @ r_3d_u.T
    cos_v3d = v_src_u @ v_src_u.T
    dpos_src = np.linalg.norm(p_src[:, None, :] - p_src[None, :, :], axis=-1)
    cross_ep = ep_arr[:, None] != ep_arr[None, :]
    same_stage = stage_arr[:, None] == stage_arr[None, :]
    xpos_mat = (src_cell_ag[:, None] != src_cell_ag[None, :]) | (goal_cell_ag[:, None] != goal_cell_ag[None, :])

    # Load frozen 4x4 DINO clips onto GPU
    bm_meta = load_benchmark_metadata_and_actions(benchmark)
    ep_base = int(bm_meta["ep_id_base"])
    idx = P4x4ShardIndex(DINOV2_P4X4_CACHE_DIR, DINOV2_S4_CACHE_DIR, benchmark)
    need_gids = sorted({ep_base + int(e) for e in np.unique(ep_arr).tolist()})
    s4_feats, loc_gid = idx.load_episodes_to_gpu(need_gids, device=device)
    ep_t = torch.from_numpy(ep_arr).to(device)
    fr_t = torch.from_numpy(fr_arr).to(device)
    offs_map = torch.empty((max(int(ep_arr.max()) + 1, 1),), dtype=torch.long, device=device)
    lens_map = torch.empty_like(offs_map)
    for e in np.unique(ep_arr).tolist():
        o, ln = loc_gid[ep_base + int(e)]
        offs_map[int(e)] = o
        lens_map[int(e)] = ln
    step_c = torch.arange(CHUNK_FRAMES_S4, device=device, dtype=torch.long)[None, :]
    cc_l, cf_l = [], []
    for s in range(0, N, 128):
        e = min(s + 128, N)
        eb = ep_t[s:e]
        k0 = fr_t[s:e] // TEMPORAL_STRIDE_S4
        kc = torch.minimum(k0[:, None] + step_c, (lens_map[eb] - 1)[:, None])
        kf = torch.minimum(k0[:, None] + CHUNK_FRAMES_S4 + step_c, (lens_map[eb] - 1)[:, None])
        cc_l.append(s4_feats[offs_map[eb][:, None] + kc].float())
        cf_l.append(s4_feats[offs_map[eb][:, None] + kf].float())
    CC = torch.cat(cc_l, dim=0)
    CF = torch.cat(cf_l, dim=0)
    del s4_feats
    torch.cuda.empty_cache()

    anchor_mask = _build_anchor_cell_mask(annos, device)
    cfg_dense = CorrespondenceConfig(mode="dino_role", temp=0.10, null_sim=0.30, detrend_cell_alpha=0.70, spatial_prior=0.0, top_m=16)
    cfg_sharp = CorrespondenceConfig(mode="dino_role", temp=0.04, null_sim=0.25, detrend_cell_alpha=0.35, spatial_prior=0.12, top_m=3)
    desc_dense = extract_frozen_dino_cell_descriptors(CC, center_view=True, detrend_cell_alpha=0.70)
    desc_sharp = extract_frozen_dino_cell_descriptors(CC, center_view=True, detrend_cell_alpha=0.35)

    out_bm: Dict[str, Any] = {"benchmark": benchmark, "n_carrying": int(N), "arms": {}}

    for arm in arm_names:
        spec = MODEL_REGISTRY[arm]
        model = D43BehaviorModel(init_seed=DEFAULT_SEED, rel_distill_enabled=True)
        load_d41_full_into_d43(model, spec["encoder_ckpt"])
        model = model.to(device).eval()

        zop_l, ctx_l, tgt_l = [], [], []
        for s in range(0, N, 128):
            e = min(s + 128, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_t = model.encode_local_behavior(CC[s:e])
            zop_l.append(model.extract_z_op(b_t).float())
            anc = model.encode_e38b_anchor_signals(CC[s:e], None, CF[s:e], None)
            ctx_l.append(anc["ctx_reuse"])
            tgt_l.append(anc["tgt_reuse"])
        Z_op = torch.cat(zop_l, dim=0)
        CTX = torch.cat(ctx_l, dim=0)
        TGT = torch.cat(tgt_l, dim=0)
        pred_null = model.reuse_module.forward_pred(CTX, torch.zeros_like(Z_op))
        null_sq = (pred_null - TGT).square().mean(dim=-1)
        null_mse_g = null_sq.mean(dim=-1).cpu().numpy()
        null_mse_a = np.array([float(null_sq[i][anchor_mask[i]].mean().item()) for i in range(N)], dtype=np.float64)

        # Compute router similarity (both Hybrid and Pure D2 router logits/probs)
        pw = model.bilinear_pred.compute_pairwise_matrix(CTX, TGT, Z_op, z_op_self_detached=Z_op)
        hyb = compute_hybrid_edge_distribution(
            model.reuse_module, Z_op, Z_op, pw["u_ij"], ep_t, ep_t,
            gamma_dyn=HYBRID_GAMMA_DYN, null_prior_ratio=HYBRID_NULL_PRIOR_RATIO, top_k=HYBRID_TOP_K,
        )
        pure = compute_hybrid_edge_distribution(
            model.reuse_module, Z_op, Z_op, torch.zeros_like(pw["u_ij"]), ep_t, ep_t,
            gamma_dyn=0.0, null_prior_ratio=HYBRID_NULL_PRIOR_RATIO, top_k=HYBRID_TOP_K,
        )
        w_pure = pure["W_cond"].cpu().numpy()  # (N, N)
        w_hyb = hyb["W_cond"].cpu().numpy()    # (N, N)
        # Cosine similarity in z_op space (cross-position behavior similarity)
        z_pool = F.normalize(Z_op.mean(dim=1), dim=-1).cpu().numpy()
        z_sim = z_pool @ z_pool.T

        dino_cfg = cfg_sharp if arm == "d43_unified" else cfg_dense
        dino_desc = desc_sharp if arm == "d43_unified" else desc_dense

        # ---- Test 1: Router-Preferred Triplets (best PURE-ROUTER neighbor per direction group, controlling stage + Δpos) ----
        # Unlike arbitrary distant episodes, this picks the HIGHEST router-weight donor in each direction bin
        # while matching stage and spatial displacement `Δpos_src` within 0.08m!
        q_rt, j_al_rt, j_or_rt, j_op_rt = [], [], [], []
        for i in range(N):
            ok = cross_ep[i] & same_stage[i] & xpos_mat[i]
            c_row = cos_r3d[i]
            c_al = np.where(ok & (c_row > 0.5))[0]
            c_or = np.where(ok & (c_row >= -0.5) & (c_row <= 0.5))[0]
            c_op = np.where(ok & (c_row < -0.5))[0]
            if len(c_al) == 0 or len(c_or) == 0 or len(c_op) == 0:
                continue
            # Pick best opposite donor by pure router weight w_pure (realistic neighbor!)
            best_op_j = int(c_op[np.argmax(w_pure[i, c_op])])
            t_dp = dpos_src[i, best_op_j]
            # Among aligned and ortho donors within ±0.08m of t_dp, pick highest w_pure!
            al_m = c_al[np.abs(dpos_src[i, c_al] - t_dp) <= 0.08]
            or_m = c_or[np.abs(dpos_src[i, c_or] - t_dp) <= 0.08]
            if len(al_m) == 0 or len(or_m) == 0:
                continue
            best_al_j = int(al_m[np.argmax(w_pure[i, al_m])])
            best_or_j = int(or_m[np.argmax(w_pure[i, or_m])])
            q_rt.append(i)
            j_al_rt.append(best_al_j)
            j_or_rt.append(best_or_j)
            j_op_rt.append(best_op_j)

        q_rt_a = np.asarray(q_rt, dtype=np.int64)
        rt_donors = {
            "aligned": np.asarray(j_al_rt, dtype=np.int64),
            "orthogonal": np.asarray(j_or_rt, dtype=np.int64),
            "opposite": np.asarray(j_op_rt, dtype=np.int64),
        }

        rt_res: Dict[str, Any] = {"n_queries": int(len(q_rt_a)), "balance": {}, "methods": {}}
        ev_by_grp: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
        for grp in ("aligned", "orthogonal", "opposite"):
            di = rt_donors[grp]
            rt_res["balance"][grp] = {
                "mean_cos_r3d": round(float(cos_r3d[q_rt_a, di].mean()), 4),
                "mean_cos_v3d": round(float(cos_v3d[q_rt_a, di].mean()), 4),
                "mean_dpos_src": round(float(dpos_src[q_rt_a, di].mean()), 4),
                "mean_w_pure": round(float(w_pure[q_rt_a, di].mean()), 5),
                "mean_z_sim": round(float(z_sim[q_rt_a, di].mean()), 4),
            }
            ev_by_grp[grp] = _eval_pair_list(
                model, CC, Z_op, CTX, TGT, null_mse_g, null_mse_a, anchor_mask, annos,
                q_rt_a, di, dino_cfg, dino_desc, device,
            )

        for m_name in ("fixed", "dino_role", "oracle_null", "oracle_blend", "oracle_weight_matched"):
            md: Dict[str, Any] = {}
            for grp in ("aligned", "orthogonal", "opposite"):
                e_m = ev_by_grp[grp][m_name]
                e_f = ev_by_grp[grp]["fixed"]
                mg, mg_lo, mg_hi = _bootstrap_ci_mean(e_m["mse_g"])
                ma, ma_lo, ma_hi = _bootstrap_ci_mean(e_m["mse_a"])
                gg, gg_lo, gg_hi = _bootstrap_ci_mean(e_m["gain_g"])
                ga, ga_lo, ga_hi = _bootstrap_ci_mean(e_m["gain_a"])
                dg, dg_lo, dg_hi = _bootstrap_ci_mean(e_m["mse_g"] - e_f["mse_g"])
                da, da_lo, da_hi = _bootstrap_ci_mean(e_m["mse_a"] - e_f["mse_a"])
                md[grp] = {
                    "mse_g": round(mg, 5), "mse_g_ci95": [round(mg_lo, 5), round(mg_hi, 5)],
                    "gain_g": round(gg, 5), "gain_g_ci95": [round(gg_lo, 5), round(gg_hi, 5)],
                    "dfix_g": round(dg, 5), "dfix_g_ci95": [round(dg_lo, 5), round(dg_hi, 5)],
                    "mse_a": round(ma, 5), "mse_a_ci95": [round(ma_lo, 5), round(ma_hi, 5)],
                    "gain_a": round(ga, 5), "gain_a_ci95": [round(ga_lo, 5), round(ga_hi, 5)],
                    "dfix_a": round(da, 5), "dfix_a_ci95": [round(da_lo, 5), round(da_hi, 5)],
                    "p_null": round(e_m["p_null"], 4), "eff_w": round(e_m["eff_w"], 4),
                }
            op_al_g = ev_by_grp["opposite"][m_name]["mse_g"] - ev_by_grp["aligned"][m_name]["mse_g"]
            op_al_a = ev_by_grp["opposite"][m_name]["mse_a"] - ev_by_grp["aligned"][m_name]["mse_a"]
            og_m, og_lo, og_hi = _bootstrap_ci_mean(op_al_g)
            oa_m, oa_lo, oa_hi = _bootstrap_ci_mean(op_al_a)
            md["opp_minus_aligned"] = {
                "global": round(og_m, 5), "global_ci95": [round(og_lo, 5), round(og_hi, 5)],
                "global_p": _paired_wilcoxon_p(ev_by_grp["opposite"][m_name]["mse_g"], ev_by_grp["aligned"][m_name]["mse_g"]),
                "anchor": round(oa_m, 5), "anchor_ci95": [round(oa_lo, 5), round(oa_hi, 5)],
                "anchor_p": _paired_wilcoxon_p(ev_by_grp["opposite"][m_name]["mse_a"], ev_by_grp["aligned"][m_name]["mse_a"]),
            }
            rt_res["methods"][m_name] = md

        # ---- Test 2: Actual Top-16 Pure-Router Cross-Position Pairs stratified by cos(r_i, r_j) ----
        # Evaluates EVERY (i, j) in Pure Router Top-16 where ep_i != ep_j and stage_i == stage_j and xpos!
        tk_idx = pure["topk_idx"].cpu().numpy()  # (N, 16)
        tk_q = np.repeat(np.arange(N), tk_idx.shape[1])
        tk_d = tk_idx.reshape(-1)
        tk_ok = cross_ep[tk_q, tk_d] & same_stage[tk_q, tk_d] & xpos_mat[tk_q, tk_d]
        tk_q, tk_d = tk_q[tk_ok], tk_d[tk_ok]
        tk_cos = cos_r3d[tk_q, tk_d]

        topk_res: Dict[str, Any] = {"n_total_xpos_pairs": int(len(tk_q)), "groups": {}}
        for grp, mask in (
            ("aligned", tk_cos > 0.5),
            ("orthogonal", (tk_cos >= -0.5) & (tk_cos <= 0.5)),
            ("opposite", tk_cos < -0.5),
        ):
            gq, gd = tk_q[mask], tk_d[mask]
            if len(gq) > 1500:
                rng = np.random.default_rng(4310)
                sub = rng.choice(len(gq), size=1500, replace=False)
                gq, gd = gq[sub], gd[sub]
            ev = _eval_pair_list(
                model, CC, Z_op, CTX, TGT, null_mse_g, null_mse_a, anchor_mask, annos,
                gq, gd, dino_cfg, dino_desc, device,
            )
            g_dict: Dict[str, Any] = {
                "n_pairs": int(len(gq)),
                "mean_cos_r3d": round(float(cos_r3d[gq, gd].mean()), 4) if len(gq) else None,
                "mean_cos_v3d": round(float(cos_v3d[gq, gd].mean()), 4) if len(gq) else None,
                "mean_dpos_src": round(float(dpos_src[gq, gd].mean()), 4) if len(gq) else None,
                "methods": {},
            }
            for m_name, em in ev.items():
                ef = ev["fixed"]
                g_dict["methods"][m_name] = {
                    "mse_g": round(float(em["mse_g"].mean()), 5),
                    "gain_g": round(float(em["gain_g"].mean()), 5),
                    "dfix_g": round(float((em["mse_g"] - ef["mse_g"]).mean()), 5),
                    "mse_a": round(float(em["mse_a"].mean()), 5),
                    "gain_a": round(float(em["gain_a"].mean()), 5),
                    "dfix_a": round(float((em["mse_a"] - ef["mse_a"]).mean()), 5),
                    "p_null": round(em["p_null"], 4),
                    "eff_w": round(em["eff_w"], 4),
                }
            topk_res["groups"][grp] = g_dict

        # ---- Test 3: Kinematic World-Frame Direction Encoding Test (Does z_op / z_tilde encode world-frame velocity?) ----
        # Fit Ridge probe: z_op_anchor (384D) -> v_src_u (3D unit motion vector) on 70% episodes;
        # then apply the SAME probe to Oracle-remapped z_tilde_{j->i} on held-out opposite/ortho/aligned pairs!
        # If probe(z_tilde_{j->i}) aligns with DONOR's v_j (and OPPOSES query's v_i when cos(r_i,r_j)<0),
        # that is DIRECT geometric proof that remapping carries donor's world-frame direction!
        z_src_ag = np.zeros((N, Z_op.shape[-1]), dtype=np.float64)
        Z_np = Z_op.cpu().numpy()
        for i in range(N):
            sc = int(src_cell_ag[i])
            z_src_ag[i] = Z_np[i, sc] if sc >= 0 else Z_np[i, :16].mean(axis=0)
        uniq_ep = np.unique(ep_arr)
        rng = np.random.default_rng(4310)
        perm = rng.permutation(uniq_ep)
        tr_eps = set(perm[: int(0.7 * len(perm))].tolist())
        tr_m = np.array([int(e) in tr_eps for e in ep_arr], dtype=bool)
        te_m = ~tr_m
        Xtr, Ytr = z_src_ag[tr_m], v_src_u[tr_m]
        W_v = np.linalg.solve(Xtr.T @ Xtr + 50.0 * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
        # Self R^2 & cosine on held-out episodes
        pred_self = z_src_ag[te_m] @ W_v
        pred_self_u = pred_self / np.maximum(np.linalg.norm(pred_self, axis=-1, keepdims=True), 1e-8)
        self_cos = float(np.mean(np.sum(pred_self_u * v_src_u[te_m], axis=-1)))
        self_r2 = float(1.0 - np.mean((pred_self - v_src_u[te_m]) ** 2) / max(np.var(v_src_u[te_m]), 1e-8))

        # Apply W_v to Oracle-WeightMatched remapped z_tilde at query's source cell on held-out triplets!
        te_trip_mask = np.array([int(ep_arr[q]) not in tr_eps for q in q_rt_a], dtype=bool)
        kin_leak: Dict[str, Any] = {"self_v3d_r2": round(self_r2, 4), "self_v3d_cos": round(self_cos, 4), "remapped_oracle": {}}
        if te_trip_mask.sum() >= 10:
            q_te = q_rt_a[te_trip_mask]
            for grp in ("aligned", "orthogonal", "opposite"):
                d_te = rt_donors[grp][te_trip_mask]
                # Remapped feature at query's agentview src cell via Oracle weight-matched matrix
                zt_src = np.zeros((len(q_te), Z_op.shape[-1]), dtype=np.float64)
                for ii, (qi, di) in enumerate(zip(q_te.tolist(), d_te.tolist())):
                    A_ow_c, _ = build_weight_controlled_oracle_matrix(annos[qi]["cams"][0], annos[di]["cams"][0])
                    sc = int(src_cell_ag[qi])
                    if sc >= 0:
                        zt_src[ii] = A_ow_c[sc] @ Z_np[di, :16]
                    else:
                        zt_src[ii] = Z_np[di, :16].mean(axis=0)
                pv = zt_src @ W_v
                pv_u = pv / np.maximum(np.linalg.norm(pv, axis=-1, keepdims=True), 1e-8)
                cos_to_query = float(np.mean(np.sum(pv_u * v_src_u[q_te], axis=-1)))
                cos_to_donor = float(np.mean(np.sum(pv_u * v_src_u[d_te], axis=-1)))
                kin_leak["remapped_oracle"][grp] = {
                    "n": int(len(q_te)),
                    "decoded_v_cos_to_query_v": round(cos_to_query, 4),
                    "decoded_v_cos_to_donor_v": round(cos_to_donor, 4),
                }

        out_bm["arms"][arm] = {
            "label": spec["label"],
            "router_preferred_triplets": rt_res,
            "pure_router_topk_xpos": topk_res,
            "kinematic_direction_transfer_probe": kin_leak,
        }

        print(f"\n  [{benchmark:11s}|{arm:11s}] Router-Preferred Matched Triplets (n={rt_res['n_queries']}):", flush=True)
        for m_name in ("fixed", "dino_role", "oracle_null", "oracle_weight_matched"):
            md = rt_res["methods"][m_name]
            al, or_, op = md["aligned"], md["orthogonal"], md["opposite"]
            cc = md["opp_minus_aligned"]
            print(
                f"    {m_name:22s} | GainG: Al={al['gain_g']:+.4f} Or={or_['gain_g']:+.4f} Op={op['gain_g']:+.4f} "
                f"(Op-Al_G={cc['global']:+.4f} p={cc['global_p']:.1e}) | "
                f"GainA: Al={al['gain_a']:+.4f} Or={or_['gain_a']:+.4f} Op={op['gain_a']:+.4f} "
                f"(Op-Al_A={cc['anchor']:+.4f} p={cc['anchor_p']:.1e}) | "
                f"dFixA: Al={al['dfix_a']:+.4f} Or={or_['dfix_a']:+.4f} Op={op['dfix_a']:+.4f}",
                flush=True,
            )
        print(f"    PureRouter Top-16 xPos Pairs:", flush=True)
        for grp in ("aligned", "orthogonal", "opposite"):
            gd = topk_res["groups"][grp]
            if gd["n_pairs"] == 0: continue
            fm = gd["methods"]["fixed"]
            dm = gd["methods"]["dino_role"]
            om = gd["methods"]["oracle_weight_matched"]
            print(
                f"      {grp:10s} (n={gd['n_pairs']:4d}, dpos={gd['mean_dpos_src']:.2f}m): "
                f"GainG Fix={fm['gain_g']:+.4f} DINO={dm['gain_g']:+.4f} OraWM={om['gain_g']:+.4f} | "
                f"GainA Fix={fm['gain_a']:+.4f} DINO={dm['gain_a']:+.4f} OraWM={om['gain_a']:+.4f}",
                flush=True,
            )
        print(f"    Kinematic World-Frame Direction Probe (self R2={kin_leak['self_v3d_r2']:.3f}, cos={kin_leak['self_v3d_cos']:.3f}):", flush=True)
        for grp, kv in kin_leak["remapped_oracle"].items():
            print(f"      Oracle-Remapped {grp:10s}: cos(decoded_v, query_v)={kv['decoded_v_cos_to_query_v']:+.3f} vs cos(decoded_v, donor_v)={kv['decoded_v_cos_to_donor_v']:+.3f}", flush=True)

    return out_bm


def main() -> None:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    arms = ["d41_full", "d43_dino", "d43_unified"]
    out: Dict[str, Any] = {"benchmarks": {}}

    combo_raw = _extract_combo_test_3d_kinematics()
    combo_kin = {k: v[(combo_raw["fr_arr"] % 16) == 0] for k, v in combo_raw.items()}
    out["benchmarks"]["combination"] = run_deep_for_benchmark("combination", combo_kin, arms, device)

    chain_kin = extract_chain_val_kinematics(max_eps=500, seed=42)
    out["benchmarks"]["chain"] = run_deep_for_benchmark("chain", chain_kin, arms, device)

    out_path = D431_P0_DIR_DIR / "direction_conflict_deep.json"
    atomic_write_json(out, out_path)
    print(f"\n[P0-Dir-Deep] DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
