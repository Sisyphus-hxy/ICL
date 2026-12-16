#!/usr/bin/env python3
"""D4.4 Comprehensive Offline & Causal Diagnostics (Diagnostics #1, #2, #3, #4, #5).

Evaluates any combination of (`d41_full`, `d43_unified`, `d44_arm_a`, `d44_arm_b`) on BOTH
Combination and Goal Chain using identical held-out pools:
  1. Direction-Conflict Diagnosis under REAL Hybrid Router (`GainG / GainA` on Aligned / Ortho /
     Opposite cross-position neighbors + matched within-query triplets with Wilcoxon p-value +
     conflict exposure rate + Arm B adapted vs unadapted comparison).
  2. Relation Subspace (`r_op`) & Full `z_op` Fidelity Probes:
       - `r_op`: Oracle `dd_3d_src_goal` R^2, `r0_xy` R^2, 3-way stage F1 (MT/NG/Release),
         Aligned vs Opposite cosine invariance, world-direction `v_src` leakage check.
       - `z_op`: world-direction `v_src` R^2/cos, transported `z_tilde` vs adapted `z_hat` decoded
         motion direction vs `(v_query, v_donor)`, near-goal fine-placement probes, `eRank / Aniso`.
  3. Release & Pre-Release Terminal Stage Analysis (`pre_release` place_down near goal vs `release_open`),
     measuring Hybrid Router GainG/GainA, stage matching accuracy, and terminal kinematics R^2 / F1.
  4. Anti-Bypass Ablation Diagnostics (`Normal` vs `Adapter_Removed` vs `Donor_Shuffle` vs `Null_Donor`)
     on overall Hybrid Top-K, Carrying, Release, AND Opposite-direction pairs.
"""

from __future__ import annotations

import argparse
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
from exp_d.d2.pretrain import _compute_token_geom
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
from exp_d.d4_3_1.diag_p0_direction_conflict import (
    _paired_wilcoxon_p,
    load_or_extract_carrying_oracle,
)

from exp_d.d4_4 import (
    BASELINE_REGISTRY,
    D44_CORR_DETREND_ALPHA,
    D44_CORR_NULL_SIM,
    D44_CORR_SPATIAL_PRIOR,
    D44_CORR_TEMP,
    D44_CORR_TOP_M,
    D44_DIAG_DIR,
    D44_PHASE0_DIR,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d4_4.model import D44BehaviorModel
from exp_d.d4_4.phase0_geom_feasibility import (
    _linear_cls_acc,
    _ridge_r2,
    load_or_extract_allstage_oracle,
)
from exp_d.d4_4.rel_geom import extract_static_frame0_geometry
from exp_d.d4_4.stage_audit import fix_libero_kinematics


def _load_full_model_for_diag(arm: str, seed: int, device: torch.device) -> Tuple[Any, CorrespondenceConfig, bool]:
    """Load full pretrained model (encoder + reuse_module + bilinear_pred + optional relation_head/adapter)."""
    if arm in VARIANT_SPECS:
        spec = VARIANT_SPECS[arm]
        ckpt = variant_pretrain_dir(arm, seed) / "encoder_ema.pt"
        pl = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg_d = pl.get("config", {})
        corr_cfg = CorrespondenceConfig(
            mode="dino_role",
            temp=D44_CORR_TEMP,
            null_sim=D44_CORR_NULL_SIM,
            detrend_cell_alpha=D44_CORR_DETREND_ALPHA,
            spatial_prior=D44_CORR_SPATIAL_PRIOR,
            top_m=D44_CORR_TOP_M,
        )
        model = D44BehaviorModel(
            init_seed=seed,
            corr_cfg=corr_cfg,
            rel_distill_enabled=True,
            correspondence_in_rel_distill=True,
            enable_relation_head=bool(spec["relation_head"]),
            enable_relation_adapter=bool(spec["relation_adapter"]),
            rel_subspace_dim=int(cfg_d.get("rel_subspace_dim", 48)),
            adapter_rank=int(cfg_d.get("adapter_rank", 16)),
        )
        model.load_state_dict(pl["model_state_dict"], strict=True)
        model.local_encoder.load_state_dict(pl["encoder_state_dict"], strict=True)
        model.anchor_encoder.load_state_dict(pl["anchor_state_dict"], strict=True)
        model.anchor_frozen_ready.fill_(True)
        model.eval().to(device)
        return model, corr_cfg, bool(spec["relation_adapter"])

    # Baselines: d41_full, d43_unified
    assert arm in BASELINE_REGISTRY, f"Unknown arm: {arm}"
    reg = BASELINE_REGISTRY[arm]
    cc_dict = reg["corr_cfg"]
    if cc_dict["mode"] == "fixed":
        corr_cfg = CorrespondenceConfig(mode="fixed")
    else:
        corr_cfg = CorrespondenceConfig(
            mode="dino_role",
            temp=float(cc_dict["temp"]),
            null_sim=float(cc_dict["null_sim"]),
            detrend_cell_alpha=float(cc_dict["detrend_cell_alpha"]),
            spatial_prior=float(cc_dict["spatial_prior"]),
            top_m=int(cc_dict["top_m"]),
        )
    model = D43BehaviorModel(init_seed=seed, corr_cfg=corr_cfg, rel_distill_enabled=True)
    load_d41_full_into_d43(model, Path(reg["encoder_ckpt"]))
    model.eval().to(device)
    return model, corr_cfg, False


def _load_clips_gpu(
    benchmark: str,
    ep_arr: np.ndarray,
    fr_arr: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bm_meta = load_benchmark_metadata_and_actions(benchmark)
    ep_base = int(bm_meta["ep_id_base"])
    idx = P4x4ShardIndex(DINOV2_P4X4_CACHE_DIR, DINOV2_S4_CACHE_DIR, benchmark)
    need_gids = sorted({ep_base + int(e) for e in np.unique(ep_arr).tolist()})
    s4_feats, loc_gid = idx.load_episodes_to_gpu(need_gids, device=device)

    N = len(ep_arr)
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
    return CC, CF


@torch.inference_mode()
def _encode_pool(
    model: Any,
    CC: torch.Tensor,
    CF: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    N = CC.shape[0]
    zop_l, ctx_l, tgt_l, rop_l = [], [], [], []
    has_rel = hasattr(model, "relation_head") and (model.relation_head is not None)
    for s in range(0, N, 128):
        e = min(s + 128, N)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b_t = model.encode_local_behavior(CC[s:e])
        zop = model.extract_z_op(b_t).float()
        zop_l.append(zop)
        if has_rel:
            rop_l.append(model.relation_head.encode_relation(zop).float())
        anc = model.encode_e38b_anchor_signals(CC[s:e], None, CF[s:e], None)
        ctx_l.append(anc["ctx_reuse"])
        tgt_l.append(anc["tgt_reuse"])
    Z_op = torch.cat(zop_l, dim=0)
    CTX = torch.cat(ctx_l, dim=0)
    TGT = torch.cat(tgt_l, dim=0)
    R_op = torch.cat(rop_l, dim=0) if has_rel else None

    g_static = None
    if hasattr(model, "payload_adapter") and (model.payload_adapter is not None):
        cell_mu = (
            model.relation_head.cell_mean_ema
            if (has_rel and bool(model.relation_head.cell_mean_init.item()))
            else None
        )
        g_static = extract_static_frame0_geometry(CC, cell_mean=cell_mu)
    return {"Z_op": Z_op, "R_op": R_op, "CTX": CTX, "TGT": TGT, "g_static": g_static}


@torch.inference_mode()
def _eval_payload_mse_and_gain(
    model: Any,
    CTX: torch.Tensor,
    TGT: torch.Tensor,
    z_payload: torch.Tensor,
    anchor_mask: torch.Tensor,
    null_mse_g: np.ndarray,
    null_mse_a: np.ndarray,
    idx_slice: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute global & anchor MSE and Reuse Gain over Null in batches of 512."""
    M = z_payload.shape[0]
    if idx_slice is not None:
        ctx_q = CTX[idx_slice]
        tgt_q = TGT[idx_slice]
        am_q = anchor_mask[idx_slice]
        ng = null_mse_g[idx_slice]
        na = null_mse_a[idx_slice]
    else:
        ctx_q, tgt_q, am_q, ng, na = CTX, TGT, anchor_mask, null_mse_g, null_mse_a

    mg_l, ma_l = [], []
    for s in range(0, M, 512):
        e = min(s + 512, M)
        pred = model.reuse_module.forward_pred(ctx_q[s:e], z_payload[s:e])
        sq = (pred - tgt_q[s:e]).square().mean(dim=-1)  # (b, 32)
        mg_l.append(sq.mean(dim=-1).cpu().numpy())
        am_s = am_q[s:e]
        ma_l.append(np.array([float(sq[k][am_s[k]].mean().item()) for k in range(e - s)], dtype=np.float64))
    mg = np.concatenate(mg_l)
    ma = np.concatenate(ma_l)
    return {
        "mse_g": mg,
        "mse_a": ma,
        "gain_g": ng - mg,
        "gain_a": na - ma,
    }


@torch.inference_mode()
def _transport_pairs(
    model: Any,
    CC: torch.Tensor,
    Z_op: torch.Tensor,
    R_op: Optional[torch.Tensor],
    g_static: Optional[torch.Tensor],
    q_idx: np.ndarray,
    d_idx: np.ndarray,
    corr_cfg: CorrespondenceConfig,
    dino_desc: Optional[Dict[str, torch.Tensor]],
    device: torch.device,
    *,
    mode: str = "dino_raw",  # "fixed" | "dino_raw" | "dino_adapt"
) -> torch.Tensor:
    """Return `(M, 32, 384)` transported payload for single-donor pairs `(q_idx, d_idx)`."""
    M = len(q_idx)
    q_t = torch.from_numpy(q_idx).to(device)
    d_t = torch.from_numpy(d_idx).to(device)[:, None]
    ones_w = torch.ones((M, 1), device=device, dtype=torch.float32)

    if mode == "fixed":
        return Z_op[d_t[:, 0]]

    c_dn = compute_dino_correspondence_topk(
        CC[q_t], CC, d_t, corr_cfg,
        desc_query={k: v[q_t] for k, v in dino_desc.items()} if dino_desc is not None else None,
        desc_donor=dino_desc,
    )
    A = c_dn["A"]
    if mode == "dino_adapt" and hasattr(model, "adapt_remapped_donors_topk") and (model.payload_adapter is not None):
        gq = g_static[q_t]
        z_out, _, _ = model.adapt_remapped_donors_topk(
            Z_op, R_op, gq, g_static, d_t, A, ones_w, use_adapter=True
        )
        return z_out
    z_out, _ = remap_donor_payloads_topk(Z_op, d_t, A, ones_w)
    return z_out


def _summarize_gain_dict(g: Dict[str, np.ndarray]) -> Dict[str, float]:
    return {
        "n": int(len(g["gain_g"])),
        "gain_g": round(float(g["gain_g"].mean()), 4),
        "gain_a": round(float(g["gain_a"].mean()), 4),
        "pos_gain_g_pct": round(100.0 * float((g["gain_g"] > 0.0).mean()), 1),
        "pos_gain_a_pct": round(100.0 * float((g["gain_a"] > 0.0).mean()), 1),
        "mse_g": round(float(g["mse_g"].mean()), 4),
        "mse_a": round(float(g["mse_a"].mean()), 4),
    }


def _fit_ridge_vec(X_tr: np.ndarray, Y_tr: np.ndarray, lam: float = 10.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Xn = (X_tr - mu) / sd
    ym = Y_tr.mean(axis=0, keepdims=True)
    W = np.linalg.solve(Xn.T @ Xn + lam * np.eye(Xn.shape[1]), Xn.T @ (Y_tr - ym))
    return mu, sd, ym, W


def _pred_ridge_vec(X: np.ndarray, mu: np.ndarray, sd: np.ndarray, ym: np.ndarray, W: np.ndarray) -> np.ndarray:
    return ((X - mu) / sd) @ W + ym


@torch.inference_mode()
def run_diagnostics_for_arm_benchmark(
    arm: str,
    benchmark: str,
    kin_fixed: Dict[str, np.ndarray],
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    model, corr_cfg, has_adapter = _load_full_model_for_diag(arm, seed, device)
    # Use locked sharp DINO correspondence config for uniform cross-model comparison too
    sharp_cfg = CorrespondenceConfig(
        mode="dino_role",
        temp=D44_CORR_TEMP,
        null_sim=D44_CORR_NULL_SIM,
        detrend_cell_alpha=D44_CORR_DETREND_ALPHA,
        spatial_prior=D44_CORR_SPATIAL_PRIOR,
        top_m=D44_CORR_TOP_M,
    )
    eval_corr_cfg = sharp_cfg if corr_cfg.mode != "fixed" else sharp_cfg

    # =========================================================================
    # PART A: Carrying Pool (Exact D4.3.1 Protocol — Diagnostics #1, #2b, #4)
    # =========================================================================
    sel_raw, annos_raw = load_or_extract_carrying_oracle(benchmark, kin_fixed, max_clips=1500, workers=12)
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
    sel_c = sel_raw[keep_idx]
    annos_c = [annos_raw[i] for i in keep_idx.tolist()]
    N_c = len(sel_c)

    ep_c = kin_fixed["ep_arr"][sel_c].astype(np.int64)
    fr_c = kin_fixed["fr_arr"][sel_c].astype(np.int64)
    p_src_c = np.stack([a["p_src"] for a in annos_c], axis=0)
    r3d_c = np.stack([a["r_3d"] for a in annos_c], axis=0)
    vsrc_c = np.stack([a["v_src_3d"] for a in annos_c], axis=0)
    src_cell_c = np.array([a["cams"][0]["src"]["cell"] for a in annos_c], dtype=np.int64)
    goal_cell_c = np.array([a["cams"][0]["goal"]["cell"] for a in annos_c], dtype=np.int64)

    v_dxy = np.linalg.norm(vsrc_c[:, :2], axis=-1)
    v_dz = vsrc_c[:, 2]
    stg_c = np.full((N_c,), 3, dtype=np.int64)
    stg_c[v_dz > 0.35 * np.maximum(v_dxy, 0.015)] = 2
    stg_c[v_dz < -0.35 * np.maximum(v_dxy, 0.015)] = 4

    r3d_u = r3d_c / np.maximum(np.linalg.norm(r3d_c, axis=-1, keepdims=True), 1e-8)
    vsrc_u = vsrc_c / np.maximum(np.linalg.norm(vsrc_c, axis=-1, keepdims=True), 1e-8)
    cos_r = r3d_u @ r3d_u.T
    dpos_src = np.linalg.norm(p_src_c[:, None, :] - p_src_c[None, :, :], axis=-1)
    cross_ep_c = ep_c[:, None] != ep_c[None, :]
    same_stg_c = stg_c[:, None] == stg_c[None, :]
    xpos_c = (src_cell_c[:, None] != src_cell_c[None, :]) | (goal_cell_c[:, None] != goal_cell_c[None, :])

    CC_c, CF_c = _load_clips_gpu(benchmark, ep_c, fr_c, device)
    enc_c = _encode_pool(model, CC_c, CF_c, device)
    Z_op_c, R_op_c, CTX_c, TGT_c, gst_c = enc_c["Z_op"], enc_c["R_op"], enc_c["CTX"], enc_c["TGT"], enc_c["g_static"]
    am_c = _build_anchor_cell_mask(annos_c, device)
    desc_c = extract_frozen_dino_cell_descriptors(CC_c, center_view=True, detrend_cell_alpha=D44_CORR_DETREND_ALPHA)
    geom_c = _compute_token_geom(Z_op_c[:512])

    # Null baseline on carrying pool
    pred_null_c = model.reuse_module.forward_pred(CTX_c, torch.zeros_like(Z_op_c))
    sq_null_c = (pred_null_c - TGT_c).square().mean(dim=-1)
    null_mse_g_c = sq_null_c.mean(dim=-1).cpu().numpy()
    null_mse_a_c = np.array([float(sq_null_c[i][am_c[i]].mean().item()) for i in range(N_c)], dtype=np.float64)

    # Real Hybrid Router + Pure D2 Router on carrying pool
    ep_ct = torch.from_numpy(ep_c).to(device)
    pw_c = model.bilinear_pred.compute_pairwise_matrix(CTX_c, TGT_c, Z_op_c, z_op_self_detached=Z_op_c)
    u_ij_c = pw_c["u_ij"]
    W_d2_c, _, _, _, _ = model.reuse_module.compute_relation_weights(Z_op_c, Z_op_c, ep_ct, ep_ct)
    _, d2_topk_idx_c = torch.topk(W_d2_c, k=HYBRID_TOP_K, dim=-1)
    hyb_c = compute_hybrid_edge_distribution(
        model.reuse_module, Z_op_c, Z_op_c, u_ij_c, ep_ct, ep_ct,
        gamma_dyn=HYBRID_GAMMA_DYN, null_prior_ratio=HYBRID_NULL_PRIOR_RATIO, top_k=HYBRID_TOP_K,
    )
    W_cond_c = hyb_c["W_cond"].cpu().numpy()
    topk_idx_c = hyb_c["topk_idx"]  # (N_c, 16)
    w_cond_topk_c = hyb_c["W_cond"].gather(1, topk_idx_c)
    s_hyb_c = hyb_c["s_hyb"].cpu().numpy()

    # Conflict exposure under Real Hybrid Router
    hw = W_cond_c >= 0.05
    hw_xp = hw & xpos_c
    w_hw_xp = W_cond_c * hw_xp
    xp_mass_tot = float(w_hw_xp.sum())
    conflict_exposure = {
        "hyb_xpos_highw_frac_pct": round(100.0 * xp_mass_tot / max(float((W_cond_c * hw).sum()), 1e-8), 1),
        "hyb_xpos_aligned_pct": round(100.0 * float((w_hw_xp * (cos_r > 0.5)).sum()) / max(xp_mass_tot, 1e-8), 1),
        "hyb_xpos_conflict_pct": round(100.0 * float((w_hw_xp * (cos_r <= 0.5)).sum()) / max(xp_mass_tot, 1e-8), 1),
        "hyb_xpos_opposite_pct": round(100.0 * float((w_hw_xp * (cos_r < -0.5)).sum()) / max(xp_mass_tot, 1e-8), 1),
    }

    # --- Diagnostic 4 (Carrying): Overall Hybrid Top-K Ablations (Normal, Adapter_Removed, Donor_Shuffle, Null) ---
    corr_hyb_c = compute_dino_correspondence_topk(CC_c, CC_c, topk_idx_c, eval_corr_cfg, desc_query=desc_c, desc_donor=desc_c)
    z_fixed_hyb_c = torch.einsum("bn,nsd->bsd", hyb_c["W_cond"], Z_op_c)
    z_raw_hyb_c, _ = remap_donor_payloads_topk(Z_op_c, topk_idx_c, corr_hyb_c["A"], w_cond_topk_c)
    if has_adapter:
        z_adapt_hyb_c, _, ad_rms_c = model.adapt_remapped_donors_topk(
            Z_op_c, R_op_c, gst_c, gst_c, topk_idx_c, corr_hyb_c["A"], w_cond_topk_c, use_adapter=True
        )
    else:
        z_adapt_hyb_c = z_raw_hyb_c
        ad_rms_c = Z_op_c.new_zeros(())

    # Donor Shuffle (strictly cross-episode random permutation of donor indices)
    rng_sh = np.random.default_rng(4409)
    shuf_idx_np = np.zeros((N_c, HYBRID_TOP_K), dtype=np.int64)
    for i in range(N_c):
        cand = np.where(cross_ep_c[i])[0]
        shuf_idx_np[i] = rng_sh.choice(cand, size=min(HYBRID_TOP_K, len(cand)), replace=False)
    shuf_idx_t = torch.from_numpy(shuf_idx_np).to(device)
    corr_shuf_c = compute_dino_correspondence_topk(CC_c, CC_c, shuf_idx_t, eval_corr_cfg, desc_query=desc_c, desc_donor=desc_c)
    if has_adapter:
        z_shuf_c, _, _ = model.adapt_remapped_donors_topk(
            Z_op_c, R_op_c, gst_c, gst_c, shuf_idx_t, corr_shuf_c["A"], w_cond_topk_c, use_adapter=True
        )
        # Null donor through adapter (must be exact 0!)
        z_null_through_ad, _, _ = model.adapt_remapped_donors_topk(
            torch.zeros_like(Z_op_c), R_op_c, gst_c, gst_c, topk_idx_c, corr_hyb_c["A"], w_cond_topk_c, use_adapter=True
        )
        null_bypass_max_abs = float(z_null_through_ad.abs().max().item())
    else:
        z_shuf_c, _ = remap_donor_payloads_topk(Z_op_c, shuf_idx_t, corr_shuf_c["A"], w_cond_topk_c)
        null_bypass_max_abs = 0.0

    ablation_carrying = {
        "fixed_hyb": _summarize_gain_dict(_eval_payload_mse_and_gain(model, CTX_c, TGT_c, z_fixed_hyb_c, am_c, null_mse_g_c, null_mse_a_c)),
        "dino_raw_adapter_removed": _summarize_gain_dict(_eval_payload_mse_and_gain(model, CTX_c, TGT_c, z_raw_hyb_c, am_c, null_mse_g_c, null_mse_a_c)),
        "dino_adapted_normal": _summarize_gain_dict(_eval_payload_mse_and_gain(model, CTX_c, TGT_c, z_adapt_hyb_c, am_c, null_mse_g_c, null_mse_a_c)),
        "donor_shuffle": _summarize_gain_dict(_eval_payload_mse_and_gain(model, CTX_c, TGT_c, z_shuf_c, am_c, null_mse_g_c, null_mse_a_c)),
        "null_bypass_max_abs": round(null_bypass_max_abs, 8),
        "adapter_delta_rms": round(float(ad_rms_c.item()), 4),
    }

    # --- Diagnostic 1a: REAL Hybrid Router & Pure D2 Router Top-16 Cross-Position Neighbors by Direction Bin ---
    def _eval_router_xpos_bins(router_topk_np: np.ndarray) -> Dict[str, Any]:
        out_bins: Dict[str, Any] = {}
        for bname, cond_fn in (
            ("aligned", lambda c: c > 0.5),
            ("ortho", lambda c: (c >= -0.5) & (c <= 0.5)),
            ("opposite", lambda c: c < -0.5),
        ):
            q_l, d_l = [], []
            for i in range(N_c):
                for j in router_topk_np[i].tolist():
                    if cross_ep_c[i, j] and same_stg_c[i, j] and xpos_c[i, j] and cond_fn(cos_r[i, j]):
                        q_l.append(i)
                        d_l.append(j)
            q_a = np.array(q_l, dtype=np.int64)
            d_a = np.array(d_l, dtype=np.int64)
            if len(q_a) > 1500:
                rng_sub = np.random.default_rng(4410)
                pick = np.sort(rng_sub.choice(len(q_a), size=1500, replace=False))
                q_a, d_a = q_a[pick], d_a[pick]
            b_res: Dict[str, Any] = {
                "n_pairs": int(len(q_a)),
                "mean_dpos_src": round(float(dpos_src[q_a, d_a].mean()), 4) if len(q_a) else 0.0,
            }
            if len(q_a) > 0:
                for mn in modes_to_eval:
                    zp = _transport_pairs(model, CC_c, Z_op_c, R_op_c, gst_c, q_a, d_a, eval_corr_cfg, desc_c, device, mode=mn)
                    b_res[mn] = _summarize_gain_dict(_eval_payload_mse_and_gain(model, CTX_c, TGT_c, zp, am_c, null_mse_g_c, null_mse_a_c, q_a))
                sh_d = np.array([rng_sh.choice(np.where(cross_ep_c[qi])[0]) for qi in q_a], dtype=np.int64)
                zp_sh = _transport_pairs(model, CC_c, Z_op_c, R_op_c, gst_c, q_a, sh_d, eval_corr_cfg, desc_c, device, mode=("dino_adapt" if has_adapter else "dino_raw"))
                b_res["donor_shuffle"] = _summarize_gain_dict(_eval_payload_mse_and_gain(model, CTX_c, TGT_c, zp_sh, am_c, null_mse_g_c, null_mse_a_c, q_a))
            out_bins[bname] = b_res
        return out_bins

    modes_to_eval = ("fixed", "dino_raw", "dino_adapt") if has_adapter else ("fixed", "dino_raw")
    hyb_xp_bins = _eval_router_xpos_bins(topk_idx_c.cpu().numpy())
    d2_xp_bins = _eval_router_xpos_bins(d2_topk_idx_c.cpu().numpy())

    # --- Diagnostic 1b: Within-Query Matched Triplets (Hybrid-selected, controlling stage & Δpos_src <= 0.08m) ---
    trip_q, trip_al, trip_or, trip_op = [], [], [], []
    for i in range(N_c):
        base_m = cross_ep_c[i] & same_stg_c[i] & xpos_c[i]
        c_al = np.where(base_m & (cos_r[i] > 0.5))[0]
        c_or = np.where(base_m & (cos_r[i] >= -0.5) & (cos_r[i] <= 0.5))[0]
        c_op = np.where(base_m & (cos_r[i] < -0.5))[0]
        if len(c_al) == 0 or len(c_or) == 0 or len(c_op) == 0:
            continue
        # Pick best Hybrid-score Opposite donor first, then match dpos_src within 0.08m for Al & Or
        j_op = int(c_op[np.argmax(s_hyb_c[i, c_op])])
        dp0 = float(dpos_src[i, j_op])
        c_al_m = c_al[np.abs(dpos_src[i, c_al] - dp0) <= 0.08]
        c_or_m = c_or[np.abs(dpos_src[i, c_or] - dp0) <= 0.08]
        if len(c_al_m) == 0 or len(c_or_m) == 0:
            continue
        j_al = int(c_al_m[np.argmax(s_hyb_c[i, c_al_m])])
        j_or = int(c_or_m[np.argmax(s_hyb_c[i, c_or_m])])
        trip_q.append(i)
        trip_al.append(j_al)
        trip_or.append(j_or)
        trip_op.append(j_op)

    tq = np.array(trip_q, dtype=np.int64)
    tal = np.array(trip_al, dtype=np.int64)
    tor = np.array(trip_or, dtype=np.int64)
    top = np.array(trip_op, dtype=np.int64)
    triplets_res: Dict[str, Any] = {"n_triplets": int(len(tq))}
    if len(tq) >= 20:
        for mn in modes_to_eval:
            g_al = _eval_payload_mse_and_gain(model, CTX_c, TGT_c, _transport_pairs(model, CC_c, Z_op_c, R_op_c, gst_c, tq, tal, eval_corr_cfg, desc_c, device, mode=mn), am_c, null_mse_g_c, null_mse_a_c, tq)
            g_or = _eval_payload_mse_and_gain(model, CTX_c, TGT_c, _transport_pairs(model, CC_c, Z_op_c, R_op_c, gst_c, tq, tor, eval_corr_cfg, desc_c, device, mode=mn), am_c, null_mse_g_c, null_mse_a_c, tq)
            g_op = _eval_payload_mse_and_gain(model, CTX_c, TGT_c, _transport_pairs(model, CC_c, Z_op_c, R_op_c, gst_c, tq, top, eval_corr_cfg, desc_c, device, mode=mn), am_c, null_mse_g_c, null_mse_a_c, tq)
            diff_g = g_op["mse_g"] - g_al["mse_g"]
            diff_a = g_op["mse_a"] - g_al["mse_a"]
            triplets_res[mn] = {
                "aligned": _summarize_gain_dict(g_al),
                "ortho": _summarize_gain_dict(g_or),
                "opposite": _summarize_gain_dict(g_op),
                "op_minus_al_mse_g": round(float(diff_g.mean()), 4),
                "op_minus_al_p_g": float(_paired_wilcoxon_p(g_op["mse_g"], g_al["mse_g"])),
                "op_minus_al_mse_a": round(float(diff_a.mean()), 4),
                "op_minus_al_p_a": float(_paired_wilcoxon_p(g_op["mse_a"], g_al["mse_a"])),
            }

    # --- Diagnostic 2b: World-Direction Decoding on Full `z_op` & Adapted `z_hat` ---
    uniq_ep_c = np.unique(ep_c)
    rng_k = np.random.default_rng(42)
    rng_k.shuffle(uniq_ep_c)
    tr_ep_c = set(uniq_ep_c[: int(0.70 * len(uniq_ep_c))].tolist())
    tr_mc = np.array([int(e) in tr_ep_c for e in ep_c], dtype=bool)
    te_mc = ~tr_mc

    z_src_np = np.stack([Z_op_c[i, src_cell_c[i]].cpu().numpy() for i in range(N_c)], axis=0)
    mu_v, sd_v, ym_v, W_v = _fit_ridge_vec(z_src_np[tr_mc], vsrc_u[tr_mc], lam=20.0)
    pred_v_self = _pred_ridge_vec(z_src_np[te_mc], mu_v, sd_v, ym_v, W_v)
    pred_v_self_u = pred_v_self / np.maximum(np.linalg.norm(pred_v_self, axis=-1, keepdims=True), 1e-8)
    self_v_r2 = float(1.0 - np.mean((pred_v_self - vsrc_u[te_mc]) ** 2) / max(float(np.mean((vsrc_u[te_mc] - vsrc_u[te_mc].mean(0, keepdims=True)) ** 2)), 1e-8))
    self_v_cos = float(np.sum(pred_v_self_u * vsrc_u[te_mc], axis=-1).mean())

    # Decode transported z_tilde (and Arm B adapted z_hat!) on held-out triplets
    te_trip_m = np.array([te_mc[qi] for qi in tq], dtype=bool) if len(tq) else np.array([], dtype=bool)
    kin_decode: Dict[str, Any] = {
        "self_zop_v3d_r2": round(self_v_r2, 4),
        "self_zop_v3d_cos": round(self_v_cos, 4),
    }
    if int(te_trip_m.sum()) >= 20:
        tqt, talt, tort, topt = tq[te_trip_m], tal[te_trip_m], tor[te_trip_m], top[te_trip_m]
        for mn in ("dino_raw", "dino_adapt") if has_adapter else ("dino_raw",):
            kd_m = {}
            for gname, darr in (("aligned", talt), ("ortho", tort), ("opposite", topt)):
                zp = _transport_pairs(model, CC_c, Z_op_c, R_op_c, gst_c, tqt, darr, eval_corr_cfg, desc_c, device, mode=mn)
                z_at_sc = np.stack([zp[k, src_cell_c[tqt[k]]].cpu().numpy() for k in range(len(tqt))], axis=0)
                pv = _pred_ridge_vec(z_at_sc, mu_v, sd_v, ym_v, W_v)
                pvu = pv / np.maximum(np.linalg.norm(pv, axis=-1, keepdims=True), 1e-8)
                kd_m[gname] = {
                    "cos_vs_v_query": round(float(np.sum(pvu * vsrc_u[tqt], axis=-1).mean()), 4),
                    "cos_vs_v_donor": round(float(np.sum(pvu * vsrc_u[darr], axis=-1).mean()), 4),
                }
            kin_decode[mn] = kd_m

    # =========================================================================
    # PART B: All-Stage + Release Pool (Diagnostics #2a, #3, #4)
    # =========================================================================
    sel_a, annos_a = load_or_extract_allstage_oracle(benchmark, kin_fixed, per_stage_max=260, workers=16)
    N_a = len(sel_a)
    ep_a = kin_fixed["ep_arr"][sel_a].astype(np.int64)
    fr_a = kin_fixed["fr_arr"][sel_a].astype(np.int64)
    s7_a = kin_fixed["manip_stage_7"][sel_a].astype(np.int64)
    r0_xy_a = np.array([a["r0_xy_norm"] for a in annos_a], dtype=np.float64)
    dd_3d_a = np.array([a["dd_3d_src_goal"] for a in annos_a], dtype=np.float64)
    r0_3d_a = np.stack([a["r0_3d"] for a in annos_a], axis=0)
    v_src_a = np.stack([a["v_src_curr"] for a in annos_a], axis=0)
    v_ee_a = np.stack([a["v_ee_curr"] for a in annos_a], axis=0)
    ee_src0_a = np.array([a["ee_src_dist0"] for a in annos_a], dtype=np.float64)
    pred_pnp_a = np.array([a["predicate"] in ("On", "In") for a in annos_a], dtype=bool)
    holding_a = pred_pnp_a & (ee_src0_a <= 0.12) & np.isin(s7_a, [2, 3, 4])
    mid_tr_a = holding_a & (r0_xy_a >= 0.12)
    near_gl_a = holding_a & (r0_xy_a < 0.12)
    pre_rel_a = pred_pnp_a & (s7_a == 4) & (r0_xy_a < 0.10)
    rel_open_a = pred_pnp_a & (s7_a == 5)

    CC_a, CF_a = _load_clips_gpu(benchmark, ep_a, fr_a, device)
    enc_a = _encode_pool(model, CC_a, CF_a, device)
    Z_op_a, R_op_a, CTX_a, TGT_a, gst_a = enc_a["Z_op"], enc_a["R_op"], enc_a["CTX"], enc_a["TGT"], enc_a["g_static"]
    am_a = _build_anchor_cell_mask(annos_a, device)
    desc_a = extract_frozen_dino_cell_descriptors(CC_a, center_view=True, detrend_cell_alpha=D44_CORR_DETREND_ALPHA)

    # Episode-disjoint 70/30 split on all-stage pool
    uniq_ep_a = np.unique(ep_a)
    rng_a = np.random.default_rng(42)
    rng_a.shuffle(uniq_ep_a)
    tr_ep_a = set(uniq_ep_a[: int(0.70 * len(uniq_ep_a))].tolist())
    tr_ma = np.array([int(e) in tr_ep_a for e in ep_a], dtype=bool)
    te_ma = ~tr_ma

    # --- Diagnostic 2a: Relation Subspace `r_op` vs Full `z_op` Probes ---
    # Pool active-weighted per-camera summary for both z_op and r_op
    act_a = desc_a["act"]  # (N_a, 2, 16)
    w_act_a = act_a / act_a.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    z_pool_a = torch.einsum("bcs,bcsd->bcd", w_act_a, Z_op_a.reshape(N_a, 2, 16, -1)).reshape(N_a, -1).cpu().numpy()
    r_pool_a = (
        torch.einsum("bcs,bcsd->bcd", w_act_a, R_op_a.reshape(N_a, 2, 16, -1)).reshape(N_a, -1).cpu().numpy()
        if R_op_a is not None
        else None
    )

    def _probe_space(X: np.ndarray, name: str) -> Dict[str, Any]:
        y3 = np.full(N_a, -1, dtype=np.int64)
        y3[mid_tr_a] = 0
        y3[near_gl_a] = 1
        y3[rel_open_a] = 2
        m3 = y3 >= 0
        acc3, f1_3 = _linear_cls_acc(X[m3 & tr_ma], y3[m3 & tr_ma], X[m3 & te_ma], y3[m3 & te_ma], 3)
        m2 = (y3 == 0) | (y3 == 1)
        acc2, f1_2 = _linear_cls_acc(X[m2 & tr_ma], y3[m2 & tr_ma], X[m2 & te_ma], y3[m2 & te_ma], 2)
        # Pre-release vs Release binary separability
        y_pr = np.full(N_a, -1, dtype=np.int64)
        y_pr[pre_rel_a] = 0
        y_pr[rel_open_a] = 1
        m_pr = y_pr >= 0
        acc_pr, f1_pr = _linear_cls_acc(X[m_pr & tr_ma], y_pr[m_pr & tr_ma], X[m_pr & te_ma], y_pr[m_pr & te_ma], 2)

        r2_dd3 = _ridge_r2(X[holding_a & tr_ma], dd_3d_a[holding_a & tr_ma, None], X[holding_a & te_ma], dd_3d_a[holding_a & te_ma, None], lam=20.0)
        r2_rxy = _ridge_r2(X[holding_a & tr_ma], r0_xy_a[holding_a & tr_ma, None], X[holding_a & te_ma], r0_xy_a[holding_a & te_ma, None], lam=20.0)
        v_src_u_a = v_src_a / np.maximum(np.linalg.norm(v_src_a, axis=-1, keepdims=True), 1e-8)
        r2_vdir = _ridge_r2(X[holding_a & tr_ma], v_src_u_a[holding_a & tr_ma], X[holding_a & te_ma], v_src_u_a[holding_a & te_ma], lam=20.0)
        # Near-goal fine placement kinematics
        r2_ng_vsrc = _ridge_r2(X[near_gl_a & tr_ma], v_src_a[near_gl_a & tr_ma], X[near_gl_a & te_ma], v_src_a[near_gl_a & te_ma], lam=20.0)
        r2_rel_vee = _ridge_r2(X[rel_open_a & tr_ma], v_ee_a[rel_open_a & tr_ma], X[rel_open_a & te_ma], v_ee_a[rel_open_a & te_ma], lam=20.0)

        # Aligned vs Opposite cosine similarity on mid-transport
        mt_i = np.where(mid_tr_a)[0]
        Xn = X[mt_i] / np.maximum(np.linalg.norm(X[mt_i], axis=-1, keepdims=True), 1e-6)
        sim_x = Xn @ Xn.T
        r_u = r0_3d_a[mt_i] / np.maximum(np.linalg.norm(r0_3d_a[mt_i], axis=-1, keepdims=True), 1e-8)
        cr = r_u @ r_u.T
        ce = ep_a[mt_i, None] != ep_a[mt_i][None, :]
        cos_al = float(sim_x[ce & (cr > 0.5)].mean()) if (ce & (cr > 0.5)).any() else 0.0
        cos_op = float(sim_x[ce & (cr < -0.5)].mean()) if (ce & (cr < -0.5)).any() else 0.0
        return {
            "stage3_f1_pct": round(100.0 * f1_3, 1),
            "mt_vs_ng_f1_pct": round(100.0 * f1_2, 1),
            "pre_rel_vs_rel_f1_pct": round(100.0 * f1_pr, 1),
            "oracle_dd3d_r2": round(r2_dd3, 4),
            "oracle_rxy_r2": round(r2_rxy, 4),
            "world_vdir_r2": round(r2_vdir, 4),
            "near_goal_vsrc_r2": round(r2_ng_vsrc, 4),
            "release_vee_r2": round(r2_rel_vee, 4),
            "mt_cos_aligned": round(cos_al, 4),
            "mt_cos_opposite": round(cos_op, 4),
            "mt_al_minus_op_gap": round(cos_al - cos_op, 4),
        }

    subspace_probes: Dict[str, Any] = {"full_z_op": _probe_space(z_pool_a, "z_op")}
    if r_pool_a is not None:
        subspace_probes["relation_r_op"] = _probe_space(r_pool_a, "r_op")

    # --- Diagnostic 3: Release & Pre-Release Terminal Stage Hybrid Router Reuse Analysis ---
    pred_null_a = model.reuse_module.forward_pred(CTX_a, torch.zeros_like(Z_op_a))
    sq_null_a = (pred_null_a - TGT_a).square().mean(dim=-1)
    null_mse_g_a = sq_null_a.mean(dim=-1).cpu().numpy()
    null_mse_a_a = np.array([float(sq_null_a[i][am_a[i]].mean().item()) for i in range(N_a)], dtype=np.float64)

    ep_at = torch.from_numpy(ep_a).to(device)
    pw_a = model.bilinear_pred.compute_pairwise_matrix(CTX_a, TGT_a, Z_op_a, z_op_self_detached=Z_op_a)
    hyb_a = compute_hybrid_edge_distribution(
        model.reuse_module, Z_op_a, Z_op_a, pw_a["u_ij"], ep_at, ep_at,
        gamma_dyn=HYBRID_GAMMA_DYN, null_prior_ratio=HYBRID_NULL_PRIOR_RATIO, top_k=HYBRID_TOP_K,
    )
    topk_a = hyb_a["topk_idx"]
    w_cond_topk_a = hyb_a["W_cond"].gather(1, topk_a)
    W_cond_a_np = hyb_a["W_cond"].cpu().numpy()
    t1_a_np = hyb_a["top1_don_idx"].cpu().numpy()
    corr_a = compute_dino_correspondence_topk(CC_a, CC_a, topk_a, eval_corr_cfg, desc_query=desc_a, desc_donor=desc_a)

    z_fix_a = torch.einsum("bn,nsd->bsd", hyb_a["W_cond"], Z_op_a)
    z_raw_a, _ = remap_donor_payloads_topk(Z_op_a, topk_a, corr_a["A"], w_cond_topk_a)
    if has_adapter:
        z_ad_a, _, _ = model.adapt_remapped_donors_topk(
            Z_op_a, R_op_a, gst_a, gst_a, topk_a, corr_a["A"], w_cond_topk_a, use_adapter=True
        )
    else:
        z_ad_a = z_raw_a

    g_fix_a = _eval_payload_mse_and_gain(model, CTX_a, TGT_a, z_fix_a, am_a, null_mse_g_a, null_mse_a_a)
    g_raw_a = _eval_payload_mse_and_gain(model, CTX_a, TGT_a, z_raw_a, am_a, null_mse_g_a, null_mse_a_a)
    g_ad_a = _eval_payload_mse_and_gain(model, CTX_a, TGT_a, z_ad_a, am_a, null_mse_g_a, null_mse_a_a)

    # Donor Shuffle on all-stage pool (Diagnostic 4 on terminal/all stages too)
    cross_ep_a = ep_a[:, None] != ep_a[None, :]
    shuf_a_np = np.zeros((N_a, HYBRID_TOP_K), dtype=np.int64)
    for i in range(N_a):
        cand = np.where(cross_ep_a[i])[0]
        shuf_a_np[i] = rng_sh.choice(cand, size=min(HYBRID_TOP_K, len(cand)), replace=False)
    shuf_a_t = torch.from_numpy(shuf_a_np).to(device)
    corr_sh_a = compute_dino_correspondence_topk(CC_a, CC_a, shuf_a_t, eval_corr_cfg, desc_query=desc_a, desc_donor=desc_a)
    if has_adapter:
        z_sh_a, _, _ = model.adapt_remapped_donors_topk(
            Z_op_a, R_op_a, gst_a, gst_a, shuf_a_t, corr_sh_a["A"], w_cond_topk_a, use_adapter=True
        )
    else:
        z_sh_a, _ = remap_donor_payloads_topk(Z_op_a, shuf_a_t, corr_sh_a["A"], w_cond_topk_a)
    g_sh_a = _eval_payload_mse_and_gain(model, CTX_a, TGT_a, z_sh_a, am_a, null_mse_g_a, null_mse_a_a)

    def _slice_summary(g: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, float]:
        return {
            "n": int(mask.sum()),
            "gain_g": round(float(g["gain_g"][mask].mean()), 4),
            "gain_a": round(float(g["gain_a"][mask].mean()), 4),
            "pos_gain_a_pct": round(100.0 * float((g["gain_a"][mask] > 0.0).mean()), 1),
        }

    same_s7_mat = (s7_a[:, None] == s7_a[None, :]).astype(np.float64)
    stage_reuse_analysis: Dict[str, Any] = {}
    for st_name, m_st in (
        ("all_stages", np.ones(N_a, dtype=bool)),
        ("mid_transport", mid_tr_a),
        ("near_goal_place", near_gl_a),
        ("pre_release_place_down", pre_rel_a),
        ("release_open", rel_open_a),
    ):
        if int(m_st.sum()) < 10:
            continue
        t1_same = float((s7_a[m_st] == s7_a[t1_a_np[m_st]]).mean())
        w_same = float((W_cond_a_np[m_st] * same_s7_mat[m_st]).sum(axis=-1).mean())
        stage_reuse_analysis[st_name] = {
            "n": int(m_st.sum()),
            "hyb_top1_same_stage_pct": round(100.0 * t1_same, 1),
            "hyb_weighted_same_stage_pct": round(100.0 * w_same, 1),
            "fixed": _slice_summary(g_fix_a, m_st),
            "dino_raw_adapter_removed": _slice_summary(g_raw_a, m_st),
            "dino_adapted_normal": _slice_summary(g_ad_a, m_st),
            "donor_shuffle": _slice_summary(g_sh_a, m_st),
        }

    return {
        "arm": arm,
        "benchmark": benchmark,
        "has_adapter": has_adapter,
        "z_op_geom_carrying": geom_c,
        "conflict_exposure": conflict_exposure,
        "ablation_carrying": ablation_carrying,
        "hyb_xpos_direction_bins": hyb_xp_bins,
        "d2_xpos_direction_bins": d2_xp_bins,
        "matched_triplets": triplets_res,
        "kinematic_direction_decode": kin_decode,
        "subspace_probes": subspace_probes,
        "terminal_and_stage_reuse": stage_reuse_analysis,
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D4.4 Comprehensive Diagnostics (#1-#4)")
    p.add_argument("--arms", nargs="+", default=["d41_full", "d43_unified"])
    p.add_argument("--benchmarks", nargs="+", default=["combination", "chain"])
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    chain_fix = fix_libero_kinematics(extract_chain_val_kinematics(max_eps=500, seed=42))
    combo_raw_all = _extract_combo_test_3d_kinematics()
    co_keep = (combo_raw_all["fr_arr"] % 16) == 0
    combo_fix = fix_libero_kinematics({k: v[co_keep] for k, v in combo_raw_all.items()})
    kins = {"chain": chain_fix, "combination": combo_fix}

    for arm in args.arms:
        arm_out: Dict[str, Any] = {"arm": arm, "seed": args.seed, "benchmarks": {}}
        for bm in args.benchmarks:
            t1 = time.monotonic()
            res = run_diagnostics_for_arm_benchmark(arm, bm, kins[bm], args.seed, device)
            res["elapsed_sec"] = round(time.monotonic() - t1, 1)
            arm_out["benchmarks"][bm] = res

            # Compact readable summary print
            ab = res["ablation_carrying"]
            bins = res["hyb_xpos_direction_bins"]
            tr = res["matched_triplets"]
            kd = res["kinematic_direction_decode"]
            rel = res["terminal_and_stage_reuse"].get("release_open", {})
            pre = res["terminal_and_stage_reuse"].get("pre_release_place_down", {})
            mode_k = "dino_adapt" if res["has_adapter"] else "dino_raw"
            print(f"\n=== [D4.4 Diag | {arm} | {bm}] ({res['elapsed_sec']}s) eRank={res['z_op_geom_carrying']['erank_tok']} ===", flush=True)
            print(
                f"  Ablation(Carry): Norm={ab['dino_adapted_normal']['gain_g']:+.4f}/{ab['dino_adapted_normal']['gain_a']:+.4f} "
                f"| NoAdapt={ab['dino_raw_adapter_removed']['gain_g']:+.4f}/{ab['dino_raw_adapter_removed']['gain_a']:+.4f} "
                f"| Shuf={ab['donor_shuffle']['gain_g']:+.4f}/{ab['donor_shuffle']['gain_a']:+.4f} "
                f"| NullBypass={ab['null_bypass_max_abs']:.2e}",
                flush=True,
            )
            for bn in ("aligned", "ortho", "opposite"):
                bd = bins[bn].get(mode_k, {})
                bd_raw = bins[bn].get("dino_raw", {})
                print(
                    f"  HybXPos[{bn:8s} n={bins[bn]['n_pairs']:4d}]: "
                    f"{mode_k} G/A={bd.get('gain_g',0):+.4f}/{bd.get('gain_a',0):+.4f} (posA={bd.get('pos_gain_a_pct',0):4.1f}%) "
                    f"| raw G/A={bd_raw.get('gain_g',0):+.4f}/{bd_raw.get('gain_a',0):+.4f}",
                    flush=True,
                )
            if mode_k in tr:
                tm = tr[mode_k]
                print(
                    f"  Triplets(n={tr['n_triplets']}): Op-Al G={tm['op_minus_al_mse_g']:+.4f}(p={tm['op_minus_al_p_g']:.2e}) "
                    f"A={tm['op_minus_al_mse_a']:+.4f}(p={tm['op_minus_al_p_a']:.2e}) | Opp GainG/A={tm['opposite']['gain_g']:+.4f}/{tm['opposite']['gain_a']:+.4f}",
                    flush=True,
                )
            if mode_k in kd:
                kopp = kd[mode_k]["opposite"]
                print(
                    f"  KinDecode: self v3D R2={kd['self_zop_v3d_r2']:.3f} cos={kd['self_zop_v3d_cos']:+.3f} "
                    f"| Opp({mode_k}) cos(v_q/v_d)={kopp['cos_vs_v_query']:+.3f}/{kopp['cos_vs_v_donor']:+.3f}",
                    flush=True,
                )
            sp_z = res["subspace_probes"]["full_z_op"]
            sp_r = res["subspace_probes"].get("relation_r_op")
            print(
                f"  Subspace: z_op(3Stg={sp_z['stage3_f1_pct']}%, dd3R2={sp_z['oracle_dd3d_r2']:.3f}, vDirR2={sp_z['world_vdir_r2']:.3f}, Al/Op={sp_z['mt_cos_aligned']:+.2f}/{sp_z['mt_cos_opposite']:+.2f})"
                + (
                    f" | r_op(3Stg={sp_r['stage3_f1_pct']}%, dd3R2={sp_r['oracle_dd3d_r2']:.3f}, vDirR2={sp_r['world_vdir_r2']:.3f}, Al/Op={sp_r['mt_cos_aligned']:+.2f}/{sp_r['mt_cos_opposite']:+.2f})"
                    if sp_r
                    else ""
                ),
                flush=True,
            )
            if rel and pre:
                print(
                    f"  Terminal: PreRel(n={pre['n']}, stgT1={pre['hyb_top1_same_stage_pct']}%) G/A={pre['dino_adapted_normal']['gain_g']:+.4f}/{pre['dino_adapted_normal']['gain_a']:+.4f} "
                    f"| Release(n={rel['n']}, stgT1={rel['hyb_top1_same_stage_pct']}%) G/A={rel['dino_adapted_normal']['gain_g']:+.4f}/{rel['dino_adapted_normal']['gain_a']:+.4f}",
                    flush=True,
                )

        out_path = D44_DIAG_DIR / f"d44_diag_{arm}_seed{args.seed}.json"
        atomic_write_json(arm_out, out_path)
        print(f"[D4.4Diag] Saved {out_path}", flush=True)

    print(f"[D4.4Diag] ALL DONE in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
