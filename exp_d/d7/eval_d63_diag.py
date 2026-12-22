#!/usr/bin/env python3
"""D7 Full D6.3 Diagnostic Reuse + Part 3E Interaction Predictor Donor Necessity & Physical Audit.

Runs the exact D6.3 diagnostic suite (Parts 1, 2, 3A-3D) on `d7_self_int` and `d7_cross_int`
(read-only reuse of `exp_d/d6_3/outputs/cache/{shared_meta,exact_priors,balanced_pools,part3_pair_sets}.pt`),
plus:
  - Part 1 Extra: `CrossLoc_SameContainer` vs `SameLoc_DiffContainer` routing weight audit at release
  - Part 3E: Exact EMA `interaction_pred` Donor Necessity (`Null / Self / Router / Shuffle`),
             `BiB Exact DS_SG` vs `CrossLoc_SameBib` vs `SameGL_OppBib` interaction gain,
             and within-query Spearman ρ vs `preRelRMSE / |ΔrelZ| / |Δvz| / |Δdecel|`.

All outputs are stored cleanly under `exp_d/d7/outputs/diagnostics/d63/` (never mutating D6.3).
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import CTX_DIM, DINOV2_P4X4_CACHE_DIR, NUM_PATCHES_4X4, NUM_SPATIAL_TOKENS, OP_DIM
from exp_d.d3.model import detrend_2d_spatial_position
from exp_d.d6_2 import D62_GT_DIR
import exp_d.d6_3 as d63_pkg
import exp_d.d6_3.model_loader as d63_ml
import exp_d.d6_3.part1_cross_task_reuse as d63_p1
import exp_d.d6_3.part2_stage_switching as d63_p2
import exp_d.d6_3.part3_reuse_effectiveness as d63_p3
import exp_d.d6_3.prepare_data as d63_prep
import exp_d.d6_3.routing_engine as d63_re

from exp_d.d7 import (
    D7_DIAG_DIR,
    DEFAULT_SEED,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d7.eval_offline import load_d7_full_model_ema
from exp_d.d7.model import D7BehaviorModel, INT_TARGET_DIM


D7_D63_DIR = D7_DIAG_DIR / "d63"


def _register_d7_in_d63(arms: List[str], seed: int) -> None:
    """Temporarily register D7 models into D6.3's in-memory registries (zero disk mutations to D6.3)."""
    orig_load = d63_ml.load_model_ema

    for arm in arms:
        spec = VARIANT_SPECS[arm]
        entry = {
            "label": spec["label"],
            "kind": "d7",
            "int_mode": spec["int_mode"],
            "has_encoder": True,
            "has_router": True,
            "has_pz_router": False,
            "router_kind": "d6_cell",  # exact same Active-Cell K_act=8 Router interface as D3/D6!
            "encoder_ckpt": variant_pretrain_dir(arm, seed) / "encoder_ema.pt",
            "full_ckpt": variant_pretrain_dir(arm, seed) / "latest_full.pt",
        }
        d63_pkg.MODEL_SPECS[arm] = entry
        d63_re.MODEL_SPECS[arm] = entry
        d63_ml.MODEL_SPECS[arm] = entry
        d63_p3.MODEL_SPECS[arm] = entry

    def _patched_load(model_key: str, device: torch.device):
        if model_key in VARIANT_SPECS:
            sp = d63_pkg.MODEL_SPECS[model_key]
            return load_d7_full_model_ema(sp["full_ckpt"], sp["int_mode"], device=device)
        return orig_load(model_key, device=device)

    d63_ml.load_model_ema = _patched_load
    d63_p3.load_model_ema = _patched_load


@torch.inference_mode()
def _extract_d7_model_cache(
    arm: str,
    model: D7BehaviorModel,
    clip_curr: torch.Tensor,
    meta: Dict[str, Any],
    device: torch.device,
    out_path: Path,
) -> Dict[str, Any]:
    """Extract frozen EMA `z_ctx`, `z_op`, and Active-Cell Router projections (`q_cell`, `k_cell`, `temp`)."""
    N = int(clip_curr.shape[0])
    z_ctx = torch.empty((N, NUM_SPATIAL_TOKENS, CTX_DIM), dtype=torch.float16)
    z_op = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float16)

    enc = model.local_encoder
    bs = 256
    for s in range(0, N, bs):
        e = min(s + bs, N)
        cb = clip_curr[s:e].to(device=device, dtype=torch.float32)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            b_full = enc(cb)
        z_ctx[s:e] = b_full[..., :CTX_DIM].to(torch.float16).cpu()
        z_op[s:e] = b_full[..., CTX_DIM:].to(torch.float16).cpu()

    rm = model.reuse_module
    temp = float(rm.log_temp.exp().clamp(0.05, 0.50).item())
    K_act = int(meta["saliency_top_idx"].shape[1])

    z_op_all = z_op.to(device=device, dtype=torch.float32)
    gate_all = meta["saliency_gate"].to(device=device, dtype=torch.float32)
    tidx_all = meta["saliency_top_idx"].to(device=device, dtype=torch.long)
    z_gated = z_op_all * gate_all.unsqueeze(-1)
    b_idx = torch.arange(N, device=device)[:, None].expand(N, K_act)
    z_flat = z_gated[b_idx, tidx_all].reshape(N * K_act, OP_DIM)
    cell_flat = tidx_all.reshape(N * K_act)
    sp_f = cell_flat % NUM_PATCHES_4X4
    cam_f = cell_flat // NUM_PATCHES_4X4
    z_det = detrend_2d_spatial_position(z_flat, sp_f)

    d_rk = int(rm.cam_emb.embedding_dim)
    q_cell = torch.empty((N * K_act, d_rk), dtype=torch.float16)
    k_cell = torch.empty((N * K_act, d_rk), dtype=torch.float16)
    bs_c = 4096
    for s in range(0, N * K_act, bs_c):
        e = min(s + bs_c, N * K_act)
        qc = F.normalize(rm.q_proj(z_det[s:e]) + rm.cam_emb(cam_f[s:e]), dim=-1, eps=1e-6)
        kc = F.normalize(rm.k_proj(z_det[s:e]) + rm.cam_emb(cam_f[s:e]), dim=-1, eps=1e-6)
        q_cell[s:e] = qc.to(torch.float16).cpu()
        k_cell[s:e] = kc.to(torch.float16).cpu()

    out = {
        "model_key": arm,
        "label": VARIANT_SPECS[arm]["label"],
        "z_ctx": z_ctx,
        "z_op": z_op,
        "router_kind": "d6_cell",
        "router_temp": temp,
        "top_k_donors": int(rm.top_k_donors),
        "q_cell": q_cell.reshape(N, K_act, d_rk),
        "k_cell": k_cell.reshape(N, K_act, d_rk),
    }
    torch.save(out, out_path)
    del z_op_all, gate_all, tidx_all, z_gated, z_flat, z_det
    torch.cuda.empty_cache()
    return out


def _audit_xloc_vs_sameloc_routing(
    routing_res: Dict[str, Any],
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Audit Top-1 and Top-16 routing weight to CrossLoc_SameContainer vs SameLoc_DiffContainer at release."""
    ch = meta["ch"]
    gc_vocab = meta["vocab"]["goal_container_names"]
    ccls = np.array(
        ["black_bowl" if gc_vocab[int(c)] == "black_bowl" else ("table_region" if gc_vocab[int(c)].startswith("main_table_") else gc_vocab[int(c)]) for c in ch["goal_container_id"]]
    )
    rel_idx = np.where(ch["macro_stage"] == 3)[0]
    bib_rel = rel_idx[ch["is_bib"][rel_idx]]
    nb_rel = rel_idx[~ch["is_bib"][rel_idx]]

    t1 = routing_res["nat_all"]["top1_idx"]
    out: Dict[str, Any] = {}
    for sname, q_arr in (("release_all", rel_idx), ("release_bib", bib_rel), ("release_non_bib", nb_rel)):
        d_arr = t1[q_arr]
        same_gex = ch["goal_exact_id"][q_arr] == ch["goal_exact_id"][d_arr]
        same_gloc = ch["goal_loc_id"][q_arr] == ch["goal_loc_id"][d_arr]
        same_ccls = ccls[q_arr] == ccls[d_arr]
        same_bib = ch["is_bib"][q_arr] == ch["is_bib"][d_arr]
        out[sname] = {
            "n": int(len(q_arr)),
            "top1_exact_goal_pct": round(100.0 * float(same_gex.mean()), 2),
            "top1_xloc_same_container_pct": round(100.0 * float(((~same_gloc) & same_ccls).mean()), 2),
            "top1_sameloc_diff_container_pct": round(100.0 * float((same_gloc & (~same_ccls)).mean()), 2),
            "top1_same_container_any_loc_pct": round(100.0 * float(same_ccls.mean()), 2),
            "top1_same_bib_pct": round(100.0 * float(same_bib.mean()), 2),
        }
    return out


@torch.inference_mode()
def _eval_part3e_interaction_predictor(
    arm: str,
    model: D7BehaviorModel,
    mcache: Dict[str, Any],
    r_router: Dict[str, Any],
    meta: Dict[str, Any],
    pair_sets: Dict[str, Any],
    reg_feats: Dict[str, np.ndarray],
    clip_curr: torch.Tensor,
    clip_fut: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """Part 3E: Exact EMA `interaction_pred` Donor Necessity, Container Sensitivity & Physical Spearman ρ."""
    ch = meta["ch"]
    N = int(clip_curr.shape[0])
    rm = model.reuse_module
    ip = rm.interaction_pred
    ip.eval()

    # Precompute stop-gradient normalized per-active-cell interaction targets Y_int (N, 8, 56) on GPU
    tidx_all = meta["saliency_top_idx"].to(device=device, dtype=torch.long)  # (N, 8)
    gate_all = meta["saliency_gate"].to(device=device, dtype=torch.float32)
    ctx_all = meta["ctx_reuse"].to(device=device, dtype=torch.float32)
    z_op_all = mcache["z_op"].to(device=device, dtype=torch.float32)
    q_cell = mcache["q_cell"].to(device=device, dtype=torch.float32)
    k_cell = mcache["k_cell"].to(device=device, dtype=torch.float32)
    inv_temp = 1.0 / float(mcache["router_temp"])

    b_idx = torch.arange(N, device=device)[:, None].expand(N, 8)
    z_act = (z_op_all * gate_all.unsqueeze(-1))[b_idx, tidx_all]  # (N, 8, 384)
    ctx_act = ctx_all[b_idx, tidx_all]                            # (N, 8, 384)
    ctx_cam_all = torch.stack([ctx_all[:, :16].mean(dim=1), ctx_all[:, 16:].mean(dim=1)], dim=1)  # (N, 2, 384)
    cam_act = tidx_all // 16
    ctx_cam_act = ctx_cam_all.gather(1, cam_act[..., None].expand(N, 8, OP_DIM))  # (N, 8, 384)

    y_int_act = torch.empty((N, 8, INT_TARGET_DIM), device=device, dtype=torch.float32)
    bs = 256
    for s in range(0, N, bs):
        e = min(s + bs, N)
        y32 = model.compute_interaction_targets(
            clip_curr[s:e].to(device=device, dtype=torch.float32),
            clip_fut[s:e].to(device=device, dtype=torch.float32),
            normalize=True,
        )
        ti = tidx_all[s:e]
        y_int_act[s:e] = y32.gather(1, ti[..., None].expand(e - s, 8, INT_TARGET_DIM))

    def _eval_int_pairs(q_np: np.ndarray, d_np: np.ndarray, *, is_self: bool = False, is_null: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        M = len(q_np)
        loss_out = np.zeros(M, dtype=np.float32)
        mse_out = np.zeros(M, dtype=np.float32)
        qt = torch.from_numpy(q_np.astype(np.int64)).to(device)
        dt = torch.from_numpy(d_np.astype(np.int64)).to(device)
        for s in range(0, M, 512):
            e = min(s + 512, M)
            qi = qt[s:e]
            di = dt[s:e]
            B = e - s
            cl = ctx_act[qi].reshape(B * 8, OP_DIM)
            cc = ctx_cam_act[qi].reshape(B * 8, OP_DIM)
            cid = tidx_all[qi].reshape(B * 8)
            yt = y_int_act[qi].reshape(B * 8, INT_TARGET_DIM)
            if is_null:
                zd = torch.zeros_like(cl)
                pred = ip(cl, cc, zd, cid)
                l = rm.per_cell_int_loss(pred, yt).reshape(B, 8).mean(dim=-1)
                m = (pred - yt).square().mean(dim=-1).reshape(B, 8).mean(dim=-1)
            elif is_self:
                zd = z_act[qi].reshape(B * 8, OP_DIM)
                pred = ip(cl, cc, zd, cid)
                l = rm.per_cell_int_loss(pred, yt).reshape(B, 8).mean(dim=-1)
                m = (pred - yt).square().mean(dim=-1).reshape(B, 8).mean(dim=-1)
            else:
                # Independent per-donor-cell interaction prediction weighted by active-cell Router softmax over the donor's 8 active cells!
                qb = q_cell[qi]   # (B, 8, D)
                kb = k_cell[di]   # (B, 8, D)
                sc = torch.bmm(qb, kb.transpose(1, 2)) * inv_temp  # (B, 8, 8)
                w = torch.softmax(sc, dim=-1)                       # (B, 8, 8)
                # Evaluate all 8 donor cells independently per query active cell (NO mixing shortcut!)
                hc = ip.encode_query(cl, cc, cid).reshape(B, 8, -1)  # (B, 8, H)
                hd_d, g_d, b_d = ip.encode_donor(z_act[di].reshape(B * 8, OP_DIM))
                H = hc.shape[-1]
                hd_d = hd_d.reshape(B, 8, H)
                g_d = g_d.reshape(B, 8, H)
                b_d = b_d.reshape(B, 8, H)
                # Broadcast (B, 8_q, 1, H) with (B, 1, 8_d, H) -> (B, 8, 8, 56)
                pred_k = ip.combine_and_predict(hc.unsqueeze(2), hd_d.unsqueeze(1), g_d.unsqueeze(1), b_d.unsqueeze(1))
                yt_k = y_int_act[qi].unsqueeze(2).expand_as(pred_k)
                err_k = rm.per_cell_int_loss(pred_k, yt_k)  # (B, 8, 8)
                mse_k = (pred_k - yt_k).square().mean(dim=-1)
                l = (w * err_k).sum(dim=-1).mean(dim=-1)    # (B,)
                m = (w * mse_k).sum(dim=-1).mean(dim=-1)    # (B,)
            loss_out[s:e] = l.cpu().numpy()
            mse_out[s:e] = m.cpu().numpy()
        return loss_out, mse_out

    q_valid = pair_sets["q_valid"]
    Q = len(q_valid)
    st_q = ch["macro_stage"][q_valid]
    bib_q = ch["is_bib"][q_valid]
    var_y = y_int_act[q_valid].square().mean(dim=(-2, -1)).cpu().numpy()

    null_l, null_m = _eval_int_pairs(q_valid, q_valid, is_null=True)
    self_l, self_m = _eval_int_pairs(q_valid, q_valid, is_self=True)
    d_act_r = r_router["nat_all"]["top1_idx"][q_valid]
    act_r_l, act_r_m = _eval_int_pairs(q_valid, d_act_r)

    # Evaluate forced_rand categories + CrossLoc_SameBib at release!
    forced_rand = pair_sets["forced_rand"]
    rand_l, rand_m = {}, {}
    for cn in ("ST_CrossEp", "SS_DG", "DS_SG", "DS_DG", "DS_sameGL_oppBib", "Donor_Shuffle"):
        dmat = forced_rand[cn]
        R = dmat.shape[1]
        la = np.full((Q, R), np.nan, dtype=np.float32)
        ma = np.full((Q, R), np.nan, dtype=np.float32)
        for r in range(R):
            ok = dmat[:, r] >= 0
            if ok.any():
                la[ok, r], ma[ok, r] = _eval_int_pairs(q_valid[ok], dmat[ok, r])
        rand_l[cn] = np.nanmean(la, axis=1)
        rand_m[cn] = np.nanmean(ma, axis=1)

    # Also evaluate BiB Release CrossLoc_SameBib (cross-task BiB at DIFFERENT goal_loc!)
    rng = np.random.default_rng(7300)
    rel_bib_pos = np.where((st_q == 3) & bib_q)[0]
    rel_all_q = np.where(ch["macro_stage"] == 3)[0]
    xloc_bib_l = np.full(Q, np.nan, dtype=np.float32)
    xloc_bib_m = np.full(Q, np.nan, dtype=np.float32)
    q_x_l, d_x_l = [], []
    for pos in rel_bib_pos.tolist():
        qg = int(q_valid[pos])
        cand = rel_all_q[
            (ch["task_id"][rel_all_q] != ch["task_id"][qg])
            & ch["is_bib"][rel_all_q]
            & (ch["goal_loc_id"][rel_all_q] != ch["goal_loc_id"][qg])
        ]
        if len(cand) > 0:
            pick = rng.choice(cand, size=min(3, len(cand)), replace=False)
            for dd in pick.tolist():
                q_x_l.append(pos)
                d_x_l.append(dd)
    if q_x_l:
        qx_arr = np.array(q_x_l, dtype=np.int64)
        dx_arr = np.array(d_x_l, dtype=np.int64)
        lx, mx = _eval_int_pairs(q_valid[qx_arr], dx_arr)
        for pos in np.unique(qx_arr).tolist():
            mm = qx_arr == pos
            xloc_bib_l[pos] = float(lx[mm].mean())
            xloc_bib_m[pos] = float(mx[mm].mean())

    shuf_l = rand_l["Donor_Shuffle"]

    def _summ_cond(lv: np.ndarray, mv: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
        ok = mask & np.isfinite(lv)
        if not ok.any():
            return {"n": 0}
        gn = null_l[ok] - lv[ok]
        gs = shuf_l[ok] - lv[ok]
        r2 = 1.0 - float(mv[ok].mean()) / max(float(var_y[ok].mean()), 1e-8)
        return {
            "n": int(ok.sum()),
            "loss": round(float(lv[ok].mean()), 5),
            "r2": round(float(r2), 4),
            "gain_vs_null": round(float(gn.mean()), 5),
            "gain_vs_shuf": round(float(gs.mean()), 5),
        }

    cond_map = {
        "Null": (null_l, null_m),
        "Self": (self_l, self_m),
        "Router_Actual_T1": (act_r_l, act_r_m),
        "Donor_Shuffle": (rand_l["Donor_Shuffle"], rand_m["Donor_Shuffle"]),
        "ST_CrossEp": (rand_l["ST_CrossEp"], rand_m["ST_CrossEp"]),
        "SS_DG": (rand_l["SS_DG"], rand_m["SS_DG"]),
        "DS_SG": (rand_l["DS_SG"], rand_m["DS_SG"]),
        "DS_sameGL_oppBib": (rand_l["DS_sameGL_oppBib"], rand_m["DS_sameGL_oppBib"]),
        "BiB_xLoc_SameBib": (xloc_bib_l, xloc_bib_m),
        "DS_DG": (rand_l["DS_DG"], rand_m["DS_DG"]),
    }
    slices = {
        "overall": np.ones(Q, dtype=bool),
        "grasp_all": st_q == 1,
        "release_all": st_q == 3,
        "release_bib": (st_q == 3) & bib_q,
        "release_non_bib": (st_q == 3) & (~bib_q),
    }
    donor_nec: Dict[str, Any] = {}
    for sname, smask in slices.items():
        donor_nec[sname] = {cn: _summ_cond(lv, mv, smask) for cn, (lv, mv) in cond_map.items()}

    # Paired Wilcoxon tests for BiB release interaction gain: DS_SG vs SameGL_OppBib & xLoc_SameBib vs SameGL_OppBib
    rel_bib_m = (st_q == 3) & bib_q
    bib_tests = {
        "bib_rel_DSSG_vs_SameGL_OppBib": d63_p3._paired_wilcoxon(
            (null_l - rand_l["DS_SG"])[rel_bib_m], (null_l - rand_l["DS_sameGL_oppBib"])[rel_bib_m]
        ),
        "bib_rel_xLocSameBib_vs_SameGL_OppBib": d63_p3._paired_wilcoxon(
            (null_l - xloc_bib_l)[rel_bib_m], (null_l - rand_l["DS_sameGL_oppBib"])[rel_bib_m]
        ),
        "all_rel_DSSG_vs_DSDG": d63_p3._paired_wilcoxon(
            (null_l - rand_l["DS_SG"])[st_q == 3], (null_l - rand_l["DS_DG"])[st_q == 3]
        ),
        "overall_Router_vs_Shuffle": d63_p3._paired_wilcoxon(null_l - act_r_l, null_l - shuf_l),
    }

    # Physical sensitivity (within-query Spearman ρ) of Interaction Reuse Gain on reg_q / reg_d!
    reg_q = pair_sets["reg_q"]
    reg_d = pair_sets["reg_d"]
    reg_int_l, _ = _eval_int_pairs(reg_q, reg_d)
    # Compute null_loss for reg_q via index map from q_valid
    null_full = np.full(N, np.nan, dtype=np.float32)
    null_full[q_valid] = null_l
    reg_int_gain = null_full[reg_q] - reg_int_l
    reg_st = ch["macro_stage"][reg_q]
    i_ss = (ch["src_loc_id"][reg_q] == ch["src_loc_id"][reg_d])
    i_sg = (ch["goal_exact_id"][reg_q] == ch["goal_exact_id"][reg_d])
    i_sgl = (ch["goal_loc_id"][reg_q] == ch["goal_loc_id"][reg_d])

    phys_keys = [
        "traj_app_ee_src_rmse_cm",
        "traj_prerel_rmse_cm",
        "abs_d_ep_rel_dz_cm",
        "abs_d_ep_pre_vz_cms",
        "abs_d_ep_decel_cms",
        "abs_d_contact_before_rel_s",
    ]

    def _corr_slice(mask: np.ndarray) -> Dict[str, Any]:
        ok = mask & np.isfinite(reg_int_gain)
        out: Dict[str, Any] = {"n": int(ok.sum())}
        if ok.sum() < 20:
            return out
        ym = reg_int_gain[ok]
        qm = reg_q[ok]
        _, inv = np.unique(qm, return_inverse=True)
        cnt = np.bincount(inv).astype(np.float64)
        ym_dm = ym - (np.bincount(inv, weights=ym) / cnt)[inv]
        for k in phys_keys:
            xm = reg_feats[k][ok]
            r_dm, p_dm = spearmanr(ym_dm, xm)
            out[k] = {
                "rho_within_q": round(float(r_dm), 4) if np.isfinite(r_dm) else 0.0,
                "p_within_q": float(f"{p_dm:.3e}") if p_dm < 1e-3 else round(float(p_dm), 6),
            }
        return out

    phys_sens = {
        "grasp_all": _corr_slice(reg_st == 1),
        "release_all": _corr_slice(reg_st == 3),
        "release_same_gloc": _corr_slice((reg_st == 3) & i_sgl),
        "release_within_DSSG": _corr_slice((reg_st == 3) & i_sg & (~i_ss)),
        "release_bib": _corr_slice((reg_st == 3) & ch["is_bib"][reg_q]),
    }

    del y_int_act, z_act, ctx_act, ctx_cam_act, z_op_all, gate_all, ctx_all, q_cell, k_cell
    torch.cuda.empty_cache()

    return {
        "donor_necessity": donor_nec,
        "paired_tests": bib_tests,
        "phys_sensitivity_spearman": phys_sens,
    }


def main() -> None:
    ensure_dirs()
    D7_D63_DIR.mkdir(parents=True, exist_ok=True)
    p = argparse.ArgumentParser(description="D7 Full D6.3 Diagnostics + Part 3E Interaction Audit")
    p.add_argument("--arms", nargs="+", default=["d7_self_int", "d7_cross_int"])
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    _register_d7_in_d63(args.arms, args.seed)

    # Read-only load of shared D6.3 held-out metadata, priors, balanced pools, and pair sets
    meta = torch.load(d63_pkg.D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    priors = torch.load(d63_pkg.D63_CACHE_DIR / "exact_priors.pt", map_location="cpu", weights_only=False)
    bal_pools = torch.load(d63_pkg.D63_CACHE_DIR / "balanced_pools.pt", map_location="cpu", weights_only=False)
    pair_sets = torch.load(d63_pkg.D63_CACHE_DIR / "part3_pair_sets.pt", map_location="cpu", weights_only=False)

    # Load held-out clip_curr & clip_fut once (~5.2 GiB CPU RAM)
    with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
        gt_all = pickle.load(f)
    gids = meta["ep"]["gid"].tolist()
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    clips = d63_prep._load_heldout_clips(gt_all, gids, p4x4_idx)
    clip_curr, clip_fut = clips["clip_curr"], clips["clip_fut"]
    del gt_all, clips

    reg_feats = d63_p3.compute_pair_physical_and_visual_features(pair_sets["reg_q"], pair_sets["reg_d"], meta, device=device)

    ch = meta["ch"]
    ep = meta["ep"]
    N = len(ch["task_id"])
    E = len(ep["gid"])
    st = ch["macro_stage"]
    sp = ch["split"]
    bib = ch["is_bib"]

    ch_slices = {
        "all_heldout": np.ones(N, dtype=bool),
        "test_unseen10": sp == 1,
        "val_only": sp == 0,
        "bib_all": bib,
        "non_bib_all": ~bib,
        "bib_test": bib & (sp == 1),
        "non_bib_test": (~bib) & (sp == 1),
    }
    ep_slices = {
        "all_heldout": np.ones(E, dtype=bool),
        "test_unseen10": ep["split"] == 1,
        "val_only": ep["split"] == 0,
        "bib_all": ep["is_bib"],
        "non_bib_all": ~ep["is_bib"],
        "bib_test": ep["is_bib"] & (ep["split"] == 1),
        "non_bib_test": (~ep["is_bib"]) & (ep["split"] == 1),
    }

    summary_path = D7_D63_DIR / f"d7_d63_summary_seed{args.seed}.json"
    summary: Dict[str, Any] = {}

    for arm in args.arms:
        ta = time.monotonic()
        print(f"\n=== [D7 D6.3 Diag] Processing {arm} ===", flush=True)
        spec = VARIANT_SPECS[arm]
        model = load_d7_full_model_ema(
            variant_pretrain_dir(arm, args.seed) / "latest_full.pt", spec["int_mode"], device=device
        )

        # 1. Extract model cache into D7_D63_DIR
        mcache_path = D7_D63_DIR / f"model_{arm}.pt"
        mcache = _extract_d7_model_cache(arm, model, clip_curr, meta, device, mcache_path)

        # 2. Run exact D6.3 routing for all 4 channels (router, z_op_cos, z_ctx_cos, full_cos)
        routings: Dict[str, Dict[str, Any]] = {}
        for ch_name in ("router", "z_op_cos", "z_ctx_cos", "full_cos"):
            r_res = d63_re.run_channel_routing(arm, ch_name, meta, mcache, bal_pools, device=device)
            torch.save(r_res, D7_D63_DIR / f"routing_{arm}_{ch_name}.pt")
            routings[ch_name] = r_res

        # 3. Part 1 (Cross-task local reuse structure + CrossLoc vs SameLoc audit)
        part1_arm: Dict[str, Any] = {}
        for ch_name, r in routings.items():
            ch_out: Dict[str, Any] = {}
            for pool_name, pr_key, cpr_key in (("nat_all", "nat_all", "conf_nat_all"), ("nat_same", "nat_same", "conf_nat_same")):
                ch_out[pool_name] = {
                    sl_nm: d63_p1._summarize_natural_pool(r[pool_name], priors[pr_key], priors[cpr_key], st, sl_m)
                    for sl_nm, sl_m in ch_slices.items()
                }
            for pool_name, cats in (("bal3_all", (1, 2, 3)), ("bal3_same", (1, 2, 3)), ("bal4_all", (0, 1, 2, 3)), ("bal4_same", (0, 1, 2, 3))):
                ch_out[pool_name] = {
                    sl_nm: d63_p1._summarize_balanced_pool(r[pool_name], cats, st, sl_m)
                    for sl_nm, sl_m in ch_slices.items()
                }
            ch_out["xloc_vs_sameloc_release"] = _audit_xloc_vs_sameloc_routing(r, meta)
            part1_arm[ch_name] = ch_out

        # 4. Part 2 (Stage switching along full trajectories)
        part2_arm: Dict[str, Any] = {}
        for ch_name, r in routings.items():
            p2_ch: Dict[str, Any] = {}
            for pool_name in ("nat_all", "nat_same", "bal3_all", "bal3_same"):
                pr_nat = priors["nat_all"] if pool_name == "nat_all" else priors["nat_same"]
                w_ss, w_ds, l_ss, l_ds, v_ch = d63_p2._reconstruct_full_arrays(r[pool_name], pool_name, N, pr_nat)
                ep_res = d63_p2._analyze_episode_switching(w_ss, w_ds, l_ss, l_ds, v_ch, meta)
                p2_ch[pool_name] = {
                    sl_nm: d63_p2._summarize_switching_slice(ep_res, sl_m) for sl_nm, sl_m in ep_slices.items()
                }
            part2_arm[ch_name] = p2_ch

        # 5. Part 3A-3D (Exact D6.3 forward_pred reuse effectiveness, M0-M3 regression, BiB 2x2)
        # Temporarily point d63_p3.D63_CACHE_DIR to D7_D63_DIR so evaluate_model_part3 reads our model & routing caches!
        orig_cache_dir = d63_p3.D63_CACHE_DIR
        d63_p3.D63_CACHE_DIR = D7_D63_DIR
        try:
            part3_arm = d63_p3.evaluate_model_part3(arm, meta, pair_sets, reg_feats, device=device)
        finally:
            d63_p3.D63_CACHE_DIR = orig_cache_dir

        # Top-1 actual physical compatibility for Router and bare z_op_cos
        all_grasp = np.where(st == 1)[0]
        all_rel = np.where(st == 3)[0]
        all_rel_bib = all_rel[bib[all_rel]]
        grasp_keys = ["raw_dino_cos", "traj_app_ee_src_rmse_cm", "ang_ee_3d_deg", "abs_d_vz_cms", "d_p_src_xy_cm"]
        rel_keys = [
            "raw_dino_cos", "traj_prerel_rmse_cm", "traj_prerel_shape_rmse_cm",
            "abs_d_ep_rel_dz_cm", "signed_d_ep_rel_dz_cm", "abs_d_ep_rel_dxy_cm",
            "abs_d_ep_pre_vz_cms", "signed_d_ep_pre_vz_cms", "abs_d_ep_decel_cms", "abs_d_contact_before_rel_s",
        ]
        def _summ_phys(qa, da, ks):
            pf = d63_p3.compute_pair_physical_and_visual_features(qa, da, meta, device=device)
            return {k: round(float(np.nanmean(pf[k])), 4) for k in ks}
        top1_phys = {}
        for ch_name in ("router", "z_op_cos", "full_cos"):
            t1 = routings[ch_name]["nat_all"]["top1_idx"]
            top1_phys[ch_name] = {
                "grasp": _summ_phys(all_grasp, t1[all_grasp], grasp_keys),
                "release": _summ_phys(all_rel, t1[all_rel], rel_keys),
                "release_bib": _summ_phys(all_rel_bib, t1[all_rel_bib], rel_keys),
            }

        # 6. Part 3E (D7 Interaction Predictor Donor Necessity, Container Separation, Physical Sensitivity)
        part3e_arm = _eval_part3e_interaction_predictor(
            arm, model, mcache, routings["router"], meta, pair_sets, reg_feats, clip_curr, clip_fut, device
        )

        del model, mcache, routings
        torch.cuda.empty_cache()

        summary[arm] = {
            "label": spec["label"],
            "elapsed_sec": round(time.monotonic() - ta, 1),
            "part1": part1_arm,
            "part2": part2_arm,
            "part3": part3_arm,
            "top1_physical_compat": top1_phys,
            "part3e_interaction_pred": part3e_arm,
        }
        atomic_write_json(summary, summary_path)

        # Print concise summary for this arm
        r_nat_rel = part1_arm["router"]["nat_all"]["all_heldout"]["release"]["categories"]["DS_SG"]["weight_pct"]
        z_nat_rel = part1_arm["z_op_cos"]["nat_all"]["all_heldout"]["release"]["categories"]["DS_SG"]["weight_pct"]
        r_sw = part2_arm["router"]["bal3_all"]["all_heldout"]["switch_score_w"]
        z_sw = part2_arm["z_op_cos"]["bal3_all"]["all_heldout"]["switch_score_w"]
        p3d = part3_arm["part3d_bib_precision_asymmetry"]["release_2x2_same_goal_loc"]
        p3e_bib = part3e_arm["donor_necessity"]["release_bib"]
        print(
            f"[D7 D6.3:{arm}] Done in {summary[arm]['elapsed_sec']}s\n"
            f"  Part1 Rel DS_SG (router/z_op): {r_nat_rel:.1f}% / {z_nat_rel:.1f}% | "
            f"Part2 Bal3 SwitchScore (router/z_op): {r_sw:+.3f} / {z_sw:+.3f}\n"
            f"  Part3D forward_pred BiB (Exact vs SameGL_Opp): {p3d['bib_from_bib_exact_DSSG']:+.4f} vs {p3d['bib_from_nb_sameGL']:+.4f} (p={p3d['bib_exact_vs_sameGL_oppBib']['p']})\n"
            f"  Part3E int_pred BiB (Exact / xLocSameBib / SameGL_Opp / Shuf): "
            f"{p3e_bib['DS_SG']['gain_vs_null']:+.4f} / {p3e_bib['BiB_xLoc_SameBib']['gain_vs_null']:+.4f} / "
            f"{p3e_bib['DS_sameGL_oppBib']['gain_vs_null']:+.4f} / {p3e_bib['Donor_Shuffle']['gain_vs_null']:+.4f} "
            f"(BiB Exact vs Opp p={part3e_arm['paired_tests']['bib_rel_DSSG_vs_SameGL_OppBib']['p']})",
            flush=True,
        )

    print(f"\n[D7 D6.3 Diag ALL DONE] Saved -> {summary_path} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
