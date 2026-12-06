"""Follow-up Zero-Training Diagnostic Audit (GPU 0):
1. Scale-invariant behavioral alignment of Router Top-1/Top-16 vs Utility Oracle Top-1/Top-16 vs Random
   (Within-Domain, Same-Sim Cross-DS, Cross-Simulator, and Anti-Scene!).
2. Anti-Scene Router-Utility Alignment (strictly bottom-50% visual scene v0 similarity).
3. Soft-16 Context Replacement Weight Sweep (w in {0.086, 0.15, 0.25, 0.40, 0.60, 0.80, 1.0})
   to quantify the exact first-order residual-correction vs second-order distance crossover.
4. Scale-invariant Cross-Query Rank Similarity (stratified by per-dataset action sim,
   scale-invariant 3D motion+grip+stage sim, and z_op dom-centered sim).
5. Visual target dv_tgt similarity & Predictor sensitivity decomposition (v0 vs z_op vs cross-sim).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, rankdata

from e5.train import atomic_write_json

from . import CACHE_DIR, DATASETS, DEFAULT_N_PER_DS, DEFAULT_SAMPLE_SEED, METRICS_DIR
from .common import (
    compute_dv_variance,
    eval_per_query_loss_batched,
    load_cached_pool,
    load_frozen_e36,
    rowwise_rank_metrics,
    strip_arrays,
    weighted_mse_and_r2,
)


def _scale_invariant_behavior_features(a7_phys: np.ndarray, ds_np: np.ndarray) -> Dict[str, np.ndarray]:
    """Build strictly scale-invariant physical behavior descriptors across Chain, Combo, RLBench."""
    N = len(a7_phys)
    # 1. Per-dataset standardized 7D action trajectory (fixes LIBERO vs RLBench unit scale!)
    a7_flat = a7_phys.reshape(N, -1).astype(np.float32)
    a7_z_perds = np.zeros_like(a7_flat)
    for d in range(3):
        m = ds_np == d
        mu = a7_flat[m].mean(axis=0, keepdims=True)
        sd = np.maximum(a7_flat[m].std(axis=0, keepdims=True), 1e-4)
        a7_z_perds[m] = (a7_flat[m] - mu) / sd

    # 2. Scale-invariant 3D motion + gripper vector (11D):
    # [unit_net(3), unit_h1(3), unit_h2(3), log1p(speed/med_d), grip_mean]
    pos = a7_phys[:, :, :3]
    net = pos.sum(axis=1)
    h1 = pos[:, :8, :].sum(axis=1)
    h2 = pos[:, 8:, :].sum(axis=1)

    def _unit(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v, axis=1, keepdims=True)
        out = np.zeros_like(v, dtype=np.float32)
        ok = n[:, 0] > 1e-6
        out[ok] = v[ok] / n[ok]
        return out

    u_net, u_h1, u_h2 = _unit(net), _unit(h1), _unit(h2)
    spd = np.linalg.norm(net, axis=1)
    spd_norm = np.zeros_like(spd, dtype=np.float32)
    dz_active = np.zeros(N, dtype=bool)
    for d in range(3):
        m = ds_np == d
        med = max(float(np.median(spd[m])), 1e-6)
        spd_norm[m] = spd[m] / med
        thr = float(np.percentile(np.abs(net[m, 2]), 40.0))
        dz_active[m] = np.abs(net[m, 2]) > thr

    grip_mean = a7_phys[:, :, 6].mean(axis=1).astype(np.float32)
    beh_vec = np.concatenate(
        [u_net, u_h1, u_h2, np.log1p(spd_norm)[:, None], grip_mean[:, None]], axis=1
    )
    beh_vec = (beh_vec - beh_vec.mean(axis=0, keepdims=True)) / np.maximum(beh_vec.std(axis=0, keepdims=True), 1e-4)
    beh_n = beh_vec / np.maximum(np.linalg.norm(beh_vec, axis=1, keepdims=True), 1e-6)

    # Pairwise per-dataset standardized action MSE
    sq = np.sum(a7_z_perds * a7_z_perds, axis=1, keepdims=True)
    act_mse_perds = np.maximum((sq + sq.T - 2.0 * (a7_z_perds @ a7_z_perds.T)) / a7_z_perds.shape[1], 0.0)

    return {
        "a7_z_perds": a7_z_perds,
        "act_mse_perds": act_mse_perds.astype(np.float32),
        "beh_cos": (beh_n @ beh_n.T).astype(np.float32),
        "dir_cos": (u_net @ u_net.T).astype(np.float32),
        "dz_sign": (net[:, 2] >= 0.0).astype(np.int64),
        "dz_active": dz_active,
    }


def _eval_selection_behavior(
    sel_idx: np.ndarray,      # (Q,) donor indices
    q_idx: np.ndarray,        # (Q,) query indices
    beh: Dict[str, np.ndarray],
    stage_u: np.ndarray,
    grip_bin: np.ndarray,
    v0_cos: np.ndarray,
    dv_cos: np.ndarray,
) -> Dict[str, float]:
    act_mse = float(beh["act_mse_perds"][q_idx, sel_idx].mean())
    dir_cos = float(beh["dir_cos"][q_idx, sel_idx].mean())
    beh_cos = float(beh["beh_cos"][q_idx, sel_idx].mean())
    stage_m = 100.0 * float((stage_u[q_idx] == stage_u[sel_idx]).mean())
    grip_m = 100.0 * float((grip_bin[q_idx] == grip_bin[sel_idx]).mean())
    act_dz = beh["dz_active"][q_idx]
    dz_m = 100.0 * float((beh["dz_sign"][q_idx[act_dz]] == beh["dz_sign"][sel_idx[act_dz]]).mean())
    v0_c = float(v0_cos[q_idx, sel_idx].mean())
    dv_c = float(dv_cos[q_idx, sel_idx].mean())
    return {
        "perds_act_mse": round(act_mse, 4),
        "dir_cos_3d": round(dir_cos, 4),
        "beh_vec_cos": round(beh_cos, 4),
        "stage6_match_pct": round(stage_m, 2),
        "grip_match_pct": round(grip_m, 2),
        "dz_sign_match_pct": round(dz_m, 2),
        "v0_scene_cos": round(v0_c, 4),
        "dv_target_cos": round(dv_c, 4),
    }


@torch.inference_mode()
def main() -> None:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_frozen_e36(device)
    rm = model.reuse_module

    pool = load_cached_pool(CACHE_DIR / f"pooled_{DEFAULT_N_PER_DS}x3_s{DEFAULT_SAMPLE_SEED}.npz", device)
    mats = np.load(CACHE_DIR / "pooled_1536_matrices.npz", allow_pickle=False)

    z_op = pool["z_op"]
    v0 = pool["v0"]
    dv_tgt = pool["dv_tgt"]
    seg_valid = pool["seg_valid"]
    ds_np = mats["ds_ids"]
    valid_np = mats["valid_mask"]
    S_np = mats["pre_softmax_score"]
    L_single_np = mats["L_single"]
    L_ctx_np = mats["L_ctx"]
    L_renorm_np = mats["L_renorm_base"]
    L_rand_single = mats["L_rand_single_exact"]
    L_soft16_np = mats["L_soft16"]
    top16_idx_np = mats["top16_idx"]
    top16_w_np = mats["top16_weights"]
    U_single_rand = L_rand_single[:, None] - L_single_np

    N = len(ds_np)
    sim_np = (ds_np == 2).astype(np.int64)
    seg_valid_sum_np = seg_valid.sum(dim=1).cpu().numpy()
    _, var_dv_all = compute_dv_variance(dv_tgt, seg_valid)

    # Compute v0 cosine, dv_tgt cosine, domain-centered z_op cosine, and scale-invariant behavior
    v0_f = v0.reshape(N, -1).cpu().numpy()
    v0_n = v0_f / np.maximum(np.linalg.norm(v0_f, axis=1, keepdims=True), 1e-8)
    v0_cos = (v0_n @ v0_n.T).astype(np.float32)

    dv_f = (dv_tgt * seg_valid[:, :, None, None]).reshape(N, -1).cpu().numpy()
    dv_n = dv_f / np.maximum(np.linalg.norm(dv_f, axis=1, keepdims=True), 1e-8)
    dv_cos = (dv_n @ dv_n.T).astype(np.float32)

    z_np = z_op.cpu().numpy()
    z_dc = z_np.copy()
    for d in range(3):
        m = ds_np == d
        z_dc[m] -= z_np[m].mean(axis=0, keepdims=True)
    z_dc_n = z_dc / np.maximum(np.linalg.norm(z_dc, axis=1, keepdims=True), 1e-8)
    z_dc_cos = (z_dc_n @ z_dc_n.T).astype(np.float32)

    beh = _scale_invariant_behavior_features(pool["a7_phys"], ds_np)
    stage_u = pool["manip_stage_u"]
    grip_bin = pool["grip_bin"]

    # ------------------------------------------------------------------
    # 1. Scale-Invariant Behavioral Alignment: Router vs Utility Oracle vs Scale-Inv GT-Act vs Random
    # ------------------------------------------------------------------
    print("[Followup 1/5] Scale-invariant behavioral alignment (Router vs Oracle vs Random) ...", flush=True)
    med_v0 = float(np.median(v0_cos[valid_np]))
    anti_scene_mask = valid_np & (v0_cos <= med_v0)
    regimes = {
        "pooled_all": valid_np,
        "within_domain": valid_np & (ds_np[:, None] == ds_np[None, :]),
        "same_sim_cross_ds": valid_np & (ds_np[:, None] != ds_np[None, :]) & (sim_np[:, None] == sim_np[None, :]),
        "cross_simulator": valid_np & (sim_np[:, None] != sim_np[None, :]),
        "anti_scene_bottom50_v0": anti_scene_mask,
        "anti_scene_within_domain": anti_scene_mask & (ds_np[:, None] == ds_np[None, :]),
    }

    rng = np.random.default_rng(42)
    beh_comparison: Dict[str, Any] = {}
    anti_scene_align: Dict[str, Any] = {}

    for reg_name, rmask in regimes.items():
        q_ok = rmask.sum(axis=1) >= 16
        q_idx = np.where(q_ok)[0]
        rm_sub = rmask[q_ok]
        sv_sub = seg_valid_sum_np[q_ok]
        _, vd_sub = compute_dv_variance(dv_tgt[torch.from_numpy(q_idx).to(device)], seg_valid[torch.from_numpy(q_idx).to(device)])

        S_sub = np.where(rm_sub, S_np[q_ok], -1e9)
        L_sub = np.where(rm_sub, L_single_np[q_ok], 1e9)
        beh_sub = np.where(rm_sub, beh["beh_cos"][q_ok], -1e9)
        act_sub = np.where(rm_sub, -beh["act_mse_perds"][q_ok], -1e9)

        r1_idx = np.argmax(S_sub, axis=1)
        o1_idx = np.argmin(L_sub, axis=1)
        b1_idx = np.argmax(beh_sub, axis=1)
        a1_idx = np.argmax(act_sub, axis=1)

        # Random 5-draw average
        rnd_stats = []
        for _ in range(5):
            r_sel = np.array([rng.choice(np.where(rm_sub[k])[0]) for k in range(len(q_idx))], dtype=np.int64)
            st = _eval_selection_behavior(r_sel, q_idx, beh, stage_u, grip_bin, v0_cos, dv_cos)
            st["dv_r2"] = weighted_mse_and_r2(L_single_np[q_idx, r_sel], sv_sub, vd_sub)["dv_r2"]
            rnd_stats.append(st)
        rnd_mean = {k: round(float(np.mean([d[k] for d in rnd_stats])), 4) for k in rnd_stats[0]}

        def _pack_sel(sel: np.ndarray) -> Dict[str, float]:
            st = _eval_selection_behavior(sel, q_idx, beh, stage_u, grip_bin, v0_cos, dv_cos)
            mt = weighted_mse_and_r2(L_single_np[q_idx, sel], sv_sub, vd_sub)
            st["dv_mse"] = mt["dv_mse"]
            st["dv_r2"] = mt["dv_r2"]
            return st

        beh_comparison[reg_name] = {
            "n_queries": int(len(q_idx)),
            "random_top1": rnd_mean,
            "router_top1": _pack_sel(r1_idx),
            "utility_oracle_top1": _pack_sel(o1_idx),
            "scale_inv_beh_top1_offline": _pack_sel(b1_idx),
            "perds_act_top1_offline": _pack_sel(a1_idx),
        }

        if reg_name.startswith("anti_scene"):
            L_rnd_a = np.where(rm_sub, L_single_np[q_ok], 0.0).sum(axis=1) / np.maximum(rm_sub.sum(axis=1), 1.0)
            U_a = L_rnd_a[:, None] - L_single_np[q_ok]
            al_a = rowwise_rank_metrics(S_np[q_ok], U_a, rm_sub, compute_kendall=True)
            anti_scene_align[reg_name] = strip_arrays(al_a)

    # ------------------------------------------------------------------
    # 2. Soft-16 Context Replacement Weight Sweep (Explaining rho_ctx = 0.208 vs rho_single = 0.781)
    # ------------------------------------------------------------------
    print("[Followup 2/5] Soft-16 Context Replacement Weight Sweep (w = 0.086 .. 1.0) ...", flush=True)
    # Use deterministic 256-query balanced subset (86/86/84) across all 1536 donors for fast exact sweep
    q_sub = np.concatenate([np.arange(0, 86), np.arange(512, 512 + 86), np.arange(1024, 1024 + 84)])
    q_sub_t = torch.from_numpy(q_sub).to(device)
    top1_j = torch.from_numpy(top16_idx_np[q_sub, 0]).to(device)
    w1_actual = torch.from_numpy(top16_w_np[q_sub, 0]).to(device)
    z_s16_sub = torch.from_numpy(mats["W_top16"][q_sub]).to(device) @ z_op
    c_rest_sub = z_s16_sub - w1_actual[:, None] * z_op[top1_j]
    z_renorm_sub = c_rest_sub / (1.0 - w1_actual[:, None]).clamp_min(1e-6)
    L_ren_sub = eval_per_query_loss_batched(rm, v0[q_sub_t], dv_tgt[q_sub_t], seg_valid[q_sub_t], z_renorm_sub).cpu().numpy()

    fp = rm.forward_pred
    hs_sub = fp.scene_enc(v0[q_sub_t].float().reshape(len(q_sub), -1))
    dv_sub_f = dv_tgt[q_sub_t].float().reshape(len(q_sub), 4, 1536)
    sv_sub_t = seg_valid[q_sub_t]
    den_sub = sv_sub_t.sum(dim=1).clamp_min(1.0) * 1536.0

    weight_sweep: List[Dict[str, Any]] = []
    for w_val in (0.086, 0.15, 0.25, 0.40, 0.60, 0.80, 1.00):
        L_w = torch.empty((len(q_sub), N), device=device, dtype=torch.float32)
        for qs in range(0, len(q_sub), 16):
            qe = min(qs + 16, len(q_sub))
            qc = qe - qs
            for ms in range(0, N, 256):
                me = min(ms + 256, N)
                mc = me - ms
                z_mix = w_val * z_op[None, ms:me, :] + (1.0 - w_val) * z_renorm_sub[qs:qe, None, :]
                hz = fp.z_enc(z_mix.reshape(qc * mc, -1))
                gamma, beta = fp.film(hz).chunk(2, dim=-1)
                hs_e = hs_sub[qs:qe, None, :].expand(qc, mc, -1).reshape(qc * mc, -1)
                h_o = fp.trunk(hs_e * (1.0 + 0.5 * torch.tanh(gamma)) + beta + hz)
                pred = fp.delta_v_head(h_o).reshape(qc, mc, 4, 1536)
                dsq = (pred - dv_sub_f[qs:qe, None, :, :]).square().sum(dim=-1)
                L_w[qs:qe, ms:me] = (dsq * sv_sub_t[qs:qe, None, :]).sum(dim=-1) / den_sub[qs:qe, None]
        L_w_np = L_w.cpu().numpy()
        vm_sub = valid_np[q_sub]
        U_w = L_ren_sub[:, None] - L_w_np
        al_w = rowwise_rank_metrics(S_np[q_sub], U_w, vm_sub, compute_kendall=False)
        # Span of loss across valid donors per query
        spans = [float(np.percentile(L_w_np[i, vm_sub[i]], 95) - np.percentile(L_w_np[i, vm_sub[i]], 5)) for i in range(len(q_sub))]
        stds = [float(np.std(L_w_np[i, vm_sub[i]])) for i in range(len(q_sub))]
        u_at_r1 = U_w[np.arange(len(q_sub)), top16_idx_np[q_sub, 0]]
        weight_sweep.append({
            "replace_weight_w": w_val,
            "spearman_mean": al_w["spearman"]["mean"],
            "top5_overlap_pct": al_w["top5_overlap_pct"],
            "top16_overlap_pct": al_w["top16_overlap_pct"],
            "r1_util_percentile": al_w["router_top1_util_percentile"]["mean"],
            "loss_p95_minus_p05_mean": round(float(np.mean(spans)), 6),
            "loss_std_across_donors_mean": round(float(np.mean(stds)), 6),
            "r1_neg_vs_renorm_pct": round(100.0 * float((u_at_r1 < 0.0).mean()), 2),
        })

    # ------------------------------------------------------------------
    # 3. Scale-Invariant Cross-Query Rank Similarity
    # ------------------------------------------------------------------
    print("[Followup 3/5] Scale-invariant cross-query rank diversity ...", flush=True)
    rng_q = np.random.default_rng(777)
    n_qp = 3000
    q1 = rng_q.integers(0, N, size=n_qp)
    q2 = rng_q.integers(0, N, size=n_qp)
    ok = q1 != q2
    q1, q2 = q1[ok], q2[ok]

    cq_r_sp, cq_u_sp, cq_beh_c, cq_act_m, cq_zdc_c, cq_dv_c, cq_same_ds = [], [], [], [], [], [], []
    for i1, i2 in zip(q1, q2):
        vm = valid_np[i1] & valid_np[i2]
        cq_r_sp.append(float(pearsonr(rankdata(S_np[i1, vm]), rankdata(S_np[i2, vm])).statistic))
        cq_u_sp.append(float(pearsonr(rankdata(U_single_rand[i1, vm]), rankdata(U_single_rand[i2, vm])).statistic))
        cq_beh_c.append(float(beh["beh_cos"][i1, i2]))
        cq_act_m.append(float(beh["act_mse_perds"][i1, i2]))
        cq_zdc_c.append(float(z_dc_cos[i1, i2]))
        cq_dv_c.append(float(dv_cos[i1, i2]))
        cq_same_ds.append(int(ds_np[i1] == ds_np[i2]))

    cq_r_sp = np.array(cq_r_sp)
    cq_u_sp = np.array(cq_u_sp)
    cq_beh_c = np.array(cq_beh_c)
    cq_act_m = np.array(cq_act_m)
    cq_zdc_c = np.array(cq_zdc_c)
    cq_dv_c = np.array(cq_dv_c)
    cq_same_ds = np.array(cq_same_ds, dtype=bool)

    def _strat_pair(sim_arr: np.ndarray, mask_opt: np.ndarray | None = None) -> Dict[str, float]:
        m = np.ones(len(sim_arr), dtype=bool) if mask_opt is None else mask_opt
        s = sim_arr[m]
        r = cq_r_sp[m]
        u = cq_u_sp[m]
        p10, p90 = np.percentile(s, [10, 90])
        hi = s >= p90
        lo = s <= p10
        return {
            "top10pct_sim_router_rank_sp": round(float(r[hi].mean()), 4),
            "bot10pct_sim_router_rank_sp": round(float(r[lo].mean()), 4),
            "top10pct_sim_util_rank_sp": round(float(u[hi].mean()), 4),
            "bot10pct_sim_util_rank_sp": round(float(u[lo].mean()), 4),
            "corr_with_router_rank_sp": round(float(pearsonr(s, r).statistic), 4),
            "corr_with_util_rank_sp": round(float(pearsonr(s, u).statistic), 4),
        }

    cross_query_scale_inv = {
        "all_pairs_router_rank_sp_mean": round(float(cq_r_sp.mean()), 4),
        "all_pairs_util_rank_sp_mean": round(float(cq_u_sp.mean()), 4),
        "corr_router_rank_sim_vs_util_rank_sim": round(float(pearsonr(cq_r_sp, cq_u_sp).statistic), 4),
        "by_scale_inv_beh_cos_all": _strat_pair(cq_beh_c),
        "by_perds_act_sim_within_ds": _strat_pair(-cq_act_m, cq_same_ds),
        "by_zop_domcent_cos_all": _strat_pair(cq_zdc_c),
        "by_dv_target_cos_all": _strat_pair(cq_dv_c),
    }

    # ------------------------------------------------------------------
    # 4. Pairwise Correlation of S_ij and U_single with dv_target_cos & scale-inv beh_cos
    # ------------------------------------------------------------------
    print("[Followup 4/5] Checking correlation of S_ij & U(i,j) with dv_target_cos and scale-inv behavior ...", flush=True)
    pair_corrs: Dict[str, Any] = {}
    for reg_name, rmask in [
        ("pooled_all", valid_np),
        ("within_domain", valid_np & (ds_np[:, None] == ds_np[None, :])),
        ("same_sim_cross_ds", valid_np & (ds_np[:, None] != ds_np[None, :]) & (sim_np[:, None] == sim_np[None, :])),
        ("cross_simulator", valid_np & (sim_np[:, None] != sim_np[None, :])),
    ]:
        # Compute per-query Spearman of S and U against dv_cos, v0_cos, beh_cos, -act_mse_perds, z_dc_cos
        q_ok = rmask.sum(axis=1) >= 16
        m_sub = rmask[q_ok]
        def _mean_row_sp(A: np.ndarray, B: np.ndarray) -> float:
            vals = []
            for k in range(len(m_sub)):
                vm = m_sub[k]
                vals.append(float(pearsonr(rankdata(A[k, vm]), rankdata(B[k, vm])).statistic))
            return round(float(np.mean(vals)), 4)

        pair_corrs[reg_name] = {
            "S_vs_U_single": _mean_row_sp(S_np[q_ok], U_single_rand[q_ok]),
            "S_vs_zop_domcent_cos": _mean_row_sp(S_np[q_ok], z_dc_cos[q_ok]),
            "U_vs_zop_domcent_cos": _mean_row_sp(U_single_rand[q_ok], z_dc_cos[q_ok]),
            "S_vs_dv_target_cos": _mean_row_sp(S_np[q_ok], dv_cos[q_ok]),
            "U_vs_dv_target_cos": _mean_row_sp(U_single_rand[q_ok], dv_cos[q_ok]),
            "S_vs_scale_inv_beh_cos": _mean_row_sp(S_np[q_ok], beh["beh_cos"][q_ok]),
            "U_vs_scale_inv_beh_cos": _mean_row_sp(U_single_rand[q_ok], beh["beh_cos"][q_ok]),
            "S_vs_perds_act_sim": _mean_row_sp(S_np[q_ok], -beh["act_mse_perds"][q_ok]),
            "U_vs_perds_act_sim": _mean_row_sp(U_single_rand[q_ok], -beh["act_mse_perds"][q_ok]),
            "S_vs_v0_scene_cos": _mean_row_sp(S_np[q_ok], v0_cos[q_ok]),
            "U_vs_v0_scene_cos": _mean_row_sp(U_single_rand[q_ok], v0_cos[q_ok]),
        }

    # ------------------------------------------------------------------
    # 5. Direct Predictor Ceiling & Variance Attribution (Scene v0 vs Donor z vs Unexplained)
    # ------------------------------------------------------------------
    print("[Followup 5/5] Quantifying Encoder / Router / Predictor error budget ...", flush=True)
    L_self_np = mats["L_self"]
    L_mean_dom = mats["L_null_mean_domain"]
    L_mean_glob = mats["L_null_mean_global"]
    L_zero = mats["L_null_zero"]
    # Compare LAM predictor (unused in Stage 3, purely read-only sanity reference) vs Reuse predictor on Self z_i
    # Actually we ONLY need reuse_mod.forward_pred to decompose the exact reuse_pred variance budget:
    # Total dv variance = var_dv_all (100%):
    #   - Explained by scene v0 + constant mean latent (no donor conditioning): R^2(NullMean_dom)
    #   - Additional variance explained by Self z_i: R^2(Self) - R^2(NullMean_dom)
    #   - Captured by Router Soft-16 vs Self: R^2(RouterSoft16) - R^2(NullMean_dom)
    #   - Unexplained residual even with Self z_i (irreducible CLIP delta_v stochasticity + Encoder/Predictor capacity): 1 - R^2(Self)
    budget: Dict[str, Any] = {}
    for label, qm, vd in [
        ("pooled_all", np.ones(N, dtype=bool), var_dv_all),
        ("chain", ds_np == 0, compute_dv_variance(dv_tgt[ds_np == 0], seg_valid[ds_np == 0])[1]),
        ("combination", ds_np == 1, compute_dv_variance(dv_tgt[ds_np == 1], seg_valid[ds_np == 1])[1]),
        ("rlbench", ds_np == 2, compute_dv_variance(dv_tgt[ds_np == 2], seg_valid[ds_np == 2])[1]),
    ]:
        r2_zero = weighted_mse_and_r2(L_zero, seg_valid_sum_np, vd, qm)["dv_r2"]
        r2_rand = weighted_mse_and_r2(L_rand_single, seg_valid_sum_np, vd, qm)["dv_r2"]
        r2_mdom = weighted_mse_and_r2(L_mean_dom, seg_valid_sum_np, vd, qm)["dv_r2"]
        r2_rt1 = weighted_mse_and_r2(L_single_np[np.arange(N), top16_idx_np[:, 0]], seg_valid_sum_np, vd, qm)["dv_r2"]
        r2_rs16 = weighted_mse_and_r2(L_soft16_np, seg_valid_sum_np, vd, qm)["dv_r2"]
        r2_self = weighted_mse_and_r2(L_self_np, seg_valid_sum_np, vd, qm)["dv_r2"]
        r2_ora1 = weighted_mse_and_r2(np.where(valid_np, L_single_np, 1e9).min(axis=1), seg_valid_sum_np, vd, qm)["dv_r2"]
        r2_lodo_p = weighted_mse_and_r2(mats["L_lodo_pruned"], seg_valid_sum_np, vd, qm)["dv_r2"]
        budget[label] = {
            "scene_only_mean_dom_r2": r2_mdom,
            "donor_signal_span_self_minus_meandom": round(r2_self - r2_mdom, 4),
            "router_top1_gain_over_meandom": round(r2_rt1 - r2_mdom, 4),
            "router_soft16_gain_over_meandom": round(r2_rs16 - r2_mdom, 4),
            "router_soft16_recovery_of_self_pct": round(100.0 * (r2_rs16 - r2_mdom) / max(r2_self - r2_mdom, 1e-6), 2),
            "router_top1_recovery_of_self_pct": round(100.0 * (r2_rt1 - r2_mdom) / max(r2_self - r2_mdom, 1e-6), 2),
            "router_top1_gap_to_oracle1_r2": round(r2_ora1 - r2_rt1, 4),
            "lodo_pruning_gain_over_soft16_r2": round(r2_lodo_p - r2_rs16, 4),
            "unexplained_even_with_self_pct": round(100.0 * (1.0 - r2_self), 2),
            "r2_zero": r2_zero,
            "r2_rand": r2_rand,
            "r2_self": r2_self,
            "r2_ora1": r2_ora1,
            "r2_rs16": r2_rs16,
            "r2_lodo_pruned": r2_lodo_p,
        }

    out = {
        "behavioral_alignment_comparison": beh_comparison,
        "anti_scene_router_utility_alignment": anti_scene_align,
        "soft16_context_weight_sweep": weight_sweep,
        "cross_query_scale_invariant": cross_query_scale_inv,
        "per_query_pairwise_spearman_drivers": pair_corrs,
        "variance_budget_decomposition": budget,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    atomic_write_json(out, METRICS_DIR / "followup_audit.json")

    print("\n================ FOLLOWUP AUDIT SUMMARY ================", flush=True)
    for reg in ("pooled_all", "within_domain", "same_sim_cross_ds", "cross_simulator", "anti_scene_bottom50_v0"):
        b = beh_comparison[reg]
        print(
            f"[{reg:22s}] RouterT1: R2={b['router_top1']['dv_r2']:.4f} dir={b['router_top1']['dir_cos_3d']:.3f} stage={b['router_top1']['stage6_match_pct']:.1f}% grip={b['router_top1']['grip_match_pct']:.1f}% dz={b['router_top1']['dz_sign_match_pct']:.1f}% dvCos={b['router_top1']['dv_target_cos']:.3f} v0Cos={b['router_top1']['v0_scene_cos']:.3f}\n"
            f"                         OracleT1: R2={b['utility_oracle_top1']['dv_r2']:.4f} dir={b['utility_oracle_top1']['dir_cos_3d']:.3f} stage={b['utility_oracle_top1']['stage6_match_pct']:.1f}% grip={b['utility_oracle_top1']['grip_match_pct']:.1f}% dz={b['utility_oracle_top1']['dz_sign_match_pct']:.1f}% dvCos={b['utility_oracle_top1']['dv_target_cos']:.3f} v0Cos={b['utility_oracle_top1']['v0_scene_cos']:.3f}\n"
            f"                         GTBehT1 : R2={b['scale_inv_beh_top1_offline']['dv_r2']:.4f} dir={b['scale_inv_beh_top1_offline']['dir_cos_3d']:.3f} stage={b['scale_inv_beh_top1_offline']['stage6_match_pct']:.1f}% grip={b['scale_inv_beh_top1_offline']['grip_match_pct']:.1f}% dz={b['scale_inv_beh_top1_offline']['dz_sign_match_pct']:.1f}% dvCos={b['scale_inv_beh_top1_offline']['dv_target_cos']:.3f} | Rand R2={b['random_top1']['dv_r2']:.4f} stage={b['random_top1']['stage6_match_pct']:.1f}%",
            flush=True,
        )
    print("\nAnti-Scene Router-Utility Alignment:")
    for k, v in anti_scene_align.items():
        print(f"  {k}: rho={v['spearman']['mean']:.4f}, tau={v['kendall']['mean']:.4f}, Top5={v['top5_overlap_pct']}%, Top16={v['top16_overlap_pct']}%", flush=True)
    print("\nSoft-16 Context Replacement Weight Sweep:")
    for row in weight_sweep:
        print(f"  w={row['replace_weight_w']:.3f}: rho={row['spearman_mean']:.4f} Top16ov={row['top16_overlap_pct']:5.2f}% R1_pct={row['r1_util_percentile']:5.1f}% span={row['loss_p95_minus_p05_mean']:.6f} R1_neg={row['r1_neg_vs_renorm_pct']:.1f}%", flush=True)
    print("\nScale-Invariant Cross-Query Rank Similarity:")
    for k, v in cross_query_scale_inv.items():
        print(f"  {k}: {v}", flush=True)
    print("\nPer-Query Pairwise Spearman Drivers:")
    for reg, d in pair_corrs.items():
        print(f"  [{reg:18s}] S-U={d['S_vs_U_single']:.3f} | S-zDC={d['S_vs_zop_domcent_cos']:.3f} U-zDC={d['U_vs_zop_domcent_cos']:.3f} | S-dv={d['S_vs_dv_target_cos']:.3f} U-dv={d['U_vs_dv_target_cos']:.3f} | S-beh={d['S_vs_scale_inv_beh_cos']:.3f} U-beh={d['U_vs_scale_inv_beh_cos']:.3f} | S-v0={d['S_vs_v0_scene_cos']:.3f} U-v0={d['U_vs_v0_scene_cos']:.3f}", flush=True)
    print("\nVariance Budget Decomposition:")
    for k, v in budget.items():
        print(f"  [{k:11s}] {v}", flush=True)
    print(f"[Followup DONE] in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
