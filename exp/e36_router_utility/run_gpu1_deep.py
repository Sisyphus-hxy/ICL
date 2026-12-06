"""GPU 1 Worker: Per-Dataset Standalone Pools, 3x3 Directed Domain Transfer Matrix,
Query-Conditioned Deep Test (Fixed-Donor, Two-Way ANOVA, Cross-Query Diversity),
and Bottleneck Attribution (Encoder vs Router vs Predictor).
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import kendalltau, pearsonr, rankdata

from e5.train import atomic_write_json

from . import (
    CACHE_DIR,
    DATASETS,
    DEFAULT_N_PER_DS,
    DEFAULT_SAMPLE_SEED,
    METRICS_DIR,
    ensure_dirs,
)
from .common import (
    compute_dv_variance,
    compute_lodo_ablation,
    compute_single_donor_loss_matrix,
    compute_soft16_context_replacement_loss_matrix,
    effective_rank,
    eval_per_query_loss_batched,
    extract_exact_router_outputs,
    gini_coeff,
    load_cached_pool,
    load_frozen_e36,
    rowwise_rank_metrics,
    strip_arrays,
    weighted_mse_and_r2,
)


def _ols_r2_and_partials(y: np.ndarray, X: np.ndarray, col_names: List[str]) -> Dict[str, Any]:
    """Standardized OLS R^2, standardized betas, univariate Pearson r, and partial correlations."""
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    y_std = (y - y.mean()) / max(float(y.std()), 1e-12)
    X_std = (X - X.mean(axis=0, keepdims=True)) / np.maximum(X.std(axis=0, keepdims=True), 1e-12)

    # Full OLS
    beta, _, _, _ = np.linalg.lstsq(X_std, y_std, rcond=None)
    y_hat = X_std @ beta
    r2_full = float(1.0 - np.mean((y_std - y_hat) ** 2))

    # Univariate r, standardized beta, leave-one-feature-out delta R^2, partial correlation
    feats: Dict[str, Any] = {}
    p = X_std.shape[1]
    for j, name in enumerate(col_names):
        uni_r = float(np.mean(X_std[:, j] * y_std))
        other = [k for k in range(p) if k != j]
        Xo = X_std[:, other]
        bo_y, _, _, _ = np.linalg.lstsq(Xo, y_std, rcond=None)
        res_y = y_std - Xo @ bo_y
        r2_without = float(1.0 - np.mean(res_y ** 2))

        bo_x, _, _, _ = np.linalg.lstsq(Xo, X_std[:, j], rcond=None)
        res_x = X_std[:, j] - Xo @ bo_x
        den = float(np.sqrt(np.sum(res_x ** 2) * np.sum(res_y ** 2)))
        part_r = float(np.sum(res_x * res_y) / den) if den > 1e-12 else 0.0

        feats[name] = {
            "univariate_r": round(uni_r, 4),
            "std_beta": round(float(beta[j]), 4),
            "partial_r": round(part_r, 4),
            "unique_delta_r2": round(max(r2_full - r2_without, 0.0), 5),
        }
    return {"r2_full": round(r2_full, 4), "features": feats}


def _two_way_anova_decomp(M: np.ndarray, valid_mask: np.ndarray) -> Dict[str, Any]:
    """Two-way additive decomposition M_ij = mu + a_i (query) + b_j (donor) + R_ij (interaction).

    Uses iterative alternating projections on valid entries (exact weighted least squares
    for unbalanced missing diagonal / same-episode entries!).
    """
    vf = valid_mask.astype(np.float64)
    n_tot = float(vf.sum())
    vals = np.where(valid_mask, M.astype(np.float64), 0.0)
    mu = float(vals.sum() / max(n_tot, 1.0))

    # Alternating least squares for row effect a_i and col effect b_j (converges in ~8 steps)
    a = np.zeros(M.shape[0], dtype=np.float64)
    b = np.zeros(M.shape[1], dtype=np.float64)
    row_cnt = np.maximum(vf.sum(axis=1), 1.0)
    col_cnt = np.maximum(vf.sum(axis=0), 1.0)
    for _ in range(15):
        res_r = np.where(valid_mask, M - mu - b[None, :], 0.0)
        a = res_r.sum(axis=1) / row_cnt
        a -= a.mean()
        res_c = np.where(valid_mask, M - mu - a[:, None], 0.0)
        b = res_c.sum(axis=0) / col_cnt
        b -= b.mean()

    pred_add = mu + a[:, None] + b[None, :]
    R = np.where(valid_mask, M - pred_add, 0.0)

    ss_tot = float(np.sum(((M - mu) ** 2)[valid_mask]))
    ss_q_only = float(np.sum((a[:, None] ** 2) * vf))
    ss_d_only = float(np.sum((b[None, :] ** 2) * vf))
    ss_add = float(np.sum(((pred_add - mu) ** 2)[valid_mask]))
    ss_res = float(np.sum((R ** 2)[valid_mask]))

    # Also compute exact R^2 of Query-only, Donor-only, and Query+Donor additive model
    row_mean = np.where(valid_mask, M, 0.0).sum(axis=1) / row_cnt
    col_mean = np.where(valid_mask, M, 0.0).sum(axis=0) / col_cnt
    r2_q_marginal = float(1.0 - np.sum(((M - row_mean[:, None]) ** 2)[valid_mask]) / max(ss_tot, 1e-12))
    r2_d_marginal = float(1.0 - np.sum(((M - col_mean[None, :]) ** 2)[valid_mask]) / max(ss_tot, 1e-12))
    r2_add = float(1.0 - ss_res / max(ss_tot, 1e-12))
    # Within-query variance decomposition (stripping query difficulty a_i first!)
    M_rowc = np.where(valid_mask, M - row_mean[:, None], 0.0)
    ss_within_q = float(np.sum((M_rowc ** 2)[valid_mask]))
    donor_share_within_q = float(1.0 - ss_res / max(ss_within_q, 1e-12))

    return {
        "mu": round(mu, 6),
        "var_total": round(ss_tot / max(n_tot, 1.0), 6),
        "r2_query_main_pct": round(100.0 * r2_q_marginal, 2),
        "r2_donor_main_pct": round(100.0 * r2_d_marginal, 2),
        "r2_additive_total_pct": round(100.0 * r2_add, 2),
        "interaction_residual_var_pct": round(100.0 * (1.0 - r2_add), 2),
        "within_query_global_donor_var_pct": round(100.0 * donor_share_within_q, 2),
        "within_query_interaction_var_pct": round(100.0 * (1.0 - donor_share_within_q), 2),
        "_arrays": {"a": a, "b": b, "R": R},
    }


def _geom_stats_3ds(X: np.ndarray, ds_np: np.ndarray) -> Dict[str, Any]:
    """Compute effective rank, raw anisotropy, and 3x3 domain centroid cosines for any embedding X."""
    X = np.asarray(X, dtype=np.float64)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    mu_doms = []
    per_ds = {}
    for d_idx, d_name in enumerate(DATASETS):
        m = ds_np == d_idx
        Xd = X[m]
        Xdn = Xn[m]
        mu_d = Xd.mean(axis=0)
        mu_doms.append(mu_d)
        # Raw anisotropy = mean pairwise cosine off-diagonal = (||sum x_n||^2 - N) / (N*(N-1))
        s = Xdn.sum(axis=0)
        nd = len(Xd)
        aniso = float((np.dot(s, s) - nd) / max(nd * (nd - 1), 1))
        per_ds[d_name] = {
            "erank": round(effective_rank(Xd), 2),
            "aniso_raw": round(aniso, 4),
            "mean_norm": round(float(np.linalg.norm(mu_d)), 4),
        }
    s_all = Xn.sum(axis=0)
    nt = len(X)
    aniso_all = float((np.dot(s_all, s_all) - nt) / max(nt * (nt - 1), 1))
    cent_cos = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            cent_cos[i, j] = float(
                np.dot(mu_doms[i], mu_doms[j])
                / max(np.linalg.norm(mu_doms[i]) * np.linalg.norm(mu_doms[j]), 1e-8)
            )
    return {
        "pooled_erank": round(effective_rank(X), 2),
        "pooled_aniso_raw": round(aniso_all, 4),
        "per_dataset": per_ds,
        "centroid_cos_3x3": [[round(float(v), 4) for v in row] for row in cent_cos.tolist()],
    }


@torch.inference_mode()
def run_deep_diagnostics(
    model: torch.nn.Module,
    pool: Dict[str, Any],
    device: torch.device,
    *,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t0 = time.monotonic()
    rm = model.reuse_module
    z_op = pool["z_op"]           # (N, 1536)
    v0 = pool["v0"]               # (N, 2, 768)
    dv_tgt = pool["dv_tgt"]       # (N, 4, 2, 768)
    seg_valid = pool["seg_valid"] # (N, 4)
    ep_ids = pool["ep_ids"]       # (N,)
    ds_ids = pool["ds_ids"]       # (N,)
    a7_phys = pool["a7_phys"]     # (N, 16, 7)
    stage_u = pool["manip_stage_u"]
    grip_bin = pool["grip_bin"]
    N = z_op.shape[0]

    seg_valid_sum_np = seg_valid.sum(dim=1).cpu().numpy()
    ds_np = ds_ids.cpu().numpy()
    sim_np = (ds_np == 2).astype(np.int64)
    valid_diff_ep = ep_ids[:, None] != ep_ids[None, :]
    valid_np = valid_diff_ep.cpu().numpy()
    _, var_dv_all = compute_dv_variance(dv_tgt, seg_valid)
    var_dv_by_ds: Dict[str, float] = {}
    for d_idx, d_name in enumerate(DATASETS):
        m = ds_ids == d_idx
        _, v_d = compute_dv_variance(dv_tgt[m], seg_valid[m])
        var_dv_by_ds[d_name] = v_d

    # Compute Router outputs & Single-Donor Loss matrix independently on GPU 1 (~3s!)
    print(f"[GPU1] Step 1/5: Computing Router + Single-Donor {N}x{N} matrix ...", flush=True)
    router = extract_exact_router_outputs(rm, z_op, valid_diff_ep, verify_against_module=True)
    L_single_t = compute_single_donor_loss_matrix(rm, v0, dv_tgt, seg_valid, z_op, q_chunk=32, verify=True)
    S_np = router["pre_softmax_score"].cpu().numpy().astype(np.float32)
    W16_np = router["W_top16"].cpu().numpy().astype(np.float32)
    L_single_np = L_single_t.cpu().numpy().astype(np.float32)

    valid_f = valid_np.astype(np.float64)
    L_rand_single = (np.where(valid_np, L_single_np, 0.0).sum(axis=1) / np.maximum(valid_f.sum(axis=1), 1.0)).astype(np.float32)
    L_mean_glob = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_op.mean(dim=0, keepdim=True).expand_as(z_op)).cpu().numpy()
    L_self_np = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_op).cpu().numpy()
    U_single_rand = L_rand_single[:, None] - L_single_np
    U_single_mean = L_mean_glob[:, None] - L_single_np

    # ------------------------------------------------------------------
    # Part 1: Per-Dataset Standalone Pools (512 each) + 3x3 Directed Transfer Matrix
    # ------------------------------------------------------------------
    print("[GPU1] Step 2/5: Per-dataset standalone 512 pools & 3x3 directed domain matrix ...", flush=True)
    standalone_pools: Dict[str, Any] = {}
    for d_idx, d_name in enumerate(DATASETS):
        m = ds_ids == d_idx
        m_np = ds_np == d_idx
        z_d, v0_d, dv_d, sv_d, ep_d = z_op[m], v0[m], dv_tgt[m], seg_valid[m], ep_ids[m]
        vm_d = ep_d[:, None] != ep_d[None, :]
        vm_d_np = vm_d.cpu().numpy()
        rt_d = extract_exact_router_outputs(rm, z_d, vm_d, verify_against_module=True)
        L_d = L_single_np[np.ix_(m_np, m_np)]
        L_ctx_d, L_ren_d, _ = compute_soft16_context_replacement_loss_matrix(
            rm, v0_d, dv_d, sv_d, z_d, rt_d["z_tilde_soft16"], rt_d["top1_idx"], rt_d["top16_weights"][:, 0],
            q_chunk=32, m_chunk=256, verify=True,
        )
        lodo_d = compute_lodo_ablation(rm, v0_d, dv_d, sv_d, z_d, rt_d["z_tilde_soft16"], rt_d["top16_idx"], rt_d["top16_weights"])

        L_rnd_d = np.where(vm_d_np, L_d, 0.0).sum(axis=1) / np.maximum(vm_d_np.sum(axis=1), 1.0)
        L_mean_d = eval_per_query_loss_batched(rm, v0_d, dv_d, sv_d, z_d.mean(dim=0, keepdim=True).expand_as(z_d)).cpu().numpy()
        U_s_d = L_rnd_d[:, None] - L_d
        U_m_d = L_mean_d[:, None] - L_d
        U_c_d = (L_ren_d[:, None] - L_ctx_d).cpu().numpy()
        S_d = rt_d["pre_softmax_score"].cpu().numpy()

        al_s = rowwise_rank_metrics(S_d, U_s_d, vm_d_np, compute_kendall=True)
        al_c = rowwise_rank_metrics(S_d, U_c_d, vm_d_np, compute_kendall=True)

        sv_d_np = sv_d.sum(dim=1).cpu().numpy()
        vd = var_dv_by_ds[d_name]
        t1_d = rt_d["top1_idx"].cpu().numpy()
        t16_d = rt_d["top16_idx"].cpu().numpy()
        L_r1_d = L_d[np.arange(len(L_d)), t1_d]
        L_s16_d = lodo_d["L_soft16"].cpu().numpy()
        L_ms_d = torch.from_numpy(L_d).to(device).masked_fill(~vm_d, 1e9)
        ov_d, oi16_d = torch.topk(L_ms_d, k=16, dim=1, largest=False)
        L_o1_d = ov_d[:, 0].cpu().numpy()
        L_o16_d = eval_per_query_loss_batched(rm, v0_d, dv_d, sv_d, z_d[oi16_d].mean(dim=1)).cpu().numpy()
        L_unif16_d = eval_per_query_loss_batched(rm, v0_d, dv_d, sv_d, z_d[rt_d["top16_idx"]].mean(dim=1)).cpu().numpy()

        # Random soft-16 inside standalone domain (10 draws)
        g_d = torch.Generator(device=device)
        g_d.manual_seed(seed + 100 + d_idx)
        p_d = vm_d.float() / vm_d.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        L_r16_draws = []
        for _ in range(10):
            ri = torch.multinomial(p_d, num_samples=16, replacement=False, generator=g_d)
            L_r16_draws.append(eval_per_query_loss_batched(rm, v0_d, dv_d, sv_d, z_d[ri].mean(dim=1)))
        L_r16_d = torch.stack(L_r16_draws, dim=0).mean(dim=0).cpu().numpy()

        mt_r1 = weighted_mse_and_r2(L_r1_d, sv_d_np, vd)
        mt_s16 = weighted_mse_and_r2(L_s16_d, sv_d_np, vd)
        mt_u16 = weighted_mse_and_r2(L_unif16_d, sv_d_np, vd)
        mt_rnd = weighted_mse_and_r2(L_rnd_d, sv_d_np, vd)
        mt_r16 = weighted_mse_and_r2(L_r16_d, sv_d_np, vd)
        mt_mean = weighted_mse_and_r2(L_mean_d, sv_d_np, vd)
        mt_o1 = weighted_mse_and_r2(L_o1_d, sv_d_np, vd)
        mt_o16 = weighted_mse_and_r2(L_o16_d, sv_d_np, vd)
        mt_self = weighted_mse_and_r2(L_self_np[m_np], sv_d_np, vd)

        u_lodo_d_np = lodo_d["U_lodo"].cpu().numpy()
        standalone_pools[d_name] = {
            "n_clips": int(len(L_d)),
            "single_alignment": strip_arrays(al_s),
            "ctx_alignment": strip_arrays(al_c),
            "predictive": {
                "random_single": mt_rnd,
                "random_soft16": mt_r16,
                "null_mean": mt_mean,
                "router_top1": mt_r1,
                "router_soft16": mt_s16,
                "router_uniform16": mt_u16,
                "router_lodo_pruned": weighted_mse_and_r2(lodo_d["L_lodo_pruned"].cpu().numpy(), sv_d_np, vd),
                "oracle_top1": mt_o1,
                "oracle_soft16": mt_o16,
                "self_reference": mt_self,
                "top1_capture_pct": round(100.0 * (mt_rnd["dv_mse"] - mt_r1["dv_mse"]) / max(mt_rnd["dv_mse"] - mt_o1["dv_mse"], 1e-12), 2),
                "soft16_capture_pct": round(100.0 * (mt_r16["dv_mse"] - mt_s16["dv_mse"]) / max(mt_r16["dv_mse"] - mt_o16["dv_mse"], 1e-12), 2),
            },
            "neg_utility": {
                "top16_neg_lodo_pct": round(100.0 * float((u_lodo_d_np < 0.0).mean()), 2),
                "top1_neg_lodo_pct": round(100.0 * float((u_lodo_d_np[:, 0] < 0.0).mean()), 2),
                "top16_neg_single_mean_pct": round(100.0 * float((U_m_d[np.arange(len(L_d))[:, None], t16_d] < 0.0).mean()), 2),
                "top1_neg_single_mean_pct": round(100.0 * float((U_m_d[np.arange(len(L_d)), t1_d] < 0.0).mean()), 2),
                "top16_neg_single_rand_pct": round(100.0 * float((U_s_d[np.arange(len(L_d))[:, None], t16_d] < 0.0).mean()), 2),
            },
        }

    # 3x3 Directed Domain Transfer Matrix (Query Domain qd -> Donor Domain dd)
    directed_3x3: Dict[str, Any] = {}
    for qd, q_name in enumerate(DATASETS):
        qm = ds_np == qd
        q_idx = np.where(qm)[0]
        sv_q = seg_valid_sum_np[qm]
        vd_q = var_dv_by_ds[q_name]
        for dd, d_name in enumerate(DATASETS):
            dm = ds_np == dd
            d_idx = np.where(dm)[0]
            sub_vm = valid_np[np.ix_(q_idx, d_idx)]
            sub_S = S_np[np.ix_(q_idx, d_idx)]
            sub_L = L_single_np[np.ix_(q_idx, d_idx)]
            sub_L_rnd = np.where(sub_vm, sub_L, 0.0).sum(axis=1) / np.maximum(sub_vm.sum(axis=1), 1.0)
            sub_U = sub_L_rnd[:, None] - sub_L

            al_qd = rowwise_rank_metrics(sub_S, sub_U, sub_vm, compute_kendall=True)

            # Router Top-1 & Soft-16 restricted strictly to Donor Domain dd (preserving exact router temp!)
            sub_S_t = torch.from_numpy(sub_S).to(device).masked_fill(~torch.from_numpy(sub_vm).to(device), -1e4)
            tv, ti16 = torch.topk(sub_S_t, k=16, dim=1, largest=True, sorted=True)
            w16 = torch.softmax(tv, dim=1)
            z_d_pool = z_op[torch.from_numpy(d_idx).to(device)]
            z_s16_qd = (w16[:, :, None] * z_d_pool[ti16]).sum(dim=1)
            L_r1_qd = sub_L[np.arange(len(q_idx)), ti16[:, 0].cpu().numpy()]
            L_s16_qd = eval_per_query_loss_batched(
                rm, v0[torch.from_numpy(q_idx).to(device)], dv_tgt[torch.from_numpy(q_idx).to(device)],
                seg_valid[torch.from_numpy(q_idx).to(device)], z_s16_qd
            ).cpu().numpy()

            sub_L_t = torch.from_numpy(sub_L).to(device).masked_fill(~torch.from_numpy(sub_vm).to(device), 1e9)
            ov_qd, oi16_qd = torch.topk(sub_L_t, k=16, dim=1, largest=False)
            L_o1_qd = ov_qd[:, 0].cpu().numpy()
            L_o16_qd = eval_per_query_loss_batched(
                rm, v0[torch.from_numpy(q_idx).to(device)], dv_tgt[torch.from_numpy(q_idx).to(device)],
                seg_valid[torch.from_numpy(q_idx).to(device)], z_d_pool[oi16_qd].mean(dim=1)
            ).cpu().numpy()

            mt_rnd = weighted_mse_and_r2(sub_L_rnd, sv_q, vd_q)
            mt_r1 = weighted_mse_and_r2(L_r1_qd, sv_q, vd_q)
            mt_s16 = weighted_mse_and_r2(L_s16_qd, sv_q, vd_q)
            mt_o1 = weighted_mse_and_r2(L_o1_qd, sv_q, vd_q)
            mt_o16 = weighted_mse_and_r2(L_o16_qd, sv_q, vd_q)
            mt_mean_q = weighted_mse_and_r2(L_mean_glob[qm], sv_q, vd_q)

            # Fraction of Router Top-16 in this direction that beat Global Mean
            u_m_sub = L_mean_glob[qm, None] - sub_L
            ti16_np = ti16.cpu().numpy()
            neg_vs_mean_t16 = 100.0 * float((u_m_sub[np.arange(len(q_idx))[:, None], ti16_np] < 0.0).mean())
            neg_vs_rnd_t16 = 100.0 * float((sub_U[np.arange(len(q_idx))[:, None], ti16_np] < 0.0).mean())

            key = f"{q_name}_from_{d_name}"
            directed_3x3[key] = {
                "query_domain": q_name,
                "donor_domain": d_name,
                "relation": (
                    "within_domain" if qd == dd
                    else ("same_sim_cross_ds" if (qd < 2 and dd < 2) else "cross_simulator")
                ),
                "pooled_router_weight_share_pct": round(100.0 * float(W16_np[np.ix_(q_idx, d_idx)].sum(axis=1).mean()), 2),
                "mean_pre_softmax_score": round(float(sub_S[sub_vm].mean()), 4),
                "spearman_mean": al_qd["spearman"]["mean"],
                "kendall_mean": al_qd["kendall"]["mean"],
                "top5_overlap_pct": al_qd["top5_overlap_pct"],
                "top16_overlap_pct": al_qd["top16_overlap_pct"],
                "r1_util_percentile": al_qd["router_top1_util_percentile"]["mean"],
                "random_single": mt_rnd,
                "null_mean_global": mt_mean_q,
                "router_top1": mt_r1,
                "router_soft16": mt_s16,
                "oracle_top1": mt_o1,
                "oracle_soft16": mt_o16,
                "top1_capture_pct": round(100.0 * (mt_rnd["dv_mse"] - mt_r1["dv_mse"]) / max(mt_rnd["dv_mse"] - mt_o1["dv_mse"], 1e-12), 2),
                "neg_vs_mean_top16_pct": round(neg_vs_mean_t16, 2),
                "neg_vs_rand_top16_pct": round(neg_vs_rnd_t16, 2),
            }

    # ------------------------------------------------------------------
    # Part 2: Query-Conditioned Test (Section 4 — Fix Donor j, Vary Query i)
    # ------------------------------------------------------------------
    print("[GPU1] Step 3/5: Running Query-Conditioned Test (Fixed-Donor, Two-Way ANOVA, Cross-Query) ...", flush=True)
    # Wait briefly if GPU0 hasn't finished saving pooled_1536_matrices.npz yet (for U_ctx column stats)
    mat_cache_path = CACHE_DIR / "pooled_1536_matrices.npz"
    for _ in range(40):
        if mat_cache_path.is_file():
            break
        time.sleep(1.0)
    U_ctx_renorm_np = None
    if mat_cache_path.is_file():
        mc = np.load(mat_cache_path, allow_pickle=False)
        U_ctx_renorm_np = (mc["L_renorm_base"][:, None] - mc["L_ctx"]).astype(np.float32)

    # Fixed-donor (column-wise) alignment: transpose matrices so rows = fixed Donor j, cols = varying Query i!
    col_align_single_all = rowwise_rank_metrics(S_np.T, U_single_rand.T, valid_np.T, compute_kendall=True)
    col_align_single_mean_base = rowwise_rank_metrics(S_np.T, U_single_mean.T, valid_np.T, compute_kendall=False)
    same_ds_mask = valid_np & (ds_np[:, None] == ds_np[None, :])
    cross_ds_mask = valid_np & (ds_np[:, None] != ds_np[None, :])
    cross_sim_mask = valid_np & (sim_np[:, None] != sim_np[None, :])
    col_align_single_within = rowwise_rank_metrics(S_np.T, U_single_rand.T, same_ds_mask.T, compute_kendall=True)
    col_align_single_cross = rowwise_rank_metrics(S_np.T, U_single_rand.T, cross_ds_mask.T, compute_kendall=True)
    col_align_single_cross_sim = rowwise_rank_metrics(S_np.T, U_single_rand.T, cross_sim_mask.T, compute_kendall=True)
    col_align_ctx_all = (
        rowwise_rank_metrics(S_np.T, U_ctx_renorm_np.T, valid_np.T, compute_kendall=True)
        if U_ctx_renorm_np is not None
        else None
    )

    # Per-donor variability across queries (Score, Weight, Utility, Sign-Flip Rate)
    donor_score_std = np.zeros(N, dtype=np.float64)
    donor_score_iqr = np.zeros(N, dtype=np.float64)
    donor_score_rng = np.zeros(N, dtype=np.float64)
    donor_w_std = np.zeros(N, dtype=np.float64)
    donor_w_max = np.zeros(N, dtype=np.float64)
    donor_top16_count = np.zeros(N, dtype=np.int64)
    donor_top1_count = np.zeros(N, dtype=np.int64)
    donor_u_rand_std = np.zeros(N, dtype=np.float64)
    donor_u_rand_iqr = np.zeros(N, dtype=np.float64)
    donor_u_rand_pos_frac = np.zeros(N, dtype=np.float64)
    donor_u_mean_pos_frac = np.zeros(N, dtype=np.float64)
    donor_u_ctx_pos_frac = np.zeros(N, dtype=np.float64)

    top16_idx_np = router["top16_idx"].cpu().numpy()
    top1_idx_np = router["top1_idx"].cpu().numpy()
    for j in range(N):
        vm_j = valid_np[:, j]
        sj = S_np[vm_j, j]
        wj = W16_np[vm_j, j]
        urj = U_single_rand[vm_j, j]
        umj = U_single_mean[vm_j, j]
        donor_score_std[j] = float(np.std(sj))
        donor_score_iqr[j] = float(np.percentile(sj, 75) - np.percentile(sj, 25))
        donor_score_rng[j] = float(np.max(sj) - np.min(sj))
        donor_w_std[j] = float(np.std(wj))
        donor_w_max[j] = float(np.max(wj))
        donor_top16_count[j] = int((top16_idx_np == j).sum())
        donor_top1_count[j] = int((top1_idx_np == j).sum())
        donor_u_rand_std[j] = float(np.std(urj))
        donor_u_rand_iqr[j] = float(np.percentile(urj, 75) - np.percentile(urj, 25))
        donor_u_rand_pos_frac[j] = float((urj > 0.0).mean())
        donor_u_mean_pos_frac[j] = float((umj > 0.0).mean())
        if U_ctx_renorm_np is not None:
            ucj = U_ctx_renorm_np[vm_j, j]
            donor_u_ctx_pos_frac[j] = float((ucj > 0.0).mean())

    # Two-Way ANOVA Variance Decomposition
    anova_S = _two_way_anova_decomp(S_np, valid_np)
    anova_U_single = _two_way_anova_decomp(U_single_rand, valid_np)
    anova_U_ctx = _two_way_anova_decomp(U_ctx_renorm_np, valid_np) if U_ctx_renorm_np is not None else None

    R_S = anova_S["_arrays"]["R"]
    R_U = anova_U_single["_arrays"]["R"]
    b_S = anova_S["_arrays"]["b"]
    b_U = anova_U_single["_arrays"]["b"]

    def _pair_corr(A: np.ndarray, B: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        a = A[mask]
        b = B[mask]
        # Subsample 200k for fast exact Spearman if > 200k
        pr = float(pearsonr(a, b).statistic)
        rng_c = np.random.default_rng(42)
        if len(a) > 200_000:
            idx = rng_c.choice(len(a), size=200_000, replace=False)
            ra, rb = rankdata(a[idx]), rankdata(b[idx])
        else:
            ra, rb = rankdata(a), rankdata(b)
        sr = float(pearsonr(ra, rb).statistic)
        return {"pearson_r": round(pr, 4), "spearman_rho": round(sr, 4)}

    interaction_alignment = {
        "global_donor_effect_bS_vs_bU": {
            "pearson_r": round(float(pearsonr(b_S, b_U).statistic), 4),
            "spearman_rho": round(float(pearsonr(rankdata(b_S), rankdata(b_U)).statistic), 4),
        },
        "pure_interaction_R_S_vs_R_U_all": _pair_corr(R_S, R_U, valid_np),
        "pure_interaction_R_S_vs_R_U_within": _pair_corr(R_S, R_U, same_ds_mask),
        "pure_interaction_R_S_vs_R_U_cross": _pair_corr(R_S, R_U, cross_ds_mask),
        "pure_interaction_R_S_vs_R_U_cross_sim": _pair_corr(R_S, R_U, cross_sim_mask),
    }
    if anova_U_ctx is not None:
        interaction_alignment["pure_interaction_R_S_vs_R_Uctx_all"] = _pair_corr(
            R_S, anova_U_ctx["_arrays"]["R"], valid_np
        )

    # Cross-Query Ranking Diversity (2,000 query pairs)
    # Build standardized 7D action vectors for offline behavioral similarity stratification
    a7_flat = a7_phys.reshape(N, -1).astype(np.float32)
    a7_z = (a7_flat - a7_flat.mean(axis=0, keepdims=True)) / np.maximum(a7_flat.std(axis=0, keepdims=True), 1e-4)
    # Pairwise negative action MSE (higher = more similar behavior)
    a7_sq = np.sum(a7_z * a7_z, axis=1, keepdims=True)
    act_mse_mat = np.maximum((a7_sq + a7_sq.T - 2.0 * (a7_z @ a7_z.T)) / a7_z.shape[1], 0.0)
    dpos_net = a7_phys[:, :, :3].sum(axis=1)
    dpos_u = dpos_net / np.maximum(np.linalg.norm(dpos_net, axis=1, keepdims=True), 1e-6)
    dir_cos_mat = dpos_u @ dpos_u.T

    rng_q = np.random.default_rng(seed + 444)
    n_qpairs = 2500
    q1 = rng_q.integers(0, N, size=n_qpairs)
    q2 = rng_q.integers(0, N, size=n_qpairs)
    diff_q = q1 != q2
    q1, q2 = q1[diff_q], q2[diff_q]

    cq_router_sp, cq_util_sp, cq_act_mse, cq_same_ds = [], [], [], []
    for i1, i2 in zip(q1, q2):
        vm = valid_np[i1] & valid_np[i2]
        r_s1, r_s2 = rankdata(S_np[i1, vm]), rankdata(S_np[i2, vm])
        r_u1, r_u2 = rankdata(U_single_rand[i1, vm]), rankdata(U_single_rand[i2, vm])
        cq_router_sp.append(float(pearsonr(r_s1, r_s2).statistic))
        cq_util_sp.append(float(pearsonr(r_u1, r_u2).statistic))
        cq_act_mse.append(float(act_mse_mat[i1, i2]))
        cq_same_ds.append(int(ds_np[i1] == ds_np[i2]))

    cq_router_sp = np.array(cq_router_sp)
    cq_util_sp = np.array(cq_util_sp)
    cq_act_mse = np.array(cq_act_mse)
    cq_same_ds = np.array(cq_same_ds, dtype=bool)
    q10_act, q90_act = np.percentile(cq_act_mse, [10, 90])
    sim_beh = cq_act_mse <= q10_act
    diff_beh = cq_act_mse >= q90_act

    cross_query_diversity = {
        "n_query_pairs": int(len(cq_router_sp)),
        "all_pairs_router_rank_spearman_mean": round(float(cq_router_sp.mean()), 4),
        "all_pairs_router_rank_spearman_std": round(float(cq_router_sp.std()), 4),
        "all_pairs_util_rank_spearman_mean": round(float(cq_util_sp.mean()), 4),
        "all_pairs_util_rank_spearman_std": round(float(cq_util_sp.std()), 4),
        "similar_behavior_p10_router_rank_spearman": round(float(cq_router_sp[sim_beh].mean()), 4),
        "similar_behavior_p10_util_rank_spearman": round(float(cq_util_sp[sim_beh].mean()), 4),
        "different_behavior_p90_router_rank_spearman": round(float(cq_router_sp[diff_beh].mean()), 4),
        "different_behavior_p90_util_rank_spearman": round(float(cq_util_sp[diff_beh].mean()), 4),
        "same_domain_router_rank_spearman": round(float(cq_router_sp[cq_same_ds].mean()), 4),
        "cross_domain_router_rank_spearman": round(float(cq_router_sp[~cq_same_ds].mean()), 4),
        "corr_router_rank_sim_vs_util_rank_sim": round(float(pearsonr(cq_router_sp, cq_util_sp).statistic), 4),
    }

    query_conditioned = {
        "fixed_donor_alignment": {
            "single_all_queries": strip_arrays(col_align_single_all),
            "single_mean_base_all_queries": strip_arrays(col_align_single_mean_base),
            "single_within_domain_queries": strip_arrays(col_align_single_within),
            "single_cross_domain_queries": strip_arrays(col_align_single_cross),
            "single_cross_simulator_queries": strip_arrays(col_align_single_cross_sim),
            "ctx_all_queries": strip_arrays(col_align_ctx_all) if col_align_ctx_all is not None else None,
        },
        "fixed_donor_variability": {
            "score_std_mean": round(float(donor_score_std.mean()), 4),
            "score_iqr_mean": round(float(donor_score_iqr.mean()), 4),
            "score_range_mean": round(float(donor_score_rng.mean()), 4),
            "weight_std_mean": round(float(donor_w_std.mean()), 5),
            "weight_max_mean": round(float(donor_w_max.mean()), 5),
            "donors_ever_in_top16_pct": round(100.0 * float((donor_top16_count > 0).mean()), 2),
            "donors_ever_top1_pct": round(100.0 * float((donor_top1_count > 0).mean()), 2),
            "top16_count_median": round(float(np.median(donor_top16_count)), 1),
            "top16_count_max": int(donor_top16_count.max()),
            "top16_count_gini": round(gini_coeff(donor_top16_count.astype(np.float64)), 4),
            "u_single_rand_std_mean": round(float(donor_u_rand_std.mean()), 5),
            "u_single_rand_iqr_mean": round(float(donor_u_rand_iqr.mean()), 5),
            "u_rand_sign_flip_donor_pct": round(100.0 * float(((donor_u_rand_pos_frac > 0.01) & (donor_u_rand_pos_frac < 0.99)).mean()), 2),
            "u_mean_sign_flip_donor_pct": round(100.0 * float(((donor_u_mean_pos_frac > 0.01) & (donor_u_mean_pos_frac < 0.99)).mean()), 2),
            "u_ctx_sign_flip_donor_pct": round(100.0 * float(((donor_u_ctx_pos_frac > 0.01) & (donor_u_ctx_pos_frac < 0.99)).mean()), 2) if U_ctx_renorm_np is not None else None,
            "u_rand_pos_query_frac_mean_pct": round(100.0 * float(donor_u_rand_pos_frac.mean()), 2),
            "u_rand_pos_query_frac_std_pct": round(100.0 * float(donor_u_rand_pos_frac.std()), 2),
            "u_mean_pos_query_frac_mean_pct": round(100.0 * float(donor_u_mean_pos_frac.mean()), 2),
            "u_mean_pos_query_frac_std_pct": round(100.0 * float(donor_u_mean_pos_frac.std()), 2),
        },
        "two_way_anova": {
            "router_score_S": strip_arrays(anova_S),
            "utility_single_U": strip_arrays(anova_U_single),
            "utility_ctx_U": strip_arrays(anova_U_ctx) if anova_U_ctx is not None else None,
            "interaction_alignment": interaction_alignment,
        },
        "cross_query_diversity": cross_query_diversity,
    }

    # ------------------------------------------------------------------
    # Part 3: Bottleneck Attribution (Encoder vs Router vs Predictor)
    # ------------------------------------------------------------------
    print("[GPU1] Step 4/5: Running Bottleneck Attribution (Geometry, Alt Routers, Temp Sweep, Domain-Shift Probe) ...", flush=True)
    z_np = z_op.cpu().numpy()
    z_domc_np = z_np.copy()
    dom_means = {}
    for d_idx in range(3):
        m = ds_np == d_idx
        mu_d = z_np[m].mean(axis=0)
        dom_means[d_idx] = mu_d
        z_domc_np[m] = z_np[m] - mu_d[None, :]

    qn_np = router["qn"].cpu().numpy()
    kn_np = router["kn"].cpu().numpy()
    hz_np = rm.forward_pred.z_enc(z_op).cpu().numpy()
    geometry_audit = {
        "z_op_raw": _geom_stats_3ds(z_np, ds_np),
        "z_op_domain_centered": _geom_stats_3ds(z_domc_np, ds_np),
        "router_qn": _geom_stats_3ds(qn_np, ds_np),
        "router_kn": _geom_stats_3ds(kn_np, ds_np),
        "predictor_z_enc": _geom_stats_3ds(hz_np, ds_np),
    }

    # Alternative frozen-feature score matrices (all strictly offline diagnostics on exact same frozen Predictor!)
    z_raw_n = z_np / np.maximum(np.linalg.norm(z_np, axis=1, keepdims=True), 1e-8)
    z_dc_n = z_domc_np / np.maximum(np.linalg.norm(z_domc_np, axis=1, keepdims=True), 1e-8)
    v0_flat = v0.reshape(N, -1).cpu().numpy()
    v0_n = v0_flat / np.maximum(np.linalg.norm(v0_flat, axis=1, keepdims=True), 1e-8)

    S_z_raw = (z_raw_n @ z_raw_n.T).astype(np.float32)
    S_z_dc = (z_dc_n @ z_dc_n.T).astype(np.float32)
    S_v0_scene = (v0_n @ v0_n.T).astype(np.float32)
    S_gt_act = (-act_mse_mat).astype(np.float32)
    S_oracle = U_single_rand.astype(np.float32)

    alt_score_mats = {
        "e36_learned_router": S_np,
        "raw_zop_cosine": S_z_raw,
        "domain_centered_zop_cosine": S_z_dc,
        "visual_scene_v0_cosine": S_v0_scene,
        "gt_action_similarity_offline": S_gt_act,
        "utility_oracle": S_oracle,
    }
    eval_masks = {
        "pooled_all": valid_np,
        "within_domain": same_ds_mask,
        "same_sim_cross_ds": valid_np & (ds_np[:, None] != ds_np[None, :]) & (sim_np[:, None] == sim_np[None, :]),
        "cross_simulator": cross_sim_mask,
    }

    alt_routers_res: Dict[str, Any] = {}
    for m_name, m_mask in eval_masks.items():
        # Filter queries that have valid donors in this mask (e.g. same_sim_cross_ds is LIBERO only)
        q_ok = m_mask.sum(axis=1) >= 16
        q_idx = np.where(q_ok)[0]
        m_sub = m_mask[q_ok]
        sv_sub = seg_valid_sum_np[q_ok]
        _, vd_sub = compute_dv_variance(dv_tgt[torch.from_numpy(q_idx).to(device)], seg_valid[torch.from_numpy(q_idx).to(device)])
        L_sub = L_single_np[q_ok]
        L_rnd_sub = np.where(m_sub, L_sub, 0.0).sum(axis=1) / np.maximum(m_sub.sum(axis=1), 1.0)
        U_sub = L_rnd_sub[:, None] - L_sub

        block: Dict[str, Any] = {
            "n_queries": int(len(q_idx)),
            "random_single": weighted_mse_and_r2(L_rnd_sub, sv_sub, vd_sub),
            "routers": {},
        }
        v0_q = v0[torch.from_numpy(q_idx).to(device)]
        dv_q = dv_tgt[torch.from_numpy(q_idx).to(device)]
        sv_q = seg_valid[torch.from_numpy(q_idx).to(device)]
        m_sub_t = torch.from_numpy(m_sub).to(device)

        for r_name, s_mat in alt_score_mats.items():
            s_sub = s_mat[q_ok]
            al_r = rowwise_rank_metrics(s_sub, U_sub, m_sub, compute_kendall=False)
            s_t = torch.from_numpy(s_sub).to(device).masked_fill(~m_sub_t, -1e9)
            _, i16 = torch.topk(s_t, k=16, dim=1, largest=True, sorted=True)
            L_t1 = L_sub[np.arange(len(q_idx)), i16[:, 0].cpu().numpy()]
            L_u16 = eval_per_query_loss_batched(rm, v0_q, dv_q, sv_q, z_op[i16].mean(dim=1)).cpu().numpy()
            mt_t1 = weighted_mse_and_r2(L_t1, sv_sub, vd_sub)
            mt_u16 = weighted_mse_and_r2(L_u16, sv_sub, vd_sub)
            block["routers"][r_name] = {
                "spearman_mean": al_r["spearman"]["mean"],
                "top5_overlap_pct": al_r["top5_overlap_pct"],
                "top16_overlap_pct": al_r["top16_overlap_pct"],
                "r1_util_pct": al_r["router_top1_util_percentile"]["mean"],
                "top1": mt_t1,
                "unif16": mt_u16,
            }
        # Compute capture ratio vs oracle
        r_mse = block["random_single"]["dv_mse"]
        o_t1 = block["routers"]["utility_oracle"]["top1"]["dv_mse"]
        for r_name in block["routers"]:
            rt1 = block["routers"][r_name]["top1"]["dv_mse"]
            block["routers"][r_name]["top1_capture_pct"] = round(
                100.0 * (r_mse - rt1) / max(r_mse - o_t1, 1e-12), 2
            )
        alt_routers_res[m_name] = block

    # Temperature / Sharpness Sweep on exact Router Top-16 & Full Pool + Top1-to-Mean Shrinkage Test
    temp_sweep: List[Dict[str, Any]] = []
    cos_t = router["cos_sim"]
    top16_idx = router["top16_idx"]
    top16_cos = torch.gather(cos_t, 1, top16_idx)
    for label, tau in [
        ("0.01", 0.01), ("0.03", 0.03), ("0.05", 0.05), ("0.07", 0.07),
        ("0.1227_actual", router["temp"]), ("0.25", 0.25), ("0.50", 0.50), ("inf_uniform", None),
    ]:
        if tau is None:
            w = torch.full_like(top16_cos, 1.0 / 16.0)
            w_full = valid_diff_ep.float() / valid_diff_ep.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        else:
            w = torch.softmax(top16_cos / tau, dim=1)
            lg = (cos_t / tau).masked_fill(~valid_diff_ep, -1e4)
            w_full = torch.softmax(lg, dim=1)
        z_t16 = (w[:, :, None] * z_op[top16_idx]).sum(dim=1)
        L_t16 = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_t16).cpu().numpy()
        z_f = w_full @ z_op
        L_f = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_f).cpu().numpy()
        w_ent = float(-(w * w.clamp_min(1e-8).log()).sum(dim=1).mean().item())
        temp_sweep.append({
            "temp": label,
            "top16_entropy": round(w_ent, 4),
            "top16_w_max": round(float(w.max(dim=1).values.mean().item()), 4),
            "top16_pred": weighted_mse_and_r2(L_t16, seg_valid_sum_np, var_dv_all),
            "full_pool_pred": weighted_mse_and_r2(L_f, seg_valid_sum_np, var_dv_all),
        })

    # Shrinkage-to-Mean Interpolation: (1-alpha) * z_top1 + alpha * z_dom_mean
    z_top1 = z_op[router["top1_idx"]]
    z_dom_mean = torch.empty_like(z_op)
    for d_idx in range(3):
        m = ds_ids == d_idx
        z_dom_mean[m] = z_op[m].mean(dim=0, keepdim=True)
    shrinkage_sweep = []
    for alpha in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
        z_mix = (1.0 - alpha) * z_top1 + alpha * z_dom_mean
        L_mix = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_mix).cpu().numpy()
        shrinkage_sweep.append({
            "alpha_mean": alpha,
            "pred": weighted_mse_and_r2(L_mix, seg_valid_sum_np, var_dv_all),
        })

    # Predictor Cross-Simulator Domain-Mean Shift Probe (strictly offline diagnostic!)
    # Compare raw z_j vs domain-mean-aligned z_j' = z_j - mu_{d(j)} + mu_{d(i)} on Cross-Simulator pairs!
    z_dom_means_t = torch.stack([z_op[ds_ids == d].mean(dim=0) for d in range(3)], dim=0)  # (3, 1536)
    xsim_probe: Dict[str, Any] = {}
    xsim_t = torch.from_numpy(cross_sim_mask).to(device)
    for r_name, s_mat in [
        ("e36_learned_router", S_np),
        ("raw_zop_cosine", S_z_raw),
        ("domain_centered_zop_cosine", S_z_dc),
        ("gt_action_similarity_offline", S_gt_act),
    ]:
        s_t = torch.from_numpy(s_mat).to(device).masked_fill(~xsim_t, -1e9)
        _, i16 = torch.topk(s_t, k=16, dim=1, largest=True, sorted=True)
        j1 = i16[:, 0]
        # Raw donor z_j
        z_raw_t1 = z_op[j1]
        z_raw_u16 = z_op[i16].mean(dim=1)
        # Domain-mean-aligned donor: z_j - mu_{d(j)} + mu_{d(i)}
        z_al_t1 = z_op[j1] - z_dom_means_t[ds_ids[j1]] + z_dom_means_t[ds_ids]
        z_al_u16 = (z_op[i16] - z_dom_means_t[ds_ids[i16]]).mean(dim=1) + z_dom_means_t[ds_ids]

        L_r1_raw = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_raw_t1).cpu().numpy()
        L_r1_al = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_al_t1).cpu().numpy()
        L_u16_raw = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_raw_u16).cpu().numpy()
        L_u16_al = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_al_u16).cpu().numpy()

        xsim_probe[r_name] = {
            "raw_top1": weighted_mse_and_r2(L_r1_raw, seg_valid_sum_np, var_dv_all),
            "domain_aligned_top1": weighted_mse_and_r2(L_r1_al, seg_valid_sum_np, var_dv_all),
            "raw_unif16": weighted_mse_and_r2(L_u16_raw, seg_valid_sum_np, var_dv_all),
            "domain_aligned_unif16": weighted_mse_and_r2(L_u16_al, seg_valid_sum_np, var_dv_all),
            "delta_r2_top1_from_domain_align": round(
                weighted_mse_and_r2(L_r1_al, seg_valid_sum_np, var_dv_all)["dv_r2"]
                - weighted_mse_and_r2(L_r1_raw, seg_valid_sum_np, var_dv_all)["dv_r2"],
                4,
            ),
            "delta_r2_unif16_from_domain_align": round(
                weighted_mse_and_r2(L_u16_al, seg_valid_sum_np, var_dv_all)["dv_r2"]
                - weighted_mse_and_r2(L_u16_raw, seg_valid_sum_np, var_dv_all)["dv_r2"],
                4,
            ),
        }

    # Also test Predictor sensitivity to random cross-simulator vs within-domain vs matched-behavior donors
    # Sample 250k valid pairs for OLS driver attribution of S_ij and U_single(i, j)
    print("[GPU1] Step 5/5: Running Behavior vs Scene vs Domain driver attribution ...", flush=True)
    rng_a = np.random.default_rng(seed + 777)
    vi, vj = np.where(valid_np)
    sub_e = rng_a.choice(len(vi), size=min(250_000, len(vi)), replace=False)
    ei, ej = vi[sub_e], vj[sub_e]

    feat_names = [
        "visual_v0_cos",
        "action_sim_neg_mse",
        "dir_cos_3d",
        "same_stage",
        "same_grip",
        "same_domain",
        "same_simulator",
        "zop_domcent_cos",
    ]
    X_attr = np.stack([
        S_v0_scene[ei, ej],
        -act_mse_mat[ei, ej],
        dir_cos_mat[ei, ej],
        (stage_u[ei] == stage_u[ej]).astype(np.float64),
        (grip_bin[ei] == grip_bin[ej]).astype(np.float64),
        (ds_np[ei] == ds_np[ej]).astype(np.float64),
        (sim_np[ei] == sim_np[ej]).astype(np.float64),
        S_z_dc[ei, ej],
    ], axis=1)

    # Row-centered targets (stripping query difficulty a_i so we attribute donor ranking!)
    S_rowc = S_np - np.where(valid_np, S_np, 0.0).sum(axis=1, keepdims=True) / np.maximum(valid_f.sum(axis=1, keepdims=True), 1.0)
    U_rowc = U_single_rand  # Already zero-mean per query!

    # Attribution with physical/scene/domain features ONLY (first 7, excluding z_op) and ALL 8
    attr_res = {
        "router_score_S_phys_scene_dom": _ols_r2_and_partials(S_rowc[ei, ej], X_attr[:, :7], feat_names[:7]),
        "utility_U_phys_scene_dom": _ols_r2_and_partials(U_rowc[ei, ej], X_attr[:, :7], feat_names[:7]),
        "router_score_S_with_zop": _ols_r2_and_partials(S_rowc[ei, ej], X_attr, feat_names),
        "utility_U_with_zop": _ols_r2_and_partials(U_rowc[ei, ej], X_attr, feat_names),
        "within_domain_only": {
            "router_score_S": _ols_r2_and_partials(
                S_rowc[ei[ds_np[ei] == ds_np[ej]], ej[ds_np[ei] == ds_np[ej]]],
                X_attr[ds_np[ei] == ds_np[ej]][:, :5],
                feat_names[:5],
            ),
            "utility_U": _ols_r2_and_partials(
                U_rowc[ei[ds_np[ei] == ds_np[ej]], ej[ds_np[ei] == ds_np[ej]]],
                X_attr[ds_np[ei] == ds_np[ej]][:, :5],
                feat_names[:5],
            ),
        },
        "cross_simulator_only": {
            "router_score_S": _ols_r2_and_partials(
                S_rowc[ei[sim_np[ei] != sim_np[ej]], ej[sim_np[ei] != sim_np[ej]]],
                X_attr[sim_np[ei] != sim_np[ej]][:, :5],
                feat_names[:5],
            ),
            "utility_U": _ols_r2_and_partials(
                U_rowc[ei[sim_np[ei] != sim_np[ej]], ej[sim_np[ei] != sim_np[ej]]],
                X_attr[sim_np[ei] != sim_np[ej]][:, :5],
                feat_names[:5],
            ),
        },
    }

    report: Dict[str, Any] = {
        "standalone_per_dataset_512": standalone_pools,
        "directed_3x3_domain_matrix": directed_3x3,
        "query_conditioned": query_conditioned,
        "bottleneck_attribution": {
            "embedding_geometry": geometry_audit,
            "alternative_frozen_routers": alt_routers_res,
            "temperature_sharpness_sweep": temp_sweep,
            "top1_to_mean_shrinkage_sweep": shrinkage_sweep,
            "cross_sim_domain_alignment_probe": xsim_probe,
            "driver_attribution_ols": attr_res,
        },
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }

    plot_arrays = {
        "col_spearman_single_all": col_align_single_all["_arrays"]["spearman"],
        "col_spearman_single_within": col_align_single_within["_arrays"]["spearman"],
        "col_spearman_single_cross": col_align_single_cross["_arrays"]["spearman"],
        "col_spearman_single_cross_sim": col_align_single_cross_sim["_arrays"]["spearman"],
        "donor_score_std": donor_score_std,
        "donor_u_rand_std": donor_u_rand_std,
        "donor_u_rand_pos_frac": donor_u_rand_pos_frac,
        "donor_u_mean_pos_frac": donor_u_mean_pos_frac,
        "donor_top16_count": donor_top16_count,
        "cq_router_sp": cq_router_sp,
        "cq_util_sp": cq_util_sp,
        "cq_act_mse": cq_act_mse,
        "ds_ids": ds_np,
    }
    return report, plot_arrays


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-per-ds", type=int, default=DEFAULT_N_PER_DS)
    p.add_argument("--seed", type=int, default=DEFAULT_SAMPLE_SEED)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_path = CACHE_DIR / f"pooled_{args.n_per_ds}x3_s{args.seed}.npz"
    assert cache_path.is_file(), f"Run extract_pool first! Missing {cache_path}"

    model, _ = load_frozen_e36(device)
    pool = load_cached_pool(cache_path, device)
    report, arrs = run_deep_diagnostics(model, pool, device, seed=42)

    atomic_write_json(report, METRICS_DIR / "gpu1_deep_diagnostics.json")
    arr_path = CACHE_DIR / "gpu1_plot_arrays.npz"
    tmp = arr_path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrs)
    tmp.replace(arr_path)

    qc = report["query_conditioned"]
    ba = report["bottleneck_attribution"]
    print("\n================ GPU 1 DEEP SUMMARY ================", flush=True)
    print(f"Fixed-Donor Col Alignment | All: rho={qc['fixed_donor_alignment']['single_all_queries']['spearman']['mean']:.4f}, tau={qc['fixed_donor_alignment']['single_all_queries']['kendall']['mean']:.4f} | Within: {qc['fixed_donor_alignment']['single_within_domain_queries']['spearman']['mean']:.4f} | Cross-Sim: {qc['fixed_donor_alignment']['single_cross_simulator_queries']['spearman']['mean']:.4f}", flush=True)
    print(f"Sign-Flip Rate (Donors)   | vs Rand: {qc['fixed_donor_variability']['u_rand_sign_flip_donor_pct']:.1f}% | vs Mean: {qc['fixed_donor_variability']['u_mean_sign_flip_donor_pct']:.1f}%", flush=True)
    print(f"Two-Way ANOVA (Within-Q)  | Score S: GlobalDonor={qc['two_way_anova']['router_score_S']['within_query_global_donor_var_pct']:.1f}%, Interaction={qc['two_way_anova']['router_score_S']['within_query_interaction_var_pct']:.1f}%", flush=True)
    print(f"                          | Util  U: GlobalDonor={qc['two_way_anova']['utility_single_U']['within_query_global_donor_var_pct']:.1f}%, Interaction={qc['two_way_anova']['utility_single_U']['within_query_interaction_var_pct']:.1f}%", flush=True)
    print(f"Pure Interaction Corr     | R_S vs R_U All: r={qc['two_way_anova']['interaction_alignment']['pure_interaction_R_S_vs_R_U_all']['pearson_r']:.4f} (rho={qc['two_way_anova']['interaction_alignment']['pure_interaction_R_S_vs_R_U_all']['spearman_rho']:.4f}) | Cross-Sim: r={qc['two_way_anova']['interaction_alignment']['pure_interaction_R_S_vs_R_U_cross_sim']['pearson_r']:.4f}", flush=True)
    print(f"Cross-Query Rank Sim      | All={qc['cross_query_diversity']['all_pairs_router_rank_spearman_mean']:.4f} | SimBeh={qc['cross_query_diversity']['similar_behavior_p10_router_rank_spearman']:.4f} | DiffBeh={qc['cross_query_diversity']['different_behavior_p90_router_rank_spearman']:.4f}", flush=True)
    print(f"Geometry (Pooled eRank)   | z_op_raw={ba['embedding_geometry']['z_op_raw']['pooled_erank']} | router_qn={ba['embedding_geometry']['router_qn']['pooled_erank']} | router_kn={ba['embedding_geometry']['router_kn']['pooled_erank']} | pred_z_enc={ba['embedding_geometry']['predictor_z_enc']['pooled_erank']}", flush=True)
    for m in ("pooled_all", "within_domain", "cross_simulator"):
        rs = ba["alternative_frozen_routers"][m]["routers"]
        print(
            f"Alt Routers [{m:15s}] | E36={rs['e36_learned_router']['top1']['dv_r2']:.4f} (rho={rs['e36_learned_router']['spearman_mean']:.3f}) | "
            f"RawZ={rs['raw_zop_cosine']['top1']['dv_r2']:.4f} | DomCentZ={rs['domain_centered_zop_cosine']['top1']['dv_r2']:.4f} | "
            f"V0={rs['visual_scene_v0_cosine']['top1']['dv_r2']:.4f} | GTAct={rs['gt_action_similarity_offline']['top1']['dv_r2']:.4f} | "
            f"Oracle={rs['utility_oracle']['top1']['dv_r2']:.4f}",
            flush=True,
        )
    print(f"[GPU1 DONE] Saved -> {METRICS_DIR / 'gpu1_deep_diagnostics.json'} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
