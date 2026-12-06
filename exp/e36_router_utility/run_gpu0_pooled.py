"""GPU 0 Worker: Full Pooled 1536x1536 Router–Donor Utility Alignment, Soft-16 Context Replacement,
Leave-One-Donor-Out (LODO) Ablation, Controls/Oracle Comparison, and B=256 Training-Scale Check.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import kendalltau, rankdata

from e5.train import atomic_write_json

from . import (
    CACHE_DIR,
    DATASETS,
    DEFAULT_N_PER_DS,
    DEFAULT_SAMPLE_SEED,
    E36_FINAL_CKPT,
    METRICS_DIR,
    ensure_dirs,
)
from .common import (
    compute_dv_variance,
    compute_lodo_ablation,
    compute_single_donor_loss_matrix,
    compute_soft16_context_replacement_loss_matrix,
    eval_per_query_loss_batched,
    extract_exact_router_outputs,
    file_sha256,
    gini_coeff,
    load_cached_pool,
    load_frozen_e36,
    rowwise_rank_metrics,
    strip_arrays,
    weighted_mse_and_r2,
)


def _within_top16_rank_stats(
    top16_weights: np.ndarray,  # (Q, K)
    top16_scores: np.ndarray,   # (Q, K)
    top16_util: np.ndarray,     # (Q, K)
) -> Dict[str, Any]:
    Q, K = top16_weights.shape
    sp = np.full(Q, np.nan, dtype=np.float64)
    kt = np.full(Q, np.nan, dtype=np.float64)
    for i in range(Q):
        s = top16_scores[i]
        u = top16_util[i]
        if np.std(s) < 1e-12 or np.std(u) < 1e-12:
            continue
        rs = rankdata(s)
        ru = rankdata(u)
        rs_c = rs - rs.mean()
        ru_c = ru - ru.mean()
        den = float(np.sqrt(np.sum(rs_c * rs_c) * np.sum(ru_c * ru_c)))
        if den > 1e-12:
            sp[i] = float(np.sum(rs_c * ru_c) / den)
        kv = kendalltau(s, u).statistic
        if np.isfinite(kv):
            kt[i] = float(kv)
    a_sp = sp[np.isfinite(sp)]
    a_kt = kt[np.isfinite(kt)]
    return {
        "spearman_mean": round(float(np.mean(a_sp)), 4),
        "spearman_median": round(float(np.median(a_sp)), 4),
        "spearman_std": round(float(np.std(a_sp)), 4),
        "spearman_pos_pct": round(100.0 * float(np.mean(a_sp > 0.0)), 2),
        "kendall_mean": round(float(np.mean(a_kt)), 4),
        "kendall_median": round(float(np.median(a_kt)), 4),
        "kendall_std": round(float(np.std(a_kt)), 4),
        "_arrays": {"spearman": sp, "kendall": kt},
    }


def _negative_utility_audit(
    top16_idx: np.ndarray,       # (Q, K)
    top16_w: np.ndarray,         # (Q, K)
    U_lodo: np.ndarray,          # (Q, K)
    U_single_rand: np.ndarray,   # (Q, M)
    U_single_mean: np.ndarray,   # (Q, M)
    U_ctx_renorm: np.ndarray,    # (Q, M)
    U_ctx_rand: np.ndarray,      # (Q, M)
    ds_ids: np.ndarray,          # (Q,)
    query_mask: np.ndarray | None = None,
    donor_rel_filter: str = "all",  # "all", "within_domain", "same_sim_cross_ds", "cross_simulator"
) -> Dict[str, Any]:
    Q, K = top16_idx.shape
    rows = np.arange(Q)[:, None]
    u_sr_t16 = U_single_rand[rows, top16_idx]
    u_sm_t16 = U_single_mean[rows, top16_idx]
    u_cr_t16 = U_ctx_renorm[rows, top16_idx]
    u_cx_t16 = U_ctx_rand[rows, top16_idx]

    q_ds = ds_ids[:, None]
    d_ds = ds_ids[top16_idx]
    q_sim = (q_ds == 2).astype(np.int64)  # 0=LIBERO (Chain/Combo), 1=RLBench
    d_sim = (d_ds == 2).astype(np.int64)

    mask = np.ones((Q, K), dtype=bool)
    if query_mask is not None:
        mask &= query_mask[:, None]
    if donor_rel_filter == "within_domain":
        mask &= (q_ds == d_ds)
    elif donor_rel_filter == "cross_domain":
        mask &= (q_ds != d_ds)
    elif donor_rel_filter == "same_sim_cross_ds":
        mask &= (q_ds != d_ds) & (q_sim == d_sim)
    elif donor_rel_filter == "cross_simulator":
        mask &= (q_sim != d_sim)

    def _slice_stats(slot_mask: np.ndarray) -> Dict[str, Any]:
        m = mask & slot_mask
        n = int(m.sum())
        if n == 0:
            return {"n_pairs": 0}
        w = top16_w[m]
        w_sum = max(float(w.sum()), 1e-12)
        return {
            "n_pairs": n,
            "weight_share_pct": round(100.0 * float(w.sum()) / max(float(top16_w[mask].sum()) if mask.any() else 1.0, 1e-12), 2),
            "neg_lodo_pct": round(100.0 * float((U_lodo[m] < 0.0).mean()), 2),
            "neg_lodo_weight_mass_pct": round(100.0 * float(w[U_lodo[m] < 0.0].sum() / w_sum), 2),
            "mean_lodo": round(float(U_lodo[m].mean()), 6),
            "neg_ctx_renorm_pct": round(100.0 * float((u_cr_t16[m] < 0.0).mean()), 2),
            "neg_ctx_rand_pct": round(100.0 * float((u_cx_t16[m] < 0.0).mean()), 2),
            "neg_single_mean_pct": round(100.0 * float((u_sm_t16[m] < 0.0).mean()), 2),
            "neg_single_mean_weight_mass_pct": round(100.0 * float(w[u_sm_t16[m] < 0.0].sum() / w_sum), 2),
            "neg_single_rand_pct": round(100.0 * float((u_sr_t16[m] < 0.0).mean()), 2),
            "neg_single_rand_weight_mass_pct": round(100.0 * float(w[u_sr_t16[m] < 0.0].sum() / w_sum), 2),
            "mean_u_single_mean": round(float(u_sm_t16[m].mean()), 6),
            "mean_u_single_rand": round(float(u_sr_t16[m].mean()), 6),
        }

    top1_slot = np.zeros((Q, K), dtype=bool)
    top1_slot[:, 0] = True
    top5_slot = np.zeros((Q, K), dtype=bool)
    top5_slot[:, : min(5, K)] = True
    all_slot = np.ones((Q, K), dtype=bool)

    # Top-quartile weight slots per query (w_r >= Q75 of that query's Top-16 weights)
    w_q75 = np.percentile(top16_w, 75, axis=1, keepdims=True)
    hi_w_slot = top16_w >= w_q75

    return {
        "top1": _slice_stats(top1_slot),
        "top5": _slice_stats(top5_slot),
        "top16_all": _slice_stats(all_slot),
        "high_weight_q75": _slice_stats(hi_w_slot),
    }


@torch.inference_mode()
def run_pooled_diagnostics(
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
    N = z_op.shape[0]

    seg_valid_sum_np = seg_valid.sum(dim=1).cpu().numpy()
    ds_np = ds_ids.cpu().numpy()
    ep_np = ep_ids.cpu().numpy()
    _, var_dv_all = compute_dv_variance(dv_tgt, seg_valid)
    var_dv_by_ds: Dict[str, float] = {}
    for d_idx, d_name in enumerate(DATASETS):
        m = ds_ids == d_idx
        _, v_d = compute_dv_variance(dv_tgt[m], seg_valid[m])
        var_dv_by_ds[d_name] = v_d

    valid_diff_ep = ep_ids[:, None] != ep_ids[None, :]
    valid_np = valid_diff_ep.cpu().numpy()

    print(f"[GPU0] Step 1/6: Extracting exact Router outputs on N={N} pooled clips ...", flush=True)
    router = extract_exact_router_outputs(rm, z_op, valid_diff_ep, verify_against_module=True)
    W_top16 = router["W_top16"]
    top16_idx = router["top16_idx"]
    top16_w = router["top16_weights"]
    top1_idx = router["top1_idx"]
    z_soft16 = router["z_tilde_soft16"]

    print(f"[GPU0] Step 2/6: Computing exact {N}x{N} Single-Donor Loss Matrix ...", flush=True)
    t1 = time.monotonic()
    L_single_t = compute_single_donor_loss_matrix(rm, v0, dv_tgt, seg_valid, z_op, q_chunk=32, verify=True)
    print(f"  -> Single-Donor {N}x{N} done in {time.monotonic()-t1:.1f}s", flush=True)

    print(f"[GPU0] Step 3/6: Computing exact {N}x{N} Soft-16 Context Replacement Loss Matrix ...", flush=True)
    t2 = time.monotonic()
    L_ctx_t, L_renorm_base_t, L_mean_slot_base_t = compute_soft16_context_replacement_loss_matrix(
        rm, v0, dv_tgt, seg_valid, z_op, z_soft16, top1_idx, top16_w[:, 0], q_chunk=16, m_chunk=256, verify=True
    )
    print(f"  -> Soft-16 Context Replacement {N}x{N} done in {time.monotonic()-t2:.1f}s", flush=True)

    print(f"[GPU0] Step 4/6: Computing exact Leave-One-Donor-Out (LODO) Ablation (16 slots x {N}) ...", flush=True)
    lodo = compute_lodo_ablation(rm, v0, dv_tgt, seg_valid, z_op, z_soft16, top16_idx, top16_w)

    # Also verify rank-sweep context replacement on slots r in {0, 3, 7, 15} for Top-16 & random/mean baselines
    print("[GPU0] Computing rank-sweep context replacement (slots r=1,4,8,16) ...", flush=True)
    rank_sweep: Dict[str, Any] = {}
    g_rng = torch.Generator(device=device)
    g_rng.manual_seed(seed + 901)
    probs_valid = valid_diff_ep.float() / valid_diff_ep.float().sum(dim=1, keepdim=True).clamp_min(1.0)
    z_mean_global = z_op.mean(dim=0, keepdim=True).expand_as(z_op)
    for slot_r in (0, 3, 7, 15):
        w_r = top16_w[:, slot_r]
        idx_r = top16_idx[:, slot_r]
        c_rest = z_soft16 - w_r[:, None] * z_op[idx_r]
        z_renorm = c_rest / (1.0 - w_r[:, None]).clamp_min(1e-6)
        L_ren = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_renorm)
        L_mean_s = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, w_r[:, None] * z_mean_global + c_rest)
        # 5-draw random donor in slot r
        L_rnd_draws = []
        for _ in range(5):
            r_j = torch.multinomial(probs_valid, num_samples=1, generator=g_rng).squeeze(-1)
            L_rnd_draws.append(eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, w_r[:, None] * z_op[r_j] + c_rest))
        L_rnd_s = torch.stack(L_rnd_draws, dim=0).mean(dim=0)
        u_vs_ren = (L_ren - lodo["L_soft16"]).cpu().numpy()
        u_vs_rnd = (L_rnd_s - lodo["L_soft16"]).cpu().numpy()
        u_vs_mean = (L_mean_s - lodo["L_soft16"]).cpu().numpy()
        rank_sweep[f"rank_{slot_r + 1}"] = {
            "mean_weight": round(float(w_r.mean().item()), 5),
            "mean_u_vs_renorm": round(float(u_vs_ren.mean()), 6),
            "neg_u_vs_renorm_pct": round(100.0 * float((u_vs_ren < 0.0).mean()), 2),
            "mean_u_vs_random_slot": round(float(u_vs_rnd.mean()), 6),
            "neg_u_vs_random_slot_pct": round(100.0 * float((u_vs_rnd < 0.0).mean()), 2),
            "mean_u_vs_mean_slot": round(float(u_vs_mean.mean()), 6),
            "neg_u_vs_mean_slot_pct": round(100.0 * float((u_vs_mean < 0.0).mean()), 2),
        }

    # Reference baselines
    z_zero = torch.zeros_like(z_op)
    z_dom_mean = torch.empty_like(z_op)
    for d_idx in range(3):
        m = ds_ids == d_idx
        z_dom_mean[m] = z_op[m].mean(dim=0, keepdim=True)

    L_self = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_op)
    L_zero = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_zero)
    L_mean_glob = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_mean_global)
    L_mean_dom = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_dom_mean)

    # Convert matrices to numpy for exact alignment & utility computations
    S_np = router["pre_softmax_score"].cpu().numpy().astype(np.float32)
    cos_np = router["cos_sim"].cpu().numpy().astype(np.float32)
    W16_np = W_top16.cpu().numpy().astype(np.float32)
    top16_idx_np = top16_idx.cpu().numpy().astype(np.int64)
    top16_w_np = top16_w.cpu().numpy().astype(np.float32)
    top1_idx_np = top1_idx.cpu().numpy().astype(np.int64)

    L_single_np = L_single_t.cpu().numpy().astype(np.float32)
    L_ctx_np = L_ctx_t.cpu().numpy().astype(np.float32)
    L_renorm_np = L_renorm_base_t.cpu().numpy().astype(np.float32)
    L_mean_slot_np = L_mean_slot_base_t.cpu().numpy().astype(np.float32)
    L_soft16_np = lodo["L_soft16"].cpu().numpy().astype(np.float32)
    U_lodo_np = lodo["U_lodo"].cpu().numpy().astype(np.float32)
    U_lodo_pw_np = lodo["U_lodo_per_w"].cpu().numpy().astype(np.float32)
    L_lodo_pruned_np = lodo["L_lodo_pruned"].cpu().numpy().astype(np.float32)
    L_self_np = L_self.cpu().numpy().astype(np.float32)
    L_zero_np = L_zero.cpu().numpy().astype(np.float32)
    L_mean_glob_np = L_mean_glob.cpu().numpy().astype(np.float32)
    L_mean_dom_np = L_mean_dom.cpu().numpy().astype(np.float32)

    # Exact expected random baselines (zero Monte-Carlo variance!)
    valid_f_np = valid_np.astype(np.float64)
    n_valid_row = np.maximum(valid_f_np.sum(axis=1), 1.0)
    L_rand_single_exact = (np.where(valid_np, L_single_np, 0.0).sum(axis=1) / n_valid_row).astype(np.float32)
    L_rand_ctx_exact = (np.where(valid_np, L_ctx_np, 0.0).sum(axis=1) / n_valid_row).astype(np.float32)

    # Utility matrices: U(i, j) = L(i | baseline) - L(i | j)
    U_single_rand = L_rand_single_exact[:, None] - L_single_np
    U_single_mean = L_mean_glob_np[:, None] - L_single_np
    U_single_zero = L_zero_np[:, None] - L_single_np
    U_ctx_renorm = L_renorm_np[:, None] - L_ctx_np
    U_ctx_rand = L_rand_ctx_exact[:, None] - L_ctx_np
    U_ctx_mean = L_mean_slot_np[:, None] - L_ctx_np

    # Save matrices cache for GPU 1 and plotting scripts!
    mat_cache_path = CACHE_DIR / "pooled_1536_matrices.npz"
    tmp_m = mat_cache_path.with_suffix(".tmp.npz")
    np.savez(
        tmp_m,
        pre_softmax_score=S_np,
        cos_sim=cos_np,
        W_top16=W16_np,
        top16_idx=top16_idx_np,
        top16_weights=top16_w_np,
        L_single=L_single_np,
        L_ctx=L_ctx_np,
        L_renorm_base=L_renorm_np,
        L_mean_slot_base=L_mean_slot_np,
        L_soft16=L_soft16_np,
        U_lodo=U_lodo_np,
        U_lodo_per_w=U_lodo_pw_np,
        L_lodo_pruned=L_lodo_pruned_np,
        L_self=L_self_np,
        L_null_zero=L_zero_np,
        L_null_mean_global=L_mean_glob_np,
        L_null_mean_domain=L_mean_dom_np,
        L_rand_single_exact=L_rand_single_exact,
        L_rand_ctx_exact=L_rand_ctx_exact,
        valid_mask=valid_np,
        ds_ids=ds_np,
        ep_ids=ep_np,
    )
    tmp_m.replace(mat_cache_path)
    print(f"[GPU0] Cached pooled matrices -> {mat_cache_path}", flush=True)

    # ------------------------------------------------------------------
    # Step 5/6: Predictive Gains Comparison (Router vs Controls vs Oracle)
    # ------------------------------------------------------------------
    print("[GPU0] Step 5/6: Evaluating Router vs Random / Shuffled / Global / Oracle controls ...", flush=True)
    # Random Soft-16 (20 draws)
    L_rand_soft16_draws = []
    for _ in range(20):
        r16 = torch.multinomial(probs_valid, num_samples=16, replacement=False, generator=g_rng)
        z_r16 = z_op[r16].mean(dim=1)
        L_rand_soft16_draws.append(eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_r16))
    L_rand_soft16_np = torch.stack(L_rand_soft16_draws, dim=0).mean(dim=0).cpu().numpy()

    # Router Top-1, Router Top-5 Soft, Router Soft-16, Router Uniform-16, Router Shuffled-Weights-16
    L_router_top1_np = L_single_np[np.arange(N), top1_idx_np]

    w5 = top16_w[:, :5]
    w5 = w5 / w5.sum(dim=1, keepdim=True).clamp_min(1e-6)
    z_router_top5 = (w5[:, :, None] * z_op[top16_idx[:, :5]]).sum(dim=1)
    L_router_top5_np = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_router_top5).cpu().numpy()

    z_router_unif16 = z_op[top16_idx].mean(dim=1)
    L_router_unif16_np = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_router_unif16).cpu().numpy()

    # Shuffled weights within exact same Top-16 donors (10 draws)
    L_shuf_w16_draws = []
    for _ in range(10):
        perm_k = torch.argsort(torch.rand((N, 16), device=device, generator=g_rng), dim=1)
        w_shuf = torch.gather(top16_w, 1, perm_k)
        z_sw = (w_shuf[:, :, None] * z_op[top16_idx]).sum(dim=1)
        L_shuf_w16_draws.append(eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_sw))
    L_router_shuf_w16_np = torch.stack(L_shuf_w16_draws, dim=0).mean(dim=0).cpu().numpy()

    # Query-Shuffled Router (10 draws: assign another query's Router z_soft16 / z_top1, excluding same ep!)
    L_qshuf_top1_draws, L_qshuf_soft16_draws = [], []
    for _ in range(10):
        # Sample donor index from empirical marginal of Router Top-1 / Soft-16, strictly diff ep
        perm_q = torch.multinomial(probs_valid, num_samples=1, generator=g_rng).squeeze(-1)
        L_qshuf_top1_draws.append(eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_op[top1_idx[perm_q]]))
        L_qshuf_soft16_draws.append(eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_soft16[perm_q]))
    L_qshuf_top1_np = torch.stack(L_qshuf_top1_draws, dim=0).mean(dim=0).cpu().numpy()
    L_qshuf_soft16_np = torch.stack(L_qshuf_soft16_draws, dim=0).mean(dim=0).cpu().numpy()

    # Global-Best Donor baselines (FIXED global donor ranking ignoring Query i, strictly diff ep!)
    # 1) Global highest average Router score across all queries
    col_mean_score = np.where(valid_np, S_np, 0.0).sum(axis=0) / np.maximum(valid_f_np.sum(axis=0), 1.0)
    # 2) Global highest average Utility (lowest average single-donor MSE) across all queries
    col_mean_util = np.where(valid_np, U_single_rand, 0.0).sum(axis=0) / np.maximum(valid_f_np.sum(axis=0), 1.0)

    def _eval_fixed_global_ranking(col_rank_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rank_t = torch.from_numpy(col_rank_vec.astype(np.float32)).to(device)
        score_mat_g = rank_t[None, :].expand(N, N).masked_fill(~valid_diff_ep, -1e9)
        idx16 = torch.topk(score_mat_g, k=16, dim=1).indices
        L_t1 = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_op[idx16[:, 0]]).cpu().numpy()
        L_s16 = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_op[idx16].mean(dim=1)).cpu().numpy()
        return L_t1, L_s16

    L_glob_score_t1, L_glob_score_s16 = _eval_fixed_global_ranking(col_mean_score)
    L_glob_util_t1, L_glob_util_s16 = _eval_fixed_global_ranking(col_mean_util)

    # Oracle Utility Top-1, Top-5, Soft-16 (uniform & utility-softmax)
    L_masked_valid = torch.from_numpy(L_single_np).to(device).masked_fill(~valid_diff_ep, 1e9)
    oracle_vals, oracle_idx16 = torch.topk(L_masked_valid, k=16, dim=1, largest=False, sorted=True)
    L_oracle_top1_np = oracle_vals[:, 0].cpu().numpy()
    z_oracle_top5 = z_op[oracle_idx16[:, :5]].mean(dim=1)
    L_oracle_top5_np = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_oracle_top5).cpu().numpy()
    z_oracle_s16_unif = z_op[oracle_idx16].mean(dim=1)
    L_oracle_s16_unif_np = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_oracle_s16_unif).cpu().numpy()

    # Oracle Soft-16 weighted by Router softmax weights over those oracle-16 donors (using exact router temp)
    oracle_scores = torch.gather(router["pre_softmax_score"], 1, oracle_idx16)
    w_ora_rtemp = torch.softmax(oracle_scores, dim=1)
    z_oracle_s16_rtemp = (w_ora_rtemp[:, :, None] * z_op[oracle_idx16]).sum(dim=1)
    L_oracle_s16_rtemp_np = eval_per_query_loss_batched(rm, v0, dv_tgt, seg_valid, z_oracle_s16_rtemp).cpu().numpy()

    # Oracle Soft-16 Context Replacement Best (best single replacement for slot 1)
    L_ctx_masked = np.where(valid_np, L_ctx_np, 1e9)
    L_oracle_ctx_rep1_np = L_ctx_masked.min(axis=1).astype(np.float32)

    # Worst-case single donor (diagnostic span)
    L_worst_top1_np = np.where(valid_np, L_single_np, -1e9).max(axis=1).astype(np.float32)

    method_losses: Dict[str, np.ndarray] = {
        "null_zero": L_zero_np,
        "random_single_exact": L_rand_single_exact,
        "query_shuffled_router_top1": L_qshuf_top1_np,
        "random_soft16": L_rand_soft16_np,
        "query_shuffled_router_soft16": L_qshuf_soft16_np,
        "null_mean_global": L_mean_glob_np,
        "null_mean_per_domain": L_mean_dom_np,
        "global_best_score_top1": L_glob_score_t1,
        "global_best_score_soft16": L_glob_score_s16,
        "global_best_util_top1": L_glob_util_t1,
        "global_best_util_soft16": L_glob_util_s16,
        "router_top1": L_router_top1_np,
        "router_top5_soft": L_router_top5_np,
        "router_soft16": L_soft16_np,
        "router_uniform16": L_router_unif16_np,
        "router_shuffled_weights16": L_router_shuf_w16_np,
        "router_lodo_pruned_soft16": L_lodo_pruned_np,
        "oracle_ctx_rep1_best": L_oracle_ctx_rep1_np,
        "oracle_single_top1": L_oracle_top1_np,
        "oracle_single_top5_unif": L_oracle_top5_np,
        "oracle_single_soft16_unif": L_oracle_s16_unif_np,
        "oracle_single_soft16_rtemp": L_oracle_s16_rtemp_np,
        "self_reference": L_self_np,
        "worst_single_donor": L_worst_top1_np,
    }

    def _pack_pred_table(mask: np.ndarray | None, var_dv: float) -> Dict[str, Any]:
        tbl = {k: weighted_mse_and_r2(v, seg_valid_sum_np, var_dv, mask) for k, v in method_losses.items()}
        r_s = tbl["random_single_exact"]["dv_mse"]
        r_16 = tbl["random_soft16"]["dv_mse"]
        m_g = tbl["null_mean_global"]["dv_mse"]
        rt1 = tbl["router_top1"]["dv_mse"]
        rs16 = tbl["router_soft16"]["dv_mse"]
        ot1 = tbl["oracle_single_top1"]["dv_mse"]
        os16 = tbl["oracle_single_soft16_unif"]["dv_mse"]
        gu16 = tbl["global_best_util_soft16"]["dv_mse"]
        eff = {
            "top1_err_red_vs_random_pct": round(100.0 * (r_s - rt1) / max(r_s, 1e-12), 2),
            "soft16_err_red_vs_random16_pct": round(100.0 * (r_16 - rs16) / max(r_16, 1e-12), 2),
            "soft16_err_red_vs_null_mean_pct": round(100.0 * (m_g - rs16) / max(m_g, 1e-12), 2),
            "soft16_err_red_vs_global_best_util16_pct": round(100.0 * (gu16 - rs16) / max(gu16, 1e-12), 2),
            "oracle_top1_err_red_vs_random_pct": round(100.0 * (r_s - ot1) / max(r_s, 1e-12), 2),
            "oracle_soft16_err_red_vs_random16_pct": round(100.0 * (r_16 - os16) / max(r_16, 1e-12), 2),
            "router_top1_capture_ratio_vs_oracle_pct": round(100.0 * (r_s - rt1) / max(r_s - ot1, 1e-12), 2),
            "router_soft16_capture_ratio_vs_oracle_pct": round(100.0 * (r_16 - rs16) / max(r_16 - os16, 1e-12), 2),
            "gap_router_top1_to_oracle_top1_mse": round(rt1 - ot1, 6),
            "gap_router_soft16_to_oracle_soft16_mse": round(rs16 - os16, 6),
            "gap_router_soft16_to_self_mse": round(rs16 - tbl["self_reference"]["dv_mse"], 6),
            "lodo_pruning_gain_mse": round(rs16 - tbl["router_lodo_pruned_soft16"]["dv_mse"], 6),
            "soft16_vs_uniform16_gain_mse": round(tbl["router_uniform16"]["dv_mse"] - rs16, 6),
        }
        return {"methods": tbl, "summary": eff}

    predictive_gains: Dict[str, Any] = {
        "pooled_all": _pack_pred_table(None, var_dv_all),
        "by_query_dataset": {
            d_name: _pack_pred_table(ds_np == d_idx, var_dv_by_ds[d_name])
            for d_idx, d_name in enumerate(DATASETS)
        },
    }

    # ------------------------------------------------------------------
    # Step 6/6: Core Alignment Metrics (Full Pool, Domain Splits, Within Top-16)
    # ------------------------------------------------------------------
    print("[GPU0] Step 6/6: Computing per-query Spearman/Kendall & Top-K Overlap metrics ...", flush=True)
    same_ds_mask = valid_np & (ds_np[:, None] == ds_np[None, :])
    cross_ds_mask = valid_np & (ds_np[:, None] != ds_np[None, :])
    sim_np = (ds_np == 2).astype(np.int64)
    same_sim_xds_mask = cross_ds_mask & (sim_np[:, None] == sim_np[None, :])  # Chain <-> Combo
    cross_sim_mask = valid_np & (sim_np[:, None] != sim_np[None, :])         # LIBERO <-> RLBench

    # Single-donor utility alignment (invariant to query baseline!)
    align_single_all = rowwise_rank_metrics(S_np, U_single_rand, valid_np, compute_kendall=True)
    align_single_within = rowwise_rank_metrics(S_np, U_single_rand, same_ds_mask, compute_kendall=True)
    align_single_cross = rowwise_rank_metrics(S_np, U_single_rand, cross_ds_mask, compute_kendall=True)
    align_single_cross_sim = rowwise_rank_metrics(S_np, U_single_rand, cross_sim_mask, compute_kendall=True)
    # Chain <-> Combo only has valid entries for LIBERO queries (ds 0 or 1)
    libero_q = ds_np < 2
    align_single_samesim_xds = rowwise_rank_metrics(
        S_np[libero_q], U_single_rand[libero_q], same_sim_xds_mask[libero_q], compute_kendall=True
    )

    # Soft-16 Context Replacement utility alignment!
    align_ctx_all = rowwise_rank_metrics(S_np, U_ctx_renorm, valid_np, compute_kendall=True)
    align_ctx_within = rowwise_rank_metrics(S_np, U_ctx_renorm, same_ds_mask, compute_kendall=True)
    align_ctx_cross = rowwise_rank_metrics(S_np, U_ctx_renorm, cross_ds_mask, compute_kendall=True)
    align_ctx_cross_sim = rowwise_rank_metrics(S_np, U_ctx_renorm, cross_sim_mask, compute_kendall=True)
    align_ctx_samesim_xds = rowwise_rank_metrics(
        S_np[libero_q], U_ctx_renorm[libero_q], same_sim_xds_mask[libero_q], compute_kendall=True
    )

    # Agreement between U_single and U_ctx_renorm per query
    align_single_vs_ctx = rowwise_rank_metrics(U_single_rand, U_ctx_renorm, valid_np, compute_kendall=False)

    # Per-query-dataset breakdown of pooled alignment (both all donors, within-domain, cross-domain)
    align_by_ds: Dict[str, Any] = {}
    for d_idx, d_name in enumerate(DATASETS):
        qm = ds_np == d_idx
        align_by_ds[d_name] = {
            "single_all_donors": rowwise_rank_metrics(S_np[qm], U_single_rand[qm], valid_np[qm], compute_kendall=True),
            "single_within_domain": rowwise_rank_metrics(S_np[qm], U_single_rand[qm], same_ds_mask[qm], compute_kendall=True),
            "single_cross_domain": rowwise_rank_metrics(S_np[qm], U_single_rand[qm], cross_ds_mask[qm], compute_kendall=True),
            "single_cross_simulator": rowwise_rank_metrics(S_np[qm], U_single_rand[qm], cross_sim_mask[qm], compute_kendall=True),
            "ctx_all_donors": rowwise_rank_metrics(S_np[qm], U_ctx_renorm[qm], valid_np[qm], compute_kendall=True),
            "ctx_within_domain": rowwise_rank_metrics(S_np[qm], U_ctx_renorm[qm], same_ds_mask[qm], compute_kendall=True),
            "ctx_cross_domain": rowwise_rank_metrics(S_np[qm], U_ctx_renorm[qm], cross_ds_mask[qm], compute_kendall=True),
        }

    # Within-Top-16 ranking alignment (does Router rank correctly INSIDE its chosen Top-16?)
    rows_idx = np.arange(N)[:, None]
    top16_scores_np = S_np[rows_idx, top16_idx_np]
    top16_u_single_np = U_single_rand[rows_idx, top16_idx_np]
    top16_u_ctx_np = U_ctx_renorm[rows_idx, top16_idx_np]
    within_top16 = {
        "score_vs_u_single": _within_top16_rank_stats(top16_w_np, top16_scores_np, top16_u_single_np),
        "score_vs_u_ctx": _within_top16_rank_stats(top16_w_np, top16_scores_np, top16_u_ctx_np),
        "score_vs_u_lodo": _within_top16_rank_stats(top16_w_np, top16_scores_np, U_lodo_np),
        "score_vs_u_lodo_per_w": _within_top16_rank_stats(top16_w_np, top16_scores_np, U_lodo_pw_np),
    }

    # Negative utility audit (overall, per query domain, per donor relation)
    neg_audit = {
        "pooled_all": _negative_utility_audit(
            top16_idx_np, top16_w_np, U_lodo_np, U_single_rand, U_single_mean, U_ctx_renorm, U_ctx_rand, ds_np
        ),
        "by_donor_relation": {
            rel: _negative_utility_audit(
                top16_idx_np, top16_w_np, U_lodo_np, U_single_rand, U_single_mean, U_ctx_renorm, U_ctx_rand, ds_np,
                donor_rel_filter=rel,
            )
            for rel in ("within_domain", "cross_domain", "same_sim_cross_ds", "cross_simulator")
        },
        "by_query_dataset": {
            d_name: _negative_utility_audit(
                top16_idx_np, top16_w_np, U_lodo_np, U_single_rand, U_single_mean, U_ctx_renorm, U_ctx_rand, ds_np,
                query_mask=(ds_np == d_idx),
            )
            for d_idx, d_name in enumerate(DATASETS)
        },
    }

    # Router summary & 3x3 routing matrix
    col_w = W16_np.mean(axis=0)
    p_col = col_w / max(float(col_w.sum()), 1e-12)
    eff_donors = float(np.exp(-np.sum(p_col * np.log(np.clip(p_col, 1e-12, 1.0)))))
    w_ent = float(-(W16_np * np.log(np.clip(W16_np, 1e-8, 1.0))).sum(axis=-1).mean())
    routing_mat_3x3 = np.zeros((3, 3), dtype=np.float64)
    top1_mat_3x3 = np.zeros((3, 3), dtype=np.float64)
    for qd in range(3):
        qm = ds_np == qd
        for dd in range(3):
            dm = ds_np == dd
            routing_mat_3x3[qd, dd] = float(W16_np[qm][:, dm].sum(axis=-1).mean())
            top1_mat_3x3[qd, dd] = float((ds_np[top1_idx_np[qm]] == dd).mean())

    # LODO summary by rank 1..16
    lodo_by_rank = []
    for r in range(16):
        lodo_by_rank.append({
            "rank": r + 1,
            "mean_weight": round(float(top16_w_np[:, r].mean()), 5),
            "mean_u_lodo": round(float(U_lodo_np[:, r].mean()), 6),
            "mean_u_lodo_per_w": round(float(U_lodo_pw_np[:, r].mean()), 6),
            "neg_u_lodo_pct": round(100.0 * float((U_lodo_np[:, r] < 0.0).mean()), 2),
            "mean_u_single_mean": round(float(U_single_mean[np.arange(N), top16_idx_np[:, r]].mean()), 6),
            "neg_u_single_mean_pct": round(100.0 * float((U_single_mean[np.arange(N), top16_idx_np[:, r]] < 0.0).mean()), 2),
            "mean_u_single_rand": round(float(U_single_rand[np.arange(N), top16_idx_np[:, r]].mean()), 6),
            "neg_u_single_rand_pct": round(100.0 * float((U_single_rand[np.arange(N), top16_idx_np[:, r]] < 0.0).mean()), 2),
        })

    # ------------------------------------------------------------------
    # Training-Batch-Scale Verification (6 balanced B=256 folds: 86/86/84)
    # ------------------------------------------------------------------
    print("[GPU0] Running training-batch-scale verification (6 balanced B=256 folds) ...", flush=True)
    fold_rng = np.random.default_rng(seed + 256)
    ds_perms = [fold_rng.permutation(np.where(ds_np == d)[0]) for d in range(3)]
    b_splits = (86, 86, 84)
    b256_sp_single, b256_sp_ctx, b256_kt_single = [], [], []
    b256_r1_mse, b256_s16_mse, b256_rnd_mse, b256_ora1_mse, b256_ora16_mse = [], [], [], [], []
    b256_neg_lodo, b256_neg_smean, b256_ov5, b256_ov16, b256_w_ent, b256_xds_w = [], [], [], [], [], []

    for f_idx in range(5):  # 5 disjoint balanced batches of 256 (uses 430/430/420 clips)
        sub_idx = np.concatenate([
            ds_perms[0][f_idx * b_splits[0] : (f_idx + 1) * b_splits[0]],
            ds_perms[1][f_idx * b_splits[1] : (f_idx + 1) * b_splits[1]],
            ds_perms[2][f_idx * b_splits[2] : (f_idx + 1) * b_splits[2]],
        ])
        sub_t = torch.from_numpy(sub_idx).to(device)
        z_s = z_op[sub_t]
        v0_s = v0[sub_t]
        dv_s = dv_tgt[sub_t]
        sv_s = seg_valid[sub_t]
        ep_s = ep_ids[sub_t]
        ds_s = ds_np[sub_idx]
        vm_s = ep_s[:, None] != ep_s[None, :]
        vm_s_np = vm_s.cpu().numpy()

        rt_s = extract_exact_router_outputs(rm, z_s, vm_s, verify_against_module=(f_idx == 0))
        L_s_sub = L_single_np[np.ix_(sub_idx, sub_idx)]
        L_rnd_s = np.where(vm_s_np, L_s_sub, 0.0).sum(axis=1) / np.maximum(vm_s_np.sum(axis=1), 1.0)
        U_s_sub = L_rnd_s[:, None] - L_s_sub
        S_s_sub = rt_s["pre_softmax_score"].cpu().numpy()

        L_ctx_s, L_ren_s, _ = compute_soft16_context_replacement_loss_matrix(
            rm, v0_s, dv_s, sv_s, z_s, rt_s["z_tilde_soft16"], rt_s["top1_idx"], rt_s["top16_weights"][:, 0],
            q_chunk=32, m_chunk=256, verify=(f_idx == 0),
        )
        U_ctx_s = (L_ren_s[:, None] - L_ctx_s).cpu().numpy()
        lodo_s = compute_lodo_ablation(rm, v0_s, dv_s, sv_s, z_s, rt_s["z_tilde_soft16"], rt_s["top16_idx"], rt_s["top16_weights"])

        rm_sing = rowwise_rank_metrics(S_s_sub, U_s_sub, vm_s_np, compute_kendall=True)
        rm_ctx = rowwise_rank_metrics(S_s_sub, U_ctx_s, vm_s_np, compute_kendall=False)
        b256_sp_single.append(rm_sing["spearman"]["mean"])
        b256_kt_single.append(rm_sing["kendall"]["mean"])
        b256_sp_ctx.append(rm_ctx["spearman"]["mean"])
        b256_ov5.append(rm_sing["top5_overlap_pct"])
        b256_ov16.append(rm_sing["top16_overlap_pct"])

        t1_s = rt_s["top1_idx"].cpu().numpy()
        b256_r1_mse.append(float(L_s_sub[np.arange(256), t1_s].mean()))
        b256_s16_mse.append(float(lodo_s["L_soft16"].mean().item()))
        b256_rnd_mse.append(float(L_rnd_s.mean()))
        L_ms = torch.from_numpy(L_s_sub).to(device).masked_fill(~vm_s, 1e9)
        o_vals, o_i16 = torch.topk(L_ms, k=16, dim=1, largest=False)
        b256_ora1_mse.append(float(o_vals[:, 0].mean().item()))
        b256_ora16_mse.append(float(eval_per_query_loss_batched(rm, v0_s, dv_s, sv_s, z_s[o_i16].mean(dim=1)).mean().item()))

        b256_neg_lodo.append(100.0 * float((lodo_s["U_lodo"] < 0.0).float().mean().item()))
        L_mg_s = eval_per_query_loss_batched(rm, v0_s, dv_s, sv_s, z_s.mean(dim=0, keepdim=True).expand_as(z_s)).cpu().numpy()
        u_sm_s = L_mg_s[:, None] - L_s_sub
        b256_neg_smean.append(100.0 * float((u_sm_s[np.arange(256)[:, None], rt_s["top16_idx"].cpu().numpy()] < 0.0).mean()))
        W_s_np = rt_s["W_top16"].cpu().numpy()
        b256_w_ent.append(float(-(W_s_np * np.log(np.clip(W_s_np, 1e-8, 1.0))).sum(axis=-1).mean()))
        b256_xds_w.append(100.0 * float((W_s_np * (ds_s[:, None] != ds_s[None, :])).sum(axis=-1).mean()))

    b256_summary = {
        "n_folds": 5,
        "batch_size": 256,
        "batch_splits": list(b_splits),
        "spearman_single_mean": round(float(np.mean(b256_sp_single)), 4),
        "kendall_single_mean": round(float(np.mean(b256_kt_single)), 4),
        "spearman_ctx_mean": round(float(np.mean(b256_sp_ctx)), 4),
        "top5_overlap_pct": round(float(np.mean(b256_ov5)), 2),
        "top16_overlap_pct": round(float(np.mean(b256_ov16)), 2),
        "router_top1_mse": round(float(np.mean(b256_r1_mse)), 6),
        "router_soft16_mse": round(float(np.mean(b256_s16_mse)), 6),
        "random_single_mse": round(float(np.mean(b256_rnd_mse)), 6),
        "oracle_top1_mse": round(float(np.mean(b256_ora1_mse)), 6),
        "oracle_soft16_mse": round(float(np.mean(b256_ora16_mse)), 6),
        "router_top1_capture_pct": round(100.0 * float((np.mean(b256_rnd_mse) - np.mean(b256_r1_mse)) / max(np.mean(b256_rnd_mse) - np.mean(b256_ora1_mse), 1e-12)), 2),
        "neg_lodo_top16_pct": round(float(np.mean(b256_neg_lodo)), 2),
        "neg_single_mean_top16_pct": round(float(np.mean(b256_neg_smean)), 2),
        "w_entropy_mean": round(float(np.mean(b256_w_ent)), 4),
        "cross_dataset_weight_pct": round(float(np.mean(b256_xds_w)), 2),
    }

    report: Dict[str, Any] = {
        "checkpoint": {
            "path": str(E36_FINAL_CKPT),
            "step": int(pool["ckpt_step"]),
            "sha256_prefix": file_sha256(E36_FINAL_CKPT)[:16],
            "frozen_verified": True,
            "router_temp": round(router["temp"], 6),
            "top_k_donors": router["k_eff"],
        },
        "pool_info": {
            "n_total": int(N),
            "n_per_ds": {d_name: int((ds_np == d_idx).sum()) for d_idx, d_name in enumerate(DATASETS)},
            "unique_episodes_per_ds": {
                d_name: int(len(np.unique(ep_np[ds_np == d_idx]))) for d_idx, d_name in enumerate(DATASETS)
            },
            "mean_valid_donors_per_query": round(float(n_valid_row.mean()), 1),
            "frac_all_4_segs_valid_pct": round(100.0 * float((seg_valid_sum_np == 4.0).mean()), 2),
            "var_dv_all": round(var_dv_all, 6),
            "var_dv_by_ds": {k: round(v, 6) for k, v in var_dv_by_ds.items()},
        },
        "router_geometry": {
            "w_entropy_mean": round(w_ent, 4),
            "max_entropy_ln16": round(float(np.log(16.0)), 4),
            "entropy_ratio_pct": round(100.0 * w_ent / float(np.log(16.0)), 2),
            "w_top1_mean": round(float(top16_w_np[:, 0].mean()), 5),
            "w_top16_min_mean": round(float(top16_w_np[:, -1].mean()), 5),
            "w_top1_to_top16_ratio": round(float((top16_w_np[:, 0] / np.maximum(top16_w_np[:, -1], 1e-8)).mean()), 3),
            "col_hub_gini": round(gini_coeff(col_w), 4),
            "col_effective_donors": round(eff_donors, 1),
            "col_effective_donor_frac_pct": round(100.0 * eff_donors / N, 2),
            "routing_weight_matrix_3x3": [[round(float(x), 4) for x in row] for row in routing_mat_3x3.tolist()],
            "top1_routing_matrix_3x3": [[round(float(x), 4) for x in row] for row in top1_mat_3x3.tolist()],
            "cross_dataset_weight_pct": round(100.0 * float(1.0 - np.trace(routing_mat_3x3) / 3.0), 2),
            "cross_dataset_top1_pct": round(100.0 * float(1.0 - np.trace(top1_mat_3x3) / 3.0), 2),
            "cross_simulator_weight_pct": round(100.0 * float((W16_np * (sim_np[:, None] != sim_np[None, :])).sum(axis=-1).mean()), 2),
        },
        "alignment": {
            "single_donor": {
                "pooled_all": strip_arrays(align_single_all),
                "within_domain": strip_arrays(align_single_within),
                "cross_domain_all": strip_arrays(align_single_cross),
                "same_sim_cross_ds": strip_arrays(align_single_samesim_xds),
                "cross_simulator": strip_arrays(align_single_cross_sim),
            },
            "soft16_ctx_replacement": {
                "pooled_all": strip_arrays(align_ctx_all),
                "within_domain": strip_arrays(align_ctx_within),
                "cross_domain_all": strip_arrays(align_ctx_cross),
                "same_sim_cross_ds": strip_arrays(align_ctx_samesim_xds),
                "cross_simulator": strip_arrays(align_ctx_cross_sim),
            },
            "single_vs_ctx_agreement": strip_arrays(align_single_vs_ctx),
            "by_query_dataset": strip_arrays(align_by_ds),
            "within_top16": strip_arrays(within_top16),
        },
        "predictive_gains": predictive_gains,
        "negative_utility_audit": neg_audit,
        "lodo_by_rank": lodo_by_rank,
        "rank_sweep_ctx_replacement": rank_sweep,
        "training_batch_b256_verification": b256_summary,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }

    arrays_for_plots = {
        "spearman_single_all": align_single_all["_arrays"]["spearman"],
        "kendall_single_all": align_single_all["_arrays"]["kendall"],
        "spearman_single_within": align_single_within["_arrays"]["spearman"],
        "spearman_single_cross": align_single_cross["_arrays"]["spearman"],
        "spearman_single_cross_sim": align_single_cross_sim["_arrays"]["spearman"],
        "spearman_ctx_all": align_ctx_all["_arrays"]["spearman"],
        "spearman_ctx_within": align_ctx_within["_arrays"]["spearman"],
        "spearman_ctx_cross": align_ctx_cross["_arrays"]["spearman"],
        "spearman_within_top16_single": within_top16["score_vs_u_single"]["_arrays"]["spearman"],
        "spearman_within_top16_lodo": within_top16["score_vs_u_lodo"]["_arrays"]["spearman"],
        "spearman_within_top16_lodo_pw": within_top16["score_vs_u_lodo_per_w"]["_arrays"]["spearman"],
        "r1_util_pct": align_single_all["_arrays"]["r1_util_pct"],
        "ds_ids": ds_np,
    }
    return report, arrays_for_plots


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
    report, arrs = run_pooled_diagnostics(model, pool, device, seed=42)

    atomic_write_json(report, METRICS_DIR / "gpu0_pooled_diagnostics.json")
    arr_path = CACHE_DIR / "gpu0_plot_arrays.npz"
    tmp = arr_path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrs)
    tmp.replace(arr_path)

    # Print crisp executive summary to stdout
    a_s = report["alignment"]["single_donor"]
    a_c = report["alignment"]["soft16_ctx_replacement"]
    pg = report["predictive_gains"]["pooled_all"]
    na = report["negative_utility_audit"]["pooled_all"]
    print("\n================ GPU 0 POOLED SUMMARY ================", flush=True)
    print(f"Router temp={report['checkpoint']['router_temp']} | W entropy={report['router_geometry']['w_entropy_mean']:.4f} / ln(16)={report['router_geometry']['max_entropy_ln16']:.4f} ({report['router_geometry']['entropy_ratio_pct']}%)", flush=True)
    print(f"Single-Donor Alignment  | All: rho={a_s['pooled_all']['spearman']['mean']:.4f}, tau={a_s['pooled_all']['kendall']['mean']:.4f} | Within: rho={a_s['within_domain']['spearman']['mean']:.4f} | Cross-All: rho={a_s['cross_domain_all']['spearman']['mean']:.4f} | Cross-Sim: rho={a_s['cross_simulator']['spearman']['mean']:.4f}", flush=True)
    print(f"Soft16-Ctx Alignment    | All: rho={a_c['pooled_all']['spearman']['mean']:.4f}, tau={a_c['pooled_all']['kendall']['mean']:.4f} | Within: rho={a_c['within_domain']['spearman']['mean']:.4f} | Cross-All: rho={a_c['cross_domain_all']['spearman']['mean']:.4f} | Cross-Sim: rho={a_c['cross_simulator']['spearman']['mean']:.4f}", flush=True)
    print(f"Top-K Overlap (Single)  | Top1={a_s['pooled_all']['top1_exact_overlap_pct']:.2f}% | Top5={a_s['pooled_all']['top5_overlap_pct']:.2f}% | Top16={a_s['pooled_all']['top16_overlap_pct']:.2f}% | R1 Util Pct={a_s['pooled_all']['router_top1_util_percentile']['mean']:.2f}%", flush=True)
    print(f"Within-Top16 Alignment  | vs U_single rho={report['alignment']['within_top16']['score_vs_u_single']['spearman_mean']:.4f} | vs U_lodo rho={report['alignment']['within_top16']['score_vs_u_lodo']['spearman_mean']:.4f} | vs U_lodo/w rho={report['alignment']['within_top16']['score_vs_u_lodo_per_w']['spearman_mean']:.4f}", flush=True)
    print(f"Predictive MSE (R2)     | Rand1={pg['methods']['random_single_exact']['dv_mse']:.5f} ({pg['methods']['random_single_exact']['dv_r2']:.4f}) | NullMean={pg['methods']['null_mean_global']['dv_mse']:.5f} ({pg['methods']['null_mean_global']['dv_r2']:.4f}) | GlobBestU16={pg['methods']['global_best_util_soft16']['dv_mse']:.5f} ({pg['methods']['global_best_util_soft16']['dv_r2']:.4f})", flush=True)
    print(f"                        | RouterT1={pg['methods']['router_top1']['dv_mse']:.5f} ({pg['methods']['router_top1']['dv_r2']:.4f}) | RouterS16={pg['methods']['router_soft16']['dv_mse']:.5f} ({pg['methods']['router_soft16']['dv_r2']:.4f}) | Unif16={pg['methods']['router_uniform16']['dv_mse']:.5f} ({pg['methods']['router_uniform16']['dv_r2']:.4f})", flush=True)
    print(f"                        | OracleT1={pg['methods']['oracle_single_top1']['dv_mse']:.5f} ({pg['methods']['oracle_single_top1']['dv_r2']:.4f}) | OracleS16={pg['methods']['oracle_single_soft16_unif']['dv_mse']:.5f} ({pg['methods']['oracle_single_soft16_unif']['dv_r2']:.4f}) | Self={pg['methods']['self_reference']['dv_mse']:.5f} ({pg['methods']['self_reference']['dv_r2']:.4f})", flush=True)
    print(f"Capture Ratio vs Oracle | Top1={pg['summary']['router_top1_capture_ratio_vs_oracle_pct']:.1f}% | Soft16={pg['summary']['router_soft16_capture_ratio_vs_oracle_pct']:.1f}%", flush=True)
    print(f"Neg Utility (Top16/Top1)| LODO<0: {na['top16_all']['neg_lodo_pct']:.1f}% / {na['top1']['neg_lodo_pct']:.1f}% | vs Mean<0: {na['top16_all']['neg_single_mean_pct']:.1f}% / {na['top1']['neg_single_mean_pct']:.1f}% | vs Rand<0: {na['top16_all']['neg_single_rand_pct']:.1f}% / {na['top1']['neg_single_rand_pct']:.1f}%", flush=True)
    print(f"B=256 Verification      | rho_single={report['training_batch_b256_verification']['spearman_single_mean']:.4f}, rho_ctx={report['training_batch_b256_verification']['spearman_ctx_mean']:.4f}, neg_lodo={report['training_batch_b256_verification']['neg_lodo_top16_pct']:.1f}%", flush=True)
    print(f"[GPU0 DONE] Saved -> {METRICS_DIR / 'gpu0_pooled_diagnostics.json'} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
