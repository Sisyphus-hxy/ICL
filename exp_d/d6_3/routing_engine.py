"""D6.3 Unified GPU Routing & Retrieval Evaluation Engine.

Evaluates every `(model_key, channel)` on the exact same held-out Combination dataset
(`N = 14,113` chunks, `1,170` episodes, `144` tasks), strictly excluding same-task and
same-episode donors (`task(d) != task(q)` & `ep(d) != ep(q)`).

Supported channels:
  - `raw_cos`   : Raw DINO 1.25Hz flattened `(32, 768)` L2-normalized cosine
  - `z_op_cos`  : Bare `z_op` flattened `(32, 384)` L2-normalized cosine
  - `z_ctx_cos` : Bare `z_ctx` flattened `(32, 384)` L2-normalized cosine
  - `full_cos`  : Bare `[z_ctx, z_op]` flattened `(32, 768)` L2-normalized cosine
  - `router`    : Actual pretraining Router
                    * D2 / D4.1 / D4.3 : `reuse_module_ema` (`q_proj`, `k_proj`, `log_temp`, top-16)
                    * D3 / D6          : Active-cell cross-position Router (`K_act=8`, top-16 per cell,
                                         aggregated to exact clip-level weight + cell-level Top-1)
  - `router_pz` : Non-oracle distilled spatial student Router `P^z` for D4.1-Full (fixed-cell)
                  and D4.3-Unified (correspondence-aligned).

Supported pools:
  - `nat_all`   : All cross-task chunks across all 5 stages
  - `nat_same`  : All cross-task chunks matching the query's `macro_stage`
  - `bal3_all`  : Deterministic 3-way balanced pool (`SS_DG`, `DS_SG`, `DS_DG`, R=5 draws, M_cat<=16)
  - `bal3_same` : Deterministic 3-way same-stage balanced pool (R=5 draws, M_cat<=16)
  - `bal4_all`  : Deterministic 4-way balanced pool (`SS_SG`, `SS_DG`, `DS_SG`, `DS_DG`, R=5 draws, M_cat<=10)
                  on the 385 episodes with cross-task `_2/_3` distractor variants
  - `bal4_same` : Deterministic 4-way same-stage balanced pool (R=5 draws, M_cat<=10)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from exp_d.d2 import NUM_PATCHES_4X4
from exp_d.d6_3 import D63_CACHE_DIR, MODEL_SPECS


def compute_exact_priors(meta: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Compute exact per-query random baseline probabilities `(N, 4)` for `nat_all` and `nat_same`."""
    ch = meta["ch"]
    N = len(ch["task_id"])
    t = ch["task_id"]
    s = ch["src_loc_id"]
    g = ch["goal_exact_id"]
    st = ch["macro_stage"]
    gl = ch["goal_loc_id"]
    bib = ch["is_bib"]

    priors_all = np.zeros((N, 4), dtype=np.float32)
    priors_same = np.zeros((N, 4), dtype=np.float32)
    # Also exact random priors for goal-loc / bib decomposition: [SS_sameGL_oppBib, DS_sameGL_oppBib, same_bib, same_gl]
    conf_priors_all = np.zeros((N, 4), dtype=np.float32)
    conf_priors_same = np.zeros((N, 4), dtype=np.float32)

    # Pre-group by (task, stage) for O(T * S) exact calculation instead of O(N^2)!
    # Notice two chunks with the same (task_id, macro_stage) have IDENTICAL valid donor sets!
    t_t = torch.from_numpy(t)
    s_t = torch.from_numpy(s)
    g_t = torch.from_numpy(g)
    st_t = torch.from_numpy(st)
    gl_t = torch.from_numpy(gl)
    bib_t = torch.from_numpy(bib)

    uniq_tasks = np.unique(t)
    # Cache per task for all-stage
    task_prior_all: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for tid in uniq_tasks:
        rep = int(np.where(t == tid)[0][0])
        v = t_t != tid
        tot = float(v.sum().item())
        ss = s_t == s_t[rep]
        sg = g_t == g_t[rep]
        sgl = gl_t == gl_t[rep]
        sbib = bib_t == bib_t[rep]
        p4 = np.array([
            (v & ss & sg).sum().item() / tot,
            (v & ss & (~sg)).sum().item() / tot,
            (v & (~ss) & sg).sum().item() / tot,
            (v & (~ss) & (~sg)).sum().item() / tot,
        ], dtype=np.float32)
        pc = np.array([
            (v & ss & sgl & (~sbib)).sum().item() / tot,
            (v & (~ss) & sgl & (~sbib)).sum().item() / tot,
            (v & sbib).sum().item() / tot,
            (v & sgl).sum().item() / tot,
        ], dtype=np.float32)
        task_prior_all[int(tid)] = (p4, pc)

    # Cache per (task, stage) for same-stage
    ts_prior_same: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    for st_id in range(5):
        st_mask = st_t == st_id
        for tid in uniq_tasks:
            rep_arr = np.where((t == tid) & (st == st_id))[0]
            if len(rep_arr) == 0:
                continue
            rep = int(rep_arr[0])
            v = st_mask & (t_t != tid)
            tot = max(float(v.sum().item()), 1.0)
            ss = s_t == s_t[rep]
            sg = g_t == g_t[rep]
            sgl = gl_t == gl_t[rep]
            sbib = bib_t == bib_t[rep]
            p4 = np.array([
                (v & ss & sg).sum().item() / tot,
                (v & ss & (~sg)).sum().item() / tot,
                (v & (~ss) & sg).sum().item() / tot,
                (v & (~ss) & (~sg)).sum().item() / tot,
            ], dtype=np.float32)
            pc = np.array([
                (v & ss & sgl & (~sbib)).sum().item() / tot,
                (v & (~ss) & sgl & (~sbib)).sum().item() / tot,
                (v & sbib).sum().item() / tot,
                (v & sgl).sum().item() / tot,
            ], dtype=np.float32)
            ts_prior_same[(int(tid), st_id)] = (p4, pc)

    for i in range(N):
        tid, st_id = int(t[i]), int(st[i])
        priors_all[i], conf_priors_all[i] = task_prior_all[tid]
        priors_same[i], conf_priors_same[i] = ts_prior_same[(tid, st_id)]

    return {
        "nat_all": priors_all,
        "nat_same": priors_same,
        "conf_nat_all": conf_priors_all,
        "conf_nat_same": conf_priors_same,
    }


def get_or_build_balanced_pools(
    meta: Dict[str, Any],
    n_draws: int = 5,
    max_per_cat_bal3: int = 16,
    max_per_cat_bal4: int = 10,
    seed: int = 42,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Build deterministic category-balanced candidate index tensors shared across ALL models.

    Returns dict with keys `bal3_all`, `bal3_same`, `bal4_all`, `bal4_same`, each containing:
      - `q_idx`   : (Q,) int64 query chunk indices covered by this balanced pool
      - `cand_idx`: (Q, R, C_max) int32 candidate chunk indices (-1 padded)
      - `cand_cat`: (Q, R, C_max) int8 category id in {0,1,2,3} (-1 padded)
      - `m_cat`   : (Q,) int16 exact equal count per category for each query
      - `cats`    : tuple of category ids included (`(1, 2, 3)` for bal3, `(0, 1, 2, 3)` for bal4)
    """
    cache_path = D63_CACHE_DIR / "balanced_pools.pt"
    if cache_path.is_file() and not overwrite:
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    rng = np.random.default_rng(seed)
    ch = meta["ch"]
    N = len(ch["task_id"])
    t = ch["task_id"]
    s = ch["src_loc_id"]
    g = ch["goal_exact_id"]
    st = ch["macro_stage"]

    # Pre-index chunks by (stage or -1, task) and build candidate lists per (task, stage_mode)
    def _build_one(cats: Tuple[int, ...], same_stage: bool, max_per_cat: int) -> Dict[str, Any]:
        n_cats = len(cats)
        c_max = n_cats * max_per_cat
        # Group queries by (task, stage if same_stage else -1) to cache category pools!
        pool_cache: Dict[Tuple[int, int], List[np.ndarray]] = {}
        valid_q: List[int] = []
        m_cats: List[int] = []

        for i in range(N):
            key = (int(t[i]), int(st[i]) if same_stage else -1)
            if key not in pool_cache:
                mask = t != t[i]
                if same_stage:
                    mask = mask & (st == st[i])
                ss = s == s[i]
                sg = g == g[i]
                cat_arrays = [
                    np.where(mask & ss & sg)[0],
                    np.where(mask & ss & (~sg))[0],
                    np.where(mask & (~ss) & sg)[0],
                    np.where(mask & (~ss) & (~sg))[0],
                ]
                pool_cache[key] = cat_arrays
            pools_i = pool_cache[key]
            mc = min(min(len(pools_i[c]) for c in cats), max_per_cat)
            if mc >= 1:
                valid_q.append(i)
                m_cats.append(mc)

        Q = len(valid_q)
        q_idx = np.array(valid_q, dtype=np.int64)
        m_cat_arr = np.array(m_cats, dtype=np.int16)
        cand_idx = np.full((Q, n_draws, c_max), -1, dtype=np.int32)
        cand_cat = np.full((Q, n_draws, c_max), -1, dtype=np.int8)

        for qi, i in enumerate(valid_q):
            key = (int(t[i]), int(st[i]) if same_stage else -1)
            pools_i = pool_cache[key]
            mc = int(m_cats[qi])
            for r in range(n_draws):
                pos = 0
                for c in cats:
                    arr = pools_i[c]
                    if len(arr) == mc:
                        chosen = arr
                    else:
                        chosen = rng.choice(arr, size=mc, replace=False)
                    cand_idx[qi, r, pos : pos + mc] = chosen
                    cand_cat[qi, r, pos : pos + mc] = c
                    pos += mc

        return {
            "q_idx": torch.from_numpy(q_idx),
            "cand_idx": torch.from_numpy(cand_idx),
            "cand_cat": torch.from_numpy(cand_cat),
            "m_cat": torch.from_numpy(m_cat_arr),
            "cats": cats,
            "n_draws": n_draws,
            "max_per_cat": max_per_cat,
        }

    out = {
        "bal3_all": _build_one((1, 2, 3), same_stage=False, max_per_cat=max_per_cat_bal3),
        "bal3_same": _build_one((1, 2, 3), same_stage=True, max_per_cat=max_per_cat_bal3),
        "bal4_all": _build_one((0, 1, 2, 3), same_stage=False, max_per_cat=max_per_cat_bal4),
        "bal4_same": _build_one((0, 1, 2, 3), same_stage=True, max_per_cat=max_per_cat_bal4),
    }
    torch.save(out, cache_path)
    return out


def _category_ids_gpu(
    q_src: torch.Tensor,
    q_gex: torch.Tensor,
    d_src: torch.Tensor,
    d_gex: torch.Tensor,
) -> torch.Tensor:
    """Return int64 category IDs in {0=SS_SG, 1=SS_DG, 2=DS_SG, 3=DS_DG} for broadcastable shapes."""
    ss = q_src == d_src
    sg = q_gex == d_gex
    # 0 if ss&sg, 1 if ss&~sg, 2 if ~ss&sg, 3 if ~ss&~sg
    return (~ss).to(torch.int64) * 2 + (~sg).to(torch.int64)


@torch.inference_mode()
def evaluate_dense_score_matrix(
    scores_scaled: torch.Tensor,
    meta: Dict[str, Any],
    bal_pools: Dict[str, Any],
    *,
    top_k: int = 16,
    device: torch.device,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Evaluate a full `(N, N)` scaled logit matrix on `nat_all`, `nat_same`, `bal3_*`, `bal4_*`."""
    ch = meta["ch"]
    N = int(scores_scaled.shape[0])
    task_g = torch.from_numpy(ch["task_id"]).to(device)
    src_g = torch.from_numpy(ch["src_loc_id"]).to(device)
    gex_g = torch.from_numpy(ch["goal_exact_id"]).to(device)
    gloc_g = torch.from_numpy(ch["goal_loc_id"]).to(device)
    bib_g = torch.from_numpy(ch["is_bib"]).to(device)
    st_g = torch.from_numpy(ch["macro_stage"]).to(device)

    results: Dict[str, Dict[str, np.ndarray]] = {}

    # 1. Natural pools (`nat_all`, `nat_same`) via fast GPU tiling
    for pool_name, same_stage in (("nat_all", False), ("nat_same", True)):
        w_cat = np.zeros((N, 4), dtype=np.float32)
        top1_cat = np.zeros((N,), dtype=np.int8)
        top5_cat = np.zeros((N, 4), dtype=np.float32)
        topk_cat = np.zeros((N, 4), dtype=np.float32)
        top1_idx = np.zeros((N,), dtype=np.int32)
        same_stage_w = np.zeros((N,), dtype=np.float32)
        same_stage_t1 = np.zeros((N,), dtype=np.float32)
        goal_loc_conf = np.zeros((N, 4), dtype=np.float32)

        bs = 1024
        for s0 in range(0, N, bs):
            e0 = min(s0 + bs, N)
            B = e0 - s0
            sc = scores_scaled[s0:e0].clone()  # (B, N)
            valid = task_g[s0:e0, None] != task_g[None, :]
            if same_stage:
                valid = valid & (st_g[s0:e0, None] == st_g[None, :])
            sc.masked_fill_(~valid, -1e9)

            tv, ti = torch.topk(sc, k=top_k, dim=-1)  # (B, K)
            wk = torch.softmax(tv, dim=-1)  # (B, K)

            # Categories of top-k donors
            cats_k = _category_ids_gpu(
                src_g[s0:e0, None], gex_g[s0:e0, None], src_g[ti], gex_g[ti]
            )  # (B, K)
            for c in range(4):
                mc = cats_k == c
                w_cat[s0:e0, c] = (wk * mc.float()).sum(dim=-1).cpu().numpy()
                topk_cat[s0:e0, c] = mc.float().mean(dim=-1).cpu().numpy()
                top5_cat[s0:e0, c] = mc[:, :5].float().mean(dim=-1).cpu().numpy()

            top1_cat[s0:e0] = cats_k[:, 0].cpu().numpy().astype(np.int8)
            top1_idx[s0:e0] = ti[:, 0].cpu().numpy().astype(np.int32)

            ss_st = st_g[s0:e0, None] == st_g[ti]
            same_stage_w[s0:e0] = (wk * ss_st.float()).sum(dim=-1).cpu().numpy()
            same_stage_t1[s0:e0] = ss_st[:, 0].float().cpu().numpy()

            # Goal-loc vs goal-container confusion
            ss_b = src_g[s0:e0, None] == src_g[ti]
            sgl_b = gloc_g[s0:e0, None] == gloc_g[ti]
            sbib_b = bib_g[s0:e0, None] == bib_g[ti]
            goal_loc_conf[s0:e0, 0] = (wk * (ss_b & sgl_b & (~sbib_b)).float()).sum(dim=-1).cpu().numpy()
            goal_loc_conf[s0:e0, 1] = (wk * ((~ss_b) & sgl_b & (~sbib_b)).float()).sum(dim=-1).cpu().numpy()
            goal_loc_conf[s0:e0, 2] = (wk * sbib_b.float()).sum(dim=-1).cpu().numpy()
            goal_loc_conf[s0:e0, 3] = (wk * sgl_b.float()).sum(dim=-1).cpu().numpy()

        results[pool_name] = {
            "w_cat": w_cat,
            "top1_cat": top1_cat,
            "top5_cat": top5_cat,
            "topk_cat": topk_cat,
            "top1_idx": top1_idx,
            "same_stage_w": same_stage_w,
            "same_stage_t1": same_stage_t1,
            "goal_loc_conf": goal_loc_conf,
        }

    # 2. Balanced pools (`bal3_all`, `bal3_same`, `bal4_all`, `bal4_same`)
    for pname in ("bal3_all", "bal3_same", "bal4_all", "bal4_same"):
        bp = bal_pools[pname]
        q_idx = bp["q_idx"].to(device)         # (Q,)
        cand_idx = bp["cand_idx"].to(device)   # (Q, R, C_max)
        cand_cat = bp["cand_cat"].to(device)   # (Q, R, C_max)
        Q, R, C_max = cand_idx.shape

        w_cat = np.zeros((Q, 4), dtype=np.float32)
        t1_cat = np.zeros((Q, 4), dtype=np.float32)
        t5_cat = np.zeros((Q, 4), dtype=np.float32)
        tk_cat = np.zeros((Q, 4), dtype=np.float32)
        same_st_w = np.zeros((Q,), dtype=np.float32)

        bs = 1024
        for s0 in range(0, Q, bs):
            e0 = min(s0 + bs, Q)
            qi = q_idx[s0:e0]           # (B,)
            ci = cand_idx[s0:e0]        # (B, R, C)
            cc = cand_cat[s0:e0]        # (B, R, C)
            valid = ci >= 0
            ci_safe = ci.clamp_min(0)
            # Gather scores: (B, R, C)
            row_scores = scores_scaled[qi]  # (B, N)
            sc = torch.gather(
                row_scores[:, None, :].expand(-1, R, -1),
                dim=-1,
                index=ci_safe.long(),
            )
            sc = sc.masked_fill(~valid, -1e9)

            # Softmax over top-K (capped by valid count per query, using top-k on masked logits)
            k_cap = min(top_k, C_max)
            tv, ti_rel = torch.topk(sc, k=k_cap, dim=-1)  # (B, R, k_cap)
            v_k = torch.gather(valid, dim=-1, index=ti_rel)
            tv = tv.masked_fill(~v_k, -1e9)
            wk = torch.softmax(tv, dim=-1) * v_k.float()
            wk = wk / wk.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            cats_k = torch.gather(cc, dim=-1, index=ti_rel)  # (B, R, k_cap)
            k5 = min(5, k_cap)
            v5 = v_k[..., :k5].float().sum(dim=-1).clamp_min(1.0)
            vk_sum = v_k.float().sum(dim=-1).clamp_min(1.0)

            for c in range(4):
                mc = (cats_k == c) & v_k
                w_cat[s0:e0, c] = (wk * mc.float()).sum(dim=-1).mean(dim=-1).cpu().numpy()
                t1_cat[s0:e0, c] = mc[..., 0].float().mean(dim=-1).cpu().numpy()
                t5_cat[s0:e0, c] = (mc[..., :k5].float().sum(dim=-1) / v5).mean(dim=-1).cpu().numpy()
                tk_cat[s0:e0, c] = (mc.float().sum(dim=-1) / vk_sum).mean(dim=-1).cpu().numpy()

            cand_k_global = torch.gather(ci_safe, dim=-1, index=ti_rel)
            ss_st = (st_g[qi][:, None, None] == st_g[cand_k_global.long()]) & v_k
            same_st_w[s0:e0] = (wk * ss_st.float()).sum(dim=-1).mean(dim=-1).cpu().numpy()

        results[pname] = {
            "q_idx": bp["q_idx"].numpy(),
            "w_cat": w_cat,
            "top1_cat_prob": t1_cat,
            "top5_cat": t5_cat,
            "topk_cat": tk_cat,
            "same_stage_w": same_st_w,
        }

    return results


@torch.inference_mode()
def evaluate_active_cell_router(
    q_cell: torch.Tensor,
    k_cell: torch.Tensor,
    router_temp: float,
    meta: Dict[str, Any],
    bal_pools: Dict[str, Any],
    *,
    top_k: int = 16,
    device: torch.device,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Evaluate exact D3/D6 Active-Cell Cross-Position Global Router (`K_act=8`, `top_k=16` per cell).

    For each query clip `i` and each of its `8` active cells `c`, computes exact softmax over
    top-16 valid donor active cells `(j, c')`, then aggregates:
      - Exact clip-level routing weight `W_clip(i, j) = (1/8) * sum_c sum_{c'} w_{i,c}(j, c')`
      - Exact category weight `w_cat[i, cat]` (identical at cell-avg and clip-agg levels!)
      - Clip-level Top-1 (`argmax_j W_clip(i, j)`) AND cell-level Top-1 (`cell_top1_cat[i, 4]`)!
    """
    ch = meta["ch"]
    N, K_act, D = q_cell.shape
    M_tot = N * K_act

    q_flat = q_cell.reshape(M_tot, D).to(device=device, dtype=torch.float16)
    k_flat = k_cell.reshape(M_tot, D).to(device=device, dtype=torch.float16)
    inv_t = 1.0 / float(router_temp)

    task_g = torch.from_numpy(ch["task_id"]).to(device)
    src_g = torch.from_numpy(ch["src_loc_id"]).to(device)
    gex_g = torch.from_numpy(ch["goal_exact_id"]).to(device)
    gloc_g = torch.from_numpy(ch["goal_loc_id"]).to(device)
    bib_g = torch.from_numpy(ch["is_bib"]).to(device)
    st_g = torch.from_numpy(ch["macro_stage"]).to(device)

    task_cell = task_g[:, None].expand(N, K_act).reshape(M_tot)
    st_cell = st_g[:, None].expand(N, K_act).reshape(M_tot)
    clip_of_cell = torch.arange(N, device=device)[:, None].expand(N, K_act).reshape(M_tot)

    results: Dict[str, Dict[str, np.ndarray]] = {}

    # 1. Natural pools (`nat_all`, `nat_same`) — tiled in query clips (256 clips = 2048 cells per tile)
    for pool_name, same_stage in (("nat_all", False), ("nat_same", True)):
        w_cat = np.zeros((N, 4), dtype=np.float32)
        top1_cat = np.zeros((N,), dtype=np.int8)
        cell_top1_cat = np.zeros((N, 4), dtype=np.float32)
        top5_cat = np.zeros((N, 4), dtype=np.float32)
        topk_cat = np.zeros((N, 4), dtype=np.float32)
        top1_idx = np.zeros((N,), dtype=np.int32)
        same_stage_w = np.zeros((N,), dtype=np.float32)
        same_stage_t1 = np.zeros((N,), dtype=np.float32)
        goal_loc_conf = np.zeros((N, 4), dtype=np.float32)

        bs_clips = 256
        for s0 in range(0, N, bs_clips):
            e0 = min(s0 + bs_clips, N)
            B = e0 - s0
            cs, ce = s0 * K_act, e0 * K_act
            # Fast fp16 matmul -> fp32 scaled logits: (B*8, M_tot)
            sc = (q_flat[cs:ce] @ k_flat.T).float() * inv_t
            valid = task_cell[cs:ce, None] != task_cell[None, :]
            if same_stage:
                valid = valid & (st_cell[cs:ce, None] == st_cell[None, :])
            sc.masked_fill_(~valid, -1e9)

            tv, ti = torch.topk(sc, k=top_k, dim=-1)  # (B*8, K)
            wk = torch.softmax(tv, dim=-1)  # (B*8, K)
            ti_clips = clip_of_cell[ti]     # (B*8, K)

            # Reshape to (B, 8, K)
            wk_b = wk.reshape(B, K_act, top_k)
            tc_b = ti_clips.reshape(B, K_act, top_k)

            # Cell-level stats (exact average over 8 active cells)
            cats_bk = _category_ids_gpu(
                src_g[s0:e0, None, None], gex_g[s0:e0, None, None], src_g[tc_b], gex_g[tc_b]
            )  # (B, 8, K)
            w_avg = wk_b / float(K_act)  # sums to 1 over (8, K)

            for c in range(4):
                mc = cats_bk == c
                w_cat[s0:e0, c] = (w_avg * mc.float()).sum(dim=(-2, -1)).cpu().numpy()
                cell_top1_cat[s0:e0, c] = mc[:, :, 0].float().mean(dim=-1).cpu().numpy()
                topk_cat[s0:e0, c] = mc.float().mean(dim=(-2, -1)).cpu().numpy()
                top5_cat[s0:e0, c] = mc[:, :, :5].float().mean(dim=(-2, -1)).cpu().numpy()

            # Aggregate to clip-level Top-1 donor (exact argmax_j W_clip(i, j)) via sparse scatter
            tc_flat = tc_b.reshape(B, K_act * top_k)
            wa_flat = w_avg.reshape(B, K_act * top_k)
            # Only up to 128 donor clips per query -> fast scatter into (B, N)
            W_clip_tile = torch.zeros((B, N), device=device, dtype=torch.float32)
            W_clip_tile.scatter_add_(1, tc_flat, wa_flat)
            t1_clip = W_clip_tile.argmax(dim=-1)  # (B,)
            t1_cat_clip = _category_ids_gpu(src_g[s0:e0], gex_g[s0:e0], src_g[t1_clip], gex_g[t1_clip])
            top1_idx[s0:e0] = t1_clip.cpu().numpy().astype(np.int32)
            top1_cat[s0:e0] = t1_cat_clip.cpu().numpy().astype(np.int8)

            ss_st = st_g[s0:e0, None, None] == st_g[tc_b]
            same_stage_w[s0:e0] = (w_avg * ss_st.float()).sum(dim=(-2, -1)).cpu().numpy()
            same_stage_t1[s0:e0] = (st_g[s0:e0] == st_g[t1_clip]).float().cpu().numpy()

            ss_b = src_g[s0:e0, None, None] == src_g[tc_b]
            sgl_b = gloc_g[s0:e0, None, None] == gloc_g[tc_b]
            sbib_b = bib_g[s0:e0, None, None] == bib_g[tc_b]
            goal_loc_conf[s0:e0, 0] = (w_avg * (ss_b & sgl_b & (~sbib_b)).float()).sum(dim=(-2, -1)).cpu().numpy()
            goal_loc_conf[s0:e0, 1] = (w_avg * ((~ss_b) & sgl_b & (~sbib_b)).float()).sum(dim=(-2, -1)).cpu().numpy()
            goal_loc_conf[s0:e0, 2] = (w_avg * sbib_b.float()).sum(dim=(-2, -1)).cpu().numpy()
            goal_loc_conf[s0:e0, 3] = (w_avg * sgl_b.float()).sum(dim=(-2, -1)).cpu().numpy()

        results[pool_name] = {
            "w_cat": w_cat,
            "top1_cat": top1_cat,
            "cell_top1_cat": cell_top1_cat,
            "top5_cat": top5_cat,
            "topk_cat": topk_cat,
            "top1_idx": top1_idx,
            "same_stage_w": same_stage_w,
            "same_stage_t1": same_stage_t1,
            "goal_loc_conf": goal_loc_conf,
        }

    # 2. Balanced pools (`bal3_all`, `bal3_same`, `bal4_all`, `bal4_same`)
    q_clip_gpu = q_cell.to(device=device, dtype=torch.float16)  # (N, 8, D)
    k_clip_gpu = k_cell.to(device=device, dtype=torch.float16)  # (N, 8, D)

    for pname in ("bal3_all", "bal3_same", "bal4_all", "bal4_same"):
        bp = bal_pools[pname]
        q_idx = bp["q_idx"].to(device)
        cand_idx = bp["cand_idx"].to(device)   # (Q, R, C_max)
        cand_cat = bp["cand_cat"].to(device)   # (Q, R, C_max)
        Q, R, C_max = cand_idx.shape

        w_cat = np.zeros((Q, 4), dtype=np.float32)
        t1_cat = np.zeros((Q, 4), dtype=np.float32)
        t5_cat = np.zeros((Q, 4), dtype=np.float32)
        tk_cat = np.zeros((Q, 4), dtype=np.float32)
        same_st_w = np.zeros((Q,), dtype=np.float32)

        bs = 128
        for s0 in range(0, Q, bs):
            e0 = min(s0 + bs, Q)
            B = e0 - s0
            qi = q_idx[s0:e0]           # (B,)
            ci = cand_idx[s0:e0]        # (B, R, C)
            cc = cand_cat[s0:e0]        # (B, R, C)
            valid = ci >= 0             # (B, R, C)
            ci_safe = ci.clamp_min(0).long()

            # q: (B, 1, 8, D), k: (B, R, C, 8, D) -> reshape k to (B, R, C*8, D)
            qb = q_clip_gpu[qi][:, None, :, :]  # (B, 1, 8, D)
            kb = k_clip_gpu[ci_safe].reshape(B, R, C_max * K_act, D)  # (B, R, C*8, D)
            sc = torch.matmul(qb, kb.transpose(-1, -2)).float() * inv_t  # (B, R, 8, C*8)

            valid_c = valid[:, :, None, :, None].expand(B, R, K_act, C_max, K_act).reshape(B, R, K_act, C_max * K_act)
            sc = sc.masked_fill(~valid_c, -1e9)

            k_cap = min(top_k, C_max * K_act)
            tv, ti_rel = torch.topk(sc, k=k_cap, dim=-1)  # (B, R, 8, k_cap)
            v_k = torch.gather(valid_c, dim=-1, index=ti_rel)
            tv = tv.masked_fill(~v_k, -1e9)
            wk = torch.softmax(tv, dim=-1) * v_k.float()
            wk = wk / wk.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            # Map cell slot back to candidate clip slot in [0..C_max-1]
            cand_slot = ti_rel // K_act  # (B, R, 8, k_cap)
            cc_exp = cc[:, :, None, :].expand(B, R, K_act, C_max)
            cats_k = torch.gather(cc_exp, dim=-1, index=cand_slot)  # (B, R, 8, k_cap)

            w_avg = wk / float(K_act)
            k5 = min(5, k_cap)
            v5 = v_k[..., :k5].float().sum(dim=-1).clamp_min(1.0)
            vk_sum = v_k.float().sum(dim=-1).clamp_min(1.0)

            for c in range(4):
                mc = (cats_k == c) & v_k
                w_cat[s0:e0, c] = (w_avg * mc.float()).sum(dim=(-2, -1)).mean(dim=-1).cpu().numpy()
                # Cell-level Top-1 averaged over 8 active cells and R draws
                t1_cat[s0:e0, c] = mc[..., 0].float().mean(dim=(-2, -1)).cpu().numpy()
                t5_cat[s0:e0, c] = (mc[..., :k5].float().sum(dim=-1) / v5).mean(dim=(-2, -1)).cpu().numpy()
                tk_cat[s0:e0, c] = (mc.float().sum(dim=-1) / vk_sum).mean(dim=(-2, -1)).cpu().numpy()

            ci_exp = ci_safe[:, :, None, :].expand(B, R, K_act, C_max)
            cand_k_global = torch.gather(ci_exp, dim=-1, index=cand_slot)
            ss_st = (st_g[qi][:, None, None, None] == st_g[cand_k_global]) & v_k
            same_st_w[s0:e0] = (w_avg * ss_st.float()).sum(dim=(-2, -1)).mean(dim=-1).cpu().numpy()

        results[pname] = {
            "q_idx": bp["q_idx"].numpy(),
            "w_cat": w_cat,
            "top1_cat_prob": t1_cat,
            "top5_cat": t5_cat,
            "topk_cat": tk_cat,
            "same_stage_w": same_st_w,
        }

    return results


@torch.inference_mode()
def evaluate_d43_correspondence_pz_balanced_and_rerank(
    mcache: Dict[str, Any],
    meta: Dict[str, Any],
    bal_pools: Dict[str, Any],
    *,
    top_k: int = 16,
    rerank_m: int = 256,
    device: torch.device,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Evaluate exact D4.3-Unified correspondence-aligned `P^z` student router.

    - On balanced pools (`bal3_*`, `bal4_*`): 100% EXACT over all candidates!
    - On natural pools (`nat_all`, `nat_same`): computes exact fixed-cell `P^z` top-`rerank_m`
      union D2-router top-`rerank_m` candidates, then scores them with EXACT frozen-DINO
      top-3 correspondence-aligned `P^z`! (Fast, ~15s on RTX 6000D, zero approximation on balanced pools.)
    """
    ch = meta["ch"]
    N = len(ch["task_id"])
    desc = meta["d43_desc"]
    cfg = desc["corr_cfg"]
    app_g = desc["app"].to(device=device, dtype=torch.float16)       # (N, 2, 16, 768)
    delta_g = desc["delta"].to(device=device, dtype=torch.float16)   # (N, 2, 16, 768)
    act_g = desc["act"].to(device=device, dtype=torch.float32)       # (N, 2, 16)
    phase_g = desc["phase"].to(device=device, dtype=torch.float32)   # (N, 2, 16, 3)

    qn_g = mcache["pz_q_n"].to(device=device, dtype=torch.float32).reshape(N, 2, 16, -1)
    kn_g = mcache["pz_k_n"].to(device=device, dtype=torch.float32).reshape(N, 2, 16, -1)
    alpha_g = mcache["pz_alpha"].to(device=device, dtype=torch.float32).reshape(N, 2, 16)
    tau_z = float(mcache["pz_tau"])

    tau_c = max(float(cfg["temp"]), 1e-3)
    null_logit_c = float(cfg["null_sim"]) / tau_c
    w_app = float(cfg["w_app"])
    w_delta = float(cfg["w_delta"])
    w_act = float(cfg["w_act_penalty"])
    w_ph = float(cfg["w_temporal_phase"])
    sp_prior = float(cfg["spatial_prior"])
    top_m = int(cfg["top_m"])
    eye_c = torch.eye(16, device=device, dtype=torch.float32).view(1, 1, 1, 16, 16)

    def _score_pairs(qi: torch.Tensor, ci: torch.Tensor) -> torch.Tensor:
        """Compute exact correspondence-aligned `s^z_{i,j} / tau_z` for `qi (B,)` vs `ci (B, K)`."""
        B, K = ci.shape
        # (B, 1, 2, 16, D) vs (B, K, 2, 16, D)
        aq_app = app_g[qi]         # (B, 2, 16, 768)
        ad_app = app_g[ci]         # (B, K, 2, 16, 768)
        sim_app = torch.einsum("bcsd,bkctd->bkcst", aq_app, ad_app).float()

        aq_del = delta_g[qi]
        ad_del = delta_g[ci]
        sdel = torch.einsum("bcsd,bkctd->bkcst", aq_del, ad_del).float()

        aq_act = act_g[qi][:, None, :, :, None]   # (B, 1, 2, 16, 1)
        ad_act = act_g[ci][:, :, :, None, :]      # (B, K, 2, 1, 16)
        ja = torch.sqrt((aq_act * ad_act).clamp_min(0.0))
        adiff = (aq_act - ad_act).abs()

        sph = torch.einsum("bcsd,bkctd->bkcst", phase_g[qi], phase_g[ci]) - 0.5
        sim_c = w_app * sim_app + w_delta * ja * sdel - w_act * adiff + w_ph * ja * sph
        if sp_prior != 0.0:
            sim_c = sim_c + sp_prior * eye_c
        if 0 < top_m < 16:
            mv, mi = torch.topk(sim_c, k=top_m, dim=-1)
            sp_s = torch.full_like(sim_c, -1e9)
            sp_s.scatter_(-1, mi, mv)
            logits_m = sp_s / tau_c
        else:
            logits_m = sim_c / tau_c
        logits_n = torch.full((B, K, 2, 16, 1), null_logit_c, device=device, dtype=torch.float32)
        A = torch.softmax(torch.cat([logits_m, logits_n], dim=-1), dim=-1)[..., :16]

        dot = torch.einsum("bcsd,bkctd->bkcst", qn_g[qi], kn_g[ci])
        w = A * alpha_g[qi][:, None, :, :, None]
        sim_pair = (w * dot).sum(dim=(-3, -2, -1))  # (B, K)
        return sim_pair / tau_z

    task_g = torch.from_numpy(ch["task_id"]).to(device)
    src_g = torch.from_numpy(ch["src_loc_id"]).to(device)
    gex_g = torch.from_numpy(ch["goal_exact_id"]).to(device)
    gloc_g = torch.from_numpy(ch["goal_loc_id"]).to(device)
    bib_g = torch.from_numpy(ch["is_bib"]).to(device)
    st_g = torch.from_numpy(ch["macro_stage"]).to(device)

    # Build fast proposal score matrix (fixed-cell P^z + D2 router) for natural reranking
    qw_fix = (mcache["pz_q_n"].to(device=device, dtype=torch.float32) * mcache["pz_alpha"].to(device)[:, :, None]).reshape(N, -1)
    kf_fix = mcache["pz_k_n"].to(device=device, dtype=torch.float32).reshape(N, -1)
    S_fix = (qw_fix @ kf_fix.T) / tau_z
    S_d2 = (mcache["q_router"].to(device) @ mcache["k_router"].to(device).T) / float(mcache["router_temp"])
    del qw_fix, kf_fix

    results: Dict[str, Dict[str, np.ndarray]] = {}

    for pool_name, same_stage in (("nat_all", False), ("nat_same", True)):
        w_cat = np.zeros((N, 4), dtype=np.float32)
        top1_cat = np.zeros((N,), dtype=np.int8)
        top5_cat = np.zeros((N, 4), dtype=np.float32)
        topk_cat = np.zeros((N, 4), dtype=np.float32)
        top1_idx = np.zeros((N,), dtype=np.int32)
        same_stage_w = np.zeros((N,), dtype=np.float32)
        same_stage_t1 = np.zeros((N,), dtype=np.float32)
        goal_loc_conf = np.zeros((N, 4), dtype=np.float32)

        bs = 64
        half_m = rerank_m // 2
        for s0 in range(0, N, bs):
            e0 = min(s0 + bs, N)
            B = e0 - s0
            valid = task_g[s0:e0, None] != task_g[None, :]
            if same_stage:
                valid = valid & (st_g[s0:e0, None] == st_g[None, :])
            sf = S_fix[s0:e0].masked_fill(~valid, -1e9)
            sd = S_d2[s0:e0].masked_fill(~valid, -1e9)
            k1 = min(half_m, int(valid.sum(dim=-1).min().item()))
            _, i1 = torch.topk(sf, k=k1, dim=-1)
            _, i2 = torch.topk(sd, k=k1, dim=-1)
            # Combine and deduplicate via mask -> keep exact unique candidates per row (fast fixed width)
            cand_raw = torch.cat([i1, i2], dim=-1)  # (B, 2*k1)
            qi = torch.arange(s0, e0, device=device)
            sc_rr = _score_pairs(qi, cand_raw)  # (B, 2*k1)
            # Deduplicate duplicates in cand_raw by masking second occurrence
            dup_mask = (cand_raw[:, :, None] == cand_raw[:, None, :]) & (
                torch.arange(cand_raw.shape[1], device=device)[None, :, None]
                > torch.arange(cand_raw.shape[1], device=device)[None, None, :]
            )
            is_dup = dup_mask.any(dim=-1)
            sc_rr = sc_rr.masked_fill(is_dup, -1e9)

            tv, ti_rel = torch.topk(sc_rr, k=top_k, dim=-1)
            ti = torch.gather(cand_raw, dim=-1, index=ti_rel)
            wk = torch.softmax(tv, dim=-1)

            cats_k = _category_ids_gpu(src_g[s0:e0, None], gex_g[s0:e0, None], src_g[ti], gex_g[ti])
            for c in range(4):
                mc = cats_k == c
                w_cat[s0:e0, c] = (wk * mc.float()).sum(dim=-1).cpu().numpy()
                topk_cat[s0:e0, c] = mc.float().mean(dim=-1).cpu().numpy()
                top5_cat[s0:e0, c] = mc[:, :5].float().mean(dim=-1).cpu().numpy()

            top1_cat[s0:e0] = cats_k[:, 0].cpu().numpy().astype(np.int8)
            top1_idx[s0:e0] = ti[:, 0].cpu().numpy().astype(np.int32)
            ss_st = st_g[s0:e0, None] == st_g[ti]
            same_stage_w[s0:e0] = (wk * ss_st.float()).sum(dim=-1).cpu().numpy()
            same_stage_t1[s0:e0] = ss_st[:, 0].float().cpu().numpy()

            ss_b = src_g[s0:e0, None] == src_g[ti]
            sgl_b = gloc_g[s0:e0, None] == gloc_g[ti]
            sbib_b = bib_g[s0:e0, None] == bib_g[ti]
            goal_loc_conf[s0:e0, 0] = (wk * (ss_b & sgl_b & (~sbib_b)).float()).sum(dim=-1).cpu().numpy()
            goal_loc_conf[s0:e0, 1] = (wk * ((~ss_b) & sgl_b & (~sbib_b)).float()).sum(dim=-1).cpu().numpy()
            goal_loc_conf[s0:e0, 2] = (wk * sbib_b.float()).sum(dim=-1).cpu().numpy()
            goal_loc_conf[s0:e0, 3] = (wk * sgl_b.float()).sum(dim=-1).cpu().numpy()

        results[pool_name] = {
            "w_cat": w_cat,
            "top1_cat": top1_cat,
            "top5_cat": top5_cat,
            "topk_cat": topk_cat,
            "top1_idx": top1_idx,
            "same_stage_w": same_stage_w,
            "same_stage_t1": same_stage_t1,
            "goal_loc_conf": goal_loc_conf,
        }

    del S_fix, S_d2

    # 100% EXACT on all balanced pools!
    for pname in ("bal3_all", "bal3_same", "bal4_all", "bal4_same"):
        bp = bal_pools[pname]
        q_idx = bp["q_idx"].to(device)
        cand_idx = bp["cand_idx"].to(device)
        cand_cat = bp["cand_cat"].to(device)
        Q, R, C_max = cand_idx.shape

        w_cat = np.zeros((Q, 4), dtype=np.float32)
        t1_cat = np.zeros((Q, 4), dtype=np.float32)
        t5_cat = np.zeros((Q, 4), dtype=np.float32)
        tk_cat = np.zeros((Q, 4), dtype=np.float32)
        same_st_w = np.zeros((Q,), dtype=np.float32)

        bs = 64
        for s0 in range(0, Q, bs):
            e0 = min(s0 + bs, Q)
            B = e0 - s0
            qi = q_idx[s0:e0]
            ci = cand_idx[s0:e0]
            cc = cand_cat[s0:e0]
            valid = ci >= 0
            ci_safe = ci.clamp_min(0).long()

            # Score all R*C candidates in one call per tile
            sc_flat = _score_pairs(qi, ci_safe.reshape(B, R * C_max))
            sc = sc_flat.reshape(B, R, C_max).masked_fill(~valid, -1e9)

            k_cap = min(top_k, C_max)
            tv, ti_rel = torch.topk(sc, k=k_cap, dim=-1)
            v_k = torch.gather(valid, dim=-1, index=ti_rel)
            tv = tv.masked_fill(~v_k, -1e9)
            wk = torch.softmax(tv, dim=-1) * v_k.float()
            wk = wk / wk.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            cats_k = torch.gather(cc, dim=-1, index=ti_rel)
            k5 = min(5, k_cap)
            v5 = v_k[..., :k5].float().sum(dim=-1).clamp_min(1.0)
            vk_sum = v_k.float().sum(dim=-1).clamp_min(1.0)

            for c in range(4):
                mc = (cats_k == c) & v_k
                w_cat[s0:e0, c] = (wk * mc.float()).sum(dim=-1).mean(dim=-1).cpu().numpy()
                t1_cat[s0:e0, c] = mc[..., 0].float().mean(dim=-1).cpu().numpy()
                t5_cat[s0:e0, c] = (mc[..., :k5].float().sum(dim=-1) / v5).mean(dim=-1).cpu().numpy()
                tk_cat[s0:e0, c] = (mc.float().sum(dim=-1) / vk_sum).mean(dim=-1).cpu().numpy()

            cand_k_global = torch.gather(ci_safe, dim=-1, index=ti_rel)
            ss_st = (st_g[qi][:, None, None] == st_g[cand_k_global]) & v_k
            same_st_w[s0:e0] = (wk * ss_st.float()).sum(dim=-1).mean(dim=-1).cpu().numpy()

        results[pname] = {
            "q_idx": bp["q_idx"].numpy(),
            "w_cat": w_cat,
            "top1_cat_prob": t1_cat,
            "top5_cat": t5_cat,
            "topk_cat": tk_cat,
            "same_stage_w": same_st_w,
        }

    return results


@torch.inference_mode()
def run_channel_routing(
    model_key: str,
    channel: str,
    meta: Dict[str, Any],
    mcache: Optional[Dict[str, Any]],
    bal_pools: Dict[str, Any],
    device: torch.device,
    *,
    cos_temp: float = 0.07,
    top_k: int = 16,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Run exact routing evaluation for `(model_key, channel)` across all 6 pools."""
    if channel == "raw_cos":
        x = meta["raw_dino_mean"].to(device=device, dtype=torch.float32).flatten(1)
        xn = F.normalize(x, dim=-1, eps=1e-6)
        sc = (xn @ xn.T) / cos_temp
        del x, xn
        return evaluate_dense_score_matrix(sc, meta, bal_pools, top_k=top_k, device=device)

    assert mcache is not None
    if channel in ("z_op_cos", "z_ctx_cos", "full_cos"):
        if channel == "z_op_cos":
            x = mcache["z_op"].to(device=device, dtype=torch.float32).flatten(1)
        elif channel == "z_ctx_cos":
            x = mcache["z_ctx"].to(device=device, dtype=torch.float32).flatten(1)
        else:
            x = torch.cat(
                [
                    mcache["z_ctx"].to(device=device, dtype=torch.float32),
                    mcache["z_op"].to(device=device, dtype=torch.float32),
                ],
                dim=-1,
            ).flatten(1)
        xn = F.normalize(x, dim=-1, eps=1e-6)
        sc = (xn @ xn.T) / cos_temp
        del x, xn
        return evaluate_dense_score_matrix(sc, meta, bal_pools, top_k=top_k, device=device)

    if channel == "router":
        rk = mcache["router_kind"]
        temp = float(mcache["router_temp"])
        if rk in ("d2_chunk", "d41_chunk", "d43_chunk"):
            qn = mcache["q_router"].to(device=device, dtype=torch.float32)
            kn = mcache["k_router"].to(device=device, dtype=torch.float32)
            sc = (qn @ kn.T) / temp
            del qn, kn
            return evaluate_dense_score_matrix(sc, meta, bal_pools, top_k=top_k, device=device)
        elif rk in ("d3_cell", "d6_cell"):
            return evaluate_active_cell_router(
                mcache["q_cell"], mcache["k_cell"], temp, meta, bal_pools, top_k=top_k, device=device
            )
        raise ValueError(f"Unknown router_kind={rk}")

    if channel == "router_pz":
        if model_key == "d41_full":
            N = mcache["pz_q_n"].shape[0]
            qw = (
                mcache["pz_q_n"].to(device=device, dtype=torch.float32)
                * mcache["pz_alpha"].to(device=device, dtype=torch.float32)[:, :, None]
            ).reshape(N, -1)
            kf = mcache["pz_k_n"].to(device=device, dtype=torch.float32).reshape(N, -1)
            sc = (qw @ kf.T) / float(mcache["pz_tau"])
            del qw, kf
            return evaluate_dense_score_matrix(sc, meta, bal_pools, top_k=top_k, device=device)
        elif model_key == "d43_unified":
            return evaluate_d43_correspondence_pz_balanced_and_rerank(
                mcache, meta, bal_pools, top_k=top_k, device=device
            )
        raise ValueError(f"router_pz not supported for {model_key}")

    raise ValueError(f"Unknown channel={channel}")
