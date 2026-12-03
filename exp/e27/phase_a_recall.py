"""E27 Phase A — Zero-Training Coarse Candidate Recall Diagnosis over 210,701 V100 Clips.

Compares frozen coarse retrievers under unified query sets (`S5_cal_val` for zero-leakage
selection; independent `Val` 23,390 clips for reporting) and exact matched candidate budgets
`M in {64, 128}` (plus full Oracle@K diagnostic curve `K in {1, 8, 32, 64, 128, 256}`):
  1. `g2_zop_cos`       : Frozen G2 Full z_op (1536D) centered cosine
  2. `e26_sym`          : Frozen E26 Symmetric (P_q=P_k, 512D)
  3. `e26_dir_cal`      : Frozen E26 Directed-Calibrated (bounded skew <= 0.03)
  4. `e26_compat`       : Frozen E26 Full Directed (skew_alpha = 0.149)
  5. `union_g2_e26sym`  : Budget-matched deduplicated merge of G2 z_op + E26 Sym
  6. `union_g2_e26dircal`: Budget-matched deduplicated merge of G2 z_op + E26 Dir-Cal
  7. `union_g2_e26full` : Budget-matched deduplicated merge of G2 z_op + E26 Full
  8. `union_g2_sym_dircal`: 3-way budget-matched merge of G2 z_op + E26 Sym + E26 Dir-Cal

Strict Anti-Leakage Invariants:
  - ZERO Task ID, ZERO Layout ID, ZERO Query future frames, ZERO GT action inputs in retrieval.
  - V100 bank is 100% train-only (210,701 segments); strictly excludes self-episode and
    overlapping windows (`|dt| < 16`).
  - Actions/proprio are used EXCLUSIVELY for offline recall & oracle diagnostics.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_torch_save, atomic_write_json
from e23 import E23_CACHE_DIR
from e23.audit_and_cache import CAL_SPLIT_PATH
from e24_c.audit_and_diagnostics import classify_gripper_phase
from e25 import E25_TABLES_DIR
from e25.phase_a_retrieval import (
    _centered_unit_vecs,
    _topk_matmul_zero_meta,
    load_action_stats_and_all_actions,
    load_shared_segment_context,
)
from e25.phase_b_eval import _paired_bootstrap_diff
from e26.eval_offline import _load_all_proprio_geometry_for_eval, encode_e26_embeddings
from e26.model import load_e26_scorer

from . import (
    E26_CACHE_DIR,
    E26_MODELS_DIR,
    E27_PHASE_A_DIR,
    LOCAL_WINDOW_LEN,
    OP_DIM,
)

BASE_RETRIEVERS = ("g2_zop_cos", "e26_sym", "e26_dir_cal", "e26_compat")
BUDGETS = (64, 128)
ORACLE_CURVE_KS = (1, 8, 32, 64, 128, 256)

DISPLAY_NAMES: Dict[str, str] = {
    "g2_zop_cos": "G2 z_op Cosine",
    "e26_sym": "E26 Sym",
    "e26_dir_cal": "E26 Dir-Cal",
    "e26_compat": "E26 Full (Directed)",
    "union_g2_e26sym": "G2 + E26 Sym (Merged)",
    "union_g2_e26dircal": "G2 + E26 Dir-Cal (Merged)",
    "union_g2_e26full": "G2 + E26 Full (Merged)",
    "union_g2_sym_dircal": "G2 + E26 Sym + Dir-Cal (Merged)",
}


def merge_candidate_lists_exact_budget(
    cand_lists: Sequence[np.ndarray],
    budget: int,
) -> np.ndarray:
    """Interleave and deduplicate candidate lists row-wise to an exact budget `M`.

    Each input has shape `(N, K_src)` with `K_src >= budget`.
    Round-robin interleaving takes rank 0 from each source, then rank 1, etc.,
    preserving top candidates from every source while guaranteeing zero duplicates
    and exact output shape `(N, budget)`.
    """
    n_src = len(cand_lists)
    n_q = int(cand_lists[0].shape[0])
    out = np.empty((n_q, budget), dtype=np.int32)
    # Build interleaved (N, n_src * budget) source array: col c = src (c % n_src), rank (c // n_src)
    stacked = np.stack([arr[:, :budget] for arr in cand_lists], axis=2).reshape(n_q, n_src * budget)
    for i in range(n_q):
        row = stacked[i]
        seen: set[int] = set()
        k = 0
        for val in row.tolist():
            if val not in seen:
                seen.add(val)
                out[i, k] = val
                k += 1
                if k == budget:
                    break
        if k != budget:
            raise RuntimeError(f"Row {i} yielded only {k} < {budget} unique candidates")
    return out


def verify_pool_invariants(
    name: str,
    pool_global: np.ndarray,
    query_global: np.ndarray,
    seg_ep_ids: np.ndarray,
    ep_folds: np.ndarray,
) -> None:
    """Hard invariants: train-only bank, zero self-episode, zero duplicates per row."""
    ret_eps = seg_ep_ids[pool_global]
    q_eps = seg_ep_ids[query_global]
    assert np.all(ep_folds[ret_eps] == "train"), f"[{name}] Non-train clip leaked into pool!"
    assert np.all(ret_eps != q_eps[:, None]), f"[{name}] Self-episode clip leaked into pool!"
    # Spot-check & exact uniqueness check (sorted diff > 0)
    s_arr = np.sort(pool_global, axis=1)
    assert np.all(s_arr[:, 1:] > s_arr[:, :-1]), f"[{name}] Duplicate candidates found in pool!"


@torch.inference_mode()
def evaluate_candidate_pool_metrics(
    *,
    name: str,
    pool_global: np.ndarray,
    query_global: np.ndarray,
    ctx: Dict[str, Any],
    a10_seg: np.ndarray,
    a7_seg: np.ndarray,
    phi_seg: np.ndarray,
    grip_phase: np.ndarray,
    prop_eval: Dict[str, np.ndarray],
    seg_v0_unit: torch.Tensor,
    oracle_global_top8: np.ndarray,
    device: torch.device,
    chunk_size: int = 512,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Compute exact recall, oracle MAE10, hard-negative ratio, and cross-task/layout coverage."""
    n_q, M = pool_global.shape
    seg_ep_ids = ctx["seg_ep_ids"]
    ep_tasks = ctx["ep_tasks"]
    ep_layouts = ctx["ep_layouts"]
    uniq_tasks = sorted(set(ep_tasks.tolist()))
    t_map = {t: i for i, t in enumerate(uniq_tasks)}
    ep_task_ids = np.array([t_map[t] for t in ep_tasks], dtype=np.int64)

    # Precompute 3D net motion direction for HN2
    net_dp_all = a7_seg[:, :, :3].sum(axis=1)  # (N_all, 3)
    mag_all = np.linalg.norm(net_dp_all, axis=-1).astype(np.float32)
    dir_all = (net_dp_all / np.maximum(mag_all[:, None], 1e-6)).astype(np.float32)

    # Move bank-level compact vectors to GPU for ultra-fast vectorized evaluation
    phi_gpu = torch.from_numpy(phi_seg).to(device=device, dtype=torch.float32)
    a10_gpu = torch.from_numpy(a10_seg.reshape(len(a10_seg), -1)).to(device=device, dtype=torch.float16)
    v0_gpu = seg_v0_unit.to(device=device, dtype=torch.float16)
    gp_gpu = torch.from_numpy(grip_phase).to(device=device, dtype=torch.int64)
    ct_gpu = torch.from_numpy(prop_eval["contact_state"]).to(device=device, dtype=torch.int64)
    ez_gpu = torch.from_numpy(prop_eval["ee_z"]).to(device=device, dtype=torch.float32)
    ori_gpu = torch.from_numpy(prop_eval["ee_ori"]).to(device=device, dtype=torch.float32)
    dir_gpu = torch.from_numpy(dir_all).to(device=device, dtype=torch.float32)
    mag_gpu = torch.from_numpy(mag_all).to(device=device, dtype=torch.float32)
    tid_gpu = torch.from_numpy(ep_task_ids[seg_ep_ids]).to(device=device, dtype=torch.int64)
    lay_gpu = torch.from_numpy(ep_layouts[seg_ep_ids]).to(device=device, dtype=torch.int64)

    # Per-query arrays for exact aggregation and paired bootstrap
    top1_mae10 = np.empty(n_q, dtype=np.float32)
    oracle_mae10 = np.empty(n_q, dtype=np.float32)
    oracle_top8_mae10 = np.empty(n_q, dtype=np.float32)
    oracle_dact = np.empty(n_q, dtype=np.float32)
    oracle_compat_mae10 = np.empty(n_q, dtype=np.float32)
    xlt_oracle_mae10 = np.empty(n_q, dtype=np.float32)
    xlt_has_any = np.empty(n_q, dtype=np.bool_)

    rec_dact_010 = np.empty(n_q, dtype=np.float32)
    rec_dact_025 = np.empty(n_q, dtype=np.float32)
    rec_compat_strict = np.empty(n_q, dtype=np.float32)
    rec_compat_fine = np.empty(n_q, dtype=np.float32)
    rec_xlt_compat_strict = np.empty(n_q, dtype=np.float32)
    rec_xlt_compat_fine = np.empty(n_q, dtype=np.float32)
    rec_glob_ora1 = np.empty(n_q, dtype=np.float32)
    rec_glob_ora8 = np.empty(n_q, dtype=np.float32)

    # Pool composition accumulators (per query)
    frac_dact_010 = np.empty(n_q, dtype=np.float32)
    frac_dact_010_030 = np.empty(n_q, dtype=np.float32)
    frac_dact_ge_030 = np.empty(n_q, dtype=np.float32)
    frac_hn1 = np.empty(n_q, dtype=np.float32)
    frac_hn1_soft = np.empty(n_q, dtype=np.float32)
    frac_hn2 = np.empty(n_q, dtype=np.float32)
    frac_hn3 = np.empty(n_q, dtype=np.float32)
    frac_ct_mis = np.empty(n_q, dtype=np.float32)
    frac_any_hn = np.empty(n_q, dtype=np.float32)
    frac_xtask = np.empty(n_q, dtype=np.float32)
    frac_xlayout = np.empty(n_q, dtype=np.float32)
    frac_xlt = np.empty(n_q, dtype=np.float32)

    for s in range(0, n_q, chunk_size):
        e = min(s + chunk_size, n_q)
        qg = torch.from_numpy(query_global[s:e]).to(device=device, dtype=torch.long)
        pg = torch.from_numpy(pool_global[s:e]).to(device=device, dtype=torch.long)  # (B, M)
        B = e - s

        # MAE10: (B, M)
        aq = a10_gpu[qg].float()[:, None, :]  # (B, 1, 160)
        ap = a10_gpu[pg].float()  # (B, M, 160)
        mae10 = (aq - ap).abs().mean(dim=-1)  # (B, M)

        # D_act: (B, M)
        pq = phi_gpu[qg][:, None, :]  # (B, 1, 112)
        pp = phi_gpu[pg]  # (B, M, 112)
        dact = torch.linalg.norm(pq - pp, dim=-1)  # (B, M)

        # Scene similarity v0, phase, contact, geometry, motion dir
        v0c = (v0_gpu[qg].float()[:, None, :] * v0_gpu[pg].float()).sum(dim=-1)  # (B, M)
        same_gp = gp_gpu[qg][:, None] == gp_gpu[pg]
        same_ct = ct_gpu[qg][:, None] == ct_gpu[pg]
        dz = (ez_gpu[qg][:, None] - ez_gpu[pg]).abs()
        oric = (ori_gpu[qg][:, None, :] * ori_gpu[pg]).sum(dim=-1)
        geo_ok = (dz <= 0.12) & (oric >= 0.80)

        dirc = (dir_gpu[qg][:, None, :] * dir_gpu[pg]).sum(dim=-1)
        both_mov = (mag_gpu[qg][:, None] > 0.08) & (mag_gpu[pg] > 0.08)

        xtask = tid_gpu[qg][:, None] != tid_gpu[pg]
        xlayout = lay_gpu[qg][:, None] != lay_gpu[pg]
        xlt = xtask & xlayout

        compat_strict = (dact <= 0.45) & same_gp & same_ct & geo_ok
        compat_fine = (dact <= 0.15) & same_gp & same_ct & geo_ok

        # Hard negatives inside Top-M
        hn1 = (v0c >= 0.85) & ((dact >= 0.65) | (~same_gp))
        hn1_soft = (v0c >= 0.85) & ((dact >= 0.30) | (~same_ct))
        hn2 = (v0c >= 0.70) & both_mov & (dirc <= -0.10)
        hn3 = (dact <= 0.50) & ((~same_gp) | (~same_ct) | (~geo_ok))
        any_hn = hn1 | hn2 | hn3

        top1_mae10[s:e] = mae10[:, 0].cpu().numpy()
        oracle_mae10[s:e] = mae10.min(dim=1).values.cpu().numpy()
        k8 = min(8, M)
        oracle_top8_mae10[s:e] = torch.topk(mae10, k=k8, dim=1, largest=False).values.mean(dim=1).cpu().numpy()
        oracle_dact[s:e] = dact.min(dim=1).values.cpu().numpy()

        # Best MAE10 among strictly compatible (same_ct & geo_ok); fallback to best overall if none
        comp_mask = same_gp & same_ct & geo_ok
        comp_mae = torch.where(comp_mask, mae10, torch.full_like(mae10, 1e6))
        has_comp = comp_mask.any(dim=1)
        ora_comp = torch.where(has_comp, comp_mae.min(dim=1).values, mae10.min(dim=1).values)
        oracle_compat_mae10[s:e] = ora_comp.cpu().numpy()

        # Best MAE10 among cross-task + cross-layout candidates
        xlt_mae = torch.where(xlt, mae10, torch.full_like(mae10, 1e6))
        has_xlt_b = xlt.any(dim=1)
        xlt_has_any[s:e] = has_xlt_b.cpu().numpy()
        xlt_oracle_mae10[s:e] = torch.where(has_xlt_b, xlt_mae.min(dim=1).values, torch.full_like(ora_comp, float("nan"))).cpu().numpy()

        rec_dact_010[s:e] = (dact < 0.10).any(dim=1).float().cpu().numpy()
        rec_dact_025[s:e] = (dact <= 0.25).any(dim=1).float().cpu().numpy()
        rec_compat_strict[s:e] = compat_strict.any(dim=1).float().cpu().numpy()
        rec_compat_fine[s:e] = compat_fine.any(dim=1).float().cpu().numpy()
        rec_xlt_compat_strict[s:e] = (xlt & compat_strict).any(dim=1).float().cpu().numpy()
        rec_xlt_compat_fine[s:e] = (xlt & compat_fine).any(dim=1).float().cpu().numpy()

        # Global Oracle Action Top-1 / Top-8 recall
        og = torch.from_numpy(oracle_global_top8[s:e]).to(device=device, dtype=torch.long)  # (B, 8)
        rec_glob_ora1[s:e] = (pg == og[:, 0:1]).any(dim=1).float().cpu().numpy()
        # Any of global Oracle Top-8 present in pool
        in_top8 = (pg[:, :, None] == og[:, None, :]).any(dim=2).any(dim=1)
        rec_glob_ora8[s:e] = in_top8.float().cpu().numpy()

        frac_dact_010[s:e] = (dact < 0.10).float().mean(dim=1).cpu().numpy()
        frac_dact_010_030[s:e] = ((dact >= 0.10) & (dact < 0.30)).float().mean(dim=1).cpu().numpy()
        frac_dact_ge_030[s:e] = (dact >= 0.30).float().mean(dim=1).cpu().numpy()
        frac_hn1[s:e] = hn1.float().mean(dim=1).cpu().numpy()
        frac_hn1_soft[s:e] = hn1_soft.float().mean(dim=1).cpu().numpy()
        frac_hn2[s:e] = hn2.float().mean(dim=1).cpu().numpy()
        frac_hn3[s:e] = hn3.float().mean(dim=1).cpu().numpy()
        frac_ct_mis[s:e] = (~same_ct).float().mean(dim=1).cpu().numpy()
        frac_any_hn[s:e] = any_hn.float().mean(dim=1).cpu().numpy()
        frac_xtask[s:e] = xtask.float().mean(dim=1).cpu().numpy()
        frac_xlayout[s:e] = xlayout.float().mean(dim=1).cpu().numpy()
        frac_xlt[s:e] = xlt.float().mean(dim=1).cpu().numpy()

    xlt_valid_mae = xlt_oracle_mae10[xlt_has_any]
    summary = {
        "name": name,
        "display_name": DISPLAY_NAMES.get(name, name),
        "budget_M": int(M),
        "num_queries": int(n_q),
        "top1_mae10": round(float(top1_mae10.mean()), 6),
        "oracle_mae10": round(float(oracle_mae10.mean()), 6),
        "oracle_top8_mae10": round(float(oracle_top8_mae10.mean()), 6),
        "oracle_dact": round(float(oracle_dact.mean()), 5),
        "oracle_compat_mae10": round(float(oracle_compat_mae10.mean()), 6),
        "xlt_oracle_mae10": round(float(np.mean(xlt_valid_mae)), 6) if len(xlt_valid_mae) > 0 else float("nan"),
        "recall_dact_lt_010_pct": round(100.0 * float(rec_dact_010.mean()), 2),
        "recall_dact_le_025_pct": round(100.0 * float(rec_dact_025.mean()), 2),
        "recall_compat_strict_pct": round(100.0 * float(rec_compat_strict.mean()), 2),
        "recall_compat_fine_pct": round(100.0 * float(rec_compat_fine.mean()), 2),
        "recall_xlt_compat_strict_pct": round(100.0 * float(rec_xlt_compat_strict.mean()), 2),
        "recall_xlt_compat_fine_pct": round(100.0 * float(rec_xlt_compat_fine.mean()), 2),
        "recall_global_oracle_top1_pct": round(100.0 * float(rec_glob_ora1.mean()), 2),
        "recall_global_oracle_top8_pct": round(100.0 * float(rec_glob_ora8.mean()), 2),
        "pool_frac_dact_lt_010_pct": round(100.0 * float(frac_dact_010.mean()), 2),
        "pool_frac_dact_010_030_pct": round(100.0 * float(frac_dact_010_030.mean()), 2),
        "pool_frac_dact_ge_030_pct": round(100.0 * float(frac_dact_ge_030.mean()), 2),
        "hn1_same_scene_diff_op_pct": round(100.0 * float(frac_hn1.mean()), 3),
        "hn1_soft_same_scene_pct": round(100.0 * float(frac_hn1_soft.mean()), 3),
        "hn2_vis_sim_opp_dir_pct": round(100.0 * float(frac_hn2.mean()), 3),
        "hn3_act_sim_geo_conflict_pct": round(100.0 * float(frac_hn3.mean()), 2),
        "contact_mismatch_pct": round(100.0 * float(frac_ct_mis.mean()), 2),
        "any_hard_neg_pct": round(100.0 * float(frac_any_hn.mean()), 2),
        "xtask_cand_pct": round(100.0 * float(frac_xtask.mean()), 2),
        "xlayout_cand_pct": round(100.0 * float(frac_xlayout.mean()), 2),
        "xlt_cand_pct": round(100.0 * float(frac_xlt.mean()), 2),
        "xlt_query_cov_pct": round(100.0 * float(xlt_has_any.mean()), 2),
    }
    per_query = {
        "oracle_mae10": oracle_mae10,
        "oracle_top8_mae10": oracle_top8_mae10,
        "oracle_dact": oracle_dact,
        "oracle_compat_mae10": oracle_compat_mae10,
        "rec_dact_010": rec_dact_010,
        "rec_compat_fine": rec_compat_fine,
        "rec_glob_ora1": rec_glob_ora1,
        "rec_glob_ora8": rec_glob_ora8,
        "frac_any_hn": frac_any_hn,
        "frac_hn3": frac_hn3,
    }
    return summary, per_query


def _compute_overlap_rate(pool_a: np.ndarray, pool_b: np.ndarray) -> float:
    """Mean Jaccard / overlap fraction `|A ∩ B| / M` across queries."""
    n_q, M = pool_a.shape
    ov = 0.0
    for i in range(n_q):
        ov += len(set(pool_a[i].tolist()) & set(pool_b[i].tolist())) / float(M)
    return ov / max(n_q, 1)


@torch.inference_mode()
def run_phase_a_recall(
    device: torch.device = torch.device("cuda"),
    force: bool = False,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    E27_PHASE_A_DIR.mkdir(parents=True, exist_ok=True)
    res_json = E27_PHASE_A_DIR / "phase_a_recall_diagnostics.json"
    cache_pt = E27_PHASE_A_DIR / "coarse_candidates_top128.pt"

    ctx = load_shared_segment_context()
    train_idx = ctx["train_global_seg_idx"]
    target_idx = ctx["target_global_seg_idx"]
    s5_idx = ctx["s5_global_seg_idx"]
    val_idx = ctx["val_global_seg_idx"]
    seg_ep_ids = ctx["seg_ep_ids"]
    anchor_steps = ctx["anchor_steps"]
    ep_folds = ctx["ep_folds"]

    cal_split = json.loads(CAL_SPLIT_PATH.read_text())
    cal_val_eps_set = set(int(e) for e in cal_split["cal_val_episode_indices"])
    cal_train_eps_set = set(int(e) for e in cal_split["cal_train_episode_indices"])

    # Locate S5_cal_val and Val row positions inside target_idx
    n_s5 = len(s5_idx)
    n_val = len(val_idx)
    assert len(target_idx) == n_s5 + n_val
    assert np.array_equal(target_idx[:n_s5], s5_idx)
    assert np.array_equal(target_idx[n_s5:], val_idx)
    tgt_eps = seg_ep_ids[target_idx]
    cal_val_rows = np.flatnonzero(np.array([int(e) in cal_val_eps_set for e in tgt_eps[:n_s5]], dtype=bool))
    cal_train_rows = np.flatnonzero(np.array([int(e) in cal_train_eps_set for e in tgt_eps[:n_s5]], dtype=bool))
    val_rows = np.arange(n_s5, n_s5 + n_val, dtype=np.int64)
    print(
        f"[E27 Phase A] V100 bank={len(train_idx):,} | S5_cal_train={len(cal_train_rows):,} "
        f"| S5_cal_val={len(cal_val_rows):,} | Val={len(val_rows):,}",
        flush=True,
    )

    # Load frozen representations
    g2_mem_b = torch.load(E23_CACHE_DIR / "e19_g2_mem_b_fp16.pt", map_location="cpu", weights_only=False)["mem_b"]
    pca_cache = torch.load(E26_CACHE_DIR / "v100_zop_pca512.pt", map_location="cpu", weights_only=False)
    x512_all = pca_cache["x512_all_fp16"]

    # Retrieve exact Top-256 for all 4 frozen base retrievers
    top256_idx: Dict[str, np.ndarray] = {}
    top256_score: Dict[str, np.ndarray] = {}

    t_r = time.monotonic()
    bk_g2, tg_g2, _ = _centered_unit_vecs(g2_mem_b[:, :, :OP_DIM], train_idx, target_idx, center=True)
    g2_g, g2_s = _topk_matmul_zero_meta(
        q_mat=tg_g2,
        k_bank=bk_g2,
        train_global_seg_idx=train_idx,
        target_global_seg_idx=target_idx,
        seg_ep_ids=seg_ep_ids,
        anchor_steps=anchor_steps,
        device=device,
        top_k=256,
    )
    top256_idx["g2_zop_cos"] = g2_g
    top256_score["g2_zop_cos"] = g2_s
    print(f"[E27 Phase A] Retrieved Top-256 g2_zop_cos in {time.monotonic()-t_r:.1f}s", flush=True)

    for rk in ("e26_sym", "e26_dir_cal", "e26_compat"):
        t_k = time.monotonic()
        model, _ = load_e26_scorer(E26_MODELS_DIR / rk / "best.pt", device=device)
        _, _, bk_qr, bk_kr = encode_e26_embeddings(model, x512_all, train_idx, device=device)
        _, _, tg_qr, _ = encode_e26_embeddings(model, x512_all, target_idx, device=device)
        rg, rs = _topk_matmul_zero_meta(
            q_mat=tg_qr,
            k_bank=bk_kr,
            train_global_seg_idx=train_idx,
            target_global_seg_idx=target_idx,
            seg_ep_ids=seg_ep_ids,
            anchor_steps=anchor_steps,
            device=device,
            top_k=256,
        )
        top256_idx[rk] = rg
        top256_score[rk] = rs
        del model, bk_qr, bk_kr, tg_qr
        torch.cuda.empty_cache()
        print(f"[E27 Phase A] Retrieved Top-256 {rk:<12s} in {time.monotonic()-t_k:.1f}s", flush=True)

    # Load offline evaluation ground truth (NEVER used in retrieval)
    _, a10_seg, a7_seg, phi_seg = load_action_stats_and_all_actions(ctx)
    grip_phase = classify_gripper_phase(a7_seg[:, :, 6])
    prop_eval = _load_all_proprio_geometry_for_eval(ctx, grip_phase)
    seg_v0 = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)["seg_v0"]
    seg_v0_unit = F.normalize(seg_v0.float().reshape(len(seg_v0), -1), dim=-1)

    # Load global Oracle Action Top-8 table from E25
    ora_tbl = torch.load(E25_TABLES_DIR / "oracle_action_top8.pt", map_location="cpu", weights_only=False)
    oracle_target_top8 = np.concatenate(
        [ora_tbl["ep_seg_map"][int(ep)] for ep in ctx["target_eps"].tolist()], axis=0
    ).astype(np.int64)
    assert len(oracle_target_top8) == len(target_idx)

    # Build exact budget-matched candidate sets for M in {64, 128}
    all_methods = (
        "g2_zop_cos",
        "e26_sym",
        "e26_dir_cal",
        "e26_compat",
        "union_g2_e26sym",
        "union_g2_e26dircal",
        "union_g2_e26full",
        "union_g2_sym_dircal",
    )
    pools_by_budget: Dict[int, Dict[str, np.ndarray]] = {M: {} for M in BUDGETS}
    for M in BUDGETS:
        for mk in BASE_RETRIEVERS:
            pools_by_budget[M][mk] = top256_idx[mk][:, :M].copy()
        pools_by_budget[M]["union_g2_e26sym"] = merge_candidate_lists_exact_budget(
            [top256_idx["g2_zop_cos"], top256_idx["e26_sym"]], M
        )
        pools_by_budget[M]["union_g2_e26dircal"] = merge_candidate_lists_exact_budget(
            [top256_idx["g2_zop_cos"], top256_idx["e26_dir_cal"]], M
        )
        pools_by_budget[M]["union_g2_e26full"] = merge_candidate_lists_exact_budget(
            [top256_idx["g2_zop_cos"], top256_idx["e26_compat"]], M
        )
        pools_by_budget[M]["union_g2_sym_dircal"] = merge_candidate_lists_exact_budget(
            [top256_idx["g2_zop_cos"], top256_idx["e26_sym"], top256_idx["e26_dir_cal"]], M
        )
        for mk in all_methods:
            verify_pool_invariants(f"{mk}_M{M}", pools_by_budget[M][mk], target_idx, seg_ep_ids, ep_folds)

    # Overlap diagnostics on Val
    overlap_stats: Dict[str, Dict[str, float]] = {}
    for M in BUDGETS:
        overlap_stats[f"M{M}"] = {
            "g2_vs_e26_sym": round(100.0 * _compute_overlap_rate(pools_by_budget[M]["g2_zop_cos"][val_rows], pools_by_budget[M]["e26_sym"][val_rows]), 2),
            "g2_vs_e26_dir_cal": round(100.0 * _compute_overlap_rate(pools_by_budget[M]["g2_zop_cos"][val_rows], pools_by_budget[M]["e26_dir_cal"][val_rows]), 2),
            "g2_vs_e26_compat": round(100.0 * _compute_overlap_rate(pools_by_budget[M]["g2_zop_cos"][val_rows], pools_by_budget[M]["e26_compat"][val_rows]), 2),
            "e26_sym_vs_dir_cal": round(100.0 * _compute_overlap_rate(pools_by_budget[M]["e26_sym"][val_rows], pools_by_budget[M]["e26_dir_cal"][val_rows]), 2),
        }

    # Evaluate Oracle@K curve on Val for base retrievers across K in {1, 8, 32, 64, 128, 256}
    oracle_curve_val: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for mk in BASE_RETRIEVERS:
        oracle_curve_val[mk] = {}
        for K in ORACLE_CURVE_KS:
            s_k, _ = evaluate_candidate_pool_metrics(
                name=mk,
                pool_global=top256_idx[mk][val_rows, :K],
                query_global=target_idx[val_rows],
                ctx=ctx,
                a10_seg=a10_seg,
                a7_seg=a7_seg,
                phi_seg=phi_seg,
                grip_phase=grip_phase,
                prop_eval=prop_eval,
                seg_v0_unit=seg_v0_unit,
                oracle_global_top8=oracle_target_top8[val_rows],
                device=device,
            )
            oracle_curve_val[mk][f"K{K}"] = {
                "oracle_mae10": s_k["oracle_mae10"],
                "oracle_top8_mae10": s_k["oracle_top8_mae10"],
                "oracle_compat_mae10": s_k["oracle_compat_mae10"],
                "xlt_oracle_mae10": s_k["xlt_oracle_mae10"],
                "oracle_dact": s_k["oracle_dact"],
                "recall_dact_lt_010_pct": s_k["recall_dact_lt_010_pct"],
                "recall_compat_fine_pct": s_k["recall_compat_fine_pct"],
                "recall_global_oracle_top1_pct": s_k["recall_global_oracle_top1_pct"],
            }

    # Evaluate all 8 recall schemes on S5_cal_val (for unbiased selection) & Val (for full reporting)
    s5_cal_val_res: Dict[str, Dict[str, Any]] = {}
    val_res: Dict[str, Dict[str, Any]] = {}
    val_per_q: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

    for M in BUDGETS:
        mkey = f"M{M}"
        s5_cal_val_res[mkey] = {}
        val_res[mkey] = {}
        val_per_q[mkey] = {}
        print(f"\n=== [E27 Phase A] Candidate Recall Diagnostics (Budget M={M}) ===", flush=True)
        for mk in all_methods:
            s_cv, _ = evaluate_candidate_pool_metrics(
                name=mk,
                pool_global=pools_by_budget[M][mk][cal_val_rows],
                query_global=target_idx[cal_val_rows],
                ctx=ctx,
                a10_seg=a10_seg,
                a7_seg=a7_seg,
                phi_seg=phi_seg,
                grip_phase=grip_phase,
                prop_eval=prop_eval,
                seg_v0_unit=seg_v0_unit,
                oracle_global_top8=oracle_target_top8[cal_val_rows],
                device=device,
            )
            s_va, pq_va = evaluate_candidate_pool_metrics(
                name=mk,
                pool_global=pools_by_budget[M][mk][val_rows],
                query_global=target_idx[val_rows],
                ctx=ctx,
                a10_seg=a10_seg,
                a7_seg=a7_seg,
                phi_seg=phi_seg,
                grip_phase=grip_phase,
                prop_eval=prop_eval,
                seg_v0_unit=seg_v0_unit,
                oracle_global_top8=oracle_target_top8[val_rows],
                device=device,
            )
            s5_cal_val_res[mkey][mk] = s_cv
            val_res[mkey][mk] = s_va
            val_per_q[mkey][mk] = pq_va
            print(
                f"  [{mkey}] {mk:<20s} | Val OraMAE10={s_va['oracle_mae10']:.5f} (T8={s_va['oracle_top8_mae10']:.5f}, "
                f"Comp={s_va['oracle_compat_mae10']:.5f}, XLT={s_va['xlt_oracle_mae10']:.5f}) "
                f"| Rec(D<0.1)={s_va['recall_dact_lt_010_pct']:.2f}% Rec(FineComp)={s_va['recall_compat_fine_pct']:.2f}% "
                f"| Rec(GO1)={s_va['recall_global_oracle_top1_pct']:.2f}% "
                f"| HN3={s_va['hn3_act_sim_geo_conflict_pct']:.2f}% XLT%={s_va['xlt_cand_pct']:.1f}%",
                flush=True,
            )

    # Paired bootstrap 95% CIs on Val vs g2_zop_cos
    paired_boot: Dict[str, Dict[str, Any]] = {}
    for M in BUDGETS:
        mkey = f"M{M}"
        paired_boot[mkey] = {}
        for mk in all_methods:
            if mk == "g2_zop_cos":
                continue
            paired_boot[mkey][f"{mk}_vs_g2"] = {
                metric: _paired_bootstrap_diff(
                    val_per_q[mkey]["g2_zop_cos"][metric],
                    val_per_q[mkey][mk][metric],
                    n_boot=2000,
                    seed=27042,
                )
                for metric in (
                    "oracle_mae10",
                    "oracle_top8_mae10",
                    "oracle_compat_mae10",
                    "oracle_dact",
                    "rec_dact_010",
                    "rec_compat_fine",
                    "rec_glob_ora1",
                    "frac_any_hn",
                )
            }

    # Unbiased coarse-recall selection strictly on S5_cal_val (lowest oracle_compat_mae10 & oracle_mae10)
    best_by_budget: Dict[str, str] = {}
    for M in BUDGETS:
        mkey = f"M{M}"
        best_mk = min(
            all_methods,
            key=lambda k: (
                s5_cal_val_res[mkey][k]["oracle_compat_mae10"],
                s5_cal_val_res[mkey][k]["oracle_mae10"],
            ),
        )
        best_by_budget[mkey] = best_mk
    print(f"\n[E27 Phase A] Best recall on S5_cal_val (zero Val leakage): {best_by_budget}", flush=True)

    # Save cached coarse candidate pools for Phase B & Phase C
    cache_payload = {
        "experiment": "e27_phase_a",
        "target_global_seg_idx": target_idx.astype(np.int32),
        "cal_train_rows": cal_train_rows.astype(np.int32),
        "cal_val_rows": cal_val_rows.astype(np.int32),
        "val_rows": val_rows.astype(np.int32),
        "best_by_budget_s5_cal_val": best_by_budget,
        "top128_base_idx": {mk: top256_idx[mk][:, :128].astype(np.int32) for mk in BASE_RETRIEVERS},
        "top128_base_score": {mk: top256_score[mk][:, :128].astype(np.float32) for mk in BASE_RETRIEVERS},
        "pools_M64": {mk: pools_by_budget[64][mk].astype(np.int32) for mk in all_methods},
        "pools_M128": {mk: pools_by_budget[128][mk].astype(np.int32) for mk in all_methods},
    }
    atomic_torch_save(cache_payload, cache_pt)

    full_results = {
        "experiment": "e27_phase_a_recall",
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "v100_bank_segments": int(len(train_idx)),
        "s5_cal_val_queries": int(len(cal_val_rows)),
        "val_queries": int(len(val_rows)),
        "overlap_val_pct": overlap_stats,
        "oracle_curve_val": oracle_curve_val,
        "s5_cal_val": s5_cal_val_res,
        "val": val_res,
        "val_paired_bootstrap": paired_boot,
        "best_by_budget_s5_cal_val": best_by_budget,
    }
    atomic_write_json(full_results, res_json)

    # Save compact CSV summary
    csv_path = E27_PHASE_A_DIR / "phase_a_recall_summary.csv"
    cols = [
        "budget_M",
        "name",
        "display_name",
        "top1_mae10",
        "oracle_mae10",
        "oracle_top8_mae10",
        "oracle_compat_mae10",
        "xlt_oracle_mae10",
        "oracle_dact",
        "recall_dact_lt_010_pct",
        "recall_dact_le_025_pct",
        "recall_compat_strict_pct",
        "recall_compat_fine_pct",
        "recall_xlt_compat_fine_pct",
        "recall_global_oracle_top1_pct",
        "recall_global_oracle_top8_pct",
        "pool_frac_dact_lt_010_pct",
        "hn1_same_scene_diff_op_pct",
        "hn2_vis_sim_opp_dir_pct",
        "hn3_act_sim_geo_conflict_pct",
        "contact_mismatch_pct",
        "any_hard_neg_pct",
        "xtask_cand_pct",
        "xlayout_cand_pct",
        "xlt_cand_pct",
        "xlt_query_cov_pct",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for M in BUDGETS:
            for mk in all_methods:
                row = val_res[f"M{M}"][mk]
                w.writerow({c: row[c] for c in cols})

    print(f"[E27 Phase A] Finished in {full_results['elapsed_sec']}s -> {res_json}", flush=True)
    return full_results


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_phase_a_recall(device=dev, force=True)
