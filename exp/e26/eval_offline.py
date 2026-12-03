"""E26 Unified 210,701-Bank Offline Retrieval & Comprehensive Evaluation Suite.

Evaluates ALL 5 core comparison methods + 7 controlled E26 ablations over the EXACT SAME
210,701 V100 train-only candidate bank and 23,390 independent held-out Val queries:
  Core 5:
    1. G2 Cosine (E25 Baseline, 3072D)
    2. G2 z_op Cosine (1536D)
    3. E19 Raw Q/K (A <- B)
    4. E26 Compatibility Score (Full)
    5. Oracle Action Matching (Diagnostic Upper Bound)
  Ablations & Controls:
    6. E26 No-Reuse (lam_reuse=0)
    7. E26 Action-Only Ranking
    8. E26 No-Reg (lam_reg=0)
    9. E26 Symmetric (P_q=P_k, no skew)
   10. E26 High-Reuse (lam_reuse=1.0)
   11. E26 Reversed (B <- A)
   12. E26 Symmetrized (0.5*(s(A<-B) + s(B<-A)))

Strict Anti-Leakage Invariants:
  - ZERO Task ID, ZERO Layout ID, ZERO Query future frames, ZERO proprio/action inputs at retrieval.
  - Strictly excludes self-episode AND overlapping windows (`|dt| < 16`) AND val/test bank clips.
  - Val actions & proprio are used EXCLUSIVELY for offline evaluation and Oracle upper bound.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_write_json
from e20 import DENSE_CACHE_DIR, E5_CACHE_DIR
from e23 import E23_CACHE_DIR
from e24_c.audit_and_diagnostics import GRIP_PHASES, classify_gripper_phase
from e25 import E25_TABLES_DIR
from e25.audit import load_e19_reuse_heads_and_predictor
from e25.phase_a_retrieval import (
    _pack_ep_maps,
    _topk_matmul_zero_meta,
    _verify_table_invariants,
    compute_reuse_qk_embeddings,
    load_action_stats_and_all_actions,
    load_shared_segment_context,
)
from e25.phase_b_eval import (
    _compute_effective_rank,
    _compute_norm_mae7,
    _eval_forward_pred_mse_per_pair,
    _evaluate_split_table_metrics,
    _gather_clip_targets_for_segments,
    _gini,
    _paired_bootstrap_diff,
    _partial_spearman_1d,
    _rowwise_partial_spearman,
    _rowwise_spearman,
    _spearman_1d,
)

from . import (
    ABLATION_METHOD_KEYS,
    ALL_METHOD_KEYS,
    CORE_METHOD_KEYS,
    E24_PHASE_B_DIR,
    E24_TABLES_DIR,
    E26_CACHE_DIR,
    E26_EVAL_DIR,
    E26_MODELS_DIR,
    E26_TABLES_DIR,
    EMBED_DIM,
    G2_FULL_CKPT,
    LOCAL_TOP_K,
    LOCAL_WINDOW_LEN,
    METHOD_DISPLAY_NAMES,
    OP_DIM,
)
from .data import classify_physical_contact_state
from .model import ReuseAlignedCompatibilityScorer, load_e26_scorer

E25_REUSED_KEYS = ("g2_full_cos", "g2_zop_cos", "e19_reuse_qk", "oracle_action")
E26_TRAINED_RUN_KEYS = (
    "e26_compat",
    "e26_dir_cal",
    "e26_no_reuse",
    "e26_action_only",
    "e26_no_reg",
    "e26_sym",
    "e26_high_reuse",
)


@torch.inference_mode()
def encode_e26_embeddings(
    model: ReuseAlignedCompatibilityScorer,
    x512_all: torch.Tensor,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode `(h_q, h_k, q_ret, k_ret)` on CPU fp16 from cached unit PCA-512 features."""
    n = len(indices)
    d_h = model.proj_dim
    d_r = d_h if model.symmetric else (d_h + 2 * model.skew_rank)
    hq_out = torch.empty((n, d_h), dtype=torch.float16)
    hk_out = torch.empty((n, d_h), dtype=torch.float16)
    qr_out = torch.empty((n, d_r), dtype=torch.float16)
    kr_out = torch.empty((n, d_r), dtype=torch.float16)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        xb = x512_all[indices[s:e]].to(device=device, dtype=torch.float32)
        hq, hk = model.project_from_x(xb)
        qr, kr = model.pack_retrieval_vectors(hq, hk)
        hq_out[s:e] = hq.half().cpu()
        hk_out[s:e] = hk.half().cpu()
        qr_out[s:e] = qr.half().cpu()
        kr_out[s:e] = kr.half().cpu()
    return hq_out, hk_out, qr_out, kr_out


@torch.inference_mode()
def build_e26_retrieval_tables(
    *,
    ctx: Dict[str, Any],
    x512_all: torch.Tensor,
    device: torch.device,
    force: bool = False,
) -> Dict[str, Path]:
    """Build exact 210,701-bank Top-8 retrieval tables for all E26 trained models + directional variants."""
    E26_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    train_idx = ctx["train_global_seg_idx"]
    target_idx = ctx["target_global_seg_idx"]
    seg_ep_ids = ctx["seg_ep_ids"]
    anchor_steps = ctx["anchor_steps"]
    ep_folds = ctx["ep_folds"]
    target_eps = ctx["target_eps"]
    mem_lengths = ctx["mem_lengths"]

    table_paths: Dict[str, Path] = {}
    for mk in E25_REUSED_KEYS:
        p = E25_TABLES_DIR / f"{mk}_top8.pt"
        assert p.is_file(), f"Missing E25 baseline table {p}"
        table_paths[mk] = p

    def _save_tbl(mkey: str, top_g: np.ndarray, top_s: np.ndarray, extra_meta: Dict[str, Any]) -> Path:
        _verify_table_invariants(
            method_key=mkey,
            top_global=top_g,
            target_global_seg_idx=target_idx,
            seg_ep_ids=seg_ep_ids,
            anchor_steps=anchor_steps,
            ep_folds=ep_folds,
        )
        ep_seg_map, ep_score_map = _pack_ep_maps(top_g, top_s, target_eps, mem_lengths)
        out_p = E26_TABLES_DIR / f"{mkey}_top8.pt"
        payload = {
            "experiment": "e26",
            "method_key": mkey,
            "display_name": METHOD_DISPLAY_NAMES[mkey],
            "is_core_method": mkey in CORE_METHOD_KEYS,
            "uses_task_id": False,
            "uses_layout_id": False,
            "uses_query_future_frames": False,
            "uses_gt_actions_oracle": False,
            "local_top_k": LOCAL_TOP_K,
            "ep_seg_map": ep_seg_map,
            "ep_score_map": ep_score_map,
            **extra_meta,
        }
        torch.save(payload, out_p)
        return out_p

    for rk in E26_TRAINED_RUN_KEYS:
        out_p = E26_TABLES_DIR / f"{rk}_top8.pt"
        need_rev_sym = rk == "e26_compat"
        need_rev_only = rk == "e26_dir_cal"
        rev_p = E26_TABLES_DIR / f"{rk}_rev_top8.pt"
        sym_p = E26_TABLES_DIR / "e26_compat_sym_top8.pt"
        if (
            (not force)
            and out_p.is_file()
            and ((not need_rev_sym) or (rev_p.is_file() and sym_p.is_file()))
            and ((not need_rev_only) or rev_p.is_file())
        ):
            table_paths[rk] = out_p
            if need_rev_sym:
                table_paths["e26_compat_rev"] = rev_p
                table_paths["e26_compat_sym"] = sym_p
            if need_rev_only:
                table_paths["e26_dir_cal_rev"] = rev_p
            continue

        t0 = time.monotonic()
        model, pl = load_e26_scorer(E26_MODELS_DIR / rk / "best.pt", device=device)
        _, _, bank_qr, bank_kr = encode_e26_embeddings(model, x512_all, train_idx, device=device)
        _, _, tgt_qr, tgt_kr = encode_e26_embeddings(model, x512_all, target_idx, device=device)

        top_g, top_s = _topk_matmul_zero_meta(
            q_mat=tgt_qr,
            k_bank=bank_kr,
            train_global_seg_idx=train_idx,
            target_global_seg_idx=target_idx,
            seg_ep_ids=seg_ep_ids,
            anchor_steps=anchor_steps,
            device=device,
        )
        table_paths[rk] = _save_tbl(
            rk,
            top_g,
            top_s,
            {"direction": "A<-B (R_theta(h_A, h_B))", "best_step": int(pl["best_step"])},
        )
        print(f"[E26 Tables] Built {rk:<18s} over 210,701 bank in {time.monotonic()-t0:.1f}s", flush=True)

        if need_rev_sym or need_rev_only:
            # Reversed direction: score(B <- A) = Q_ret(B) . K_ret(A) = K_ret(A) . Q_ret(B)
            top_g_r, top_s_r = _topk_matmul_zero_meta(
                q_mat=tgt_kr,
                k_bank=bank_qr,
                train_global_seg_idx=train_idx,
                target_global_seg_idx=target_idx,
                seg_ep_ids=seg_ep_ids,
                anchor_steps=anchor_steps,
                device=device,
            )
            table_paths[f"{rk}_rev"] = _save_tbl(
                f"{rk}_rev",
                top_g_r,
                top_s_r,
                {"direction": "B<-A Reversed (R_theta(h_B, h_A))"},
            )
        if need_rev_sym:
            # Symmetrized: 0.5 * (s(A<-B) + s(B<-A))
            top_g_s, top_s_s = _topk_matmul_zero_meta(
                q_mat=tgt_qr,
                k_bank=bank_kr,
                q_mat_rev=tgt_kr,
                k_bank_rev=bank_qr,
                sym_avg=True,
                train_global_seg_idx=train_idx,
                target_global_seg_idx=target_idx,
                seg_ep_ids=seg_ep_ids,
                anchor_steps=anchor_steps,
                device=device,
            )
            table_paths["e26_compat_sym"] = _save_tbl(
                "e26_compat_sym",
                top_g_s,
                top_s_s,
                {"direction": "0.5*(s(A<-B) + s(B<-A))"},
            )
            print("[E26 Tables] Built e26_compat_rev and e26_compat_sym", flush=True)

    return table_paths


def _load_all_proprio_geometry_for_eval(ctx: Dict[str, Any], grip_phase: np.ndarray) -> Dict[str, np.ndarray]:
    """Offline evaluation ONLY: extract contact state & EE interaction geometry for all segments."""
    proprio = np.load(E5_CACHE_DIR / "proprio_11d.npy", mmap_mode="r")
    act_off = np.load(E5_CACHE_DIR / "action_offsets.npy", allow_pickle=False).astype(np.int64)
    seg_ep_ids = ctx["seg_ep_ids"]
    mem_steps = ctx["anchor_steps"].astype(np.int64)
    ep_lens = ctx["ep_lengths"].astype(np.int64)
    n_seg = len(seg_ep_ids)

    ee_z = np.empty(n_seg, dtype=np.float32)
    ee_ori = np.empty((n_seg, 6), dtype=np.float32)
    gw_s = np.empty(n_seg, dtype=np.float32)
    gw_m = np.empty(n_seg, dtype=np.float32)
    gw_e = np.empty(n_seg, dtype=np.float32)

    for s in range(0, n_seg, 16384):
        e = min(s + 16384, n_seg)
        eps = seg_ep_ids[s:e]
        st = mem_steps[s:e]
        el = ep_lens[eps]
        ps = proprio[act_off[eps] + st]
        pm = proprio[act_off[eps] + np.minimum(st + 8, np.maximum(el - 1, 0))]
        pe = proprio[act_off[eps] + np.minimum(st + LOCAL_WINDOW_LEN - 1, np.maximum(el - 1, 0))]
        ee_z[s:e] = ps[:, 2]
        ori = ps[:, 3:9]
        ee_ori[s:e] = ori / np.maximum(np.linalg.norm(ori, axis=-1, keepdims=True), 1e-6)
        gw_s[s:e] = ps[:, 9] - ps[:, 10]
        gw_m[s:e] = pm[:, 9] - pm[:, 10]
        gw_e[s:e] = pe[:, 9] - pe[:, 10]

    ct = classify_physical_contact_state(grip_phase, gw_s, gw_m, gw_e)
    return {
        "contact_state": ct,
        "ee_z": ee_z,
        "ee_ori": ee_ori,
        "gw_mid": gw_m,
    }


def _compute_contact_and_geometry_metrics(
    q_segs: np.ndarray,
    ret8: np.ndarray,
    prop_eval: Dict[str, np.ndarray],
    a7_seg: np.ndarray,
) -> Dict[str, Any]:
    """Compute physical contact state agreement, interaction geometry error, and motion direction cosine."""
    ct = prop_eval["contact_state"]
    ez = prop_eval["ee_z"]
    ori = prop_eval["ee_ori"]
    gw = prop_eval["gw_mid"]

    r1 = ret8[:, 0]
    same_ct1 = ct[q_segs] == ct[r1]
    same_ct8 = ct[q_segs][:, None] == ct[ret8]
    dz1 = np.abs(ez[q_segs] - ez[r1])
    ori_c1 = (ori[q_segs] * ori[r1]).sum(axis=-1)
    dgw1 = np.abs(gw[q_segs] - gw[r1])

    # Holding-vs-empty discrimination specifically among closed-hold segments (ct in {3, 4})
    closed_m = (ct[q_segs] == 3) | (ct[q_segs] == 4)
    hold_disc_acc = float(same_ct1[closed_m].mean()) if closed_m.any() else float("nan")

    # Motion direction cosine on moving queries
    net_q = a7_seg[q_segs, :, :3].sum(axis=1)
    net_r = a7_seg[r1, :, :3].sum(axis=1)
    nq_norm = np.linalg.norm(net_q, axis=-1)
    nr_norm = np.linalg.norm(net_r, axis=-1)
    mov_m = nq_norm > 0.08
    dir_cos = (net_q * net_r).sum(axis=-1) / np.maximum(nq_norm * nr_norm, 1e-6)
    opp_dir_rate = float((dir_cos[mov_m] < 0.0).mean()) if mov_m.any() else 0.0

    # Strict Multi-Factor Compatibility Hit (same contact + dz<=0.12 + ori>=0.80)
    geo_ok1 = same_ct1 & (dz1 <= 0.12) & (ori_c1 >= 0.80)

    return {
        "same_contact_top1_pct": round(100.0 * float(same_ct1.mean()), 2),
        "same_contact_top8_mean_pct": round(100.0 * float(same_ct8.mean()), 2),
        "closed_hold_vs_empty_acc_pct": round(100.0 * hold_disc_acc, 2),
        "ee_z_mae_top1": round(float(dz1.mean()), 5),
        "ee_ori_cos_top1": round(float(ori_c1.mean()), 4),
        "grip_width_mae_top1": round(float(dgw1.mean()), 5),
        "moving_dir_cos_top1": round(float(dir_cos[mov_m].mean()), 4),
        "moving_opposite_dir_rate_pct": round(100.0 * opp_dir_rate, 3),
        "geo_contact_compat_top1_pct": round(100.0 * float(geo_ok1.mean()), 2),
    }, {
        "same_ct_top1": same_ct1.astype(np.float32),
        "ee_z_err_top1": dz1.astype(np.float32),
        "geo_contact_ok_top1": geo_ok1.astype(np.float32),
    }


def _auroc_binary(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact AUROC via rank sum (Mann-Whitney U)."""
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return float("nan")
    all_s = np.concatenate([pos_scores, neg_scores])
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty(len(all_s), dtype=np.float64)
    ranks[order] = np.arange(1, len(all_s) + 1, dtype=np.float64)
    n_p = len(pos_scores)
    n_n = len(neg_scores)
    u = ranks[:n_p].sum() - n_p * (n_p + 1) / 2.0
    return float(u / (n_p * n_n))


@torch.inference_mode()
def run_spearman_directional_and_geometry_eval(
    *,
    ctx: Dict[str, Any],
    g2_mem_b: torch.Tensor,
    x512_all: torch.Tensor,
    seg_v0_unit: torch.Tensor,
    a10_seg: np.ndarray,
    a7_seg: np.ndarray,
    phi_seg: np.ndarray,
    grip_phase: np.ndarray,
    prop_eval: Dict[str, np.ndarray],
    stats: Any,
    reuse_bundle: Dict[str, Any],
    e26_models: Dict[str, ReuseAlignedCompatibilityScorer],
    val_v0: torch.Tensor,
    val_dv: torch.Tensor,
    val_sv: torch.Tensor,
    val_self_mse: np.ndarray,
    frame_feats: np.ndarray,
    frame_offs: np.ndarray,
    ep_lens: np.ndarray,
    tables_val_ret8: Dict[str, np.ndarray],
    device: torch.device,
    n_queries: int = 2000,
    m_shared: int = 256,
    m_dir: int = 64,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Run (1) Shared-Candidate Spearman, (2) Directional Compatibility, (3) Latent Geometry & erank."""
    t0 = time.monotonic()
    rng = np.random.default_rng(26099)
    val_segs = ctx["val_global_seg_idx"]
    train_segs = ctx["train_global_seg_idx"]
    seg_ep_ids = ctx["seg_ep_ids"]
    anchor_steps = ctx["anchor_steps"]
    ep_layouts = ctx["ep_layouts"]
    ep_tasks = ctx["ep_tasks"]

    n_val = len(val_segs)
    q_local_idx = np.sort(rng.choice(n_val, size=min(n_queries, n_val), replace=False))
    q_global = val_segs[q_local_idx]
    nq = len(q_global)

    # Shared M=256 candidates per query: union of Top-8 across ALL core + key ablation methods + random V100
    seed_methods = [
        "g2_full_cos",
        "g2_zop_cos",
        "e19_reuse_qk",
        "e26_compat",
        "e26_dir_cal",
        "e26_no_reuse",
        "e26_action_only",
        "e26_no_reg",
        "e26_sym",
        "e26_high_reuse",
        "oracle_action",
    ]
    cand_mat = np.empty((nq, m_shared), dtype=np.int64)
    hard_counts = np.empty(nq, dtype=np.int32)
    n_bank = len(train_segs)
    for i, loc_i in enumerate(q_local_idx.tolist()):
        hard_set: List[int] = []
        seen = set()
        for mk in seed_methods:
            for seg_g in tables_val_ret8[mk][loc_i].tolist():
                if seg_g not in seen:
                    seen.add(seg_g)
                    hard_set.append(seg_g)
        hard_counts[i] = len(hard_set)
        while len(hard_set) < m_shared:
            r_idx = rng.integers(0, n_bank, size=m_shared)
            for c in train_segs[r_idx].tolist():
                if c not in seen:
                    seen.add(c)
                    hard_set.append(c)
                    if len(hard_set) == m_shared:
                        break
        cand_mat[i] = np.array(hard_set[:m_shared], dtype=np.int64)

    uniq_cands, cand_inv = np.unique(cand_mat, return_inverse=True)
    cand_inv = cand_inv.reshape(nq, m_shared)
    cand_inv_gpu = torch.from_numpy(cand_inv).to(device)

    def _pair_dots(qm: torch.Tensor, cm: torch.Tensor) -> np.ndarray:
        out = np.empty((nq, m_shared), dtype=np.float32)
        for s in range(0, nq, 256):
            e = min(s + 256, nq)
            c_g = cm[cand_inv_gpu[s:e]]
            out[s:e] = torch.einsum("bd,bmd->bm", qm[s:e], c_g).cpu().numpy()
        return out

    # Baselines: G2 Full, G2 z_op, E19 Q/K
    def _prep_unit(feat_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zm = feat_t[train_segs].float().mean(dim=0, keepdim=True)
        q_u = F.normalize((feat_t[q_global].float() - zm).reshape(nq, -1), dim=-1).to(device)
        c_u = F.normalize((feat_t[uniq_cands].float() - zm).reshape(len(uniq_cands), -1), dim=-1).to(device)
        return q_u, c_u

    q_g2f, c_g2f = _prep_unit(g2_mem_b)
    q_g2op, c_g2op = _prep_unit(g2_mem_b[:, :, :OP_DIM])
    q_proj, k_proj = reuse_bundle["q_proj"], reuse_bundle["k_proj"]
    q_rq, q_rk = compute_reuse_qk_embeddings(g2_mem_b, q_global, q_proj, k_proj, device=device)
    c_rq, c_rk = compute_reuse_qk_embeddings(g2_mem_b, uniq_cands, q_proj, k_proj, device=device)
    q_rq, q_rk = q_rq.to(device, dtype=torch.float32), q_rk.to(device, dtype=torch.float32)
    c_rq, c_rk = c_rq.to(device, dtype=torch.float32), c_rk.to(device, dtype=torch.float32)

    q_v0u = seg_v0_unit[q_global].to(device, dtype=torch.float32)
    c_v0u = seg_v0_unit[uniq_cands].to(device, dtype=torch.float32)
    seg_v0_mat = _pair_dots(q_v0u, c_v0u)

    scores_map: Dict[str, np.ndarray] = {
        "g2_full_cos": _pair_dots(q_g2f, c_g2f),
        "g2_zop_cos": _pair_dots(q_g2op, c_g2op),
        "e19_reuse_qk": _pair_dots(q_rq, c_rk),
    }

    # E26 trained models + reversed / symmetrized
    e26_qk_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for rk, mod in e26_models.items():
        _, _, qq, qk = encode_e26_embeddings(mod, x512_all, q_global, device=device)
        _, _, cq, ck = encode_e26_embeddings(mod, x512_all, uniq_cands, device=device)
        qq_g, qk_g = qq.to(device, dtype=torch.float32), qk.to(device, dtype=torch.float32)
        cq_g, ck_g = cq.to(device, dtype=torch.float32), ck.to(device, dtype=torch.float32)
        e26_qk_cache[rk] = (qq_g, qk_g, cq_g, ck_g)
        scores_map[rk] = _pair_dots(qq_g, ck_g)
        if rk == "e26_compat":
            scores_map["e26_compat_rev"] = _pair_dots(qk_g, cq_g)
            scores_map["e26_compat_sym"] = 0.5 * (scores_map["e26_compat"] + scores_map["e26_compat_rev"])
        if rk == "e26_dir_cal":
            scores_map["e26_dir_cal_rev"] = _pair_dots(qk_g, cq_g)

    # Ground-truth action & predictor errors on ALL (nq, m_shared) pairs
    qa10_s, qa7_s, qphi_s = a10_seg[q_global], a7_seg[q_global], phi_seg[q_global]
    mae10_mat = np.empty((nq, m_shared), dtype=np.float32)
    nmae7_mat = np.empty((nq, m_shared), dtype=np.float32)
    dact_mat = np.empty((nq, m_shared), dtype=np.float32)
    for s in range(0, nq, 128):
        e = min(s + 128, nq)
        cm = cand_mat[s:e]
        mae10_mat[s:e] = np.abs(a10_seg[cm] - qa10_s[s:e, None, :, :]).mean(axis=(2, 3))
        nmae7_mat[s:e], _, _, _, _ = _compute_norm_mae7(qa7_s[s:e], a7_seg[cm], stats)
        dact_mat[s:e] = np.linalg.norm(phi_seg[cm] - qphi_s[s:e, None, :], axis=-1)
    scores_map["oracle_action"] = -dact_mat

    fp = reuse_bundle["forward_pred"]
    pred_err_mat = np.empty((nq, m_shared), dtype=np.float32)
    q_v0_sub, q_dv_sub, q_sv_sub, q_self_sub = (
        val_v0[q_local_idx],
        val_dv[q_local_idx],
        val_sv[q_local_idx],
        val_self_mse[q_local_idx],
    )
    c_zop_gpu = g2_mem_b[uniq_cands, :, :OP_DIM].to(device=device, dtype=torch.float32).reshape(len(uniq_cands), -1)
    for i in range(0, nq, 32):
        j_end = min(i + 32, nq)
        b_sz = j_end - i
        v0_rep = q_v0_sub[i:j_end].to(device=device, dtype=torch.float32)[:, None].expand(b_sz, m_shared, 2, EMBED_DIM).reshape(b_sz * m_shared, 2, EMBED_DIM)
        dv_rep = q_dv_sub[i:j_end].to(device=device, dtype=torch.float32)[:, None].expand(b_sz, m_shared, 4, 2, EMBED_DIM).reshape(b_sz * m_shared, 4, 2, EMBED_DIM)
        sv_rep = q_sv_sub[i:j_end].to(device=device, dtype=torch.float32)[:, None].expand(b_sz, m_shared, 4).reshape(b_sz * m_shared, 4)
        z_rep = c_zop_gpu[cand_inv_gpu[i:j_end].reshape(-1)]
        mses = np.empty(b_sz * m_shared, dtype=np.float32)
        for cs in range(0, b_sz * m_shared, 4096):
            ce = min(cs + 4096, b_sz * m_shared)
            pdv, _ = fp(v0_rep[cs:ce], z_rep[cs:ce])
            sq = (pdv - dv_rep[cs:ce]).square().mean(dim=(2, 3))
            mses[cs:ce] = ((sq * sv_rep[cs:ce]).sum(dim=1) / sv_rep[cs:ce].sum(dim=1).clamp_min(1.0)).cpu().numpy()
        pred_err_mat[i:j_end] = mses.reshape(b_sz, m_shared)
    excess_err_mat = pred_err_mat - q_self_sub[:, None]

    # Within-query Spearman
    q_eps_s = seg_ep_ids[q_global]
    c_eps_m = seg_ep_ids[cand_mat]
    xscene_mask = (
        (ep_layouts[c_eps_m] != ep_layouts[q_eps_s][:, None])
        & (ep_tasks[c_eps_m] != ep_tasks[q_eps_s][:, None])
        & (seg_v0_mat < 0.85)
    )

    spearman_res: Dict[str, Any] = {
        "n_queries": int(nq),
        "m_shared_candidates": int(m_shared),
        "hard_pool_mean_size": round(float(hard_counts.mean()), 1),
        "cross_scene_mean_candidates": round(float(xscene_mask.sum(axis=1).mean()), 1),
        "methods": {},
        "paired_bootstrap": {},
    }
    per_q_sp: Dict[str, Dict[str, np.ndarray]] = {}
    for mk, sc_m in scores_map.items():
        rho_mae = _rowwise_spearman(sc_m, -mae10_mat)
        rho_dact = _rowwise_spearman(sc_m, -dact_mat)
        rho_pred = _rowwise_spearman(sc_m, -pred_err_mat)
        rho_part_dact = _rowwise_partial_spearman(sc_m, -dact_mat, seg_v0_mat)
        rho_part_pred = _rowwise_partial_spearman(sc_m, -pred_err_mat, seg_v0_mat)

        h_dact = np.empty(nq, dtype=np.float64)
        h_pred = np.empty(nq, dtype=np.float64)
        xs_dact = np.empty(nq, dtype=np.float64)
        xs_pred = np.empty(nq, dtype=np.float64)
        for i in range(nq):
            hc = int(hard_counts[i])
            h_dact[i] = _spearman_1d(sc_m[i, :hc], -dact_mat[i, :hc])
            h_pred[i] = _spearman_1d(sc_m[i, :hc], -pred_err_mat[i, :hc])
            xm = xscene_mask[i]
            if int(xm.sum()) >= 10:
                xs_dact[i] = _spearman_1d(sc_m[i, xm], -dact_mat[i, xm])
                xs_pred[i] = _spearman_1d(sc_m[i, xm], -pred_err_mat[i, xm])
            else:
                xs_dact[i] = float("nan")
                xs_pred[i] = float("nan")

        per_q_sp[mk] = {
            "full_dact": rho_dact,
            "full_pred": rho_pred,
            "hard_dact": h_dact,
            "hard_pred": h_pred,
            "partial_dact": rho_part_dact,
            "partial_pred": rho_part_pred,
        }
        spearman_res["methods"][mk] = {
            "display_name": METHOD_DISPLAY_NAMES.get(mk, mk),
            "full_m256": {
                "rho_neg_mae10": round(float(np.nanmean(rho_mae)), 4),
                "rho_neg_d_act": round(float(np.nanmean(rho_dact)), 4),
                "rho_neg_pred_mse": round(float(np.nanmean(rho_pred)), 4),
                "partial_rho_neg_d_act_given_v0": round(float(np.nanmean(rho_part_dact)), 4),
                "partial_rho_neg_pred_mse_given_v0": round(float(np.nanmean(rho_part_pred)), 4),
            },
            "hard_top_pool": {
                "rho_neg_d_act": round(float(np.nanmean(h_dact)), 4),
                "rho_neg_pred_mse": round(float(np.nanmean(h_pred)), 4),
            },
            "cross_scene_pool": {
                "rho_neg_d_act": round(float(np.nanmean(xs_dact)), 4),
                "rho_neg_pred_mse": round(float(np.nanmean(xs_pred)), 4),
            },
        }

    for cname, ak, bk in (
        ("e26_vs_g2_full", "g2_full_cos", "e26_compat"),
        ("e26_vs_g2_zop", "g2_zop_cos", "e26_compat"),
        ("e26_vs_e19_qk", "e19_reuse_qk", "e26_compat"),
        ("e26_vs_no_reuse", "e26_no_reuse", "e26_compat"),
        ("e26_vs_action_only", "e26_action_only", "e26_compat"),
        ("e26_vs_sym", "e26_sym", "e26_compat"),
    ):
        spearman_res["paired_bootstrap"][cname] = {
            m: _paired_bootstrap_diff(per_q_sp[ak][m], per_q_sp[bk][m], n_boot=2000, seed=26100)
            for m in ("full_dact", "full_pred", "hard_dact", "hard_pred", "partial_dact", "partial_pred")
        }

    # ------------------------------------------------------------------
    # PART 2: Directional Compatibility (A <- B vs B <- A) on 128k pairs
    # Compare E19 Raw Q/K vs E26 Compatibility (Full, No-Reuse, No-Reg, High-Reuse)
    # ------------------------------------------------------------------
    dir_cand_mat = cand_mat[:, :m_dir]
    uniq_dir_cands, dir_inv = np.unique(dir_cand_mat, return_inverse=True)
    dir_inv = dir_inv.reshape(nq, m_dir)
    dir_inv_gpu = torch.from_numpy(dir_inv).to(device)

    b_v0, b_dv, b_sv = _gather_clip_targets_for_segments(
        uniq_dir_cands,
        frame_feats=frame_feats,
        frame_offs=frame_offs,
        ep_lens=ep_lens,
        seg_ep_ids=seg_ep_ids,
        anchor_steps=anchor_steps,
        device=device,
    )
    b_zop_all = g2_mem_b[uniq_dir_cands, :, :OP_DIM]
    b_self_mse = _eval_forward_pred_mse_per_pair(fp, b_v0, b_dv, b_sv, b_zop_all, device=device)

    q_zop_gpu = g2_mem_b[q_global, :, :OP_DIM].to(device=device, dtype=torch.float32).reshape(nq, -1)
    b_v0_gpu = b_v0.to(device=device, dtype=torch.float32)
    b_dv_gpu = b_dv.to(device=device, dtype=torch.float32)
    b_sv_gpu = b_sv.to(device=device, dtype=torch.float32)

    pred_b_from_a = np.empty((nq, m_dir), dtype=np.float32)
    for i in range(0, nq, 64):
        j_end = min(i + 64, nq)
        b_sz = j_end - i
        idx_flat = dir_inv_gpu[i:j_end].reshape(-1)
        z_a_rep = q_zop_gpu[i:j_end, None, :].expand(b_sz, m_dir, -1).reshape(b_sz * m_dir, -1)
        mses = np.empty(b_sz * m_dir, dtype=np.float32)
        for cs in range(0, b_sz * m_dir, 4096):
            ce = min(cs + 4096, b_sz * m_dir)
            ii = idx_flat[cs:ce]
            pdv, _ = fp(b_v0_gpu[ii], z_a_rep[cs:ce])
            sq = (pdv - b_dv_gpu[ii]).square().mean(dim=(2, 3))
            mses[cs:ce] = ((sq * b_sv_gpu[ii]).sum(dim=1) / b_sv_gpu[ii].sum(dim=1).clamp_min(1.0)).cpu().numpy()
        pred_b_from_a[i:j_end] = mses.reshape(b_sz, m_dir)

    pred_a_from_b = pred_err_mat[:, :m_dir]
    exc_a_from_b = excess_err_mat[:, :m_dir]
    exc_b_from_a = pred_b_from_a - b_self_mse[dir_inv]
    der_f = (pred_b_from_a - pred_a_from_b).reshape(-1)
    dee_f = (exc_b_from_a - exc_a_from_b).reshape(-1)
    v0_dir_f = seg_v0_mat[:, :m_dir].reshape(-1)

    ref_idx = train_segs[rng.choice(len(train_segs), size=16384, replace=False)]

    def _eval_directional_for_pair_vecs(
        mkey: str,
        qa_g: torch.Tensor,
        ka_g: torch.Tensor,
        qb_dir_g: torch.Tensor,
        kb_dir_g: torch.Tensor,
        ref_q_g: torch.Tensor,
        ref_k_g: torch.Tensor,
    ) -> Dict[str, Any]:
        # Compute s_ab and s_ba on (nq, m_dir)
        s_ab = np.empty((nq, m_dir), dtype=np.float32)
        s_ba = np.empty((nq, m_dir), dtype=np.float32)
        for s in range(0, nq, 256):
            e = min(s + 256, nq)
            idx_b = dir_inv_gpu[s:e]
            s_ab[s:e] = torch.einsum("bd,bmd->bm", qa_g[s:e], kb_dir_g[idx_b]).cpu().numpy()
            s_ba[s:e] = torch.einsum("bmd,bd->bm", qb_dir_g[idx_b], ka_g[s:e]).cpu().numpy()

        s_sym = 0.5 * (s_ab + s_ba)
        ds = (s_ab - s_ba).reshape(-1)

        mean_rk = ref_k_g.mean(dim=0)
        mean_rq = ref_q_g.mean(dim=0)
        bq_a = (qa_g @ mean_rk).cpu().numpy()
        bk_a = (ka_g @ mean_rq).cpu().numpy()
        bq_b = (qb_dir_g @ mean_rk).cpu().numpy()
        bk_b = (kb_dir_g @ mean_rq).cpu().numpy()

        dsm = ((bq_a - bk_a)[:, None] - (bq_b - bk_b)[dir_inv]).reshape(-1)
        dsp = ds - dsm

        var_ds = float(np.var(ds))
        r2_marg_lin = float((np.corrcoef(dsm, ds)[0, 1]) ** 2) if (var_ds > 1e-12 and np.var(dsm) > 1e-12) else 0.0
        r2_marg_add = float(1.0 - np.var(dsp) / max(var_ds, 1e-12)) if var_ds > 1e-12 else 0.0

        def _sl(mask: np.ndarray) -> Dict[str, Any]:
            nm = int(mask.sum())
            if nm < 20:
                return {"count": nm}
            ds_m, dsm_m, dsp_m, der_m, dee_m = ds[mask], dsm[mask], dsp[mask], der_f[mask], dee_f[mask]
            q75 = np.quantile(np.abs(ds_m), 0.75)
            topq = np.abs(ds_m) >= q75
            return {
                "count": nm,
                "abs_delta_s_mean": round(float(np.abs(ds_m).mean()), 5),
                "corr_s_ab_vs_s_ba": round(float(np.corrcoef(s_ab.reshape(-1)[mask], s_ba.reshape(-1)[mask])[0, 1]), 4),
                "rho_ds_vs_de_raw": round(_spearman_1d(ds_m, der_m), 4),
                "rho_ds_vs_de_exc": round(_spearman_1d(ds_m, dee_m), 4),
                "rho_dsm_vs_de_exc": round(_spearman_1d(dsm_m, dee_m), 4),
                "rho_dsp_vs_de_exc": round(_spearman_1d(dsp_m, dee_m), 4),
                "sign_acc_all_exc_pct": round(100.0 * float(np.mean((ds_m > 0) == (dee_m > 0))), 2),
                "sign_acc_top25_exc_pct": round(100.0 * float(np.mean((ds_m[topq] > 0) == (dee_m[topq] > 0))), 2),
                "sign_acc_top25_raw_pct": round(100.0 * float(np.mean((ds_m[topq] > 0) == (der_m[topq] > 0))), 2),
            }

        # Val-2000 mutual reciprocity
        v2k_ep = torch.from_numpy(seg_ep_ids[q_global]).to(device)
        same_ep_2k = v2k_ep[:, None] == v2k_ep[None, :]
        sim2k = (qa_g @ ka_g.T).masked_fill(same_ep_2k, -1e9)
        top8_i = torch.topk(sim2k, k=8, dim=1).indices.cpu().numpy()
        top1_i = top8_i[:, 0]
        mut1 = float(np.mean(top1_i[top1_i] == np.arange(nq)))
        mut1_in_8 = float(np.mean([i in top8_i[top1_i[i]] for i in range(nq)]))

        # Top-1 retrieved pairs mask for this method
        t1_mask = np.zeros((nq, m_dir), dtype=bool)
        if mkey in tables_val_ret8:
            t1_g = tables_val_ret8[mkey][q_local_idx, 0]
            for i in range(nq):
                hits = np.flatnonzero(dir_cand_mat[i] == t1_g[i])
                if len(hits) > 0:
                    t1_mask[i, hits[0]] = True

        return {
            "var_delta_s": round(var_ds, 6),
            "r2_marginal_linear": round(r2_marg_lin, 4),
            "r2_marginal_exact_additive": round(r2_marg_add, 4),
            "corr_bk_with_self_pred_mse": round(_spearman_1d(bk_a, q_self_sub), 4),
            "mutual_top1_pct": round(100.0 * mut1, 2),
            "top1_in_rev_top8_pct": round(100.0 * mut1_in_8, 2),
            "slices": {
                "all_pairs": _sl(np.ones(nq * m_dir, dtype=bool)),
                "high_compat_s_sym_ge_070": _sl(s_sym.reshape(-1) >= 0.70),
                "cross_scene_v0_lt_085": _sl(v0_dir_f < 0.85),
                "top1_retrieved_pairs": _sl(t1_mask.reshape(-1)),
            },
        }

    # Evaluate E19 Raw Q/K directional
    e19_ref_q, e19_ref_k = compute_reuse_qk_embeddings(g2_mem_b, ref_idx, q_proj, k_proj, device=device)
    e19_dir_q, e19_dir_k = compute_reuse_qk_embeddings(g2_mem_b, uniq_dir_cands, q_proj, k_proj, device=device)
    directional_res: Dict[str, Any] = {
        "n_ordered_pairs": int(nq * m_dir),
        "methods": {},
    }
    directional_res["methods"]["e19_reuse_qk"] = _eval_directional_for_pair_vecs(
        "e19_reuse_qk",
        q_rq,
        q_rk,
        e19_dir_q.to(device, dtype=torch.float32),
        e19_dir_k.to(device, dtype=torch.float32),
        e19_ref_q.to(device, dtype=torch.float32),
        e19_ref_k.to(device, dtype=torch.float32),
    )

    for rk in ("e26_compat", "e26_dir_cal", "e26_no_reuse", "e26_no_reg", "e26_high_reuse"):
        mod = e26_models[rk]
        qq_g, qk_g, _, _ = e26_qk_cache[rk]
        _, _, dq, dk = encode_e26_embeddings(mod, x512_all, uniq_dir_cands, device=device)
        _, _, rq, rk_ref = encode_e26_embeddings(mod, x512_all, ref_idx, device=device)
        directional_res["methods"][rk] = _eval_directional_for_pair_vecs(
            rk,
            qq_g,
            qk_g,
            dq.to(device, dtype=torch.float32),
            dk.to(device, dtype=torch.float32),
            rq.to(device, dtype=torch.float32),
            rk_ref.to(device, dtype=torch.float32),
        )

    # ------------------------------------------------------------------
    # PART 3: Effective Rank (10k Val) & Cross-Scene vs Hard-Neg Separation
    # ------------------------------------------------------------------
    sel10k = val_segs[np.sort(rng.choice(len(val_segs), size=min(10000, len(val_segs)), replace=False))]
    g2_10k = g2_mem_b[sel10k].float()
    e19_q10, e19_k10 = compute_reuse_qk_embeddings(g2_mem_b, sel10k, q_proj, k_proj, device=device)
    eranks: Dict[str, Any] = {
        "g2_full_3072d": round(_compute_effective_rank(g2_10k.reshape(len(sel10k), -1)), 2),
        "g2_zop_1536d": round(_compute_effective_rank(g2_10k[:, :, :OP_DIM].reshape(len(sel10k), -1)), 2),
        "e19_reuse_q_256d": round(_compute_effective_rank(e19_q10.float()), 2),
        "e19_reuse_k_256d": round(_compute_effective_rank(e19_k10.float()), 2),
    }
    for rk, mod in e26_models.items():
        hq10, hk10, _, _ = encode_e26_embeddings(mod, x512_all, sel10k, device=device)
        eranks[f"{rk}_hq_512d"] = round(_compute_effective_rank(hq10.float()), 2)
        eranks[f"{rk}_hk_512d"] = round(_compute_effective_rank(hk10.float()), 2)

    # Cross-scene same-behavior vs 3 Hard Negative classes AUROC on 200k Val cross-episode pairs!
    sel2k = val_segs[np.sort(rng.choice(len(val_segs), size=2000, replace=False))]
    n2 = len(sel2k)
    eps2k = seg_ep_ids[sel2k]
    lays2k = ep_layouts[eps2k]
    tasks2k = ep_tasks[eps2k]
    gp2k = grip_phase[sel2k]
    ct2k = prop_eval["contact_state"][sel2k]
    ez2k = prop_eval["ee_z"][sel2k]
    ori2k = prop_eval["ee_ori"][sel2k]
    net2k = a7_seg[sel2k, :, :3].sum(axis=1)
    mag2k = np.linalg.norm(net2k, axis=-1)
    dir2k = net2k / np.maximum(mag2k[:, None], 1e-6)

    off_m = (eps2k[:, None] != eps2k[None, :]) & np.triu(np.ones((n2, n2), dtype=bool), k=1)
    ii, jj = np.nonzero(off_m)
    sub_p = rng.choice(len(ii), size=min(250000, len(ii)), replace=False)
    ii, jj = ii[sub_p], jj[sub_p]

    phi2k = torch.from_numpy(phi_seg[sel2k]).to(device)
    dact_p = torch.linalg.norm(phi2k[ii] - phi2k[jj], dim=-1).cpu().numpy()
    v0_2k = seg_v0_unit[sel2k].to(device, dtype=torch.float32)
    v0_p = (v0_2k[ii] * v0_2k[jj]).sum(dim=-1).cpu().numpy()
    dir_p = (dir2k[ii] * dir2k[jj]).sum(axis=-1)
    both_mov_p = (mag2k[ii] > 0.08) & (mag2k[jj] > 0.08)
    dz_p = np.abs(ez2k[ii] - ez2k[jj])
    ori_p = (ori2k[ii] * ori2k[jj]).sum(axis=-1)

    same_gp_p = gp2k[ii] == gp2k[jj]
    same_ct_p = ct2k[ii] == ct2k[jj]
    x_lt_p = (lays2k[ii] != lays2k[jj]) & (tasks2k[ii] != tasks2k[jj])

    # Val Positive: Cross-scene, cross-task, motion+phase+contact+geo compatible
    m_pos_xs = x_lt_p & (v0_p < 0.85) & (dact_p <= 0.45) & same_gp_p & same_ct_p & (dz_p <= 0.12) & (ori_p >= 0.80)
    # Val HN1: Same scene (v0>=0.85), different op (dact>=0.65 or !same_gp)
    m_hn1_val = (v0_p >= 0.85) & ((dact_p >= 0.65) | (~same_gp_p))
    # Val HN2: Visually similar (v0>=0.70), opposite motion direction
    m_hn2_val = (v0_p >= 0.70) & both_mov_p & (dir_p <= -0.10)
    # Val HN3: Action similar (dact<=0.50), phase/contact/geo conflict
    m_hn3_val = (dact_p <= 0.50) & ((~same_gp_p) | (~same_ct_p) | (dz_p > 0.12) | (ori_p < 0.80))

    def _p2k_centered(feat_t: torch.Tensor) -> np.ndarray:
        zm = feat_t[train_segs].float().mean(dim=0, keepdim=True)
        u = F.normalize((feat_t[sel2k].float() - zm).reshape(n2, -1), dim=-1).to(device)
        return (u[ii] * u[jj]).sum(dim=-1).cpu().numpy()

    e19_q2k, e19_k2k = compute_reuse_qk_embeddings(g2_mem_b, sel2k, q_proj, k_proj, device=device)
    rep_sims: Dict[str, np.ndarray] = {
        "g2_full_cos": _p2k_centered(g2_mem_b),
        "g2_zop_cos": _p2k_centered(g2_mem_b[:, :, :OP_DIM]),
        "e19_reuse_qk": (e19_q2k.to(device, dtype=torch.float32)[ii] * e19_k2k.to(device, dtype=torch.float32)[jj]).sum(dim=-1).cpu().numpy(),
    }
    for rk, mod in e26_models.items():
        _, _, q2, k2 = encode_e26_embeddings(mod, x512_all, sel2k, device=device)
        rep_sims[rk] = (q2.to(device, dtype=torch.float32)[ii] * k2.to(device, dtype=torch.float32)[jj]).sum(dim=-1).cpu().numpy()

    sep_res: Dict[str, Any] = {}
    for rk, sv in rep_sims.items():
        sp = sv[m_pos_xs]
        s1, s2, s3 = sv[m_hn1_val], sv[m_hn2_val], sv[m_hn3_val]
        sd1 = math.sqrt(0.5 * (float(np.var(sp)) + float(np.var(s1)))) if (len(sp) > 5 and len(s1) > 5) else 1.0
        sep_res[rk] = {
            "auroc_pos_vs_hn1_same_scene_diff_op": round(_auroc_binary(sp, s1), 4),
            "cohen_d_pos_vs_hn1": round((float(sp.mean()) - float(s1.mean())) / max(sd1, 1e-8), 4),
            "auroc_pos_vs_hn2_vis_sim_opp_dir": round(_auroc_binary(sp, s2), 4),
            "auroc_pos_vs_hn3_act_sim_geo_conflict": round(_auroc_binary(sp, s3), 4),
            "global_rho_neg_d_act": round(_spearman_1d(sv, -dact_p), 4),
            "partial_rho_neg_d_act_given_v0": round(_partial_spearman_1d(sv, -dact_p, v0_p), 4),
        }

    geom_res = {
        "effective_ranks_10k_val": eranks,
        "val_hard_negative_separation_250k_pairs": {
            "counts": {
                "pos_xscene_compat": int(m_pos_xs.sum()),
                "hn1_same_scene_diff_op": int(m_hn1_val.sum()),
                "hn2_vis_sim_opp_dir": int(m_hn2_val.sum()),
                "hn3_act_sim_geo_conflict": int(m_hn3_val.sum()),
            },
            "methods": sep_res,
        },
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    return spearman_res, directional_res, geom_res


@torch.inference_mode()
def run_frozen_b1_policy_eval(
    *,
    table_paths: Dict[str, Path],
    method_keys: Tuple[str, ...],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate Frozen E24-B1 Policy cross_mse10 on Val DDIM (exact E25 protocol: n=1,024, val_seed=12345)."""
    from e24.phase_b_server import load_phase_b_policy_from_ckpt
    from e24.train_phase_b import E24PhaseBTransferBank, evaluate_phase_b_validation

    b1_ckpt = E24_PHASE_B_DIR / "policies" / "B1_local_beh_aug" / "seed42" / "best.pt"
    assert b1_ckpt.is_file(), f"Missing Frozen E24-B1 checkpoint {b1_ckpt}"

    policy, encoder, _ = load_phase_b_policy_from_ckpt(b1_ckpt, device=device)
    policy.eval()

    bank = E24PhaseBTransferBank(
        encoder=encoder,
        donor_table_path=E24_TABLES_DIR / "s5_oracle_task_k8.pt",
        clip_table_path=E24_PHASE_B_DIR / "tables" / "b1_local_beh_aug_top8.pt",
        device=device,
        use_bf16=True,
    )
    total_mem_rows = int(bank.mem_b.shape[0])

    out: Dict[str, Any] = {}
    for mk in method_keys:
        tbl = torch.load(table_paths[mk], map_location="cpu", weights_only=False)
        lookup = np.zeros((total_mem_rows, int(tbl["local_top_k"])), dtype=np.int64)
        for ep, arr in tbl["ep_seg_map"].items():
            lo = int(bank.mem_offsets_np[ep])
            ln = int(bank.mem_lengths_np[ep])
            lookup[lo : lo + ln] = arr.astype(np.int64)
        bank.aug_seg_lookup = torch.from_numpy(lookup).to(device)
        m = evaluate_phase_b_validation(policy, encoder, bank, batch_size=256, ddim_max_samples=1024, val_seed=12345)
        out[mk] = {
            "display_name": METHOD_DISPLAY_NAMES[mk],
            "cross_mse10": round(float(m["ddim"]["cross"]["action10_mse"]), 6),
            "cross_grip_acc_pct": round(100.0 * float(m["ddim"]["cross"]["grip_sign_acc"]), 2),
            "wrong_demo_ratio": round(float(m["wrong_demo_ratio"]), 3),
            "no_demo_ratio": round(float(m["no_demo_ratio"]), 3),
            "aug_attn_mass_pct": round(100.0 * float(m["losses"]["aug_attn_mass"]), 2),
        }
        print(
            f"[E26 Frozen-B1 Val] {mk:<18s} | cross_mse10={out[mk]['cross_mse10']:.6f} "
            f"| grip={out[mk]['cross_grip_acc_pct']:.2f}% | aug_w={out[mk]['aug_attn_mass_pct']:.2f}%",
            flush=True,
        )
    del policy, encoder, bank
    torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def run_full_e26_offline_eval(
    device: torch.device = torch.device("cuda"),
    force_tables: bool = False,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    E26_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    import e25.phase_b_eval as _e25_pb
    _e25_pb.METHOD_DISPLAY_NAMES.update(METHOD_DISPLAY_NAMES)

    ctx = load_shared_segment_context()
    val_eps = ctx["val_eps"]
    val_segs = ctx["val_global_seg_idx"]

    pca_cache = torch.load(E26_CACHE_DIR / "v100_zop_pca512.pt", map_location="cpu", weights_only=False)
    x512_all = pca_cache["x512_all_fp16"]

    table_paths = build_e26_retrieval_tables(ctx=ctx, x512_all=x512_all, device=device, force=force_tables)

    stats, a10_seg, a7_seg, phi_seg = load_action_stats_and_all_actions(ctx)
    grip_phase = classify_gripper_phase(a7_seg[:, :, 6])
    prop_eval = _load_all_proprio_geometry_for_eval(ctx, grip_phase)

    g2_mem_b = torch.load(E23_CACHE_DIR / "e19_g2_mem_b_fp16.pt", map_location="cpu", weights_only=False)["mem_b"]
    seg_v0 = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)["seg_v0"]
    seg_v0_unit = F.normalize(seg_v0.float().reshape(len(seg_v0), -1), dim=-1)

    reuse_bundle = load_e19_reuse_heads_and_predictor(G2_FULL_CKPT, device=device)
    fp = reuse_bundle["forward_pred"]

    # Val CLIP targets for Frozen E19 Predictor
    frame_feats = np.load(DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    frame_offs = np.load(DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
    ep_lens = ctx["ep_lengths"]
    val_v0, val_dv, val_sv = _gather_clip_targets_for_segments(
        val_segs,
        frame_feats=frame_feats,
        frame_offs=frame_offs,
        ep_lens=ep_lens,
        seg_ep_ids=ctx["seg_ep_ids"],
        anchor_steps=ctx["anchor_steps"],
        device=device,
    )
    val_zop_self = g2_mem_b[val_segs, :, :OP_DIM]
    val_self_mse = _eval_forward_pred_mse_per_pair(fp, val_v0, val_dv, val_sv, val_zop_self, device=device)
    val_dv_ms_mean = float(
        ((val_dv.float().square().mean(dim=(2, 3)) * val_sv).sum(dim=1) / val_sv.sum(dim=1).clamp_min(1.0)).mean().item()
    )

    val_summaries: Dict[str, Any] = {}
    val_per_seg: Dict[str, Dict[str, np.ndarray]] = {}
    tables_val_ret8: Dict[str, np.ndarray] = {}

    for mk in ALL_METHOD_KEYS:
        tbl = torch.load(table_paths[mk], map_location="cpu", weights_only=False)
        v_sum, v_ps = _evaluate_split_table_metrics(
            method_key=mk,
            ep_seg_map=tbl["ep_seg_map"],
            ep_score_map=tbl["ep_score_map"],
            eval_eps=val_eps,
            ctx=ctx,
            a10_seg=a10_seg,
            a7_seg=a7_seg,
            phi_seg=phi_seg,
            grip_phase=grip_phase,
            seg_v0_unit=seg_v0_unit,
            stats=stats,
            fp=fp,
            val_v0=val_v0,
            val_dv=val_dv,
            val_sv=val_sv,
            val_self_mse=val_self_mse,
            val_dv_ms_mean=val_dv_ms_mean,
            g2_mem_b=g2_mem_b,
            device=device,
        )
        ret8_val = np.concatenate([tbl["ep_seg_map"][int(ep)] for ep in val_eps.tolist()], axis=0).astype(np.int64)
        tables_val_ret8[mk] = ret8_val

        # Add E26 contact-state & interaction-geometry evaluation
        cg_sum, cg_ps = _compute_contact_and_geometry_metrics(val_segs, ret8_val, prop_eval, a7_seg)
        v_sum["display_name"] = METHOD_DISPLAY_NAMES[mk]
        v_sum["is_core"] = mk in CORE_METHOD_KEYS
        v_sum["contact_and_geometry"] = cg_sum
        v_ps.update(cg_ps)

        val_summaries[mk] = v_sum
        val_per_seg[mk] = v_ps
        print(
            f"[E26 Val] {mk:<18s} | MAE10={v_sum['mae10_top1']:.5f} (T8={v_sum['mae10_top8_mean']:.5f}) "
            f"| NMAE7={v_sum['norm_mae7_top1']:.5f} | D_act={v_sum['d_act_top1']:.4f} "
            f"| GP={v_sum['same_grip_phase_top1_pct']:.1f}% CT={cg_sum['same_contact_top1_pct']:.1f}% "
            f"| Hit@1={v_sum['compat_hit_at_1_pct']:.2f}% | PredMSE={v_sum['e19_predictor']['pred_mse_top1']:.5f} "
            f"| Gini={v_sum['hubness']['gini_top1']:.4f}",
            flush=True,
        )

    # Paired Bootstrap 95% CIs on all 23,390 Val queries
    contrasts = [
        ("e26_vs_g2_full", "g2_full_cos", "e26_compat"),
        ("e26_vs_g2_zop", "g2_zop_cos", "e26_compat"),
        ("e26_vs_e19_qk", "e19_reuse_qk", "e26_compat"),
        ("e26_dir_cal_vs_g2_full", "g2_full_cos", "e26_dir_cal"),
        ("e26_dir_cal_vs_e19_qk", "e19_reuse_qk", "e26_dir_cal"),
        ("e26_dir_cal_fwd_vs_rev", "e26_dir_cal_rev", "e26_dir_cal"),
        ("e26_sym_vs_g2_full", "g2_full_cos", "e26_sym"),
        ("e26_vs_no_reuse", "e26_no_reuse", "e26_compat"),
        ("e26_vs_action_only", "e26_action_only", "e26_compat"),
        ("e26_vs_no_reg", "e26_no_reg", "e26_compat"),
        ("e26_vs_sym", "e26_sym", "e26_compat"),
        ("e26_vs_high_reuse", "e26_high_reuse", "e26_compat"),
        ("e26_fwd_vs_rev", "e26_compat_rev", "e26_compat"),
        ("e26_fwd_vs_sym_avg", "e26_compat_sym", "e26_compat"),
        ("action_only_vs_g2_zop", "g2_zop_cos", "e26_action_only"),
    ]
    paired_bootstrap_val: Dict[str, Any] = {}
    for cname, ak, bk in contrasts:
        paired_bootstrap_val[cname] = {
            m: _paired_bootstrap_diff(val_per_seg[ak][m], val_per_seg[bk][m], n_boot=2000, seed=26042)
            for m in (
                "mae10_top1",
                "mae10_top8_mean",
                "norm_mae7_top1",
                "norm_mae7_top8_mean",
                "d_act_top1",
                "d_act_top8_mean",
                "pred_mse_top1",
                "pred_mse_top8_mean",
                "same_gp_top1",
                "same_ct_top1",
                "compat_top1",
                "ee_z_err_top1",
                "geo_contact_ok_top1",
            )
        }

    # Load all E26 trained models for Spearman, Directional Compatibility, and Geometry/erank audits
    e26_models = {rk: load_e26_scorer(E26_MODELS_DIR / rk / "best.pt", device=device)[0] for rk in E26_TRAINED_RUN_KEYS}

    print("[E26 Eval] Running Shared-Candidate Spearman, Directional Compatibility & Geometry/erank...", flush=True)
    spearman_res, directional_res, geom_res = run_spearman_directional_and_geometry_eval(
        ctx=ctx,
        g2_mem_b=g2_mem_b,
        x512_all=x512_all,
        seg_v0_unit=seg_v0_unit,
        a10_seg=a10_seg,
        a7_seg=a7_seg,
        phi_seg=phi_seg,
        grip_phase=grip_phase,
        prop_eval=prop_eval,
        stats=stats,
        reuse_bundle=reuse_bundle,
        e26_models=e26_models,
        val_v0=val_v0,
        val_dv=val_dv,
        val_sv=val_sv,
        val_self_mse=val_self_mse,
        frame_feats=frame_feats,
        frame_offs=frame_offs,
        ep_lens=ep_lens,
        tables_val_ret8=tables_val_ret8,
        device=device,
    )

    print("[E26 Eval] Running Frozen E24-B1 Policy Counterfactual Val DDIM readout...", flush=True)
    frozen_b1_val = run_frozen_b1_policy_eval(
        table_paths=table_paths,
        method_keys=ALL_METHOD_KEYS,
        device=device,
    )

    # Quantitative Closed-Loop Gate Evaluation
    e26_v = val_summaries["e26_compat"]
    g2_v = val_summaries["g2_full_cos"]
    b_e26_g2 = paired_bootstrap_val["e26_vs_g2_full"]
    b1_e26 = frozen_b1_val["e26_compat"]["cross_mse10"]
    b1_g2 = frozen_b1_val["g2_full_cos"]["cross_mse10"]
    b1_oracle = frozen_b1_val["oracle_action"]["cross_mse10"]

    mae10_rel_gain_pct = 100.0 * (g2_v["mae10_top1"] - e26_v["mae10_top1"]) / max(g2_v["mae10_top1"], 1e-12)
    mae10_t8_rel_gain_pct = 100.0 * (g2_v["mae10_top8_mean"] - e26_v["mae10_top8_mean"]) / max(g2_v["mae10_top8_mean"], 1e-12)
    pred_delta = e26_v["e19_predictor"]["pred_mse_top1"] - g2_v["e19_predictor"]["pred_mse_top1"]
    b1_delta = b1_e26 - b1_g2
    b1_gap_closed_pct = 100.0 * (b1_g2 - b1_e26) / max(b1_g2 - b1_oracle, 1e-9)

    gate_criteria = {
        "mae10_top1_sig_better": bool(b_e26_g2["mae10_top1"]["significant_95"] and b_e26_g2["mae10_top1"]["delta"] < 0),
        "mae10_top1_rel_gain_pct": round(mae10_rel_gain_pct, 2),
        "mae10_top8_rel_gain_pct": round(mae10_t8_rel_gain_pct, 2),
        "pred_mse_top1_delta": round(pred_delta, 6),
        "pred_mse_top1_not_degraded": bool(pred_delta <= 0.0002),
        "frozen_b1_cross_mse10_delta": round(b1_delta, 6),
        "frozen_b1_oracle_gap_closed_pct": round(b1_gap_closed_pct, 1),
        "erank_min_qk": round(
            min(
                geom_res["effective_ranks_10k_val"]["e26_compat_hq_512d"],
                geom_res["effective_ranks_10k_val"]["e26_compat_hk_512d"],
            ),
            2,
        ),
        "gini_top1_vs_g2": round(e26_v["hubness"]["gini_top1"] - g2_v["hubness"]["gini_top1"], 4),
    }
    # Gate passes if E26 clearly improves retrieval quality (>=5% Top-1 or Top-8 MAE10 gain, statistically significant),
    # does not degrade visual state-change transfer, and improves Frozen E24-B1 policy readout
    gate_passed = bool(
        gate_criteria["mae10_top1_sig_better"]
        and (mae10_rel_gain_pct >= 5.0 or mae10_t8_rel_gain_pct >= 5.0)
        and gate_criteria["pred_mse_top1_not_degraded"]
        and (b1_delta < -0.00001)
    )
    gate_criteria["closed_loop_gate_status"] = (
        "RECOMMENDED_PASS (Offline stage complete; ready for E24-B1 closed-loop verification)"
        if gate_passed
        else "NOT_TRIGGERED (Insufficient margin over G2 Cosine on independent Val; skip closed-loop retrain)"
    )

    full_results = {
        "experiment": "e26_offline_eval",
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "val_retrieval_metrics": val_summaries,
        "val_paired_bootstrap": paired_bootstrap_val,
        "within_query_spearman": spearman_res,
        "directional_compatibility": directional_res,
        "geometry_and_separation": geom_res,
        "frozen_b1_policy_val": frozen_b1_val,
        "closed_loop_gate": gate_criteria,
    }
    out_json = E26_EVAL_DIR / "e26_offline_results.json"
    atomic_write_json(full_results, out_json)

    # Compact CSV summary table
    csv_path = E26_EVAL_DIR / "e26_val_summary.csv"
    cols = [
        "method_key",
        "display_name",
        "is_core",
        "mae10_top1",
        "mae10_top8_mean",
        "norm_mae7_top1",
        "norm_mae7_top8_mean",
        "d_act_top1",
        "d_act_top8_mean",
        "same_grip_phase_top1_pct",
        "same_contact_top1_pct",
        "grasp_f1_pct",
        "release_f1_pct",
        "compat_hit_at_1_pct",
        "compat_hit_at_8_pct",
        "xscene_compat_hit1_pct",
        "pred_mse_top1",
        "pred_mse_top8_mean",
        "excess_pred_mse_top1",
        "frozen_b1_cross_mse10",
        "gini_top1",
        "gini_top8",
        "rho_full_dact",
        "rho_full_pred",
        "rho_hard_dact",
        "rho_hard_pred",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for mk in ALL_METHOD_KEYS:
            r = val_summaries[mk]
            sp_m = spearman_res["methods"][mk]
            xs_reg = r["scene_regimes"].get("cross_layout_cross_task", {})
            w.writerow(
                {
                    "method_key": mk,
                    "display_name": r["display_name"],
                    "is_core": r["is_core"],
                    "mae10_top1": r["mae10_top1"],
                    "mae10_top8_mean": r["mae10_top8_mean"],
                    "norm_mae7_top1": r["norm_mae7_top1"],
                    "norm_mae7_top8_mean": r["norm_mae7_top8_mean"],
                    "d_act_top1": r["d_act_top1"],
                    "d_act_top8_mean": r["d_act_top8_mean"],
                    "same_grip_phase_top1_pct": r["same_grip_phase_top1_pct"],
                    "same_contact_top1_pct": r["contact_and_geometry"]["same_contact_top1_pct"],
                    "grasp_f1_pct": r["grasp_phase"]["top1_f1_pct"],
                    "release_f1_pct": r["release_phase"]["top1_f1_pct"],
                    "compat_hit_at_1_pct": r["compat_hit_at_1_pct"],
                    "compat_hit_at_8_pct": r["compat_hit_at_8_pct"],
                    "xscene_compat_hit1_pct": xs_reg.get("compat_hit1_pct", ""),
                    "pred_mse_top1": r["e19_predictor"]["pred_mse_top1"],
                    "pred_mse_top8_mean": r["e19_predictor"]["pred_mse_top8_mean"],
                    "excess_pred_mse_top1": r["e19_predictor"]["excess_pred_mse_top1"],
                    "frozen_b1_cross_mse10": frozen_b1_val[mk]["cross_mse10"],
                    "gini_top1": r["hubness"]["gini_top1"],
                    "gini_top8": r["hubness"]["gini_top8"],
                    "rho_full_dact": sp_m["full_m256"]["rho_neg_d_act"],
                    "rho_full_pred": sp_m["full_m256"]["rho_neg_pred_mse"],
                    "rho_hard_dact": sp_m["hard_top_pool"]["rho_neg_d_act"],
                    "rho_hard_pred": sp_m["hard_top_pool"]["rho_neg_pred_mse"],
                }
            )

    print(
        f"[E26 Eval] Completed in {full_results['elapsed_sec']}s | Gate={gate_criteria['closed_loop_gate_status']}",
        flush=True,
    )
    return full_results


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_full_e26_offline_eval(device=dev, force_tables=False)
