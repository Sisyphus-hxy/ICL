"""E25 Phase A — Unified Zero-Training, Zero-Metadata Offline Behavioral Retrieval.

Compares all retrieval methods over the EXACT SAME V100 video library
(210,701 stride-16 train-only segments), EXACT SAME queries (all 23,390 Val
segments + all 10,491 S5 segments), and EXACT SAME Top-K (K=8).

Strict Anti-Leakage & Fairness Invariants:
  - ZERO Task ID usage in retrieval.
  - ZERO Layout ID usage in retrieval.
  - ZERO Query future frames (retrieval keys are strictly the segment's own frozen embedding).
  - ZERO Val or Test segments in the V100 candidate bank.
  - Strict exclusion of self-episode (`bank_ep == q_ep`) AND overlapping windows
    (`(bank_ep == q_ep) & (|bank_step - q_step| < 16)`), plus verification of zero
    within-Top-K overlapping windows.
  - Action labels are NEVER read except for `oracle_action` (strictly offline upper bound).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.actions import action_10d_to_7d
from e5.train import atomic_write_json
from e20 import DENSE_CACHE_DIR, E5_CACHE_DIR, STAGE2_MEM_H_DIR
from e22.subsets import SUBSET_MANIFEST_PATH, load_subset_episode_indices
from e23 import E23_CACHE_DIR
from e23.action_reusability import (
    ActionReusabilityStats,
    extract_weighted_action_phi,
    fit_action_reusability_stats,
    load_allowed_segment_actions,
)
from e23.audit_and_cache import CAL_SPLIT_PATH
from e24_c.retrieval import _compute_clip_segment_features

from . import (
    ALL_METHOD_KEYS,
    CORE_METHOD_KEYS,
    E25_PHASE_A_DIR,
    E25_TABLES_DIR,
    G2_FULL_CKPT,
    LOCAL_TOP_K,
    LOCAL_WINDOW_LEN,
    METHOD_DISPLAY_NAMES,
    OP_DIM,
)
from .audit import load_e19_reuse_heads_and_predictor


def load_shared_segment_context() -> Dict[str, Any]:
    """Load shared episode/segment index metadata used identically across Phase A & B."""
    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    num_eps = len(episodes)
    s5_eps = np.array(load_subset_episode_indices(5, manifest_path=SUBSET_MANIFEST_PATH), dtype=np.int64)
    val_eps = np.array([i for i, e in enumerate(episodes) if e["fold"] == "val"], dtype=np.int64)
    train_eps = np.array([i for i, e in enumerate(episodes) if e["fold"] == "train"], dtype=np.int64)
    target_eps = np.concatenate([s5_eps, val_eps])

    ep_tasks = np.array([str(e["task"]) for e in episodes], dtype=object)
    ep_layouts = np.array([int(e["layout"]) for e in episodes], dtype=np.int64)
    ep_folds = np.array([str(e["fold"]) for e in episodes], dtype=object)

    mem_offsets = np.load(STAGE2_MEM_H_DIR / "mem_offsets.npy", allow_pickle=False).astype(np.int64)
    mem_lengths = np.load(STAGE2_MEM_H_DIR / "mem_lengths.npy", allow_pickle=False).astype(np.int64)
    anchor_steps = np.load(STAGE2_MEM_H_DIR / "mem_anchor_steps.npy", allow_pickle=False).astype(np.int32)
    ep_lengths = np.load(DENSE_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int64)
    seg_ep_ids = np.repeat(np.arange(num_eps, dtype=np.int64), mem_lengths)

    train_global_seg_idx = np.flatnonzero(ep_folds[seg_ep_ids] == "train").astype(np.int64)
    assert len(train_global_seg_idx) == 210701, f"Expected 210701 V100 train segments, got {len(train_global_seg_idx)}"

    def _gather_ep_segs(ep_arr: np.ndarray) -> np.ndarray:
        chunks = [
            np.arange(int(mem_offsets[ep]), int(mem_offsets[ep]) + int(mem_lengths[ep]), dtype=np.int64)
            for ep in ep_arr.tolist()
        ]
        return np.concatenate(chunks, axis=0)

    s5_global_seg_idx = _gather_ep_segs(s5_eps)
    val_global_seg_idx = _gather_ep_segs(val_eps)
    target_global_seg_idx = np.concatenate([s5_global_seg_idx, val_global_seg_idx], axis=0)

    return {
        "episodes": episodes,
        "num_eps": num_eps,
        "s5_eps": s5_eps,
        "val_eps": val_eps,
        "train_eps": train_eps,
        "target_eps": target_eps,
        "ep_tasks": ep_tasks,
        "ep_layouts": ep_layouts,
        "ep_folds": ep_folds,
        "mem_offsets": mem_offsets,
        "mem_lengths": mem_lengths,
        "anchor_steps": anchor_steps,
        "ep_lengths": ep_lengths,
        "seg_ep_ids": seg_ep_ids,
        "train_global_seg_idx": train_global_seg_idx,
        "s5_global_seg_idx": s5_global_seg_idx,
        "val_global_seg_idx": val_global_seg_idx,
        "target_global_seg_idx": target_global_seg_idx,
    }


def load_action_stats_and_all_actions(ctx: Dict[str, Any]) -> Tuple[ActionReusabilityStats, np.ndarray, np.ndarray, np.ndarray]:
    """Load strictly offline action normalization stats (fit on S5_cal_train) + all segment actions."""
    cal_split = json.loads(CAL_SPLIT_PATH.read_text())
    cal_train_eps = cal_split["cal_train_episode_indices"]
    cal_train_data = load_allowed_segment_actions(cal_train_eps, allowed_episode_ids=cal_train_eps)
    stats = fit_action_reusability_stats(cal_train_data)

    actions_10d = np.load(E5_CACHE_DIR / "actions_10d.npy", allow_pickle=False)
    act_off = np.load(E5_CACHE_DIR / "action_offsets.npy", allow_pickle=False).astype(np.int64)
    seg_ep_ids = ctx["seg_ep_ids"]
    anchor_steps = ctx["anchor_steps"]
    ep_lens = ctx["ep_lengths"]
    n_seg = len(seg_ep_ids)

    a10_seg = np.empty((n_seg, LOCAL_WINDOW_LEN, 10), dtype=np.float32)
    offs16 = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
    for s in range(0, n_seg, 8192):
        e = min(s + 8192, n_seg)
        eps = seg_ep_ids[s:e]
        st = anchor_steps[s:e].astype(np.int64)
        idx = np.minimum(st[:, None] + offs16, np.maximum(ep_lens[eps, None] - 1, 0))
        a10_seg[s:e] = actions_10d[act_off[eps, None] + idx]

    a7_seg = action_10d_to_7d(torch.from_numpy(a10_seg)).numpy().astype(np.float32)
    phi_seg = extract_weighted_action_phi(torch.from_numpy(a7_seg), stats).numpy().astype(np.float32)
    return stats, a10_seg, a7_seg, phi_seg


@torch.inference_mode()
def _topk_matmul_zero_meta(
    *,
    q_mat: torch.Tensor,
    k_bank: torch.Tensor,
    train_global_seg_idx: np.ndarray,
    target_global_seg_idx: np.ndarray,
    seg_ep_ids: np.ndarray,
    anchor_steps: np.ndarray,
    device: torch.device,
    top_k: int = LOCAL_TOP_K,
    batch_size: int = 256,
    q_mat_rev: Optional[torch.Tensor] = None,
    k_bank_rev: Optional[torch.Tensor] = None,
    sym_avg: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact GPU Top-K retrieval by dot product (zero Task ID, zero Layout ID).

    Excludes self-episode (`bank_ep == q_ep`) AND overlapping windows
    (`(bank_ep == q_ep) & (|bank_step - q_step| < 16)`).
    """
    n_tgt = len(target_global_seg_idx)
    bank_ep_gpu = torch.from_numpy(seg_ep_ids[train_global_seg_idx]).to(device)
    bank_st_gpu = torch.from_numpy(anchor_steps[train_global_seg_idx].astype(np.int64)).to(device)
    tgt_ep = seg_ep_ids[target_global_seg_idx]
    tgt_st = anchor_steps[target_global_seg_idx].astype(np.int64)

    k_gpu = k_bank.to(device=device, dtype=torch.float16)
    k_rev_gpu = k_bank_rev.to(device=device, dtype=torch.float16) if (sym_avg and k_bank_rev is not None) else None

    top_global = np.empty((n_tgt, top_k), dtype=np.int32)
    top_score = np.empty((n_tgt, top_k), dtype=np.float32)

    for s in range(0, n_tgt, batch_size):
        e = min(s + batch_size, n_tgt)
        q_b = q_mat[s:e].to(device=device, dtype=torch.float16)
        sims = torch.matmul(q_b, k_gpu.T).float()
        if sym_avg and q_mat_rev is not None and k_rev_gpu is not None:
            q_br = q_mat_rev[s:e].to(device=device, dtype=torch.float16)
            sims = 0.5 * (sims + torch.matmul(q_br, k_rev_gpu.T).float())

        q_ep = torch.from_numpy(tgt_ep[s:e]).to(device)
        q_st = torch.from_numpy(tgt_st[s:e]).to(device)
        same_ep = q_ep[:, None] == bank_ep_gpu[None, :]
        overlap_win = same_ep & ((q_st[:, None] - bank_st_gpu[None, :]).abs() < LOCAL_WINDOW_LEN)
        invalid = same_ep | overlap_win
        sims.masked_fill_(invalid, -1e9)

        vals, idxs = torch.topk(sims, k=top_k, dim=1)
        top_global[s:e] = train_global_seg_idx[idxs.cpu().numpy()].astype(np.int32)
        top_score[s:e] = vals.cpu().numpy().astype(np.float32)

    return top_global, top_score


@torch.inference_mode()
def _topk_oracle_action_l2(
    *,
    phi_all: np.ndarray,
    train_global_seg_idx: np.ndarray,
    target_global_seg_idx: np.ndarray,
    seg_ep_ids: np.ndarray,
    anchor_steps: np.ndarray,
    device: torch.device,
    top_k: int = LOCAL_TOP_K,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact GPU Oracle Action Matching by negative L2 distance `-D_act` in 112D weighted phi space."""
    n_tgt = len(target_global_seg_idx)
    bank_phi = torch.from_numpy(phi_all[train_global_seg_idx]).to(device=device, dtype=torch.float32)
    bank_sq = bank_phi.square().sum(dim=1)  # (N_bank,)
    bank_ep_gpu = torch.from_numpy(seg_ep_ids[train_global_seg_idx]).to(device)
    bank_st_gpu = torch.from_numpy(anchor_steps[train_global_seg_idx].astype(np.int64)).to(device)

    tgt_phi = phi_all[target_global_seg_idx]
    tgt_ep = seg_ep_ids[target_global_seg_idx]
    tgt_st = anchor_steps[target_global_seg_idx].astype(np.int64)

    top_global = np.empty((n_tgt, top_k), dtype=np.int32)
    top_score = np.empty((n_tgt, top_k), dtype=np.float32)

    for s in range(0, n_tgt, batch_size):
        e = min(s + batch_size, n_tgt)
        q_p = torch.from_numpy(tgt_phi[s:e]).to(device=device, dtype=torch.float32)
        q_sq = q_p.square().sum(dim=1, keepdim=True)
        dist_sq = (q_sq + bank_sq[None, :] - 2.0 * torch.matmul(q_p, bank_phi.T)).clamp_min(0.0)
        sims = -torch.sqrt(dist_sq)  # higher score = smaller D_act

        q_ep = torch.from_numpy(tgt_ep[s:e]).to(device)
        q_st = torch.from_numpy(tgt_st[s:e]).to(device)
        same_ep = q_ep[:, None] == bank_ep_gpu[None, :]
        overlap_win = same_ep & ((q_st[:, None] - bank_st_gpu[None, :]).abs() < LOCAL_WINDOW_LEN)
        sims.masked_fill_(same_ep | overlap_win, -1e9)

        vals, idxs = torch.topk(sims, k=top_k, dim=1)
        top_global[s:e] = train_global_seg_idx[idxs.cpu().numpy()].astype(np.int32)
        top_score[s:e] = vals.cpu().numpy().astype(np.float32)

    return top_global, top_score


def _topk_random_zero_meta(
    *,
    train_global_seg_idx: np.ndarray,
    target_global_seg_idx: np.ndarray,
    seg_ep_ids: np.ndarray,
    top_k: int = LOCAL_TOP_K,
    seed: int = 25042,
) -> Tuple[np.ndarray, np.ndarray]:
    """Uniform random cross-episode V100 baseline (zero Task ID, zero Layout ID)."""
    rng = np.random.default_rng(seed)
    n_bank = len(train_global_seg_idx)
    n_tgt = len(target_global_seg_idx)
    bank_eps = seg_ep_ids[train_global_seg_idx]
    tgt_eps = seg_ep_ids[target_global_seg_idx]

    top_global = np.empty((n_tgt, top_k), dtype=np.int32)
    top_score = np.zeros((n_tgt, top_k), dtype=np.float32)
    for i in range(n_tgt):
        qe = int(tgt_eps[i])
        picked: List[int] = []
        while len(picked) < top_k:
            cands = rng.integers(0, n_bank, size=32)
            for c in cands.tolist():
                if int(bank_eps[c]) != qe:
                    g = int(train_global_seg_idx[c])
                    if g not in picked:
                        picked.append(g)
                        if len(picked) == top_k:
                            break
        top_global[i] = np.array(picked, dtype=np.int32)
    return top_global, top_score


def _centered_unit_vecs(
    feat_all: torch.Tensor,
    train_idx: np.ndarray,
    target_idx: np.ndarray,
    *,
    center: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Compute (bank_unit_fp16, target_unit_fp16, train_mean) strictly using V100 train-only mean."""
    bank_f = feat_all[train_idx].float()
    tgt_f = feat_all[target_idx].float()
    if center:
        z_mean = bank_f.mean(dim=0, keepdim=True)
        bank_u = F.normalize((bank_f - z_mean).reshape(len(train_idx), -1), dim=-1).half()
        tgt_u = F.normalize((tgt_f - z_mean).reshape(len(target_idx), -1), dim=-1).half()
        return bank_u, tgt_u, z_mean.squeeze(0).cpu()
    bank_u = F.normalize(bank_f.reshape(len(train_idx), -1), dim=-1).half()
    tgt_u = F.normalize(tgt_f.reshape(len(target_idx), -1), dim=-1).half()
    return bank_u, tgt_u, None


@torch.inference_mode()
def compute_reuse_qk_embeddings(
    g2_mem_b: torch.Tensor,
    indices: np.ndarray,
    q_proj: torch.nn.Module,
    k_proj: torch.nn.Module,
    device: torch.device,
    batch_size: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute normalized `(N, 256)` Q and K reuse embeddings on uncentered `z_op` (exact training formula)."""
    n = len(indices)
    q_out = torch.empty((n, 256), dtype=torch.float16)
    k_out = torch.empty((n, 256), dtype=torch.float16)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        z_op = g2_mem_b[indices[s:e], :, :OP_DIM].to(device=device, dtype=torch.float32).reshape(e - s, -1)
        q = F.normalize(q_proj(z_op), dim=-1).half().cpu()
        k = F.normalize(k_proj(z_op), dim=-1).half().cpu()
        q_out[s:e] = q
        k_out[s:e] = k
    return q_out, k_out


def _pack_ep_maps(
    top_global: np.ndarray,
    top_score: np.ndarray,
    target_eps: np.ndarray,
    mem_lengths: np.ndarray,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    ep_seg_map: Dict[int, np.ndarray] = {}
    ep_score_map: Dict[int, np.ndarray] = {}
    cur = 0
    for ep in target_eps.tolist():
        ln = int(mem_lengths[ep])
        ep_seg_map[int(ep)] = top_global[cur : cur + ln].copy()
        ep_score_map[int(ep)] = top_score[cur : cur + ln].copy()
        cur += ln
    assert cur == len(top_global)
    return ep_seg_map, ep_score_map


def _verify_table_invariants(
    *,
    method_key: str,
    top_global: np.ndarray,
    target_global_seg_idx: np.ndarray,
    seg_ep_ids: np.ndarray,
    anchor_steps: np.ndarray,
    ep_folds: np.ndarray,
) -> None:
    """Hard assertions guaranteeing zero val/test leakage, zero self-episode, zero overlapping windows."""
    ret_eps = seg_ep_ids[top_global]
    q_eps = seg_ep_ids[target_global_seg_idx]
    assert np.all(ep_folds[ret_eps] == "train"), f"[{method_key}] Non-train segment leaked into retrieval!"
    assert np.all(ret_eps != q_eps[:, None]), f"[{method_key}] Self-episode segment leaked into retrieval!"
    # Check zero within-Top-K overlapping windows (same ep and |dt| < 16)
    for row in top_global:
        eps_r = seg_ep_ids[row]
        if len(set(eps_r.tolist())) < len(row):
            steps_r = anchor_steps[row]
            for a in range(len(row)):
                for b in range(a + 1, len(row)):
                    if eps_r[a] == eps_r[b] and abs(int(steps_r[a]) - int(steps_r[b])) < LOCAL_WINDOW_LEN:
                        raise AssertionError(
                            f"[{method_key}] Overlapping windows within Top-K: ep={eps_r[a]}, steps={steps_r[a]},{steps_r[b]}"
                        )


@torch.inference_mode()
def build_phase_a_retrieval_tables(
    device: torch.device = torch.device("cuda"),
    force: bool = False,
) -> Dict[str, Any]:
    """Build and save Phase A retrieval tables for all core + diagnostic methods."""
    t0 = time.monotonic()
    E25_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = E25_PHASE_A_DIR / "phase_a_tables_summary.json"
    if (not force) and summary_path.is_file() and all((E25_TABLES_DIR / f"{k}_top8.pt").is_file() for k in ALL_METHOD_KEYS):
        print(f"[E25 Phase A] All {len(ALL_METHOD_KEYS)} tables exist; loading summary {summary_path}", flush=True)
        return json.loads(summary_path.read_text())

    ctx = load_shared_segment_context()
    train_idx = ctx["train_global_seg_idx"]
    target_idx = ctx["target_global_seg_idx"]
    seg_ep_ids = ctx["seg_ep_ids"]
    anchor_steps = ctx["anchor_steps"]
    ep_folds = ctx["ep_folds"]
    target_eps = ctx["target_eps"]
    mem_lengths = ctx["mem_lengths"]

    print(
        f"[E25 Phase A] V100 bank={len(train_idx):,}, queries={len(target_idx):,} "
        f"(S5={len(ctx['s5_global_seg_idx']):,}, Val={len(ctx['val_global_seg_idx']):,})",
        flush=True,
    )

    # Load frozen latent caches
    g2_full_b = torch.load(E23_CACHE_DIR / "e19_g2_mem_b_fp16.pt", map_location="cpu", weights_only=False)["mem_b"]
    g2_nr_b = torch.load(E23_CACHE_DIR / "g2_no_reuse_mem_b_fp16.pt", map_location="cpu", weights_only=False)["mem_b"]

    # Load E19 Reuse Q/K projections from checkpoint
    reuse_bundle = load_e19_reuse_heads_and_predictor(G2_FULL_CKPT, device=device)
    q_proj, k_proj = reuse_bundle["q_proj"], reuse_bundle["k_proj"]

    # Compute Reuse Q/K normalized embeddings (uncentered z_op, exact training spec)
    t_qk = time.monotonic()
    bank_q, bank_k = compute_reuse_qk_embeddings(g2_full_b, train_idx, q_proj, k_proj, device=device)
    tgt_q, tgt_k = compute_reuse_qk_embeddings(g2_full_b, target_idx, q_proj, k_proj, device=device)
    print(f"[E25 Phase A] Encoded Reuse Q/K embeddings in {time.monotonic()-t_qk:.1f}s", flush=True)

    # Save V100 bank for E19 Reuse Q/K and G2 z_op (for potential Phase C reuse)
    torch.save(
        {
            "experiment": "e25",
            "method_key": "e19_reuse_qk",
            "uses_u95_actions": False,
            "uses_val_or_test_segments": False,
            "num_bank_segments": int(len(train_idx)),
            "train_global_seg_idx": train_idx,
            "bank_ep_ids": seg_ep_ids[train_idx].astype(np.int32),
            "bank_q_fp16": bank_q,
            "bank_k_fp16": bank_k,
            "temp_clamped": float(reuse_bundle["temp_clamped"]),
        },
        E25_TABLES_DIR / "v100_bank_e19_reuse_qk_fp16.pt",
    )

    # Raw CLIP visual segment features
    t_clip = time.monotonic()
    frame_feats = np.load(DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    frame_offs = np.load(DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
    ep_lens = ctx["ep_lengths"]
    clip_16f_mean, clip_4f = _compute_clip_segment_features(
        frame_features_np=frame_feats,
        frame_offsets_np=frame_offs,
        ep_lengths_np=ep_lens,
        seg_ep_ids=seg_ep_ids,
        anchor_steps=anchor_steps,
    )
    seg_v0 = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)["seg_v0"]
    print(f"[E25 Phase A] Prepared CLIP visual features in {time.monotonic()-t_clip:.1f}s", flush=True)

    # Strictly offline Oracle Action phi (NEVER used by any non-oracle method)
    _, _, _, phi_seg = load_action_stats_and_all_actions(ctx)

    summary: Dict[str, Any] = {
        "v100_bank_segments": int(len(train_idx)),
        "s5_query_segments": int(len(ctx["s5_global_seg_idx"])),
        "val_query_segments": int(len(ctx["val_global_seg_idx"])),
        "top_k": LOCAL_TOP_K,
        "uses_task_id": False,
        "uses_layout_id": False,
        "uses_query_future_frames": False,
        "methods": {},
    }

    def _save_method(
        method_key: str,
        top_global: np.ndarray,
        top_score: np.ndarray,
        *,
        uses_gt_actions_oracle: bool = False,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        _verify_table_invariants(
            method_key=method_key,
            top_global=top_global,
            target_global_seg_idx=target_idx,
            seg_ep_ids=seg_ep_ids,
            anchor_steps=anchor_steps,
            ep_folds=ep_folds,
        )
        ep_seg_map, ep_score_map = _pack_ep_maps(top_global, top_score, target_eps, mem_lengths)
        val_sl = slice(len(ctx["s5_global_seg_idx"]), len(target_idx))
        payload = {
            "experiment": "e25",
            "method_key": method_key,
            "display_name": METHOD_DISPLAY_NAMES[method_key],
            "is_core_method": method_key in CORE_METHOD_KEYS,
            "uses_task_id": False,
            "uses_layout_id": False,
            "uses_query_future_frames": False,
            "uses_gt_actions_oracle": bool(uses_gt_actions_oracle),
            "local_top_k": LOCAL_TOP_K,
            "ep_seg_map": ep_seg_map,
            "ep_score_map": ep_score_map,
        }
        if extra_meta:
            payload.update(extra_meta)
        torch.save(payload, E25_TABLES_DIR / f"{method_key}_top8.pt")
        summary["methods"][method_key] = {
            "display_name": METHOD_DISPLAY_NAMES[method_key],
            "is_core": method_key in CORE_METHOD_KEYS,
            "uses_gt_actions_oracle": bool(uses_gt_actions_oracle),
            "val_top1_score_mean": round(float(top_score[val_sl, 0].mean()), 5),
            "val_top8_score_mean": round(float(top_score[val_sl].mean()), 5),
        }
        print(
            f"[E25 Phase A] Built {method_key:<20s} | val_top1_score={top_score[val_sl, 0].mean():.4f} "
            f"| val_top8_score={top_score[val_sl].mean():.4f}",
            flush=True,
        )

    # --- 1. Symmetric Cosine Methods (Centered & Uncentered) ---
    cosine_specs = [
        ("g2_full_cos", g2_full_b, True),
        ("g2_zop_cos", g2_full_b[:, :, :OP_DIM], True),
        ("noreuse_zop_cos", g2_nr_b[:, :, :OP_DIM], True),
        ("noreuse_full_cos", g2_nr_b, True),
        ("g2_zres_cos", g2_full_b[:, :, OP_DIM:], True),
        ("g2_full_cos_raw", g2_full_b, False),
        ("g2_zop_cos_raw", g2_full_b[:, :, :OP_DIM], False),
        ("clip_16f_cos", clip_16f_mean, True),
        ("clip_4f_cos", clip_4f, True),
        ("clip_v0_cos", seg_v0, True),
    ]
    for mkey, feat_t, do_center in cosine_specs:
        bk_u, tg_u, z_mean = _centered_unit_vecs(feat_t, train_idx, target_idx, center=do_center)
        if mkey == "g2_zop_cos":
            torch.save(
                {
                    "experiment": "e25",
                    "method_key": "g2_zop_cos",
                    "uses_u95_actions": False,
                    "uses_val_or_test_segments": False,
                    "num_bank_segments": int(len(train_idx)),
                    "train_global_seg_idx": train_idx,
                    "bank_ep_ids": seg_ep_ids[train_idx].astype(np.int32),
                    "z_mean": z_mean,
                    "bank_unit_fp16": bk_u,
                },
                E25_TABLES_DIR / "v100_bank_g2_zop_fp16.pt",
            )
        top_g, top_s = _topk_matmul_zero_meta(
            q_mat=tg_u,
            k_bank=bk_u,
            train_global_seg_idx=train_idx,
            target_global_seg_idx=target_idx,
            seg_ep_ids=seg_ep_ids,
            anchor_steps=anchor_steps,
            device=device,
        )
        _save_method(mkey, top_g, top_s, extra_meta={"centered": bool(do_center)})
        del bk_u, tg_u

    # --- 2. E19 Reuse Q/K Variants ---
    # 2a. Primary Directed Q->K (A <- B): query uses q_proj, donor bank uses k_proj
    top_g, top_s = _topk_matmul_zero_meta(
        q_mat=tgt_q,
        k_bank=bank_k,
        train_global_seg_idx=train_idx,
        target_global_seg_idx=target_idx,
        seg_ep_ids=seg_ep_ids,
        anchor_steps=anchor_steps,
        device=device,
    )
    _save_method("e19_reuse_qk", top_g, top_s, extra_meta={"direction": "A<-B (q_A . k_B)"})

    # 2b. Reversed Directed K->Q (B <- A): query uses k_proj, donor bank uses q_proj
    top_g, top_s = _topk_matmul_zero_meta(
        q_mat=tgt_k,
        k_bank=bank_q,
        train_global_seg_idx=train_idx,
        target_global_seg_idx=target_idx,
        seg_ep_ids=seg_ep_ids,
        anchor_steps=anchor_steps,
        device=device,
    )
    _save_method("e19_reuse_kq_rev", top_g, top_s, extra_meta={"direction": "B<-A (k_A . q_B)"})

    # 2c. Symmetrized Q/K: 0.5 * (q_A . k_B + k_A . q_B)
    top_g, top_s = _topk_matmul_zero_meta(
        q_mat=tgt_q,
        k_bank=bank_k,
        q_mat_rev=tgt_k,
        k_bank_rev=bank_q,
        sym_avg=True,
        train_global_seg_idx=train_idx,
        target_global_seg_idx=target_idx,
        seg_ep_ids=seg_ep_ids,
        anchor_steps=anchor_steps,
        device=device,
    )
    _save_method("e19_reuse_qk_sym", top_g, top_s, extra_meta={"direction": "0.5*(q_A.k_B + k_A.q_B)"})

    # 2d. Q-Q and K-K symmetric cosine in 256D Reuse projection space
    top_g, top_s = _topk_matmul_zero_meta(
        q_mat=tgt_q,
        k_bank=bank_q,
        train_global_seg_idx=train_idx,
        target_global_seg_idx=target_idx,
        seg_ep_ids=seg_ep_ids,
        anchor_steps=anchor_steps,
        device=device,
    )
    _save_method("e19_reuse_qq", top_g, top_s, extra_meta={"direction": "q_A . q_B"})

    top_g, top_s = _topk_matmul_zero_meta(
        q_mat=tgt_k,
        k_bank=bank_k,
        train_global_seg_idx=train_idx,
        target_global_seg_idx=target_idx,
        seg_ep_ids=seg_ep_ids,
        anchor_steps=anchor_steps,
        device=device,
    )
    _save_method("e19_reuse_kk", top_g, top_s, extra_meta={"direction": "k_A . k_B"})

    # --- 3. Oracle Action Matching (Strictly Offline Diagnostic Upper Bound) ---
    top_g, top_s = _topk_oracle_action_l2(
        phi_all=phi_seg,
        train_global_seg_idx=train_idx,
        target_global_seg_idx=target_idx,
        seg_ep_ids=seg_ep_ids,
        anchor_steps=anchor_steps,
        device=device,
    )
    _save_method("oracle_action", top_g, top_s, uses_gt_actions_oracle=True)

    # --- 4. Random V100 Baseline ---
    top_g, top_s = _topk_random_zero_meta(
        train_global_seg_idx=train_idx,
        target_global_seg_idx=target_idx,
        seg_ep_ids=seg_ep_ids,
    )
    _save_method("random_v100", top_g, top_s)

    summary["elapsed_sec"] = round(time.monotonic() - t0, 2)
    atomic_write_json(summary, summary_path)
    print(f"[E25 Phase A] Completed all {len(ALL_METHOD_KEYS)} tables in {summary['elapsed_sec']}s", flush=True)
    return summary


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    build_phase_a_retrieval_tables(device=dev, force=False)
