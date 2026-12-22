#!/usr/bin/env python3
"""D9 Phase 0: Training-Free & Lightweight-Probe Feasibility Diagnosis (STRICTLY VAL-ONLY).

Zero test-set episodes are ever loaded or touched (`ep_split == 0` on Combination Val,
`split == "val"` on Goal Chain Val).

Evaluates:
  1. Frozen D3-CellReuse (`latest_full.pt` EMA) native `forward_pred` on original `tgt_reuse`
     under Self, Cross, and Null conditions -> `Delta_ij(s) = L_cross(i,j,s) - L_self(i,s)`.
  2. Candidate visual prediction targets in unified `(T, S)` form via BOTH:
       (a) Training-free offline visual target difference `d_vis(Y_i(t,s), Y_j(t,s))`
       (b) Out-of-fold (2-fold episode-disjoint on Val) lightweight shared 4-subframe Predictor
           on frozen D3 `z_op` + strictly frame-0 static context -> exact
           `L_self(i,t,s)`, `L_cross(i,j,t,s)`, `L_null(i,t,s)`, `Delta_ij(t,s)`.

Candidate visual targets compared:
  - `tgt_reuse_d3`          : Original D3 `tgt_reuse` (post-block, T=1, native D3 predictor + vis diff)
  - `dino_dyn_curr4f`       : 4-subframe DINO dynamic change on CURRENT block `[curr_1, curr_2, curr_3, fut_0]` vs `curr_0` + adj diff
  - `dino_dyn_fut4f`        : 4-subframe DINO dynamic change on POST-BLOCK `[fut_0, fut_1, fut_2, fut_3]` vs `curr_0` + adj diff
  - `rel3x3_ssm_ref_curr4f` : D7 `rel3x3_ssm_ref` on CURRENT block `[curr_1, curr_2, curr_3, fut_0]` vs `curr_0` + adj diff
  - `rel3x3_ssm_ref_fut4f`  : Exact D7 `rel3x3_ssm_ref` on POST-BLOCK `[fut_0, fut_1, fut_2, fut_3]` vs `curr_0` + adj diff
  - `dino_ssm_curr4f`       : Unified 4-subframe DINO dynamic change + `rel3x3_ssm_ref` on CURRENT block

Four Phase-0 Core Verifications:
  V1. BiB Release: `SameLoc_DiffContainer` has overall positive Gain vs Null, yet exhibits
      high local substitution cost `Delta_ij(t,s)` (especially in `cam1` contact & late sub-frames).
  V2. `CrossLoc_SameContainer` has lower substitution cost than `SameLoc_DiffContainer` in
      contact-related regions (`cam1` eye-in-hand), opposite to `cam0` (agentview location).
  V3. Substantial within-pair spatio-temporal reusability heterogeneity inside individual `(i, j)` pairs.
  V4. Goal Chain shared-background (`same layout`): substitution cost separates different
      execution stages (`SameBG_DiffStage` > `SameBG_SameStage`).
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d2.model import make_static_twin_p4x4
from exp_d.d3 import BG_SALIENCY_FLOOR, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import compute_self_supervised_saliency
from exp_d.d6.eval_offline import _load_full_model_ema as load_d3_full_ema
from exp_d.d6_3 import D63_CACHE_DIR
from exp_d.d7.interaction_signals import _REL1_D2, _REL1_IDX, _REL1_VAL, _prep_spatial_feats

from exp_d.d9 import (
    D3_CELL_REUSE_FULL_CKPT,
    D9_PHASE0_DIR,
    DEFAULT_SEED,
    ensure_dirs,
)


# ---------------------------------------------------------------------------
# Pure-Visual Target Extractors (Strictly frame-0 reference, zero labels)
# ---------------------------------------------------------------------------

def extract_dino_dyn_4f(
    clip_curr: torch.Tensor,
    clip_fut: torch.Tensor,
    *,
    horizon: str = "curr",
    center_view: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract 4-subframe DINO dynamic changes `(B, 4, 32, 768)` and adjacent diffs `(B, 4, 32, 768)`.

    Args:
        clip_curr: `(B, 4, 2, 16, 768)` current 16-frame chunk `[f0, f1, f2, f3]`.
        clip_fut : `(B, 4, 2, 16, 768)` next 16-frame chunk `[f4, f5, f6, f7]`.
        horizon  : `"curr"` -> targets `[f1, f2, f3, f4]` (current block `t+4..t+16`);
                   `"fut"`  -> targets `[f4, f5, f6, f7]` (post-block `t+16..t+28`).
    Returns:
        ref_diff : `(B, 4, 32, 768)` cumulative change `x_k - x_0`
        step_diff: `(B, 4, 32, 768)` adjacent step change `x_k - x_{k-1}` (for `fut`, step 0 is `f4 - f0`)
    """
    B = clip_curr.shape[0]
    x0 = _prep_spatial_feats(clip_curr[:, 0], center_view=center_view)  # (B, 2, 16, 768)
    if horizon == "curr":
        seq = torch.cat([clip_curr[:, 1:4], clip_fut[:, :1]], dim=1)  # (B, 4, 2, 16, 768)
    elif horizon == "fut":
        seq = clip_fut  # (B, 4, 2, 16, 768)
    else:
        raise ValueError(f"Unknown horizon={horizon!r}")

    xs = _prep_spatial_feats(seq, center_view=center_view)  # (B, 4, 2, 16, 768)
    ref_diff = (xs - x0[:, None]).reshape(B, 4, NUM_SPATIAL_TOKENS, DINO_DIM)
    prev = torch.cat([x0[:, None], xs[:, :-1]], dim=1)
    step_diff = (xs - prev).reshape(B, 4, NUM_SPATIAL_TOKENS, DINO_DIM)
    return ref_diff, step_diff


def extract_rel3x3_ssm_4f(
    clip_curr: torch.Tensor,
    clip_fut: torch.Tensor,
    *,
    horizon: str = "curr",
    sigma: float = 1.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract 4-subframe translation-equivariant 3x3 local SSM diffs `(B, 4, 32, 8)`.

    Computes `dA_ref[t, s, k] = w_k * (A_{t}(p, nbr_k) - A_0(p, nbr_k))` and
    `dA_step[t, s, k] = dA_ref[t] - dA_ref[t-1]` (with `dA_ref[-1] = 0`).
    """
    B = clip_curr.shape[0]
    dev = clip_curr.device
    x0 = _prep_spatial_feats(clip_curr[:, 0], center_view=True)  # (B, 2, 16, 768)
    if horizon == "curr":
        seq = torch.cat([clip_curr[:, 1:4], clip_fut[:, :1]], dim=1)
    elif horizon == "fut":
        seq = clip_fut
    else:
        raise ValueError(f"Unknown horizon={horizon!r}")
    xs = _prep_spatial_feats(seq.permute(0, 2, 1, 3, 4), center_view=True)  # (B, 2, 4, 16, 768)
    A_s = torch.matmul(xs, xs.transpose(-1, -2))  # (B, 2, 4, 16, 16)
    A_0 = torch.matmul(x0, x0.transpose(-1, -2)).unsqueeze(2)  # (B, 2, 1, 16, 16)
    dA_ref_mat = A_s - A_0  # (B, 2, 4, 16, 16)

    idx = _REL1_IDX.to(dev)
    val = _REL1_VAL.to(dev)
    d2 = _REL1_D2.to(dev)
    w = val * torch.exp(-d2 / (2.0 * float(sigma) ** 2))  # (16, 8)
    K_rel = idx.shape[1]

    idx_exp = idx.view(1, 1, 1, 16, K_rel).expand(B, 2, 4, 16, K_rel)
    dA_ref = torch.gather(dA_ref_mat, dim=-1, index=idx_exp) * w.view(1, 1, 1, 16, K_rel)
    # Permute (B, 2, 4, 16, 8) -> (B, 4, 32, 8)
    dA_ref = dA_ref.permute(0, 2, 1, 3, 4).reshape(B, 4, NUM_SPATIAL_TOKENS, K_rel)
    zero_prev = torch.zeros_like(dA_ref[:, :1])
    dA_step = dA_ref - torch.cat([zero_prev, dA_ref[:, :-1]], dim=1)
    return dA_ref, dA_step


# ---------------------------------------------------------------------------
# Stats Helpers
# ---------------------------------------------------------------------------

def _auc_and_d(pos: np.ndarray, neg: np.ndarray) -> Dict[str, Any]:
    p = pos[np.isfinite(pos)]
    n = neg[np.isfinite(neg)]
    if len(p) < 5 or len(n) < 5:
        return {"auc": float("nan"), "d": float("nan"), "gap": float("nan"), "n_pos": int(len(p)), "n_neg": int(len(n))}
    order = np.argsort(np.concatenate([p, n]))
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1, dtype=np.float64)
    u = ranks[: len(p)].sum() - len(p) * (len(p) + 1) / 2.0
    auc = float(u / (len(p) * len(n)))
    sp = float(np.sqrt(0.5 * (p.var() + n.var()) + 1e-12))
    d = float((p.mean() - n.mean()) / sp)
    return {
        "auc": round(auc, 4),
        "d": round(d, 3),
        "gap": round(float(p.mean() - n.mean()), 5),
        "mean_pos": round(float(p.mean()), 5),
        "mean_neg": round(float(n.mean()), 5),
        "n_pos": int(len(p)),
        "n_neg": int(len(n)),
    }


def _paired_query_contrast(
    q_ids: np.ndarray,
    vals: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
) -> Dict[str, Any]:
    """Within-query paired contrast: mean_a(q) - mean_b(q) across queries having both A and B."""
    qa = defaultdict(list)
    qb = defaultdict(list)
    for i in np.where(mask_a)[0]:
        if np.isfinite(vals[i]):
            qa[int(q_ids[i])].append(float(vals[i]))
    for i in np.where(mask_b)[0]:
        if np.isfinite(vals[i]):
            qb[int(q_ids[i])].append(float(vals[i]))
    common = sorted(set(qa.keys()) & set(qb.keys()))
    if len(common) < 5:
        return {"n_q": len(common), "diff": float("nan"), "p": float("nan")}
    va = np.array([np.mean(qa[q]) for q in common], dtype=np.float64)
    vb = np.array([np.mean(qb[q]) for q in common], dtype=np.float64)
    diff = va - vb
    try:
        _, pv = wilcoxon(diff)
    except Exception:
        pv = 1.0
    return {
        "n_q": int(len(common)),
        "mean_a": round(float(va.mean()), 5),
        "mean_b": round(float(vb.mean()), 5),
        "diff": round(float(diff.mean()), 5),
        "frac_a_gt_b": round(float((diff > 0).mean()), 4),
        "p": float(f"{pv:.2e}") if pv < 1e-3 else round(float(pv), 5),
    }


# ---------------------------------------------------------------------------
# Strict Val-Only Data Loaders (Combo Val 670 eps + Chain Val 500 eps)
# ---------------------------------------------------------------------------

def load_combo_val_data(
    d3_model: nn.Module,
    device: torch.device,
) -> Dict[str, Any]:
    """Load strictly Combination Val (`ep_split == 0`, 670 eps, ZERO test eps) + frozen D3 features."""
    meta = torch.load(D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    ch = meta["ch"]
    ep = meta["ep"]

    val_ch_idx = np.where((ch["split"] == 0) & ch["has_next"])[0]
    val_ep_indices = sorted(set(int(x) for x in ch["ep_idx"][val_ch_idx].tolist()))
    assert all(int(ep["split"][ei]) == 0 for ei in val_ep_indices), "TEST LEAKAGE in Combo Val!"

    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    N = len(val_ch_idx)
    clip_curr = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)
    clip_fut = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)

    g2l = {int(g): i for i, g in enumerate(val_ch_idx.tolist())}
    mm_cache: Dict[str, np.ndarray] = {}
    for ei in val_ep_indices:
        gid = int(ep["gid"][ei])
        rec = p4x4_idx.records_by_gid[gid]
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        ep_arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
        cs, ce = int(ep["chunk_start"][ei]), int(ep["chunk_end"][ei])
        M = int(ep["M"][ei])
        for g_ch in range(cs, ce):
            if g_ch not in g2l:
                continue
            loc_i = g2l[g_ch]
            m = int(ch["m"][g_ch])
            idx_c = np.minimum(4 * m + np.arange(CHUNK_FRAMES_S4), ln - 1)
            idx_f = np.minimum(4 * min(m + 1, M - 1) + np.arange(CHUNK_FRAMES_S4), ln - 1)
            clip_curr[loc_i] = torch.from_numpy(ep_arr[idx_c])
            clip_fut[loc_i] = torch.from_numpy(ep_arr[idx_f])
    mm_cache.clear()

    # Load frozen D3 z_op, ctx_reuse, tgt_reuse, saliency gate
    d3_cache = torch.load(D63_CACHE_DIR / "model_d3_cell_reuse.pt", map_location="cpu", weights_only=False)
    z_op_raw = d3_cache["z_op"][val_ch_idx].float()         # (N, 32, 384)
    gate = meta["saliency_gate"][val_ch_idx].float()        # (N, 32)
    top_idx = meta["saliency_top_idx"][val_ch_idx].long()   # (N, 8)
    ctx_reuse = meta["ctx_reuse"][val_ch_idx].float()       # (N, 32, 384)
    tgt_reuse = meta["tgt_reuse"][val_ch_idx].float()       # (N, 32, 384)
    z_op_gated = z_op_raw * gate.unsqueeze(-1)

    gc_vocab = meta["vocab"]["goal_container_names"]
    def _coarse_c(cid: int) -> str:
        nm = gc_vocab[int(cid)]
        if nm == "black_bowl":
            return "black_bowl"
        if nm.startswith("main_table_"):
            return "table_region"
        return nm

    ccls = np.array([_coarse_c(c) for c in ch["goal_container_id"][val_ch_idx]])

    out = {
        "N": N,
        "n_eps": len(val_ep_indices),
        "clip_curr": clip_curr,
        "clip_fut": clip_fut,
        "z_op_raw": z_op_raw,
        "z_op_gated": z_op_gated,
        "gate": gate,
        "top_idx": top_idx,
        "ctx_reuse": ctx_reuse,
        "tgt_reuse": tgt_reuse,
        "ep_id": ch["gid"][val_ch_idx].astype(np.int64),
        "task_id": ch["task_id"][val_ch_idx].astype(np.int64),
        "macro_stage": ch["macro_stage"][val_ch_idx].astype(np.int64),
        "is_bib": ch["is_bib"][val_ch_idx].astype(bool),
        "src_loc_id": ch["src_loc_id"][val_ch_idx].astype(np.int64),
        "goal_loc_id": ch["goal_loc_id"][val_ch_idx].astype(np.int64),
        "goal_exact_id": ch["goal_exact_id"][val_ch_idx].astype(np.int64),
        "ccls": ccls,
    }
    del meta, d3_cache
    return out


def build_combo_val_release_pairs(combo: Dict[str, Any], seed: int = 9001) -> Dict[str, np.ndarray]:
    """Build stratified cross-task Release Val pair pool covering all 5 geometric/container buckets."""
    rng = np.random.default_rng(seed)
    loc_rel = np.where(combo["macro_stage"] == 3)[0]
    tid = combo["task_id"][loc_rel]
    src = combo["src_loc_id"][loc_rel]
    gex = combo["goal_exact_id"][loc_rel]
    gloc = combo["goal_loc_id"][loc_rel]
    bib = combo["is_bib"][loc_rel]
    ccls = combo["ccls"][loc_rel]

    q_list, d_list, btype_list = [], [], []
    # Bucket codes:
    # 0 = Exact_DS_SG (diff src, exact same goal container+loc)
    # 1 = SameLoc_DiffContainer (same goal_loc, opp bib)
    # 2 = CrossLoc_SameContainer (diff goal_loc, same container class)
    # 3 = DiffLoc_DiffContainer (diff src, diff goal_loc, diff container)
    # 4 = SS_DG (same src, diff goal_loc)
    for ii in range(len(loc_rel)):
        valid = tid != tid[ii]  # strictly cross-task & cross-episode
        m_ss = src == src[ii]
        m_gex = gex == gex[ii]
        m_gloc = gloc == gloc[ii]
        m_ccls = ccls == ccls[ii]
        m_obib = bib != bib[ii]

        buckets = [
            (0, valid & (~m_ss) & m_gex, 16),
            (1, valid & m_gloc & m_obib, 16),
            (2, valid & (~m_gloc) & m_ccls, 16),
            (3, valid & (~m_ss) & (~m_gloc) & (~m_ccls), 12),
            (4, valid & m_ss & (~m_gloc), 10),
        ]
        seen = set()
        for bcode, bmask, max_k in buckets:
            cands = np.where(bmask)[0]
            if len(cands) == 0:
                continue
            take = cands if len(cands) <= max_k else rng.choice(cands, size=max_k, replace=False)
            for jj in take.tolist():
                if jj in seen:
                    continue
                seen.add(jj)
                q_list.append(int(loc_rel[ii]))
                d_list.append(int(loc_rel[jj]))
                btype_list.append(bcode)

    q_arr = np.array(q_list, dtype=np.int64)
    d_arr = np.array(d_list, dtype=np.int64)
    bt_arr = np.array(btype_list, dtype=np.int64)
    return {
        "q": q_arr,
        "d": d_arr,
        "bucket": bt_arr,
        "q_is_bib": combo["is_bib"][q_arr],
        "d_is_bib": combo["is_bib"][d_arr],
        "same_goal_exact": combo["goal_exact_id"][q_arr] == combo["goal_exact_id"][d_arr],
        "same_goal_loc": combo["goal_loc_id"][q_arr] == combo["goal_loc_id"][d_arr],
        "same_container": combo["ccls"][q_arr] == combo["ccls"][d_arr],
    }


@torch.inference_mode()
def load_chain_val_data(
    d3_model: nn.Module,
    device: torch.device,
    *,
    max_eps: int = 500,
    seed: int = 9002,
) -> Dict[str, Any]:
    """Load strictly Goal Chain Val (`split == 'val'`, ZERO test eps) with layout & macro_stage GT."""
    gt_path = REPO_ROOT / "exp_d/d8/outputs/phase0/phase0_val_gt.pkl"
    with open(gt_path, "rb") as f:
        d8gt = pickle.load(f)
    assert bool(d8gt["strict_val_only"]) and (not bool(d8gt["contains_test_episodes"]))
    eps_dict = d8gt["benchmarks"]["chain"]["episodes"]

    # Keep episodes that have valid multi-stage annotations (macro_stage_20hz has >= 2 stages & s4_len >= 9)
    valid_gids = []
    by_layout = defaultdict(list)
    for gid, e in eps_dict.items():
        assert e["split"] == "val", f"Non-val episode {gid} in Chain Val!"
        if int(e["s4_len"]) >= 9 and len(np.unique(e["macro_stage_20hz"])) >= 2:
            valid_gids.append(int(gid))
            by_layout[int(e["layout"])].append(int(gid))

    # Stratified sample across layouts so every layout has multiple episodes for SameBG cross-ep pairs
    rng = np.random.default_rng(seed)
    chosen_gids: List[int] = []
    layouts = sorted(by_layout.keys())
    per_lay = max(2, max_eps // max(len(layouts), 1))
    for lay in layouts:
        glist = sorted(by_layout[lay])
        if len(glist) <= per_lay:
            chosen_gids.extend(glist)
        else:
            chosen_gids.extend(rng.choice(glist, size=per_lay, replace=False).tolist())
    if len(chosen_gids) < max_eps:
        rem = sorted(set(valid_gids) - set(chosen_gids))
        need = min(max_eps - len(chosen_gids), len(rem))
        if need > 0:
            chosen_gids.extend(rng.choice(rem, size=need, replace=False).tolist())
    chosen_gids = sorted(chosen_gids[:max_eps])

    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="chain")
    # Build chunk index list (every fixed-16 chunk with has_next)
    chunk_meta = []
    for gid in chosen_gids:
        e = eps_dict[gid]
        ln = int(e["s4_len"])
        M = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
        ms_20hz = e["macro_stage_20hz"]
        T_raw = len(ms_20hz)
        for m in range(M - 1):
            # Majority macro stage within current 16-frame chunk [16*m : 16*(m+1)]
            r0 = min(16 * m, T_raw - 1)
            r1 = min(16 * (m + 1), T_raw)
            seg_st = ms_20hz[r0:r1]
            vals, cnts = np.unique(seg_st, return_counts=True)
            st_maj = int(vals[np.argmax(cnts)])
            chunk_meta.append((gid, m, M, ln, int(e["layout"]), st_maj))

    N = len(chunk_meta)
    clip_curr = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)
    clip_fut = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)
    ep_id = np.empty(N, dtype=np.int64)
    layout_id = np.empty(N, dtype=np.int64)
    stage_id = np.empty(N, dtype=np.int64)

    by_gid = defaultdict(list)
    for idx_i, row in enumerate(chunk_meta):
        by_gid[row[0]].append((idx_i, row))

    mm_cache: Dict[str, np.ndarray] = {}
    for gid in chosen_gids:
        rec = p4x4_idx.records_by_gid[gid]
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        ep_arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
        for idx_i, (_, m, M, _, lay, st_m) in by_gid[gid]:
            idx_c = np.minimum(4 * m + np.arange(CHUNK_FRAMES_S4), ln - 1)
            idx_f = np.minimum(4 * min(m + 1, M - 1) + np.arange(CHUNK_FRAMES_S4), ln - 1)
            clip_curr[idx_i] = torch.from_numpy(ep_arr[idx_c])
            clip_fut[idx_i] = torch.from_numpy(ep_arr[idx_f])
            ep_id[idx_i] = gid
            layout_id[idx_i] = lay
            stage_id[idx_i] = st_m
    mm_cache.clear()

    # Encode with frozen D3 EMA encoder & frozen E0 anchor
    z_op_raw = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float32)
    ctx_reuse = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float32)
    tgt_reuse = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float32)
    gate = torch.empty((N, NUM_SPATIAL_TOKENS), dtype=torch.float32)
    top_idx = torch.empty((N, TOP_K_ACTIVE_CELLS), dtype=torch.long)

    d3_model.eval()
    for s in range(0, N, 128):
        e = min(s + 128, N)
        cc = clip_curr[s:e].to(device=device, dtype=torch.float32)
        cf = clip_fut[s:e].to(device=device, dtype=torch.float32)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            b_t = d3_model.encode_local_behavior(cc, None)
        anc = d3_model.encode_e38b_anchor_signals(cc, None, cf, None)
        g_b, ti_b, _, _ = compute_self_supervised_saliency(
            anc["tgt_reuse"], top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
        )
        z_op_raw[s:e] = b_t[:, :, CTX_DIM:].float().cpu()
        ctx_reuse[s:e] = anc["ctx_reuse"].float().cpu()
        tgt_reuse[s:e] = anc["tgt_reuse"].float().cpu()
        gate[s:e] = g_b.float().cpu()
        top_idx[s:e] = ti_b.cpu()

    z_op_gated = z_op_raw * gate.unsqueeze(-1)
    return {
        "N": N,
        "n_eps": len(chosen_gids),
        "n_layouts": len(np.unique(layout_id)),
        "clip_curr": clip_curr,
        "clip_fut": clip_fut,
        "z_op_raw": z_op_raw,
        "z_op_gated": z_op_gated,
        "gate": gate,
        "top_idx": top_idx,
        "ctx_reuse": ctx_reuse,
        "tgt_reuse": tgt_reuse,
        "ep_id": ep_id,
        "layout_id": layout_id,
        "stage_id": stage_id,
    }


def build_chain_val_samebg_pairs(chain: Dict[str, Any], seed: int = 9003, max_q: int = 1200) -> Dict[str, np.ndarray]:
    """Build Goal Chain Val Same-Background (`same layout`, `diff episode`) SameStage vs DiffStage pairs."""
    rng = np.random.default_rng(seed)
    N = chain["N"]
    lay = chain["layout_id"]
    ep = chain["ep_id"]
    st = chain["stage_id"]

    by_lay = defaultdict(list)
    for i in range(N):
        by_lay[int(lay[i])].append(i)

    q_pool = rng.choice(N, size=min(max_q, N), replace=False)
    q_list, d_list, same_st_list, same_ep_list = [], [], [], []
    for qi in q_pool.tolist():
        members = np.array(by_lay[int(lay[qi])], dtype=np.int64)
        diff_ep = members[ep[members] != ep[qi]]
        if len(diff_ep) < 4:
            continue
        ss = diff_ep[st[diff_ep] == st[qi]]
        ds = diff_ep[st[diff_ep] != st[qi]]
        if len(ss) == 0 or len(ds) == 0:
            continue
        k_ss = min(6, len(ss))
        k_ds = min(6, len(ds))
        for dj in rng.choice(ss, size=k_ss, replace=False).tolist():
            q_list.append(qi)
            d_list.append(dj)
            same_st_list.append(1)
            same_ep_list.append(0)
        for dj in rng.choice(ds, size=k_ds, replace=False).tolist():
            q_list.append(qi)
            d_list.append(dj)
            same_st_list.append(0)
            same_ep_list.append(0)

    return {
        "q": np.array(q_list, dtype=np.int64),
        "d": np.array(d_list, dtype=np.int64),
        "same_stage": np.array(same_st_list, dtype=bool),
        "same_ep": np.array(same_ep_list, dtype=bool),
    }


# ---------------------------------------------------------------------------
# Lightweight 4-Subframe Diagnostic Probe Predictor (2-Fold Ep-Disjoint on Val)
# ---------------------------------------------------------------------------

class Phase0Shared4FrameProbe(nn.Module):
    """Lightweight shared 4-subframe x 32-cell FiLM Predictor for Phase 0 target comparison.

    Query condition is STRICTLY frame-0 static context (`ctx_0` from E0(frame0) + frame-0 DINO).
    Donor condition is frozen D3 `z_op` (384D per cell + foreground-weighted global summary).
    Outputs `(B, 4, 32, out_dim)` preserving 4-subframe temporal structure & adjacent diffs!
    """

    def __init__(
        self,
        out_dim: int,
        ctx_dim: int = OP_DIM,
        dino_dim: int = DINO_DIM,
        z_dim: int = OP_DIM,
        hidden_dim: int = 384,
        num_frames: int = 4,
        num_cells: int = NUM_SPATIAL_TOKENS,
    ):
        super().__init__()
        self.out_dim = int(out_dim)
        self.num_frames = int(num_frames)
        self.num_cells = int(num_cells)
        self.hidden_dim = int(hidden_dim)

        self.ctx_proj = nn.Sequential(
            nn.LayerNorm(ctx_dim + dino_dim),
            nn.Linear(ctx_dim + dino_dim, hidden_dim),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, num_cells, hidden_dim) * 0.02)
        self.time_emb = nn.Parameter(torch.randn(1, num_frames, 1, hidden_dim) * 0.02)

        self.d_proj = nn.Sequential(
            nn.LayerNorm(z_dim),
            nn.Linear(z_dim, hidden_dim),
            nn.GELU(),
        )
        self.d_global = nn.Linear(hidden_dim, hidden_dim)
        self.film = nn.Linear(hidden_dim, 2 * hidden_dim)
        # Temporal refinement across the 4 sub-frames per cell
        self.temp_mix = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(
        self,
        ctx_e0: torch.Tensor,
        frame0_dino: torch.Tensor,
        z_donor: torch.Tensor,
        gate_donor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            ctx_e0     : `(B, 32, 384)` E0(clip_curr[:, :1]).z_op (strictly frame 0)
            frame0_dino: `(B, 32, 768)` clip_curr[:, 0] (strictly frame 0)
            z_donor    : `(B, 32, 384)` donor (or self or zero) gated z_op
            gate_donor : `(B, 32)` optional saliency weights for global pooling
        Returns:
            pred       : `(B, 4, 32, out_dim)`
        """
        B = ctx_e0.shape[0]
        hc = self.ctx_proj(torch.cat([ctx_e0.float(), frame0_dino.float()], dim=-1)) + self.pos_emb  # (B, 32, H)
        hd_loc = self.d_proj(z_donor.float())  # (B, 32, H)
        if gate_donor is not None:
            w = gate_donor.float()
            w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            hd_g = (hd_loc * w.unsqueeze(-1)).sum(dim=1, keepdim=True)
        else:
            hd_g = hd_loc.mean(dim=1, keepdim=True)
        hd = hd_loc + self.d_global(hd_g)  # (B, 32, H)
        gamma, beta = self.film(hd).chunk(2, dim=-1)  # (B, 32, H)
        h0 = hc * (1.0 + 0.5 * torch.tanh(gamma)) + beta + 0.5 * hd  # (B, 32, H)
        h_t = h0[:, None, :, :] + self.time_emb  # (B, 4, 32, H)
        h_t = h_t + self.temp_mix(h_t)
        return self.head(h_t)


def per_ts_loss(pred: torch.Tensor, target: torch.Tensor, diff_weight: float = 0.5) -> torch.Tensor:
    """Compute per-(sample, t, s) loss combining cumulative ref trajectory + adjacent sub-frame diff.

    Args:
        pred, target: `(B, T, S, D)`
    Returns:
        loss_ts     : `(B, T, S)` float32
    """
    p = pred.float()
    t = target.float()
    mse_ref = (p - t).square().mean(dim=-1)  # (B, T, S)
    if p.shape[1] > 1 and diff_weight > 0.0:
        z0 = torch.zeros_like(p[:, :1])
        dp = p - torch.cat([z0, p[:, :-1]], dim=1)
        dt = t - torch.cat([z0, t[:, :-1]], dim=1)
        mse_step = (dp - dt).square().mean(dim=-1)
        return mse_ref + float(diff_weight) * mse_step
    return mse_ref


def _compute_fg_pooled_zop(z_op_gated: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Foreground-weighted pooled normalized `z_op` (B, 384) for direct cosine cross-demo routing."""
    w = gate.float()
    w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    pooled = (z_op_gated.float() * w.unsqueeze(-1)).sum(dim=1)
    return F.normalize(pooled, dim=-1, eps=1e-6)


def train_and_eval_2fold_probe(
    *,
    name: str,
    target_combo: torch.Tensor,   # (N_co, T, 32, D)
    target_chain: torch.Tensor,   # (N_ch, T, 32, D)
    combo: Dict[str, Any],
    chain: Dict[str, Any],
    combo_pairs: Dict[str, np.ndarray],
    chain_pairs: Dict[str, np.ndarray],
    device: torch.device,
    steps_per_fold: int = 450,
    batch_size: int = 256,
    diff_weight: float = 0.5,
    seed: int = 9100,
) -> Dict[str, Any]:
    """Train 2-fold ep-disjoint shared Predictor on Val (Combo+Chain) and return out-of-fold Delta_ij(t,s)."""
    t0 = time.monotonic()
    N_co = combo["N"]
    N_ch = chain["N"]
    T, S, D = target_combo.shape[1:]

    # RMS normalize target using Val statistics (stop-grad constant)
    rms_co = float(target_combo.float().square().mean().sqrt().clamp_min(1e-4).item())
    rms_ch = float(target_chain.float().square().mean().sqrt().clamp_min(1e-4).item())
    rms = float(math.sqrt(0.5 * (rms_co ** 2 + rms_ch ** 2)))
    Y_co = (target_combo.float() / rms)
    Y_ch = (target_chain.float() / rms)

    # Frame-0 DINO (strictly frame 0)
    F0_co = combo["clip_curr"][:, 0].float().reshape(N_co, NUM_SPATIAL_TOKENS, DINO_DIM)
    F0_ch = chain["clip_curr"][:, 0].float().reshape(N_ch, NUM_SPATIAL_TOKENS, DINO_DIM)

    # Ep-disjoint 2-fold split
    co_eps = sorted(set(combo["ep_id"].tolist()))
    ch_eps = sorted(set(chain["ep_id"].tolist()))
    rng = np.random.default_rng(seed)
    co_ep_fold = {e: int(i % 2) for i, e in enumerate(rng.permutation(co_eps).tolist())}
    ch_ep_fold = {e: int(i % 2) for i, e in enumerate(rng.permutation(ch_eps).tolist())}
    co_fold = np.array([co_ep_fold[int(e)] for e in combo["ep_id"]], dtype=np.int64)
    ch_fold = np.array([ch_ep_fold[int(e)] for e in chain["ep_id"]], dtype=np.int64)

    # Precompute foreground-pooled normalized z_op for in-batch cross-demo donor matching during probe training
    co_zpool = _compute_fg_pooled_zop(combo["z_op_gated"], combo["gate"])
    ch_zpool = _compute_fg_pooled_zop(chain["z_op_gated"], chain["gate"])

    # Output buffers for out-of-fold pair errors
    P_co = len(combo_pairs["q"])
    P_ch = len(chain_pairs["q"])
    co_l_self = np.empty((P_co, T, S), dtype=np.float32)
    co_l_cross = np.empty((P_co, T, S), dtype=np.float32)
    co_l_null = np.empty((P_co, T, S), dtype=np.float32)
    co_l_shuf = np.empty((P_co, T, S), dtype=np.float32)

    ch_l_self = np.empty((P_ch, T, S), dtype=np.float32)
    ch_l_cross = np.empty((P_ch, T, S), dtype=np.float32)
    ch_l_null = np.empty((P_ch, T, S), dtype=np.float32)
    ch_l_shuf = np.empty((P_ch, T, S), dtype=np.float32)

    # Out-of-fold Donor Necessity R^2 accumulators
    r2_stats: Dict[str, List[float]] = defaultdict(list)

    # Move compact tensors to GPU for super fast probe training
    Y_co_g = Y_co.to(device=device, dtype=torch.float16)
    Y_ch_g = Y_ch.to(device=device, dtype=torch.float16)
    F0_co_g = F0_co.to(device=device, dtype=torch.float16)
    F0_ch_g = F0_ch.to(device=device, dtype=torch.float16)
    C0_co_g = combo["ctx_reuse"].to(device=device, dtype=torch.float16)
    C0_ch_g = chain["ctx_reuse"].to(device=device, dtype=torch.float16)
    Z_co_g = combo["z_op_gated"].to(device=device, dtype=torch.float16)
    Z_ch_g = chain["z_op_gated"].to(device=device, dtype=torch.float16)
    G_co_g = combo["gate"].to(device=device, dtype=torch.float32)
    G_ch_g = chain["gate"].to(device=device, dtype=torch.float32)
    ZP_co_g = co_zpool.to(device=device, dtype=torch.float32)
    ZP_ch_g = ch_zpool.to(device=device, dtype=torch.float32)
    EP_co_g = torch.from_numpy(combo["ep_id"]).to(device)
    EP_ch_g = torch.from_numpy(chain["ep_id"]).to(device)

    for eval_fold in (0, 1):
        train_fold = 1 - eval_fold
        seed_everything(seed + 100 * eval_fold)
        probe = Phase0Shared4FrameProbe(out_dim=D, num_frames=T).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)

        tr_co = torch.from_numpy(np.where(co_fold == train_fold)[0]).to(device)
        tr_ch = torch.from_numpy(np.where(ch_fold == train_fold)[0]).to(device)

        probe.train()
        n_co_b = batch_size // 2
        n_ch_b = batch_size - n_co_b
        for step in range(steps_per_fold):
            i_co = tr_co[torch.randint(0, len(tr_co), (n_co_b,), device=device)]
            i_ch = tr_ch[torch.randint(0, len(tr_ch), (n_ch_b,), device=device)]

            c0 = torch.cat([C0_co_g[i_co], C0_ch_g[i_ch]], dim=0).float()
            f0 = torch.cat([F0_co_g[i_co], F0_ch_g[i_ch]], dim=0).float()
            z = torch.cat([Z_co_g[i_co], Z_ch_g[i_ch]], dim=0).float()
            g = torch.cat([G_co_g[i_co], G_ch_g[i_ch]], dim=0)
            zp = torch.cat([ZP_co_g[i_co], ZP_ch_g[i_ch]], dim=0)
            ep = torch.cat([EP_co_g[i_co], EP_ch_g[i_ch]], dim=0)
            y = torch.cat([Y_co_g[i_co], Y_ch_g[i_ch]], dim=0).float()

            # Direct cosine Top-8 cross-episode routing on foreground-pooled z_op
            with torch.no_grad():
                sim = zp @ zp.T
                valid = ep[:, None] != ep[None, :]
                sim_m = sim.masked_fill(~valid, -1e9)
                topv, topi = torch.topk(sim_m, k=8, dim=-1)
                w_r = torch.softmax(topv / 0.07, dim=-1)
                # Pick soft mixture + top-1
                d1 = topi[:, 0]
                z_cross_t1 = z[d1]
                g_cross_t1 = g[d1]

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                p_self = probe(c0, f0, z, g)
                p_cross = probe(c0, f0, z_cross_t1, g_cross_t1)
                p_null = probe(c0, f0, torch.zeros_like(z), None)

            l_s = per_ts_loss(p_self, y, diff_weight=diff_weight).mean()
            l_c = per_ts_loss(p_cross, y, diff_weight=diff_weight).mean()
            l_n = per_ts_loss(p_null, y, diff_weight=diff_weight).mean()
            loss = l_s + 0.5 * l_c + 0.25 * l_n

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            opt.step()

        # Out-of-fold evaluation on pairs whose Query belongs to `eval_fold`
        probe.eval()
        with torch.inference_mode():
            # 1. Combo Release pairs
            p_idx_co = np.where(co_fold[combo_pairs["q"]] == eval_fold)[0]
            q_sub = combo_pairs["q"][p_idx_co]
            d_sub = combo_pairs["d"][p_idx_co]
            rng_sh = np.random.default_rng(seed + 500 + eval_fold)
            sh_sub = rng_sh.permutation(d_sub)

            for s in range(0, len(p_idx_co), 512):
                e = min(s + 512, len(p_idx_co))
                qi = torch.from_numpy(q_sub[s:e]).to(device)
                di = torch.from_numpy(d_sub[s:e]).to(device)
                si = torch.from_numpy(sh_sub[s:e]).to(device)
                c0 = C0_co_g[qi].float()
                f0 = F0_co_g[qi].float()
                y = Y_co_g[qi].float()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    ps = probe(c0, f0, Z_co_g[qi].float(), G_co_g[qi])
                    pc = probe(c0, f0, Z_co_g[di].float(), G_co_g[di])
                    pn = probe(c0, f0, torch.zeros_like(Z_co_g[qi].float()), None)
                    psh = probe(c0, f0, Z_co_g[si].float(), G_co_g[si])
                sl = p_idx_co[s:e]
                co_l_self[sl] = per_ts_loss(ps, y, diff_weight=diff_weight).cpu().numpy()
                co_l_cross[sl] = per_ts_loss(pc, y, diff_weight=diff_weight).cpu().numpy()
                co_l_null[sl] = per_ts_loss(pn, y, diff_weight=diff_weight).cpu().numpy()
                co_l_shuf[sl] = per_ts_loss(psh, y, diff_weight=diff_weight).cpu().numpy()

            # 2. Chain SameBG pairs
            p_idx_ch = np.where(ch_fold[chain_pairs["q"]] == eval_fold)[0]
            q_sub_c = chain_pairs["q"][p_idx_ch]
            d_sub_c = chain_pairs["d"][p_idx_ch]
            sh_sub_c = rng_sh.permutation(d_sub_c)

            for s in range(0, len(p_idx_ch), 512):
                e = min(s + 512, len(p_idx_ch))
                qi = torch.from_numpy(q_sub_c[s:e]).to(device)
                di = torch.from_numpy(d_sub_c[s:e]).to(device)
                si = torch.from_numpy(sh_sub_c[s:e]).to(device)
                c0 = C0_ch_g[qi].float()
                f0 = F0_ch_g[qi].float()
                y = Y_ch_g[qi].float()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    ps = probe(c0, f0, Z_ch_g[qi].float(), G_ch_g[qi])
                    pc = probe(c0, f0, Z_ch_g[di].float(), G_ch_g[di])
                    pn = probe(c0, f0, torch.zeros_like(Z_ch_g[qi].float()), None)
                    psh = probe(c0, f0, Z_ch_g[si].float(), G_ch_g[si])
                sl = p_idx_ch[s:e]
                ch_l_self[sl] = per_ts_loss(ps, y, diff_weight=diff_weight).cpu().numpy()
                ch_l_cross[sl] = per_ts_loss(pc, y, diff_weight=diff_weight).cpu().numpy()
                ch_l_null[sl] = per_ts_loss(pn, y, diff_weight=diff_weight).cpu().numpy()
                ch_l_shuf[sl] = per_ts_loss(psh, y, diff_weight=diff_weight).cpu().numpy()

            # 3. General out-of-fold Donor Necessity R^2 on eval_fold chunks (Combo + Chain)
            for bm_tag, fold_arr, C0g, F0g, Zg, Gg, ZPg, EPg, Yg in (
                ("combo", co_fold, C0_co_g, F0_co_g, Z_co_g, G_co_g, ZP_co_g, EP_co_g, Y_co_g),
                ("chain", ch_fold, C0_ch_g, F0_ch_g, Z_ch_g, G_ch_g, ZP_ch_g, EP_ch_g, Y_ch_g),
            ):
                ev_i = torch.from_numpy(np.where(fold_arr == eval_fold)[0]).to(device)
                if len(ev_i) > 1024:
                    ev_i = ev_i[:1024]
                zp_e = ZPg[ev_i]
                ep_e = EPg[ev_i]
                sim = (zp_e @ zp_e.T).masked_fill(ep_e[:, None] == ep_e[None, :], -1e9)
                top1 = ev_i[sim.argmax(dim=-1)]
                shuf = ev_i[torch.randperm(len(ev_i), device=device)]
                y_e = Yg[ev_i].float()
                var_y = float((y_e - y_e.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
                mse_acc = {"self": 0.0, "cross": 0.0, "null": 0.0, "shuf": 0.0}
                cnt = 0
                for s in range(0, len(ev_i), 256):
                    e = min(s + 256, len(ev_i))
                    qi = ev_i[s:e]
                    di = top1[s:e]
                    si = shuf[s:e]
                    yb = Yg[qi].float()
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        ps = probe(C0g[qi].float(), F0g[qi].float(), Zg[qi].float(), Gg[qi]).float()
                        pc = probe(C0g[qi].float(), F0g[qi].float(), Zg[di].float(), Gg[di]).float()
                        pn = probe(C0g[qi].float(), F0g[qi].float(), torch.zeros_like(Zg[qi].float()), None).float()
                        psh = probe(C0g[qi].float(), F0g[qi].float(), Zg[si].float(), Gg[si]).float()
                    nb = e - s
                    mse_acc["self"] += float((ps - yb).square().mean().item()) * nb
                    mse_acc["cross"] += float((pc - yb).square().mean().item()) * nb
                    mse_acc["null"] += float((pn - yb).square().mean().item()) * nb
                    mse_acc["shuf"] += float((psh - yb).square().mean().item()) * nb
                    cnt += nb
                for k in ("self", "cross", "null", "shuf"):
                    r2_stats[f"{bm_tag}_{k}_r2"].append(1.0 - (mse_acc[k] / max(cnt, 1)) / var_y)

        del probe, opt
        torch.cuda.empty_cache()

    del Y_co_g, Y_ch_g, F0_co_g, F0_ch_g, C0_co_g, C0_ch_g, Z_co_g, Z_ch_g, G_co_g, G_ch_g
    torch.cuda.empty_cache()

    donor_nec = {k: round(float(np.mean(v)), 4) for k, v in r2_stats.items()}
    return {
        "name": name,
        "rms": round(rms, 5),
        "shape_ts": [T, S, D],
        "probe_sec": round(time.monotonic() - t0, 1),
        "donor_necessity": donor_nec,
        "combo": {"l_self": co_l_self, "l_cross": co_l_cross, "l_null": co_l_null, "l_shuf": co_l_shuf},
        "chain": {"l_self": ch_l_self, "l_cross": ch_l_cross, "l_null": ch_l_null, "l_shuf": ch_l_shuf},
    }


@torch.inference_mode()
def eval_native_d3_tgt_reuse(
    d3_model: nn.Module,
    combo: Dict[str, Any],
    chain: Dict[str, Any],
    combo_pairs: Dict[str, np.ndarray],
    chain_pairs: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    """Exact frozen D3 `forward_pred` on original `tgt_reuse` (`T=1, S=32`) for Self, Cross, Null, Shuffle."""
    rm = d3_model.reuse_module
    fp = rm.forward_pred
    fp.eval()

    def _eval_pairs(data: Dict[str, Any], pairs: Dict[str, np.ndarray], seed_sh: int) -> Dict[str, np.ndarray]:
        P = len(pairs["q"])
        l_self = np.empty((P, 1, 32), dtype=np.float32)
        l_cross = np.empty((P, 1, 32), dtype=np.float32)
        l_null = np.empty((P, 1, 32), dtype=np.float32)
        l_shuf = np.empty((P, 1, 32), dtype=np.float32)

        q_arr = pairs["q"]
        d_arr = pairs["d"]
        sh_arr = np.random.default_rng(seed_sh).permutation(d_arr)
        cell_ids = torch.arange(32, device=device, dtype=torch.long)

        for s in range(0, P, 256):
            e = min(s + 256, P)
            nb = e - s
            qi = q_arr[s:e]
            di = d_arr[s:e]
            si = sh_arr[s:e]
            ctx = data["ctx_reuse"][qi].to(device).reshape(nb * 32, OP_DIM)
            tgt = data["tgt_reuse"][qi].to(device).reshape(nb * 32, OP_DIM)
            zq = data["z_op_gated"][qi].to(device).reshape(nb * 32, OP_DIM)
            zd = data["z_op_gated"][di].to(device).reshape(nb * 32, OP_DIM)
            zs = data["z_op_gated"][si].to(device).reshape(nb * 32, OP_DIM)
            cid = cell_ids[None, :].expand(nb, 32).reshape(nb * 32)

            ps = fp(ctx, zq, cid, None)
            pc = fp(ctx, zd, cid, None)
            pn = fp(ctx, torch.zeros_like(zq), cid, None)
            psh = fp(ctx, zs, cid, None)

            l_self[s:e, 0] = rm.per_cell_pred_loss(ps, tgt).reshape(nb, 32).cpu().numpy()
            l_cross[s:e, 0] = rm.per_cell_pred_loss(pc, tgt).reshape(nb, 32).cpu().numpy()
            l_null[s:e, 0] = rm.per_cell_pred_loss(pn, tgt).reshape(nb, 32).cpu().numpy()
            l_shuf[s:e, 0] = rm.per_cell_pred_loss(psh, tgt).reshape(nb, 32).cpu().numpy()

        return {"l_self": l_self, "l_cross": l_cross, "l_null": l_null, "l_shuf": l_shuf}

    return {
        "name": "tgt_reuse_d3_native",
        "shape_ts": [1, 32, OP_DIM],
        "combo": _eval_pairs(combo, combo_pairs, 9201),
        "chain": _eval_pairs(chain, chain_pairs, 9202),
    }


def compute_offline_visual_diff(
    target_combo: torch.Tensor,
    target_chain: torch.Tensor,
    combo_pairs: Dict[str, np.ndarray],
    chain_pairs: Dict[str, np.ndarray],
    diff_weight: float = 0.5,
) -> Dict[str, Any]:
    """Training-free offline visual difference `d_vis(Y_i(t,s), Y_j(t,s))` (Null = ||Y_i||^2, Self = 0)."""
    rms_co = float(target_combo.float().square().mean().sqrt().clamp_min(1e-4).item())
    rms_ch = float(target_chain.float().square().mean().sqrt().clamp_min(1e-4).item())
    rms = float(math.sqrt(0.5 * (rms_co ** 2 + rms_ch ** 2)))
    Y_co = target_combo.float() / rms
    Y_ch = target_chain.float() / rms

    def _pair_diff(Y: torch.Tensor, pairs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        P = len(pairs["q"])
        T, S = Y.shape[1], Y.shape[2]
        d_cross = np.empty((P, T, S), dtype=np.float32)
        d_null = np.empty((P, T, S), dtype=np.float32)
        q_arr, d_arr = pairs["q"], pairs["d"]
        for s in range(0, P, 512):
            e = min(s + 512, P)
            yq = Y[q_arr[s:e]]
            yd = Y[d_arr[s:e]]
            d_cross[s:e] = per_ts_loss(yd, yq, diff_weight=diff_weight).numpy()
            d_null[s:e] = per_ts_loss(torch.zeros_like(yq), yq, diff_weight=diff_weight).numpy()
        return {
            "l_self": np.zeros_like(d_cross),
            "l_cross": d_cross,
            "l_null": d_null,
            "l_shuf": d_cross,
        }

    return {
        "combo": _pair_diff(Y_co, combo_pairs),
        "chain": _pair_diff(Y_ch, chain_pairs),
    }


# ---------------------------------------------------------------------------
# Comprehensive Verification Analysis (V1, V2, V3, V4)
# ---------------------------------------------------------------------------

def analyze_four_verifications(
    res: Dict[str, Any],
    combo: Dict[str, Any],
    combo_pairs: Dict[str, np.ndarray],
    chain_pairs: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Compute V1, V2, V3, V4 metrics from `(l_self, l_cross, l_null)` arrays of shape `(P, T, S)`."""
    co = res["combo"]
    ch = res["chain"]

    ls_co = co["l_self"]      # (P, T, 32)
    lc_co = co["l_cross"]
    ln_co = co["l_null"]
    delta_co = lc_co - ls_co  # Delta_ij(t, s)
    gain_co = ln_co - lc_co   # Gain over Null
    P_co, T, S = delta_co.shape
    assert S == 32

    # Active-cell mask for query (N_co, 32) -> (P_co, 1, 32)
    q_top8 = combo["top_idx"][combo_pairs["q"]].numpy()  # (P_co, 8)
    act_mask = np.zeros((P_co, 32), dtype=bool)
    act_mask[np.arange(P_co)[:, None], q_top8] = True
    cam0_mask = np.zeros(32, dtype=bool)
    cam0_mask[:16] = True
    cam1_mask = np.zeros(32, dtype=bool)
    cam1_mask[16:] = True
    # Contact center cells in eye-in-hand (inner 2x2 + lower-middle gripper area of 4x4 grid)
    cam1_center = np.zeros(32, dtype=bool)
    for r in (1, 2, 3):
        for c in (1, 2):
            cam1_center[16 + r * 4 + c] = True

    def _masked_mean(arr: np.ndarray, sp_mask: np.ndarray, t_slice: Optional[slice] = None) -> np.ndarray:
        sub = arr if t_slice is None else arr[:, t_slice, :]
        if sp_mask.ndim == 1:
            return sub[:, :, sp_mask].mean(axis=(1, 2))
        # sp_mask is (P, 32)
        m = sp_mask[:, None, :].astype(np.float32)
        return (sub * m).sum(axis=(1, 2)) / np.maximum(m.sum(axis=(1, 2)) * sub.shape[1], 1.0)

    d_all = delta_co.mean(axis=(1, 2))
    d_act = _masked_mean(delta_co, act_mask)
    d_cam0 = _masked_mean(delta_co, cam0_mask)
    d_cam1 = _masked_mean(delta_co, cam1_mask)
    d_cam1_ctr = _masked_mean(delta_co, cam1_center)
    d_p90 = np.percentile(delta_co.reshape(P_co, -1), 90, axis=1)
    d_top25 = np.sort(delta_co.reshape(P_co, -1), axis=1)[:, -max(1, (T * S) // 4):].mean(axis=1)
    g_all = gain_co.mean(axis=(1, 2))
    g_act = _masked_mean(gain_co, act_mask)

    if T >= 4:
        d_early = delta_co[:, :2, :].mean(axis=(1, 2))
        d_late = delta_co[:, 2:, :].mean(axis=(1, 2))
        d_cam1_late = delta_co[:, 2:, 16:].mean(axis=(1, 2))
        d_cam0_early = delta_co[:, :2, :16].mean(axis=(1, 2))
        d_per_t = delta_co.mean(axis=2)  # (P, 4)
    else:
        d_early = d_all
        d_late = d_all
        d_cam1_late = d_cam1
        d_cam0_early = d_cam0
        d_per_t = delta_co.mean(axis=2)

    # Buckets on BiB Release Queries
    q_bib = combo_pairs["q_is_bib"]
    bt = combo_pairs["bucket"]
    m_bib_exact = q_bib & (bt == 0)
    m_bib_sldc = q_bib & (bt == 1)  # SameLoc_DiffContainer
    m_bib_clsc = q_bib & (bt == 2)  # CrossLoc_SameContainer
    m_bib_dldc = q_bib & (bt == 3)  # DiffLoc_DiffContainer

    # Also All Release Queries (including Non-BiB)
    m_all_exact = bt == 0
    m_all_sldc = bt == 1
    m_all_clsc = bt == 2
    m_all_dldc = bt == 3

    def _bucket_summary(mask: np.ndarray) -> Dict[str, Any]:
        if mask.sum() == 0:
            return {"n": 0}
        return {
            "n": int(mask.sum()),
            "gain_all": round(float(g_all[mask].mean()), 5),
            "gain_act": round(float(g_act[mask].mean()), 5),
            "frac_gain_pos": round(float((g_all[mask] > 0).mean()), 4),
            "delta_all": round(float(d_all[mask].mean()), 5),
            "delta_act": round(float(d_act[mask].mean()), 5),
            "delta_p90": round(float(d_p90[mask].mean()), 5),
            "delta_top25": round(float(d_top25[mask].mean()), 5),
            "delta_cam0": round(float(d_cam0[mask].mean()), 5),
            "delta_cam1": round(float(d_cam1[mask].mean()), 5),
            "delta_cam1_ctr": round(float(d_cam1_ctr[mask].mean()), 5),
            "delta_cam1_minus_cam0": round(float((d_cam1[mask] - d_cam0[mask]).mean()), 5),
            "delta_early": round(float(d_early[mask].mean()), 5),
            "delta_late": round(float(d_late[mask].mean()), 5),
            "delta_cam1_late": round(float(d_cam1_late[mask].mean()), 5),
            "delta_per_t": [round(float(x), 5) for x in d_per_t[mask].mean(axis=0).tolist()],
        }

    # V1: BiB Release SameLoc_DiffContainer has overall positive Gain, yet high local Delta vs Exact
    v1 = {
        "bib_buckets": {
            "Exact_DS_SG": _bucket_summary(m_bib_exact),
            "SameLoc_DiffContainer": _bucket_summary(m_bib_sldc),
            "CrossLoc_SameContainer": _bucket_summary(m_bib_clsc),
            "DiffLoc_DiffContainer": _bucket_summary(m_bib_dldc),
        },
        "sldc_vs_exact_delta_all": _auc_and_d(d_all[m_bib_sldc], d_all[m_bib_exact]),
        "sldc_vs_exact_delta_p90": _auc_and_d(d_p90[m_bib_sldc], d_p90[m_bib_exact]),
        "sldc_vs_exact_delta_cam1": _auc_and_d(d_cam1[m_bib_sldc], d_cam1[m_bib_exact]),
        "sldc_vs_exact_delta_cam1_late": _auc_and_d(d_cam1_late[m_bib_sldc], d_cam1_late[m_bib_exact]),
        "sldc_vs_exact_paired_cam1": _paired_query_contrast(combo_pairs["q"], d_cam1, m_bib_sldc, m_bib_exact),
        "sldc_vs_exact_paired_p90": _paired_query_contrast(combo_pairs["q"], d_p90, m_bib_sldc, m_bib_exact),
        "sldc_vs_exact_paired_all": _paired_query_contrast(combo_pairs["q"], d_all, m_bib_sldc, m_bib_exact),
    }

    # V2: CrossLoc_SameContainer has LOWER Delta in contact-related region (cam1) than SameLoc_DiffContainer
    # (positive AUC here means SameLoc_DiffContainer > CrossLoc_SameContainer, i.e., CrossLoc_SameCont has LOWER cost!)
    v2 = {
        "bib_cam1_sldc_gt_clsc": _auc_and_d(d_cam1[m_bib_sldc], d_cam1[m_bib_clsc]),
        "bib_cam1_ctr_sldc_gt_clsc": _auc_and_d(d_cam1_ctr[m_bib_sldc], d_cam1_ctr[m_bib_clsc]),
        "bib_cam1_late_sldc_gt_clsc": _auc_and_d(d_cam1_late[m_bib_sldc], d_cam1_late[m_bib_clsc]),
        "bib_cam0_clsc_gt_sldc": _auc_and_d(d_cam0[m_bib_clsc], d_cam0[m_bib_sldc]),
        "bib_cam_asym_sldc_gt_clsc": _auc_and_d(
            (d_cam1 - d_cam0)[m_bib_sldc], (d_cam1 - d_cam0)[m_bib_clsc]
        ),
        "bib_paired_cam1_sldc_minus_clsc": _paired_query_contrast(
            combo_pairs["q"], d_cam1, m_bib_sldc, m_bib_clsc
        ),
        "bib_paired_cam1_ctr_sldc_minus_clsc": _paired_query_contrast(
            combo_pairs["q"], d_cam1_ctr, m_bib_sldc, m_bib_clsc
        ),
        "bib_paired_cam0_clsc_minus_sldc": _paired_query_contrast(
            combo_pairs["q"], d_cam0, m_bib_clsc, m_bib_sldc
        ),
        "all_rel_cam1_sldc_gt_clsc": _auc_and_d(d_cam1[m_all_sldc], d_cam1[m_all_clsc]),
        "all_rel_cam1_ctr_sldc_gt_clsc": _auc_and_d(d_cam1_ctr[m_all_sldc], d_cam1_ctr[m_all_clsc]),
        "all_rel_cam_asym_sldc_gt_clsc": _auc_and_d(
            (d_cam1 - d_cam0)[m_all_sldc], (d_cam1 - d_cam0)[m_all_clsc]
        ),
        "bib_cam1_dldc_gt_clsc": _auc_and_d(d_cam1[m_bib_dldc], d_cam1[m_bib_clsc]),
    }

    # V3: Within-pair spatio-temporal reusability heterogeneity
    # Variance decomposition of Delta_ij(t, s) across all Combo release pairs and within BiB SLDC / CLSC
    def _within_pair_stats(arr_pts: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
        sub = arr_pts[mask]  # (M, T, S)
        if len(sub) == 0:
            return {}
        flat = sub.reshape(len(sub), -1)
        pos_flat = np.maximum(flat, 0.0)
        sigma = float(np.median(pos_flat[pos_flat > 1e-6])) if (pos_flat > 1e-6).any() else 1.0
        w = np.exp(-pos_flat / max(sigma, 1e-6))

        pair_mean = flat.mean(axis=1, keepdims=True)
        tot_var = float(flat.var())
        between_var = float(pair_mean.var())
        within_var = float((flat - pair_mean).var())

        # Decompose within-pair variance into spatial main effect, temporal main effect, and space x time
        sp_main = sub.mean(axis=1, keepdims=True) - sub.mean(axis=(1, 2), keepdims=True)  # (M, 1, S)
        tm_main = sub.mean(axis=2, keepdims=True) - sub.mean(axis=(1, 2), keepdims=True)  # (M, T, 1)
        resid_st = sub - sub.mean(axis=(1, 2), keepdims=True) - sp_main - tm_main
        sp_var = float(sp_main.var())
        tm_var = float(tm_main.var())
        st_var = float(resid_st.var())

        p10 = np.percentile(pos_flat, 10, axis=1)
        p50 = np.percentile(pos_flat, 50, axis=1)
        p90 = np.percentile(pos_flat, 90, axis=1)
        w_p10 = np.percentile(w, 10, axis=1)
        w_p90 = np.percentile(w, 90, axis=1)
        # Fraction of pairs simultaneously containing highly reusable (w > 0.7) & non-reusable (w < 0.3) components
        mixed_frac = float(((w > 0.7).any(axis=1) & (w < 0.3).any(axis=1)).mean())
        return {
            "n_pairs": int(len(sub)),
            "sigma_med_pos": round(sigma, 5),
            "within_var_frac": round(within_var / max(tot_var, 1e-12), 4),
            "between_var_frac": round(between_var / max(tot_var, 1e-12), 4),
            "within_spatial_frac": round(sp_var / max(within_var, 1e-12), 4),
            "within_temporal_frac": round(tm_var / max(within_var, 1e-12), 4),
            "within_st_interact_frac": round(st_var / max(within_var, 1e-12), 4),
            "delta_p10_med_p90": [round(float(p10.mean()), 5), round(float(p50.mean()), 5), round(float(p90.mean()), 5)],
            "delta_p90_over_p50": round(float((p90 / np.maximum(p50, 1e-6)).mean()), 3),
            "w_mean": round(float(w.mean()), 4),
            "w_std_within": round(float(w.std(axis=1).mean()), 4),
            "w_p10_p90_spread": round(float((w_p90 - w_p10).mean()), 4),
            "mixed_reusable_nonreusable_pair_frac": round(mixed_frac, 4),
        }

    v3 = {
        "all_release_pairs": _within_pair_stats(delta_co, np.ones(P_co, dtype=bool)),
        "bib_SameLoc_DiffContainer": _within_pair_stats(delta_co, m_bib_sldc),
        "bib_CrossLoc_SameContainer": _within_pair_stats(delta_co, m_bib_clsc),
        "bib_Exact_DS_SG": _within_pair_stats(delta_co, m_bib_exact),
    }

    # V4: Goal Chain shared-background (`same layout`, `diff ep`) stage discrimination
    delta_ch = ch["l_cross"] - ch["l_self"]  # (P_ch, T, 32)
    gain_ch = ch["l_null"] - ch["l_cross"]
    P_ch = len(delta_ch)
    m_ss_ch = chain_pairs["same_stage"]
    m_ds_ch = ~m_ss_ch
    d_ch_all = delta_ch.mean(axis=(1, 2))
    d_ch_p90 = np.percentile(delta_ch.reshape(P_ch, -1), 90, axis=1)
    d_ch_top25 = np.sort(delta_ch.reshape(P_ch, -1), axis=1)[:, -max(1, (T * S) // 4):].mean(axis=1)
    d_ch_cam1 = delta_ch[:, :, 16:].mean(axis=(1, 2))
    g_ch_all = gain_ch.mean(axis=(1, 2))

    v4 = {
        "n_same_stage": int(m_ss_ch.sum()),
        "n_diff_stage": int(m_ds_ch.sum()),
        "same_stage_gain_all": round(float(g_ch_all[m_ss_ch].mean()), 5),
        "diff_stage_gain_all": round(float(g_ch_all[m_ds_ch].mean()), 5),
        "diff_vs_same_delta_all": _auc_and_d(d_ch_all[m_ds_ch], d_ch_all[m_ss_ch]),
        "diff_vs_same_delta_top25": _auc_and_d(d_ch_top25[m_ds_ch], d_ch_top25[m_ss_ch]),
        "diff_vs_same_delta_p90": _auc_and_d(d_ch_p90[m_ds_ch], d_ch_p90[m_ss_ch]),
        "diff_vs_same_delta_cam1": _auc_and_d(d_ch_cam1[m_ds_ch], d_ch_cam1[m_ss_ch]),
        "paired_query_delta_all": _paired_query_contrast(chain_pairs["q"], d_ch_all, m_ds_ch, m_ss_ch),
        "paired_query_delta_top25": _paired_query_contrast(chain_pairs["q"], d_ch_top25, m_ds_ch, m_ss_ch),
    }

    return {"v1_bib_sldc": v1, "v2_clsc_contact": v2, "v3_within_pair_hetero": v3, "v4_chain_samebg_stage": v4}


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D9 Phase 0 Val-Only Feasibility Diagnosis")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--steps-per-fold", type=int, default=450)
    p.add_argument("--chain-eps", type=int, default=500)
    args = p.parse_args()

    t_all = time.monotonic()
    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[D9 Phase 0] Device={device} ({torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu'})", flush=True)

    # 1. Load frozen D3-CellReuse EMA full model
    d3_model = load_d3_full_ema(D3_CELL_REUSE_FULL_CKPT, device=device)

    # 2. Load strictly Val-only Combination + Goal Chain datasets
    t0 = time.monotonic()
    combo = load_combo_val_data(d3_model, device)
    combo_pairs = build_combo_val_release_pairs(combo, seed=9001)
    chain = load_chain_val_data(d3_model, device, max_eps=args.chain_eps, seed=9002)
    chain_pairs = build_chain_val_samebg_pairs(chain, seed=9003, max_q=1200)
    print(
        f"[D9 Phase 0] Loaded Val-only data in {time.monotonic()-t0:.1f}s | "
        f"Combo: {combo['n_eps']} eps, {combo['N']} chunks, {len(combo_pairs['q'])} rel pairs "
        f"(BiB Exact={int((combo_pairs['q_is_bib'] & (combo_pairs['bucket']==0)).sum())}, "
        f"SLDC={int((combo_pairs['q_is_bib'] & (combo_pairs['bucket']==1)).sum())}, "
        f"CLSC={int((combo_pairs['q_is_bib'] & (combo_pairs['bucket']==2)).sum())}) | "
        f"Chain: {chain['n_eps']} eps ({chain['n_layouts']} layouts), {chain['N']} chunks, "
        f"{len(chain_pairs['q'])} SameBG pairs",
        flush=True,
    )

    summary: Dict[str, Any] = {
        "strict_val_only": True,
        "contains_test_episodes": False,
        "combo_val": {
            "n_eps": combo["n_eps"],
            "n_chunks": combo["N"],
            "n_release_pairs": int(len(combo_pairs["q"])),
            "n_bib_release_chunks": int(((combo["macro_stage"] == 3) & combo["is_bib"]).sum()),
        },
        "chain_val": {
            "n_eps": chain["n_eps"],
            "n_layouts": chain["n_layouts"],
            "n_chunks": chain["N"],
            "n_samebg_pairs": int(len(chain_pairs["q"])),
        },
        "targets_probe": {},
        "targets_offline_vis": {},
    }

    # 3. Evaluate Native Frozen D3 Predictor on original tgt_reuse
    print("\n--- [1/6] Native Frozen D3 Predictor (`tgt_reuse`, T=1) ---", flush=True)
    d3_nat = eval_native_d3_tgt_reuse(d3_model, combo, chain, combo_pairs, chain_pairs, device)
    summary["targets_probe"]["tgt_reuse_d3_native"] = {
        "shape_ts": d3_nat["shape_ts"],
        "verifications": analyze_four_verifications(d3_nat, combo, combo_pairs, chain_pairs),
    }
    vis_tgt = compute_offline_visual_diff(
        combo["tgt_reuse"][:, None], chain["tgt_reuse"][:, None], combo_pairs, chain_pairs, diff_weight=0.0
    )
    summary["targets_offline_vis"]["tgt_reuse_d3"] = analyze_four_verifications(vis_tgt, combo, combo_pairs, chain_pairs)
    del d3_model
    torch.cuda.empty_cache()

    # 4. Build candidate 4-subframe visual targets
    print("\n--- Extracting 4-subframe visual targets on Val ---", flush=True)
    dino_curr_co, _ = extract_dino_dyn_4f(combo["clip_curr"], combo["clip_fut"], horizon="curr", center_view=False)
    dino_curr_ch, _ = extract_dino_dyn_4f(chain["clip_curr"], chain["clip_fut"], horizon="curr", center_view=False)

    dino_fut_co, _ = extract_dino_dyn_4f(combo["clip_curr"], combo["clip_fut"], horizon="fut", center_view=False)
    dino_fut_ch, _ = extract_dino_dyn_4f(chain["clip_curr"], chain["clip_fut"], horizon="fut", center_view=False)

    ssm_curr_co, _ = extract_rel3x3_ssm_4f(combo["clip_curr"], combo["clip_fut"], horizon="curr")
    ssm_curr_ch, _ = extract_rel3x3_ssm_4f(chain["clip_curr"], chain["clip_fut"], horizon="curr")

    ssm_fut_co, _ = extract_rel3x3_ssm_4f(combo["clip_curr"], combo["clip_fut"], horizon="fut")
    ssm_fut_ch, _ = extract_rel3x3_ssm_4f(chain["clip_curr"], chain["clip_fut"], horizon="fut")

    # Compact RMS-balanced unified target: projected/PCA-free DINO dynamic change + 3x3 SSM?
    # Note: directly concatenating normalized DINO (768D) and SSM (8D) would weight DINO 96x over SSM in mean MSE,
    # so for a true balanced unified target we test:
    #   (a) `dino_dyn_curr4f` (pure 4-subframe DINO dynamic change, 768D)
    #   (b) `dino_dyn_fut4f` (post-block 4-subframe DINO dynamic change, 768D)
    #   (c) `rel3x3_ssm_ref_curr4f` (pure 4-subframe 3x3 SSM diff, 8D)
    #   (d) `rel3x3_ssm_ref_fut4f` (D7 post-block 3x3 SSM diff, 8D)
    #   (e) `dino_dyn_centered_curr4f` (view-centered L2-normed 4-subframe DINO dynamic change, 768D — suppresses global common shift!)
    dino_c_curr_co, _ = extract_dino_dyn_4f(combo["clip_curr"], combo["clip_fut"], horizon="curr", center_view=True)
    dino_c_curr_ch, _ = extract_dino_dyn_4f(chain["clip_curr"], chain["clip_fut"], horizon="curr", center_view=True)

    candidates = [
        ("dino_dyn_curr4f", dino_curr_co, dino_curr_ch, 0.5),
        ("dino_dyn_centered_curr4f", dino_c_curr_co, dino_c_curr_ch, 0.5),
        ("dino_dyn_fut4f", dino_fut_co, dino_fut_ch, 0.5),
        ("rel3x3_ssm_ref_curr4f", ssm_curr_co, ssm_curr_ch, 0.5),
        ("rel3x3_ssm_ref_fut4f", ssm_fut_co, ssm_fut_ch, 0.5),
    ]

    for idx_c, (cname, y_co, y_ch, dw) in enumerate(candidates, start=2):
        print(f"\n--- [{idx_c}/6] Candidate `{cname}` (shape={tuple(y_co.shape[1:])}) ---", flush=True)
        # (a) Training-free offline visual difference
        vis_r = compute_offline_visual_diff(y_co, y_ch, combo_pairs, chain_pairs, diff_weight=dw)
        summary["targets_offline_vis"][cname] = analyze_four_verifications(vis_r, combo, combo_pairs, chain_pairs)

        # (b) 2-fold ep-disjoint lightweight shared 4-subframe probe predictor
        pr_r = train_and_eval_2fold_probe(
            name=cname,
            target_combo=y_co,
            target_chain=y_ch,
            combo=combo,
            chain=chain,
            combo_pairs=combo_pairs,
            chain_pairs=chain_pairs,
            device=device,
            steps_per_fold=args.steps_per_fold,
            diff_weight=dw,
            seed=9100 + 10 * idx_c,
        )
        ver = analyze_four_verifications(pr_r, combo, combo_pairs, chain_pairs)
        summary["targets_probe"][cname] = {
            "rms": pr_r["rms"],
            "shape_ts": pr_r["shape_ts"],
            "probe_sec": pr_r["probe_sec"],
            "donor_necessity": pr_r["donor_necessity"],
            "verifications": ver,
        }

        v1 = ver["v1_bib_sldc"]
        v2 = ver["v2_clsc_contact"]
        v3 = ver["v3_within_pair_hetero"]
        v4 = ver["v4_chain_samebg_stage"]
        dn = pr_r["donor_necessity"]
        print(
            f"  [Probe {cname}] ({pr_r['probe_sec']}s) "
            f"DN Co(Self/Cross/Null/Shuf)={dn['combo_self_r2']}/{dn['combo_cross_r2']}/{dn['combo_null_r2']}/{dn['combo_shuf_r2']} | "
            f"V1 SLDC gain={v1['bib_buckets']['SameLoc_DiffContainer']['gain_all']:+.4f} "
            f"p90_AUC={v1['sldc_vs_exact_delta_p90']['auc']} cam1_AUC={v1['sldc_vs_exact_delta_cam1']['auc']} | "
            f"V2 CLSC<SLDC cam1_AUC={v2['bib_cam1_sldc_gt_clsc']['auc']} asym_AUC={v2['bib_cam_asym_sldc_gt_clsc']['auc']} | "
            f"V3 withinVar={v3['all_release_pairs']['within_var_frac']} mixFrac={v3['bib_SameLoc_DiffContainer']['mixed_reusable_nonreusable_pair_frac']} | "
            f"V4 ChainSameBG AUC(all/top25)={v4['diff_vs_same_delta_all']['auc']}/{v4['diff_vs_same_delta_top25']['auc']}",
            flush=True,
        )

    # Also print compact comparison table
    print("\n================ PHASE 0 SUMMARY TABLE (PROBE) ================", flush=True)
    header = (
        f"{'Target':26s} | {'Co_Crs/Nul':11s} | {'V1_Gain':7s} {'V1_p90':6s} {'V1_c1':6s} | "
        f"{'V2_c1':6s} {'V2_c0':6s} {'V2_asy':6s} | {'V3_wV':5s} {'V3_mix':6s} | {'V4_all':6s} {'V4_t25':6s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for tname, entry in summary["targets_probe"].items():
        ver = entry["verifications"]
        v1 = ver["v1_bib_sldc"]
        v2 = ver["v2_clsc_contact"]
        v3 = ver["v3_within_pair_hetero"]
        v4 = ver["v4_chain_samebg_stage"]
        dn = entry.get("donor_necessity", {})
        dn_s = f"{dn.get('combo_cross_r2', 0):.2f}/{dn.get('combo_null_r2', 0):.2f}" if dn else "native     "
        print(
            f"{tname:26s} | {dn_s:11s} | "
            f"{v1['bib_buckets']['SameLoc_DiffContainer']['gain_all']:+7.4f} "
            f"{v1['sldc_vs_exact_delta_p90']['auc']:6.4f} "
            f"{v1['sldc_vs_exact_delta_cam1']['auc']:6.4f} | "
            f"{v2['bib_cam1_sldc_gt_clsc']['auc']:6.4f} "
            f"{v2['bib_cam0_clsc_gt_sldc']['auc']:6.4f} "
            f"{v2['bib_cam_asym_sldc_gt_clsc']['auc']:6.4f} | "
            f"{v3['all_release_pairs']['within_var_frac']:5.3f} "
            f"{v3['bib_SameLoc_DiffContainer']['mixed_reusable_nonreusable_pair_frac']:6.3f} | "
            f"{v4['diff_vs_same_delta_all']['auc']:6.4f} "
            f"{v4['diff_vs_same_delta_top25']['auc']:6.4f}",
            flush=True,
        )

    print("\n================ PHASE 0 SUMMARY TABLE (OFFLINE VIS DIFF) ================", flush=True)
    for tname, ver in summary["targets_offline_vis"].items():
        v1 = ver["v1_bib_sldc"]
        v2 = ver["v2_clsc_contact"]
        v3 = ver["v3_within_pair_hetero"]
        v4 = ver["v4_chain_samebg_stage"]
        print(
            f"{tname:26s} | offline     | "
            f"{v1['bib_buckets']['SameLoc_DiffContainer']['gain_all']:+7.4f} "
            f"{v1['sldc_vs_exact_delta_p90']['auc']:6.4f} "
            f"{v1['sldc_vs_exact_delta_cam1']['auc']:6.4f} | "
            f"{v2['bib_cam1_sldc_gt_clsc']['auc']:6.4f} "
            f"{v2['bib_cam0_clsc_gt_sldc']['auc']:6.4f} "
            f"{v2['bib_cam_asym_sldc_gt_clsc']['auc']:6.4f} | "
            f"{v3['all_release_pairs']['within_var_frac']:5.3f} "
            f"{v3['bib_SameLoc_DiffContainer']['mixed_reusable_nonreusable_pair_frac']:6.3f} | "
            f"{v4['diff_vs_same_delta_all']['auc']:6.4f} "
            f"{v4['diff_vs_same_delta_top25']['auc']:6.4f}",
            flush=True,
        )

    summary["elapsed_sec"] = round(time.monotonic() - t_all, 1)
    out_path = D9_PHASE0_DIR / "phase0_diag.json"
    atomic_write_json(summary, out_path)
    print(f"\n[D9 Phase 0 DONE] Saved -> {out_path} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
