#!/usr/bin/env python3
"""D7.B Comprehensive Diagnostics Suite (Offline + Intra-Group + Native Reuse + D6.3/Container + D6.1).

Reuses existing D6.1 & D6.3 read-only caches (zero mutation) and covers all 5 D7.B diagnostic axes:
  1. `offline`       : Standard & target-aligned Val Reuse (`Self R²`, `Soft/Top1/Null/Shuffle/RevOrder R²`,
                       `Reuse Gain`, `Shuffle Drop`, `Order Drop`, `eRank`, `N_eff`) + Chain/Combo kinematics.
  2. `intra_group`   : Intra-window inter-group similarity & redundancy (pairwise cosine, Linear CKA,
                       cross-group Ridge R², concatenated vs single-group eRank redundancy ratio,
                       stratified by pure-stage vs transition windows & active vs background cells).
  3. `native_reuse`  : Native full-window cross-task CellReuse audit on all 1,170 held-out Combination
                       episodes (effective neighbors `N_eff`, pool density, hubness, cross-task pairing
                       purity & lift, `OppBibSameGL`, trajectory stage switching, actual `forward_pred`
                       cross-task reuse R²/gain/shuffle/order-drop & BiB SameGL 2x2 asymmetry),
                       evaluated for BOTH `d3_cell_reuse` (16f native) AND D7.B arms!
  4. `d63_container` : Shared 14,113-chunk D6.3 Parts 1 & 2 (`z_op_cos`, `z_ctx_cos`, `full_cos`) on
                       exported downstream tokens + Direct Same-Location Different-Container Probe
                       (5-fold ep-disjoint dual Ridge AUROC / Balanced Acc / Macro-F1 / Cosine Margin).
  5. `d61`           : Exact D6.1 Part 1 fine-grained execution attribute decodability (5 strict
                       episode-disjoint regimes, Ridge + MLP on `z_op`, `z_ctx`, `full`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from e34.eval_repr_multidata import _extract_combo_test_3d_kinematics
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d2.pretrain import _compute_token_geom
from exp_d.d3 import BG_SALIENCY_FLOOR, TOP_K_ACTIVE_CELLS
from exp_d.d3.eval_repr import eval_probes_and_retrieval_d2_protocol
from exp_d.d3.model import compute_self_supervised_saliency, detrend_2d_spatial_position
from exp_d.d4_4.stage_audit import fix_libero_kinematics
from exp_d.d6.eval_offline import (
    _build_val_packs,
    _load_full_model_ema as _load_d3_full_ema,
    compute_same_bg_margin_and_xpos,
)
from exp_d.d6.pretrain import evaluate_d6_validation
from exp_d.d6_1 import D61_DIAG1_DIR, D61_GT_DIR
import exp_d.d6_1.diag1_encoder_probe as d61_p1
from exp_d.d6_2 import D62_GT_DIR
import exp_d.d6_3 as d63_pkg
import exp_d.d6_3.part1_cross_task_reuse as d63_p1
import exp_d.d6_3.part2_stage_switching as d63_p2
import exp_d.d6_3.routing_engine as d63_re
from exp_d.d7.eval_d63_diag import _audit_xloc_vs_sameloc_routing
from exp_d.d7_a.eval_diagnostics import _dual_ridge_binary_cv_scores, _same_loc_cosine_separability

from exp_d.d7_b import (
    ALL_VARIANTS,
    BASELINE_MODELS,
    D7B_DIAG_DIR,
    D7B_REPR_DIR,
    DEFAULT_SEED,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d7_b.data import build_d7b_val_packs, build_target_aligned_val_packs
from exp_d.d7_b.model import (
    D7BBehaviorModel,
    D7BFrozenBehaviorEncoder,
    load_d7b_full_model_ema,
    load_frozen_d7b_encoder,
)
from exp_d.d7_b.pretrain import evaluate_d7b_validation

D7B_INTRA_DIR = D7B_DIAG_DIR / "intra_group"
D7B_NATIVE_DIR = D7B_DIAG_DIR / "native_reuse"
D7B_D63_DIR = D7B_DIAG_DIR / "d63"
D7B_CONTAINER_DIR = D7B_DIAG_DIR / "container"
D7B_D61_DIR = D7B_DIAG_DIR / "d61"


def map_chunk_m_to_exported_block(m: int, ln_s4: int, L: int, G: int) -> int:
    """Map a 16-frame chunk index `m` (s4 frames `[4m .. 4m+3]`) to its max-overlap exported block index.

    - For `L=8, G=2` (`d7b_32`) and `L=12, G=3` (`d7b_48`), `F_g = 4`, so `block == m` (exact 1-to-1!).
    - For `L=6, G=2` (`d7b_24`), `F_g = 3`, maps to nearest-center / max-overlap 3-frame group.
    - For `L=8, G=1` (`d7b_32_compact`), `F_g = 8`, maps to containing window `m // 2`.
    """
    m_blocks = ((ln_s4 + L - 1) // L) * G
    F_g = L // G
    if F_g == CHUNK_FRAMES_S4:
        return min(m, m_blocks - 1)
    # Chunk center in s4 coordinates is `4*m + 1.5`; group `b` center is `b * F_g + (F_g - 1) / 2`
    center_s4 = 4.0 * m + 1.5
    b = int(round((center_s4 - 0.5 * (F_g - 1)) / float(F_g)))
    return max(0, min(b, m_blocks - 1))


# ---------------------------------------------------------------------------
# Stage 1: Offline Validation (Standard + Target-Aligned) + Kinematics Probes
# ---------------------------------------------------------------------------

@torch.inference_mode()
def encode_d7b_exported_for_kinematics(
    encoder: D7BFrozenBehaviorEncoder,
    *,
    benchmark: str,
    ep_arr: np.ndarray,
    fr_arr: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Encode episodes via non-overlapping D7.B windows and index exact exported blocks at `fr_arr`."""
    L = int(encoder.window_frames_s4)
    G = int(encoder.num_groups)
    bm_meta = load_benchmark_metadata_and_actions(benchmark)
    ep_base = int(bm_meta["ep_id_base"])
    idx = P4x4ShardIndex(
        p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
        s4_cache_dir=DINOV2_S4_CACHE_DIR,
        benchmark=benchmark,
    )
    uniq_eps = sorted({int(e) for e in np.unique(ep_arr).tolist()})
    need_gids = [ep_base + e for e in uniq_eps]
    s4_feats, loc_gid = idx.load_episodes_to_gpu(need_gids, device=device)

    # Encode each needed episode once into its exported blocks `(M_blocks, 32, 768)`
    ep_blocks: Dict[int, torch.Tensor] = {}
    ep_lens: Dict[int, int] = {}
    for e in uniq_eps:
        off, ln = loc_gid[ep_base + e]
        ep_s4 = s4_feats[off : off + ln]
        blks = encoder.encode_s4_episode_to_chunks(ep_s4, batch_chunks=128, use_bf16=True)  # (M_blks, 32, 768)
        ep_blocks[e] = blks.cpu()
        ep_lens[e] = ln

    N = len(ep_arr)
    Z_full = np.empty((N, NUM_SPATIAL_TOKENS * DINO_DIM), dtype=np.float32)
    Z_op = np.empty((N, NUM_SPATIAL_TOKENS * OP_DIM), dtype=np.float32)
    Z_ctx = np.empty((N, NUM_SPATIAL_TOKENS * CTX_DIM), dtype=np.float32)
    for i in range(N):
        e = int(ep_arr[i])
        m = int(fr_arr[i]) // 16
        b_idx = map_chunk_m_to_exported_block(m, ep_lens[e], L, G)
        tok = ep_blocks[e][b_idx]  # (32, 768)
        Z_full[i] = tok.reshape(-1).numpy()
        Z_ctx[i] = tok[:, :CTX_DIM].reshape(-1).numpy()
        Z_op[i] = tok[:, CTX_DIM:].reshape(-1).numpy()

    del s4_feats, ep_blocks
    torch.cuda.empty_cache()
    return {"full": Z_full, "z_op": Z_op, "z_ctx": Z_ctx}


def run_offline_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    t0 = time.monotonic()
    out_path = D7B_REPR_DIR / f"d7b_offline_summary_seed{seed}.json"
    all_res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {}

    chain_kin = fix_libero_kinematics(extract_chain_val_kinematics(max_eps=500, seed=42))
    combo_raw = _extract_combo_test_3d_kinematics()
    co_keep = (combo_raw["fr_arr"] % 16) == 0
    combo_kin = fix_libero_kinematics({k: v[co_keep] for k, v in combo_raw.items()})

    # 1. D3-CellReuse baseline on BOTH standard val packs AND exact target-aligned val packs
    if "d3_cell_reuse" not in all_res:
        print("[D7.B Offline] Evaluating baseline d3_cell_reuse (16f, 1x32) on standard + target-aligned val...", flush=True)
        vp_std = _build_val_packs()
        vp_aln = build_target_aligned_val_packs(4)
        m_d3 = _load_d3_full_ema(BASELINE_MODELS["d3_cell_reuse"]["full_ckpt"], device=device)
        all_res["d3_cell_reuse"] = {
            "label": BASELINE_MODELS["d3_cell_reuse"]["label"],
            "window_frames_s4": 4,
            "num_groups": 1,
            "val_reuse_std": evaluate_d6_validation(m_d3, vp_std, device=device),
            "val_reuse_target_aligned": evaluate_d6_validation(m_d3, vp_aln, device=device),
        }
        del m_d3, vp_std, vp_aln
        torch.cuda.empty_cache()
        atomic_write_json(all_res, out_path)

    # 2. Evaluate each D7.B arm
    for arm in arms:
        ta = time.monotonic()
        spec = VARIANT_SPECS[arm]
        L = int(spec["window_frames_s4"])
        G = int(spec["num_groups"])
        pre_dir = variant_pretrain_dir(arm, seed)
        full_ckpt = pre_dir / "latest_full.pt"
        enc_ckpt = pre_dir / "encoder_ema.pt"

        print(f"\n=== [D7.B Offline] {arm} (L={L} s4-f, G={G}) ===", flush=True)
        vp_std = build_d7b_val_packs(L)
        vp_aln = build_target_aligned_val_packs(L)
        full_m = load_d7b_full_model_ema(full_ckpt, device=device)
        val_std = evaluate_d7b_validation(full_m, vp_std, device=device)
        val_aln = evaluate_d7b_validation(full_m, vp_aln, device=device)
        del full_m, vp_std, vp_aln
        torch.cuda.empty_cache()

        enc, _ = load_frozen_d7b_encoder(enc_ckpt, device=device)
        bm_res: Dict[str, Any] = {}
        same_bg_diag: Dict[str, Any] = {}
        for bm, kin in (("chain", chain_kin), ("combination", combo_kin)):
            feats = encode_d7b_exported_for_kinematics(
                enc, benchmark=bm, ep_arr=kin["ep_arr"], fr_arr=kin["fr_arr"], device=device
            )
            ep_arr = kin["ep_arr"]
            act_flat = kin["a7_seq"].reshape(len(ep_arr), -1).astype(np.float32)
            obj_12d = kin["obj_motion_12d"].astype(np.float32)
            bm_entry: Dict[str, Any] = {}
            for fkey in ("z_op", "full"):
                bm_entry[fkey] = {
                    "fixed_sign": eval_probes_and_retrieval_d2_protocol(
                        feats[fkey],
                        ep_arr=ep_arr,
                        act_flat=act_flat,
                        obj_12d=obj_12d,
                        stage=kin["manip_stage"].astype(np.int64),
                        grip_bin=kin["grip_bin"].astype(np.int64),
                        benchmark=bm,
                        device=device,
                        layout_arr=kin.get("layout_arr"),
                        obj_cat_arr=kin.get("obj_cat_arr"),
                        tid_arr=kin.get("tid_arr"),
                    ),
                }
            bm_res[bm] = bm_entry
            if bm == "chain":
                zop_norm = torch.from_numpy(feats["z_op"].reshape(len(ep_arr), 32, OP_DIM)).norm(dim=-1)
                _, top8 = torch.topk(zop_norm, k=8, dim=-1)
                same_bg_diag = compute_same_bg_margin_and_xpos(feats["z_op"], kin, top8.numpy(), device)
        del enc
        torch.cuda.empty_cache()

        all_res[arm] = {
            "label": spec["label"],
            "window_frames_s4": L,
            "num_groups": G,
            "elapsed_sec": round(time.monotonic() - ta, 1),
            "val_reuse_std": val_std,
            "val_reuse_target_aligned": val_aln,
            "kinematics": {"benchmarks": bm_res, "same_bg_and_xpos": same_bg_diag},
        }
        atomic_write_json(all_res, out_path)
        print(
            f"[D7.B Offline:{arm}] Std(soft={val_std['mean_reuse_soft_r2']}, self={val_std['mean_reuse_self_r2']}, "
            f"null={val_std['mean_reuse_null_r2']}, gain={val_std['mean_reuse_gain_over_null']:+.4f}, "
            f"shufDrop={val_std['mean_donor_shuffle_drop_r2']:+.3f}, ordDrop={val_std['mean_order_reversal_drop_r2']:+.3f}, "
            f"eRank={val_std['pooled_z_op']['erank_tok']}) | Aligned(soft={val_aln['mean_reuse_soft_r2']}, "
            f"self={val_aln['mean_reuse_self_r2']}, gain={val_aln['mean_reuse_gain_over_null']:+.4f}) "
            f"({all_res[arm]['elapsed_sec']}s)",
            flush=True,
        )

    print(f"[D7.B Offline DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 2: Intra-Window Multi-Group Representation Similarity & Redundancy
# ---------------------------------------------------------------------------

def _linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Centered linear CKA between `(N, D)` matrices `X` and `Y` (computed cleanly via SVD/Gram)."""
    Xc = X.float() - X.float().mean(dim=0, keepdim=True)
    Yc = Y.float() - Y.float().mean(dim=0, keepdim=True)
    # Use D x D covariance form when D <= N, else N x N Gram form
    if Xc.shape[1] <= Xc.shape[0]:
        XtY = Xc.T @ Yc
        XtX = Xc.T @ Xc
        YtY = Yc.T @ Yc
        num = XtY.square().sum()
        den = (XtX.square().sum() * YtY.square().sum()).sqrt().clamp_min(1e-12)
    else:
        K = Xc @ Xc.T
        L = Yc @ Yc.T
        num = (K * L).sum()
        den = (K.square().sum() * L.square().sum()).sqrt().clamp_min(1e-12)
    return float((num / den).item())


def _erank_matrix(X: torch.Tensor) -> float:
    """Effective rank `exp(H(s^2 / sum(s^2)))` of centered `(N, D)` feature matrix."""
    Xc = X.float() - X.float().mean(dim=0, keepdim=True)
    if Xc.shape[0] > 4096:
        idx = torch.linspace(0, Xc.shape[0] - 1, 4096, dtype=torch.long, device=Xc.device)
        Xc = Xc[idx]
    s = torch.linalg.svdvals(Xc)
    p = s.square()
    p = p / p.sum().clamp_min(1e-12)
    p = p.clamp_min(1e-12)
    return float(torch.exp(-(p * p.log()).sum()).item())


def _cross_group_ridge_r2(X_src: torch.Tensor, Y_dst: torch.Tensor, ep_ids: np.ndarray, seed: int = 42) -> float:
    """5-fold ep-disjoint Ridge R² predicting group `Y_dst (N, D)` from `X_src (N, D)`."""
    dev = X_src.device
    N, D = int(X_src.shape[0]), int(X_src.shape[1])
    u_ep = np.unique(ep_ids)
    perm = np.random.default_rng(seed).permutation(u_ep)
    ep2f = {int(e): i % 5 for i, e in enumerate(perm)}
    folds = np.array([ep2f[int(e)] for e in ep_ids], dtype=np.int64)
    preds = torch.empty_like(Y_dst, dtype=torch.float32)
    eye_d = torch.eye(D, device=dev, dtype=torch.float32)
    for f in range(5):
        va = torch.from_numpy(folds == f).to(dev)
        tr = ~va
        Xtr = X_src[tr].float()
        Ytr = Y_dst[tr].float()
        Xva = X_src[va].float()
        mu_x = Xtr.mean(dim=0, keepdim=True)
        mu_y = Ytr.mean(dim=0, keepdim=True)
        Xtr_c = Xtr - mu_x
        Ytr_c = Ytr - mu_y
        Xva_c = Xva - mu_x
        W = torch.linalg.solve(Xtr_c.T @ Xtr_c + 10.0 * eye_d, Xtr_c.T @ Ytr_c)
        preds[va] = Xva_c @ W + mu_y
    var_y = (Y_dst.float() - Y_dst.float().mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
    r2 = 1.0 - (preds - Y_dst.float()).square().mean() / var_y
    return round(float(r2.item()), 4)


def _window_stage_labels_from_ep(ep_gt: Dict[str, Any], w_start_s4: int, L: int, ln_s4: int) -> Tuple[int, bool, Tuple[int, int]]:
    """Compute dominant stage, pure-stage flag, and `(start_stage, end_stage)` for a native window."""
    t_grasp = int(ep_gt["t_grasp"])
    t_rel = int(ep_gt["t_release"])
    T = int(ep_gt["T"])
    # Classify every sampled s4-frame inside `[w_start_s4 .. min(w_start_s4 + L - 1, ln_s4 - 1)]`
    # Using exact D6.2/D6.3 macro_stage convention: 0=approach, 1=grasp, 2=carry, 3=release, 4=retreat
    f_stages: List[int] = []
    for dt in range(L):
        t20 = min((w_start_s4 + dt) * TEMPORAL_STRIDE_S4, T - 1)
        if t20 < t_grasp - 8:
            st = 0
        elif t20 <= t_grasp + 8:
            st = 1
        elif t20 < t_rel - 8:
            st = 2
        elif t20 <= t_rel + 8:
            st = 3
        else:
            st = 4
        f_stages.append(st)
    vals, cnts = np.unique(f_stages, return_counts=True)
    dom = int(vals[int(np.argmax(cnts))])
    is_pure = bool(len(vals) == 1)
    return dom, is_pure, (int(f_stages[0]), int(f_stages[-1]))


@torch.inference_mode()
def run_intra_group_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D7B_INTRA_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    out_path = D7B_INTRA_DIR / f"d7b_intra_group_redundancy_seed{seed}.json"
    summary: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {}

    with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
        gt_all = pickle.load(f)
    meta = torch.load(d63_pkg.D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    gids = meta["ep"]["gid"].tolist()
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")

    for arm in arms:
        ta = time.monotonic()
        spec = VARIANT_SPECS[arm]
        L = int(spec["window_frames_s4"])
        G = int(spec["num_groups"])
        pre_dir = variant_pretrain_dir(arm, seed)
        enc, _ = load_frozen_d7b_encoder(pre_dir / "encoder_ema.pt", device=device)

        z_op_list, z_ctx_list, top_idx_list, ep_id_list, pure_list = [], [], [], [], []
        mm_cache: Dict[str, np.ndarray] = {}
        for gid in gids:
            rec = p4x4_idx.records_by_gid[gid]
            pf = rec["patches_file"]
            if pf not in mm_cache:
                mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            ep_arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)

            # Use complete non-overlapping windows (skip tail-clamped windows where end >= ln)
            m_full = max(1, ln // L)
            starts = np.arange(m_full, dtype=np.int64) * L
            safe_c = np.minimum(starts[:, None] + np.arange(L)[None, :], ln - 1)
            safe_f = np.minimum(starts[:, None] + L + np.arange(CHUNK_FRAMES_S4)[None, :], ln - 1)
            cc = torch.from_numpy(ep_arr[safe_c]).to(device=device, dtype=torch.float32)
            cf = torch.from_numpy(ep_arr[safe_f]).to(device=device, dtype=torch.float32)
            res = enc.forward_windows(cc, cf)
            z_op_list.append(res["z_op"].cpu())     # (m_full, G, 32, 384)
            z_ctx_list.append(res["z_ctx"].cpu())   # (m_full, G, 32, 384)
            top_idx_list.append(res["top_idx"].cpu())
            ep_id_list.extend([gid] * m_full)
            ep_gt = gt_all[gid]
            for ws in starts.tolist():
                _, is_p, _ = _window_stage_labels_from_ep(ep_gt, ws, L, ln)
                pure_list.append(is_p)
        mm_cache.clear()
        del enc
        torch.cuda.empty_cache()

        Z_op = torch.cat(z_op_list, dim=0)     # (N_w, G, 32, 384)
        Z_ctx = torch.cat(z_ctx_list, dim=0)   # (N_w, G, 32, 384)
        T_idx = torch.cat(top_idx_list, dim=0) # (N_w, 8)
        ep_np = np.asarray(ep_id_list, dtype=np.int64)
        pure_np = np.asarray(pure_list, dtype=bool)
        N_w = int(Z_op.shape[0])

        # Gather active cells `(N_w * 8, G, 384)` and background cells
        b_idx = torch.arange(N_w)[:, None].expand(N_w, 8)
        zop_act = Z_op.permute(0, 2, 1, 3)[b_idx, T_idx].reshape(N_w * 8, G, OP_DIM).to(device)
        zctx_act = Z_ctx.permute(0, 2, 1, 3)[b_idx, T_idx].reshape(N_w * 8, G, CTX_DIM).to(device)
        is_act = torch.zeros((N_w, NUM_SPATIAL_TOKENS), dtype=torch.bool).scatter_(1, T_idx, True)
        zop_bg = Z_op.permute(0, 2, 1, 3)[~is_act].to(device)

        # Effective rank: per-group vs concatenated across G groups (on active cells!)
        per_g_erank_op = [round(_erank_matrix(zop_act[:, g]), 2) for g in range(G)]
        per_g_erank_ctx = [round(_erank_matrix(zctx_act[:, g]), 2) for g in range(G)]
        concat_erank_op = round(_erank_matrix(zop_act.reshape(N_w * 8, G * OP_DIM)), 2)
        concat_erank_ctx = round(_erank_matrix(zctx_act.reshape(N_w * 8, G * CTX_DIM)), 2)
        mean_g_erank_op = float(np.mean(per_g_erank_op))
        mean_g_erank_ctx = float(np.mean(per_g_erank_ctx))

        arm_entry: Dict[str, Any] = {
            "label": spec["label"],
            "window_frames_s4": L,
            "num_groups": G,
            "n_full_windows": N_w,
            "frac_pure_stage_windows": round(float(pure_np.mean()), 4),
            "frac_transition_windows": round(float((~pure_np).mean()), 4),
            "active_cell_erank_per_group_z_op": per_g_erank_op,
            "active_cell_erank_concat_z_op": concat_erank_op,
            "active_cell_erank_gain_ratio_z_op": round(concat_erank_op / max(mean_g_erank_op, 1e-6), 4),
            "active_cell_redundancy_index_z_op": round(
                1.0 - (concat_erank_op / max(mean_g_erank_op, 1e-6) - 1.0) / max(G - 1, 1), 4
            ) if G > 1 else 0.0,
            "active_cell_erank_per_group_z_ctx": per_g_erank_ctx,
            "active_cell_erank_concat_z_ctx": concat_erank_ctx,
            "active_cell_erank_gain_ratio_z_ctx": round(concat_erank_ctx / max(mean_g_erank_ctx, 1e-6), 4),
            "pairwise_groups": {},
        }

        if G > 1:
            # Subsample 4096 windows for fast exact CKA / Ridge
            sub_idx = np.linspace(0, N_w - 1, min(N_w, 4096), dtype=np.int64)
            zop_mean_sp = Z_op.mean(dim=2).to(device)    # (N_w, G, 384)
            zctx_mean_sp = Z_ctx.mean(dim=2).to(device)  # (N_w, G, 384)
            for gi in range(G):
                for gj in range(gi + 1, G):
                    pkey = f"g{gi}_vs_g{gj}"
                    # Whole-window flattened cosine (all 32 cells)
                    wi_op = Z_op[:, gi].flatten(1).to(device)
                    wj_op = Z_op[:, gj].flatten(1).to(device)
                    wi_ctx = Z_ctx[:, gi].flatten(1).to(device)
                    wj_ctx = Z_ctx[:, gj].flatten(1).to(device)
                    cos_op_all = F.cosine_similarity(wi_op, wj_op, dim=-1, eps=1e-6).cpu().numpy()
                    cos_ctx_all = F.cosine_similarity(wi_ctx, wj_ctx, dim=-1, eps=1e-6).cpu().numpy()
                    cos_act_op = float(F.cosine_similarity(zop_act[:, gi], zop_act[:, gj], dim=-1, eps=1e-6).mean().item())
                    cos_bg_op = float(F.cosine_similarity(zop_bg[:, gi], zop_bg[:, gj], dim=-1, eps=1e-6).mean().item())

                    cka_act_op = _linear_cka(zop_act[:4096, gi], zop_act[:4096, gj])
                    cka_act_ctx = _linear_cka(zctx_act[:4096, gi], zctx_act[:4096, gj])
                    r2_op = _cross_group_ridge_r2(zop_mean_sp[sub_idx, gi], zop_mean_sp[sub_idx, gj], ep_np[sub_idx], seed=seed)
                    r2_ctx = _cross_group_ridge_r2(zctx_mean_sp[sub_idx, gi], zctx_mean_sp[sub_idx, gj], ep_np[sub_idx], seed=seed)

                    arm_entry["pairwise_groups"][pkey] = {
                        "z_op_cos_all": round(float(cos_op_all.mean()), 4),
                        "z_op_cos_pure_stage": round(float(cos_op_all[pure_np].mean()), 4) if pure_np.any() else None,
                        "z_op_cos_transition": round(float(cos_op_all[~pure_np].mean()), 4) if (~pure_np).any() else None,
                        "z_op_cos_active_cells": round(cos_act_op, 4),
                        "z_op_cos_bg_cells": round(cos_bg_op, 4),
                        "z_ctx_cos_all": round(float(cos_ctx_all.mean()), 4),
                        "active_cell_linear_cka_z_op": round(cka_act_op, 4),
                        "active_cell_linear_cka_z_ctx": round(cka_act_ctx, 4),
                        "cross_group_ridge_r2_z_op": r2_op,
                        "cross_group_ridge_r2_z_ctx": r2_ctx,
                    }

        arm_entry["elapsed_sec"] = round(time.monotonic() - ta, 1)
        summary[arm] = arm_entry
        atomic_write_json(summary, out_path)
        del Z_op, Z_ctx, zop_act, zctx_act, zop_bg
        torch.cuda.empty_cache()

        g01 = arm_entry["pairwise_groups"].get("g0_vs_g1", {})
        print(
            f"[D7.B IntraGroup:{arm:14s}] N_w={N_w} pure={100*arm_entry['frac_pure_stage_windows']:.1f}% | "
            f"eRank(perG={per_g_erank_op}, concat={concat_erank_op}, gain={arm_entry['active_cell_erank_gain_ratio_z_op']:.2f}x, "
            f"red={arm_entry['active_cell_redundancy_index_z_op']:.3f}) | "
            f"g0-g1: cos_act={g01.get('z_op_cos_active_cells')} CKA={g01.get('active_cell_linear_cka_z_op')} "
            f"RidgeR2={g01.get('cross_group_ridge_r2_z_op')}",
            flush=True,
        )

    print(f"[D7.B IntraGroup DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 3: Native Full-Window Cross-Task Reuse, Effective Neighbors & Purity
# ---------------------------------------------------------------------------

@torch.inference_mode()
def _eval_native_window_reuse_for_model(
    model_key: str,
    label: str,
    L: int,
    G: int,
    full_model: Any,
    gt_all: Dict[int, Dict[str, Any]],
    meta_d63: Dict[str, Any],
    p4x4_idx: P4x4ShardIndex,
    device: torch.device,
) -> Dict[str, Any]:
    """Run native-window cross-task CellReuse audit across all 1,170 held-out Combination episodes."""
    ta = time.monotonic()
    ep_meta = meta_d63["ep"]
    gids = ep_meta["gid"].tolist()
    E = len(gids)
    is_d3 = (model_key == "d3_cell_reuse")

    # 1. Extract native non-overlapping windows for all 1,170 held-out episodes
    ep_win_start = np.zeros(E, dtype=np.int64)
    ep_win_count = np.zeros(E, dtype=np.int64)
    win_ep_idx, win_task_id, win_src_id, win_gex_id, win_gloc_id, win_bib, win_split = [], [], [], [], [], [], []
    win_dom_st, win_pure, win_trans_id, win_t_center = [], [], [], []
    z_cells_list, ctx_cells_list, tgt_cells_list, cell_ids_list = [], [], [], []
    q_cells_list, k_cells_list = [], []

    mm_cache: Dict[str, np.ndarray] = {}
    full_model.eval()
    rm = full_model.reuse_module
    temp = float(rm.log_temp.exp().clamp(0.05, 0.50).item())
    K_act = int(full_model.top_k_active_cells)
    top_k = int(rm.top_k_donors)

    ptr = 0
    for ei, gid in enumerate(gids):
        rec = p4x4_idx.records_by_gid[gid]
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        ep_arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
        ep_gt = gt_all[gid]

        m_win = (ln + L - 1) // L
        ep_win_start[ei] = ptr
        ep_win_count[ei] = m_win
        ptr += m_win

        starts = np.arange(m_win, dtype=np.int64) * L
        safe_c = np.minimum(starts[:, None] + np.arange(L)[None, :], ln - 1)
        safe_f = np.minimum(starts[:, None] + L + np.arange(CHUNK_FRAMES_S4)[None, :], ln - 1)
        cc = torch.from_numpy(ep_arr[safe_c]).to(device=device, dtype=torch.float32)
        cf = torch.from_numpy(ep_arr[safe_f]).to(device=device, dtype=torch.float32)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b_raw = full_model.local_encoder(cc)
        if is_d3:
            z_op = full_model.extract_z_op(b_raw).float().unsqueeze(1)  # (m_win, 1, 32, 384)
            anc = full_model.encode_e38b_anchor_signals(cc, None, cf, None)
        else:
            z_op = full_model.extract_z_op(b_raw).float()               # (m_win, G, 32, 384)
            anc = full_model.encode_d7b_anchor_signals(cc, cf)
        ctx = anc["ctx_reuse"]  # (m_win, 32, 384)
        tgt = anc["tgt_reuse"]  # (m_win, 32, 384)

        gate, top_idx, _, _ = compute_self_supervised_saliency(tgt, top_k=K_act, bg_floor=BG_SALIENCY_FLOOR)
        z_op_g = z_op * gate[:, None, :, None]  # (m_win, G, 32, 384)
        z_sp = z_op_g.permute(0, 2, 1, 3)       # (m_win, 32, G, 384)
        zc = z_sp.gather(1, top_idx[:, :, None, None].expand(m_win, K_act, G, OP_DIM))  # (m_win, K_act, G, 384)
        ctxc = ctx.gather(1, top_idx[:, :, None].expand(m_win, K_act, OP_DIM))
        tgtc = tgt.gather(1, top_idx[:, :, None].expand(m_win, K_act, OP_DIM))

        z_cells_list.append(zc.to(torch.float16).cpu())
        ctx_cells_list.append(ctxc.to(torch.float16).cpu())
        tgt_cells_list.append(tgtc.to(torch.float16).cpu())
        cell_ids_list.append(top_idx.to(torch.int16).cpu())

        for w_i, ws in enumerate(starts.tolist()):
            dom, is_p, tsig = _window_stage_labels_from_ep(ep_gt, ws, L, ln)
            t_c = min((ws + 0.5 * L) * TEMPORAL_STRIDE_S4, float(ep_gt["T"] - 1))
            win_ep_idx.append(ei)
            win_task_id.append(int(ep_meta["task_id"][ei]))
            win_src_id.append(int(ep_meta["src_loc_id"][ei]))
            win_gex_id.append(int(ep_meta["goal_exact_id"][ei]))
            win_gloc_id.append(int(ep_meta["goal_loc_id"][ei]))
            win_bib.append(bool(ep_meta["is_bib"][ei]))
            win_split.append(int(ep_meta["split"][ei]))
            win_dom_st.append(dom)
            win_pure.append(is_p)
            win_trans_id.append(tsig[0] * 5 + tsig[1])
            win_t_center.append(t_c)
    mm_cache.clear()

    N_w = ptr
    Z_cells = torch.cat(z_cells_list, dim=0)     # (N_w, K_act, G, 384) fp16
    CTX_cells = torch.cat(ctx_cells_list, dim=0) # (N_w, K_act, 384) fp16
    TGT_cells = torch.cat(tgt_cells_list, dim=0) # (N_w, K_act, 384) fp16
    CID_cells = torch.cat(cell_ids_list, dim=0)  # (N_w, K_act) int16

    # 2. Compute exact Router Q/K across the entire held-out pool (2D-detrended globally!)
    N_c = N_w * K_act
    cid_flat = CID_cells.reshape(N_c).to(device=device, dtype=torch.long)
    sp_flat = cid_flat % NUM_PATCHES_4X4
    cam_flat = cid_flat // NUM_PATCHES_4X4
    z_flat_gpu = Z_cells.reshape(N_c, G * OP_DIM).to(device=device, dtype=torch.float32)
    z_det = detrend_2d_spatial_position(z_flat_gpu, sp_flat)

    d_rk = int(rm.cam_emb.embedding_dim)
    Q_all = torch.empty((N_c, d_rk), device=device, dtype=torch.float16)
    K_all = torch.empty((N_c, d_rk), device=device, dtype=torch.float16)
    for s in range(0, N_c, 4096):
        e = min(s + 4096, N_c)
        ce = rm.cam_emb(cam_flat[s:e])
        Q_all[s:e] = F.normalize(rm.q_proj(z_det[s:e]) + ce, dim=-1, eps=1e-6).to(torch.float16)
        K_all[s:e] = F.normalize(rm.k_proj(z_det[s:e]) + ce, dim=-1, eps=1e-6).to(torch.float16)
    del z_flat_gpu, z_det
    torch.cuda.empty_cache()

    # Metadata tensors on GPU
    t_w = torch.tensor(win_task_id, device=device, dtype=torch.long)
    s_w = torch.tensor(win_src_id, device=device, dtype=torch.long)
    g_w = torch.tensor(win_gex_id, device=device, dtype=torch.long)
    gl_w = torch.tensor(win_gloc_id, device=device, dtype=torch.long)
    bib_w = torch.tensor(win_bib, device=device, dtype=torch.bool)
    st_w = torch.tensor(win_dom_st, device=device, dtype=torch.long)
    tr_w = torch.tensor(win_trans_id, device=device, dtype=torch.long)
    pure_w = torch.tensor(win_pure, device=device, dtype=torch.bool)

    t_c = t_w[:, None].expand(N_w, K_act).reshape(N_c)
    s_c = s_w[:, None].expand(N_w, K_act).reshape(N_c)
    g_c = g_w[:, None].expand(N_w, K_act).reshape(N_c)
    gl_c = gl_w[:, None].expand(N_w, K_act).reshape(N_c)
    bib_c = bib_w[:, None].expand(N_w, K_act).reshape(N_c)
    st_c = st_w[:, None].expand(N_w, K_act).reshape(N_c)
    tr_c = tr_w[:, None].expand(N_w, K_act).reshape(N_c)
    w_id_c = torch.arange(N_w, device=device, dtype=torch.long)[:, None].expand(N_w, K_act).reshape(N_c)

    # 3. Exact Cross-Task Cell-Level Top-K Routing (`task(d) != task(q)`) + Reuse Prediction
    Z_cells_gpu = Z_cells.reshape(N_c, G, OP_DIM).to(device=device, dtype=torch.float16)
    CTX_gpu = CTX_cells.reshape(N_c, OP_DIM).to(device=device, dtype=torch.float32)
    TGT_gpu = TGT_cells.reshape(N_c, OP_DIM).to(device=device, dtype=torch.float32)

    shuf_rng = torch.Generator(device=device)
    shuf_rng.manual_seed(7742)
    perm_c = torch.randperm(N_c, generator=shuf_rng, device=device)

    # Accumulators
    w_cat_win = np.zeros((N_w, 4), dtype=np.float64)       # [SS_SG, SS_DG, DS_SG, DS_DG]
    w_same_stage = np.zeros(N_w, dtype=np.float64)
    w_same_trans = np.zeros(N_w, dtype=np.float64)
    w_opp_bib_same_gl = np.zeros(N_w, dtype=np.float64)
    w_same_gl = np.zeros(N_w, dtype=np.float64)
    n_eff_cell_sum = 0.0
    n_eff_win_list = np.zeros(N_w, dtype=np.float64)
    w_max_sum = 0.0
    donor_win_hits = np.zeros(N_w, dtype=np.float64)

    # Prediction MSE & loss accumulators (overall, pure-stage, transition-stage)
    sq_soft = np.zeros(N_w, dtype=np.float64)
    sq_t1 = np.zeros(N_w, dtype=np.float64)
    sq_self = np.zeros(N_w, dtype=np.float64)
    sq_null = np.zeros(N_w, dtype=np.float64)
    sq_shuf = np.zeros(N_w, dtype=np.float64)
    sq_rev = np.zeros(N_w, dtype=np.float64)
    l_soft_arr = np.zeros(N_w, dtype=np.float64)
    l_null_arr = np.zeros(N_w, dtype=np.float64)
    l_shuf_arr = np.zeros(N_w, dtype=np.float64)

    K_T = K_all.float().T  # (d_rk, N_c)
    chunk_w = 128  # 128 windows = 1,024 active cells per batch
    for ws in range(0, N_w, chunk_w):
        we = min(ws + chunk_w, N_w)
        cs, ce = ws * K_act, we * K_act
        b_c = ce - cs

        scores = (Q_all[cs:ce].float() @ K_T) / temp  # (b_c, N_c)
        valid = t_c[cs:ce, None] != t_c[None, :]      # strictly cross-task (& thus cross-episode!)
        scores.masked_fill_(~valid, -1e9)
        top_vals, top_idx = torch.topk(scores, k=top_k, dim=-1)  # (b_c, K)
        W_k = torch.softmax(top_vals, dim=-1)                     # (b_c, K)

        # Effective neighbors (cell level)
        ent_c = -(W_k * W_k.clamp_min(1e-8).log()).sum(dim=-1)
        n_eff_cell_sum += float(torch.exp(ent_c).sum().item())
        w_max_sum += float(W_k[:, 0].sum().item())

        # Donor properties for top-K
        d_s = s_c[top_idx]
        d_g = g_c[top_idx]
        d_gl = gl_c[top_idx]
        d_bib = bib_c[top_idx]
        d_st = st_c[top_idx]
        d_tr = tr_c[top_idx]
        d_wid = w_id_c[top_idx]

        q_s = s_c[cs:ce, None]
        q_g = g_c[cs:ce, None]
        q_gl = gl_c[cs:ce, None]
        q_bib = bib_c[cs:ce, None]
        q_st = st_c[cs:ce, None]
        q_tr = tr_c[cs:ce, None]

        ss = d_s == q_s
        sg = d_g == q_g
        c0 = (W_k * (ss & sg).float()).sum(dim=-1)
        c1 = (W_k * (ss & (~sg)).float()).sum(dim=-1)
        c2 = (W_k * ((~ss) & sg).float()).sum(dim=-1)
        c3 = (W_k * ((~ss) & (~sg)).float()).sum(dim=-1)
        cats_b = torch.stack([c0, c1, c2, c3], dim=-1).reshape(we - ws, K_act, 4).mean(dim=1)
        w_cat_win[ws:we] = cats_b.cpu().numpy()

        w_same_stage[ws:we] = (W_k * (d_st == q_st).float()).sum(dim=-1).reshape(we - ws, K_act).mean(dim=1).cpu().numpy()
        w_same_trans[ws:we] = (W_k * (d_tr == q_tr).float()).sum(dim=-1).reshape(we - ws, K_act).mean(dim=1).cpu().numpy()
        sgl = d_gl == q_gl
        w_same_gl[ws:we] = (W_k * sgl.float()).sum(dim=-1).reshape(we - ws, K_act).mean(dim=1).cpu().numpy()
        w_opp_bib_same_gl[ws:we] = (W_k * (sgl & (d_bib != q_bib)).float()).sum(dim=-1).reshape(we - ws, K_act).mean(dim=1).cpu().numpy()

        # Unique donor window effective count per query window & hubness hits
        d_wid_np = d_wid.reshape(we - ws, K_act * top_k).cpu().numpy()
        w_k_np = (W_k.reshape(we - ws, K_act * top_k) / float(K_act)).cpu().numpy()
        for bi in range(we - ws):
            uw, inv = np.unique(d_wid_np[bi], return_inverse=True)
            pw = np.bincount(inv, weights=w_k_np[bi])
            pw = pw / max(pw.sum(), 1e-8)
            n_eff_win_list[ws + bi] = float(np.exp(-(pw * np.log(np.maximum(pw, 1e-12))).sum()))
            donor_win_hits[uw] += pw

        # Cross-task Reuse Prediction using actual EMA `forward_pred`
        z_donors_k = Z_cells_gpu[top_idx].float()                 # (b_c, K, G, 384)
        z_soft = torch.einsum("bk,bkgd->bgd", W_k, z_donors_k)    # (b_c, G, 384)
        z_t1 = z_donors_k[:, 0]                                   # (b_c, G, 384)
        z_self = Z_cells_gpu[cs:ce].float()                       # (b_c, G, 384)
        z_shuf = torch.einsum("bk,bkgd->bgd", W_k, Z_cells_gpu[perm_c[top_idx]].float())

        ctx_b = CTX_gpu[cs:ce]
        tgt_b = TGT_gpu[cs:ce]
        cid_b = cid_flat[cs:ce]
        if is_d3:
            p_soft = rm.forward_pred(ctx_b, z_soft[:, 0], cid_b, None)
            p_t1 = rm.forward_pred(ctx_b, z_t1[:, 0], cid_b, None)
            p_self = rm.forward_pred(ctx_b, z_self[:, 0], cid_b, None)
            p_null = rm.forward_pred(ctx_b, torch.zeros_like(z_self[:, 0]), cid_b, None)
            p_shuf = rm.forward_pred(ctx_b, z_shuf[:, 0], cid_b, None)
            p_rev = p_soft
        else:
            p_soft = rm.forward_pred(ctx_b, z_soft, cid_b)
            p_t1 = rm.forward_pred(ctx_b, z_t1, cid_b)
            p_self = rm.forward_pred(ctx_b, z_self, cid_b)
            p_null = rm.forward_pred(ctx_b, torch.zeros_like(z_self), cid_b)
            p_shuf = rm.forward_pred(ctx_b, z_shuf, cid_b)
            p_rev = rm.forward_pred(ctx_b, z_soft.flip(dims=[1]), cid_b) if G > 1 else p_soft

        sq_soft[ws:we] = (p_soft - tgt_b).square().mean(dim=-1).reshape(we - ws, K_act).mean(dim=1).cpu().numpy()
        sq_t1[ws:we] = (p_t1 - tgt_b).square().mean(dim=-1).reshape(we - ws, K_act).mean(dim=1).cpu().numpy()
        sq_self[ws:we] = (p_self - tgt_b).square().mean(dim=-1).reshape(we - ws, K_act).mean(dim=1).cpu().numpy()
        sq_null[ws:we] = (p_null - tgt_b).square().mean(dim=-1).reshape(we - ws, K_act).mean(dim=1).cpu().numpy()
        sq_shuf[ws:we] = (p_shuf - tgt_b).square().mean(dim=-1).reshape(we - ws, K_act).mean(dim=1).cpu().numpy()
        sq_rev[ws:we] = (p_rev - tgt_b).square().mean(dim=-1).reshape(we - ws, K_act).mean(dim=1).cpu().numpy()

        l_soft_arr[ws:we] = rm.per_cell_pred_loss(p_soft, tgt_b).reshape(we - ws, K_act).mean(dim=1).cpu().numpy()
        l_null_arr[ws:we] = rm.per_cell_pred_loss(p_null, tgt_b).reshape(we - ws, K_act).mean(dim=1).cpu().numpy()
        l_shuf_arr[ws:we] = rm.per_cell_pred_loss(p_shuf, tgt_b).reshape(we - ws, K_act).mean(dim=1).cpu().numpy()

    # Exact global target variance for R² (overall, pure, transition)
    pure_np = np.asarray(win_pure, dtype=bool)
    st_np = np.asarray(win_dom_st, dtype=np.int64)
    bib_np = np.asarray(win_bib, dtype=bool)
    gl_np = np.asarray(win_gloc_id, dtype=np.int64)
    t_np = np.asarray(win_task_id, dtype=np.int64)
    s_np = np.asarray(win_src_id, dtype=np.int64)
    g_np = np.asarray(win_gex_id, dtype=np.int64)
    tc_np = np.asarray(win_t_center, dtype=np.float64)

    def _r2_slice(mask: np.ndarray) -> Dict[str, Any]:
        if not mask.any():
            return {"n_win": 0}
        m_t = torch.from_numpy(mask).to(device)
        tgt_sub = TGT_gpu.reshape(N_w, K_act, OP_DIM)[m_t].reshape(-1, OP_DIM)
        var_t = float((tgt_sub - tgt_sub.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
        s_r2 = 1.0 - float(sq_soft[mask].mean()) / var_t
        t1_r2 = 1.0 - float(sq_t1[mask].mean()) / var_t
        se_r2 = 1.0 - float(sq_self[mask].mean()) / var_t
        nu_r2 = 1.0 - float(sq_null[mask].mean()) / var_t
        sh_r2 = 1.0 - float(sq_shuf[mask].mean()) / var_t
        rv_r2 = 1.0 - float(sq_rev[mask].mean()) / var_t
        return {
            "n_win": int(mask.sum()),
            "soft_r2": round(s_r2, 4),
            "top1_r2": round(t1_r2, 4),
            "self_r2": round(se_r2, 4),
            "null_r2": round(nu_r2, 4),
            "shuf_r2": round(sh_r2, 4),
            "rev_order_r2": round(rv_r2, 4),
            "reuse_gain_over_null": round(float((l_null_arr[mask] - l_soft_arr[mask]).mean()), 5),
            "donor_shuffle_drop_r2": round(s_r2 - sh_r2, 4),
            "order_reversal_drop_r2": round(s_r2 - rv_r2, 4),
        }

    # 4. Exact random prior & Lift + Candidate Density in native pool
    same_stage_cands = np.zeros(N_w, dtype=np.float64)
    same_trans_cands = np.zeros(N_w, dtype=np.float64)
    prior_cat = np.zeros((N_w, 4), dtype=np.float64)
    prior_opp_bib_gl = np.zeros(N_w, dtype=np.float64)
    task_cache: Dict[int, Tuple[np.ndarray, float]] = {}
    for tid in np.unique(t_np).tolist():
        rep = int(np.where(t_np == tid)[0][0])
        v = t_np != tid
        tot = max(float(v.sum()), 1.0)
        ss = s_np == s_np[rep]
        sg = g_np == g_np[rep]
        sgl = gl_np == gl_np[rep]
        sbib = bib_np == bib_np[rep]
        p4 = np.array([
            (v & ss & sg).sum() / tot,
            (v & ss & (~sg)).sum() / tot,
            (v & (~ss) & sg).sum() / tot,
            (v & (~ss) & (~sg)).sum() / tot,
        ])
        p_opp = float((v & sgl & (~sbib)).sum() / tot)
        task_cache[int(tid)] = (p4, p_opp)
    tr_np = np.asarray(win_trans_id, dtype=np.int64)
    for i in range(N_w):
        prior_cat[i], prior_opp_bib_gl[i] = task_cache[int(t_np[i])]
    # Fast per-(task, stage) / per-(task, trans) candidate counts
    st_counts = {int(s): int((st_np == s).sum()) for s in np.unique(st_np).tolist()}
    tr_counts = {int(tr): int((tr_np == tr).sum()) for tr in np.unique(tr_np).tolist()}
    ts_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    ttr_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    for ti, si, tri in zip(t_np.tolist(), st_np.tolist(), tr_np.tolist()):
        ts_counts[(ti, si)] += 1
        ttr_counts[(ti, tri)] += 1
    for i in range(N_w):
        same_stage_cands[i] = st_counts[int(st_np[i])] - ts_counts[(int(t_np[i]), int(st_np[i]))]
        same_trans_cands[i] = tr_counts[int(tr_np[i])] - ttr_counts[(int(t_np[i]), int(tr_np[i]))]

    # 5. Native-Window Trajectory Stage Switching across all covered episodes
    src_pref_l, goal_pref_l, sw_w_l, sw_norm_l, flip_strict_l, flip_robust_l = [], [], [], [], [], []
    bib_ep_l = []
    for ei in range(E):
        lo, cnt = int(ep_win_start[ei]), int(ep_win_count[ei])
        p_ss = prior_cat[lo, 1]
        p_ds = prior_cat[lo, 2]
        if p_ss <= 0 or p_ds <= 0 or cnt < 2:
            continue
        t_gr = float(ep_meta["t_grasp"][ei])
        t_rl = float(ep_meta["t_release"][ei])
        tc_e = tc_np[lo : lo + cnt]
        wss_e = w_cat_win[lo : lo + cnt, 1]
        wds_e = w_cat_win[lo : lo + cnt, 2]
        m_early = tc_e <= t_gr + 4.0
        m_late = tc_e >= t_rl - 4.0
        if not (m_early.any() and m_late.any()):
            continue
        sp_e = float((wss_e[m_early] - wds_e[m_early]).mean())
        gp_e = float((wds_e[m_late] - wss_e[m_late]).mean())
        sn_early = float(((wss_e[m_early] - wds_e[m_early]) / np.maximum(wss_e[m_early] + wds_e[m_early], 1e-6)).mean())
        sn_late = float(((wds_e[m_late] - wss_e[m_late]) / np.maximum(wss_e[m_late] + wds_e[m_late], 1e-6)).mean())
        src_pref_l.append(sp_e)
        goal_pref_l.append(gp_e)
        sw_w_l.append(sp_e + gp_e)
        sw_norm_l.append(sn_early + sn_late)
        flip_strict_l.append(1.0 if (sp_e > 0.0 and gp_e > 0.0) else 0.0)
        flip_robust_l.append(1.0 if (sn_early > 0.10 and sn_late > 0.10) else 0.0)
        bib_ep_l.append(bool(ep_meta["is_bib"][ei]))

    sw_w_a = np.asarray(sw_w_l)
    sw_n_a = np.asarray(sw_norm_l)
    fs_a = np.asarray(flip_strict_l)
    fr_a = np.asarray(flip_robust_l)
    bib_ea = np.asarray(bib_ep_l)

    def _sw_summary(m: np.ndarray) -> Dict[str, Any]:
        return {
            "n_eps": int(m.sum()),
            "switch_score_w": round(float(sw_w_a[m].mean()), 4),
            "switch_score_norm": round(float(sw_n_a[m].mean()), 4),
            "flip_strict_pct": round(100.0 * float(fs_a[m].mean()), 2),
            "flip_robust_pct": round(100.0 * float(fr_a[m].mean()), 2),
        }

    # 6. BiB vs Non-BiB Same-Goal-Location Direct Counterfactual Donor Gain (Release Windows!)
    rel_bib_idx = np.where((st_np == 3) & bib_np)[0]
    bib_exact_gains, bib_opp_gains = [], []
    rng_pair = np.random.default_rng(42)
    for qi in rel_bib_idx[:600]:
        q_gl = gl_np[qi]
        q_t = t_np[qi]
        cand_exact = np.where((st_np == 3) & (t_np != q_t) & (gl_np == q_gl) & bib_np & (s_np != s_np[qi]))[0]
        cand_opp = np.where((st_np == 3) & (t_np != q_t) & (gl_np == q_gl) & (~bib_np))[0]
        if len(cand_exact) == 0 or len(cand_opp) == 0:
            continue
        di_ex = int(cand_exact[rng_pair.integers(0, len(cand_exact))])
        di_op = int(cand_opp[rng_pair.integers(0, len(cand_opp))])
        cs_q = qi * K_act
        ctx_q = CTX_gpu[cs_q : cs_q + K_act]
        tgt_q = TGT_gpu[cs_q : cs_q + K_act]
        cid_q = cid_flat[cs_q : cs_q + K_act]
        # Match query cells to donor window's best-matching cell via router score!
        q_rk = Q_all[cs_q : cs_q + K_act].float()
        gains_pair = []
        for di in (di_ex, di_op):
            cs_d = di * K_act
            k_rk = K_all[cs_d : cs_d + K_act].float()
            w_d = torch.softmax((q_rk @ k_rk.T) / temp, dim=-1)
            z_d = Z_cells_gpu[cs_d : cs_d + K_act].float()
            z_mix = torch.einsum("ij,jgd->igd", w_d, z_d)
            if is_d3:
                pred = rm.forward_pred(ctx_q, z_mix[:, 0], cid_q, None)
            else:
                pred = rm.forward_pred(ctx_q, z_mix, cid_q)
            l_d = float(rm.per_cell_pred_loss(pred, tgt_q).mean().item())
            gains_pair.append(float(l_null_arr[qi]) - l_d)
        bib_exact_gains.append(gains_pair[0])
        bib_opp_gains.append(gains_pair[1])

    bib_2x2: Dict[str, Any] = {"n_pairs": len(bib_exact_gains)}
    if len(bib_exact_gains) >= 10:
        ex_a = np.asarray(bib_exact_gains)
        op_a = np.asarray(bib_opp_gains)
        diff_a = ex_a - op_a
        try:
            _, pv = wilcoxon(diff_a)
            pv = float(pv)
        except Exception:
            pv = 1.0
        bib_2x2.update({
            "bib_from_bib_exact_DSSG": round(float(ex_a.mean()), 5),
            "bib_from_nb_sameGL": round(float(op_a.mean()), 5),
            "diff_exact_minus_opp": round(float(diff_a.mean()), 5),
            "p_wilcoxon": float(f"{pv:.3e}") if pv < 1e-3 else round(pv, 6),
        })

    # Hubness / donor coverage
    nz_hits = donor_win_hits > 0
    donor_cov_pct = 100.0 * float(nz_hits.mean())
    sorted_hits = np.sort(donor_win_hits)
    top10_share = float(sorted_hits[int(0.90 * N_w) :].sum() / max(sorted_hits.sum(), 1e-8))

    rel_m = st_np == 3
    gr_m = st_np == 1
    out = {
        "label": label,
        "window_frames_s4": L,
        "num_groups": G,
        "n_windows": int(N_w),
        "n_active_cells": int(N_c),
        "elapsed_sec": round(time.monotonic() - ta, 1),
        "neighbors_and_density": {
            "mean_cross_task_same_stage_cands": round(float(same_stage_cands.mean()), 1),
            "mean_cross_task_same_trans_cands": round(float(same_trans_cands.mean()), 1),
            "mean_n_eff_cell": round(n_eff_cell_sum / max(N_c, 1), 3),
            "mean_n_eff_window": round(float(n_eff_win_list.mean()), 3),
            "mean_w_max_cell": round(w_max_sum / max(N_c, 1), 4),
            "unique_donor_window_coverage_pct": round(donor_cov_pct, 2),
            "top10pct_donor_weight_share": round(top10_share, 4),
            "router_temp": round(temp, 4),
        },
        "cross_task_purity": {
            "same_stage_w_frac": round(float(w_same_stage.mean()), 4),
            "same_trans_sig_w_frac": round(float(w_same_trans.mean()), 4),
            "grasp_w_SS_DG": round(float(w_cat_win[gr_m, 1].mean()), 4) if gr_m.any() else None,
            "grasp_lift_SS_DG": round(float((w_cat_win[gr_m, 1] / np.maximum(prior_cat[gr_m, 1], 1e-6)).mean()), 3) if gr_m.any() else None,
            "release_w_DS_SG": round(float(w_cat_win[rel_m, 2].mean()), 4) if rel_m.any() else None,
            "release_lift_DS_SG": round(float((w_cat_win[rel_m, 2] / np.maximum(prior_cat[rel_m, 2], 1e-6)).mean()), 3) if rel_m.any() else None,
            "release_same_gl_w": round(float(w_same_gl[rel_m].mean()), 4) if rel_m.any() else None,
            "release_opp_bib_same_gl_w": round(float(w_opp_bib_same_gl[rel_m].mean()), 4) if rel_m.any() else None,
            "release_opp_bib_same_gl_lift": round(
                float((w_opp_bib_same_gl[rel_m] / np.maximum(prior_opp_bib_gl[rel_m], 1e-6)).mean()), 3
            ) if rel_m.any() else None,
            "release_bib_opp_same_gl_w": round(float(w_opp_bib_same_gl[rel_m & bib_np].mean()), 4) if (rel_m & bib_np).any() else None,
        },
        "native_stage_switching": {
            "all_heldout": _sw_summary(np.ones(len(sw_w_a), dtype=bool)),
            "bib_all": _sw_summary(bib_ea),
            "non_bib_all": _sw_summary(~bib_ea),
        },
        "cross_task_reuse_quality": {
            "all_windows": _r2_slice(np.ones(N_w, dtype=bool)),
            "pure_stage_windows": _r2_slice(pure_np),
            "transition_windows": _r2_slice(~pure_np),
            "release_windows": _r2_slice(rel_m),
            "bib_same_gl_2x2": bib_2x2,
        },
    }
    del Z_cells_gpu, CTX_gpu, TGT_gpu, Q_all, K_all, K_T
    torch.cuda.empty_cache()
    return out


def run_native_reuse_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D7B_NATIVE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    out_path = D7B_NATIVE_DIR / f"d7b_native_reuse_summary_seed{seed}.json"
    summary: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {}

    meta = torch.load(d63_pkg.D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
        gt_all = pickle.load(f)
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")

    if "d3_cell_reuse" not in summary:
        print("\n=== [D7.B NativeReuse] Baseline d3_cell_reuse (L=4, G=1) ===", flush=True)
        m_d3 = _load_d3_full_ema(BASELINE_MODELS["d3_cell_reuse"]["full_ckpt"], device=device)
        summary["d3_cell_reuse"] = _eval_native_window_reuse_for_model(
            "d3_cell_reuse", BASELINE_MODELS["d3_cell_reuse"]["label"], 4, 1, m_d3, gt_all, meta, p4x4_idx, device
        )
        del m_d3
        torch.cuda.empty_cache()
        atomic_write_json(summary, out_path)

    for arm in arms:
        spec = VARIANT_SPECS[arm]
        L = int(spec["window_frames_s4"])
        G = int(spec["num_groups"])
        print(f"\n=== [D7.B NativeReuse] {arm} (L={L}, G={G}) ===", flush=True)
        m = load_d7b_full_model_ema(variant_pretrain_dir(arm, seed) / "latest_full.pt", device=device)
        res = _eval_native_window_reuse_for_model(arm, spec["label"], L, G, m, gt_all, meta, p4x4_idx, device)
        del m
        torch.cuda.empty_cache()
        summary[arm] = res
        atomic_write_json(summary, out_path)

        nb = res["neighbors_and_density"]
        pu = res["cross_task_purity"]
        sw = res["native_stage_switching"]["all_heldout"]
        rq = res["cross_task_reuse_quality"]["all_windows"]
        print(
            f"[D7.B NativeReuse:{arm:14s}] N_w={res['n_windows']} N_eff(c/w)={nb['mean_n_eff_cell']}/{nb['mean_n_eff_window']} "
            f"cov={nb['unique_donor_window_coverage_pct']}% | StPurity={100*pu['same_stage_w_frac']:.1f}% "
            f"RelDS_SG={pu['release_w_DS_SG']}({pu['release_lift_DS_SG']}x) OppBibGL={pu['release_opp_bib_same_gl_w']} | "
            f"Sw={sw['switch_score_w']:+.3f} Flip={sw['flip_strict_pct']:.1f}% | "
            f"xTaskR2(soft/self/null)={rq['soft_r2']}/{rq['self_r2']}/{rq['null_r2']} "
            f"gain={rq['reuse_gain_over_null']:+.4f} shufDrop={rq['donor_shuffle_drop_r2']:+.3f} ({res['elapsed_sec']}s)",
            flush=True,
        )

    print(f"[D7.B NativeReuse DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Stage 4: Shared 14,113-Chunk D6.3 Exported-Token Routing + Same-Loc Container Probe
# ---------------------------------------------------------------------------

def _build_d7b_chunk_grid_cache(
    arm: str,
    seed: int,
    meta: Dict[str, Any],
    gt_all: Dict[int, Dict[str, Any]],
    p4x4_idx: P4x4ShardIndex,
) -> Dict[str, Any]:
    """Map D7.B exported `chunk_cache_32x768.pt` onto exact D6.3 14,113-chunk grid."""
    spec = VARIANT_SPECS[arm]
    L = int(spec["window_frames_s4"])
    G = int(spec["num_groups"])
    pl = torch.load(variant_pretrain_dir(arm, seed) / "chunk_cache_32x768.pt", map_location="cpu", weights_only=False)
    lat = pl["chunk_latents"]   # (N_all, 32, 768) fp16 (already active-cell gated!)
    spans = pl["ep_chunk_spans"]

    gids = meta["ep"]["gid"].tolist()
    N = int(len(meta["ch"]["task_id"]))
    z_ctx = torch.empty((N, NUM_SPATIAL_TOKENS, CTX_DIM), dtype=torch.float16)
    z_op = torch.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float16)

    ptr = 0
    for gid in gids:
        M = int(gt_all[gid]["M"])
        ln = int(p4x4_idx.records_by_gid[gid]["length"])
        c_off, c_len = spans[gid]
        for m in range(M):
            b_idx = map_chunk_m_to_exported_block(m, ln, L, G)
            tok = lat[c_off + b_idx]  # (32, 768)
            z_ctx[ptr] = tok[:, :CTX_DIM]
            z_op[ptr] = tok[:, CTX_DIM:]
            ptr += 1
    assert ptr == N
    del pl, lat
    return {
        "model_key": arm,
        "label": spec["label"],
        "z_ctx": z_ctx,
        "z_op": z_op,
        "router_kind": "none",
    }


def run_d63_container_stage(arms: List[str], seed: int, device: torch.device) -> Tuple[Path, Path]:
    D7B_D63_DIR.mkdir(parents=True, exist_ok=True)
    D7B_CONTAINER_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    meta = torch.load(d63_pkg.D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    priors = torch.load(d63_pkg.D63_CACHE_DIR / "exact_priors.pt", map_location="cpu", weights_only=False)
    bal_pools = torch.load(d63_pkg.D63_CACHE_DIR / "balanced_pools.pt", map_location="cpu", weights_only=False)
    with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
        gt_all = pickle.load(f)
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")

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
        "bib_all": bib,
        "non_bib_all": ~bib,
    }
    ep_slices = {
        "all_heldout": np.ones(E, dtype=bool),
        "test_unseen10": ep["split"] == 1,
        "bib_all": ep["is_bib"],
        "non_bib_all": ~ep["is_bib"],
    }

    d63_path = D7B_D63_DIR / f"d7b_d63_chunkgrid_summary_seed{seed}.json"
    d63_sum: Dict[str, Any] = json.loads(d63_path.read_text()) if d63_path.is_file() else {}

    # Cache D7.B chunk-grid caches for both D6.3 cosine channels and Container Probe
    d7b_caches: Dict[str, Dict[str, Any]] = {}
    for arm in arms:
        spec = VARIANT_SPECS[arm]
        d63_pkg.MODEL_SPECS[arm] = {"label": spec["label"], "kind": "d7b", "has_router": False}
        d63_re.MODEL_SPECS[arm] = d63_pkg.MODEL_SPECS[arm]
        ta = time.monotonic()
        mcache = _build_d7b_chunk_grid_cache(arm, seed, meta, gt_all, p4x4_idx)
        d7b_caches[arm] = mcache

        part1: Dict[str, Any] = {}
        part2: Dict[str, Any] = {}
        for ch_name in ("z_op_cos", "z_ctx_cos", "full_cos"):
            r = d63_re.run_channel_routing(arm, ch_name, meta, mcache, bal_pools, device=device)
            ch_p1: Dict[str, Any] = {}
            for pool_name, pr_key, cpr_key in (
                ("nat_all", "nat_all", "conf_nat_all"),
                ("nat_same", "nat_same", "conf_nat_same"),
            ):
                ch_p1[pool_name] = {
                    sl_nm: d63_p1._summarize_natural_pool(r[pool_name], priors[pr_key], priors[cpr_key], st, sl_m)
                    for sl_nm, sl_m in ch_slices.items()
                }
            for pool_name, cats in (("bal3_all", (1, 2, 3)), ("bal3_same", (1, 2, 3))):
                ch_p1[pool_name] = {
                    sl_nm: d63_p1._summarize_balanced_pool(r[pool_name], cats, st, sl_m)
                    for sl_nm, sl_m in ch_slices.items()
                }
            ch_p1["xloc_vs_sameloc_release"] = _audit_xloc_vs_sameloc_routing(r, meta)
            part1[ch_name] = ch_p1

            ch_p2: Dict[str, Any] = {}
            for pool_name in ("nat_all", "bal3_all", "bal3_same"):
                pr_nat = priors["nat_all"] if pool_name == "nat_all" else priors["nat_same"]
                w_ss, w_ds, l_ss, l_ds, v_ch = d63_p2._reconstruct_full_arrays(
                    r[pool_name], pool_name, N, pr_nat
                )
                ep_res = d63_p2._analyze_episode_switching(w_ss, w_ds, l_ss, l_ds, v_ch, meta)
                ch_p2[pool_name] = {
                    sl_nm: d63_p2._summarize_switching_slice(ep_res, sl_m)
                    for sl_nm, sl_m in ep_slices.items()
                }
            part2[ch_name] = ch_p2

        d63_sum[arm] = {
            "label": spec["label"],
            "elapsed_sec": round(time.monotonic() - ta, 1),
            "part1": part1,
            "part2": part2,
        }
        atomic_write_json(d63_sum, d63_path)
        z_sw = part2["z_op_cos"]["bal3_all"]["all_heldout"]["switch_score_w"]
        z_fl = part2["z_op_cos"]["bal3_all"]["all_heldout"]["flip_strict_pct"]
        f_sw = part2["full_cos"]["bal3_all"]["all_heldout"]["switch_score_w"]
        f_fl = part2["full_cos"]["bal3_all"]["all_heldout"]["flip_strict_pct"]
        print(
            f"[D7.B D6.3 ChunkGrid:{arm:14s}] Bal3 Switch(z_op/full)={z_sw:+.3f}/{f_sw:+.3f} "
            f"Flip={z_fl:.1f}%/{f_fl:.1f}% ({d63_sum[arm]['elapsed_sec']}s)",
            flush=True,
        )

    # Direct Same-Location Different-Container Discrimination Probe (baselines + D7.B arms)
    rel_mask = ch["macro_stage"] == 3
    gl_all = ch["goal_loc_id"]
    bib_all = ch["is_bib"]
    shared_locs_all = [
        int(l) for l in np.unique(gl_all[rel_mask])
        if (bib_all[rel_mask & (gl_all == l)].sum() >= 5) and ((~bib_all[rel_mask & (gl_all == l)]).sum() >= 5)
    ]
    shared_locs_bal = [
        int(l) for l in shared_locs_all
        if (bib_all[rel_mask & (gl_all == l)].sum() >= 30) and ((~bib_all[rel_mask & (gl_all == l)]).sum() >= 30)
    ]
    subsets = {
        "release_all_10_shared_locs": np.where(rel_mask & np.isin(gl_all, shared_locs_all))[0],
        "release_3_balanced_locs": np.where(rel_mask & np.isin(gl_all, shared_locs_bal))[0],
    }

    cont_path = D7B_CONTAINER_DIR / f"same_loc_container_probe_seed{seed}.json"
    results: Dict[str, Any] = json.loads(cont_path.read_text()) if cont_path.is_file() else {
        "shared_locs_all": [meta["vocab"]["goal_loc_names"][l] for l in shared_locs_all],
        "shared_locs_balanced": [meta["vocab"]["goal_loc_names"][l] for l in shared_locs_bal],
        "models": {},
    }
    gate_all = meta["saliency_gate"].float()

    # Evaluate baselines once if not already present
    base_sources: List[Tuple[str, str, Optional[Path]]] = [
        ("raw_125hz", "Raw 1.25Hz", None),
        ("lam_base", "LAM_Base", d63_pkg.D63_CACHE_DIR / "model_lam_base.pt"),
        ("d3_cell_reuse", "D3-CellReuse (16f, 1x32)", d63_pkg.D63_CACHE_DIR / "model_d3_cell_reuse.pt"),
    ]
    for mk, label, path in base_sources:
        if mk in results["models"]:
            continue
        if mk == "raw_125hz":
            raw_m = meta["raw_dino_mean"].float()
            views = {"full": raw_m.reshape(len(raw_m), -1)}
        else:
            mc = torch.load(path, map_location="cpu", weights_only=False)
            z_op = mc["z_op"].float()
            z_ctx = mc["z_ctx"].float()
            z_op_g = z_op * gate_all.unsqueeze(-1)
            views = {
                "z_op_gated": z_op_g.reshape(len(z_op_g), -1),
                "z_ctx": z_ctx.reshape(len(z_ctx), -1),
                "full_gated": torch.cat([z_ctx, z_op_g], dim=-1).reshape(len(z_ctx), -1),
            }
            del mc
        m_res: Dict[str, Any] = {"label": label, "subsets": {}}
        for sname, idx_arr in subsets.items():
            sub_d: Dict[str, Any] = {}
            for vname, X_all in views.items():
                X_sub = X_all[idx_arr].to(device)
                sub_d[vname] = {
                    "linear_cv": _dual_ridge_binary_cv_scores(
                        X_sub, bib_all[idx_arr].astype(bool), ch["gid"][idx_arr], gl_all[idx_arr], seed=seed
                    ),
                    "cos_sep": _same_loc_cosine_separability(
                        X_sub, bib_all[idx_arr].astype(bool), gl_all[idx_arr], ch["task_id"][idx_arr]
                    ),
                }
                del X_sub
            m_res["subsets"][sname] = sub_d
        results["models"][mk] = m_res
        torch.cuda.empty_cache()

    for arm in arms:
        mc = d7b_caches[arm]
        z_op_g = mc["z_op"].float()  # already active-cell gated in chunk_cache_32x768.pt!
        z_ctx = mc["z_ctx"].float()
        views = {
            "z_op_gated": z_op_g.reshape(len(z_op_g), -1),
            "z_ctx": z_ctx.reshape(len(z_ctx), -1),
            "full_gated": torch.cat([z_ctx, z_op_g], dim=-1).reshape(len(z_ctx), -1),
        }
        m_res = {"label": VARIANT_SPECS[arm]["label"], "subsets": {}}
        for sname, idx_arr in subsets.items():
            sub_d = {}
            for vname, X_all in views.items():
                X_sub = X_all[idx_arr].to(device)
                sub_d[vname] = {
                    "linear_cv": _dual_ridge_binary_cv_scores(
                        X_sub, bib_all[idx_arr].astype(bool), ch["gid"][idx_arr], gl_all[idx_arr], seed=seed
                    ),
                    "cos_sep": _same_loc_cosine_separability(
                        X_sub, bib_all[idx_arr].astype(bool), gl_all[idx_arr], ch["task_id"][idx_arr]
                    ),
                }
                del X_sub
            m_res["subsets"][sname] = sub_d
        results["models"][arm] = m_res
        torch.cuda.empty_cache()
        s10 = m_res["subsets"]["release_all_10_shared_locs"]
        s3 = m_res["subsets"]["release_3_balanced_locs"]
        print(
            f"[D7.B Container:{arm:14s}] 10-Loc (z_op/full) AUROC={s10['z_op_gated']['linear_cv']['auroc_pooled']:.4f}/"
            f"{s10['full_gated']['linear_cv']['auroc_pooled']:.4f} cosM={s10['z_op_gated']['cos_sep']['cos_margin']:+.4f} | "
            f"3-BalLoc AUROC={s3['z_op_gated']['linear_cv']['auroc_pooled']:.4f}/"
            f"{s3['full_gated']['linear_cv']['auroc_pooled']:.4f}",
            flush=True,
        )

    atomic_write_json(results, cont_path)
    print(f"[D7.B D6.3+Container DONE] ({time.monotonic()-t0:.1f}s)", flush=True)
    return d63_path, cont_path


# ---------------------------------------------------------------------------
# Stage 5: Exact D6.1 Part 1 Fine-Grained Execution Attribute Decodability
# ---------------------------------------------------------------------------

def _extract_d7b_d61_features(
    refs: List[Tuple[int, int]],
    sl: str,
    lat: torch.Tensor,
    spans: Dict[int, Tuple[int, int]],
    p4x4_idx: P4x4ShardIndex,
    L: int,
    G: int,
) -> np.ndarray:
    N = len(refs)
    D = (NUM_SPATIAL_TOKENS * DINO_DIM) if sl == "full" else (NUM_SPATIAL_TOKENS * OP_DIM)
    X = np.empty((N, D), dtype=np.float32)
    for i, (gid, m) in enumerate(refs):
        ln = int(p4x4_idx.records_by_gid[gid]["length"])
        c_off, _ = spans[gid]
        b_idx = map_chunk_m_to_exported_block(int(m), ln, L, G)
        tok = lat[c_off + b_idx].float()  # (32, 768)
        if sl == "z_ctx":
            X[i] = tok[:, :CTX_DIM].reshape(-1).numpy()
        elif sl == "z_op":
            X[i] = tok[:, CTX_DIM:].reshape(-1).numpy()
        else:
            X[i] = tok.reshape(-1).numpy()
    return X


def run_d61_stage(arms: List[str], seed: int, device: torch.device) -> Path:
    D7B_D61_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    gt_path = D61_GT_DIR / "combo_fine_gt.pkl"
    assert gt_path.is_file(), f"Missing D6.1 GT: {gt_path}"
    with open(gt_path, "rb") as f:
        episodes: Dict[int, Dict[str, Any]] = pickle.load(f)

    win_refs, win_Y_list, win_gids, win_tasks, win_splits, win_bib, win_offsets = [], [], [], [], [], [], []
    chunk_target_names = [k for k, _ in d61_p1.CHUNK_TARGETS]
    for gid in sorted(episodes.keys()):
        ep = episodes[gid]
        for ch in ep["chunks"]:
            if -2 <= int(ch["rel_chunk_offset"]) <= 1:
                win_refs.append((gid, int(ch["m"])))
                win_Y_list.append([float(ch[k]) for k in chunk_target_names])
                win_gids.append(gid)
                win_tasks.append(ep["task"])
                win_splits.append(ep["split"])
                win_bib.append(bool(ep["is_bib"]))
                win_offsets.append(int(ch["rel_chunk_offset"]))

    win_splits_np = np.asarray(win_splits)
    is_test_w = win_splits_np == "test"
    is_tv_w = ~is_test_w
    test_gids = sorted({g for g, ep in episodes.items() if ep["split"] == "test"})
    gid_to_fold = d61_p1._make_task_stratified_ep_folds(test_gids, episodes, n_folds=5, seed=seed)
    test_folds_w = np.array([gid_to_fold[int(g)] for g in np.asarray(win_gids)[is_test_w]], dtype=np.int64)

    win_meta = {
        "Y": np.asarray(win_Y_list, dtype=np.float32),
        "gids": np.asarray(win_gids, dtype=np.int64),
        "tasks": np.asarray(win_tasks),
        "is_bib": np.asarray(win_bib, dtype=bool),
        "is_trainval": is_tv_w,
        "is_test": is_test_w,
        "test_folds": test_folds_w,
        "offsets": np.asarray(win_offsets, dtype=np.int64),
        "target_names": chunk_target_names,
    }

    ep_target_names = [k for k, _ in d61_p1.EP_RELEASE_TARGETS]
    rel_refs, rel_Y_list, rel_gids, rel_tasks, rel_bib, rel_folds = [], [], [], [], [], []
    for gid in test_gids:
        ep = episodes[gid]
        rel_refs.append((gid, int(ep["m_release"])))
        rel_Y_list.append([float(ep[k]) for k in ep_target_names])
        rel_gids.append(gid)
        rel_tasks.append(ep["task"])
        rel_bib.append(bool(ep["is_bib"]))
        rel_folds.append(gid_to_fold[gid])

    rel_meta = {
        "Y": np.asarray(rel_Y_list, dtype=np.float32),
        "gids": np.asarray(rel_gids, dtype=np.int64),
        "tasks": np.asarray(rel_tasks),
        "is_bib": np.asarray(rel_bib, dtype=bool),
        "folds": np.asarray(rel_folds, dtype=np.int64),
        "target_names": ep_target_names,
    }

    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    out_path = D7B_D61_DIR / f"d7b_d61_probe_summary_seed{seed}.json"
    all_results: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}

    hist_d61 = D61_DIAG1_DIR / "encoder_probe_summary.json"
    if hist_d61.is_file():
        hd = json.loads(hist_d61.read_text())
        for bmk in ("raw_125hz", "raw_5hz", "lam_base", "d3_cell_reuse"):
            if bmk in hd.get("models", {}):
                all_results["models"][bmk] = hd["models"][bmk]

    for arm in arms:
        spec = VARIANT_SPECS[arm]
        L = int(spec["window_frames_s4"])
        G = int(spec["num_groups"])
        t_m = time.monotonic()
        pl = torch.load(variant_pretrain_dir(arm, seed) / "chunk_cache_32x768.pt", map_location="cpu", weights_only=False)
        lat, spans = pl["chunk_latents"], pl["ep_chunk_spans"]

        all_results["models"][arm] = {"label": spec["label"], "slices": {}}
        for sl in ("z_op", "z_ctx", "full"):
            X_win = _extract_d7b_d61_features(win_refs, sl, lat, spans, p4x4_idx, L, G)
            X_rel = _extract_d7b_d61_features(rel_refs, sl, lat, spans, p4x4_idx, L, G)
            r = d61_p1.run_all_regimes_for_view(
                X_win=X_win, win_meta=win_meta, X_rel=X_rel, rel_meta=rel_meta, device=device, seed=seed
            )
            all_results["models"][arm]["slices"][sl] = r
            ut_r = r["unseen_task"]["ridge"]["all"]["macro_r2"]
            ut_bib = r["unseen_task"]["ridge"]["bib"]["macro_r2"]
            ut_m = r["unseen_task"]["mlp"]["all"]["macro_r2"]
            wt_r = r["within_task_resid"]["ridge"]["all"]["macro_r2"]
            rm_r = r["release_moment_resid"]["ridge"]["all"]["macro_r2"]
            print(
                f"  [D6.1 {arm:14s} | {sl:4s}] UnseenTask R2(R/M)={ut_r:.3f}/{ut_m:.3f} (BiB {ut_bib:.3f}) | "
                f"WithinTask={wt_r:.3f} | RelMomentResid={rm_r:.3f}",
                flush=True,
            )
        del pl, lat
        atomic_write_json(all_results, out_path)
        print(f"[D7.B D6.1] Finished {arm} in {time.monotonic()-t_m:.1f}s", flush=True)

    print(f"[D7.B D6.1 DONE] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D7.B Comprehensive Diagnostics Suite")
    p.add_argument("--arms", nargs="+", default=list(ALL_VARIANTS), choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument(
        "--stages",
        nargs="+",
        default=["offline", "intra_group", "native_reuse", "d63_container", "d61"],
        choices=("offline", "intra_group", "native_reuse", "d63_container", "d61"),
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if "offline" in args.stages:
        run_offline_stage(args.arms, args.seed, device)
    if "intra_group" in args.stages:
        run_intra_group_stage(args.arms, args.seed, device)
    if "native_reuse" in args.stages:
        run_native_reuse_stage(args.arms, args.seed, device)
    if "d63_container" in args.stages:
        run_d63_container_stage(args.arms, args.seed, device)
    if "d61" in args.stages:
        run_d61_stage(args.arms, args.seed, device)


if __name__ == "__main__":
    main()
