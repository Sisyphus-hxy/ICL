#!/usr/bin/env python3
"""D12.2 Phase 2 & 3 — Unified Diagnostics Suite + Foreground Active-vs-Inactive Cell Probe.

Evaluates `noreuse_ungated` & `noreuse_gated` on exact D12.1 diagnostics (reusing identical splits
and protocols so numbers are directly comparable to D12.1's LAM-Off/On and D3-Off/On):
  1. `repr_stats`  : Pre-gate vs post-gate eRank, per-cell eRank, std, anisotropy, norms,
                     within-model z_ctx/z_op CKA, bidirectional Ridge, and cross-arm CKA vs LAM/D3.
  2. `d61`         : Exact D6.1 physical execution probes on Combination (both ungated & gated).
  3. `d63`         : Exact D6.3 routing & stage-switching on Combination (both ungated & gated).
  4. `phase0e`     : Exact Phase 0E-KV dual-stream zeroing & redundancy ratio (gated, both bms).
  5. `phase0f`     : Exact Phase 0F conditional reading, GoalCellLift, demo dep (gated, both bms).
  6. `cell_region` : Compares physical info decodability (D6.1 Ridge probe on `unseen_task`,
                     `cross_layout`, `within_task_resid`) across spatial regions defined by
                     frozen D3 E0 Top-8 saliency:
                       - `top8_active`   (8 active cells)
                       - `bot24_inactive`(24 inactive cells)
                       - `bot8_lowest`   (8 lowest-saliency cells)
                       - `rand8_all`     (mean of 5 random draws of 8 cells from 0..31)
                       - `rand8_inactive`(mean of 5 random draws of 8 cells from bottom-24)
                       - `all32`         (all 32 cells)
                     Evaluated for BOTH `mean_pool` (exact D=384 dim across all regions) AND
                     `spatial_masked` (exact 32*D grid preserving 2D coordinates, non-selected zeroed)
                     on ALL 3 encoders (`LAM_Base`, `D12.2-NoReuse`, `D3-CellReuse`), ungated & gated!
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d0_2_slim4x4.train import _action_metrics
from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CTX_DIM,
    DINOV2_P4X4_CACHE_DIR,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
)
from exp_d.d2.downstream_bank import D2FrozenChunkS5Bank
from exp_d.d2.policy import load_d2_policy_from_ckpt
from exp_d.d2.pretrain import _compute_token_geom
from exp_d.d6_1 import D61_GT_DIR
import exp_d.d6_1.diag1_encoder_probe as d61_p1
import exp_d.d6_3 as d63_pkg
import exp_d.d6_3.part1_cross_task_reuse as d63_p1
import exp_d.d6_3.part2_stage_switching as d63_p2
import exp_d.d6_3.routing_engine as d63_re
from exp_d.d7.eval_d63_diag import _audit_xloc_vs_sameloc_routing
from exp_d.d10_1 import phase0e_policy_interv as p0e_mod
from exp_d.d10_1 import phase0f_cond_addressing as p0f_mod
from exp_d.d10_1.phase0e_policy_interv import forward_policy_kv_split
from exp_d.d12.phase0_audit import heldout_ridge_bidirectional, linear_cka
from exp_d.d12_2 import D12_1_DIAG_DIR

try:
    from exp_d.d12_1.run_diagnostics import _cell_level_geom
except ModuleNotFoundError:
    def _cell_level_geom(x_nkc: torch.Tensor) -> Dict[str, float]:
        """Per-cell eRank & std summary across the 32 spatial tokens."""
        eranks, stds = [], []
        for k in range(x_nkc.shape[1]):
            g = _compute_token_geom(x_nkc[:, k : k + 1, :])
            eranks.append(float(g["erank_tok"]))
            stds.append(float(g["std_mean"]))
        return {
            "cell_erank_mean": round(float(np.mean(eranks)), 2),
            "cell_erank_min": round(float(np.min(eranks)), 2),
            "cell_erank_max": round(float(np.max(eranks)), 2),
            "cell_std_mean": round(float(np.mean(stds)), 4),
            "cell_std_min": round(float(np.min(stds)), 4),
            "cell_std_max": round(float(np.max(stds)), 4),
        }

from exp_d.d12_2 import (
    ALL_REPR_ARMS,
    ARM_SPECS,
    BENCHMARKS,
    D12_2_DIAG_DIR,
    D12_2_PHASE0_DIR,
    SEED,
    ensure_dirs,
)


def _load_d61_window_meta():
    with open(D61_GT_DIR / "combo_fine_gt.pkl", "rb") as f:
        episodes = pickle.load(f)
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
    test_gids = sorted({g for g, ep in episodes.items() if ep["split"] == "test"})
    gid_to_fold = d61_p1._make_task_stratified_ep_folds(test_gids, episodes, n_folds=5, seed=SEED)
    test_folds_w = np.array([gid_to_fold[int(g)] for g in np.asarray(win_gids)[is_test_w]], dtype=np.int64)
    win_meta = {
        "Y": np.asarray(win_Y_list, dtype=np.float32),
        "gids": np.asarray(win_gids, dtype=np.int64),
        "tasks": np.asarray(win_tasks),
        "is_bib": np.asarray(win_bib, dtype=bool),
        "is_trainval": ~is_test_w,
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
    return win_refs, win_meta, rel_refs, rel_meta


def run_repr_stats(device: torch.device) -> Path:
    out_dir = D12_2_DIAG_DIR / "repr_stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "repr_stats_6arm.json"
    t0 = time.monotonic()

    # Load all 6 arms (fast: ~250 val eps each) so cross-arm CKA is computed identically
    out: Dict[str, Any] = {"strict_val_only": True, "benchmarks": {}}
    for bm in BENCHMARKS:
        bm_meta = load_benchmark_metadata_and_actions(bm)
        ep_id_base = int(bm_meta["ep_id_base"])
        val_eps = sorted(list(bm_meta["val_local_eps"]))
        rng = np.random.default_rng(12050 if bm == "combination" else 12051)
        sel_eps = sorted(rng.choice(val_eps, size=min(250, len(val_eps)), replace=False).tolist())
        sel_cells = np.array([5, 10, 21, 26], dtype=np.int64)

        pooled_ctx: Dict[str, np.ndarray] = {}
        pooled_op: Dict[str, np.ndarray] = {}
        pooled_full: Dict[str, np.ndarray] = {}
        ep_ids_chunk = None
        arm_stats: Dict[str, Any] = {}

        for ak in ALL_REPR_ARMS:
            pl = torch.load(ARM_SPECS[ak]["chunk_cache"], map_location="cpu", weights_only=False)
            lat = pl["chunk_latents"]
            spans = pl["ep_chunk_spans"]
            chunks, eids = [], []
            for ep in sel_eps:
                gid = ep_id_base + ep
                off, ln = spans[gid]
                chunks.append(lat[off : off + ln].float())
                eids.append(np.full(ln, ep, dtype=np.int64))
            arr_t = torch.cat(chunks, dim=0)
            arr_np = arr_t.numpy()
            if ep_ids_chunk is None:
                ep_ids_chunk = np.concatenate(eids, axis=0)
            ep_ids_cell = np.repeat(ep_ids_chunk, len(sel_cells))

            zctx_t = arr_t[:, :, :CTX_DIM]
            zop_t = arr_t[:, :, CTX_DIM:]
            g_ctx = _compute_token_geom(zctx_t)
            g_op = _compute_token_geom(zop_t)
            cg_ctx = _cell_level_geom(zctx_t)
            cg_op = _cell_level_geom(zop_t)

            p_ctx = arr_np[:, :, :CTX_DIM].mean(axis=1)
            p_op = arr_np[:, :, CTX_DIM:].mean(axis=1)
            p_full = arr_np.mean(axis=1)
            c_ctx = arr_np[:, sel_cells, :CTX_DIM].reshape(-1, CTX_DIM)
            c_op = arr_np[:, sel_cells, CTX_DIM:].reshape(-1, OP_DIM)

            pooled_ctx[ak] = p_ctx
            pooled_op[ak] = p_op
            pooled_full[ak] = p_full

            rng_c = np.random.default_rng(12101)
            flat_ctx = arr_np[:, :, :CTX_DIM].reshape(-1, CTX_DIM)
            flat_op = arr_np[:, :, CTX_DIM:].reshape(-1, OP_DIM)
            idx_c = rng_c.choice(len(flat_ctx), size=min(8000, len(flat_ctx)), replace=False)

            arm_stats[ak] = {
                "short": ARM_SPECS[ak]["short"],
                "label": ARM_SPECS[ak]["label"],
                "z_ctx_geom": g_ctx,
                "z_op_geom": g_op,
                "z_ctx_per_cell": cg_ctx,
                "z_op_per_cell": cg_op,
                "z_ctx_norm_mean": round(float(zctx_t.norm(dim=-1).mean().item()), 4),
                "z_op_norm_mean": round(float(zop_t.norm(dim=-1).mean().item()), 4),
                "pooled_op_over_ctx_norm": round(
                    float(np.mean(np.linalg.norm(p_op, axis=-1)) / max(np.mean(np.linalg.norm(p_ctx, axis=-1)), 1e-8)), 4
                ),
                "pooled_cka_zctx_zop": round(linear_cka(p_ctx, p_op), 4),
                "cell_center4_cka_zctx_zop": round(linear_cka(c_ctx, c_op), 4),
                "cell_all32_sub8k_cka_zctx_zop": round(linear_cka(flat_ctx[idx_c], flat_op[idx_c]), 4),
                "pooled_ctx_to_op": heldout_ridge_bidirectional(p_ctx, p_op, ep_ids_chunk, seed=42),
                "pooled_op_to_ctx": heldout_ridge_bidirectional(p_op, p_ctx, ep_ids_chunk, seed=42),
                "cell_center4_ctx_to_op": heldout_ridge_bidirectional(c_ctx, c_op, ep_ids_cell, seed=42),
                "cell_center4_op_to_ctx": heldout_ridge_bidirectional(c_op, c_ctx, ep_ids_cell, seed=42),
            }
            w = arm_stats[ak]
            print(
                f"  [Repr:{bm:11s}|{ak:15s}] op_eRank={g_op['erank_tok']:.1f}(cell {cg_op['cell_erank_mean']:.1f}) "
                f"op_std={g_op['std_mean']:.3f} | CKA pool={w['pooled_cka_zctx_zop']:.4f} "
                f"c4={w['cell_center4_cka_zctx_zop']:.4f} all32={w['cell_all32_sub8k_cka_zctx_zop']:.4f}",
                flush=True,
            )
            del pl, lat, arr_t, arr_np, zctx_t, zop_t

        cross_cka = {}
        for i, m1 in enumerate(ALL_REPR_ARMS):
            for m2 in ALL_REPR_ARMS[i + 1 :]:
                cross_cka[f"{m1}__vs__{m2}"] = {
                    "z_ctx_cka": round(linear_cka(pooled_ctx[m1], pooled_ctx[m2]), 4),
                    "z_op_cka": round(linear_cka(pooled_op[m1], pooled_op[m2]), 4),
                    "full_cka": round(linear_cka(pooled_full[m1], pooled_full[m2]), 4),
                }
        out["benchmarks"][bm] = {
            "n_val_episodes": len(sel_eps),
            "n_chunks": int(len(ep_ids_chunk)),
            "arms": arm_stats,
            "cross_arm_cka": cross_cka,
        }

    out["elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(out, out_path)
    return out_path


def run_d61(device: torch.device) -> Path:
    out_dir = D12_2_DIAG_DIR / "d61"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "d12_2_d61_probe_summary.json"
    t0 = time.monotonic()

    d12_1_p = D12_1_DIAG_DIR / "d61" / "d12_1_d61_probe_summary.json"
    models: Dict[str, Any] = {}
    if d12_1_p.is_file():
        d12_1_d = json.loads(d12_1_p.read_text())["models"]
        for ak in ALL_REPR_ARMS:
            dk = ARM_SPECS[ak]["d12_1_key"]
            if dk is not None and dk in d12_1_d:
                models[ak] = d12_1_d[dk]

    win_refs, win_meta, rel_refs, rel_meta = _load_d61_window_meta()
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")

    for ak in ("noreuse_ungated", "noreuse_gated"):
        pl = torch.load(ARM_SPECS[ak]["chunk_cache"], map_location="cpu", weights_only=False)
        cc_cache = (pl["chunk_latents"], pl["ep_chunk_spans"])
        models[ak] = {"label": ARM_SPECS[ak]["label"], "slices": {}}
        for sl in ("z_op", "z_ctx", "full"):
            X_win = d61_p1._extract_feature_matrix(ak, sl, win_refs, p4x4_idx=p4x4_idx, s4_raw_cache={}, cc_cache=cc_cache)
            X_rel = d61_p1._extract_feature_matrix(ak, sl, rel_refs, p4x4_idx=p4x4_idx, s4_raw_cache={}, cc_cache=cc_cache)
            r = d61_p1.run_all_regimes_for_view(
                X_win=X_win, win_meta=win_meta, X_rel=X_rel, rel_meta=rel_meta, device=device, seed=SEED
            )
            models[ak]["slices"][sl] = r
        del pl, cc_cache
        print(f"  [D6.1] Completed {ak}", flush=True)

    atomic_write_json({"models": models, "elapsed_sec": round(time.monotonic() - t0, 1)}, out_path)
    return out_path


def run_cell_region_probe(device: torch.device) -> Path:
    """Compare physical decodability of Top-8 active vs Bot-24 inactive vs Bot-8 vs Random-8 cells."""
    out_dir = D12_2_DIAG_DIR / "cell_region"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "d12_2_cell_region_probe.json"
    t0 = time.monotonic()

    gate_bank = torch.load(D12_2_PHASE0_DIR / "d3_e0_gates_all.pt", map_location="cpu", weights_only=False)
    gates_all = gate_bank["gates"]     # (62583, 32) fp16
    is_top_all = gate_bank["is_top"]   # (62583, 32) bool
    g_spans = gate_bank["ep_chunk_spans"]

    win_refs, win_meta, _, _ = _load_d61_window_meta()
    N = len(win_refs)
    Y_np = win_meta["Y"]
    ep_gids = win_meta["gids"]
    tasks_np = win_meta["tasks"]
    is_bib = win_meta["is_bib"]
    is_tv = win_meta["is_trainval"]
    is_te = win_meta["is_test"]
    test_folds = win_meta["test_folds"]
    target_names = win_meta["target_names"]

    # Build deterministic masks (N, 32) using exact frozen D3 E0 saliency per chunk
    m_top8 = np.zeros((N, NUM_SPATIAL_TOKENS), dtype=bool)
    m_bot24 = np.zeros((N, NUM_SPATIAL_TOKENS), dtype=bool)
    m_bot8 = np.zeros((N, NUM_SPATIAL_TOKENS), dtype=bool)
    m_all32 = np.ones((N, NUM_SPATIAL_TOKENS), dtype=bool)
    n_rand = 5
    m_rand8_all = [np.zeros((N, NUM_SPATIAL_TOKENS), dtype=bool) for _ in range(n_rand)]
    m_rand8_inact = [np.zeros((N, NUM_SPATIAL_TOKENS), dtype=bool) for _ in range(n_rand)]
    rngs_all = [np.random.default_rng(122100 + s) for s in range(n_rand)]
    rngs_in = [np.random.default_rng(122200 + s) for s in range(n_rand)]

    for i, (gid, m) in enumerate(win_refs):
        off, ln = g_spans[gid]
        gi = off + m
        it = is_top_all[gi].numpy()
        g_v = gates_all[gi].float().numpy()
        m_top8[i] = it
        m_bot24[i] = ~it
        bot8_idx = np.argsort(g_v)[:8]
        m_bot8[i, bot8_idx] = True
        inact_idx = np.where(~it)[0]
        for s in range(n_rand):
            m_rand8_all[s][i, rngs_all[s].choice(NUM_SPATIAL_TOKENS, size=8, replace=False)] = True
            m_rand8_inact[s][i, rngs_in[s].choice(inact_idx, size=8, replace=False)] = True

    def _eval_ridge_regimes(X_np: np.ndarray) -> Dict[str, float]:
        X_t = torch.from_numpy(X_np).to(device=device, dtype=torch.float32)
        Y_t = torch.from_numpy(Y_np).to(device=device, dtype=torch.float32)

        # 1. unseen_task
        pred_ut, _ = d61_p1._dual_ridge_cv_predict(X_t[is_tv], Y_t[is_tv], X_t[is_te], ep_gids[is_tv])
        r_ut = d61_p1._metrics_from_preds(Y_np[is_te], pred_ut, is_bib[is_te], target_names)

        # 2. cross_layout & 3. within_task_resid (5-fold ep-disjoint on Unseen-10)
        X_te = X_t[is_te]
        Y_te_np = Y_np[is_te]
        ep_te = ep_gids[is_te]
        tasks_te = tasks_np[is_te]
        bib_te = is_bib[is_te]
        pred_cl = np.zeros_like(Y_te_np)
        pred_wr = np.zeros_like(Y_te_np)
        true_wr = np.zeros_like(Y_te_np)
        for f in range(5):
            fm_va = test_folds == f
            fm_tr = ~fm_va
            p_cl, _ = d61_p1._dual_ridge_cv_predict(
                X_te[fm_tr], torch.from_numpy(Y_te_np[fm_tr]).to(device), X_te[fm_va], ep_te[fm_tr]
            )
            pred_cl[fm_va] = p_cl

            t_means = {}
            for tk in np.unique(tasks_te[fm_tr]):
                t_means[tk] = Y_te_np[fm_tr][tasks_te[fm_tr] == tk].mean(axis=0)
            g_mean = Y_te_np[fm_tr].mean(axis=0)
            ytr_r = np.stack([Y_te_np[fm_tr][j] - t_means.get(tasks_te[fm_tr][j], g_mean) for j in range(fm_tr.sum())])
            yva_r = np.stack([Y_te_np[fm_va][j] - t_means.get(tasks_te[fm_va][j], g_mean) for j in range(fm_va.sum())])
            true_wr[fm_va] = yva_r
            p_wr, _ = d61_p1._dual_ridge_cv_predict(
                X_te[fm_tr], torch.from_numpy(ytr_r.astype(np.float32)).to(device), X_te[fm_va], ep_te[fm_tr]
            )
            pred_wr[fm_va] = p_wr

        r_cl = d61_p1._metrics_from_preds(Y_te_np, pred_cl, bib_te, target_names)
        r_wr = d61_p1._metrics_from_preds(true_wr, pred_wr, bib_te, target_names)
        return {
            "unseen_task_all8": r_ut["all"]["macro_r2"],
            "unseen_task_bib": r_ut["bib"]["macro_r2"],
            "unseen_task_nonbib": r_ut["non_bib"]["macro_r2"],
            "cross_layout_all8": r_cl["all"]["macro_r2"],
            "within_task_resid_all8": r_wr["all"]["macro_r2"],
        }

    def _mask_pool(cells_np: np.ndarray, mask: np.ndarray) -> np.ndarray:
        mf = mask.astype(np.float32)[:, :, None]
        return (cells_np * mf).sum(axis=1) / np.maximum(mf.sum(axis=1), 1.0)

    def _mask_spatial(cells_np: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return (cells_np * mask.astype(np.float32)[:, :, None]).reshape(N, -1)

    results: Dict[str, Any] = {
        "n_window_chunks": N,
        "n_rand_seeds": n_rand,
        "mask_source": "frozen D3 E0 Top-8 (sha256=7da3f4dfc0de06bb)",
        "models": {},
    }

    # Evaluate all 6 views on z_op (and also ungated full)
    for ak in ALL_REPR_ARMS:
        pl = torch.load(ARM_SPECS[ak]["chunk_cache"], map_location="cpu", weights_only=False)
        lat = pl["chunk_latents"]
        spans = pl["ep_chunk_spans"]
        cells_zop = np.empty((N, NUM_SPATIAL_TOKENS, OP_DIM), dtype=np.float32)
        for i, (gid, m) in enumerate(win_refs):
            off, ln = spans[gid]
            cells_zop[i] = lat[off + m, :, CTX_DIM:].float().numpy()
        del pl, lat

        m_res: Dict[str, Any] = {"label": ARM_SPECS[ak]["label"], "short": ARM_SPECS[ak]["short"]}
        for mode_name, fn in (("mean_pool", _mask_pool), ("spatial_masked", _mask_spatial)):
            d_mode: Dict[str, Any] = {}
            for rname, mask in (
                ("top8_active", m_top8),
                ("bot24_inactive", m_bot24),
                ("bot8_lowest", m_bot8),
                ("all32", m_all32),
            ):
                d_mode[rname] = _eval_ridge_regimes(fn(cells_zop, mask))

            ra_list = [_eval_ridge_regimes(fn(cells_zop, m_rand8_all[s])) for s in range(n_rand)]
            ri_list = [_eval_ridge_regimes(fn(cells_zop, m_rand8_inact[s])) for s in range(n_rand)]
            keys = list(ra_list[0].keys())
            d_mode["rand8_all_mean"] = {k: round(float(np.mean([x[k] for x in ra_list])), 4) for k in keys}
            d_mode["rand8_all_std"] = {k: round(float(np.std([x[k] for x in ra_list])), 4) for k in keys}
            d_mode["rand8_inactive_mean"] = {k: round(float(np.mean([x[k] for x in ri_list])), 4) for k in keys}
            d_mode["rand8_inactive_std"] = {k: round(float(np.std([x[k] for x in ri_list])), 4) for k in keys}
            d_mode["gap_top8_minus_rand8_all"] = {
                k: round(d_mode["top8_active"][k] - d_mode["rand8_all_mean"][k], 4) for k in keys
            }
            d_mode["gap_top8_minus_rand8_inact"] = {
                k: round(d_mode["top8_active"][k] - d_mode["rand8_inactive_mean"][k], 4) for k in keys
            }
            d_mode["gap_top8_minus_bot24"] = {
                k: round(d_mode["top8_active"][k] - d_mode["bot24_inactive"][k], 4) for k in keys
            }
            m_res[mode_name] = d_mode

        results["models"][ak] = m_res
        mp = m_res["mean_pool"]
        sm = m_res["spatial_masked"]
        print(
            f"  [CellReg|{ak:15s}] mean_pool UT: top8={mp['top8_active']['unseen_task_all8']:.4f} "
            f"rand8_in={mp['rand8_inactive_mean']['unseen_task_all8']:.4f} bot24={mp['bot24_inactive']['unseen_task_all8']:.4f} "
            f"gap={mp['gap_top8_minus_rand8_inact']['unseen_task_all8']:+.4f} | "
            f"sp_mask UT: top8={sm['top8_active']['unseen_task_all8']:.4f} "
            f"rand8_in={sm['rand8_inactive_mean']['unseen_task_all8']:.4f} bot8={sm['bot8_lowest']['unseen_task_all8']:.4f}",
            flush=True,
        )

    results["elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(results, out_path)
    return out_path


@torch.inference_mode()
def _extract_d63_cache(arm_key: str, gt_all: Dict[int, Dict[str, Any]], gids: List[int]) -> Dict[str, Any]:
    pl = torch.load(ARM_SPECS[arm_key]["chunk_cache"], map_location="cpu", weights_only=False)
    lat = pl["chunk_latents"]
    spans = pl["ep_chunk_spans"]
    z_op_chunks, z_ctx_chunks = [], []
    for gid in gids:
        m = len(gt_all[gid]["chunks"])
        off, ln = spans[gid]
        assert ln >= m, f"Short span for gid={gid}: {ln} < {m}"
        arr = lat[off : off + m]
        z_ctx_chunks.append(arr[:, :, :CTX_DIM].half().contiguous())
        z_op_chunks.append(arr[:, :, CTX_DIM:].half().contiguous())
    del pl, lat
    return {
        "model_key": arm_key,
        "label": ARM_SPECS[arm_key]["label"],
        "z_op": torch.cat(z_op_chunks, dim=0),
        "z_ctx": torch.cat(z_ctx_chunks, dim=0),
    }


def run_d63(device: torch.device) -> Path:
    out_dir = D12_2_DIAG_DIR / "d63"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "d12_2_d63_summary.json"

    summary: Dict[str, Any] = {}
    d12_1_p = D12_1_DIAG_DIR / "d63" / "d12_1_d63_summary.json"
    if d12_1_p.is_file():
        d12_1_d = json.loads(d12_1_p.read_text())
        for ak in ALL_REPR_ARMS:
            dk = ARM_SPECS[ak]["d12_1_key"]
            if dk is not None and dk in d12_1_d:
                summary[ak] = d12_1_d[dk]

    meta = torch.load(d63_pkg.D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    bal_pools = torch.load(d63_pkg.D63_CACHE_DIR / "balanced_pools.pt", map_location="cpu", weights_only=False)
    with open(D61_GT_DIR / "combo_fine_gt.pkl", "rb") as f:
        gt_all = pickle.load(f)

    gids = [int(g) for g in meta["ep"]["gid"].tolist()]
    ch, ep = meta["ch"], meta["ep"]
    st, sp, bib = ch["macro_stage"], ch["split"], ch["is_bib"]
    N, E = len(st), len(ep["gid"])
    priors = d63_re.compute_exact_priors(meta)
    ch_slices = {
        "all_heldout": np.ones(N, dtype=bool), "test_unseen10": sp == 1, "val_only": sp == 0,
        "bib_all": bib, "non_bib_all": ~bib, "bib_test": bib & (sp == 1), "non_bib_test": (~bib) & (sp == 1),
    }
    ep_slices = {
        "all_heldout": np.ones(E, dtype=bool), "test_unseen10": ep["split"] == 1, "val_only": ep["split"] == 0,
        "bib_all": ep["is_bib"], "non_bib_all": ~ep["is_bib"],
        "bib_test": ep["is_bib"] & (ep["split"] == 1), "non_bib_test": (~ep["is_bib"]) & (ep["split"] == 1),
    }

    for ak in ("noreuse_ungated", "noreuse_gated"):
        ta = time.monotonic()
        d63_pkg.MODEL_SPECS[ak] = {
            "label": ARM_SPECS[ak]["label"], "kind": "d12_2", "has_encoder": True,
            "has_router": False, "has_pz_router": False, "encoder_ckpt": Path(ARM_SPECS[ak]["encoder_ckpt"]),
        }
        d63_re.MODEL_SPECS[ak] = d63_pkg.MODEL_SPECS[ak]
        mcache = _extract_d63_cache(ak, gt_all, gids)

        part1, part2 = {}, {}
        for ch_name in ("z_op_cos", "z_ctx_cos", "full_cos"):
            r = d63_re.run_channel_routing(ak, ch_name, meta, mcache, bal_pools, device=device)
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
            part1[ch_name] = ch_out

            p2_ch: Dict[str, Any] = {}
            for pool_name in ("nat_all", "nat_same", "bal3_all", "bal3_same"):
                pr_nat = priors["nat_all"] if pool_name == "nat_all" else priors["nat_same"]
                w_ss, w_ds, l_ss, l_ds, v_ch = d63_p2._reconstruct_full_arrays(r[pool_name], pool_name, N, pr_nat)
                ep_res = d63_p2._analyze_episode_switching(w_ss, w_ds, l_ss, l_ds, v_ch, meta)
                p2_ch[pool_name] = {sl_nm: d63_p2._summarize_switching_slice(ep_res, sl_m) for sl_nm, sl_m in ep_slices.items()}
            part2[ch_name] = p2_ch

        summary[ak] = {"label": ARM_SPECS[ak]["label"], "elapsed_sec": round(time.monotonic() - ta, 1), "part1": part1, "part2": part2}
        del mcache
        b3 = summary[ak]["part2"]["z_op_cos"]["bal3_all"]["test_unseen10"]
        print(f"  [D6.3] {ak:15s} z_op bal3_all test SwitchScore={b3.get('switch_score')} Flip%={b3.get('flip_pct')}", flush=True)

    atomic_write_json(summary, out_path)
    return out_path


def run_phase0e(device: torch.device, n_val: int = 1024) -> Path:
    out_dir = D12_2_DIAG_DIR / "phase0e_kv"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "d12_2_phase0e_kv.json"

    out_all: Dict[str, Any] = {"strict_val_only": True, "n_val": int(n_val)}
    d12_1_p = D12_1_DIAG_DIR / "phase0e_kv" / "d12_1_phase0e_kv.json"
    d12_1_d = json.loads(d12_1_p.read_text()) if d12_1_p.is_file() else {}

    for bm in BENCHMARKS:
        bm_out: Dict[str, Any] = {}
        if bm in d12_1_d:
            for ak in ("lam_ungated", "lam_gated", "d3_ungated", "d3_gated"):
                dk = ARM_SPECS[ak]["d12_1_key"]
                if dk in d12_1_d[bm]:
                    bm_out[ak] = d12_1_d[bm][dk]

        arms_to_eval = []
        for ak in ("lam_ungated", "lam_gated", "noreuse_gated", "d3_ungated", "d3_gated"):
            if ak in bm_out and ak != "noreuse_gated":
                continue
            cc_path = Path(ARM_SPECS[ak]["chunk_cache"])
            ckpt = Path(ARM_SPECS[ak]["policy"].get(bm, "/nonexistent"))
            if cc_path.is_file() and ckpt.is_file():
                arms_to_eval.append((ak, cc_path, ckpt))

        for ak, cc_path, ckpt in arms_to_eval:
            gen = torch.Generator(device="cpu").manual_seed(12345)
            all_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
            bank = D2FrozenChunkS5Bank(benchmark=bm, chunk_cache_path=cc_path, device=device, seed=SEED)
            policy, _ = load_d2_policy_from_ckpt(ckpt, device=device)
            policy.eval()

            n_use = min(n_val, bank.num_val_cross_samples())
            valid_idx = bank._val_eval_order[:n_use]
            cross_b = bank._gather_batch(bank.val_episodes[valid_idx], bank.val_ks[valid_idx], bank.val_cross_a[valid_idx])
            obs_all = cross_b["obs_4x4"]
            gt_all_np = cross_b["actions_10d"].float().cpu().numpy()
            demo_full = cross_b["precomputed_demo_768"]
            pad_full = cross_b["chunk_pad_mask"]

            z_no_op = demo_full.clone(); z_no_op[..., CTX_DIM:] = 0.0
            z_no_ctx = demo_full.clone(); z_no_ctx[..., :CTX_DIM] = 0.0
            z_no_both = torch.zeros_like(demo_full)
            modes = {
                "E0_orig": (demo_full, demo_full, False),
                "KV_zero_zop": (z_no_op, z_no_op, False),
                "KV_zero_zctx": (z_no_ctx, z_no_ctx, False),
                "KV_zero_both": (z_no_both, z_no_both, False),
                "K_only_zero_zop": (z_no_op, demo_full, False),
                "K_only_zero_zctx": (z_no_ctx, demo_full, False),
                "K_only_zero_both": (z_no_both, demo_full, False),
                "V_only_zero_zop": (demo_full, z_no_op, False),
                "V_only_zero_zctx": (demo_full, z_no_ctx, False),
                "V_only_zero_both": (demo_full, z_no_both, False),
                "NoDemo": (None, None, True),
            }
            m_res: Dict[str, Any] = {}
            for mname, (dk_all, dv_all, is_nd) in modes.items():
                preds, sinks = [], []
                for s in range(0, n_use, 128):
                    e = min(s + 128, n_use)
                    res = forward_policy_kv_split(
                        policy, obs_all[s:e],
                        None if is_nd else dk_all[s:e],
                        None if is_nd else dv_all[s:e],
                        None if is_nd else pad_full[s:e],
                        all_noise[s:e].to(device=device, dtype=torch.float32),
                        no_demo=is_nd,
                    )
                    preds.append(res["action_10d"].float().cpu().numpy())
                    sinks.append(res["sink_mass"].float().cpu())
                am = _action_metrics(np.concatenate(preds, axis=0), gt_all_np[:n_use])
                m_res[mname] = {
                    "mse10": round(float(am["action10_mse"]), 5),
                    "grip_acc_pct": round(float(am["grip_sign_acc"]) * 100.0, 2),
                    "sink_mass": round(float(torch.cat(sinks).mean().item()), 5),
                }
            e0 = m_res["E0_orig"]["mse10"]
            for mv in m_res.values():
                mv["delta_mse10_vs_E0"] = round(mv["mse10"] - e0, 5)
            def _red(k_op: str, k_ctx: str, k_both: str) -> Dict[str, float]:
                d_op = m_res[k_op]["delta_mse10_vs_E0"]
                d_ctx = m_res[k_ctx]["delta_mse10_vs_E0"]
                d_both = m_res[k_both]["delta_mse10_vs_E0"]
                s_sing = d_op + d_ctx
                return {
                    "delta_zop": round(d_op, 5), "delta_zctx": round(d_ctx, 5),
                    "sum_single": round(s_sing, 5), "delta_both": round(d_both, 5),
                    "redundancy_excess": round(d_both - s_sing, 5),
                    "redundancy_ratio": round(d_both / max(s_sing, 1e-6), 3),
                    "zop_over_zctx": round(d_op / max(abs(d_ctx), 1e-6), 3),
                }
            m_res["summary_KV"] = _red("KV_zero_zop", "KV_zero_zctx", "KV_zero_both")
            m_res["summary_K_only"] = _red("K_only_zero_zop", "K_only_zero_zctx", "K_only_zero_both")
            m_res["summary_V_only"] = _red("V_only_zero_zop", "V_only_zero_zctx", "V_only_zero_both")
            m_res["delta_nodemo"] = m_res["NoDemo"]["delta_mse10_vs_E0"]
            bm_out[ak] = m_res
            rk = m_res["summary_KV"]
            print(
                f"  [0E:{bm:11s}|{ak:14s}] E0={e0:.5f} Δop={rk['delta_zop']:+.5f} Δctx={rk['delta_zctx']:+.5f} "
                f"Δboth={rk['delta_both']:+.5f} ratio={rk['redundancy_ratio']:.3f} NoDemo={m_res['delta_nodemo']:+.5f}",
                flush=True,
            )
            del bank, policy, cross_b, obs_all, demo_full, pad_full
            torch.cuda.empty_cache()
        out_all[bm] = bm_out

    atomic_write_json(out_all, out_path)
    return out_path


def _ensure_d8_val_gt_pkl() -> Path:
    """Return existing D8 val GT pkl or build an isolated Goal-Chain val GT copy in D12.2 outputs/phase0/.

    Combination Phase 0F uses `D61_GT_DIR / combo_fine_gt.pkl` directly; only Goal Chain Phase 0F
    reads `D8_VAL_GT_PKL["benchmarks"]["chain"]["episodes"]`. Raw unnormalized 20Hz `ee_pos` (cols 0:3)
    and `gripper_states` (cols 9:11) in `exp/e5/outputs/cache/proprio_11d.npy` plus `actions_10d.npy`
    match the raw HDF5 arrays bit-for-bit across all 1,555 Goal Chain val episodes.
    """
    orig = Path(p0f_mod.D8_VAL_GT_PKL)
    if orig.is_file():
        return orig
    local_gt = D12_2_PHASE0_DIR / "phase0_val_gt.pkl"
    if local_gt.is_file():
        return local_gt

    import h5py
    from exp_d.d0 import CHAIN_CACHE_DIR
    from exp_d.d2 import DINOV2_S4_CACHE_DIR, TEMPORAL_STRIDE_S4
    from exp_d.d8.phase0_gt_audit import (
        extract_20hz_kinematic_gt,
        normalize_object_category,
        parse_xml_joints,
    )

    t0 = time.monotonic()
    bm_meta = load_benchmark_metadata_and_actions("chain")
    ep_base = int(bm_meta["ep_id_base"])
    idx = P4x4ShardIndex(
        p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
        s4_cache_dir=DINOV2_S4_CACHE_DIR,
        benchmark="chain",
    )
    man_all = json.loads((DINOV2_S4_CACHE_DIR / "episodes_manifest.json").read_text())["episodes"]
    man_by_gid = {int(m["ep_id"]): m for m in man_all}

    ao = np.load(CHAIN_CACHE_DIR / "action_offsets.npy")
    prop = np.load(CHAIN_CACHE_DIR / "proprio_11d.npy", mmap_mode="r")
    acts10 = np.load(CHAIN_CACHE_DIR / "actions_10d.npy", mmap_mode="r")

    val_gids = sorted(gid for gid, r in idx.records_by_gid.items() if r["split"] == "val")
    h5_cache: Dict[str, Any] = {}
    ep_gt: Dict[int, Dict[str, Any]] = {}
    try:
        for g in val_gids:
            ep_loc = int(g - ep_base)
            m_rec = man_by_gid[g]
            rec_p4 = idx.records_by_gid[g]
            s0, s1 = int(ao[ep_loc]), int(ao[ep_loc + 1])
            p_sl = np.asarray(prop[s0:s1], dtype=np.float32)
            a10 = np.asarray(acts10[s0:s1], dtype=np.float32)
            T = int(len(p_sl))
            s4_len = int(rec_p4["length"])
            assert s4_len == (T + TEMPORAL_STRIDE_S4 - 1) // TEMPORAL_STRIDE_S4

            ee_pos = p_sl[:, :3]
            g_states = p_sl[:, 9:11]
            acts7 = np.zeros((T, 7), dtype=np.float32)
            acts7[:, :3] = a10[:, :3]
            acts7[:, 6] = a10[:, 9]

            s4_obj_cat: List[str] = []
            h5_raw = str(m_rec["h5_path"])
            h5_local = (
                REPO_ROOT / "bpp" / "datasets" / "libero" / h5_raw.split("/bpp/datasets/libero/", 1)[1]
                if "/bpp/datasets/libero/" in h5_raw
                else Path(h5_raw)
            )
            if h5_local.is_file():
                key = str(h5_local)
                if key not in h5_cache:
                    h5_cache[key] = h5py.File(h5_local, "r")
                dg = h5_cache[key]["data"]
                demo = dg[m_rec["demo_key"]]
                states = demo["states"][:]
                xml_str = demo.attrs.get("model_file", dg.attrs.get("model_file", ""))
                if isinstance(xml_str, bytes):
                    xml_str = xml_str.decode("utf-8")
                free_js, art_js = parse_xml_joints(xml_str) if xml_str else ([], [])
                for k in range(s4_len):
                    st0 = min(4 * k, T - 1)
                    st1 = min(st0 + 12, T - 1)
                    stm = min(st0 + 6, T - 1)
                    best_d, best_c = 0.0, "none"
                    for jn, _, qoff in free_js:
                        if qoff + 3 <= states.shape[1]:
                            d = float(np.linalg.norm(states[st1, qoff : qoff + 3] - states[st0, qoff : qoff + 3]))
                            if d > best_d:
                                best_d, best_c = d, normalize_object_category(jn)
                    for jn, _, qoff in art_js:
                        if qoff < states.shape[1]:
                            d = abs(float(states[st1, qoff] - states[st0, qoff]))
                            if d > best_d:
                                best_d, best_c = d, normalize_object_category(jn)
                    if best_d < 0.005:
                        md = 1e9
                        for jn, _, qoff in free_js:
                            if qoff + 3 <= states.shape[1]:
                                de = float(np.linalg.norm(states[stm, qoff : qoff + 3] - ee_pos[stm]))
                                if de < md:
                                    md, best_c = de, normalize_object_category(jn)
                    s4_obj_cat.append(best_c)

            local_rec = bm_meta["episodes"][ep_loc]
            kin_gt = extract_20hz_kinematic_gt(acts7, ee_pos, g_states)
            kin_gt.update(
                {
                    "gid": int(g),
                    "local_ep": ep_loc,
                    "split": "val",
                    "split_group": str(m_rec["split_group"]),
                    "task": str(rec_p4["task"]),
                    "demo_key": str(m_rec["demo_key"]),
                    "s4_len": s4_len,
                    "layout": int(local_rec.get("layout", ep_loc % 50)),
                    "s4_obj_cat": s4_obj_cat,
                }
            )
            ep_gt[g] = kin_gt
    finally:
        for f in h5_cache.values():
            f.close()

    out = {
        "strict_val_only": True,
        "contains_test_episodes": False,
        "benchmarks": {"chain": {"episodes": ep_gt}},
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    tmp = local_gt.with_suffix(".tmp.pkl")
    with open(tmp, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(local_gt)
    print(f"[D12.2 Phase0GT] Built isolated chain val GT ({len(ep_gt)} eps) -> {local_gt} in {out['elapsed_sec']}s", flush=True)
    return local_gt


def run_phase0f(device: torch.device, n_val: int = 1024) -> Path:
    out_dir = D12_2_DIAG_DIR / "phase0f"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "d12_2_phase0f.json"

    gt_pkl = _ensure_d8_val_gt_pkl()
    p0e_mod.D8_VAL_GT_PKL = gt_pkl
    p0f_mod.D8_VAL_GT_PKL = gt_pkl

    orig_models = dict(p0f_mod.MODELS)
    d12_1_p = D12_1_DIAG_DIR / "phase0f" / "d12_1_phase0f.json"
    d12_1_d = json.loads(d12_1_p.read_text()) if d12_1_p.is_file() else {}
    out_all: Dict[str, Any] = {"strict_val_only": True, "n_val": int(n_val)}

    try:
        for bm in BENCHMARKS:
            bm_models: Dict[str, Any] = {}
            if bm in d12_1_d:
                for ak in ("lam_ungated", "lam_gated", "d3_ungated", "d3_gated"):
                    dk = ARM_SPECS[ak]["d12_1_key"]
                    if dk in d12_1_d[bm]["models"]:
                        bm_models[ak] = d12_1_d[bm]["models"][dk]

            arms_to_eval = []
            for ak in ("lam_ungated", "lam_gated", "noreuse_gated", "d3_ungated", "d3_gated"):
                if ak in bm_models and ak != "noreuse_gated":
                    continue
                cc = Path(ARM_SPECS[ak]["chunk_cache"])
                cp = Path(ARM_SPECS[ak]["policy"].get(bm, "/nonexistent"))
                if cc.is_file() and cp.is_file():
                    arms_to_eval.append((ak, cc, cp))

            if arms_to_eval:
                for ak, cc, cp in arms_to_eval:
                    p0f_mod.MODELS[ak] = {
                        "label": ARM_SPECS[ak]["label"], "short": ARM_SPECS[ak]["short"],
                        "chunk_cache": cc,
                        "combo_policy_ckpt": cp if bm == "combination" else Path("/nonexistent"),
                        "chain_policy_ckpt": cp if bm == "chain" else Path("/nonexistent"),
                    }
                ref_bank = D2FrozenChunkS5Bank(
                    benchmark=bm, chunk_cache_path=orig_models["d3_cell_reuse"]["chunk_cache"],
                    device=torch.device("cpu"), seed=SEED,
                )
                ep_gt = p0f_mod._load_stage_and_goal_gt(bm, ref_bank)
                meta = p0f_mod._load_rich_metadata(bm, ref_bank)
                n_use = min(n_val, ref_bank.num_val_cross_samples())
                valid_idx = ref_bank._val_eval_order[:n_use]
                q_eps = ref_bank.val_episodes[valid_idx].astype(np.int64)
                q_ks = ref_bank.val_ks[valid_idx].astype(np.int64)
                d_c1 = ref_bank.val_cross_a[valid_idx].astype(np.int64)
                d_wrong = ref_bank.val_wrong_demos[valid_idx].astype(np.int64)
                cond_idx = p0f_mod._build_condition_episode_indices(bm, ref_bank, ep_gt, meta, q_eps, q_ks, d_c1, d_wrong)

                q_macro_stage = np.zeros(n_use, dtype=np.int64)
                q_fine_stage = np.zeros(n_use, dtype=np.int64)
                q_is_trans = np.zeros(n_use, dtype=bool)
                q_rel_pos = np.zeros(n_use, dtype=np.float64)
                for i in range(n_use):
                    qe, qk = int(q_eps[i]), int(q_ks[i])
                    cm = qk // 4
                    qgt = ep_gt[qe]
                    Mq = len(qgt["chunk_stage"])
                    q_macro_stage[i] = int(qgt["chunk_stage"][min(cm, Mq - 1)])
                    q_fine_stage[i] = int(qgt["chunk_fine_stage"][min(cm, Mq - 1)])
                    c_prev = int(qgt["chunk_stage"][max(0, min(cm - 1, Mq - 1))])
                    c_next = int(qgt["chunk_stage"][min(cm + 1, Mq - 1)])
                    q_is_trans[i] = (c_prev != q_macro_stage[i]) or (c_next != q_macro_stage[i])
                    q_rel_pos[i] = float(cm) / max(Mq - 1, 1)

                c1_lens = ref_bank.chunk_lengths[torch.from_numpy(d_c1)].numpy()
                M_c1_max = int(c1_lens.max())
                c2_orig_mask = np.zeros((n_use, M_c1_max), dtype=bool)
                c3_orig_mask = np.zeros((n_use, M_c1_max), dtype=bool)
                rng_ch = np.random.default_rng(10602)
                k2_idx = {k: np.zeros((n_use, 2), dtype=np.int64) for k in ("c2", "c3", "c4", "c5", "c6_far", "c6_near", "c7")}
                for i in range(n_use):
                    de1 = int(d_c1[i])
                    st1 = ep_gt[de1]["chunk_stage"]
                    qs, qr = int(q_macro_stage[i]), float(q_rel_pos[i])
                    pos_pool = np.where(st1 == qs)[0]
                    neg_pool = np.where(st1 != qs)[0]
                    k_m = max(1, min(len(pos_pool), len(neg_pool), 2))
                    p_sel, _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, True, k_m, rng_ch)
                    n_sel, _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, False, k_m, rng_ch)
                    c2_orig_mask[i, p_sel] = True
                    c3_orig_mask[i, n_sel] = True
                    k2_idx["c2"][i], _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, True, 2, rng_ch)
                    k2_idx["c3"][i], _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, False, 2, rng_ch)
                    for ck in ("c4", "c5", "c6_far", "c6_near", "c7"):
                        k2_idx[ck][i], _ = p0f_mod._pick_chunk_indices_for_query(
                            ep_gt[int(cond_idx[f"d_{ck}"][i])]["chunk_stage"], qs, qr, True, 2, rng_ch
                        )

                a_c4_gt = p0f_mod._gather_counterfactual_gt_actions(ref_bank, ep_gt, cond_idx["d_c4"], q_macro_stage, q_rel_pos)
                gen = torch.Generator(device="cpu").manual_seed(12345)
                all_noise = torch.randn((n_use, 16, 10), generator=gen)
                shared_setup = {
                    "q_eps": q_eps, "q_ks": q_ks, "d_c1": d_c1, "d_c4": cond_idx["d_c4"],
                    "d_c5": cond_idx["d_c5"], "d_c6_far": cond_idx["d_c6_far"],
                    "d_c6_near": cond_idx["d_c6_near"], "d_c7": cond_idx["d_c7"],
                    "q_macro_stage": q_macro_stage, "q_fine_stage": q_fine_stage,
                    "q_is_trans": q_is_trans, "ep_gt": ep_gt,
                    "c2_orig_mask": c2_orig_mask, "c3_orig_mask": c3_orig_mask,
                    "k2_idx": k2_idx, "a_c4_gt": a_c4_gt, "all_noise": all_noise,
                }
                del ref_bank
                for ak, _, _ in arms_to_eval:
                    bm_models[ak] = p0f_mod._eval_model_benchmark(ak, bm, shared_setup, device)
                    torch.cuda.empty_cache()
            out_all[bm] = {"models": bm_models}
    finally:
        p0f_mod.MODELS.clear()
        p0f_mod.MODELS.update(orig_models)

    atomic_write_json(out_all, out_path)
    return out_path


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stages", nargs="+",
        default=["repr_stats", "d61", "d63", "cell_region", "phase0e", "phase0f"],
        choices=("repr_stats", "d61", "d63", "cell_region", "phase0e", "phase0f"),
    )
    args = p.parse_args()
    seed_everything(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if "repr_stats" in args.stages:
        print("=== [D12.2 Diag] repr_stats (6 arms) ===", flush=True)
        run_repr_stats(device)
    if "d61" in args.stages:
        print("=== [D12.2 Diag] d61 (NoReuse off/on + D12.1 reuse) ===", flush=True)
        run_d61(device)
    if "d63" in args.stages:
        print("=== [D12.2 Diag] d63 (NoReuse off/on + D12.1 reuse) ===", flush=True)
        run_d63(device)
    if "cell_region" in args.stages:
        print("=== [D12.2 Diag] cell_region (Top-8 vs Bot-24 vs Bot-8 vs Random-8) ===", flush=True)
        run_cell_region_probe(device)
    if "phase0e" in args.stages:
        print("=== [D12.2 Diag] phase0e (NoReuse-On + D12.1 reuse) ===", flush=True)
        run_phase0e(device)
    if "phase0f" in args.stages:
        print("=== [D12.2 Diag] phase0f (NoReuse-On + D12.1 reuse) ===", flush=True)
        run_phase0f(device)


if __name__ == "__main__":
    main()
