#!/usr/bin/env python3
"""D12.1 Phase 3 — Unified 4-Arm Representation & Downstream Diagnostics Suite.

Evaluates Arms A/B/C/D on identical Val/Held-out splits across:
  1. `repr_stats` : Pre-gate vs post-gate per-cell eRank, std, anisotropy, fg/bg norms,
                    within-model z_ctx/z_op linear CKA (pooled & cell-level), and
                    trajectory-disjoint bidirectional Ridge mutual prediction R^2
                    (plus cross-arm CKA).
  2. `d61`        : Exact D6.1 physical execution probes (`All-8 R^2`, `BiB descent_vz`,
                    `BiB XY MAE`, `RelMomRes`, `PairDiff`) on Combination.
  3. `d63`        : Exact D6.3 routing & stage-switching (`Bal3 SwitchScore`, `Flip%`,
                    `BiB Exact`) on Combination.
  4. `phase0e`    : Exact Phase 0E-KV dual-stream single- vs joint-branch zeroing
                    (redundancy ratio `Delta_both / (Delta_op + Delta_ctx)`) on both benchmarks.
  5. `phase0f`    : Exact Phase 0F conditional reading (`C1-C8`, `StgLift`, `GoalCellLift`,
                    `B_C23_sym` Top-1, `C4/C1`, `CF follow cos`, demo dependency) on both benchmarks.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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
    CHUNK_FRAMES_S4,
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
from exp_d.d10_1 import phase0f_cond_addressing as p0f_mod
from exp_d.d10_1.phase0e_policy_interv import forward_policy_kv_split
from exp_d.d12.phase0_audit import heldout_ridge_bidirectional, linear_cka

from exp_d.d12_1 import (
    ARMS_ORDER,
    ARM_SPECS,
    BENCHMARKS,
    D12_1_DIAG_DIR,
    SEED,
    ensure_dirs,
    load_arm_encoder,
)


def _cell_level_geom(Z: torch.Tensor) -> Dict[str, float]:
    """Compute per-cell mean eRank and std across the 32 spatial cells."""
    eranks, stds = [], []
    Zf = Z.float()
    for c in range(Zf.shape[1]):
        g = _compute_token_geom(Zf[:, c : c + 1, :])
        eranks.append(g["erank_tok"])
        stds.append(g["std_mean"])
    return {
        "cell_erank_mean": round(float(np.mean(eranks)), 2),
        "cell_erank_min": round(float(np.min(eranks)), 2),
        "cell_erank_max": round(float(np.max(eranks)), 2),
        "cell_std_mean": round(float(np.mean(stds)), 4),
        "cell_std_min": round(float(np.min(stds)), 4),
        "cell_std_max": round(float(np.max(stds)), 4),
    }


def run_repr_stats(arms: List[str], benchmarks: List[str], device: torch.device) -> Path:
    out_dir = D12_1_DIAG_DIR / "repr_stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "repr_stats_4arm.json"
    t0 = time.monotonic()
    out: Dict[str, Any] = {"strict_val_only": True, "benchmarks": {}}

    for bm in benchmarks:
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

        for ak in arms:
            pl = torch.load(ARM_SPECS[ak]["chunk_cache"], map_location="cpu", weights_only=False)
            lat = pl["chunk_latents"]
            spans = pl["ep_chunk_spans"]
            chunks, eids = [], []
            for ep in sel_eps:
                gid = ep_id_base + ep
                off, ln = spans[gid]
                chunks.append(lat[off : off + ln].float())
                eids.append(np.full(ln, ep, dtype=np.int64))
            arr_t = torch.cat(chunks, dim=0)  # (N, 32, 768)
            arr_np = arr_t.numpy()
            if ep_ids_chunk is None:
                ep_ids_chunk = np.concatenate(eids, axis=0)
            ep_ids_cell = np.repeat(ep_ids_chunk, len(sel_cells))

            zctx_t = arr_t[:, :, :CTX_DIM]
            zop_t = arr_t[:, :, CTX_DIM:]
            # Pooled & flat token geom
            g_ctx = _compute_token_geom(zctx_t)
            g_op = _compute_token_geom(zop_t)
            cg_ctx = _cell_level_geom(zctx_t)
            cg_op = _cell_level_geom(zop_t)

            # Pooled & cell-center-4 CKA + bidirectional held-out Ridge
            p_ctx = arr_np[:, :, :CTX_DIM].mean(axis=1)
            p_op = arr_np[:, :, CTX_DIM:].mean(axis=1)
            p_full = arr_np.mean(axis=1)
            c_ctx = arr_np[:, sel_cells, :CTX_DIM].reshape(-1, CTX_DIM)
            c_op = arr_np[:, sel_cells, CTX_DIM:].reshape(-1, OP_DIM)

            pooled_ctx[ak] = p_ctx
            pooled_op[ak] = p_op
            pooled_full[ak] = p_full

            # Also all-32-cells flattened CKA (random deterministic sample of 8000 cells for speed)
            rng_c = np.random.default_rng(12101)
            flat_ctx = arr_np[:, :, :CTX_DIM].reshape(-1, CTX_DIM)
            flat_op = arr_np[:, :, CTX_DIM:].reshape(-1, OP_DIM)
            idx_c = rng_c.choice(len(flat_ctx), size=min(8000, len(flat_ctx)), replace=False)

            arm_stats[ak] = {
                "label": ARM_SPECS[ak]["label"],
                "z_ctx_geom": g_ctx,
                "z_op_geom": g_op,
                "z_ctx_per_cell": cg_ctx,
                "z_op_per_cell": cg_op,
                "z_ctx_norm_mean": round(float(zctx_t.norm(dim=-1).mean().item()), 4),
                "z_op_norm_mean": round(float(zop_t.norm(dim=-1).mean().item()), 4),
                "pooled_zctx_norm": round(float(np.mean(np.linalg.norm(p_ctx, axis=-1))), 4),
                "pooled_zop_norm": round(float(np.mean(np.linalg.norm(p_op, axis=-1))), 4),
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
                f"  [Repr:{bm:11s}|{ak:16s}] op_erank={g_op['erank_tok']:.1f}(cell {cg_op['cell_erank_mean']:.1f}) "
                f"op_std={g_op['std_mean']:.3f} | CKA pool={w['pooled_cka_zctx_zop']:.4f} c4={w['cell_center4_cka_zctx_zop']:.4f} "
                f"all32={w['cell_all32_sub8k_cka_zctx_zop']:.4f} | R2 c4 c->o={w['cell_center4_ctx_to_op']['r2']:.4f} o->c={w['cell_center4_op_to_ctx']['r2']:.4f}",
                flush=True,
            )
            del pl, lat, arr_t, arr_np, zctx_t, zop_t

        cross_cka = {}
        for i, m1 in enumerate(arms):
            for m2 in arms[i + 1 :]:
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


def run_d61(arms: List[str], device: torch.device) -> Path:
    out_dir = D12_1_DIAG_DIR / "d61"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "d12_1_d61_probe_summary.json"
    t0 = time.monotonic()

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

    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    all_res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}

    for ak in arms:
        cc_path = Path(ARM_SPECS[ak]["chunk_cache"])
        pl = torch.load(cc_path, map_location="cpu", weights_only=False)
        cc_cache = (pl["chunk_latents"], pl["ep_chunk_spans"])
        all_res["models"][ak] = {"label": ARM_SPECS[ak]["label"], "slices": {}}
        for sl in ("z_op", "z_ctx", "full"):
            X_win = d61_p1._extract_feature_matrix(ak, sl, win_refs, p4x4_idx=p4x4_idx, s4_raw_cache={}, cc_cache=cc_cache)
            X_rel = d61_p1._extract_feature_matrix(ak, sl, rel_refs, p4x4_idx=p4x4_idx, s4_raw_cache={}, cc_cache=cc_cache)
            r = d61_p1.run_all_regimes_for_view(
                X_win=X_win, win_meta=win_meta, X_rel=X_rel, rel_meta=rel_meta, device=device, seed=SEED
            )
            all_res["models"][ak]["slices"][sl] = r
        atomic_write_json(all_res, out_path)
        del pl, cc_cache
        print(f"  [D6.1] Completed {ak}", flush=True)

    all_res["total_elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(all_res, out_path)
    return out_path


@torch.inference_mode()
def _extract_d63_cache_from_arm(
    arm_key: str,
    gt_all: Dict[int, Dict[str, Any]],
    gids: List[int],
    p4x4_idx: P4x4ShardIndex,
    device: torch.device,
) -> Dict[str, Any]:
    """Extract D6.3 `(N, 32, 384)` z_op/z_ctx cache directly from the arm's verified chunk cache
    (falls back to encoder forward if any gid is missing from cache)."""
    pl = torch.load(ARM_SPECS[arm_key]["chunk_cache"], map_location="cpu", weights_only=False)
    lat = pl["chunk_latents"]
    spans = pl["ep_chunk_spans"]

    missing = [g for g in gids if g not in spans]
    enc = None
    s4_feats = None
    loc_gid = None
    if missing:
        enc, _ = load_arm_encoder(arm_key, device=device)
        s4_feats, loc_gid = p4x4_idx.load_episodes_to_gpu(missing, device=device)

    z_op_chunks, z_ctx_chunks = [], []
    step = torch.arange(CHUNK_FRAMES_S4, dtype=torch.long, device=device)[None, :]
    for gid in gids:
        m = len(gt_all[gid]["chunks"])
        if gid in spans:
            off, ln = spans[gid]
            assert ln >= m, f"Cache chunk span too short for gid={gid}: {ln} < {m}"
            arr = lat[off : off + m]
            z_ctx_chunks.append(arr[:, :, :CTX_DIM].half().contiguous())
            z_op_chunks.append(arr[:, :, CTX_DIM:].half().contiguous())
        else:
            off, ln = loc_gid[gid]
            ep_s4 = s4_feats[off : off + ln]
            base_c = torch.arange(m, dtype=torch.long, device=device)[:, None] * CHUNK_FRAMES_S4 + step
            cc = ep_s4[base_c.clamp_max(ln - 1)].float()
            cf = ep_s4[(base_c + CHUNK_FRAMES_S4).clamp_max(ln - 1)].float()
            res = enc.forward_chunks(cc, cf)
            z_op_chunks.append(res["z_op"].half().cpu())
            z_ctx_chunks.append(res["z_ctx"].half().cpu())

    del pl, lat
    if enc is not None:
        del enc, s4_feats
        torch.cuda.empty_cache()

    return {
        "model_key": arm_key,
        "label": ARM_SPECS[arm_key]["label"],
        "z_op": torch.cat(z_op_chunks, dim=0),
        "z_ctx": torch.cat(z_ctx_chunks, dim=0),
    }


def run_d63(arms: List[str], device: torch.device) -> Path:
    out_dir = D12_1_DIAG_DIR / "d63"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "d12_1_d63_summary.json"
    t0 = time.monotonic()

    meta = torch.load(d63_pkg.D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    bal_pools = torch.load(d63_pkg.D63_CACHE_DIR / "balanced_pools.pt", map_location="cpu", weights_only=False)
    with open(D61_GT_DIR / "combo_fine_gt.pkl", "rb") as f:
        gt_all = pickle.load(f)

    gids = [int(g) for g in meta["ep"]["gid"].tolist()]
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    ch = meta["ch"]
    ep = meta["ep"]
    st = ch["macro_stage"]
    sp = ch["split"]
    bib = ch["is_bib"]
    N = len(st)
    E = len(ep["gid"])
    priors = d63_re.compute_exact_priors(meta)
    ch_slices = {
        "all_heldout": np.ones(N, dtype=bool),
        "test_unseen10": sp == 1,
        "val_only": sp == 0,
        "bib_all": bib,
        "non_bib_all": ~bib,
        "bib_test": bib & (sp == 1),
        "non_bib_test": (~bib) & (sp == 1),
    }
    ep_slices = {
        "all_heldout": np.ones(E, dtype=bool),
        "test_unseen10": ep["split"] == 1,
        "val_only": ep["split"] == 0,
        "bib_all": ep["is_bib"],
        "non_bib_all": ~ep["is_bib"],
        "bib_test": ep["is_bib"] & (ep["split"] == 1),
        "non_bib_test": (~ep["is_bib"]) & (ep["split"] == 1),
    }

    summary: Dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    for ak in arms:
        ta = time.monotonic()
        d63_pkg.MODEL_SPECS[ak] = {
            "label": ARM_SPECS[ak]["label"],
            "kind": "d12_1",
            "has_encoder": True,
            "has_router": False,
            "has_pz_router": False,
            "encoder_ckpt": Path(ARM_SPECS[ak]["encoder_ckpt"]),
        }
        d63_re.MODEL_SPECS[ak] = d63_pkg.MODEL_SPECS[ak]
        mcache = _extract_d63_cache_from_arm(ak, gt_all, gids, p4x4_idx, device)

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
        atomic_write_json(summary, summary_path)
        del mcache
        b3 = summary[ak]["part2"]["z_op_cos"]["bal3_all"]["test_unseen10"]
        print(f"  [D6.3] {ak:16s} z_op bal3_all test SwitchScore={b3.get('switch_score')} Flip%={b3.get('flip_pct')}", flush=True)

    return summary_path


def run_phase0e(arms: List[str], benchmarks: List[str], device: torch.device, n_val: int = 1024) -> Path:
    out_dir = D12_1_DIAG_DIR / "phase0e_kv"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "d12_1_phase0e_kv.json"
    t0 = time.monotonic()
    out_all: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"strict_val_only": True, "n_val": int(n_val)}

    for bm in benchmarks:
        gen = torch.Generator(device="cpu").manual_seed(12345)
        all_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
        bm_out: Dict[str, Any] = out_all.get(bm, {})
        for ak in arms:
            cc_path = Path(ARM_SPECS[ak]["chunk_cache"])
            ckpt = Path(ARM_SPECS[ak]["policy"][bm])
            if not cc_path.is_file() or not ckpt.is_file():
                print(f"  [0E:{bm}] Skip {ak}: missing cache/ckpt", flush=True)
                continue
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
                        policy,
                        obs_all[s:e],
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
                    "delta_zop": round(d_op, 5),
                    "delta_zctx": round(d_ctx, 5),
                    "sum_single": round(s_sing, 5),
                    "delta_both": round(d_both, 5),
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
                f"  [0E:{bm:11s}|{ak:16s}] E0={e0:.5f} Δop={rk['delta_zop']:+.5f} Δctx={rk['delta_zctx']:+.5f} "
                f"Δboth={rk['delta_both']:+.5f} ratio={rk['redundancy_ratio']:.3f} NoDemo={m_res['delta_nodemo']:+.5f}",
                flush=True,
            )
            del bank, policy, cross_b, obs_all, demo_full, pad_full
            torch.cuda.empty_cache()
        out_all[bm] = bm_out

    out_all["elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(out_all, out_path)
    return out_path


def run_phase0f(arms: List[str], benchmarks: List[str], device: torch.device, n_val: int = 1024) -> Path:
    out_dir = D12_1_DIAG_DIR / "phase0f"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "d12_1_phase0f.json"
    t0 = time.monotonic()
    orig_models = dict(p0f_mod.MODELS)
    out_all: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"strict_val_only": True, "n_val": int(n_val)}

    try:
        for bm in benchmarks:
            active = []
            for ak in arms:
                cc = Path(ARM_SPECS[ak]["chunk_cache"])
                cp = Path(ARM_SPECS[ak]["policy"][bm])
                if cc.is_file() and cp.is_file():
                    p0f_mod.MODELS[ak] = {
                        "label": ARM_SPECS[ak]["label"],
                        "short": ARM_SPECS[ak]["short"],
                        "chunk_cache": cc,
                        "combo_policy_ckpt": cp if bm == "combination" else Path("/nonexistent"),
                        "chain_policy_ckpt": cp if bm == "chain" else Path("/nonexistent"),
                    }
                    active.append(ak)
            if not active:
                continue

            ref_bank = D2FrozenChunkS5Bank(
                benchmark=bm,
                chunk_cache_path=orig_models["d3_cell_reuse"]["chunk_cache"],
                device=torch.device("cpu"),
                seed=SEED,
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
                qs = int(q_macro_stage[i])
                qr = float(q_rel_pos[i])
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
            bm_models = out_all.get(bm, {}).get("models", {})
            for ak in active:
                bm_models[ak] = p0f_mod._eval_model_benchmark(ak, bm, shared_setup, device)
                torch.cuda.empty_cache()
            out_all[bm] = {"models": bm_models}
    finally:
        p0f_mod.MODELS.clear()
        p0f_mod.MODELS.update(orig_models)

    out_all["elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(out_all, out_path)
    return out_path


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", default=list(ARMS_ORDER), choices=list(ARMS_ORDER))
    p.add_argument("--benchmarks", nargs="+", default=list(BENCHMARKS), choices=list(BENCHMARKS))
    p.add_argument("--stages", nargs="+", default=["repr_stats", "d61", "d63", "phase0e", "phase0f"],
                   choices=("repr_stats", "d61", "d63", "phase0e", "phase0f"))
    args = p.parse_args()

    seed_everything(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if "repr_stats" in args.stages:
        print("=== [D12.1 Diag] Stage 1: repr_stats ===", flush=True)
        run_repr_stats(args.arms, args.benchmarks, device)
    if "d61" in args.stages:
        print("=== [D12.1 Diag] Stage 2: d61 ===", flush=True)
        run_d61(args.arms, device)
    if "d63" in args.stages:
        print("=== [D12.1 Diag] Stage 3: d63 ===", flush=True)
        run_d63(args.arms, device)
    if "phase0e" in args.stages:
        print("=== [D12.1 Diag] Stage 4: phase0e ===", flush=True)
        run_phase0e(args.arms, args.benchmarks, device)
    if "phase0f" in args.stages:
        print("=== [D12.1 Diag] Stage 5: phase0f ===", flush=True)
        run_phase0f(args.arms, args.benchmarks, device)


if __name__ == "__main__":
    main()
