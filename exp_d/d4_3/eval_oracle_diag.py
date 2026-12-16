#!/usr/bin/env python3
"""D4.3 Section 4 Offline Oracle vs DINO vs Fixed-Grid Diagnostic Benchmark.

Compares on identical held-out Combination Unseen-10 & Goal Chain Val clips (with exact
MuJoCo+BDDL Oracle annotations, strictly offline):
  1. `fixed`        : D4.1-Full original fixed grid correspondence (A = I_16)
  2. `dino_vis`     : Frozen stop-grad DINO static appearance similarity + Null Candidate
  3. `dino_role`    : Frozen stop-grad DINO appearance + temporal delta + activity + phase + Null
  4. `oracle_null`  : Exact MuJoCo Oracle Source/Goal/EE/Object 3D pose -> 4x4 grid + Null
  5. `oracle_blend` : Exact MuJoCo Oracle Source/Goal/EE/Object + background identity blend

Reports:
  - Source Anchor Recall@1 / Recall@3 (overall & cross-position pairs where cell_q != cell_d)
  - Goal Anchor Recall@1 / Recall@3 (overall & cross-position pairs)
  - Source<->Goal Role Confusion Rate
  - Payload Remapping Future Prediction R^2 & MSE (global 32 cells AND local active anchor cells)
  - Cross-Position mAP (`xPos mAP`), eRank, Anisotropy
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
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from e34.eval_repr_multidata import _extract_combo_test_3d_kinematics
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d2.pretrain import _compute_token_geom
from exp_d.d4.eval_graph_diag import _rank_metrics
from exp_d.d4.model import build_cross_episode_mask
from exp_d.d4_1.model import compute_hybrid_edge_distribution

from exp_d.d4_3 import (
    CHUNK_FRAMES_S4,
    D41_FULL_ENCODER_EMA_CKPT,
    D43_DIAG_DIR,
    D43_ORACLE_DIR,
    DEFAULT_SEED,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    HYBRID_GAMMA_DYN,
    HYBRID_NULL_PRIOR_RATIO,
    HYBRID_TOP_K,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    TEMPORAL_STRIDE_S4,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d4_3.correspondence import (
    CorrespondenceConfig,
    compute_dino_correspondence_topk,
    extract_frozen_dino_cell_descriptors,
    remap_donor_payloads_topk,
    summarize_correspondence_stats,
)
from exp_d.d4_3.model import D43BehaviorModel, load_d41_full_into_d43
from exp_d.d4_3.oracle import LiberoEpisodeOracle, build_oracle_correspondence_matrix


def _load_episode_h5_lookup(benchmark: str) -> Dict[int, Tuple[str, str]]:
    """Map local episode index `ep_arr[i]` -> `(h5_path, demo_key)` for `combination` or `chain`."""
    if benchmark == "combination":
        raw = json.loads((REPO_ROOT / "exp/e30/outputs/cache/combination/episodes.json").read_text())
        return {i: (str(rec["h5_path"]), str(rec["demo_key"])) for i, rec in enumerate(raw)}
    if benchmark == "chain":
        raw = json.loads((REPO_ROOT / "exp/e5/outputs/cache/episodes.json").read_text())
        libero_root = REPO_ROOT / "bpp/datasets/libero"
        out: Dict[int, Tuple[str, str]] = {}
        for i, rec in enumerate(raw):
            task = str(rec["task"])
            dk = str(rec["id"]).rsplit("/", 1)[1]
            out[i] = (str(libero_root / f"{task}_demo.hdf5"), dk)
        return out
    raise ValueError(f"Unknown benchmark: {benchmark}")


def extract_oracle_annotations_for_clips(
    benchmark: str,
    ep_arr: np.ndarray,
    fr_arr: np.ndarray,
) -> List[Dict[str, Any]]:
    """Extract exact MuJoCo+BDDL Oracle annotations for each selected clip `(ep_arr[i], fr_arr[i])`."""
    cache_path = D43_ORACLE_DIR / f"oracle_annos_{benchmark}_n{len(ep_arr)}_s4204.pkl"
    if cache_path.is_file():
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        if (
            np.array_equal(cached["ep_arr"], ep_arr)
            and np.array_equal(cached["fr_arr"], fr_arr)
        ):
            print(f"[Oracle:{benchmark}] Loaded cached {len(cached['annos'])} clip oracles from {cache_path}", flush=True)
            return cached["annos"]

    t0 = time.monotonic()
    ep_lookup = _load_episode_h5_lookup(benchmark)
    by_ep: Dict[int, List[int]] = defaultdict(list)
    for idx_i, ep_i in enumerate(ep_arr.tolist()):
        by_ep[int(ep_i)].append(idx_i)

    annos: List[Optional[Dict[str, Any]]] = [None] * len(ep_arr)
    for ep_i, clip_indices in sorted(by_ep.items()):
        h5_path, dk = ep_lookup[ep_i]
        ora = LiberoEpisodeOracle(h5_path, dk)
        for ci in clip_indices:
            # Anchor clip at its start frame `fr_arr[ci]` (matches clip_curr[:, 0])
            annos[ci] = ora.get_frame_oracle(int(fr_arr[ci]))
    assert all(a is not None for a in annos)
    D43_ORACLE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump({"ep_arr": ep_arr, "fr_arr": fr_arr, "annos": annos}, f)
    print(
        f"[Oracle:{benchmark}] Extracted & cached {len(annos)} clip oracles across {len(by_ep)} episodes "
        f"in {time.monotonic() - t0:.1f}s -> {cache_path}",
        flush=True,
    )
    return annos  # type: ignore[return-value]


def compute_anchor_retrieval_metrics(
    A_topk: np.ndarray,
    p_null_topk: np.ndarray,
    annos: List[Dict[str, Any]],
    donor_idx: np.ndarray,
    top_k_eval: int = 1,
) -> Dict[str, Any]:
    """Compute Source Anchor Recall@1/3, Goal Anchor Recall@1/3, and Role Confusion Rate.

    Evaluates across cameras (`agentview`, `eye_in_hand`, and combined) on ALL visible pairs
    as well as strictly CROSS-POSITION pairs (`cell_query != cell_donor`).
    """
    N = len(annos)
    K_use = min(int(top_k_eval), donor_idx.shape[1])

    def _empty_bucket() -> Dict[str, float]:
        return {
            "n_src": 0, "src_r1": 0, "src_r3": 0, "src_r1_xpos": 0, "src_r3_xpos": 0, "n_src_xpos": 0,
            "n_goal": 0, "goal_r1": 0, "goal_r3": 0, "goal_r1_xpos": 0, "goal_r3_xpos": 0, "n_goal_xpos": 0,
            "n_role_check": 0, "src_to_goal_conf": 0, "goal_to_src_conf": 0,
            "src_null_sum": 0.0, "goal_null_sum": 0.0,
        }

    buckets = {"agentview": _empty_bucket(), "eye_in_hand": _empty_bucket(), "both": _empty_bucket()}
    cam_keys = ("agentview", "eye_in_hand")

    for i in range(N):
        qi = annos[i]
        for k in range(K_use):
            j = int(donor_idx[i, k])
            dj = annos[j]
            for c in range(NUM_CAMERAS):
                qc = qi["cams"][c]
                dc = dj["cams"][c]
                A_mat = A_topk[i, k, c]       # (16, 16)
                pn = p_null_topk[i, k, c]     # (16,)

                q_sc = qc["src"]["cell"]
                d_sc = dc["src"]["cell"]
                q_gc = qc["goal"]["cell"]
                d_gc = dc["goal"]["cell"]

                targets = (buckets[cam_keys[c]], buckets["both"])
                if q_sc >= 0 and d_sc >= 0:
                    order = np.argsort(-A_mat[q_sc])
                    hit1 = int(order[0] == d_sc)
                    hit3 = int(d_sc in order[:3])
                    is_xpos = (q_sc != d_sc)
                    for b in targets:
                        b["n_src"] += 1
                        b["src_r1"] += hit1
                        b["src_r3"] += hit3
                        b["src_null_sum"] += float(pn[q_sc])
                        if is_xpos:
                            b["n_src_xpos"] += 1
                            b["src_r1_xpos"] += hit1
                            b["src_r3_xpos"] += hit3

                if q_gc >= 0 and d_gc >= 0:
                    order_g = np.argsort(-A_mat[q_gc])
                    hit1_g = int(order_g[0] == d_gc)
                    hit3_g = int(d_gc in order_g[:3])
                    is_xpos_g = (q_gc != d_gc)
                    for b in targets:
                        b["n_goal"] += 1
                        b["goal_r1"] += hit1_g
                        b["goal_r3"] += hit3_g
                        b["goal_null_sum"] += float(pn[q_gc])
                        if is_xpos_g:
                            b["n_goal_xpos"] += 1
                            b["goal_r1_xpos"] += hit1_g
                            b["goal_r3_xpos"] += hit3_g

                # Role confusion: when donor source & goal occupy distinct cells
                if q_sc >= 0 and q_gc >= 0 and d_sc >= 0 and d_gc >= 0 and (d_sc != d_gc) and (q_sc != q_gc):
                    s_top1 = int(np.argmax(A_mat[q_sc]))
                    g_top1 = int(np.argmax(A_mat[q_gc]))
                    for b in targets:
                        b["n_role_check"] += 1
                        b["src_to_goal_conf"] += int(s_top1 == d_gc)
                        b["goal_to_src_conf"] += int(g_top1 == d_sc)

    def _finalize(b: Dict[str, float]) -> Dict[str, Any]:
        ns = max(int(b["n_src"]), 1)
        nsx = max(int(b["n_src_xpos"]), 1)
        ng = max(int(b["n_goal"]), 1)
        ngx = max(int(b["n_goal_xpos"]), 1)
        nr = max(int(b["n_role_check"]), 1)
        return {
            "n_src": int(b["n_src"]),
            "src_r1_pct": round(100.0 * b["src_r1"] / ns, 2),
            "src_r3_pct": round(100.0 * b["src_r3"] / ns, 2),
            "n_src_xpos": int(b["n_src_xpos"]),
            "src_r1_xpos_pct": round(100.0 * b["src_r1_xpos"] / nsx, 2),
            "src_r3_xpos_pct": round(100.0 * b["src_r3_xpos"] / nsx, 2),
            "n_goal": int(b["n_goal"]),
            "goal_r1_pct": round(100.0 * b["goal_r1"] / ng, 2),
            "goal_r3_pct": round(100.0 * b["goal_r3"] / ng, 2),
            "n_goal_xpos": int(b["n_goal_xpos"]),
            "goal_r1_xpos_pct": round(100.0 * b["goal_r1_xpos"] / ngx, 2),
            "goal_r3_xpos_pct": round(100.0 * b["goal_r3_xpos"] / ngx, 2),
            "n_role_check": int(b["n_role_check"]),
            "role_conf_src_to_goal_pct": round(100.0 * b["src_to_goal_conf"] / nr, 2),
            "role_conf_goal_to_src_pct": round(100.0 * b["goal_to_src_conf"] / nr, 2),
            "src_null_mean": round(b["src_null_sum"] / ns, 4),
            "goal_null_mean": round(b["goal_null_sum"] / ng, 4),
        }

    return {k: _finalize(v) for k, v in buckets.items()}


def _build_anchor_cell_mask(annos: List[Dict[str, Any]], device: torch.device) -> torch.Tensor:
    """Boolean mask `(N, 32)` marking query's Oracle Source, Goal, and EE cells."""
    N = len(annos)
    mask = np.zeros((N, NUM_CAMERAS * NUM_PATCHES_4X4), dtype=bool)
    for i, a in enumerate(annos):
        for c in range(NUM_CAMERAS):
            off = c * NUM_PATCHES_4X4
            for role in ("src", "goal", "ee"):
                cell = a["cams"][c][role]["cell"]
                if cell >= 0:
                    mask[i, off + cell] = True
    return torch.from_numpy(mask).to(device)


@torch.inference_mode()
def evaluate_checkpoint_oracle_diag(
    arm_name: str,
    ckpt_path: Path,
    *,
    chain_kin: Dict[str, np.ndarray],
    combo_kin: Dict[str, np.ndarray],
    oracle_cache: Dict[str, List[Dict[str, Any]]],
    device: torch.device,
    max_clips: int = 512,
    dino_cfgs: Optional[Dict[str, CorrespondenceConfig]] = None,
) -> Dict[str, Any]:
    """Run Fixed vs DINO-Vis vs DINO-Role vs Oracle correspondence benchmark on a checkpoint."""
    model = D43BehaviorModel(init_seed=DEFAULT_SEED, rel_distill_enabled=True)
    load_d41_full_into_d43(model, ckpt_path)
    model = model.to(device).eval()

    if dino_cfgs is None:
        dino_cfgs = {
            "fixed": CorrespondenceConfig(mode="fixed"),
            "dino_vis": CorrespondenceConfig(mode="dino_vis", temp=0.10, null_sim=0.35),
            "dino_role": CorrespondenceConfig(mode="dino_role", temp=0.10, null_sim=0.35),
        }

    out: Dict[str, Any] = {"arm": arm_name, "ckpt": str(ckpt_path), "benchmarks": {}}

    for bm, kin in (("combination", combo_kin), ("chain", chain_kin)):
        bm_meta = load_benchmark_metadata_and_actions(bm)
        ep_base = int(bm_meta["ep_id_base"])
        idx = P4x4ShardIndex(
            p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
            s4_cache_dir=DINOV2_S4_CACHE_DIR,
            benchmark=bm,
        )
        N_all = len(kin["ep_arr"])
        rng = np.random.default_rng(4204)
        sel = np.sort(rng.choice(N_all, size=min(max_clips, N_all), replace=False))
        ep_arr = kin["ep_arr"][sel]
        fr_arr = kin["fr_arr"][sel]
        stage_arr = kin["manip_stage"][sel].astype(np.int64)
        grip_arr = kin["grip_bin"][sel].astype(np.int64)
        act_arr = kin["a7_seq"][sel].reshape(len(sel), -1).astype(np.float32)

        if bm not in oracle_cache:
            oracle_cache[bm] = extract_oracle_annotations_for_clips(bm, ep_arr, fr_arr)
        annos = oracle_cache[bm]

        need_gids = sorted({ep_base + int(e) for e in np.unique(ep_arr).tolist()})
        s4_feats, loc_gid = idx.load_episodes_to_gpu(need_gids, device=device)

        N = len(sel)
        ep_t = torch.from_numpy(ep_arr.astype(np.int64)).to(device)
        fr_t = torch.from_numpy(fr_arr.astype(np.int64)).to(device)
        offs_map = torch.empty((max(int(ep_arr.max()) + 1, 1),), dtype=torch.long, device=device)
        lens_map = torch.empty_like(offs_map)
        for e in np.unique(ep_arr).tolist():
            o, ln = loc_gid[ep_base + int(e)]
            offs_map[int(e)] = o
            lens_map[int(e)] = ln

        step_c = torch.arange(CHUNK_FRAMES_S4, device=device, dtype=torch.long)[None, :]
        cc_l, zop_l, ctx_l, tgt_l, top_cell_l = [], [], [], [], []
        for s in range(0, N, 128):
            e = min(s + 128, N)
            eb = ep_t[s:e]
            k0 = fr_t[s:e] // TEMPORAL_STRIDE_S4
            kc = torch.minimum(k0[:, None] + step_c, (lens_map[eb] - 1)[:, None])
            kf = torch.minimum(k0[:, None] + CHUNK_FRAMES_S4 + step_c, (lens_map[eb] - 1)[:, None])
            cc = s4_feats[offs_map[eb][:, None] + kc].float()
            cf = s4_feats[offs_map[eb][:, None] + kf].float()
            cc_l.append(cc)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_t = model.encode_local_behavior(cc)
            zop_l.append(model.extract_z_op(b_t).float())
            anc = model.encode_e38b_anchor_signals(cc, None, cf, None)
            ctx_l.append(anc["ctx_reuse"])
            tgt_l.append(anc["tgt_reuse"])
            raw_motion = (cf - cc).norm(dim=-1).mean(dim=1).reshape(e - s, 32)
            top_cell_l.append(raw_motion.argmax(dim=-1))

        CC = torch.cat(cc_l, dim=0)     # (N, 4, 2, 16, 768)
        Z_op = torch.cat(zop_l, dim=0)  # (N, 32, 384)
        CTX = torch.cat(ctx_l, dim=0)   # (N, 32, 384)
        TGT = torch.cat(tgt_l, dim=0)   # (N, 32, 384)
        top_c1 = torch.cat(top_cell_l, dim=0)
        g_op = _compute_token_geom(Z_op)

        # Donor graph: Hybrid (D4.1-Full) & Pure D2 Router (non-oracle) & GT Behavior-Matched Cross-Position Donors!
        pw = model.bilinear_pred.compute_pairwise_matrix(CTX, TGT, Z_op, z_op_self_detached=Z_op)
        u_ij = pw["u_ij"]
        valid = build_cross_episode_mask(ep_t, ep_t)
        hyb = compute_hybrid_edge_distribution(
            model.reuse_module, Z_op, Z_op, u_ij, ep_t, ep_t,
            gamma_dyn=HYBRID_GAMMA_DYN, null_prior_ratio=HYBRID_NULL_PRIOR_RATIO, top_k=HYBRID_TOP_K,
        )
        topk_idx = hyb["topk_idx"]  # (N, K)
        w_cond_topk = hyb["W_cond"].gather(1, topk_idx)  # (N, K)

        # Also identify strictly cross-position behavior-matched Top-1 donor per query!
        stage_t = torch.from_numpy(stage_arr).to(device)
        grip_t = torch.from_numpy(grip_arr).to(device)
        act_n = F.normalize(torch.from_numpy(act_arr).to(device), dim=-1, eps=1e-6)
        acos = act_n @ act_n.T
        beh_match = (stage_t[:, None] == stage_t[None, :]) & (grip_t[:, None] == grip_t[None, :]) & (acos > 0.5)

        src_cell_ag = torch.tensor([a["cams"][0]["src"]["cell"] for a in annos], device=device)
        goal_cell_ag = torch.tensor([a["cams"][0]["goal"]["cell"] for a in annos], device=device)
        diff_layout_pos = (src_cell_ag[:, None] != src_cell_ag[None, :]) | (goal_cell_ag[:, None] != goal_cell_ag[None, :])
        xpos_cand = valid & diff_layout_pos

        # For each query, pick best cross-position donor by behavior-compatible action cosine (for controlled xPos test)
        xpos_score = acos.masked_fill(~(xpos_cand & beh_match), -1e9)
        has_xpos_beh = (xpos_cand & beh_match).any(dim=-1)
        xpos_don_t1 = xpos_score.argmax(dim=-1)  # (N,)

        # Baseline Null prediction & variance
        pred_null = model.reuse_module.forward_pred(CTX, torch.zeros_like(Z_op))
        var_global = float((TGT - TGT.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
        null_mse_global = float((pred_null - TGT).square().mean().item())
        anchor_mask = _build_anchor_cell_mask(annos, device)  # (N, 32)
        tgt_anc = TGT[anchor_mask]
        var_anc = float((tgt_anc - tgt_anc.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
        null_mse_anc = float((pred_null[anchor_mask] - tgt_anc).square().mean().item())

        # Prebuild Oracle correspondence matrices for BOTH hyb topk_idx and xpos_don_t1
        topk_np = topk_idx.cpu().numpy()
        xpos_np = xpos_don_t1.cpu().numpy()[:, None]

        def _build_oracle_tensor(d_idx_np: np.ndarray, bg_mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
            B0, K0 = d_idx_np.shape
            A_np = np.zeros((B0, K0, NUM_CAMERAS, NUM_PATCHES_4X4, NUM_PATCHES_4X4), dtype=np.float32)
            pn_np = np.zeros((B0, K0, NUM_CAMERAS, NUM_PATCHES_4X4), dtype=np.float32)
            for i in range(B0):
                for k in range(K0):
                    j = int(d_idx_np[i, k])
                    for c in range(NUM_CAMERAS):
                        a_m, pn_m = build_oracle_correspondence_matrix(
                            annos[i]["cams"][c], annos[j]["cams"][c], bg_mode=bg_mode
                        )
                        A_np[i, k, c] = a_m
                        pn_np[i, k, c] = pn_m
            return torch.from_numpy(A_np).to(device), torch.from_numpy(pn_np).to(device)

        methods_res: Dict[str, Any] = {}
        all_methods: List[Tuple[str, Optional[CorrespondenceConfig], Optional[str]]] = [
            (name, cfg, None) for name, cfg in dino_cfgs.items()
        ] + [
            ("oracle_null", None, "null"),
            ("oracle_blend", None, "identity_blend"),
        ]

        for mname, cfg, ora_bg in all_methods:
            if cfg is not None:
                c_hyb = compute_dino_correspondence_topk(CC, CC, topk_idx, cfg)
                A_hyb, pn_hyb = c_hyb["A"], c_hyb["p_null"]
                c_xp = compute_dino_correspondence_topk(CC, CC, xpos_don_t1[:, None], cfg)
                A_xp, pn_xp = c_xp["A"], c_xp["p_null"]
            else:
                assert ora_bg is not None
                A_hyb, pn_hyb = _build_oracle_tensor(topk_np, ora_bg)
                A_xp, pn_xp = _build_oracle_tensor(xpos_np, ora_bg)

            # 1. Remapped Future Prediction on Hybrid Top-K & Top-1 donors
            z_soft, z_t1 = remap_donor_payloads_topk(Z_op, topk_idx, A_hyb, w_cond_topk)
            pred_soft = model.reuse_module.forward_pred(CTX, z_soft)
            pred_t1 = model.reuse_module.forward_pred(CTX, z_t1)

            mse_soft_g = float((pred_soft - TGT).square().mean().item())
            mse_t1_g = float((pred_t1 - TGT).square().mean().item())
            mse_soft_a = float((pred_soft[anchor_mask] - tgt_anc).square().mean().item())
            mse_t1_a = float((pred_t1[anchor_mask] - tgt_anc).square().mean().item())

            # 2. Controlled Cross-Position Layout-Shifted Donor Transfer (same behavior, DIFFERENT object cells!)
            w_one = torch.ones((N, 1), device=device, dtype=torch.float32)
            z_xp, _ = remap_donor_payloads_topk(Z_op, xpos_don_t1[:, None], A_xp, w_one)
            pred_xp = model.reuse_module.forward_pred(CTX, z_xp)
            xp_m = has_xpos_beh
            if xp_m.any():
                tgt_xp = TGT[xp_m]
                var_xp = float((tgt_xp - tgt_xp.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
                mse_xp_g = float((pred_xp[xp_m] - tgt_xp).square().mean().item())
                r2_xp_g = 1.0 - mse_xp_g / var_xp
                anc_xp = anchor_mask[xp_m]
                t_xp_a = tgt_xp[anc_xp]
                v_xp_a = float((t_xp_a - t_xp_a.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
                mse_xp_a = float((pred_xp[xp_m][anc_xp] - t_xp_a).square().mean().item())
                r2_xp_a = 1.0 - mse_xp_a / v_xp_a
            else:
                mse_xp_g = r2_xp_g = mse_xp_a = r2_xp_a = 0.0

            # 3. Anchor Recall@K & Role Confusion (evaluated on BOTH Hyb Top-4 and xPos Top-1)
            ret_hyb = compute_anchor_retrieval_metrics(
                A_hyb.cpu().numpy(), pn_hyb.cpu().numpy(), annos, topk_np, top_k_eval=4
            )
            ret_xp = compute_anchor_retrieval_metrics(
                A_xp.cpu().numpy(), pn_xp.cpu().numpy(), annos, xpos_np, top_k_eval=1
            )
            cstats = {k: round(float(v.item()), 4) for k, v in summarize_correspondence_stats(A_hyb, pn_hyb).items()}

            methods_res[mname] = {
                "hyb_soft_r2": round(1.0 - mse_soft_g / var_global, 4),
                "hyb_soft_mse": round(mse_soft_g, 5),
                "hyb_t1_r2": round(1.0 - mse_t1_g / var_global, 4),
                "hyb_t1_mse": round(mse_t1_g, 5),
                "hyb_soft_anchor_r2": round(1.0 - mse_soft_a / var_anc, 4),
                "hyb_soft_anchor_mse": round(mse_soft_a, 5),
                "hyb_t1_anchor_r2": round(1.0 - mse_t1_a / var_anc, 4),
                "hyb_t1_anchor_mse": round(mse_t1_a, 5),
                "xpos_beh_n": int(xp_m.sum().item()),
                "xpos_beh_r2": round(r2_xp_g, 4),
                "xpos_beh_mse": round(mse_xp_g, 5),
                "xpos_beh_anchor_r2": round(r2_xp_a, 4),
                "xpos_beh_anchor_mse": round(mse_xp_a, 5),
                "corr_stats": cstats,
                "anchor_recall_hyb_top4": ret_hyb,
                "anchor_recall_xpos_t1": ret_xp,
            }

        # Cross-Position mAP of raw z_op cosine & P^z (using exact Oracle position difference!)
        zn = F.normalize(Z_op.reshape(N, -1), dim=-1, eps=1e-6)
        cos_mat = zn @ zn.T
        xpos_map_oracle = _rank_metrics(cos_mat, xpos_cand, xpos_cand & beh_match)

        # Standard D4.1 motion-cell xPos mAP (for Chain)
        sp_c1 = top_c1 % 16
        cam_c1 = top_c1 // 16
        if bm == "chain":
            layout_t = torch.from_numpy(kin["layout_arr"][sel]).to(device)
            cand_xpos_d41 = valid & (layout_t[:, None] != layout_t[None, :]) & (sp_c1[:, None] != sp_c1[None, :]) & (cam_c1[:, None] == cam_c1[None, :])
        else:
            tid_t = torch.from_numpy(kin["tid_arr"][sel]).to(device)
            cand_xpos_d41 = valid & (tid_t[:, None] != tid_t[None, :]) & (sp_c1[:, None] != sp_c1[None, :]) & (cam_c1[:, None] == cam_c1[None, :])
        xpos_map_d41 = _rank_metrics(cos_mat, cand_xpos_d41, cand_xpos_d41 & beh_match)

        out["benchmarks"][bm] = {
            "n_clips": N,
            "z_op_geom": g_op,
            "null_global_r2": round(1.0 - null_mse_global / var_global, 4),
            "null_global_mse": round(null_mse_global, 5),
            "null_anchor_r2": round(1.0 - null_mse_anc / var_anc, 4),
            "null_anchor_mse": round(null_mse_anc, 5),
            "xpos_map_oracle_cos": xpos_map_oracle,
            "xpos_map_d41_cos": xpos_map_d41,
            "methods": methods_res,
        }
    return out


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D4.3 Offline Oracle vs DINO vs Fixed Correspondence Diagnostics")
    p.add_argument("--arm", type=str, default="d41_full")
    p.add_argument("--ckpt", type=str, default="")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--max-clips", type=int, default=512)
    p.add_argument("--sweep", action="store_true", help="Also sweep DINO correspondence hyperparameters")
    args = p.parse_args()

    if args.ckpt:
        ckpt_path = Path(args.ckpt)
    elif args.arm == "d41_full":
        ckpt_path = D41_FULL_ENCODER_EMA_CKPT
    else:
        ckpt_path = variant_pretrain_dir(args.arm, args.seed) / "encoder_ema.pt"
    assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    chain_kin = extract_chain_val_kinematics(max_eps=500, seed=42)
    combo_kin_raw = _extract_combo_test_3d_kinematics()
    co_keep = (combo_kin_raw["fr_arr"] % 16) == 0
    combo_kin = {k: v[co_keep] for k, v in combo_kin_raw.items()}

    dino_cfgs: Dict[str, CorrespondenceConfig] = {
        "fixed": CorrespondenceConfig(mode="fixed"),
        "dino_vis_ctr": CorrespondenceConfig(mode="dino_vis", center_view=True, detrend_cell_alpha=0.0, temp=0.10, null_sim=0.35),
        "dino_vis_detrend": CorrespondenceConfig(mode="dino_vis", center_view=True, detrend_cell_alpha=0.70, temp=0.10, null_sim=0.30),
        "dino_role_nodet": CorrespondenceConfig(mode="dino_role", center_view=True, detrend_cell_alpha=0.0, temp=0.10, null_sim=0.35),
        "dino_role": CorrespondenceConfig(mode="dino_role", center_view=True, detrend_cell_alpha=0.70, temp=0.10, null_sim=0.30),
    }
    if args.sweep:
        dino_cfgs.update({
            "dino_role_t007_n025": CorrespondenceConfig(mode="dino_role", center_view=True, temp=0.07, null_sim=0.25),
            "dino_role_t012_n020": CorrespondenceConfig(mode="dino_role", center_view=True, temp=0.12, null_sim=0.20),
            "dino_role_sp015": CorrespondenceConfig(mode="dino_role", center_view=True, temp=0.10, null_sim=0.25, spatial_prior=0.15),
            "dino_role_raw_n045": CorrespondenceConfig(mode="dino_role", center_view=False, temp=0.07, null_sim=0.45),
        })

    oracle_cache: Dict[str, List[Dict[str, Any]]] = {}
    res = evaluate_checkpoint_oracle_diag(
        args.arm,
        ckpt_path,
        chain_kin=chain_kin,
        combo_kin=combo_kin,
        oracle_cache=oracle_cache,
        device=device,
        max_clips=args.max_clips,
        dino_cfgs=dino_cfgs,
    )

    out_p = D43_DIAG_DIR / f"oracle_corr_diag_{args.arm}_seed{args.seed}.json"
    atomic_write_json(res, out_p)

    for bm in ("combination", "chain"):
        b = res["benchmarks"][bm]
        print(f"\n=== [{args.arm} | {bm}] N={b['n_clips']} | eRank={b['z_op_geom']['erank_tok']} Aniso={b['z_op_geom']['aniso']} | Null R2={b['null_global_r2']} (Anc={b['null_anchor_r2']}) | xPos mAP(Oracle)={b['xpos_map_oracle_cos']['map_pct']:.2f}% ===")
        hdr = f"{'Method':20s} | {'HybS_R2':>7s} {'HybT1':>7s} {'Anc_R2':>7s} | {'xPosR2':>7s} {'xPosAnc':>7s} | {'SrcR1/3(ag)':>12s} {'SrcX1/3(ag)':>12s} | {'GolR1/3(ag)':>12s} {'GolX1/3(ag)':>12s} | {'ConfS>G':>7s} {'pNull':>6s}"
        print(hdr)
        print("-" * len(hdr))
        for mname, m in b["methods"].items():
            ra = m["anchor_recall_hyb_top4"]["agentview"]
            print(
                f"{mname:20s} | {m['hyb_soft_r2']:7.4f} {m['hyb_t1_r2']:7.4f} {m['hyb_soft_anchor_r2']:7.4f} | "
                f"{m['xpos_beh_r2']:7.4f} {m['xpos_beh_anchor_r2']:7.4f} | "
                f"{ra['src_r1_pct']:5.1f}/{ra['src_r3_pct']:5.1f}% {ra['src_r1_xpos_pct']:5.1f}/{ra['src_r3_xpos_pct']:5.1f}% | "
                f"{ra['goal_r1_pct']:5.1f}/{ra['goal_r3_pct']:5.1f}% {ra['goal_r1_xpos_pct']:5.1f}/{ra['goal_r3_xpos_pct']:5.1f}% | "
                f"{ra['role_conf_src_to_goal_pct']:6.1f}% {m['corr_stats']['corr_null_mass']:6.3f}"
            )
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
