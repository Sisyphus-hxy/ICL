#!/usr/bin/env python3
"""D6.2 Phase 0.4: Compare Pairing Strategies & Evaluate Candidate Pool Headroom.

Compares 5 pairing families across 3 candidate pool regimes (`S5-only u in {1,2}`,
`Val u=4`, `Test Unseen-10 u=49` matching V100 scale), with STRICT anti-leakage auditing:
  1. `same_task_random` (identical to `actual_s5` cross pairing inside S5): Uniform over `d != q`.
  2. `visual_layout_sim` (STRICTLY LEAK-FREE, causal t=0):
       - `visual_dino_v0_top1` / `visual_dino_v0_soft`: Raw DINOv2 4x4 frame-0 patch cosine.
       - `visual_d3_zctx0_top1`: Frozen D3 chunk-0 static `z_ctx` cosine.
       - `diag_phys_layout_top1` (DIAGNOSTIC): Exact initial 3D physical layout distance.
  3. `causal_step_behavior_sim` (STRICTLY LEAK-FREE, ZERO GT timing, ZERO Query future frames):
       - `causal_step_obs_dino_top1`: At Query's actual pre-release step `k` (using ONLY current
         2-frame `obs_4x4(q, k)` = `[k-1, k]`, zero future frames), match best-aligned demo frame.
       - `causal_step_prefix_d3_top1`: At Query's actual step `k` (using ONLY causal past chunks
         `0..m_q` with zero future frames and zero GT timing), match demo chunks `0..min(m_q, M_d-1)`.
       - `causal_early_prefix_d3_top1`: Episode-level strictly early prefix (first 2 chunks = 1.6s,
         zero GT timing).
  4. `diag_full_video_behavior_sim` (DIAGNOSTIC UPPER BOUND ONLY — uses full Query video,
     DISALLOWED for training because it peeks at Query future frames):
       - `diag_full_d3_zop_top1`: Phase-aligned frozen D3 `z_op` cosine.
       - `diag_full_d3_full_top1`: Phase-aligned frozen D3 `[z_ctx, z_op]` cosine.
       - `diag_full_d3_router_top1`: Frozen D3 EMA Cell-Router cosine.
  5. `oracle_phys_sim` (STRICTLY DIAGNOSTIC ONLY):
       - `oracle_core8_top1` / `oracle_core8_soft`: Joint standardized Core-8 physical distance.
       - `oracle_single_attr_ceiling`: Single-attribute Oracle upper bound.

Reports exact unbiased `r_wt_exact = 1 - MSE / (2 * sigma_W^2)`, `R2_tr_wt = 1 - MSE / sigma_W^2`,
`MAE reduction % vs random`, AND outlier-robust `Median AE reduction % vs random`.
"""

from __future__ import annotations

import json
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
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import CHUNK_FRAMES_S4, CTX_DIM, DINOV2_P4X4_CACHE_DIR, TEMPORAL_STRIDE_S4
from exp_d.d6_1.diag4_reuse_pairing import _load_reuse_model_ema
from exp_d.d6_2 import D3_CHUNK_CACHE, D62_GT_DIR, D62_PHASE0_DIR, ensure_dirs
from exp_d.d6_2.phase0_pairing_compat import CORE8_ATTRS, TRAJ_ATTRS, _layout_vec, _unbiased_within_task_var

EVAL_SCALARS = CORE8_ATTRS + [
    "ep_t_grasp_s",
    "ep_t_rel_abs_s",
    "ep_carry_peak_dz_cm",
    "ep_xy_approach_dx_cm",
    "ep_xy_approach_dy_cm",
]


def _resample_torch_seq(x: torch.Tensor, n_pts: int = 10) -> torch.Tensor:
    L = int(x.shape[0])
    rest = x.shape[1:]
    flat = x.reshape(L, -1).transpose(0, 1).unsqueeze(0)
    out = F.interpolate(flat, size=n_pts, mode="linear", align_corners=(L > 1))
    return out.squeeze(0).transpose(0, 1).reshape((n_pts,) + rest)


def _cosine_vec_matrix(vecs: np.ndarray) -> np.ndarray:
    v = vecs.astype(np.float32)
    vn = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)
    return (vn @ vn.T).astype(np.float64)


def _mean_patch_cosine_matrix(feats: np.ndarray) -> np.ndarray:
    f = feats.astype(np.float32)
    f = f / (np.linalg.norm(f, axis=-1, keepdims=True) + 1e-8)
    return (np.einsum("npd,mpd->nm", f, f) / float(f.shape[1])).astype(np.float64)


@torch.inference_mode()
def _load_d3_router_keys(
    chunk_latents: torch.Tensor,
    ep_chunk_spans: Dict[int, Tuple[int, int]],
    gids: List[int],
    device: torch.device,
) -> Dict[int, np.ndarray]:
    m = _load_reuse_model_ema("d3_cell_reuse", device=device)
    rm = m.reuse_module
    out: Dict[int, np.ndarray] = {}
    for gid in gids:
        off, M = ep_chunk_spans[gid]
        z_op = chunk_latents[off : off + M, :, CTX_DIM:].float().to(device)
        if hasattr(rm, "cell_q_proj") and hasattr(rm, "cell_k_proj"):
            qf = F.normalize(rm.cell_q_proj(z_op), dim=-1, eps=1e-6)
            kf = F.normalize(rm.cell_k_proj(z_op), dim=-1, eps=1e-6)
            feat = F.normalize(0.5 * (qf + kf), dim=-1, eps=1e-6)
        elif hasattr(rm, "q_proj") and hasattr(rm, "k_proj"):
            qf = F.normalize(rm.q_proj(z_op), dim=-1, eps=1e-6)
            kf = F.normalize(rm.k_proj(z_op), dim=-1, eps=1e-6)
            feat = F.normalize(0.5 * (qf + kf), dim=-1, eps=1e-6)
        else:
            feat = F.normalize(z_op, dim=-1, eps=1e-6)
        rs = _resample_torch_seq(feat.mean(dim=1), 10)
        out[gid] = rs.reshape(-1).cpu().numpy().astype(np.float32)
    del m
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _evaluate_pool(
    pool_name: str,
    pool_gids: List[int],
    gt_all: Dict[int, Dict[str, Any]],
    s4_feats_cpu: torch.Tensor,
    loc_gid: Dict[int, Tuple[int, int]],
    chunk_latents_cpu: torch.Tensor,
    ep_chunk_spans: Dict[int, Tuple[int, int]],
    router_vecs: Dict[int, np.ndarray],
) -> Dict[str, Any]:
    by_task: Dict[str, List[int]] = defaultdict(list)
    for g in sorted(pool_gids):
        by_task[gt_all[g]["task"]].append(g)

    sub_filters = {
        "all": None,
        "bib": lambda g: bool(gt_all[g]["is_bib"]),
        "non_bib": lambda g: not bool(gt_all[g]["is_bib"]),
    }
    sigma_w2: Dict[str, Dict[str, float]] = {sub: {} for sub in sub_filters}
    sigma_w2_traj: Dict[str, Dict[str, float]] = {sub: {} for sub in sub_filters}
    for sub, filt in sub_filters.items():
        for k in EVAL_SCALARS:
            sigma_w2[sub][k] = _unbiased_within_task_var(by_task, lambda g, kk=k: gt_all[g][kk], filt)
        for k in TRAJ_ATTRS:
            sigma_w2_traj[sub][k] = _unbiased_within_task_var(by_task, lambda g, kk=k: gt_all[g][kk], filt)

    core8_std = np.array([max(np.sqrt(sigma_w2["all"][k]), 1e-6) for k in CORE8_ATTRS], dtype=np.float64)

    # Precompute episode features (all strictly indexed by gid)
    v0_map: Dict[int, np.ndarray] = {}
    zctx0_map: Dict[int, np.ndarray] = {}
    early2_d3_map: Dict[int, np.ndarray] = {}
    s4_mean_seq: Dict[int, np.ndarray] = {}     # (L_s4, 768) normalized per-frame mean visual feature
    d3_mean_seq: Dict[int, np.ndarray] = {}     # (M, 768) normalized per-chunk mean D3 feature
    full_d3_zop: Dict[int, np.ndarray] = {}
    full_d3_all: Dict[int, np.ndarray] = {}
    phys_layout: Dict[int, np.ndarray] = {}
    phys_core8: Dict[int, np.ndarray] = {}

    for g in pool_gids:
        ep = gt_all[g]
        off_s4, len_s4 = loc_gid[g]
        s4 = s4_feats_cpu[off_s4 : off_s4 + len_s4].float()  # (L, 2, 16, 768)
        v0_map[g] = s4[0].reshape(32, -1).numpy()
        sf = s4.mean(dim=(1, 2)).numpy()  # (L, 768)
        sf = sf / (np.linalg.norm(sf, axis=-1, keepdims=True) + 1e-8)
        s4_mean_seq[g] = sf.astype(np.float32)

        c_off, M = ep_chunk_spans[g]
        zc = chunk_latents_cpu[c_off : c_off + M].float()  # (M, 32, 768)
        zctx0_map[g] = zc[0, :, :CTX_DIM].numpy()
        # Early 2 chunks (first 1.6s, fixed window, ZERO GT timing)
        e2 = zc[: min(2, M)].mean(dim=1)
        if e2.shape[0] < 2:
            e2 = torch.cat([e2, e2], dim=0)
        early2_d3_map[g] = e2.reshape(-1).numpy()

        dm = zc.mean(dim=1).numpy()  # (M, 768)
        dm = dm / (np.linalg.norm(dm, axis=-1, keepdims=True) + 1e-8)
        d3_mean_seq[g] = dm.astype(np.float32)

        full_d3_zop[g] = _resample_torch_seq(zc[:, :, CTX_DIM:].mean(dim=1), 10).reshape(-1).numpy()
        full_d3_all[g] = _resample_torch_seq(zc.mean(dim=1), 10).reshape(-1).numpy()

        phys_layout[g] = _layout_vec(ep)
        phys_core8[g] = np.array([ep[k] for k in CORE8_ATTRS], dtype=np.float64)

    strategy_names = [
        "same_task_random",
        "visual_dino_v0_top1",
        "visual_dino_v0_soft",
        "visual_d3_zctx0_top1",
        "causal_early2_d3_top1",
        "causal_step_obs_dino_top1",      # Step-conditional: current obs_4x4(q, k) -> max_t cos(obs_q, demo_t), ZERO future frames!
        "causal_step_prefix_d3_top1",     # Step-conditional: past chunks q[0..m] -> demo[0..m], ZERO future frames, ZERO GT timing!
        "diag_full_d3_zop_top1",
        "diag_full_d3_full_top1",
        "diag_full_d3_router_top1",
        "diag_phys_layout_top1",
        "oracle_core8_top1",
        "oracle_core8_soft",
    ]
    strat_pairs: Dict[str, List[Tuple[int, int, float]]] = {s: [] for s in strategy_names}
    per_attr_oracle_pairs: Dict[str, List[Tuple[int, int, float]]] = {k: [] for k in EVAL_SCALARS}

    for t, gids in sorted(by_task.items()):
        n_t = len(gids)
        if n_t < 2:
            continue

        S_v0 = _mean_patch_cosine_matrix(np.stack([v0_map[g] for g in gids], axis=0))
        S_zctx0 = _mean_patch_cosine_matrix(np.stack([zctx0_map[g] for g in gids], axis=0))
        S_early2 = _cosine_vec_matrix(np.stack([early2_d3_map[g] for g in gids], axis=0))
        S_full_zop = _cosine_vec_matrix(np.stack([full_d3_zop[g] for g in gids], axis=0))
        S_full_all = _cosine_vec_matrix(np.stack([full_d3_all[g] for g in gids], axis=0))
        S_router = _cosine_vec_matrix(np.stack([router_vecs[g] for g in gids], axis=0))

        L_mat = np.stack([phys_layout[g] for g in gids], axis=0)
        S_layout = -np.linalg.norm(L_mat[:, None, :] - L_mat[None, :, :], axis=-1)

        C8_mat = np.stack([phys_core8[g] for g in gids], axis=0) / core8_std[None, :]
        S_core8 = -np.linalg.norm(C8_mat[:, None, :] - C8_mat[None, :, :], axis=-1)

        def _add_top1(sname: str, S: np.ndarray) -> None:
            for i in range(n_t):
                scores = S[i].copy()
                scores[i] = -1e18
                strat_pairs[sname].append((gids[i], gids[int(np.argmax(scores))], 1.0))

        def _add_soft(sname: str, S: np.ndarray, mix_rand: float = 0.25, temp_z: float = 0.5) -> None:
            for i in range(n_t):
                others = [j for j in range(n_t) if j != i]
                vals = np.array([S[i, j] for j in others], dtype=np.float64)
                if len(others) == 1 or np.std(vals) < 1e-12:
                    probs = np.ones(len(others), dtype=np.float64) / len(others)
                else:
                    z = (vals - vals.mean()) / (vals.std() + 1e-8)
                    logits = z / temp_z
                    logits -= logits.max()
                    p_soft = np.exp(logits)
                    p_soft /= p_soft.sum()
                    probs = (1.0 - mix_rand) * p_soft + mix_rand / len(others)
                for j, pw in zip(others, probs):
                    strat_pairs[sname].append((gids[i], gids[j], float(pw)))

        # Random
        for i in range(n_t):
            u = n_t - 1
            for j in range(n_t):
                if i != j:
                    strat_pairs["same_task_random"].append((gids[i], gids[j], 1.0 / u))

        _add_top1("visual_dino_v0_top1", S_v0)
        _add_soft("visual_dino_v0_soft", S_v0, mix_rand=0.25, temp_z=0.5)
        _add_top1("visual_d3_zctx0_top1", S_zctx0)
        _add_top1("causal_early2_d3_top1", S_early2)
        _add_top1("diag_full_d3_zop_top1", S_full_zop)
        _add_top1("diag_full_d3_full_top1", S_full_all)
        _add_top1("diag_full_d3_router_top1", S_router)
        _add_top1("diag_phys_layout_top1", S_layout)
        _add_top1("oracle_core8_top1", S_core8)
        _add_soft("oracle_core8_soft", S_core8, mix_rand=0.25, temp_z=0.5)

        # Strictly step-causal pairing (ZERO GT timing, ZERO future Query frames!)
        # Evaluated at EVERY query chunk step m in [0..M_q-1] and aggregated uniformly over query steps!
        # Wait: to test specifically whether causal obs/prefix BEFORE release helps match release execution,
        # we evaluate at every causal query step m in [0 .. M_q-1] (uniformly over training steps k = 4*m).
        # Specifically:
        #   - `causal_step_obs_dino_top1`: given ONLY current frame s4[k] of Query, pick donor d maximizing
        #     max_{t in d} cos(s4_q[k], s4_d[t]) (or cos at same absolute step k). Zero future frames!
        #   - `causal_step_prefix_d3_top1`: given ONLY past D3 chunks q[0..m] (strictly <= current step m),
        #     compare against demo prefix d[0..m] (clamped to M_d-1) at the SAME elapsed time index!
        for i, qg in enumerate(gids):
            qs4 = s4_mean_seq[qg]  # (Lq, 768)
            qd3 = d3_mean_seq[qg]  # (Mq, 768)
            Mq = len(qd3)
            # Sample 1 representative step per chunk m in [0..Mq-1] (exact training step distribution!)
            w_step = 1.0 / float(Mq)
            for m_step in range(Mq):
                k_step = min(m_step * CHUNK_FRAMES_S4, len(qs4) - 1)
                q_obs_vec = qs4[k_step]  # (768,) strictly current frame!
                best_obs_d, best_obs_s = -1, -1e18
                best_pre_d, best_pre_s = -1, -1e18
                q_pref = qd3[: m_step + 1]  # (m_step+1, 768), strictly past+current!
                for j, dg in enumerate(gids):
                    if j == i:
                        continue
                    # 1) Current obs matched to best demo frame
                    sc_obs = float((s4_mean_seq[dg] @ q_obs_vec).max())
                    if sc_obs > best_obs_s:
                        best_obs_s = sc_obs
                        best_obs_d = dg
                    # 2) Causal elapsed-time prefix matched to demo prefix [0..m_step] (clamped)
                    dd3 = d3_mean_seq[dg]
                    idx_d = np.minimum(np.arange(m_step + 1), len(dd3) - 1)
                    sc_pre = float(np.mean(np.sum(q_pref * dd3[idx_d], axis=-1)))
                    if sc_pre > best_pre_s:
                        best_pre_s = sc_pre
                        best_pre_d = dg
                strat_pairs["causal_step_obs_dino_top1"].append((qg, best_obs_d, w_step))
                strat_pairs["causal_step_prefix_d3_top1"].append((qg, best_pre_d, w_step))

        # Single-attribute Oracle ceiling
        for k in EVAL_SCALARS:
            vals = np.array([gt_all[g][k] for g in gids], dtype=np.float64)
            D_k = np.abs(vals[:, None] - vals[None, :])
            for i in range(n_t):
                dk = D_k[i].copy()
                dk[i] = 1e18
                per_attr_oracle_pairs[k].append((gids[i], gids[int(np.argmin(dk))], 1.0))

    def _eval_triples(
        triples: List[Tuple[int, int, float]],
        sub: str,
        only_u2: bool = False,
        rand_mae_ref: Optional[Dict[str, float]] = None,
        rand_med_ref: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        sel = []
        for q, d, w in triples:
            is_b = gt_all[q]["is_bib"]
            if sub == "bib" and not is_b:
                continue
            if sub == "non_bib" and is_b:
                continue
            if only_u2 and len(by_task[gt_all[q]["task"]]) < 3:
                continue
            sel.append((q, d, w))
        if not sel:
            return {"n_queries": 0}
        qs = [x[0] for x in sel]
        ds = [x[1] for x in sel]
        ws = np.array([x[2] for x in sel], dtype=np.float64)
        wn = ws / np.sum(ws)
        n_q = len(set(qs))

        d_rel_xy = np.array(
            [float(np.linalg.norm(gt_all[q]["init_rel_xyz_cm"][:2] - gt_all[d]["init_rel_xyz_cm"][:2])) for q, d in zip(qs, ds)],
            dtype=np.float64,
        )

        if only_u2:
            sub_by_t = {t: gs for t, gs in by_task.items() if len(gs) >= 3}
            sw2_use = {
                k: _unbiased_within_task_var(sub_by_t, lambda g, kk=k: gt_all[g][kk], sub_filters[sub])
                for k in EVAL_SCALARS
            }
            sw2_tr_use = {
                k: _unbiased_within_task_var(sub_by_t, lambda g, kk=k: gt_all[g][kk], sub_filters[sub])
                for k in TRAJ_ATTRS
            }
        else:
            sw2_use = sigma_w2[sub]
            sw2_tr_use = sigma_w2_traj[sub]

        scalars: Dict[str, Dict[str, float]] = {}
        for k in EVAL_SCALARS:
            yq = np.array([gt_all[q][k] for q in qs], dtype=np.float64)
            yd = np.array([gt_all[d][k] for d in ds], dtype=np.float64)
            adiff = np.abs(yq - yd)
            mae = float(np.sum(wn * adiff))
            # Weighted median absolute error (outlier-robust!)
            ord_i = np.argsort(adiff)
            cdf = np.cumsum(wn[ord_i])
            med_ae = float(adiff[ord_i[np.searchsorted(cdf, 0.5)]])
            mse = float(np.sum(wn * (adiff ** 2)))
            sw2 = max(sw2_use[k], 1e-12)
            entry = {
                "mae": round(mae, 4),
                "med_ae": round(med_ae, 4),
                "r_wt_exact": round(1.0 - mse / (2.0 * sw2), 4),
                "r2_tr_wt": round(1.0 - mse / sw2, 4),
            }
            if rand_mae_ref is not None and rand_mae_ref[k] > 1e-12:
                entry["mae_red_pct"] = round(100.0 * (1.0 - mae / rand_mae_ref[k]), 2)
            if rand_med_ref is not None and rand_med_ref[k] > 1e-12:
                entry["med_ae_red_pct"] = round(100.0 * (1.0 - med_ae / rand_med_ref[k]), 2)
            scalars[k] = entry

        trajs: Dict[str, Dict[str, float]] = {}
        for k in ("traj_carry_rel_cm", "traj_pre_rel_cm", "traj_pre_rel_vz_cms", "traj_approach_ee_src_cm"):
            tq = np.stack([gt_all[q][k] for q in qs], axis=0).astype(np.float64)
            td = np.stack([gt_all[d][k] for d in ds], axis=0).astype(np.float64)
            diff = (tq - td).reshape(len(qs), -1)
            mse_tot = float(np.sum(wn[:, None] * (diff ** 2)))
            sw2 = max(sw2_tr_use[k], 1e-12)
            mae = (
                float(np.sum(wn * np.linalg.norm(tq - td, axis=-1).mean(axis=-1)))
                if (tq.ndim == 3 and tq.shape[2] == 3)
                else float(np.sum(wn * np.abs(diff).mean(axis=-1)))
            )
            trajs[k] = {
                "mae": round(mae, 4),
                "r_wt_exact": round(1.0 - mse_tot / (2.0 * sw2), 4),
                "r2_tr_wt": round(1.0 - mse_tot / sw2, 4),
            }

        return {
            "n_queries": int(n_q),
            "delta_init_rel_xy_cm": round(float(np.sum(wn * d_rel_xy)), 3),
            "core8_r_wt_exact": round(float(np.mean([scalars[k]["r_wt_exact"] for k in CORE8_ATTRS])), 4),
            "core8_r2_tr_wt": round(float(np.mean([scalars[k]["r2_tr_wt"] for k in CORE8_ATTRS])), 4),
            "core8_mae_red_pct": round(
                float(np.mean([scalars[k]["mae_red_pct"] for k in CORE8_ATTRS if "mae_red_pct" in scalars[k]]))
                if rand_mae_ref is not None
                else 0.0,
                2,
            ),
            "core8_med_ae_red_pct": round(
                float(np.mean([scalars[k]["med_ae_red_pct"] for k in CORE8_ATTRS if "med_ae_red_pct" in scalars[k]]))
                if rand_med_ref is not None
                else 0.0,
                2,
            ),
            "scalars": scalars,
            "trajectories": trajs,
        }

    subsets = [("all", False), ("bib", False), ("non_bib", False)]
    if pool_name == "s5_train":
        subsets.append(("all_u2_only", True))

    results: Dict[str, Any] = {
        "pool_name": pool_name,
        "num_episodes": len(pool_gids),
        "num_tasks": len(by_task),
        "u_mean": round(float(np.mean([len(by_task[gt_all[g]["task"]]) - 1 for g in pool_gids])), 4),
        "subsets": {},
    }

    for sub_label, u2_flag in subsets:
        sub_key = "all" if sub_label == "all_u2_only" else sub_label
        rand_res = _eval_triples(strat_pairs["same_task_random"], sub_key, only_u2=u2_flag)
        rand_mae_ref = {k: rand_res["scalars"][k]["mae"] for k in EVAL_SCALARS}
        rand_med_ref = {k: rand_res["scalars"][k]["med_ae"] for k in EVAL_SCALARS}
        sub_out: Dict[str, Any] = {"same_task_random": rand_res}
        for sname in strategy_names:
            if sname == "same_task_random":
                continue
            sub_out[sname] = _eval_triples(
                strat_pairs[sname], sub_key, only_u2=u2_flag, rand_mae_ref=rand_mae_ref, rand_med_ref=rand_med_ref
            )

        ceil_scalars = {}
        for k in EVAL_SCALARS:
            res_k = _eval_triples(
                per_attr_oracle_pairs[k], sub_key, only_u2=u2_flag, rand_mae_ref=rand_mae_ref, rand_med_ref=rand_med_ref
            )
            ceil_scalars[k] = res_k["scalars"][k]
        sub_out["oracle_single_attr_ceiling"] = {
            "core8_r_wt_exact": round(float(np.mean([ceil_scalars[k]["r_wt_exact"] for k in CORE8_ATTRS])), 4),
            "core8_r2_tr_wt": round(float(np.mean([ceil_scalars[k]["r2_tr_wt"] for k in CORE8_ATTRS])), 4),
            "core8_mae_red_pct": round(float(np.mean([ceil_scalars[k]["mae_red_pct"] for k in CORE8_ATTRS])), 2),
            "core8_med_ae_red_pct": round(float(np.mean([ceil_scalars[k]["med_ae_red_pct"] for k in CORE8_ATTRS])), 2),
            "scalars": ceil_scalars,
        }
        results["subsets"][sub_label] = sub_out

    return results


def main() -> None:
    ensure_dirs()
    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
        gt_all: Dict[int, Dict[str, Any]] = pickle.load(f)

    all_gids = sorted(gt_all.keys())
    idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    s4_feats_cpu, loc_gid = idx.load_episodes_to_gpu(all_gids, device=torch.device("cpu"))

    cc = torch.load(D3_CHUNK_CACHE, map_location="cpu", weights_only=False)
    chunk_latents_cpu = cc["chunk_latents"]
    ep_chunk_spans = cc["ep_chunk_spans"]
    del cc

    router_vecs = _load_d3_router_keys(chunk_latents_cpu, ep_chunk_spans, all_gids, device=device)

    pools = {
        "s5_train": [g for g in all_gids if gt_all[g]["split"] == "train"],
        "val_u4": [g for g in all_gids if gt_all[g]["split"] == "val"],
        "test_u49": [g for g in all_gids if gt_all[g]["split"] == "test"],
    }

    report: Dict[str, Any] = {"pools": {}}
    for pname, pgids in pools.items():
        report["pools"][pname] = _evaluate_pool(
            pname, pgids, gt_all, s4_feats_cpu, loc_gid, chunk_latents_cpu, ep_chunk_spans, router_vecs
        )

    report["elapsed_sec"] = round(time.monotonic() - t0, 2)
    out_path = D62_PHASE0_DIR / "phase0_4_pairing_strategies.json"
    atomic_write_json(report, out_path)
    print(f"[D6.2 Phase 0.4 DONE] Saved -> {out_path} ({report['elapsed_sec']}s)\n", flush=True)

    for pname in ("s5_train", "val_u4", "test_u49"):
        pr = report["pools"][pname]
        print(f"=== Pool: {pname} (N={pr['num_episodes']}, tasks={pr['num_tasks']}, mean u={pr['u_mean']}) ===", flush=True)
        for sub in ("all", "bib", "non_bib") + (("all_u2_only",) if pname == "s5_train" else ()):
            print(f"  [{sub}]", flush=True)
            sd = pr["subsets"][sub]
            for sname in [
                "same_task_random",
                "visual_dino_v0_top1",
                "visual_dino_v0_soft",
                "visual_d3_zctx0_top1",
                "causal_early2_d3_top1",
                "causal_step_obs_dino_top1",
                "causal_step_prefix_d3_top1",
                "diag_full_d3_zop_top1",
                "diag_full_d3_full_top1",
                "diag_full_d3_router_top1",
                "diag_phys_layout_top1",
                "oracle_core8_top1",
                "oracle_single_attr_ceiling",
            ]:
                if sname not in sd:
                    continue
                v = sd[sname]
                drel = v.get("delta_init_rel_xy_cm", float("nan"))
                print(
                    f"    {sname:28s} | d_rel={drel:5.2f}cm | "
                    f"r_wt={v['core8_r_wt_exact']:+.4f} | R2_tr={v['core8_r2_tr_wt']:+.4f} | "
                    f"MAEred={v['core8_mae_red_pct']:+6.2f}% | MedAEred={v['core8_med_ae_red_pct']:+6.2f}%",
                    flush=True,
                )


if __name__ == "__main__":
    main()
