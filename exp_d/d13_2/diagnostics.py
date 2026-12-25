#!/usr/bin/env python3
"""D13.2 Phase 3 — Comprehensive Training Health, Cross-Domain Reuse & Frozen Representation Diagnostics.

Stages:
  1. `cross_domain_reuse` : CORE cross-domain reuse audit on held-out Mixed Validation Pool (B=256 x 4):
       - 4-direction Top-1, Top-K(16), and routing weight mass (`L<-L`, `L<-D`, `D<-L`, `D<-D`)
         plus ratio vs natural candidate-pool prior (128/255 = 50.20%).
       - Domain self-clustering / abandonment check (Router q/k domain AUROC, cosine gap, abandonment flag).
       - Per-direction Reuse R², GainNull, GainRandom, positive-gain query & single-donor fractions.
       - Router baseline comparison: Original Router vs Random vs Same-Camera Router vs Oracle
         (`Oracle_All`, `Oracle_SameDomain`, `Oracle_CrossDomain`).
       - Equal-candidate-count offline control (fixed M=127 clips = 1,016 cells):
         `InDomain-127` vs `Mixed-127 (64+63)` vs `CrossDomain-127` vs `Full-255`.
       - Frozen offline donor interventions on B & D (plus A/C control):
         `Remove_CrossDomain`, `Remove_SameDomain`, `Shuffle_CrossDomain`, `Shuffle_All`.
  2. `gt_coverage` : Active-cell cam0/cam1 distribution, 4x4 spatial heatmaps (LIBERO + DROID),
       and INDEPENDENT PHYSICAL GT coverage of gripper (`ee`), manipulated object (`src`),
       and goal region (`goal`) via `LiberoEpisodeOracle` (strictly offline diagnostics!).
  3. `repr_and_probes` : Pre-gate vs Post-gate representation geometry (`std`, `SV_eRank`, `EV_eRank`,
       `aniso`, CKA, bidirectional Ridge), D6.1 physical generalization, D6.3 SwitchScore,
       and Pre/Post-Gate per-cell (all 32 cells!) + Top-8 + Bot-24 + Rand-8 physical probes.
  4. `robolab_and_cross_domain` : RoboLab static object/target discrimination (incl. same-scene CF pairs),
       stage probe, motion probe; Cross-domain behavior retrieval (LIBERO <-> RoboLab stage/motion/grip);
       LIBERO <-> DROID domain alignment & linear probe AUROC; DROID cross-view `(L,W) vs (R,W)`
       and strict zero-shared-wrist `(L,0) vs (R,0)` consistency.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DEFAULT_SEED,
    DINO_DIM,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
)
from exp_d.d2.model import make_static_twin_p4x4
from exp_d.d3 import BG_SALIENCY_FLOOR, CELL_TOP_K_DONORS, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import compute_self_supervised_saliency
from exp_d.d4_3.oracle import LiberoEpisodeOracle
from exp_d.d6_1 import D61_DIAG1_DIR, D61_GT_DIR
import exp_d.d6_1.diag1_encoder_probe as d61_p1
import exp_d.d6_3 as d63_pkg
import exp_d.d6_3.part1_cross_task_reuse as d63_p1
import exp_d.d6_3.part2_stage_switching as d63_p2
import exp_d.d6_3.routing_engine as d63_re
from exp_d.d7.eval_d63_diag import _audit_xloc_vs_sameloc_routing
from exp_d.d12.phase0_audit import heldout_ridge_bidirectional, linear_cka
from exp_d.d13.eval_diagnostics import _build_lightweight_val_packs, _eval_droid_cross_view_consistency
from exp_d.d13.model import compute_router_coverage_stats

from exp_d.d13_2 import (
    ALL_TEN_MODELS,
    D13_2_DIAG_DIR,
    D13_2_FIGURES_DIR,
    D13_2_VARIANTS,
    D13_2_VARIANT_SPECS,
    D13_ROBOLAB_CACHE_DIR,
    DINO_TOP_K_CAM0,
    DINO_TOP_K_CAM1,
    DOMAIN_DROID,
    DOMAIN_LIBERO,
    HISTORICAL_FIVE_MODELS,
    LIBERO_P4X4_CACHE_DIR,
    LIBERO_S4_CACHE_DIR,
    PRETRAIN_BATCH_SIZE,
    ensure_dirs,
    resolve_model_artifacts,
    robolab_chunk_cache_path,
)
from exp_d.d13_2.model import (
    D13_2MultiSourceModel,
    compute_active_cell_stats_from_mask,
    compute_dino_motion_saliency,
    compute_token_geom_full,
    detrend_2d_spatial_position,
    load_d13_2_frozen_encoder,
    sdpa_cudnn_context,
)

SHARED_ROBOLAB_BANK = D13_ROBOLAB_CACHE_DIR / "robolab_p4x4_s3_bank.pt"


def _load_full_d13_2_model_ema(full_ckpt: Path, device: torch.device) -> D13_2MultiSourceModel:
    pl = torch.load(full_ckpt, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    model = D13_2MultiSourceModel(
        active_cell_reuse=bool(cfg.get("active_cell_reuse", True)),
        routing_scope=str(cfg.get("routing_scope", "global")),
        saliency_mode=str(cfg.get("saliency_mode", "e0_native")),
        top_k_active_cells=int(cfg.get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        top_k_donors=int(cfg.get("top_k_donors", CELL_TOP_K_DONORS)),
        y_rms_mode=str(cfg.get("y_rms_mode", "per_domain")),
    ).to(device)
    model.load_state_dict(pl["model"], strict=True)
    if "ema" in pl:
        tr_params = [p for p in model.parameters() if p.requires_grad]
        for p, sh in zip(tr_params, pl["ema"]["shadow_params"]):
            p.data.copy_(sh.to(device=device, dtype=p.dtype))
    model.eval()
    return model


def _build_mixed_val_from_packs(val_packs: Dict[str, Dict[str, torch.Tensor]], n_per_domain: int = 512) -> Dict[str, torch.Tensor]:
    ch = val_packs["libero_chain"]
    co = val_packs["libero_combination"]
    dr = val_packs["droid"]
    n_ch = min(n_per_domain // 2, int(ch["clip_curr"].shape[0]))
    n_co = min(n_per_domain - n_ch, int(co["clip_curr"].shape[0]))
    n_use = min(n_ch + n_co, int(dr["clip_curr"].shape[0]))

    cc_l = torch.cat([ch["clip_curr"][:n_ch], co["clip_curr"][:n_co]], dim=0)[:n_use]
    cf_l = torch.cat([ch["clip_fut"][:n_ch], co["clip_fut"][:n_co]], dim=0)[:n_use]
    ep_l = torch.cat([ch["ep_ids"][:n_ch], co["ep_ids"][:n_co]], dim=0)[:n_use]
    cc_d = dr["clip_curr"][:n_use]
    cf_d = dr["clip_fut"][:n_use]
    ep_d = dr["ep_ids"][:n_use]

    N = 2 * n_use
    cc = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, DINO_DIM), dtype=cc_l.dtype)
    cf = torch.empty_like(cc)
    ep = torch.empty((N,), dtype=torch.long)
    dom = torch.empty((N,), dtype=torch.long)
    cc[0::2], cc[1::2] = cc_l, cc_d
    cf[0::2], cf[1::2] = cf_l, cf_d
    ep[0::2], ep[1::2] = ep_l, ep_d
    dom[0::2] = DOMAIN_LIBERO
    dom[1::2] = DOMAIN_DROID
    return {"clip_curr": cc, "clip_fut": cf, "ep_ids": ep, "domain_ids": dom}


# ===========================================================================
# Stage 1: Core Cross-Domain Reuse Diagnostics (4-Dir, Baselines, Equal-Pool, Interventions)
# ===========================================================================

@torch.inference_mode()
def run_cross_domain_reuse_stage(
    models: List[str],
    seed: int,
    device: torch.device,
    *,
    droid_cache_dir: Optional[Path] = None,
) -> Path:
    out_dir = D13_2_DIAG_DIR / "cross_domain_reuse"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"d13_2_cross_domain_reuse_s{seed}.json"
    t0 = time.monotonic()

    val_packs = _build_lightweight_val_packs(droid_cache_dir=droid_cache_dir, val_clips=512)
    mixed = _build_mixed_val_from_packs(val_packs, n_per_domain=512)  # 1,024 clips = 4 x B=256 (128 L + 128 D)
    cc_all = mixed["clip_curr"].to(device).float()
    cf_all = mixed["clip_fut"].to(device).float()
    ep_all = mixed["ep_ids"].to(device)
    dom_all = mixed["domain_ids"].to(device)
    N_tot = int(cc_all.shape[0])
    mb_size = PRETRAIN_BATCH_SIZE  # 256 (exact training pool: 128 LIBERO + 128 DROID)
    n_mbs = N_tot // mb_size

    results: Dict[str, Any] = {
        "seed": int(seed),
        "n_clips_total": N_tot,
        "pool_clips_per_mb": mb_size,
        "n_minibatches": n_mbs,
        "natural_prior_cross_domain_frac": round(128.0 / 255.0, 5),
        "natural_prior_same_domain_frac": round(127.0 / 255.0, 5),
        "models": {},
    }

    reuse_models = [m for m in models if m in D13_2_VARIANT_SPECS and D13_2_VARIANT_SPECS[m]["reuse_active"]]
    for mk in reuse_models:
        art = resolve_model_artifacts(mk, seed=seed)
        full_ckpt = Path(art["full_ckpt"])
        if not full_ckpt.is_file():
            print(f"[Diag:CrossDomReuse] Skipping {mk}: missing {full_ckpt}", flush=True)
            continue

        ta = time.monotonic()
        model = _load_full_d13_2_model_ema(full_ckpt, device=device)
        rm = model.reuse_module
        scope = model.routing_scope
        rng = np.random.default_rng(13200 + seed)

        def _eval_pred_metrics(pred: torch.Tensor, tgt: torch.Tensor, dom_c: torch.Tensor, l_null_v: torch.Tensor, l_rand_v: torch.Tensor) -> Dict[str, float]:
            lv = rm.per_cell_pred_loss(pred, tgt)
            mse_v = (pred - tgt).square().mean(dim=-1)
            m_l = dom_c == DOMAIN_LIBERO
            m_d = dom_c == DOMAIN_DROID
            tv_all = (tgt - tgt.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            tv_l = (tgt[m_l] - tgt[m_l].mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            tv_d = (tgt[m_d] - tgt[m_d].mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            return {
                "loss_all": float(lv.mean().item()),
                "loss_L": float(lv[m_l].mean().item()),
                "loss_D": float(lv[m_d].mean().item()),
                "mse_all": float(mse_v.mean().item()),
                "mse_L": float(mse_v[m_l].mean().item()),
                "mse_D": float(mse_v[m_d].mean().item()),
                "r2_all": float(1.0 - mse_v.mean().item() / tv_all.item()),
                "r2_L": float(1.0 - mse_v[m_l].mean().item() / tv_l.item()),
                "r2_D": float(1.0 - mse_v[m_d].mean().item() / tv_d.item()),
                "gain_null_all": float((l_null_v - lv).mean().item()),
                "gain_null_L": float((l_null_v[m_l] - lv[m_l]).mean().item()),
                "gain_null_D": float((l_null_v[m_d] - lv[m_d]).mean().item()),
                "gain_rand_all": float((l_rand_v - lv).mean().item()),
                "gain_rand_L": float((l_rand_v[m_l] - lv[m_l]).mean().item()),
                "gain_rand_D": float((l_rand_v[m_d] - lv[m_d]).mean().item()),
                "pos_null_frac_all": float((lv < l_null_v).float().mean().item()),
                "pos_null_frac_L": float((lv[m_l] < l_null_v[m_l]).float().mean().item()),
                "pos_null_frac_D": float((lv[m_d] < l_null_v[m_d]).float().mean().item()),
                "pos_rand_frac_all": float((lv < l_rand_v).float().mean().item()),
                "pos_rand_frac_L": float((lv[m_l] < l_rand_v[m_l]).float().mean().item()),
                "pos_rand_frac_D": float((lv[m_d] < l_rand_v[m_d]).float().mean().item()),
            }

        mb_accum: Dict[str, List[Dict[str, float]]] = {
            "routing_4dir": [],
            "router_orig": [],
            "router_same_cam": [],
            "baseline_random": [],
            "baseline_null": [],
            "dir_L_from_L": [],
            "dir_L_from_D": [],
            "dir_D_from_D": [],
            "dir_D_from_L": [],
            "oracle": [],
            "eqpool_indomain_127": [],
            "eqpool_mixed_127": [],
            "eqpool_crossdomain_127": [],
            "eqpool_full_255": [],
            "interv_remove_cross": [],
            "interv_remove_same": [],
            "interv_shuffle_cross": [],
            "interv_shuffle_all": [],
            "single_donor_pos_gain": [],
        }

        qn_all_list, kn_all_list, dom_c_all_list, ep_c_all_list = [], [], [], []

        for mb in range(n_mbs):
            s = mb * mb_size
            e = s + mb_size
            cc = cc_all[s:e]
            cf = cf_all[s:e]
            ep = ep_all[s:e]
            dom = dom_all[s:e]

            with sdpa_cudnn_context(device.type == "cuda"), torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                b_t = model.encode_local_behavior(cc)
            z_op = model.extract_z_op(b_t).float()
            anc = model.encode_e38b_anchor_signals_mixed(cc, None, cf, None, domain_ids=dom)
            ctx_b = anc["ctx_reuse"]
            tgt_b = anc["tgt_reuse"]
            gate, top_idx, _, _ = model.compute_saliency_and_cells(cc, tgt_b)

            B_s, K_act = top_idx.shape
            Q = B_s * K_act
            zr = (z_op * gate.unsqueeze(-1)).gather(1, top_idx[..., None].expand(B_s, K_act, OP_DIM)).reshape(Q, OP_DIM)
            ctx_c = ctx_b.gather(1, top_idx[..., None].expand(B_s, K_act, OP_DIM)).reshape(Q, OP_DIM)
            tgt_c = tgt_b.gather(1, top_idx[..., None].expand(B_s, K_act, OP_DIM)).reshape(Q, OP_DIM)
            cell_c = top_idx.reshape(Q)
            ep_c = ep[:, None].expand(B_s, K_act).reshape(Q)
            dom_c = dom[:, None].expand(B_s, K_act).reshape(Q)
            cam_c = cell_c // NUM_PATCHES_4X4
            sp_c = cell_c % NUM_PATCHES_4X4

            # Router projected query/key embeddings for clustering analysis
            z_det = detrend_2d_spatial_position(zr, sp_c)
            qn = F.normalize(rm.q_proj(z_det) + rm.cam_emb(cam_c), dim=-1, eps=1e-6)
            kn = F.normalize(rm.k_proj(z_det) + rm.cam_emb(cam_c), dim=-1, eps=1e-6)
            qn_all_list.append(qn.cpu().numpy())
            kn_all_list.append(kn.cpu().numpy())
            dom_c_all_list.append(dom_c.cpu().numpy())
            ep_c_all_list.append(ep_c.cpu().numpy())

            # Null prediction
            pred_null = rm.forward_pred(ctx_c, torch.zeros_like(zr), cell_c, None)
            l_null_v = rm.per_cell_pred_loss(pred_null, tgt_c)

            # Original Router (respecting model's own training routing_scope)
            W_orig, _, valid_orig, _, top1_orig, topk_orig = rm.compute_relation_weights(
                zr, zr, cell_c, cell_c, ep_c, ep_c,
                domain_query=dom_c, domain_donor=dom_c,
                routing_scope=scope, return_topk_idx=True,
            )
            assert int((ep_c == ep_c[top1_orig]).sum().item()) == 0

            # Random donor baseline (5 draws average over valid_orig)
            l_rand_acc = torch.zeros_like(l_null_v)
            pred_rand_acc = torch.zeros_like(pred_null)
            for _ in range(5):
                rs = torch.from_numpy(rng.random((Q, Q), dtype=np.float32)).to(device).masked_fill(~valid_orig, -1e9)
                _, rk = torch.topk(rs, k=CELL_TOP_K_DONORS, dim=-1)
                Wr = torch.zeros_like(W_orig).scatter_(1, rk, 1.0 / float(CELL_TOP_K_DONORS))
                pr = rm.forward_pred(ctx_c, Wr @ zr, cell_c, None)
                pred_rand_acc += pr / 5.0
                l_rand_acc += rm.per_cell_pred_loss(pr, tgt_c) / 5.0
            l_rand_v = l_rand_acc

            pred_orig = rm.forward_pred(ctx_c, W_orig @ zr, cell_c, None)
            mb_accum["router_orig"].append(_eval_pred_metrics(pred_orig, tgt_c, dom_c, l_null_v, l_rand_v))
            mb_accum["baseline_random"].append(_eval_pred_metrics(pred_rand_acc, tgt_c, dom_c, l_null_v, l_rand_v))
            mb_accum["baseline_null"].append(_eval_pred_metrics(pred_null, tgt_c, dom_c, l_null_v, l_rand_v))

            # 4-Direction routing breakdown & clustering cosines
            m_l = dom_c == DOMAIN_LIBERO
            m_d = dom_c == DOMAIN_DROID
            is_l_col = (dom_c == DOMAIN_LIBERO).float()
            is_d_col = (dom_c == DOMAIN_DROID).float()
            topk_dom = dom_c[topk_orig]
            sim_mat = qn @ kn.T
            valid_ep = ep_c[:, None] != ep_c[None, :]
            cos_LL = float(sim_mat[m_l][:, m_l][valid_ep[m_l][:, m_l]].mean().item())
            cos_LD = float(sim_mat[m_l][:, m_d].mean().item())
            cos_DL = float(sim_mat[m_d][:, m_l].mean().item())
            cos_DD = float(sim_mat[m_d][:, m_d][valid_ep[m_d][:, m_d]].mean().item())
            cov = compute_router_coverage_stats(W_orig)

            w_LL = float((W_orig[m_l] * is_l_col[None, :]).sum(dim=-1).mean().item())
            w_LD = float((W_orig[m_l] * is_d_col[None, :]).sum(dim=-1).mean().item())
            w_DD = float((W_orig[m_d] * is_d_col[None, :]).sum(dim=-1).mean().item())
            w_DL = float((W_orig[m_d] * is_l_col[None, :]).sum(dim=-1).mean().item())
            tk_LD = float((topk_dom[m_l] == DOMAIN_DROID).float().mean().item())
            tk_DL = float((topk_dom[m_d] == DOMAIN_LIBERO).float().mean().item())
            t1_LD = float((dom_c[top1_orig[m_l]] == DOMAIN_DROID).float().mean().item())
            t1_DL = float((dom_c[top1_orig[m_d]] == DOMAIN_LIBERO).float().mean().item())
            prior_x = 128.0 / 255.0

            mb_accum["routing_4dir"].append({
                "w_L_from_L": w_LL, "w_L_from_D": w_LD, "w_D_from_D": w_DD, "w_D_from_L": w_DL,
                "topk_L_from_L": 1.0 - tk_LD, "topk_L_from_D": tk_LD,
                "topk_D_from_D": 1.0 - tk_DL, "topk_D_from_L": tk_DL,
                "top1_L_from_L": 1.0 - t1_LD, "top1_L_from_D": t1_LD,
                "top1_D_from_D": 1.0 - t1_DL, "top1_D_from_L": t1_DL,
                "w_LD_over_prior": w_LD / prior_x, "w_DL_over_prior": w_DL / prior_x,
                "topk_LD_over_prior": tk_LD / prior_x, "topk_DL_over_prior": tk_DL / prior_x,
                "cos_LL": cos_LL, "cos_LD": cos_LD, "cos_DL": cos_DL, "cos_DD": cos_DD,
                "domain_clustering_cos_gap": 0.5 * (cos_LL + cos_DD) - 0.5 * (cos_LD + cos_DL),
                "w_entropy": float(-(W_orig * W_orig.clamp_min(1e-8).log()).sum(dim=-1).mean().item()),
                "w_max": float(W_orig.max(dim=-1).values.mean().item()),
                "temp": float(rm.log_temp.exp().item()),
                "same_cam_top1_frac": float((cam_c == cam_c[top1_orig]).float().mean().item()),
                "cross_pos_top1_frac": float((sp_c != sp_c[top1_orig]).float().mean().item()),
                **cov,
            })

            # Single-donor positive-gain fraction among selected Top-16 donors (by same-domain vs cross-domain!)
            # Vectorized over all Q queries x K=16 donors in chunks to keep VRAM tiny
            K_top = int(topk_orig.shape[1])
            q_idx_rep = torch.arange(Q, device=device)[:, None].expand(Q, K_top).reshape(-1)
            d_idx_rep = topk_orig.reshape(-1)
            sd_losses = []
            for cs in range(0, len(q_idx_rep), 4096):
                ce = min(cs + 4096, len(q_idx_rep))
                qi = q_idx_rep[cs:ce]
                di = d_idx_rep[cs:ce]
                p_sd = rm.forward_pred(ctx_c[qi], zr[di], cell_c[qi], None)
                sd_losses.append(rm.per_cell_pred_loss(p_sd, tgt_c[qi]))
            sd_loss = torch.cat(sd_losses, dim=0).reshape(Q, K_top)
            beat_null = sd_loss < l_null_v[:, None]
            beat_rand = sd_loss < l_rand_v[:, None]
            is_cross_d = dom_c[topk_orig] != dom_c[:, None]
            is_same_d = ~is_cross_d
            sd_stat = {
                "all_donors_beat_null_frac": float(beat_null.float().mean().item()),
                "all_donors_beat_rand_frac": float(beat_rand.float().mean().item()),
                "same_donors_beat_null_frac": float(beat_null[is_same_d].float().mean().item()) if is_same_d.any() else 0.0,
                "same_donors_beat_rand_frac": float(beat_rand[is_same_d].float().mean().item()) if is_same_d.any() else 0.0,
                "cross_donors_beat_null_frac": float(beat_null[is_cross_d].float().mean().item()) if is_cross_d.any() else 0.0,
                "cross_donors_beat_rand_frac": float(beat_rand[is_cross_d].float().mean().item()) if is_cross_d.any() else 0.0,
                "L_cross_donors_beat_null_frac": float(beat_null[m_l][is_cross_d[m_l]].float().mean().item()) if is_cross_d[m_l].any() else 0.0,
                "D_cross_donors_beat_null_frac": float(beat_null[m_d][is_cross_d[m_d]].float().mean().item()) if is_cross_d[m_d].any() else 0.0,
            }
            mb_accum["single_donor_pos_gain"].append(sd_stat)

            # Same-Camera Router baseline
            same_cam_mask = cam_c[:, None] == cam_c[None, :]
            W_sc, _, _, _, _ = rm.compute_relation_weights(
                zr, zr, cell_c, cell_c, ep_c, ep_c,
                domain_query=dom_c, domain_donor=dom_c,
                routing_scope=scope, extra_valid_mask=same_cam_mask,
            )
            mb_accum["router_same_cam"].append(
                _eval_pred_metrics(rm.forward_pred(ctx_c, W_sc @ zr, cell_c, None), tgt_c, dom_c, l_null_v, l_rand_v)
            )

            # Per-direction Router (Same-Domain only vs Cross-Domain only)
            W_same, _, _, _, _ = rm.compute_relation_weights(
                zr, zr, cell_c, cell_c, ep_c, ep_c,
                domain_query=dom_c, domain_donor=dom_c, routing_scope="same_domain",
            )
            pred_same = rm.forward_pred(ctx_c, W_same @ zr, cell_c, None)
            m_same_all = _eval_pred_metrics(pred_same, tgt_c, dom_c, l_null_v, l_rand_v)

            W_xonly, _, _, _, _ = rm.compute_relation_weights(
                zr, zr, cell_c, cell_c, ep_c, ep_c,
                domain_query=dom_c, domain_donor=dom_c, routing_scope="cross_domain_only",
            )
            pred_xonly = rm.forward_pred(ctx_c, W_xonly @ zr, cell_c, None)
            m_xonly_all = _eval_pred_metrics(pred_xonly, tgt_c, dom_c, l_null_v, l_rand_v)

            mb_accum["dir_L_from_L"].append({"r2": m_same_all["r2_L"], "loss": m_same_all["loss_L"], "gain_null": m_same_all["gain_null_L"], "gain_rand": m_same_all["gain_rand_L"], "pos_null_frac": m_same_all["pos_null_frac_L"]})
            mb_accum["dir_D_from_D"].append({"r2": m_same_all["r2_D"], "loss": m_same_all["loss_D"], "gain_null": m_same_all["gain_null_D"], "gain_rand": m_same_all["gain_rand_D"], "pos_null_frac": m_same_all["pos_null_frac_D"]})
            mb_accum["dir_L_from_D"].append({"r2": m_xonly_all["r2_L"], "loss": m_xonly_all["loss_L"], "gain_null": m_xonly_all["gain_null_L"], "gain_rand": m_xonly_all["gain_rand_L"], "pos_null_frac": m_xonly_all["pos_null_frac_L"]})
            mb_accum["dir_D_from_L"].append({"r2": m_xonly_all["r2_D"], "loss": m_xonly_all["loss_D"], "gain_null": m_xonly_all["gain_null_D"], "gain_rand": m_xonly_all["gain_rand_D"], "pos_null_frac": m_xonly_all["pos_null_frac_D"]})

            # Equal-Candidate-Count Offline Control (EXACT M = 127 clips = 1,016 cells!)
            # 1) InDomain-127 (= W_same above, exact 127 same-domain clips!)
            mb_accum["eqpool_indomain_127"].append(m_same_all)
            # 2) Full-255 (global unrestricted over all 255 other clips)
            W_full255, _, _, _, _ = rm.compute_relation_weights(
                zr, zr, cell_c, cell_c, ep_c, ep_c,
                domain_query=dom_c, domain_donor=dom_c, routing_scope="global",
            )
            pred_full255 = rm.forward_pred(ctx_c, W_full255 @ zr, cell_c, None)
            mb_accum["eqpool_full_255"].append(_eval_pred_metrics(pred_full255, tgt_c, dom_c, l_null_v, l_rand_v))

            # 3) Mixed-127 (63 same-domain + 64 cross-domain clips = EXACT 127 clips, 3 random draws avg)
            lib_clip_ids = torch.where(dom == DOMAIN_LIBERO)[0].cpu().numpy()
            dro_clip_ids = torch.where(dom == DOMAIN_DROID)[0].cpu().numpy()
            mix127_sub: List[Dict[str, float]] = []
            for _ in range(3):
                # Pick 64 LIBERO clips & 64 DROID clips into a shared 128-clip candidate subset:
                # For any clip inside the subset, 63 same + 64 cross = 127; for clips outside, mask 1 extra clip so EXACT 127!
                keep_l = set(rng.choice(lib_clip_ids, size=64, replace=False).tolist())
                keep_d = set(rng.choice(dro_clip_ids, size=64, replace=False).tolist())
                clip_mask = torch.zeros((B_s, B_s), dtype=torch.bool)
                for qi in range(B_s):
                    kl = list(keep_l - {qi})
                    kd = list(keep_d - {qi})
                    if len(kl) > 63 and dom[qi].item() == DOMAIN_LIBERO:
                        kl = kl[:63]
                    if len(kd) > 63 and dom[qi].item() == DOMAIN_DROID:
                        kd = kd[:63]
                    clip_mask[qi, kl] = True
                    clip_mask[qi, kd] = True
                cell_mask_127 = clip_mask[:, None, :, None].expand(B_s, K_act, B_s, K_act).reshape(Q, Q).to(device)
                W_m127, _, _, _, _ = rm.compute_relation_weights(
                    zr, zr, cell_c, cell_c, ep_c, ep_c,
                    domain_query=dom_c, domain_donor=dom_c,
                    routing_scope="global", extra_valid_mask=cell_mask_127,
                )
                mix127_sub.append(_eval_pred_metrics(rm.forward_pred(ctx_c, W_m127 @ zr, cell_c, None), tgt_c, dom_c, l_null_v, l_rand_v))
            mb_accum["eqpool_mixed_127"].append(
                {k: float(np.mean([d[k] for d in mix127_sub])) for k in mix127_sub[0]}
            )

            # 4) CrossDomain-127 (drop 1 random cross-domain clip so exact 127 clips = 1,016 cells)
            drop_d = int(rng.choice(dro_clip_ids))
            drop_l = int(rng.choice(lib_clip_ids))
            x127_clip_mask = torch.ones((B_s, B_s), dtype=torch.bool)
            x127_clip_mask[:, drop_d] = False
            x127_clip_mask[:, drop_l] = False
            x127_cell_mask = x127_clip_mask[:, None, :, None].expand(B_s, K_act, B_s, K_act).reshape(Q, Q).to(device)
            W_x127, _, _, _, _ = rm.compute_relation_weights(
                zr, zr, cell_c, cell_c, ep_c, ep_c,
                domain_query=dom_c, domain_donor=dom_c,
                routing_scope="cross_domain_only", extra_valid_mask=x127_cell_mask,
            )
            mb_accum["eqpool_crossdomain_127"].append(
                _eval_pred_metrics(rm.forward_pred(ctx_c, W_x127 @ zr, cell_c, None), tgt_c, dom_c, l_null_v, l_rand_v)
            )

            # Frozen Offline Donor Interventions (CRITICAL for B & D!)
            # 1) Remove cross-domain (= pred_same)
            mb_accum["interv_remove_cross"].append(m_same_all)
            # 2) Remove same-domain (= pred_xonly)
            mb_accum["interv_remove_same"].append(m_xonly_all)
            # 3) Shuffle cross-domain donors ONLY (preserve same-domain donors + exact cross-domain weight mass!)
            shuf_x_sub: List[Dict[str, float]] = []
            shuf_all_sub: List[Dict[str, float]] = []
            idx_l_cells = torch.where(m_l)[0]
            idx_d_cells = torch.where(m_d)[0]
            W_same_part = W_orig * (dom_c[:, None] == dom_c[None, :]).to(W_orig.dtype)
            W_cross_part = W_orig * (dom_c[:, None] != dom_c[None, :]).to(W_orig.dtype)
            z_same_part = W_same_part @ zr
            for _ in range(5):
                perm_l = idx_l_cells[torch.randperm(len(idx_l_cells), device=device)]
                perm_d = idx_d_cells[torch.randperm(len(idx_d_cells), device=device)]
                zr_shuf_dom = zr.clone()
                zr_shuf_dom[idx_l_cells] = zr[perm_l]
                zr_shuf_dom[idx_d_cells] = zr[perm_d]
                z_mix_shuf_x = z_same_part + (W_cross_part @ zr_shuf_dom)
                shuf_x_sub.append(
                    _eval_pred_metrics(rm.forward_pred(ctx_c, z_mix_shuf_x, cell_c, None), tgt_c, dom_c, l_null_v, l_rand_v)
                )
                perm_all = torch.randperm(Q, device=device)
                shuf_all_sub.append(
                    _eval_pred_metrics(rm.forward_pred(ctx_c, W_orig @ zr[perm_all], cell_c, None), tgt_c, dom_c, l_null_v, l_rand_v)
                )
            mb_accum["interv_shuffle_cross"].append(
                {k: float(np.mean([d[k] for d in shuf_x_sub])) for k in shuf_x_sub[0]}
            )
            mb_accum["interv_shuffle_all"].append(
                {k: float(np.mean([d[k] for d in shuf_all_sub])) for k in shuf_all_sub[0]}
            )

            # Oracle Baseline (256 queries per minibatch -> 1,024 queries total; 128 same + 128 cross candidates per query)
            q_sub_l = idx_l_cells[torch.from_numpy(rng.choice(len(idx_l_cells), size=128, replace=False)).to(device)]
            q_sub_d = idx_d_cells[torch.from_numpy(rng.choice(len(idx_d_cells), size=128, replace=False)).to(device)]
            q_sub = torch.cat([q_sub_l, q_sub_d], dim=0)  # 256 queries
            d_cand_l = idx_l_cells[torch.from_numpy(rng.choice(len(idx_l_cells), size=128, replace=False)).to(device)]
            d_cand_d = idx_d_cells[torch.from_numpy(rng.choice(len(idx_d_cells), size=128, replace=False)).to(device)]
            d_cand = torch.cat([d_cand_l, d_cand_d], dim=0)  # 256 candidate donors (128 L + 128 D)

            nq_o, nd_o = len(q_sub), len(d_cand)
            loss_mat = torch.full((nq_o, nd_o), 1e9, device=device)
            mse_mat = torch.full((nq_o, nd_o), 1e9, device=device)
            valid_o = ep_c[q_sub, None] != ep_c[None, d_cand]
            for qs_i in range(0, nq_o, 16):
                qe_i = min(qs_i + 16, nq_o)
                nb_q = qe_i - qs_i
                qi_exp = q_sub[qs_i:qe_i, None].expand(nb_q, nd_o).reshape(-1)
                di_exp = d_cand[None, :].expand(nb_q, nd_o).reshape(-1)
                p_o = rm.forward_pred(ctx_c[qi_exp], zr[di_exp], cell_c[qi_exp], None)
                t_o = tgt_c[qi_exp]
                l_o = rm.per_cell_pred_loss(p_o, t_o).reshape(nb_q, nd_o)
                m_o = (p_o - t_o).square().mean(dim=-1).reshape(nb_q, nd_o)
                loss_mat[qs_i:qe_i] = l_o
                mse_mat[qs_i:qe_i] = m_o
            loss_mat = loss_mat.masked_fill(~valid_o, 1e9)
            same_o = (dom_c[q_sub, None] == dom_c[None, d_cand]) & valid_o
            cross_o = (dom_c[q_sub, None] != dom_c[None, d_cand]) & valid_o

            best_all_l, best_all_idx = loss_mat.min(dim=-1)
            best_same_l, best_same_idx = loss_mat.masked_fill(~same_o, 1e9).min(dim=-1)
            best_cross_l, best_cross_idx = loss_mat.masked_fill(~cross_o, 1e9).min(dim=-1)

            row_ar = torch.arange(nq_o, device=device)
            tv_sub = (tgt_c[q_sub] - tgt_c[q_sub].mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            oracle_cross_chosen = (dom_c[d_cand[best_all_idx]] != dom_c[q_sub]).float()
            mb_accum["oracle"].append({
                "oracle_all_loss": float(best_all_l.mean().item()),
                "oracle_all_r2": float(1.0 - mse_mat[row_ar, best_all_idx].mean().item() / tv_sub.item()),
                "oracle_all_gain_null": float((l_null_v[q_sub] - best_all_l).mean().item()),
                "oracle_same_loss": float(best_same_l.mean().item()),
                "oracle_same_r2": float(1.0 - mse_mat[row_ar, best_same_idx].mean().item() / tv_sub.item()),
                "oracle_cross_loss": float(best_cross_l.mean().item()),
                "oracle_cross_r2": float(1.0 - mse_mat[row_ar, best_cross_idx].mean().item() / tv_sub.item()),
                "oracle_cross_gain_null": float((l_null_v[q_sub] - best_cross_l).mean().item()),
                "oracle_picks_cross_frac_all": float(oracle_cross_chosen.mean().item()),
                "oracle_picks_cross_frac_L": float(oracle_cross_chosen[:128].mean().item()),
                "oracle_picks_cross_frac_D": float(oracle_cross_chosen[128:].mean().item()),
            })

        # Router key/query domain linear separability (5-fold group CV AUROC)
        QN_np = np.concatenate(qn_all_list, axis=0)
        KN_np = np.concatenate(kn_all_list, axis=0)
        DOM_np = np.concatenate(dom_c_all_list, axis=0)
        EP_np = np.concatenate(ep_c_all_list, axis=0)
        gkf = GroupKFold(n_splits=5)
        auroc_q_l, auroc_k_l = [], []
        for tr_i, te_i in gkf.split(QN_np, DOM_np, EP_np):
            clf_q = LogisticRegression(max_iter=200, C=1.0).fit(QN_np[tr_i], DOM_np[tr_i])
            auroc_q_l.append(float(roc_auc_score(DOM_np[te_i], clf_q.predict_proba(QN_np[te_i])[:, 1])))
            clf_k = LogisticRegression(max_iter=200, C=1.0).fit(KN_np[tr_i], DOM_np[tr_i])
            auroc_k_l.append(float(roc_auc_score(DOM_np[te_i], clf_k.predict_proba(KN_np[te_i])[:, 1])))

        def _avg_list(lst: List[Dict[str, float]]) -> Dict[str, float]:
            if not lst:
                return {}
            return {k: round(float(np.mean([d[k] for d in lst])), 5) for k in lst[0]}

        m_res = {k: _avg_list(v) for k, v in mb_accum.items()}
        m_res["routing_4dir"]["router_q_domain_auroc"] = round(float(np.mean(auroc_q_l)), 4)
        m_res["routing_4dir"]["router_k_domain_auroc"] = round(float(np.mean(auroc_k_l)), 4)
        m_res["routing_4dir"]["cross_domain_abandoned_L"] = bool(m_res["routing_4dir"]["w_L_from_D"] < 0.05)
        m_res["routing_4dir"]["cross_domain_abandoned_D"] = bool(m_res["routing_4dir"]["w_D_from_L"] < 0.05)

        # Compute explicit intervention deltas vs router_orig
        orig_m = m_res["router_orig"]
        m_res["intervention_deltas_vs_orig"] = {}
        for ik in ("interv_remove_cross", "interv_remove_same", "interv_shuffle_cross", "interv_shuffle_all"):
            im = m_res[ik]
            m_res["intervention_deltas_vs_orig"][ik] = {
                "delta_loss_all": round(im["loss_all"] - orig_m["loss_all"], 5),
                "delta_loss_L": round(im["loss_L"] - orig_m["loss_L"], 5),
                "delta_loss_D": round(im["loss_D"] - orig_m["loss_D"], 5),
                "delta_mse_all": round(im["mse_all"] - orig_m["mse_all"], 5),
                "delta_r2_all": round(im["r2_all"] - orig_m["r2_all"], 5),
                "delta_r2_L": round(im["r2_L"] - orig_m["r2_L"], 5),
                "delta_r2_D": round(im["r2_D"] - orig_m["r2_D"], 5),
            }

        # Equal-candidate decomposition
        m_res["equal_candidate_decomp"] = {
            "cross_domain_info_gain_r2_all": round(
                m_res["eqpool_mixed_127"]["r2_all"] - m_res["eqpool_indomain_127"]["r2_all"], 5
            ),
            "cross_domain_info_gain_loss_all": round(
                m_res["eqpool_indomain_127"]["loss_all"] - m_res["eqpool_mixed_127"]["loss_all"], 5
            ),
            "pool_size_gain_r2_all": round(
                m_res["eqpool_full_255"]["r2_all"] - m_res["eqpool_mixed_127"]["r2_all"], 5
            ),
            "pool_size_gain_loss_all": round(
                m_res["eqpool_mixed_127"]["loss_all"] - m_res["eqpool_full_255"]["loss_all"], 5
            ),
            "total_full_vs_indom_r2_all": round(
                m_res["eqpool_full_255"]["r2_all"] - m_res["eqpool_indomain_127"]["r2_all"], 5
            ),
        }

        m_res["label"] = art["label"]
        m_res["routing_scope"] = scope
        m_res["saliency_mode"] = model.saliency_mode
        m_res["elapsed_sec"] = round(time.monotonic() - ta, 1)
        results["models"][mk] = m_res
        atomic_write_json(results, out_path)

        r4 = m_res["routing_4dir"]
        print(
            f"[Diag:CrossDomReuse:{mk}] R2(all/L/D)={orig_m['r2_all']:.3f}/{orig_m['r2_L']:.3f}/{orig_m['r2_D']:.3f} | "
            f"xDomW(LD={r4['w_L_from_D']*100:.1f}%, DL={r4['w_D_from_L']*100:.1f}%) | "
            f"qAUROC={r4['router_q_domain_auroc']:.3f} | "
            f"Interv(rmX={m_res['intervention_deltas_vs_orig']['interv_remove_cross']['delta_loss_all']:+.4f}, "
            f"shufX={m_res['intervention_deltas_vs_orig']['interv_shuffle_cross']['delta_loss_all']:+.4f}) "
            f"({m_res['elapsed_sec']}s)",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    results["total_elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(results, out_path)
    return out_path


# ===========================================================================
# Stage 2: Active-Cell Heatmaps & Independent Physical GT Coverage (EE / Src / Goal)
# ===========================================================================

def _extract_ee_src_goal_masks_worker(job: Tuple[int, str, str, int, List[int]]) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Offline diagnostic worker projecting 3D gripper (ee), source object, and goal to 4x4 grid."""
    gid, h5_path_orig, demo_key, M, t_mids = job
    # Remap historical /data2/huangxiangyun/... path cleanly to current REPO_ROOT if needed
    hp = Path(h5_path_orig)
    if not hp.is_file() and "bpp/datasets/libero/" in str(h5_path_orig):
        hp = REPO_ROOT / "bpp/datasets/libero" / str(h5_path_orig).split("bpp/datasets/libero/", 1)[1]
    ora = LiberoEpisodeOracle(str(hp), demo_key)
    ee_mask = np.zeros((M, 32), dtype=bool)
    src_mask = np.zeros((M, 32), dtype=bool)
    goal_mask = np.zeros((M, 32), dtype=bool)
    for m, t_mid in enumerate(t_mids):
        info = ora.get_frame_oracle(int(t_mid))
        for ci in (0, 1):
            sc = int(info["cams"][ci]["src"]["cell"])
            gc = int(info["cams"][ci]["goal"]["cell"])
            ec = int(info["cams"][ci]["ee"]["cell"])
            if sc >= 0:
                src_mask[m, ci * 16 + sc] = True
            if gc >= 0:
                goal_mask[m, ci * 16 + gc] = True
            if ec >= 0:
                ee_mask[m, ci * 16 + ec] = True
    return gid, ee_mask, src_mask, goal_mask


@torch.inference_mode()
def run_gt_coverage_and_heatmaps_stage(
    models: List[str],
    seed: int,
    device: torch.device,
    *,
    droid_cache_dir: Optional[Path] = None,
    max_gt_eps: int = 100,
) -> Path:
    out_dir = D13_2_DIAG_DIR / "gt_coverage"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"d13_2_gt_coverage_s{seed}.json"
    t0 = time.monotonic()

    # 1. Extract or load cached 3-entity physical GT cell masks on 100 held-out Combination test episodes
    gt_cache_p = out_dir / "combo_test100_ee_src_goal_masks.pkl"
    with open(D61_GT_DIR / "combo_fine_gt.pkl", "rb") as f:
        gt_all = pickle.load(f)
    test_gids = sorted([g for g, ep in gt_all.items() if ep["split"] == "test"])[:max_gt_eps]

    if gt_cache_p.is_file():
        with open(gt_cache_p, "rb") as f:
            entity_masks = pickle.load(f)
    else:
        jobs = [
            (gid, gt_all[gid]["h5_path"], gt_all[gid]["demo_key"], len(gt_all[gid]["chunks"]),
             [int(ch["t_mid"]) for ch in gt_all[gid]["chunks"]])
            for gid in test_gids
        ]
        entity_masks: Dict[int, Dict[str, np.ndarray]] = {}
        with ProcessPoolExecutor(max_workers=8) as ex:
            for gid, em, sm, gm in ex.map(_extract_ee_src_goal_masks_worker, jobs):
                entity_masks[gid] = {
                    "ee": em, "src": sm, "goal": gm,
                    "stages": np.array([int(ch["macro_stage"]) for ch in gt_all[gid]["chunks"]], dtype=np.int64),
                }
        with open(gt_cache_p, "wb") as f:
            pickle.dump(entity_masks, f)
        print(f"[Diag:GTCov] Extracted physical GT (ee/src/goal) 4x4 masks for {len(entity_masks)} eps", flush=True)

    # Load LIBERO Combination p4x4 clips for these 100 test eps + DROID val clips for heatmaps
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=LIBERO_P4X4_CACHE_DIR, benchmark="combination")
    s4_feats, loc = p4x4_idx.load_episodes_to_gpu(test_gids, device=torch.device("cpu"))
    val_packs = _build_lightweight_val_packs(droid_cache_dir=droid_cache_dir, val_clips=512)
    step_off = torch.arange(CHUNK_FRAMES_S4)[None, :]

    cc_gt_l, cf_gt_l, ee_l, src_l, goal_l, stg_l = [], [], [], [], [], []
    for gid in test_gids:
        off, ln = loc[gid]
        ep_s4 = s4_feats[off : off + ln]
        M = len(gt_all[gid]["chunks"])
        base = torch.arange(M)[:, None] * CHUNK_FRAMES_S4 + step_off
        cc_gt_l.append(ep_s4[base.clamp_max(ln - 1)])
        cf_gt_l.append(ep_s4[(base + CHUNK_FRAMES_S4).clamp_max(ln - 1)])
        ee_l.append(entity_masks[gid]["ee"])
        src_l.append(entity_masks[gid]["src"])
        goal_l.append(entity_masks[gid]["goal"])
        stg_l.append(entity_masks[gid]["stages"])
    CC_GT = torch.cat(cc_gt_l, dim=0)   # (N_ch, 4, 2, 16, 768)
    CF_GT = torch.cat(cf_gt_l, dim=0)
    EE_M = np.concatenate(ee_l, axis=0)      # (N_ch, 32)
    SRC_M = np.concatenate(src_l, axis=0)
    GOAL_M = np.concatenate(goal_l, axis=0)
    UNION_M = EE_M | SRC_M | GOAL_M
    STG = np.concatenate(stg_l, axis=0)
    N_ch = int(CC_GT.shape[0])

    # Include D3, D13-Reuse, and all D13.2 models for clean comparison!
    eval_list = list(dict.fromkeys(["d3_cell_reuse", "d13_reuse"] + [m for m in models if m in D13_2_VARIANT_SPECS]))
    out: Dict[str, Any] = {"n_libero_test_eps": len(test_gids), "n_libero_chunks": N_ch, "models": {}}

    for mk in eval_list:
        art = resolve_model_artifacts(mk, seed=seed)
        enc_ckpt = art.get("encoder_ckpt")
        if enc_ckpt is None or not Path(enc_ckpt).is_file():
            continue
        enc, _ = load_d13_2_frozen_encoder(enc_ckpt, device=device)
        if not enc.active_cell_reuse:
            del enc
            continue

        # Compute Top-8 mask on LIBERO GT chunks
        istop_l, gate_l, top_l, snorm_l = [], [], [], []
        for s in range(0, N_ch, 128):
            e = min(s + 128, N_ch)
            r = enc.forward_chunks(CC_GT[s:e].to(device).float(), CF_GT[s:e].to(device).float())
            istop_l.append(r["is_top"].cpu())
            gate_l.append(r["gate"].cpu())
            top_l.append(r["top_idx"].cpu())
            snorm_l.append(r["s_norm"].cpu())
        IT = torch.cat(istop_l, dim=0).numpy()  # (N_ch, 32)
        lib_dist = compute_active_cell_stats_from_mask(
            torch.cat(gate_l), torch.cat(top_l), torch.cat(istop_l), torch.cat(snorm_l)
        )

        # Compute DROID active-cell heatmap & distribution
        dr = val_packs["droid"]
        d_istop_l, d_gate_l, d_top_l, d_snorm_l = [], [], [], []
        for s in range(0, len(dr["clip_curr"]), 128):
            e = min(s + 128, len(dr["clip_curr"]))
            r = enc.forward_chunks(dr["clip_curr"][s:e].to(device).float(), dr["clip_fut"][s:e].to(device).float())
            d_istop_l.append(r["is_top"].cpu())
            d_gate_l.append(r["gate"].cpu())
            d_top_l.append(r["top_idx"].cpu())
            d_snorm_l.append(r["s_norm"].cpu())
        dro_dist = compute_active_cell_stats_from_mask(
            torch.cat(d_gate_l), torch.cat(d_top_l), torch.cat(d_istop_l), torch.cat(d_snorm_l)
        )

        def _hit_stats(gt_m: np.ndarray) -> Dict[str, float]:
            has_any = gt_m.any(axis=-1)
            has_c0 = gt_m[:, :16].any(axis=-1)
            has_c1 = gt_m[:, 16:].any(axis=-1)
            hit_any = float((IT[has_any] & gt_m[has_any]).any(axis=-1).mean()) if has_any.any() else 0.0
            hit_c0 = float((IT[has_c0, :16] & gt_m[has_c0, :16]).any(axis=-1).mean()) if has_c0.any() else 0.0
            hit_c1 = float((IT[has_c1, 16:] & gt_m[has_c1, 16:]).any(axis=-1).mean()) if has_c1.any() else 0.0
            # Mean recall over GT-occupied cells
            rec = float(((IT[has_any] & gt_m[has_any]).sum(axis=-1) / gt_m[has_any].sum(axis=-1)).mean()) if has_any.any() else 0.0
            return {
                "any_cam_hit_pct": round(100.0 * hit_any, 2),
                "cam0_hit_pct": round(100.0 * hit_c0, 2),
                "cam1_hit_pct": round(100.0 * hit_c1, 2),
                "cell_recall_pct": round(100.0 * rec, 2),
            }

        per_stage = {}
        for st_id, st_nm in ((0, "approach"), (1, "grasp"), (2, "carry"), (3, "release")):
            sm_i = STG == st_id
            if sm_i.sum() >= 10:
                per_stage[st_nm] = {
                    "n": int(sm_i.sum()),
                    "ee_any_hit_pct": round(100.0 * float((IT[sm_i] & EE_M[sm_i]).any(axis=-1)[EE_M[sm_i].any(axis=-1)].mean()), 2),
                    "src_any_hit_pct": round(100.0 * float((IT[sm_i] & SRC_M[sm_i]).any(axis=-1)[SRC_M[sm_i].any(axis=-1)].mean()), 2),
                    "goal_any_hit_pct": round(100.0 * float((IT[sm_i] & GOAL_M[sm_i]).any(axis=-1)[GOAL_M[sm_i].any(axis=-1)].mean()), 2),
                }

        out["models"][mk] = {
            "label": art["label"],
            "saliency_mode": enc.saliency_mode,
            "libero_active_dist": lib_dist,
            "droid_active_dist": dro_dist,
            "physical_gt_coverage": {
                "gripper_ee": _hit_stats(EE_M),
                "manipulated_object_src": _hit_stats(SRC_M),
                "goal_region": _hit_stats(GOAL_M),
                "union_ee_src_goal": _hit_stats(UNION_M),
                "by_stage": per_stage,
            },
        }
        print(
            f"[Diag:GTCov:{mk:13s}] LIBERO cam0={lib_dist['cam0_top8_frac']*100:.1f}% DROID cam0={dro_dist['cam0_top8_frac']*100:.1f}% | "
            f"GT Hit(EE/Src/Goal)={out['models'][mk]['physical_gt_coverage']['gripper_ee']['any_cam_hit_pct']:.1f}%/"
            f"{out['models'][mk]['physical_gt_coverage']['manipulated_object_src']['any_cam_hit_pct']:.1f}%/"
            f"{out['models'][mk]['physical_gt_coverage']['goal_region']['any_cam_hit_pct']:.1f}%",
            flush=True,
        )
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Plot 4x4 Active-Cell Spatial Heatmaps (LIBERO vs DROID, cam0 vs cam1)
    if out["models"]:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_keys = [k for k in ("d3_cell_reuse", "d13_reuse", "d13_2_a", "d13_2_b", "d13_2_c", "d13_2_d") if k in out["models"]]
        fig, axes = plt.subplots(len(plot_keys), 4, figsize=(12, 2.5 * len(plot_keys)), dpi=150)
        if len(plot_keys) == 1:
            axes = axes[None, :]
        col_titles = ["LIBERO cam0 (Ext)", "LIBERO cam1 (Wrist)", "DROID cam0 (Ext)", "DROID cam1 (Wrist)"]
        for r_i, mk in enumerate(plot_keys):
            p_lib = np.array(out["models"][mk]["libero_active_dist"]["cell_selection_probs"])
            p_dro = np.array(out["models"][mk]["droid_active_dist"]["cell_selection_probs"])
            grids = [p_lib[:16].reshape(4, 4), p_lib[16:].reshape(4, 4), p_dro[:16].reshape(4, 4), p_dro[16:].reshape(4, 4)]
            for c_i, g in enumerate(grids):
                ax = axes[r_i, c_i]
                im = ax.imshow(g * 8.0, cmap="magma", vmin=0.0, vmax=1.0)
                for y in range(4):
                    for x in range(4):
                        ax.text(x, y, f"{g[y, x]*800:.0f}%", ha="center", va="center", color="white" if g[y, x] * 8 < 0.65 else "black", fontsize=7)
                ax.set_xticks([]); ax.set_yticks([])
                if r_i == 0:
                    ax.set_title(col_titles[c_i], fontsize=9)
                if c_i == 0:
                    ax.set_ylabel(mk, fontsize=9, fontweight="bold")
        fig.suptitle("Active-Cell Selection Probability per 4x4 Cell (LIBERO vs DROID)", fontsize=11)
        fig.tight_layout()
        hmap_p = D13_2_FIGURES_DIR / "fig_active_cell_heatmaps_libero_droid.png"
        fig.savefig(hmap_p)
        plt.close(fig)
        out["heatmap_figure"] = str(hmap_p)

    out["elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(out, out_path)
    return out_path


# ===========================================================================
# Stage 3: Pre/Post-Gate Repr Stats, D6.1, D6.3 & Per-Cell / Top8 / Bot24 / Rand8 Probes
# ===========================================================================

def _load_d61_window_and_rel_meta(seed: int = DEFAULT_SEED):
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
    gid_to_fold = d61_p1._make_task_stratified_ep_folds(test_gids, episodes, n_folds=5, seed=seed)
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
    return episodes, win_refs, win_meta, rel_refs, rel_meta


def run_repr_and_probes_stage(
    models: List[str],
    seed: int,
    device: torch.device,
) -> Path:
    out_dir = D13_2_DIAG_DIR / "repr_and_probes"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"d13_2_repr_d61_d63_cellprobe_s{seed}.json"
    t0 = time.monotonic()

    episodes, win_refs, win_meta, rel_refs, rel_meta = _load_d61_window_and_rel_meta(seed=seed)
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=LIBERO_P4X4_CACHE_DIR, benchmark="combination")

    # D6.3 shared metadata
    d63_meta = torch.load(d63_pkg.D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    bal_pools = torch.load(d63_pkg.D63_CACHE_DIR / "balanced_pools.pt", map_location="cpu", weights_only=False)
    d63_gids = [int(g) for g in d63_meta["ep"]["gid"].tolist()]
    d63_priors = d63_re.compute_exact_priors(d63_meta)
    st_arr = d63_meta["ch"]["macro_stage"]
    sp_arr = d63_meta["ch"]["split"]
    bib_arr = d63_meta["ch"]["is_bib"]
    N_d63 = len(st_arr)
    E_d63 = len(d63_meta["ep"]["gid"])
    ch_slices = {
        "all_heldout": np.ones(N_d63, dtype=bool),
        "test_unseen10": sp_arr == 1,
        "bib_test": bib_arr & (sp_arr == 1),
        "non_bib_test": (~bib_arr) & (sp_arr == 1),
    }
    ep_slices = {
        "all_heldout": np.ones(E_d63, dtype=bool),
        "test_unseen10": d63_meta["ep"]["split"] == 1,
    }

    # Pre-load LIBERO Combination p4x4 for all unique gids needed by D6.1 + D6.3 ONCE on CPU
    need_gids = sorted(set(d63_gids) | {g for g, _ in win_refs} | {g for g, _ in rel_refs})
    s4_feats_cpu, loc_gid = p4x4_idx.load_episodes_to_gpu(need_gids, device=torch.device("cpu"))
    step_off = torch.arange(CHUNK_FRAMES_S4)[None, :]

    # Helper to run D6.1 ridge probe on any feature matrix (N_win, D)
    Y_t = torch.from_numpy(win_meta["Y"]).to(device=device, dtype=torch.float32)
    is_tv = win_meta["is_trainval"]
    is_te = win_meta["is_test"]
    test_folds = win_meta["test_folds"]
    tasks_np = win_meta["tasks"]
    ep_gids = win_meta["gids"]
    t_names = win_meta["target_names"]

    def _ridge_3regimes(X_np: np.ndarray) -> Dict[str, float]:
        X_t = torch.from_numpy(X_np.astype(np.float32)).to(device=device)
        bib_te = win_meta["is_bib"][is_te]
        # 1. Unseen-Task (train+val -> test)
        pred_ut, _ = d61_p1._dual_ridge_cv_predict(X_t[is_tv], Y_t[is_tv], X_t[is_te], ep_gids[is_tv])
        ut_m = d61_p1._metrics_from_preds(win_meta["Y"][is_te], pred_ut, bib_te, t_names)
        # 2 & 3. Cross-layout & Within-task residual (5-fold ep-disjoint CV on Unseen-10)
        X_te = X_t[is_te]
        Y_te_t = Y_t[is_te]
        Y_te_np = win_meta["Y"][is_te]
        tasks_te = tasks_np[is_te]
        gids_te = ep_gids[is_te]
        n_te, k_te = Y_te_np.shape
        oof_raw = np.zeros((n_te, k_te), dtype=np.float32)
        oof_res = np.zeros((n_te, k_te), dtype=np.float32)
        y_res_true = np.zeros((n_te, k_te), dtype=np.float32)
        for f in range(5):
            va = test_folds == f
            tr = ~va
            pr, _ = d61_p1._dual_ridge_cv_predict(X_te[tr], Y_te_t[tr], X_te[va], gids_te[tr])
            oof_raw[va] = pr
            t_mu = {str(t): Y_te_np[tr][tasks_te[tr] == t].mean(axis=0) for t in np.unique(tasks_te[tr])}
            y_tr_r = np.stack([Y_te_np[tr][i] - t_mu[str(tasks_te[tr][i])] for i in range(int(tr.sum()))], axis=0)
            y_va_r = np.stack([Y_te_np[va][i] - t_mu[str(tasks_te[va][i])] for i in range(int(va.sum()))], axis=0)
            y_res_true[va] = y_va_r
            pr_r, _ = d61_p1._dual_ridge_cv_predict(
                X_te[tr], torch.from_numpy(y_tr_r.astype(np.float32)).to(device=device), X_te[va], gids_te[tr]
            )
            oof_res[va] = pr_r
        cl_m = d61_p1._metrics_from_preds(Y_te_np, oof_raw, bib_te, t_names)
        wr_m = d61_p1._metrics_from_preds(y_res_true, oof_res, bib_te, t_names)
        return {
            "UT_all8": round(float(ut_m["all"]["macro_r2"]), 4),
            "CL_all8": round(float(cl_m["all"]["macro_r2"]), 4),
            "WR_all8": round(float(wr_m["all"]["macro_r2"]), 4),
        }

    # Pre-generate 5 random-8 masks for cell-region probe
    N_win = len(win_refs)
    rng_r = np.random.default_rng(13255)
    rand8_all_masks = [
        np.array([np.isin(np.arange(32), rng_r.choice(32, size=8, replace=False)) for _ in range(N_win)], dtype=bool)
        for _ in range(5)
    ]

    all_res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}

    for mk in models:
        art = resolve_model_artifacts(mk, seed=seed)
        enc_ckpt = art.get("encoder_ckpt")
        if enc_ckpt is None or not Path(enc_ckpt).is_file():
            continue
        ta = time.monotonic()
        enc, _ = load_d13_2_frozen_encoder(enc_ckpt, device=device)

        # Encode ALL chunks for need_gids -> store both PRE-GATE (ungated) and POST-GATE (exported)!
        z_ctx_by_gid: Dict[int, torch.Tensor] = {}
        z_op_pre_by_gid: Dict[int, torch.Tensor] = {}
        z_op_post_by_gid: Dict[int, torch.Tensor] = {}
        istop_by_gid: Dict[int, torch.Tensor] = {}

        with torch.no_grad():
            for gid in need_gids:
                off, ln = loc_gid[gid]
                ep_s4 = s4_feats_cpu[off : off + ln]
                M = len(episodes[gid]["chunks"])
                base = torch.arange(M)[:, None] * CHUNK_FRAMES_S4 + step_off
                cc = ep_s4[base.clamp_max(ln - 1)].to(device).float()
                cf = ep_s4[(base + CHUNK_FRAMES_S4).clamp_max(ln - 1)].to(device).float()
                r = enc.forward_chunks(cc, cf, apply_gating=True)
                z_ctx_by_gid[gid] = r["z_ctx"].half().cpu()
                z_op_pre_by_gid[gid] = r["z_op_ungated"].half().cpu()
                z_op_post_by_gid[gid] = r["z_op"].half().cpu()
                if r["is_top"] is not None:
                    istop_by_gid[gid] = r["is_top"].cpu()
                else:
                    # For ungated LAM, record DINO Top-2+6 mask as reference active mask for cell-region probe
                    _, _, it_ref, _ = compute_dino_motion_saliency(cc)
                    istop_by_gid[gid] = it_ref.cpu()

        # 1. Pre-gate vs Post-gate repr geometry on held-out Combination window
        Z_ctx_win = torch.stack([z_ctx_by_gid[g][m] for g, m in win_refs], dim=0).float()       # (N_win, 32, 384)
        Z_op_pre = torch.stack([z_op_pre_by_gid[g][m] for g, m in win_refs], dim=0).float()
        Z_op_post = torch.stack([z_op_post_by_gid[g][m] for g, m in win_refs], dim=0).float()
        IS_TOP_win = torch.stack([istop_by_gid[g][m] for g, m in win_refs], dim=0).numpy()      # (N_win, 32) bool

        Z_ctx_rel = torch.stack([z_ctx_by_gid[g][m] for g, m in rel_refs], dim=0).float()
        Z_op_pre_rel = torch.stack([z_op_pre_by_gid[g][m] for g, m in rel_refs], dim=0).float()
        Z_op_post_rel = torch.stack([z_op_post_by_gid[g][m] for g, m in rel_refs], dim=0).float()

        geom_pre = {
            "z_ctx": compute_token_geom_full(Z_ctx_win),
            "z_op": compute_token_geom_full(Z_op_pre),
            "pooled_cka_ctx_op": round(linear_cka(Z_ctx_win.mean(1).numpy(), Z_op_pre.mean(1).numpy()), 4),
        }
        geom_post = {
            "z_ctx": compute_token_geom_full(Z_ctx_win),
            "z_op": compute_token_geom_full(Z_op_post),
            "pooled_cka_ctx_op": round(linear_cka(Z_ctx_win.mean(1).numpy(), Z_op_post.mean(1).numpy()), 4),
        }

        # 2. D6.1 full physical generalization (pre-gate AND post-gate!)
        d61_res: Dict[str, Any] = {}
        for g_tag, zop_w, zop_r in (("pre_gate", Z_op_pre, Z_op_pre_rel), ("post_gate", Z_op_post, Z_op_post_rel)):
            d61_res[g_tag] = {}
            for sl, xw, xr in (
                ("z_op", zop_w.reshape(N_win, -1).numpy(), zop_r.reshape(len(rel_refs), -1).numpy()),
                ("z_ctx", Z_ctx_win.reshape(N_win, -1).numpy(), Z_ctx_rel.reshape(len(rel_refs), -1).numpy()),
                ("full", torch.cat([Z_ctx_win, zop_w], dim=-1).reshape(N_win, -1).numpy(),
                         torch.cat([Z_ctx_rel, zop_r], dim=-1).reshape(len(rel_refs), -1).numpy()),
            ):
                d61_res[g_tag][sl] = d61_p1.run_all_regimes_for_view(
                    X_win=xw, win_meta=win_meta, X_rel=xr, rel_meta=rel_meta, device=device, seed=seed
                )

        # 3. D6.3 SwitchScore (pre-gate AND post-gate!)
        d63_res: Dict[str, Any] = {}
        d63_pkg.MODEL_SPECS[mk] = {
            "label": art["label"], "kind": "d13_2", "has_encoder": True,
            "has_router": False, "has_pz_router": False, "encoder_ckpt": Path(enc_ckpt),
        }
        d63_re.MODEL_SPECS[mk] = d63_pkg.MODEL_SPECS[mk]
        for g_tag, zop_dict in (("pre_gate", z_op_pre_by_gid), ("post_gate", z_op_post_by_gid)):
            mcache = {
                "model_key": mk, "label": art["label"],
                "z_op": torch.cat([zop_dict[g] for g in d63_gids], dim=0),
                "z_ctx": torch.cat([z_ctx_by_gid[g] for g in d63_gids], dim=0),
            }
            p1_d, p2_d = {}, {}
            for ch_name in ("z_op_cos", "full_cos"):
                r = d63_re.run_channel_routing(mk, ch_name, d63_meta, mcache, bal_pools, device=device)
                p1_d[ch_name] = {
                    "bal3_all": {sl_nm: d63_p1._summarize_balanced_pool(r["bal3_all"], (1, 2, 3), st_arr, sl_m)
                                 for sl_nm, sl_m in ch_slices.items()},
                    "nat_all": {sl_nm: d63_p1._summarize_natural_pool(r["nat_all"], d63_priors["nat_all"], d63_priors["conf_nat_all"], st_arr, sl_m)
                                for sl_nm, sl_m in ch_slices.items()},
                }
                w_ss, w_ds, l_ss, l_ds, v_ch = d63_p2._reconstruct_full_arrays(r["bal3_all"], "bal3_all", N_d63, d63_priors["nat_all"])
                ep_res = d63_p2._analyze_episode_switching(w_ss, w_ds, l_ss, l_ds, v_ch, d63_meta)
                p2_d[ch_name] = {
                    "bal3_all": {sl_nm: d63_p2._summarize_switching_slice(ep_res, sl_m) for sl_nm, sl_m in ep_slices.items()}
                }
            d63_res[g_tag] = {"part1": p1_d, "part2": p2_d}

        # 4. Pre-Gate & Post-Gate Per-Cell (all 32 cells!) + Top-8 + Bot-24 + Rand-8 Probes
        cell_probe_res: Dict[str, Any] = {}
        for g_tag, zop_w in (("pre_gate", Z_op_pre.numpy()), ("post_gate", Z_op_post.numpy())):
            # (a) Per-cell individual 32-cell R²
            per_cell = []
            for c_id in range(NUM_SPATIAL_TOKENS):
                per_cell.append({"cell": c_id, "cam": c_id // 16, **_ridge_3regimes(zop_w[:, c_id, :])})

            # (b) Region probes (mean_pool [384D] AND spatial_masked [32*384D])
            def _pool_mask(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
                w = mask.astype(np.float32)[..., None]
                return (arr * w).sum(axis=1) / np.maximum(w.sum(axis=1), 1.0)

            def _spatial_mask(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
                return (arr * mask.astype(np.float32)[..., None]).reshape(N_win, -1)

            regions: Dict[str, Any] = {}
            for p_mode, fn in (("mean_pool", _pool_mask), ("spatial_masked", _spatial_mask)):
                r_top8 = _ridge_3regimes(fn(zop_w, IS_TOP_win))
                r_bot24 = _ridge_3regimes(fn(zop_w, ~IS_TOP_win))
                r_all32 = _ridge_3regimes(fn(zop_w, np.ones_like(IS_TOP_win)))
                r_r8_list = [_ridge_3regimes(fn(zop_w, rm_i)) for rm_i in rand8_all_masks]
                r_rand8 = {k: round(float(np.mean([d[k] for d in r_r8_list])), 4) for k in r_r8_list[0]}
                regions[p_mode] = {
                    "top8": r_top8, "bot24": r_bot24, "rand8": r_rand8, "all32": r_all32,
                    "gap_top8_minus_rand8_UT": round(r_top8["UT_all8"] - r_rand8["UT_all8"], 4),
                    "gap_top8_minus_bot24_UT": round(r_top8["UT_all8"] - r_bot24["UT_all8"], 4),
                }
            cell_probe_res[g_tag] = {"per_cell_32": per_cell, "regions": regions}

        all_res["models"][mk] = {
            "label": art["label"],
            "saliency_mode": enc.saliency_mode,
            "geom_pre_gate": geom_pre,
            "geom_post_gate": geom_post,
            "d61": d61_res,
            "d63": d63_res,
            "cell_region_probe": cell_probe_res,
            "elapsed_sec": round(time.monotonic() - ta, 1),
        }
        atomic_write_json(all_res, out_path)

        u_pre = d61_res["pre_gate"]["z_op"]["unseen_task"]["ridge"]["all"]["macro_r2"]
        u_post = d61_res["post_gate"]["z_op"]["unseen_task"]["ridge"]["all"]["macro_r2"]
        sw_post = d63_res["post_gate"]["part2"]["z_op_cos"]["bal3_all"]["test_unseen10"]["switch_score_w"]
        print(
            f"[Diag:ReprProbes:{mk:10s}] D6.1 UT z_op(pre/post)={u_pre:.4f}/{u_post:.4f} | "
            f"D6.3 Switch(post)={sw_post:.4f} | Top8/Bot24/Rand8(post mean_pool UT)="
            f"{cell_probe_res['post_gate']['regions']['mean_pool']['top8']['UT_all8']:.4f}/"
            f"{cell_probe_res['post_gate']['regions']['mean_pool']['bot24']['UT_all8']:.4f}/"
            f"{cell_probe_res['post_gate']['regions']['mean_pool']['rand8']['UT_all8']:.4f} "
            f"({all_res['models'][mk]['elapsed_sec']}s)",
            flush=True,
        )
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    all_res["total_elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(all_res, out_path)
    return out_path


# ===========================================================================
# Stage 4: RoboLab Object/Target/Stage/Motion Probes + Cross-Domain Retrieval + DROID Cross-View
# ===========================================================================

def _extract_robolab_chunk_labels() -> Dict[str, Any]:
    """Extract RoboLab chunk-level object, target, scene, 4-way stage, and 3D/joint motion targets."""
    bank = torch.load(SHARED_ROBOLAB_BANK, map_location="cpu", weights_only=False)
    manifest = bank["manifest"]
    episodes = manifest["episodes"]

    obj_names = sorted({r["object"] for r in episodes})
    tgt_names = sorted({r["target"] for r in episodes})
    obj2id = {o: i for i, o in enumerate(obj_names)}
    tgt2id = {t: i for i, t in enumerate(tgt_names)}

    chunk_ep_ids, chunk_splits, chunk_tasks, chunk_scenes = [], [], [], []
    chunk_obj, chunk_tgt, chunk_stage = [], [], []
    chunk_motion = []  # [d_ee_x, d_ee_y, d_ee_z, ee_speed, d_q7(7), grip_cmd] = 12D
    chunk_spans: Dict[int, Tuple[int, int]] = {}
    cur = 0

    for rec in episodes:
        eid = int(rec["ep_id"])
        hp = Path(rec["hdf5_path"])
        if not hp.is_file() and "exp_d/" in str(rec["hdf5_path"]):
            hp = REPO_ROOT / "exp_d" / str(rec["hdf5_path"]).split("exp_d/", 1)[1]
        with h5py.File(hp, "r") as f:
            ee_pose = f["ee_pose"][:].astype(np.float32)       # (T, 7) xyz + quat
            st_j = f["state_joint"][:].astype(np.float32)      # (T, 8) 7 joint + grip [0..1]
            act_j = f["action_joint_tgt"][:].astype(np.float32)# (T, 8)
        T = int(st_j.shape[0])
        len_s3 = int(rec["len_s3"])
        M = (len_s3 + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4

        # Determine physical grasp & release steps from gripper state (0=open, 1=closed)
        grip = st_j[:, 7]
        closed_idx = np.where(grip > 0.55)[0]
        t_grasp = int(closed_idx[0]) if len(closed_idx) > 0 else T // 3
        open_after = np.where((np.arange(T) > t_grasp + 6) & (grip < 0.45))[0]
        t_release = int(open_after[0]) if len(open_after) > 0 else max(t_grasp + 6, int(0.8 * T))

        chunk_spans[eid] = (cur, M)
        for m in range(M):
            t0 = min(m * 12, T - 1)
            t1 = min(t0 + 11, T - 1)
            t_mid = (t0 + t1) // 2
            # 4-way stage: 0=approach, 1=grasp, 2=carry, 3=release/place
            if t_mid < max(1, t_grasp - 6):
                stg = 0
            elif t_mid <= t_grasp + 6:
                stg = 1
            elif t_mid < max(t_grasp + 7, t_release - 6):
                stg = 2
            else:
                stg = 3

            d_ee = ee_pose[t1, :3] - ee_pose[t0, :3]
            ee_spd = float(np.linalg.norm(np.diff(ee_pose[t0 : t1 + 1, :3], axis=0), axis=-1).mean() * 15.0) if t1 > t0 else 0.0
            d_q7 = st_j[t1, :7] - st_j[t0, :7]
            g_cmd = float(act_j[t0 : t1 + 1, 7].mean())
            mot = np.concatenate([d_ee * 100.0, [ee_spd * 100.0], d_q7, [g_cmd]]).astype(np.float32)  # 12D

            chunk_ep_ids.append(eid)
            chunk_splits.append(str(rec["split"]))
            chunk_tasks.append(str(rec["task"]))
            chunk_scenes.append(str(rec["scene"]))
            chunk_obj.append(obj2id[rec["object"]])
            chunk_tgt.append(tgt2id[rec["target"]])
            chunk_stage.append(stg)
            chunk_motion.append(mot)
        cur += M

    return {
        "episodes": episodes,
        "chunk_spans": chunk_spans,
        "ep_ids": np.array(chunk_ep_ids, dtype=np.int64),
        "splits": np.array(chunk_splits),
        "tasks": np.array(chunk_tasks),
        "scenes": np.array(chunk_scenes),
        "obj_id": np.array(chunk_obj, dtype=np.int64),
        "tgt_id": np.array(chunk_tgt, dtype=np.int64),
        "stage": np.array(chunk_stage, dtype=np.int64),
        "motion_12d": np.stack(chunk_motion, axis=0),
        "obj_names": obj_names,
        "tgt_names": tgt_names,
    }


def _fit_ridge_r2(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, Y_te: np.ndarray, alpha: float = 100.0) -> float:
    mu_x = X_tr.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Xtr = (X_tr - mu_x) / sd_x
    Xte = (X_te - mu_x) / sd_x
    mu_y = Y_tr.mean(axis=0, keepdims=True)
    Ytr = Y_tr - mu_y
    Yte = Y_te - mu_y
    A = Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1], dtype=np.float64)
    W = np.linalg.solve(A, Xtr.T @ Ytr)
    pred = Xte @ W
    ss_res = np.sum((Yte - pred) ** 2, axis=0)
    ss_tot = np.maximum(np.sum((Yte - Yte.mean(axis=0, keepdims=True)) ** 2, axis=0), 1e-8)
    return float(np.mean(1.0 - ss_res / ss_tot))


@torch.inference_mode()
def run_robolab_and_cross_domain_stage(
    models: List[str],
    seed: int,
    device: torch.device,
    *,
    droid_cache_dir: Optional[Path] = None,
) -> Path:
    out_dir = D13_2_DIAG_DIR / "robolab_and_cross_domain"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"d13_2_robolab_xdom_s{seed}.json"
    t0 = time.monotonic()

    rl_gt = _extract_robolab_chunk_labels()
    is_tr = rl_gt["splits"] == "train"
    is_ev = rl_gt["splits"] != "train"  # val + test_prompt (strictly held-out episodes!)

    # Load LIBERO Combination test episodes with physical stage & motion for cross-domain retrieval
    with open(D61_GT_DIR / "combo_fine_gt.pkl", "rb") as f:
        lib_gt_all = pickle.load(f)
    lib_test_gids = sorted([g for g, ep in lib_gt_all.items() if ep["split"] == "test"])[:150]
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=LIBERO_P4X4_CACHE_DIR, benchmark="combination")
    s4_lib_cpu, loc_lib = p4x4_idx.load_episodes_to_gpu(lib_test_gids, device=torch.device("cpu"))
    step_off = torch.arange(CHUNK_FRAMES_S4)[None, :]

    # Map LIBERO 5-way stage (0=app,1=grasp,2=carry,3=rel,4=retreat) -> 4-way (clamp 4->3)
    lib_cc_l, lib_cf_l, lib_stg_l, lib_vz_l = [], [], [], []
    for gid in lib_test_gids:
        off, ln = loc_lib[gid]
        ep_s4 = s4_lib_cpu[off : off + ln]
        M = len(lib_gt_all[gid]["chunks"])
        base = torch.arange(M)[:, None] * CHUNK_FRAMES_S4 + step_off
        lib_cc_l.append(ep_s4[base.clamp_max(ln - 1)])
        lib_cf_l.append(ep_s4[(base + CHUNK_FRAMES_S4).clamp_max(ln - 1)])
        for ch in lib_gt_all[gid]["chunks"]:
            lib_stg_l.append(min(int(ch["macro_stage"]), 3))
            lib_vz_l.append(float(ch["descent_vz_cms"]))
    LIB_CC = torch.cat(lib_cc_l, dim=0)
    LIB_CF = torch.cat(lib_cf_l, dim=0)
    LIB_STG = np.array(lib_stg_l, dtype=np.int64)
    LIB_VZ = np.array(lib_vz_l, dtype=np.float32)

    val_packs = _build_lightweight_val_packs(droid_cache_dir=droid_cache_dir, val_clips=512)
    rl_bank = torch.load(SHARED_ROBOLAB_BANK, map_location="cpu", weights_only=False)

    eval_models = list(dict.fromkeys(["lam_base", "d3_cell_reuse", "d13_lam", "d13_reuse"] + list(models)))
    all_res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}}

    for mk in eval_models:
        art = resolve_model_artifacts(mk, seed=seed)
        enc_ckpt = art.get("encoder_ckpt")
        if enc_ckpt is None or not Path(enc_ckpt).is_file():
            continue
        ta = time.monotonic()
        enc, _ = load_d13_2_frozen_encoder(enc_ckpt, device=device)

        # 1. Encode or load RoboLab chunks -> (N_rl, 32, 768)
        rl_cc_path = robolab_chunk_cache_path(mk, seed)
        if rl_cc_path.is_file():
            rl_pl = torch.load(rl_cc_path, map_location="cpu", weights_only=False)
            RL_Z = rl_pl["chunk_latents"].float()
            # Re-align chunk ordering to rl_gt["episodes"]
            rl_spans = rl_pl["ep_chunk_spans"]
            RL_Z = torch.cat([RL_Z[rl_spans[int(r["ep_id"])][0] : rl_spans[int(r["ep_id"])][0] + rl_spans[int(r["ep_id"])][1]] for r in rl_gt["episodes"]], dim=0)
        else:
            p_s3 = rl_bank["patches_s3"]
            sp_s3 = rl_bank["ep_s3_spans"]
            rl_z_list = []
            for rec in rl_gt["episodes"]:
                off, ln = sp_s3[int(rec["ep_id"])]
                rl_z_list.append(enc.encode_s4_episode_to_chunks(p_s3[off : off + ln], batch_chunks=128, use_bf16=True).cpu())
            RL_Z = torch.cat(rl_z_list, dim=0).float()

        assert len(RL_Z) == len(rl_gt["stage"]), f"RoboLab chunk count mismatch: {len(RL_Z)} vs {len(rl_gt['stage'])}"

        RL_ctx_pool = RL_Z[:, :, :CTX_DIM].mean(dim=1).numpy()
        RL_op_pool = RL_Z[:, :, CTX_DIM:].mean(dim=1).numpy()
        RL_full_pool = RL_Z.mean(dim=1).numpy()

        # RoboLab geometry (EV_eRank, SV_eRank, std, aniso) on held-out episodes
        rl_geom_op = compute_token_geom_full(RL_Z[is_ev, :, CTX_DIM:])
        rl_geom_ctx = compute_token_geom_full(RL_Z[is_ev, :, :CTX_DIM])

        # RoboLab probes: Object discrimination, Target discrimination, Same-scene CF pairs, Stage F1, Motion R²
        rl_probes: Dict[str, Any] = {}
        for fnm, X in (("z_ctx", RL_ctx_pool), ("z_op", RL_op_pool), ("full", RL_full_pool)):
            # Object 8-way accuracy
            clf_o = RidgeClassifier(alpha=100.0).fit(X[is_tr], rl_gt["obj_id"][is_tr])
            obj_acc = float((clf_o.predict(X[is_ev]) == rl_gt["obj_id"][is_ev]).mean())

            # Target accuracy
            clf_t = RidgeClassifier(alpha=100.0).fit(X[is_tr], rl_gt["tgt_id"][is_tr])
            tgt_acc = float((clf_t.predict(X[is_ev]) == rl_gt["tgt_id"][is_ev]).mean())

            # Same-scene object-CF accuracy (foodpacking box vs can; butter vs raisin)
            obj_cf_accs = []
            for sc in ("foodpacking_1bin_1box_1can.usda", "butter_raisin_box_grey_bin.usda"):
                m_tr_s = is_tr & (rl_gt["scenes"] == sc)
                m_ev_s = is_ev & (rl_gt["scenes"] == sc)
                if m_tr_s.sum() > 20 and m_ev_s.sum() > 10:
                    c_s = RidgeClassifier(alpha=100.0).fit(X[m_tr_s], rl_gt["obj_id"][m_tr_s])
                    obj_cf_accs.append(float((c_s.predict(X[m_ev_s]) == rl_gt["obj_id"][m_ev_s]).mean()))

            # Same-scene destination-CF accuracy (mustard left vs right bin; fruits onion bowl vs plate)
            tgt_cf_accs = []
            for sc in ("two_bin.usda", "fruits_in_basket.usda"):
                m_tr_s = is_tr & (rl_gt["scenes"] == sc)
                m_ev_s = is_ev & (rl_gt["scenes"] == sc)
                if m_tr_s.sum() > 20 and m_ev_s.sum() > 10:
                    c_s = RidgeClassifier(alpha=100.0).fit(X[m_tr_s], rl_gt["tgt_id"][m_tr_s])
                    tgt_cf_accs.append(float((c_s.predict(X[m_ev_s]) == rl_gt["tgt_id"][m_ev_s]).mean()))

            # 4-way manipulation stage macro-F1 & acc
            clf_st = RidgeClassifier(alpha=100.0).fit(X[is_tr], rl_gt["stage"][is_tr])
            pred_st = clf_st.predict(X[is_ev])
            stg_acc = float((pred_st == rl_gt["stage"][is_ev]).mean())
            stg_f1 = float(f1_score(rl_gt["stage"][is_ev], pred_st, average="macro"))

            # Motion R² (3D ee disp+speed, 7D joint delta, full 12D)
            mot_ee_r2 = _fit_ridge_r2(X[is_tr], rl_gt["motion_12d"][is_tr, :4], X[is_ev], rl_gt["motion_12d"][is_ev, :4])
            mot_j7_r2 = _fit_ridge_r2(X[is_tr], rl_gt["motion_12d"][is_tr, 4:11], X[is_ev], rl_gt["motion_12d"][is_ev, 4:11])
            mot_all12_r2 = _fit_ridge_r2(X[is_tr], rl_gt["motion_12d"][is_tr], X[is_ev], rl_gt["motion_12d"][is_ev])

            rl_probes[fnm] = {
                "obj_acc_pct": round(100.0 * obj_acc, 2),
                "tgt_acc_pct": round(100.0 * tgt_acc, 2),
                "same_scene_obj_cf_acc_pct": round(100.0 * float(np.mean(obj_cf_accs)), 2) if obj_cf_accs else None,
                "same_scene_tgt_cf_acc_pct": round(100.0 * float(np.mean(tgt_cf_accs)), 2) if tgt_cf_accs else None,
                "stage_acc_pct": round(100.0 * stg_acc, 2),
                "stage_macro_f1": round(stg_f1, 4),
                "motion_ee4_r2": round(mot_ee_r2, 4),
                "motion_j7_r2": round(mot_j7_r2, 4),
                "motion_all12_r2": round(mot_all12_r2, 4),
            }

        # 2. Cross-Domain Behavior Retrieval: LIBERO <-> RoboLab in z_op!
        lib_zop_l = []
        for s in range(0, len(LIB_CC), 128):
            e = min(s + 128, len(LIB_CC))
            r = enc.forward_chunks(LIB_CC[s:e].to(device).float(), LIB_CF[s:e].to(device).float())
            lib_zop_l.append(r["z_op"].mean(dim=1).cpu())
        LIB_OP = F.normalize(torch.cat(lib_zop_l, dim=0).float(), dim=-1, eps=1e-6)
        RL_EV_OP = F.normalize(torch.from_numpy(RL_op_pool[is_ev]).float(), dim=-1, eps=1e-6)
        RL_EV_STG = rl_gt["stage"][is_ev]
        RL_EV_VZ = rl_gt["motion_12d"][is_ev, 2]  # d_ee_z in cm

        sim_lr = (LIB_OP @ RL_EV_OP.T).numpy()  # (N_lib, N_rl_ev)
        nn_l2r = sim_lr.argmax(axis=1)
        nn_r2l = sim_lr.argmax(axis=0)
        top5_l2r = np.argpartition(-sim_lr, 5, axis=1)[:, :5]
        top5_r2l = np.argpartition(-sim_lr, 5, axis=0)[:5, :].T

        # Stage agreement & vertical-motion correlation across LIBERO <-> RoboLab!
        stg_l2r_t1 = float((LIB_STG == RL_EV_STG[nn_l2r]).mean())
        stg_r2l_t1 = float((RL_EV_STG == LIB_STG[nn_r2l]).mean())
        stg_l2r_t5 = float((RL_EV_STG[top5_l2r] == LIB_STG[:, None]).any(axis=1).mean())
        stg_r2l_t5 = float((LIB_STG[top5_r2l] == RL_EV_STG[:, None]).any(axis=1).mean())
        chance_stg = float(sum((LIB_STG == c).mean() * (RL_EV_STG == c).mean() for c in range(4)))

        vz_corr_l2r = float(np.corrcoef(LIB_VZ, RL_EV_VZ[top5_l2r].mean(axis=1))[0, 1])
        vz_corr_r2l = float(np.corrcoef(RL_EV_VZ, LIB_VZ[top5_r2l].mean(axis=1))[0, 1])

        # 3. LIBERO vs DROID domain alignment (centroid cos, linear MMD^2, domain linear probe AUROC)
        zop_lib_val, zop_dro_val = [], []
        for sk in ("libero_chain", "libero_combination", "droid"):
            pk = val_packs[sk]
            zl = []
            for s in range(0, len(pk["clip_curr"]), 128):
                e = min(s + 128, len(pk["clip_curr"]))
                r = enc.forward_chunks(pk["clip_curr"][s:e].to(device).float(), pk["clip_fut"][s:e].to(device).float())
                zl.append(r["z_op"].mean(dim=1).cpu().numpy())
            arr_z = np.concatenate(zl, axis=0)
            if sk.startswith("libero"):
                zop_lib_val.append(arr_z)
            else:
                zop_dro_val.append(arr_z)
        ZL_v = np.concatenate(zop_lib_val, axis=0)[:512]
        ZD_v = np.concatenate(zop_dro_val, axis=0)[:512]
        ZL_n = ZL_v / np.maximum(np.linalg.norm(ZL_v, axis=-1, keepdims=True), 1e-8)
        ZD_n = ZD_v / np.maximum(np.linalg.norm(ZD_v, axis=-1, keepdims=True), 1e-8)
        ml, md = ZL_n.mean(axis=0), ZD_n.mean(axis=0)
        cent_cos = float(np.dot(ml, md) / max(np.linalg.norm(ml) * np.linalg.norm(md), 1e-12))
        mmd2 = float(np.sum((ml - md) ** 2))
        X_dom = np.concatenate([ZL_n, ZD_n], axis=0)
        y_dom = np.array([0] * len(ZL_n) + [1] * len(ZD_n))
        g_dom = np.arange(len(y_dom))
        dom_aurocs = []
        for tr_i, te_i in GroupKFold(n_splits=5).split(X_dom, y_dom, g_dom):
            c_d = LogisticRegression(max_iter=200).fit(X_dom[tr_i], y_dom[tr_i])
            dom_aurocs.append(float(roc_auc_score(y_dom[te_i], c_d.predict_proba(X_dom[te_i])[:, 1])))

        # 4. DROID Cross-View Consistency (shared wrist vs strict zero-shared-wrist!)
        xview = _eval_droid_cross_view_consistency(enc, val_packs["droid_paired_views"], device=device)

        all_res["models"][mk] = {
            "label": art["label"],
            "saliency_mode": enc.saliency_mode,
            "robolab_geom_z_op": rl_geom_op,
            "robolab_geom_z_ctx": rl_geom_ctx,
            "robolab_probes": rl_probes,
            "cross_domain_behavior_retrieval": {
                "libero_to_robolab_stage_top1_pct": round(100.0 * stg_l2r_t1, 2),
                "robolab_to_libero_stage_top1_pct": round(100.0 * stg_r2l_t1, 2),
                "libero_to_robolab_stage_top5_pct": round(100.0 * stg_l2r_t5, 2),
                "robolab_to_libero_stage_top5_pct": round(100.0 * stg_r2l_t5, 2),
                "stage_chance_top1_pct": round(100.0 * chance_stg, 2),
                "libero_to_robolab_vz_corr": round(vz_corr_l2r, 4),
                "robolab_to_libero_vz_corr": round(vz_corr_r2l, 4),
            },
            "libero_droid_alignment": {
                "centroid_cos": round(cent_cos, 4),
                "linear_mmd2": round(mmd2, 5),
                "domain_linear_auroc": round(float(np.mean(dom_aurocs)), 4),
            },
            "droid_cross_view": xview,
            "elapsed_sec": round(time.monotonic() - ta, 1),
        }
        atomic_write_json(all_res, out_path)
        print(
            f"[Diag:RL+XDom:{mk:13s}] RL z_op EV/SV={rl_geom_op['ev_erank_tok']}/{rl_geom_op['sv_erank_tok']} | "
            f"ObjCF={rl_probes['full']['same_scene_obj_cf_acc_pct']}% TgtCF={rl_probes['full']['same_scene_tgt_cf_acc_pct']}% "
            f"StgF1={rl_probes['z_op']['stage_macro_f1']:.3f} MotR2={rl_probes['z_op']['motion_all12_r2']:.3f} | "
            f"XDomStg(L->R)={100*stg_l2r_t1:.1f}% vzCorr={vz_corr_l2r:+.3f} | "
            f"DROID ZW-R1={xview['zero_wrist_L0_vs_R0']['r1_pct']:.1f}% ({all_res['models'][mk]['elapsed_sec']}s)",
            flush=True,
        )
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    all_res["total_elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(all_res, out_path)
    return out_path


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=list(D13_2_VARIANTS))
    p.add_argument(
        "--stages", nargs="+", default=["all"],
        choices=("all", "cross_domain_reuse", "gt_coverage", "repr_and_probes", "robolab_and_cross_domain"),
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--droid-cache-dir", type=Path, default=None)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    stages = (
        ["cross_domain_reuse", "gt_coverage", "repr_and_probes", "robolab_and_cross_domain"]
        if "all" in args.stages
        else list(args.stages)
    )
    if "cross_domain_reuse" in stages:
        run_cross_domain_reuse_stage(args.models, args.seed, device, droid_cache_dir=args.droid_cache_dir)
    if "gt_coverage" in stages:
        run_gt_coverage_and_heatmaps_stage(args.models, args.seed, device, droid_cache_dir=args.droid_cache_dir)
    if "repr_and_probes" in stages:
        run_repr_and_probes_stage(args.models, args.seed, device)
    if "robolab_and_cross_domain" in stages:
        run_robolab_and_cross_domain_stage(args.models, args.seed, device, droid_cache_dir=args.droid_cache_dir)


if __name__ == "__main__":
    main()
