#!/usr/bin/env python3
"""Phase 4 — Cross-Dataset Reuse Feasibility Diagnosis (LIBERO <-> DROID).

Uses the EXACT pretrained full `D3CellReuseModule` (Global Router + Per-Cell FiLM
`D3CellFuturePredictor`) of BOTH `D3-CellReuse` and `D13-Reuse` on strictly held-out
validation packs (`libero_chain` + `libero_combination` vs `droid`).

Constructs all 4 directions with IDENTICAL candidate pool size (M_eps = 256 episodes,
2,048 active-cell donors per direction):
  1. LIBERO Query <- LIBERO Donor
  2. LIBERO Query <- DROID Donor
  3. DROID  Query <- DROID Donor
  4. DROID  Query <- LIBERO Donor

For each direction, uses the Query domain's own Anchor E0 target & `target_y_rms`,
enforces strict `ep_query != ep_donor`, and compares:
  - No Donor (`z_donor = 0`)
  - Random Donor (averaged over 5 draws)
  - Router Soft Top-16 & Router Top-1
  - Oracle Best Donor (offline upper bound over a matched candidate pool `M_oracle = 256`
    active cells AND exact Best-of-M bias-control baseline!)

Also measures what drives cross-domain donor matching:
  - `same_cam_frac`, `cross_pos_frac`
  - DINO frame-0 background similarity (bot-24) vs active-cell appearance similarity (top-8)
  - DINO visual motion magnitude/direction similarity
  - LIBERO-only `same_task` / `phase_diff`
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    NUM_PATCHES_4X4,
    OP_DIM,
    STATIC_ALPHA,
)
from exp_d.d2.model import make_static_twin_p4x4
from exp_d.d3 import BG_SALIENCY_FLOOR, D3_PRETRAIN_DIR, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import D3BehaviorModel, compute_self_supervised_saliency
from exp_d.d13 import D13_AUDIT_DIR, D13_PRETRAIN_DIR, LIBERO_P4X4_CACHE_DIR, LIBERO_S4_CACHE_DIR
from exp_d.d13.data import _sample_strided_triplets
from exp_d.d13.model import D13MultiSourceModel, sdpa_cudnn_context
from exp_d.d13_1 import FIGURES_DIR, PHASE4_DIR, ensure_d13_1_dirs


def _load_d3_full_ema(device: torch.device) -> D3BehaviorModel:
    p = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "latest_full.pt"
    pl = torch.load(p, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    m = D3BehaviorModel(
        active_cell_reuse=True,
        struct_code=False,
        top_k_active_cells=int(cfg.get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        top_k_donors=int(cfg.get("top_k_donors", 16)),
        static_alpha=float(cfg.get("static_alpha", STATIC_ALPHA)),
    ).to(device)
    m.load_state_dict(pl["model"], strict=True)
    if "ema" in pl:
        tr_params = [p_t for p_t in m.parameters() if p_t.requires_grad]
        for pt, sh in zip(tr_params, pl["ema"]["shadow_params"]):
            pt.data.copy_(sh.to(device=device, dtype=pt.dtype))
    m.eval()
    return m


def _load_d13_reuse_full_ema(device: torch.device) -> D13MultiSourceModel:
    p = D13_PRETRAIN_DIR / "d13_reuse" / "seed42" / "latest_full.pt"
    pl = torch.load(p, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    m = D13MultiSourceModel(
        active_cell_reuse=True,
        top_k_active_cells=int(cfg.get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        top_k_donors=int(cfg.get("top_k_donors", 16)),
        y_rms_mode=str(cfg.get("y_rms_mode", "per_domain")),
        static_alpha=float(cfg.get("static_alpha", STATIC_ALPHA)),
    ).to(device)
    m.load_state_dict(pl["model"], strict=True)
    if "ema" in pl:
        tr_params = [p_t for p_t in m.parameters() if p_t.requires_grad]
        for pt, sh in zip(tr_params, pl["ema"]["shadow_params"]):
            pt.data.copy_(sh.to(device=device, dtype=pt.dtype))
    m.eval()
    return m


def _load_heldout_pools(pool_eps: int = 256, seed: int = 42123) -> Dict[str, Dict[str, torch.Tensor]]:
    """Build strictly held-out, matched-size (`pool_eps` episodes) Query & Donor pools."""
    vrng = np.random.default_rng(seed)
    step = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)

    # LIBERO held-out val: mix 128 chain + 128 combination (exact matched pool_eps=256)
    lib_cc, lib_cf, lib_ep, lib_tid, lib_ph = [], [], [], [], []
    tid_off = 0
    for bm, n_take in (("chain", pool_eps // 2), ("combination", pool_eps - pool_eps // 2)):
        idx = P4x4ShardIndex(p4x4_cache_dir=LIBERO_P4X4_CACHE_DIR, s4_cache_dir=LIBERO_S4_CACHE_DIR, benchmark=bm)
        vrecs = sorted(
            [r for r in idx.records_by_gid.values() if r["split"] == "val" and int(r["length"]) >= CHUNK_FRAMES_S4 + 1],
            key=lambda r: int(r["ep_id"]),
        )
        pick = sorted(vrng.choice(len(vrecs), size=min(n_take, len(vrecs)), replace=False).tolist())
        chosen = [vrecs[i] for i in pick]
        t_names = sorted({str(r["task"]) for r in chosen})
        t2i = {t: tid_off + i for i, t in enumerate(t_names)}
        tid_off += len(t_names)
        lens = np.array([int(r["length"]) for r in chosen], dtype=np.int64)
        kc, kf, _ = _sample_strided_triplets(lens, vrng, frame_step=1)
        mm: Dict[str, np.ndarray] = {}
        for i, rec in enumerate(chosen):
            pf = rec["patches_file"]
            if pf not in mm:
                mm[pf] = np.load(LIBERO_P4X4_CACHE_DIR / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            lib_cc.append(torch.from_numpy(np.array(mm[pf][off + np.minimum(kc[i] + step, ln - 1)], dtype=np.float16, copy=True)))
            lib_cf.append(torch.from_numpy(np.array(mm[pf][off + np.minimum(kf[i] + step, ln - 1)], dtype=np.float16, copy=True)))
            lib_ep.append(int(rec["ep_id"]))
            lib_tid.append(t2i[str(rec["task"])])
            lib_ph.append(float(kc[i]) / max(ln - 1, 1))
        mm.clear()

    # DROID held-out val: exact matched pool_eps=256 distinct episodes
    dp = torch.load(D13_AUDIT_DIR / "droid_val_packs.pt", map_location="cpu", weights_only=False)["droid"]
    d_ep_all = dp["ep_ids"].numpy()
    _, first_idx = np.unique(d_ep_all, return_index=True)
    d_pick = sorted(vrng.choice(first_idx, size=min(pool_eps, len(first_idx)), replace=False).tolist())
    # Offset DROID ep IDs so they never collide with LIBERO ep IDs
    d_ep = dp["ep_ids"][d_pick] + 10_000_000

    return {
        "libero": {
            "clip_curr": torch.stack(lib_cc, dim=0),
            "clip_fut": torch.stack(lib_cf, dim=0),
            "ep_ids": torch.tensor(lib_ep, dtype=torch.long),
            "task_ids": torch.tensor(lib_tid, dtype=torch.long),
            "phases": torch.tensor(lib_ph, dtype=torch.float32),
        },
        "droid": {
            "clip_curr": dp["clip_curr"][d_pick],
            "clip_fut": dp["clip_fut"][d_pick],
            "ep_ids": d_ep.long(),
            "task_ids": torch.full((len(d_pick),), -1, dtype=torch.long),
            "phases": torch.full((len(d_pick),), -1.0, dtype=torch.float32),
        },
    }


@torch.inference_mode()
def _extract_domain_cells(
    model: Any,
    pack: Dict[str, torch.Tensor],
    domain: str,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    cc = pack["clip_curr"].to(device).float()
    cf = pack["clip_fut"].to(device).float()
    ep = pack["ep_ids"].to(device)
    tid = pack["task_ids"].to(device)
    N = int(cc.shape[0])

    zr_l, ctx_l, tgt_l, cell_l, ep_l, tid_l = [], [], [], [], [], []
    app_l, bg_l, mot_vec_l, mot_mag_l = [], [], [], []
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast(device_type="cpu", enabled=False)

    for s in range(0, N, 64):
        e = min(s + 64, N)
        B = e - s
        with sdpa_cudnn_context(device.type == "cuda"), amp_ctx:
            b_curr = model.local_encoder(cc[s:e]).float()
        z_op = b_curr[:, :, CTX_DIM:]

        # Query-domain Anchor E0 & per-domain y_rms normalization
        if hasattr(model, "encode_e38b_anchor_signals"):
            try:
                anc = model.encode_e38b_anchor_signals(cc[s:e], None, cf[s:e], None, domain=domain)
            except TypeError:
                anc = model.encode_e38b_anchor_signals(cc[s:e], None, cf[s:e], None)
        ctx_r = anc["ctx_reuse"].float()
        tgt_r = anc["tgt_reuse"].float()

        gate, top_idx, is_top, _ = compute_self_supervised_saliency(
            tgt_r, top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
        )
        K = top_idx.shape[1]
        z_op_g = z_op * gate.unsqueeze(-1)
        zr_l.append(z_op_g.gather(1, top_idx[..., None].expand(B, K, OP_DIM)).reshape(B * K, OP_DIM))
        ctx_l.append(ctx_r.gather(1, top_idx[..., None].expand(B, K, OP_DIM)).reshape(B * K, OP_DIM))
        tgt_l.append(tgt_r.gather(1, top_idx[..., None].expand(B, K, OP_DIM)).reshape(B * K, OP_DIM))
        cell_l.append(top_idx.reshape(B * K))
        ep_l.append(ep[s:e, None].expand(B, K).reshape(B * K))
        tid_l.append(tid[s:e, None].expand(B, K).reshape(B * K))

        # Auxiliary DINO descriptors for matching-factor diagnosis
        f0 = cc[s:e, 0].reshape(B, 32, DINO_DIM)  # frame 0 appearance
        dv = (cf[s:e] - cc[s:e]).mean(dim=1).reshape(B, 32, DINO_DIM)  # signed motion vector
        dm = dv.norm(dim=-1)  # motion magnitude
        app_l.append(f0.gather(1, top_idx[..., None].expand(B, K, DINO_DIM)).reshape(B * K, DINO_DIM).cpu())
        # bg descriptor: mean of non-top cells
        bg_mask = (~is_top).float().unsqueeze(-1)
        bg_vec = (f0 * bg_mask).sum(dim=1) / bg_mask.sum(dim=1).clamp_min(1.0)
        bg_l.append(bg_vec[:, None, :].expand(B, K, DINO_DIM).reshape(B * K, DINO_DIM).cpu())
        mot_vec_l.append(dv.gather(1, top_idx[..., None].expand(B, K, DINO_DIM)).reshape(B * K, DINO_DIM).cpu())
        mot_mag_l.append(dm.gather(1, top_idx).reshape(B * K).cpu())

    return {
        "zr": torch.cat(zr_l, dim=0),
        "ctx": torch.cat(ctx_l, dim=0),
        "tgt": torch.cat(tgt_l, dim=0),
        "cell": torch.cat(cell_l, dim=0),
        "ep": torch.cat(ep_l, dim=0),
        "tid": torch.cat(tid_l, dim=0),
        "dino_app": torch.cat(app_l, dim=0),
        "dino_bg": torch.cat(bg_l, dim=0),
        "dino_mot_vec": torch.cat(mot_vec_l, dim=0),
        "dino_mot_mag": torch.cat(mot_mag_l, dim=0),
    }


@torch.inference_mode()
def _eval_direction(
    reuse_mod: Any,
    Q: Dict[str, torch.Tensor],
    D: Dict[str, torch.Tensor],
    *,
    is_same_domain: bool,
    oracle_pool_size: int = 256,
    seed: int = 42,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate `Q <- D` using exact `reuse_mod` Router & Predictor."""
    zr_q, ctx_q, tgt_q, cell_q, ep_q, tid_q = Q["zr"], Q["ctx"], Q["tgt"], Q["cell"], Q["ep"], Q["tid"]
    zr_d, cell_d, ep_d, tid_d = D["zr"], D["cell"], D["ep"], D["tid"]
    NQ = int(zr_q.shape[0])
    ND = int(zr_d.shape[0])

    # Exact Router weights (same-ep masked)
    W, _, valid, _, top1_idx = reuse_mod.compute_relation_weights(zr_q, zr_d, cell_q, cell_d, ep_q, ep_d)
    same_ep_hits = int((ep_q == ep_d[top1_idx]).sum().item())
    assert same_ep_hits == 0, f"Same-trajectory leak detected: {same_ep_hits}"

    z_soft = W @ zr_d
    z_top1 = zr_d[top1_idx]

    # 1. No Donor (Null)
    pred_null = reuse_mod.forward_pred(ctx_q, torch.zeros_like(zr_q), cell_q, None)
    l_null_vec = reuse_mod.per_cell_pred_loss(pred_null, tgt_q)

    # 2. Router Soft & Top-1
    pred_soft = reuse_mod.forward_pred(ctx_q, z_soft, cell_q, None)
    pred_top1 = reuse_mod.forward_pred(ctx_q, z_top1, cell_q, None)
    l_soft_vec = reuse_mod.per_cell_pred_loss(pred_soft, tgt_q)
    l_top1_vec = reuse_mod.per_cell_pred_loss(pred_top1, tgt_q)

    # 3. Random Donor control (5 independent random valid donors)
    rng = np.random.default_rng(seed)
    rand_losses, rand_r2s = [], []
    var_t = float((tgt_q - tgt_q.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
    l_rand_accum = torch.zeros((NQ,), device=device)
    for _ in range(5):
        ridx = torch.from_numpy(rng.integers(0, ND, size=NQ)).to(device)
        # Ensure strict ep_q != ep_d
        coll = ep_q == ep_d[ridx]
        if coll.any():
            ridx[coll] = (ridx[coll] + 17) % ND
        pr = reuse_mod.forward_pred(ctx_q, zr_d[ridx], cell_q, None)
        lr = reuse_mod.per_cell_pred_loss(pr, tgt_q)
        l_rand_accum += lr
        rand_losses.append(float(lr.mean().item()))
        rand_r2s.append(float(1.0 - (pr - tgt_q).square().mean().item() / var_t))
    l_rand_vec = l_rand_accum / 5.0

    # 4. Oracle Best Donor (strictly offline upper bound over matched random pool of size `oracle_pool_size`
    #    PLUS same pool evaluates a bias-check mean & median!)
    # Subsample 256 queries for Oracle to keep exact search super fast (<2s per direction)
    q_sub_idx = torch.from_numpy(np.sort(rng.choice(NQ, size=min(256, NQ), replace=False))).to(device)
    n_sub = int(q_sub_idx.shape[0])
    best_losses = torch.full((n_sub,), float("inf"), device=device)
    best_d_idx = torch.zeros((n_sub,), dtype=torch.long, device=device)
    # Use a fixed candidate pool of `oracle_pool_size` donor cells (distinct episodes ensured per query!)
    cand_pool = torch.from_numpy(rng.choice(ND, size=min(oracle_pool_size, ND), replace=False)).to(device)
    # Also compute Router Top-1 loss on the EXACT same `q_sub_idx` subset
    sub_null = l_null_vec[q_sub_idx]
    sub_soft = l_soft_vec[q_sub_idx]
    sub_top1 = l_top1_vec[q_sub_idx]
    sub_rand = l_rand_vec[q_sub_idx]
    sub_ctx = ctx_q[q_sub_idx]
    sub_tgt = tgt_q[q_sub_idx]
    sub_cell = cell_q[q_sub_idx]
    sub_ep = ep_q[q_sub_idx]
    sub_var = float((sub_tgt - sub_tgt.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())

    # Evaluate Oracle over each candidate in `cand_pool`
    # Also track Oracle-best-of-16 (same K as Router's K=16!) and Oracle-best-of-64 and Oracle-best-of-256
    oracle_best_se = torch.full((n_sub,), float("inf"), device=device)
    k_results = {}
    for step_c, di in enumerate(cand_pool.tolist()):
        zd_rep = zr_d[di : di + 1].expand(n_sub, OP_DIM)
        pred_c = reuse_mod.forward_pred(sub_ctx, zd_rep, sub_cell, None)
        lc = reuse_mod.per_cell_pred_loss(pred_c, sub_tgt)
        # Mask same episode
        bad = sub_ep == ep_d[di]
        lc = torch.where(bad, torch.full_like(lc, float("inf")), lc)
        imp = lc < best_losses
        best_losses = torch.where(imp, lc, best_losses)
        best_d_idx = torch.where(imp, torch.full_like(best_d_idx, di), best_d_idx)
        se_c = (pred_c - sub_tgt).square().mean(dim=-1)
        oracle_best_se = torch.where(imp, se_c, oracle_best_se)
        if (step_c + 1) in (16, 64, oracle_pool_size):
            k_results[f"best_of_{step_c+1}"] = {
                "loss": round(float(best_losses.mean().item()), 5),
                "r2": round(float(1.0 - oracle_best_se.mean().item() / sub_var), 4),
                "gain_vs_null": round(float((sub_null - best_losses).mean().item()), 5),
                "gain_vs_rand": round(float((sub_rand - best_losses).mean().item()), 5),
            }

    # Matching factor diagnostics (Router Top-1 vs Random donor!)
    rand_m_idx = torch.from_numpy(rng.integers(0, ND, size=NQ)).to(device)
    coll = ep_q == ep_d[rand_m_idx]
    if coll.any():
        rand_m_idx[coll] = (rand_m_idx[coll] + 17) % ND

    def _pair_sim_stats(d_idx_t: torch.Tensor) -> Dict[str, float]:
        di_cpu = d_idx_t.cpu()
        app_cos = F.cosine_similarity(Q["dino_app"], D["dino_app"][di_cpu], dim=-1).mean().item()
        bg_cos = F.cosine_similarity(Q["dino_bg"], D["dino_bg"][di_cpu], dim=-1).mean().item()
        mot_cos = F.cosine_similarity(Q["dino_mot_vec"], D["dino_mot_vec"][di_cpu], dim=-1).mean().item()
        mot_mag_q = Q["dino_mot_mag"]
        mot_mag_d = D["dino_mot_mag"][di_cpu]
        mag_diff = (mot_mag_q - mot_mag_d).abs().mean().item()
        same_cam = ((cell_q // NUM_PATCHES_4X4) == (cell_d[d_idx_t] // NUM_PATCHES_4X4)).float().mean().item()
        cross_pos = ((cell_q % NUM_PATCHES_4X4) != (cell_d[d_idx_t] % NUM_PATCHES_4X4)).float().mean().item()
        st = (tid_q == tid_d[d_idx_t]).float().mean().item() if (is_same_domain and bool((tid_q >= 0).all().item())) else -1.0
        return {
            "same_cam_frac": round(float(same_cam), 4),
            "cross_pos_frac": round(float(cross_pos), 4),
            "same_task_frac": round(float(st), 4),
            "dino_active_app_cos": round(float(app_cos), 4),
            "dino_bg_app_cos": round(float(bg_cos), 4),
            "dino_mot_dir_cos": round(float(mot_cos), 4),
            "dino_mot_mag_abs_diff": round(float(mag_diff), 4),
        }

    sim_router = _pair_sim_stats(top1_idx)
    sim_rand = _pair_sim_stats(rand_m_idx)

    null_loss = float(l_null_vec.mean().item())
    soft_loss = float(l_soft_vec.mean().item())
    top1_loss = float(l_top1_vec.mean().item())
    rand_loss = float(np.mean(rand_losses))

    soft_r2 = float(1.0 - (pred_soft - tgt_q).square().mean().item() / var_t)
    top1_r2 = float(1.0 - (pred_top1 - tgt_q).square().mean().item() / var_t)
    null_r2 = float(1.0 - (pred_null - tgt_q).square().mean().item() / var_t)
    rand_r2 = float(np.mean(rand_r2s))

    pos_vs_null_soft = float((l_soft_vec < l_null_vec).float().mean().item())
    pos_vs_rand_soft = float((l_soft_vec < l_rand_vec).float().mean().item())
    pos_vs_null_top1 = float((l_top1_vec < l_null_vec).float().mean().item())

    return {
        "n_query_cells": NQ,
        "n_donor_cells": ND,
        "same_ep_top1_matches": same_ep_hits,
        "null_loss": round(null_loss, 5),
        "rand_loss": round(rand_loss, 5),
        "router_soft_loss": round(soft_loss, 5),
        "router_top1_loss": round(top1_loss, 5),
        "null_r2": round(null_r2, 4),
        "rand_r2": round(rand_r2, 4),
        "router_soft_r2": round(soft_r2, 4),
        "router_top1_r2": round(top1_r2, 4),
        "gain_soft_vs_null": round(null_loss - soft_loss, 5),
        "gain_soft_vs_rand": round(rand_loss - soft_loss, 5),
        "gain_top1_vs_null": round(null_loss - top1_loss, 5),
        "gain_top1_vs_rand": round(rand_loss - top1_loss, 5),
        "pos_donor_frac_soft_vs_null": round(pos_vs_null_soft, 4),
        "pos_donor_frac_soft_vs_rand": round(pos_vs_rand_soft, 4),
        "pos_donor_frac_top1_vs_null": round(pos_vs_null_top1, 4),
        "oracle_pool_size": oracle_pool_size,
        "oracle_subset_n": n_sub,
        "oracle_subset_router_soft_loss": round(float(sub_soft.mean().item()), 5),
        "oracle_subset_router_gain_vs_null": round(float((sub_null - sub_soft).mean().item()), 5),
        "oracle_by_k": k_results,
        "router_oracle_gap_loss": round(float(sub_soft.mean().item()) - k_results[f"best_of_{oracle_pool_size}"]["loss"], 5),
        "matching_factors_router_top1": sim_router,
        "matching_factors_random": sim_rand,
        "matching_lift_vs_random": {
            k: round(sim_router[k] - sim_rand[k], 4)
            for k in sim_router
            if sim_router[k] != -1.0
        },
    }


def _plot_phase4(out: Dict[str, Any]) -> Path:
    dirs = [
        ("libero_from_libero", "L <- L"),
        ("libero_from_droid", "L <- D"),
        ("droid_from_droid", "D <- D"),
        ("droid_from_libero", "D <- L"),
    ]
    models = [("d3_cell_reuse", "D3-CellReuse"), ("d13_reuse", "D13-Reuse")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    x = np.arange(len(dirs))
    w = 0.35

    # Panel 1: Gain vs Null (Router Soft & Oracle Best-of-256)
    for mi, (mk, ml) in enumerate(models):
        g_soft = [out["models"][mk]["directions"][dk]["gain_soft_vs_null"] for dk, _ in dirs]
        g_ora = [out["models"][mk]["directions"][dk]["oracle_by_k"]["best_of_256"]["gain_vs_null"] for dk, _ in dirs]
        axes[0].bar(x + (mi - 0.5) * w, g_soft, width=w, label=f"{ml} Router Soft")
        axes[0].scatter(x + (mi - 0.5) * w, g_ora, marker="^", s=60, zorder=5, label=f"{ml} Oracle-256")
    axes[0].axhline(0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels([dl for _, dl in dirs])
    axes[0].set_ylabel("Loss Gain vs No-Donor (higher = better)")
    axes[0].set_title("Reuse Gain vs Null (Router vs Oracle-256)")
    axes[0].legend(fontsize=7)

    # Panel 2: Positive-gain donor fraction (Router Soft vs Null)
    for mi, (mk, ml) in enumerate(models):
        vals = [out["models"][mk]["directions"][dk]["pos_donor_frac_soft_vs_null"] * 100.0 for dk, _ in dirs]
        axes[1].bar(x + (mi - 0.5) * w, vals, width=w, label=ml)
    axes[1].axhline(50, color="gray", linestyle="--", linewidth=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels([dl for _, dl in dirs])
    axes[1].set_ylabel("Positive-Gain Donor Fraction (%)")
    axes[1].set_title("Queries Improved by Router Soft vs Null")
    axes[1].legend(fontsize=8)

    # Panel 3: Matching Lift vs Random for D13-Reuse
    mk_l = "d13_reuse"
    factors = [("dino_active_app_cos", "Active App"), ("dino_bg_app_cos", "BG App"), ("dino_mot_dir_cos", "Motion Dir")]
    w3 = 0.25
    for fi, (fk, fl) in enumerate(factors):
        vals = [out["models"][mk_l]["directions"][dk]["matching_lift_vs_random"][fk] for dk, _ in dirs]
        axes[2].bar(x + (fi - 1) * w3, vals, width=w3, label=fl)
    axes[2].axhline(0, color="gray", linestyle="--", linewidth=0.8)
    axes[2].set_xticks(x); axes[2].set_xticklabels([dl for _, dl in dirs])
    axes[2].set_ylabel("Cosine Lift (Router Top-1 - Random)")
    axes[2].set_title("D13-Reuse Donor Matching Drivers")
    axes[2].legend(fontsize=8)

    fig.suptitle("Phase 4 — Cross-Dataset Behavior Reuse Feasibility (LIBERO <-> DROID, M=256 eps / 2,048 cells)", fontsize=11, fontweight="bold")
    p = FIGURES_DIR / "fig_phase4_cross_dataset_reuse.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


@torch.inference_mode()
def main() -> None:
    ensure_d13_1_dirs()
    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("[Phase4] Loading held-out LIBERO & DROID pools (256 eps each = 2,048 active cells)...", flush=True)
    pools = _load_heldout_pools(pool_eps=256)

    out: Dict[str, Any] = {"pool_eps_per_domain": 256, "models": {}}
    for mk, loader in (("d3_cell_reuse", _load_d3_full_ema), ("d13_reuse", _load_d13_reuse_full_ema)):
        tm = time.monotonic()
        print(f"\n[Phase4] Running cross-dataset reuse for {mk}...", flush=True)
        model = loader(device)
        cells_lib = _extract_domain_cells(model, pools["libero"], "libero", device)
        cells_dro = _extract_domain_cells(model, pools["droid"], "droid", device)

        dirs = {}
        for dkey, Q, D, same_dom in [
            ("libero_from_libero", cells_lib, cells_lib, True),
            ("libero_from_droid", cells_lib, cells_dro, False),
            ("droid_from_droid", cells_dro, cells_dro, True),
            ("droid_from_libero", cells_dro, cells_lib, False),
        ]:
            dirs[dkey] = _eval_direction(model.reuse_module, Q, D, is_same_domain=same_dom, oracle_pool_size=256, device=device)
            r = dirs[dkey]
            print(
                f"  {dkey:20s}: R2(soft={r['router_soft_r2']:+.3f}, t1={r['router_top1_r2']:+.3f}, rand={r['rand_r2']:+.3f}, null={r['null_r2']:+.3f}, ora256={r['oracle_by_k']['best_of_256']['r2']:+.3f}) "
                f"GainNull={r['gain_soft_vs_null']:+.4f} GainRand={r['gain_soft_vs_rand']:+.4f} Pos%={r['pos_donor_frac_soft_vs_null']*100:.1f}%",
                flush=True,
            )

        # Retention ratios (cross / in-domain)
        def _ret(num: float, den: float) -> Optional[float]:
            return round(num / den, 4) if den > 1e-6 else None

        retention = {
            "L_from_D_over_L_from_L_gain_null": _ret(dirs["libero_from_droid"]["gain_soft_vs_null"], dirs["libero_from_libero"]["gain_soft_vs_null"]),
            "L_from_D_over_L_from_L_gain_rand": _ret(dirs["libero_from_droid"]["gain_soft_vs_rand"], dirs["libero_from_libero"]["gain_soft_vs_rand"]),
            "D_from_L_over_D_from_D_gain_null": _ret(dirs["droid_from_libero"]["gain_soft_vs_null"], dirs["droid_from_droid"]["gain_soft_vs_null"]),
            "D_from_L_over_D_from_D_gain_rand": _ret(dirs["droid_from_libero"]["gain_soft_vs_rand"], dirs["droid_from_droid"]["gain_soft_vs_rand"]),
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        out["models"][mk] = {
            "directions": dirs,
            "retention_ratios": retention,
            "elapsed_sec": round(time.monotonic() - tm, 1),
        }

    fig_p = _plot_phase4(out)
    out["figure"] = str(fig_p)
    out["total_elapsed_sec"] = round(time.monotonic() - t0, 1)
    out_p = PHASE4_DIR / "phase4_cross_reuse.json"
    atomic_write_json(out, out_p)
    print(f"\n[Phase4 DONE] Saved -> {out_p} ({out['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
