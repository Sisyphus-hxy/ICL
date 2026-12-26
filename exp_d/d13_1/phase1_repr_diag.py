#!/usr/bin/env python3
"""Phase 1 — Multi-Domain Frozen Representation & Information Retention Diagnosis.

Unifies comparisons of:
  - Main 5 models: `raw_125hz`, `lam_base`, `d3_cell_reuse`, `d13_lam`, `d13_reuse`
  - Saved D13 checkpoints: `stage1_16k`, `stage1_19819`,
    `d13_lam_{39638,59455,79273}`, `d13_reuse_{39638,59455,79273}`

Across domains:
  - `libero_chain` (held-out val, 512 clips)
  - `libero_combination` (held-out val, 512 clips)
  - `droid` (held-out val, 512 clips from `droid_val_packs.pt`)
  - `robolab_sim` (held-out val/test_prompt, 512 clips from `robolab_p4x4_s3_bank.pt`)
  - `robolab_real` (real DROID 1.0.1 prompt episodes used in RoboLab `real_demo`)

Computes:
  1. Geometry (`eRank` centered & uncentered, `std_mean`, `aniso`, `mean_norm`,
     PCA energy at k=1,5,10,50 and k for 50%/90%/99%) for `z_ctx`, `z_op`, `full`
     across FOUR pooling views:
       - `per_cell` (`(N*32, D)`)
       - `fg_pool_top8` (`(N, D)`, weighted mean over Top-8 active cells)
       - `global_mean_pool` (`(N, D)`, exact RoboLab summary metric)
       - `flat_32xD` (`(N, 32*D)`, exact `d13_libero_repr` Gram metric)
     Both BEFORE export gating (`ungated`) and AFTER export gating (`gated`).
  2. Dual-stream CKA and trajectory-disjoint bidirectional Ridge R^2 (`ctx <-> op`)
     for both ungated and gated outputs.
  3. RoboLab offline linear probes (`train -> val` eps) for static object, target
     container, task ID, same-scene pair discrimination, episode phase/progress,
     0.8s joint motion delta, gripper binary state, and grasp/release transition,
     on `z_ctx`, `z_op`, `full` (both ungated and gated).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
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
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATIC_ALPHA,
)
from exp_d.d2.model import make_static_twin_p4x4
from exp_d.d3 import BG_SALIENCY_FLOOR, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import compute_self_supervised_saliency, load_frozen_d3_encoder
from exp_d.d5_2.dense_5hz_bank import pool_s4_episode_to_1_25hz
from exp_d.d12.phase0_audit import heldout_ridge_bidirectional, linear_cka
from exp_d.d13 import (
    D13_AUDIT_DIR,
    D13_PRETRAIN_DIR,
    LIBERO_P4X4_CACHE_DIR,
    LIBERO_S4_CACHE_DIR,
    resolve_droid_cache_dir,
    resolve_model_artifacts,
)
from exp_d.d13.data import _sample_strided_triplets
from exp_d.d13.model import sdpa_cudnn_context
from exp_d.d13.robolab import ROBOLAB_CACHE_DIR, ROBOLAB_REAL_PROMPT_DIR
from exp_d.d13_1 import PHASE1_DIR, ensure_d13_1_dirs


def _geom_from_eigvals(eigvals: np.ndarray, *, centered_std: float, aniso: float, mean_norm: float) -> Dict[str, Any]:
    ev = np.maximum(eigvals.astype(np.float64), 0.0)
    ev = np.sort(ev)[::-1]
    s = np.sqrt(ev)
    s_sum = float(s.sum())
    if s_sum <= 1e-12:
        return {"erank": 0.0, "std_mean": 0.0, "aniso": 0.0, "mean_norm": 0.0}
    p_sv = s / s_sum
    p_sv = p_sv[p_sv > 1e-12]
    erank = float(np.exp(-np.sum(p_sv * np.log(p_sv))))

    ev_sum = float(ev.sum())
    if ev_sum > 1e-12:
        cum = np.cumsum(ev) / ev_sum
        e1 = float(cum[0])
        e5 = float(cum[min(4, len(cum) - 1)])
        e10 = float(cum[min(9, len(cum) - 1)])
        e50 = float(cum[min(49, len(cum) - 1)])
        k50 = int(np.searchsorted(cum, 0.50) + 1)
        k90 = int(np.searchsorted(cum, 0.90) + 1)
        k99 = int(np.searchsorted(cum, 0.99) + 1)
    else:
        e1 = e5 = e10 = e50 = 0.0
        k50 = k90 = k99 = 0

    return {
        "erank": round(erank, 2),
        "std_mean": round(centered_std, 4),
        "aniso": round(aniso, 4),
        "mean_norm": round(mean_norm, 4),
        "pca_e1": round(e1, 4),
        "pca_e5": round(e5, 4),
        "pca_e10": round(e10, 4),
        "pca_e50": round(e50, 4),
        "pca_k50": k50,
        "pca_k90": k90,
        "pca_k99": k99,
    }


def compute_matrix_geom(X: np.ndarray, *, use_gram: bool = False) -> Dict[str, Any]:
    """Exact geometry via covariance (N >= D or not use_gram) or Gram matrix (D >> N)."""
    Xf = X.astype(np.float64, copy=False)
    N, D = Xf.shape
    norms = np.linalg.norm(Xf, axis=1)
    mean_norm = float(norms.mean())

    # Mean pairwise cosine anisotropy (subsampled deterministically if N > 1024)
    if N > 1024:
        rng = np.random.default_rng(42)
        sub_idx = rng.choice(N, size=1024, replace=False)
        Xs = Xf[sub_idx]
        ns = norms[sub_idx]
    else:
        Xs = Xf
        ns = norms
    Xn = Xs / np.maximum(ns[:, None], 1e-8)
    m_vec = Xn.mean(axis=0)
    # exact average off-diagonal cosine: (||sum||^2 - M) / (M*(M-1))
    M = float(Xn.shape[0])
    aniso = float((np.dot(m_vec, m_vec) * M - 1.0) / max(M - 1.0, 1.0))

    Xc = Xf - Xf.mean(axis=0, keepdims=True)
    centered_std = float(np.sqrt(np.mean(Xc ** 2)))

    if use_gram or D > 1024:
        Gc = (Xc @ Xc.T) / max(N - 1, 1)
        ev_c = np.linalg.eigvalsh(Gc)
        Gu = (Xf @ Xf.T) / max(N, 1)
        ev_u = np.linalg.eigvalsh(Gu)
    else:
        Cc = (Xc.T @ Xc) / max(N - 1, 1)
        ev_c = np.linalg.eigvalsh(Cc)
        Cu = (Xf.T @ Xf) / max(N, 1)
        ev_u = np.linalg.eigvalsh(Cu)

    out = _geom_from_eigvals(ev_c, centered_std=centered_std, aniso=aniso, mean_norm=mean_norm)
    # Also compute uncentered eRank (some scripts compute SVD without subtracting mean)
    ev_u = np.maximum(ev_u, 0.0)
    su = np.sqrt(ev_u)
    if su.sum() > 1e-12:
        pu = su / su.sum()
        pu = pu[pu > 1e-12]
        out["erank_uncentered"] = round(float(np.exp(-np.sum(pu * np.log(pu)))), 2)
    else:
        out["erank_uncentered"] = 0.0
    out["n_rows"] = int(N)
    out["dim"] = int(D)
    return out


def compute_all_views_geom(
    Z: torch.Tensor,  # (N, 32, D)
    top8: torch.Tensor,  # (N, 8)
    gate: Optional[torch.Tensor] = None,  # (N, 32)
) -> Dict[str, Any]:
    N, C, D = Z.shape
    z_np = Z.float().cpu().numpy()
    # 1. per-cell (deterministic subsample to <= 8192 rows if huge, exact cov otherwise)
    cell_mat = z_np.reshape(N * C, D)
    # 2. fg_pool_top8 (uniform mean over top-8 cells)
    t8_idx = top8.long().cpu().unsqueeze(-1).expand(N, top8.shape[1], D)
    fg_pool = Z.float().gather(1, t8_idx).mean(dim=1).cpu().numpy()
    # 3. global mean-pool over 32 cells (RoboLab metric!)
    g_pool = z_np.mean(axis=1)
    # 4. flattened (N, 32*D) via Gram matrix
    flat_mat = z_np.reshape(N, C * D)
    return {
        "per_cell": compute_matrix_geom(cell_mat, use_gram=False),
        "fg_pool_top8": compute_matrix_geom(fg_pool, use_gram=False),
        "global_mean_pool": compute_matrix_geom(g_pool, use_gram=False),
        "flat_32xD": compute_matrix_geom(flat_mat, use_gram=True),
    }


def load_domain_val_packs(val_clips: int = 512, seed: int = 42123) -> Dict[str, Dict[str, torch.Tensor]]:
    """Load held-out clips for LIBERO chain/combo, DROID, RoboLab sim, and RoboLab real prompts."""
    packs: Dict[str, Dict[str, torch.Tensor]] = {}
    vrng = np.random.default_rng(seed)
    step = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)

    # 1. LIBERO chain & combination (same seed/selection as D13!)
    for bm in ("chain", "combination"):
        idx = P4x4ShardIndex(p4x4_cache_dir=LIBERO_P4X4_CACHE_DIR, s4_cache_dir=LIBERO_S4_CACHE_DIR, benchmark=bm)
        vrecs = sorted(
            [r for r in idx.records_by_gid.values() if r["split"] == "val" and int(r["length"]) >= CHUNK_FRAMES_S4 + 1],
            key=lambda r: int(r["ep_id"]),
        )
        chosen_idx = vrng.choice(len(vrecs), size=min(val_clips, len(vrecs)), replace=False)
        chosen = [vrecs[i] for i in sorted(chosen_idx.tolist())]
        N = len(chosen)
        cc = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, DINO_DIM), dtype=torch.float16)
        cf = torch.empty((N, CHUNK_FRAMES_S4, 2, 16, DINO_DIM), dtype=torch.float16)
        ep_ids = torch.empty((N,), dtype=torch.long)
        mm: Dict[str, np.ndarray] = {}
        lens = np.array([int(r["length"]) for r in chosen], dtype=np.int64)
        kc, kf, _ = _sample_strided_triplets(lens, vrng, frame_step=1)
        for i, rec in enumerate(chosen):
            pf = rec["patches_file"]
            if pf not in mm:
                mm[pf] = np.load(LIBERO_P4X4_CACHE_DIR / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            cc[i] = torch.from_numpy(np.array(mm[pf][off + np.minimum(kc[i] + step, ln - 1)], dtype=np.float16, copy=True))
            cf[i] = torch.from_numpy(np.array(mm[pf][off + np.minimum(kf[i] + step, ln - 1)], dtype=np.float16, copy=True))
            ep_ids[i] = int(rec["ep_id"])
        mm.clear()
        packs[f"libero_{bm}"] = {"clip_curr": cc, "clip_fut": cf, "ep_ids": ep_ids}

    # 2. DROID val pack (exact prepacked D13 file!)
    dp = torch.load(D13_AUDIT_DIR / "droid_val_packs.pt", map_location="cpu", weights_only=False)
    dpack = dp["droid"]
    packs["droid"] = {
        "clip_curr": dpack["clip_curr"],
        "clip_fut": dpack["clip_fut"],
        "ep_ids": dpack["ep_ids"],
    }

    # 3. RoboLab sim held-out pack (val + test_prompt chunks sampled uniformly across tasks)
    rb_bank = torch.load(ROBOLAB_CACHE_DIR / "robolab_p4x4_s3_bank.pt", map_location="cpu", weights_only=False)
    rb_patches = rb_bank["patches_s3"]  # (N_s3, 2, 16, 768) fp16
    rb_spans = rb_bank["ep_s3_spans"]
    rb_eps = [r for r in rb_bank["manifest"]["episodes"] if r["split"] in ("val", "test_prompt")]
    rrng = np.random.default_rng(seed + 7)
    cand_refs: List[Tuple[int, int]] = []
    for r in rb_eps:
        eid = int(r["ep_id"])
        _, ln = rb_spans[eid]
        m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
        for ci in range(max(1, m - 1)):
            cand_refs.append((eid, ci))
    pick_idx = rrng.choice(len(cand_refs), size=min(val_clips, len(cand_refs)), replace=False)
    N_rb = len(pick_idx)
    cc_rb = torch.empty((N_rb, CHUNK_FRAMES_S4, 2, 16, DINO_DIM), dtype=torch.float16)
    cf_rb = torch.empty((N_rb, CHUNK_FRAMES_S4, 2, 16, DINO_DIM), dtype=torch.float16)
    ep_rb = torch.empty((N_rb,), dtype=torch.long)
    for i, pi in enumerate(sorted(pick_idx.tolist())):
        eid, ci = cand_refs[pi]
        off, ln = rb_spans[eid]
        base = ci * CHUNK_FRAMES_S4 + np.arange(CHUNK_FRAMES_S4, dtype=np.int64)
        ic = np.minimum(base, ln - 1)
        ifu = np.minimum(base + CHUNK_FRAMES_S4, ln - 1)
        cc_rb[i] = rb_patches[off + ic]
        cf_rb[i] = rb_patches[off + ifu]
        ep_rb[i] = eid
    packs["robolab_sim"] = {"clip_curr": cc_rb, "clip_fut": cf_rb, "ep_ids": ep_rb}

    # 4. RoboLab real_demo prompt clips (loaded from raw DROID shard cache using real_prompts_manifest)
    rp_manifest = json.loads((ROBOLAB_REAL_PROMPT_DIR / "real_prompts_manifest.json").read_text())
    droid_dir = resolve_droid_cache_dir(None)
    mm_d: Dict[str, np.ndarray] = {}
    seen_eids = set()
    real_cc, real_cf, real_ep = [], [], []
    for tn, plist in sorted(rp_manifest.items()):
        for rec in plist:
            eid = int(rec["ep_id"])
            if eid in seen_eids:
                continue
            seen_eids.add(eid)
            ln = int(rec["length"])
            ce = rec["cameras"]["exterior_1_left"]
            cw = rec["cameras"]["wrist_left"]
            for ci in (ce, cw):
                if ci["patches_file"] not in mm_d:
                    mm_d[ci["patches_file"]] = np.load(droid_dir / ci["patches_file"], mmap_mode="r")
            ae = np.array(mm_d[ce["patches_file"]][ce["shard_offset"]:ce["shard_offset"] + ln], dtype=np.float16, copy=True)
            aw = np.array(mm_d[cw["patches_file"]][cw["shard_offset"]:cw["shard_offset"] + ln], dtype=np.float16, copy=True)
            ep_p = torch.from_numpy(np.stack([ae, aw], axis=1))
            m = min((ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4, 48)
            for ci in range(0, m, 2):  # every 2nd chunk -> ~500-900 diverse real-prompt clips
                base = ci * CHUNK_FRAMES_S4 + np.arange(CHUNK_FRAMES_S4, dtype=np.int64)
                real_cc.append(ep_p[np.minimum(base, ln - 1)])
                real_cf.append(ep_p[np.minimum(base + CHUNK_FRAMES_S4, ln - 1)])
                real_ep.append(eid)
    mm_d.clear()
    packs["robolab_real"] = {
        "clip_curr": torch.stack(real_cc, dim=0),
        "clip_fut": torch.stack(real_cf, dim=0),
        "ep_ids": torch.tensor(real_ep, dtype=torch.long),
    }
    return packs, rb_bank


def _fit_eval_ridge_reg(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, alpha: float = 100.0) -> float:
    """Fast GPU/numpy Ridge regression R^2."""
    mu_x = X_tr.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Xtr = (X_tr - mu_x) / sd_x
    Xva = (X_va - mu_x) / sd_x
    mu_y = y_tr.mean(axis=0, keepdims=True)
    Ytr = y_tr - mu_y
    Yva = y_va - mu_y
    D = Xtr.shape[1]
    if D > Xtr.shape[0]:
        G = Xtr @ Xtr.T + alpha * np.eye(Xtr.shape[0], dtype=np.float64)
        dual = np.linalg.solve(G, Ytr)
        pred = Xva @ (Xtr.T @ dual)
    else:
        A = Xtr.T @ Xtr + alpha * np.eye(D, dtype=np.float64)
        W = np.linalg.solve(A, Xtr.T @ Ytr)
        pred = Xva @ W
    ss_res = np.sum((Yva - pred) ** 2)
    ss_tot = np.sum((Yva - Yva.mean(axis=0, keepdims=True)) ** 2)
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def _fit_eval_linear_cls(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, device: torch.device) -> float:
    """Fast linear probe accuracy (L2-regularized multinomial logistic regression via AdamW on GPU)."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    num_cls = int(max(y_tr.max(), y_va.max()) + 1)
    with torch.inference_mode(False):
        with torch.enable_grad():
            Xt = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(device).clone()
            Xv = torch.from_numpy(((X_va - mu) / sd).astype(np.float32)).to(device).clone()
            yt = torch.from_numpy(y_tr.astype(np.int64)).to(device).clone()
            yv = torch.from_numpy(y_va.astype(np.int64)).to(device).clone()
            head = torch.nn.Linear(Xt.shape[1], num_cls).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=1e-2)
            for _ in range(150):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(head(Xt), yt)
                loss.backward()
                opt.step()
            with torch.no_grad():
                pred = head(Xv).argmax(dim=-1)
                acc = float((pred == yv).float().mean().item())
    return acc


@torch.inference_mode()
def run_robolab_probes(
    model_key: str,
    enc: Optional[Any],
    rb_bank: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Encode ALL train+val RoboLab chunks and evaluate static + dynamic linear probes."""
    patches = rb_bank["patches_s3"]
    ep_s3_spans = rb_bank["ep_s3_spans"]
    states = rb_bank["states_15hz"].float().numpy()
    ep_raw_spans = rb_bank["ep_raw_spans"]
    episodes = [r for r in rb_bank["manifest"]["episodes"] if r["split"] in ("train", "val")]

    tasks = sorted({r["task"] for r in episodes})
    objs = sorted({r["object"] for r in episodes})
    tgts = sorted({r["target"] for r in episodes})
    pgs = sorted({r.get("pair_group") or r["task"] for r in episodes})
    t2i = {k: i for i, k in enumerate(tasks)}
    o2i = {k: i for i, k in enumerate(objs)}
    g2i = {k: i for i, k in enumerate(tgts)}
    pg2i = {k: i for i, k in enumerate(pgs)}

    # Collect per-chunk features & labels (every 2nd chunk -> fast, low RAM, covers all phases)
    feat_gated_l, feat_ung_l = [], []
    y_split, y_task, y_obj, y_tgt, y_pg = [], [], [], [], []
    y_prog, y_jdelta, y_grip, y_gtrans = [], [], [], []
    step_delta_ratios = []

    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast(device_type="cpu", enabled=False)

    for rec in episodes:
        eid = int(rec["ep_id"])
        s_off, s_ln = ep_s3_spans[eid]
        r_off, r_ln = ep_raw_spans[eid]
        ep_s3 = patches[s_off : s_off + s_ln]
        m = (s_ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
        base = torch.arange(m, dtype=torch.long)[:, None] * CHUNK_FRAMES_S4 + torch.arange(CHUNK_FRAMES_S4, dtype=torch.long)[None, :]
        cc = ep_s3[base.clamp_max(s_ln - 1)].to(device=device, dtype=torch.float32)
        cf = ep_s3[(base + CHUNK_FRAMES_S4).clamp_max(s_ln - 1)].to(device=device, dtype=torch.float32)

        if enc is None:
            # raw_125hz
            pm = pool_s4_episode_to_1_25hz(ep_s3).float()  # (m, 32, 768)
            f_g = pm
            f_u = pm
        else:
            with sdpa_cudnn_context(device.type == "cuda"):
                res = enc.forward_chunks(cc, cf)
                with amp_ctx:
                    bu = enc.local_encoder(cc).float()
            f_g = res["b_full"].float().cpu()
            f_u = bu.cpu()

        # Measure temporal step_delta / norm (exact RoboLab metric!)
        if m >= 2:
            norms = f_g.flatten(1).norm(dim=-1).clamp_min(1e-6)
            deltas = (f_g[1:] - f_g[:-1]).flatten(1).norm(dim=-1)
            step_delta_ratios.append(float((deltas / norms[:-1]).mean().item()))

        st_ep = states[r_off : r_off + r_ln]  # (T, 8)
        for ci in range(0, m, 2):
            t0 = min(ci * 12, r_ln - 1)
            t1 = min(t0 + 12, r_ln - 1)
            feat_gated_l.append(f_g[ci].mean(dim=0).numpy())  # global mean pool (D,)
            feat_ung_l.append(f_u[ci].mean(dim=0).numpy())
            y_split.append(0 if rec["split"] == "train" else 1)
            y_task.append(t2i[rec["task"]])
            y_obj.append(o2i[rec["object"]])
            y_tgt.append(g2i[rec["target"]])
            y_pg.append(pg2i[rec.get("pair_group") or rec["task"]])
            y_prog.append(float(t0) / max(r_ln - 1, 1))
            y_jdelta.append(st_ep[t1, :7] - st_ep[t0, :7])
            g_cur = 1 if st_ep[t0, 7] > 0.5 else 0
            g_nxt = 1 if st_ep[t1, 7] > 0.5 else 0
            y_grip.append(g_cur)
            y_gtrans.append(1 if g_cur != g_nxt else 0)

    Fg = np.stack(feat_gated_l, axis=0).astype(np.float64)
    Fu = np.stack(feat_ung_l, axis=0).astype(np.float64)
    sp = np.asarray(y_split)
    tr = sp == 0
    va = sp == 1
    ytask = np.asarray(y_task)
    yobj = np.asarray(y_obj)
    ytgt = np.asarray(y_tgt)
    yprog = np.asarray(y_prog)[:, None]
    yjd = np.asarray(y_jdelta)
    ygrip = np.asarray(y_grip)
    ygtr = np.asarray(y_gtrans)

    # Also build paired counterfactual-task discrimination subset (FruitsOnion vs FruitsOnionToPlate, etc.)
    fo_idx = [t2i[t] for t in ("FruitsOnionTask", "FruitsOnionToPlateTask") if t in t2i]
    m_fo_tr = tr & np.isin(ytask, fo_idx)
    m_fo_va = va & np.isin(ytask, fo_idx)

    # Mustard Left vs Right
    mu_idx = [t2i[t] for t in ("MustardInLeftBinTask", "MustardInRightBinTask") if t in t2i]
    m_mu_tr = tr & np.isin(ytask, mu_idx)
    m_mu_va = va & np.isin(ytask, mu_idx)

    def _probe_slice(X: np.ndarray) -> Dict[str, float]:
        out = {
            "task_10way_acc": round(100.0 * _fit_eval_linear_cls(X[tr], ytask[tr], X[va], ytask[va], device), 2),
            "object_acc": round(100.0 * _fit_eval_linear_cls(X[tr], yobj[tr], X[va], yobj[va], device), 2),
            "target_acc": round(100.0 * _fit_eval_linear_cls(X[tr], ytgt[tr], X[va], ytgt[va], device), 2),
            "progress_r2": round(_fit_eval_ridge_reg(X[tr], yprog[tr], X[va], yprog[va], alpha=100.0), 4),
            "joint_delta_r2": round(_fit_eval_ridge_reg(X[tr], yjd[tr], X[va], yjd[va], alpha=100.0), 4),
            "gripper_bin_acc": round(100.0 * _fit_eval_linear_cls(X[tr], ygrip[tr], X[va], ygrip[va], device), 2),
            "gripper_trans_acc": round(100.0 * _fit_eval_linear_cls(X[tr], ygtr[tr], X[va], ygtr[va], device), 2),
        }
        if len(fo_idx) == 2 and m_fo_tr.sum() > 5 and m_fo_va.sum() > 5:
            yf_tr = (ytask[m_fo_tr] == fo_idx[1]).astype(np.int64)
            yf_va = (ytask[m_fo_va] == fo_idx[1]).astype(np.int64)
            out["fruits_onion_vs_plate_acc"] = round(100.0 * _fit_eval_linear_cls(X[m_fo_tr], yf_tr, X[m_fo_va], yf_va, device), 2)
        if len(mu_idx) == 2 and m_mu_tr.sum() > 5 and m_mu_va.sum() > 5:
            ym_tr = (ytask[m_mu_tr] == mu_idx[1]).astype(np.int64)
            ym_va = (ytask[m_mu_va] == mu_idx[1]).astype(np.int64)
            out["mustard_left_vs_right_acc"] = round(100.0 * _fit_eval_linear_cls(X[m_mu_tr], ym_tr, X[m_mu_va], ym_va, device), 2)
        return out

    res: Dict[str, Any] = {
        "n_train_chunks": int(tr.sum()),
        "n_val_chunks": int(va.sum()),
        "step_delta_over_norm_gated": round(float(np.mean(step_delta_ratios)), 4),
        "gated": {
            "full": _probe_slice(Fg),
        },
    }
    if enc is not None:
        res["gated"]["z_ctx"] = _probe_slice(Fg[:, :CTX_DIM])
        res["gated"]["z_op"] = _probe_slice(Fg[:, CTX_DIM:])
        res["ungated"] = {
            "full": _probe_slice(Fu),
            "z_ctx": _probe_slice(Fu[:, :CTX_DIM]),
            "z_op": _probe_slice(Fu[:, CTX_DIM:]),
        }
    return res


def get_model_list(include_milestones: bool = True) -> List[Tuple[str, str, Optional[Path]]]:
    """Returns `(key, label, encoder_ckpt_or_None)` list."""
    items: List[Tuple[str, str, Optional[Path]]] = []
    # 5 primary models
    items.append(("raw_125hz", "Pure DINO 1.25Hz", None))
    for mk in ("lam_base", "d3_cell_reuse", "d13_lam", "d13_reuse"):
        art = resolve_model_artifacts(mk, seed=42)
        items.append((mk, art["label"], Path(art["encoder_ckpt"])))
    if include_milestones:
        s1_dir = D13_PRETRAIN_DIR / "stage1_shared" / "seed42"
        items.append(("stage1_step_016000", "Stage1 @ 16K (interm.)", s1_dir / "milestones" / "step_016000" / "encoder_ema.pt"))
        items.append(("stage1_step_019819", "Stage1 @ 19.8K (E0 freeze)", s1_dir / "milestones" / "step_019819" / "encoder_ema.pt"))
        for var, vlab in (("d13_lam", "D13-LAM"), ("d13_reuse", "D13-Reuse")):
            for st in ("step_039638", "step_059455"):
                p = D13_PRETRAIN_DIR / var / "seed42" / "milestones" / st / "encoder_ema.pt"
                if p.is_file():
                    items.append((f"{var}_{st}", f"{vlab} @ {st}", p))
    return items


@torch.inference_mode()
def main() -> None:
    ensure_d13_1_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-clips", type=int, default=512)
    p.add_argument("--skip-milestones", action="store_true")
    p.add_argument("--skip-robolab-probes", action="store_true")
    p.add_argument("--only", nargs="+", default=None)
    args = p.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("[Phase1] Loading held-out packs across LIBERO / DROID / RoboLab-Sim / RoboLab-Real...", flush=True)
    packs, rb_bank = load_domain_val_packs(val_clips=args.val_clips)
    for k, v in packs.items():
        print(f"  pack {k:20s}: {tuple(v['clip_curr'].shape)}", flush=True)

    models = get_model_list(include_milestones=not args.skip_milestones)
    if args.only:
        models = [m for m in models if m[0] in set(args.only)]

    out_path = PHASE1_DIR / "phase1_repr_diag.json"
    all_out: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"models": {}, "robolab_probes": {}}
    sel_cells = np.array([5, 10, 21, 26], dtype=np.int64)
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast(device_type="cpu", enabled=False)

    for mk, label, ckpt in models:
        tm = time.monotonic()
        print(f"\n[Phase1] Evaluating {mk} ({label})...", flush=True)
        enc = None
        has_gate = False
        if ckpt is not None:
            enc, enc_pl = load_frozen_d3_encoder(ckpt, device=device)
            has_gate = bool(enc.active_cell_reuse and enc.anchor_encoder is not None)

        m_res: Dict[str, Any] = {
            "label": label,
            "encoder_ckpt": str(ckpt) if ckpt else "pure_dino_1.25hz",
            "has_export_gate": has_gate,
            "domains": {},
        }

        for dom, pack in packs.items():
            cc = pack["clip_curr"].to(device).float()
            cf = pack["clip_fut"].to(device).float()
            ep_np = pack["ep_ids"].numpy()
            N = int(cc.shape[0])

            # Compute DINO visual motion Top-8 (for reference across models)
            dino_mot = (cf - cc).norm(dim=-1).mean(dim=1).reshape(N, NUM_SPATIAL_TOKENS).cpu()
            _, mot_top8 = torch.topk(dino_mot, k=TOP_K_ACTIVE_CELLS, dim=-1)

            if enc is None:
                # Pure DINO 1.25Hz (mean pool across 4 frames)
                Z_full = cc.mean(dim=1).reshape(N, NUM_SPATIAL_TOKENS, DINO_DIM).cpu()
                m_res["domains"][dom] = {
                    "n_clips": N,
                    "full_gated": compute_all_views_geom(Z_full, mot_top8),
                }
                continue

            zctx_l, zop_g_l, zop_u_l, top8_l, gate_l = [], [], [], [], []
            for s in range(0, N, 128):
                e = min(s + 128, N)
                with sdpa_cudnn_context(device.type == "cuda"):
                    res = enc.forward_chunks(cc[s:e], cf[s:e])
                    with amp_ctx:
                        bu = enc.local_encoder(cc[s:e]).float()
                zctx_l.append(res["z_ctx"].cpu())
                zop_g_l.append(res["z_op"].cpu())
                zop_u_l.append(bu[:, :, CTX_DIM:].cpu())
                if res["top_idx"] is not None:
                    top8_l.append(res["top_idx"].cpu())
                    gate_l.append(res["gate"].cpu())
                else:
                    # Compute local encoder saliency only for fg_pool diagnostic
                    sf = make_static_twin_p4x4(cf[s:e], None)
                    with sdpa_cudnn_context(device.type == "cuda"), amp_ctx:
                        zf = enc.local_encoder(cf[s:e])[:, :, CTX_DIM:].float()
                        csf = enc.local_encoder(sf)[:, :, CTX_DIM:].float()
                    tgt = zf - enc.static_alpha * csf
                    g_b, t8_b, _, _ = compute_self_supervised_saliency(tgt, top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR)
                    top8_l.append(t8_b.cpu())
                    gate_l.append(g_b.cpu())

            Zc = torch.cat(zctx_l, dim=0)
            Zo_g = torch.cat(zop_g_l, dim=0)
            Zo_u = torch.cat(zop_u_l, dim=0)
            TOP8 = torch.cat(top8_l, dim=0)
            GATE = torch.cat(gate_l, dim=0)
            Zf_g = torch.cat([Zc, Zo_g], dim=-1)
            Zf_u = torch.cat([Zc, Zo_u], dim=-1)

            def _dual_stats(A: torch.Tensor, B: torch.Tensor) -> Dict[str, Any]:
                pA = A.mean(dim=1).numpy()
                pB = B.mean(dim=1).numpy()
                cA = A[:, sel_cells, :].reshape(-1, A.shape[-1]).numpy()
                cB = B[:, sel_cells, :].reshape(-1, B.shape[-1]).numpy()
                ep_c = np.repeat(ep_np, len(sel_cells))
                return {
                    "pooled_cka": round(linear_cka(pA, pB), 4),
                    "center4_cka": round(linear_cka(cA, cB), 4),
                    "pooled_ctx_to_op_r2": heldout_ridge_bidirectional(pA, pB, ep_np, seed=42)["r2"],
                    "pooled_op_to_ctx_r2": heldout_ridge_bidirectional(pB, pA, ep_np, seed=42)["r2"],
                    "center4_ctx_to_op_r2": heldout_ridge_bidirectional(cA, cB, ep_c, seed=42)["r2"],
                    "center4_op_to_ctx_r2": heldout_ridge_bidirectional(cB, cA, ep_c, seed=42)["r2"],
                }

            cam0_frac = float(((TOP8 // 16) == 0).float().mean().item())
            m_res["domains"][dom] = {
                "n_clips": N,
                "cam0_top8_frac": round(cam0_frac, 4),
                "cam1_top8_frac": round(1.0 - cam0_frac, 4),
                "z_ctx": compute_all_views_geom(Zc, TOP8, GATE),
                "z_op_ungated": compute_all_views_geom(Zo_u, TOP8, GATE),
                "z_op_gated": compute_all_views_geom(Zo_g, TOP8, GATE),
                "full_ungated": compute_all_views_geom(Zf_u, TOP8, GATE),
                "full_gated": compute_all_views_geom(Zf_g, TOP8, GATE),
                "dual_stream_ungated": _dual_stats(Zc, Zo_u),
                "dual_stream_gated": _dual_stats(Zc, Zo_g),
            }

            # Extra check: for z_op, what is mean_pool eRank when top-8 comes from DINO motion vs E0?
            m_res["domains"][dom]["z_op_ungated_fg_dino_mot_erank"] = compute_matrix_geom(
                Zo_u.float().gather(1, mot_top8.long().unsqueeze(-1).expand(N, 8, OP_DIM)).mean(dim=1).numpy()
            )["erank"]

        all_out["models"][mk] = m_res

        # RoboLab linear probes on the 5 primary models (skip milestones to keep fast)
        if not args.skip_robolab_probes and mk in ("raw_125hz", "lam_base", "d3_cell_reuse", "d13_lam", "d13_reuse"):
            print(f"  running RoboLab linear probes for {mk}...", flush=True)
            all_out["robolab_probes"][mk] = run_robolab_probes(mk, enc, rb_bank, device)

        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

        m_res["elapsed_sec"] = round(time.monotonic() - tm, 1)
        atomic_write_json(all_out, out_path)
        print(f"  [DONE {mk}] {m_res['elapsed_sec']}s", flush=True)

    all_out["total_elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(all_out, out_path)
    print(f"\n[Phase1 ALL DONE] Saved -> {out_path} ({all_out['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
