"""E27 Phase B.1 — Strict S5-Only 5-Fold Out-Of-Fold Action & Interaction Proxy.

Trains a lightweight per-segment action/contact/geometry predictor STRICTLY on the 5%
labeled training split (`S5_cal_train`: 560 episodes / 8,495 segments) using ONLY inputs
legally available at retrieval time:
  - Frozen G2 Full segment latent `b` (4x768 = 3072D, decomposed into `z_op` + `z_res`)
  - Initial dual-camera CLIP frame `v0` (2x768 = 1536D, strictly frame t_0, ZERO future frames)

Predicts:
  - `phi_hat`  : (112,) weighted 16-step normalized action vector (exact D_act space)
  - `a10_hat`  : (16, 10) 16-step 10D action chunk (exact MAE10 space)
  - `gp_logits`: (5,) 5-class gripper command phase
  - `ct_logits`: (7,) 7-class physical contact state (holding vs empty push, grasp/release)
  - `geo_hat`  : (8,) = [ee_z (1), ee_ori_unit (6), gw_mid (1)]

5-Fold Episode-Disjoint Out-Of-Fold (OOF) Stacking Protocol:
  - Splits `S5_cal_train` (560 episodes) into 5 episode-disjoint folds (112 eps each).
  - For every segment in `S5_cal_train`, predictions come STRICTLY from the fold model
    that NEVER saw that episode (eliminating stacking overfitting when training the Phase B
    cross-pair reranker!).
  - For all unseen episodes (`S5_cal_val`, `U95`, `Val`), predictions use the 5-fold ensemble
    mean AND provide calibrated 5-fold epistemic uncertainty `phi_std` for confidence-filtered
    U95 pseudo-supervision.

STRICT ZERO-LEAKAGE:
  - Enforces `allowed_episode_ids=cal_train_eps` via explicit assertions.
  - ZERO U95 GT actions, ZERO Val/Test actions/proprio, ZERO Task/Layout IDs, ZERO future frames.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e20 import E5_CACHE_DIR
from e23 import E23_CACHE_DIR
from e23.action_reusability import (
    ActionReusabilityStats,
    extract_weighted_action_phi,
    fit_action_reusability_stats,
    load_allowed_segment_actions,
)
from e23.audit_and_cache import CAL_SPLIT_PATH
from e24_c.audit_and_diagnostics import classify_gripper_phase
from e25.phase_a_retrieval import load_shared_segment_context
from e26.data import classify_physical_contact_state, load_allowed_segment_proprio

from . import (
    DEFAULT_SEED,
    E27_PHASE_B_DIR,
    EMBED_DIM,
    LOCAL_WINDOW_LEN,
    OP_DIM,
)


def _load_allowed_a10(
    seg_global_idx: np.ndarray,
    seg_ep_ids: np.ndarray,
    *,
    allowed_episode_ids: List[int],
    ctx: Dict[str, Any],
) -> np.ndarray:
    """Load 16-step 10D actions ONLY for allowed episodes (hard anti-leakage check)."""
    allowed_set = {int(e) for e in allowed_episode_ids}
    bad = [int(e) for e in np.unique(seg_ep_ids).tolist() if int(e) not in allowed_set]
    if bad:
        raise PermissionError(f"ANTI-LEAKAGE VIOLATION: disallowed episodes {bad[:5]}")

    actions_10d = np.load(E5_CACHE_DIR / "actions_10d.npy", allow_pickle=False)
    act_off = np.load(E5_CACHE_DIR / "action_offsets.npy", allow_pickle=False).astype(np.int64)
    st = ctx["anchor_steps"][seg_global_idx].astype(np.int64)
    el = ctx["ep_lengths"][seg_ep_ids].astype(np.int64)
    offs16 = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
    idx = np.minimum(st[:, None] + offs16, np.maximum(el[:, None] - 1, 0))
    return actions_10d[act_off[seg_ep_ids, None] + idx].astype(np.float32)


class S5ActionInteractionProxy(nn.Module):
    """Lightweight per-segment Action + Contact + Geometry proxy over frozen (G2 b, v0)."""

    def __init__(
        self,
        z_op_dim: int = 4 * OP_DIM,       # 1536
        z_res_dim: int = 4 * OP_DIM,      # 1536
        v0_dim: int = 2 * EMBED_DIM,      # 1536
        hidden_dim: int = 512,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.z_op_enc = nn.Sequential(
            nn.LayerNorm(z_op_dim),
            nn.Linear(z_op_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.z_res_enc = nn.Sequential(
            nn.LayerNorm(z_res_dim),
            nn.Linear(z_res_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.v0_enc = nn.Sequential(
            nn.LayerNorm(v0_dim),
            nn.Linear(v0_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        fused_in = hidden_dim + hidden_dim // 4 + hidden_dim // 2  # 896
        self.fuse = nn.Sequential(
            nn.LayerNorm(fused_in),
            nn.Linear(fused_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # 2 residual blocks
        self.res1 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.res2 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

        # Prediction heads
        self.phi_head = nn.Linear(hidden_dim, 112)
        self.a10_head = nn.Linear(hidden_dim, LOCAL_WINDOW_LEN * 10)
        self.gp_head = nn.Linear(hidden_dim, 5)
        self.ct_head = nn.Linear(hidden_dim, 7)
        self.geo_head = nn.Linear(hidden_dim, 8)  # [ee_z, ee_ori(6), gw_mid]

    def forward(self, b_seg: torch.Tensor, v0_seg: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = b_seg.shape[0]
        z_op = b_seg[:, :, :OP_DIM].float().reshape(B, -1)
        z_res = b_seg[:, :, OP_DIM:].float().reshape(B, -1)
        v0 = v0_seg.float().reshape(B, -1)

        h = self.fuse(torch.cat([self.z_op_enc(z_op), self.z_res_enc(z_res), self.v0_enc(v0)], dim=-1))
        h = h + self.res1(h)
        h = h + self.res2(h)
        h = self.out_norm(h)

        phi = self.phi_head(h)
        a10 = self.a10_head(h).reshape(B, LOCAL_WINDOW_LEN, 10)
        gp_logits = self.gp_head(h)
        ct_logits = self.ct_head(h)
        geo_raw = self.geo_head(h)
        ee_z = geo_raw[:, 0:1]
        ee_ori = F.normalize(geo_raw[:, 1:7], dim=-1, eps=1e-6)
        gw_mid = geo_raw[:, 7:8]
        geo = torch.cat([ee_z, ee_ori, gw_mid], dim=-1)
        return {
            "phi": phi,
            "a10": a10,
            "gp_logits": gp_logits,
            "ct_logits": ct_logits,
            "geo": geo,
        }


def _train_single_fold(
    *,
    fold_id: int,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    b_all: torch.Tensor,
    v0_all: torch.Tensor,
    phi_tgt: torch.Tensor,
    a10_tgt: torch.Tensor,
    gp_tgt: torch.Tensor,
    ct_tgt: torch.Tensor,
    geo_tgt: torch.Tensor,
    device: torch.device,
    epochs: int = 120,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    seed: int = DEFAULT_SEED,
) -> Tuple[S5ActionInteractionProxy, Dict[str, float]]:
    seed_everything(seed + 100 * fold_id)
    model = S5ActionInteractionProxy().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.03)

    tr_b = b_all[tr_idx].to(device, dtype=torch.float32)
    tr_v0 = v0_all[tr_idx].to(device, dtype=torch.float32)
    tr_phi = phi_tgt[tr_idx].to(device)
    tr_a10 = a10_tgt[tr_idx].to(device)
    tr_gp = gp_tgt[tr_idx].to(device)
    tr_ct = ct_tgt[tr_idx].to(device)
    tr_geo = geo_tgt[tr_idx].to(device)

    va_b = b_all[va_idx].to(device, dtype=torch.float32)
    va_v0 = v0_all[va_idx].to(device, dtype=torch.float32)
    va_phi = phi_tgt[va_idx].to(device)
    va_a10 = a10_tgt[va_idx].to(device)
    va_gp = gp_tgt[va_idx].to(device)
    va_ct = ct_tgt[va_idx].to(device)
    va_geo = geo_tgt[va_idx].to(device)

    n_tr = len(tr_idx)
    best_score = float("inf")
    best_state: Dict[str, torch.Tensor] = {}
    best_metrics: Dict[str, float] = {}

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 8:
                continue
            out = model(tr_b[idx], tr_v0[idx])

            # 1. Exact phi MSE + L2 norm error + pairwise distance preservation (sharpens D_act < 0.1!)
            l_phi = F.mse_loss(out["phi"], tr_phi[idx]) * 112.0  # sum-of-squares scale = D_act^2
            d_gt = torch.cdist(tr_phi[idx], tr_phi[idx], p=2)
            d_pr = torch.cdist(out["phi"], out["phi"], p=2)
            # Focus extra weight on fine-grained pairs (d_gt < 0.25)
            w_pair = 1.0 + 3.0 * (d_gt < 0.25).float()
            l_pair = (((d_pr - d_gt).square()) * w_pair).sum() / w_pair.sum().clamp_min(1.0)

            # 2. Direct 16-step 10D action L1 + MSE
            l_a10 = F.l1_loss(out["a10"], tr_a10[idx]) * 10.0 + F.mse_loss(out["a10"], tr_a10[idx]) * 25.0

            # 3. Gripper phase + 7-class physical contact state
            l_gp = F.cross_entropy(out["gp_logits"], tr_gp[idx])
            l_ct = F.cross_entropy(out["ct_logits"], tr_ct[idx])

            # 4. Interaction geometry (ee_z, ee_ori, gw_mid)
            l_ez = F.smooth_l1_loss(out["geo"][:, 0], tr_geo[idx, 0], beta=0.05) * 8.0
            l_ori = (1.0 - (out["geo"][:, 1:7] * tr_geo[idx, 1:7]).sum(dim=-1)).mean() * 4.0
            l_gw = F.smooth_l1_loss(out["geo"][:, 7], tr_geo[idx, 7], beta=0.01) * 15.0

            loss = l_phi + 0.50 * l_pair + 0.80 * l_a10 + 0.12 * l_gp + 0.18 * l_ct + 0.15 * (l_ez + l_ori + l_gw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep % 10 == 0 or ep == epochs:
            model.eval()
            with torch.inference_mode():
                vo = model(va_b, va_v0)
                phi_err = torch.linalg.norm(vo["phi"] - va_phi, dim=-1).mean().item()
                a10_mae = (vo["a10"] - va_a10).abs().mean().item()
                gp_acc = (vo["gp_logits"].argmax(dim=-1) == va_gp).float().mean().item()
                ct_acc = (vo["ct_logits"].argmax(dim=-1) == va_ct).float().mean().item()
                ez_mae = (vo["geo"][:, 0] - va_geo[:, 0]).abs().mean().item()
                ori_cos = (vo["geo"][:, 1:7] * va_geo[:, 1:7]).sum(dim=-1).mean().item()
                # Composite validation selection score (lower = better)
                sel_score = phi_err + 8.0 * a10_mae + 0.15 * (1.0 - ct_acc) + 0.5 * ez_mae
                if sel_score < best_score:
                    best_score = sel_score
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_metrics = {
                        "best_epoch": int(ep),
                        "phi_l2": round(phi_err, 5),
                        "a10_mae": round(a10_mae, 6),
                        "gp_acc_pct": round(100.0 * gp_acc, 2),
                        "ct_acc_pct": round(100.0 * ct_acc, 2),
                        "ee_z_mae": round(ez_mae, 5),
                        "ee_ori_cos": round(ori_cos, 4),
                    }

    model.load_state_dict(best_state, strict=True)
    model.eval()
    return model, best_metrics


@torch.inference_mode()
def predict_all_segments_ensemble(
    models: List[S5ActionInteractionProxy],
    *,
    g2_mem_b: torch.Tensor,
    seg_v0: torch.Tensor,
    oof_fold_of_seg: np.ndarray,
    device: torch.device,
    batch_size: int = 8192,
) -> Dict[str, torch.Tensor]:
    """Predict action/contact/geometry proxy for ALL 234,091 segments.

    CRITICAL ANTI-OVERFITTING INVARIANT:
      - If `oof_fold_of_seg[i] == k >= 0` (i.e., segment `i` belongs to `S5_cal_train` fold `k`),
        its stored prediction comes STRICTLY from fold model `k` (which NEVER trained on ep(i)!),
        while its epistemic std is computed across the 4 other folds (or all 5 folds).
      - If `oof_fold_of_seg[i] == -1` (i.e., `S5_cal_val`, `U95`, `Val`, never seen by any fold),
        its stored prediction is the 5-fold ensemble mean and std is the 5-fold epistemic std!
    """
    n_all = int(g2_mem_b.shape[0])
    n_folds = len(models)
    phi_out = torch.empty((n_all, 112), dtype=torch.float16)
    a10_out = torch.empty((n_all, LOCAL_WINDOW_LEN, 10), dtype=torch.float16)
    gp_prob_out = torch.empty((n_all, 5), dtype=torch.float16)
    ct_prob_out = torch.empty((n_all, 7), dtype=torch.float16)
    geo_out = torch.empty((n_all, 8), dtype=torch.float16)
    phi_std_out = torch.empty((n_all,), dtype=torch.float32)

    oof_t = torch.from_numpy(oof_fold_of_seg).to(device=device, dtype=torch.long)

    for s in range(0, n_all, batch_size):
        e = min(s + batch_size, n_all)
        bb = g2_mem_b[s:e].to(device=device, dtype=torch.float32)
        vv = seg_v0[s:e].to(device=device, dtype=torch.float32)
        fold_b = oof_t[s:e]  # (B,)

        phis = []
        a10s = []
        gps = []
        cts = []
        geos = []
        for m in models:
            o = m(bb, vv)
            phis.append(o["phi"])
            a10s.append(o["a10"])
            gps.append(F.softmax(o["gp_logits"], dim=-1))
            cts.append(F.softmax(o["ct_logits"], dim=-1))
            geos.append(o["geo"])

        phi_st = torch.stack(phis, dim=0)    # (F, B, 112)
        a10_st = torch.stack(a10s, dim=0)    # (F, B, 16, 10)
        gp_st = torch.stack(gps, dim=0)      # (F, B, 5)
        ct_st = torch.stack(cts, dim=0)      # (F, B, 7)
        geo_st = torch.stack(geos, dim=0)    # (F, B, 8)

        # Ensemble mean (for unseen episodes)
        phi_m = phi_st.mean(dim=0)
        a10_m = a10_st.mean(dim=0)
        gp_m = gp_st.mean(dim=0)
        ct_m = ct_st.mean(dim=0)
        geo_m = geo_st.mean(dim=0)
        geo_m[:, 1:7] = F.normalize(geo_m[:, 1:7], dim=-1, eps=1e-6)

        # Calibrated epistemic std across fold predictions (L2 RMS spread of phi)
        phi_var = (phi_st - phi_m[None]).square().sum(dim=-1).mean(dim=0).sqrt()

        # Replace S5_cal_train rows with STRICTLY OUT-OF-FOLD single-model prediction
        is_oof = fold_b >= 0
        if is_oof.any():
            bi = torch.nonzero(is_oof, as_tuple=False).squeeze(-1)
            fk = fold_b[bi]
            phi_m[bi] = phi_st[fk, bi]
            a10_m[bi] = a10_st[fk, bi]
            gp_m[bi] = gp_st[fk, bi]
            ct_m[bi] = ct_st[fk, bi]
            geo_m[bi] = geo_st[fk, bi]

        phi_out[s:e] = phi_m.half().cpu()
        a10_out[s:e] = a10_m.half().cpu()
        gp_prob_out[s:e] = gp_m.half().cpu()
        ct_prob_out[s:e] = ct_m.half().cpu()
        geo_out[s:e] = geo_m.half().cpu()
        phi_std_out[s:e] = phi_var.float().cpu()

    return {
        "phi_hat_fp16": phi_out,
        "a10_hat_fp16": a10_out,
        "gp_prob_fp16": gp_prob_out,
        "ct_prob_fp16": ct_prob_out,
        "geo_hat_fp16": geo_out,
        "phi_epistemic_std": phi_std_out,
    }


def train_and_cache_s5_action_proxy(
    device: torch.device = torch.device("cuda"),
    force: bool = False,
    n_folds: int = 5,
    epochs: int = 120,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    out_dir = E27_PHASE_B_DIR / "action_proxy"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "s5_action_proxy_preds.pt"
    ckpt_path = out_dir / "s5_action_proxy_5fold.pt"
    summary_path = out_dir / "s5_action_proxy_summary.json"

    if (not force) and pred_path.is_file() and ckpt_path.is_file() and summary_path.is_file():
        print(f"[E27 ActionProxy] Cached proxy found at {pred_path}", flush=True)
        return json.loads(summary_path.read_text())

    ctx = load_shared_segment_context()
    cal_split = json.loads(CAL_SPLIT_PATH.read_text())
    s5_eps = cal_split["s5_episode_indices"]
    cal_train_eps = sorted(int(e) for e in cal_split["cal_train_episode_indices"])
    cal_val_eps = sorted(int(e) for e in cal_split["cal_val_episode_indices"])
    assert len(set(cal_train_eps) & set(cal_val_eps)) == 0
    assert all(ctx["ep_folds"][e] == "train" for e in s5_eps)

    # Load actions & proprio STRICTLY for S5 (allowed_episode_ids=s5_eps)
    tr_act = load_allowed_segment_actions(cal_train_eps, allowed_episode_ids=cal_train_eps)
    va_act = load_allowed_segment_actions(cal_val_eps, allowed_episode_ids=s5_eps)
    stats = fit_action_reusability_stats(tr_act)

    g2_mem_b = torch.load(E23_CACHE_DIR / "e19_g2_mem_b_fp16.pt", map_location="cpu", weights_only=False)["mem_b"]
    seg_v0 = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)["seg_v0"]

    def _pack_s5(act_d: Dict[str, Any], allow_eps: List[int]) -> Dict[str, Any]:
        sg = act_d["seg_global_idx"].astype(np.int64)
        se = act_d["seg_ep_ids"].astype(np.int64)
        a7 = act_d["actions_7d"].float()
        phi = extract_weighted_action_phi(a7, stats).float()
        a10 = torch.from_numpy(_load_allowed_a10(sg, se, allowed_episode_ids=allow_eps, ctx=ctx)).float()
        gp = torch.from_numpy(classify_gripper_phase(a7[:, :, 6].numpy())).long()
        prop = load_allowed_segment_proprio(sg, se, allowed_episode_ids=allow_eps, ctx=ctx)
        ct = torch.from_numpy(
            classify_physical_contact_state(gp.numpy(), prop["gw_start"], prop["gw_mid"], prop["gw_end"])
        ).long()
        ez = torch.from_numpy(prop["ee_z_start"]).float()[:, None]
        ori = F.normalize(torch.from_numpy(prop["ee_ori_start"]).float(), dim=-1, eps=1e-6)
        gw = torch.from_numpy(prop["gw_mid"]).float()[:, None]
        geo = torch.cat([ez, ori, gw], dim=-1)
        return {
            "seg_global_idx": sg,
            "seg_ep_ids": se,
            "b": g2_mem_b[sg],
            "v0": seg_v0[sg],
            "phi": phi,
            "a10": a10,
            "gp": gp,
            "ct": ct,
            "geo": geo,
        }

    tr_d = _pack_s5(tr_act, cal_train_eps)
    va_d = _pack_s5(va_act, s5_eps)

    # Deterministic 5-fold episode-disjoint split of S5_cal_train (560 episodes -> 112/fold)
    rng = np.random.default_rng(27001)
    ep_perm = np.array(cal_train_eps, dtype=np.int64)
    rng.shuffle(ep_perm)
    ep_to_fold: Dict[int, int] = {int(ep): int(i % n_folds) for i, ep in enumerate(ep_perm.tolist())}
    seg_folds_tr = np.array([ep_to_fold[int(e)] for e in tr_d["seg_ep_ids"]], dtype=np.int64)

    models: List[S5ActionInteractionProxy] = []
    fold_metrics: List[Dict[str, float]] = []
    for fk in range(n_folds):
        tr_rows = np.flatnonzero(seg_folds_tr != fk)
        va_rows = np.flatnonzero(seg_folds_tr == fk)
        m_fk, fm = _train_single_fold(
            fold_id=fk,
            tr_idx=tr_rows,
            va_idx=va_rows,
            b_all=tr_d["b"],
            v0_all=tr_d["v0"],
            phi_tgt=tr_d["phi"],
            a10_tgt=tr_d["a10"],
            gp_tgt=tr_d["gp"],
            ct_tgt=tr_d["ct"],
            geo_tgt=tr_d["geo"],
            device=device,
            epochs=epochs,
        )
        models.append(m_fk)
        fold_metrics.append(fm)
        print(
            f"[E27 ActionProxy] Fold {fk}: phi_L2={fm['phi_l2']:.4f} | a10_MAE={fm['a10_mae']:.5f} "
            f"| GP={fm['gp_acc_pct']:.2f}% CT={fm['ct_acc_pct']:.2f}% | z_MAE={fm['ee_z_mae']:.4f} ori={fm['ee_ori_cos']:.4f}",
            flush=True,
        )

    # Build global OOF map (-1 for all segments outside S5_cal_train)
    oof_fold_of_seg = np.full(int(g2_mem_b.shape[0]), -1, dtype=np.int64)
    oof_fold_of_seg[tr_d["seg_global_idx"]] = seg_folds_tr

    preds = predict_all_segments_ensemble(
        models,
        g2_mem_b=g2_mem_b,
        seg_v0=seg_v0,
        oof_fold_of_seg=oof_fold_of_seg,
        device=device,
    )

    # Evaluate strictly on S5_cal_val (140 unseen S5 episodes; zero Val leakage!)
    va_g = va_d["seg_global_idx"]
    va_phi_p = preds["phi_hat_fp16"][va_g].float()
    va_a10_p = preds["a10_hat_fp16"][va_g].float()
    va_gp_p = preds["gp_prob_fp16"][va_g].float().argmax(dim=-1)
    va_ct_p = preds["ct_prob_fp16"][va_g].float().argmax(dim=-1)
    va_geo_p = preds["geo_hat_fp16"][va_g].float()

    cal_val_metrics = {
        "n_segments": int(len(va_g)),
        "phi_l2_mean": round(float(torch.linalg.norm(va_phi_p - va_d["phi"], dim=-1).mean().item()), 5),
        "a10_mae_mean": round(float((va_a10_p - va_d["a10"]).abs().mean().item()), 6),
        "gp_acc_pct": round(100.0 * float((va_gp_p == va_d["gp"]).float().mean().item()), 2),
        "ct_acc_pct": round(100.0 * float((va_ct_p == va_d["ct"]).float().mean().item()), 2),
        "ee_z_mae": round(float((va_geo_p[:, 0] - va_d["geo"][:, 0]).abs().mean().item()), 5),
        "ee_ori_cos": round(float((va_geo_p[:, 1:7] * va_d["geo"][:, 1:7]).sum(dim=-1).mean().item()), 4),
        "gw_mid_mae": round(float((va_geo_p[:, 7] - va_d["geo"][:, 7]).abs().mean().item()), 5),
        "mean_epistemic_std": round(float(preds["phi_epistemic_std"][va_g].mean().item()), 5),
    }

    # Also check OOF metrics on S5_cal_train to verify OOF matches cal_val closely (no stacking overfit!)
    tr_g = tr_d["seg_global_idx"]
    tr_phi_p = preds["phi_hat_fp16"][tr_g].float()
    tr_a10_p = preds["a10_hat_fp16"][tr_g].float()
    tr_ct_p = preds["ct_prob_fp16"][tr_g].float().argmax(dim=-1)
    oof_train_metrics = {
        "n_segments": int(len(tr_g)),
        "phi_l2_mean": round(float(torch.linalg.norm(tr_phi_p - tr_d["phi"], dim=-1).mean().item()), 5),
        "a10_mae_mean": round(float((tr_a10_p - tr_d["a10"]).abs().mean().item()), 6),
        "ct_acc_pct": round(100.0 * float((tr_ct_p == tr_d["ct"]).float().mean().item()), 2),
    }

    print(
        f"[E27 ActionProxy] S5_cal_val (5-fold ensemble): phi_L2={cal_val_metrics['phi_l2_mean']:.4f} "
        f"| a10_MAE={cal_val_metrics['a10_mae_mean']:.5f} | GP={cal_val_metrics['gp_acc_pct']:.2f}% "
        f"CT={cal_val_metrics['ct_acc_pct']:.2f}% | z_MAE={cal_val_metrics['ee_z_mae']:.4f} "
        f"ori={cal_val_metrics['ee_ori_cos']:.4f}",
        flush=True,
    )
    print(
        f"[E27 ActionProxy] S5_cal_train (strict OOF):    phi_L2={oof_train_metrics['phi_l2_mean']:.4f} "
        f"| a10_MAE={oof_train_metrics['a10_mae_mean']:.5f} | CT={oof_train_metrics['ct_acc_pct']:.2f}%",
        flush=True,
    )

    # Save checkpoints and cached predictions
    atomic_torch_save(
        {
            "experiment": "e27_s5_action_proxy",
            "n_folds": n_folds,
            "trainable_params_per_fold": sum(p.numel() for p in models[0].parameters()),
            "uses_u95_actions": False,
            "uses_val_actions": False,
            "uses_task_id": False,
            "uses_layout_id": False,
            "uses_future_frames": False,
            "cal_train_episodes": cal_train_eps,
            "ep_to_fold": ep_to_fold,
            "fold_state_dicts": [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in models],
            "action_stats": stats.to_dict(),
        },
        ckpt_path,
    )
    atomic_torch_save(
        {
            "experiment": "e27_s5_action_proxy_preds",
            "uses_u95_actions": False,
            "uses_val_actions": False,
            "uses_future_frames": False,
            "oof_fold_of_seg": oof_fold_of_seg.astype(np.int8),
            **preds,
        },
        pred_path,
    )

    summary = {
        "experiment": "e27_s5_action_proxy",
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "n_folds": n_folds,
        "trainable_params_per_fold": int(sum(p.numel() for p in models[0].parameters())),
        "uses_u95_actions": False,
        "uses_val_actions": False,
        "uses_task_id": False,
        "uses_layout_id": False,
        "uses_future_frames": False,
        "fold_oof_metrics": fold_metrics,
        "s5_cal_train_oof": oof_train_metrics,
        "s5_cal_val_ensemble": cal_val_metrics,
    }
    atomic_write_json(summary, summary_path)
    return summary


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_and_cache_s5_action_proxy(device=dev, force=True)
