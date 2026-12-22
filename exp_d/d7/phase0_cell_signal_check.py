#!/usr/bin/env python3
"""D7 Phase 0.2b: Active-Cell Interaction Target Verification & Per-Cell FiLM Probe (VAL ONLY).

Strictly operates ONLY on the Combination Validation Split (`ep_split == 0`: 7,031 chunks,
ZERO test episodes):
  1. Audits the camera distribution (`cam0=agentview` vs `cam1=eye_in_hand`) of D3's Top-8
     active cells across all 5 macro stages.
  2. Compares per-cell local interaction targets (`abs` vs translation-equivariant `rel5x5/rel3x3`,
     SSM-only vs SSM+Flow vs SSM+Coupling vs SSM+Flow+Coupling) using:
       (a) Active-cell-pooled D6.3 Val physical & container diagnostics (`BiB Ex/Opp`, `xLocSameC/Opp`,
           `MotionMatched`, within-query Spearman ρ, M3 + `tgt_reuse` incremental ΔR²).
       (b) Exact D3-style per-active-cell FiLM Predictor Val 2-fold probe
           (`f_int(ctx_0_cell, z_op_donor_cell, cell_id) -> y_int_cell`):
           measures `R²_null / R²_self / R²_shuf`, Donor Shuffle Drop, and Cross-Task Release
           donor loss for `DS_SG` vs `SameGL_OppBib` vs `xLoc_SameBib` vs `DS_DG`!
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d2 import OP_DIM
from exp_d.d6_3 import D63_CACHE_DIR, STAGE_NAMES
from exp_d.d6_3.part3_reuse_effectiveness import compute_pair_physical_and_visual_features
from exp_d.d7 import D7_PHASE0_DIR, ensure_dirs
from exp_d.d7.interaction_signals import extract_per_cell_interaction_targets
from exp_d.d7.phase0_interaction_signal import (
    _build_val_pair_sets,
    _compute_cosine_sim_for_pairs,
    _eval_signal_on_val,
    _load_val_clips_only,
)


def _audit_active_cell_cameras(meta: Dict[str, Any], val_ch_idx: np.ndarray) -> Dict[str, Any]:
    ch = meta["ch"]
    top_idx = meta["saliency_top_idx"][val_ch_idx].numpy()  # (N_val, 8)
    cam = top_idx // 16  # 0=agentview, 1=eye_in_hand
    st = ch["macro_stage"][val_ch_idx]
    out: Dict[str, Any] = {
        "overall": {
            "cam0_agentview_frac": round(float((cam == 0).mean()), 4),
            "cam1_wrist_frac": round(float((cam == 1).mean()), 4),
            "mean_cam0_cells_in_top8": round(float((cam == 0).sum(axis=1).mean()), 2),
            "mean_cam1_cells_in_top8": round(float((cam == 1).sum(axis=1).mean()), 2),
            "pct_chunks_with_ge1_cam1": round(100.0 * float(((cam == 1).sum(axis=1) >= 1).mean()), 2),
            "pct_chunks_with_ge1_cam0": round(100.0 * float(((cam == 0).sum(axis=1) >= 1).mean()), 2),
        },
        "by_stage": {},
    }
    for s_id, s_nm in enumerate(STAGE_NAMES):
        m = st == s_id
        out["by_stage"][s_nm] = {
            "n": int(m.sum()),
            "cam0_frac": round(float((cam[m] == 0).mean()), 4),
            "cam1_frac": round(float((cam[m] == 1).mean()), 4),
            "mean_cam1_in_top8": round(float((cam[m] == 1).sum(axis=1).mean()), 2),
        }
    return out


def _per_cell_film_probe_val(
    mode: str,
    y_all_32: torch.Tensor,     # (N_val, 32, D_cell)
    ctx_all: torch.Tensor,      # (N_val, 32, 384)
    zop_all: torch.Tensor,      # (N_val, 32, 384)
    gate_all: torch.Tensor,     # (N_val, 32)
    top_idx_all: torch.Tensor,  # (N_val, 8)
    val_ch_idx: np.ndarray,
    meta: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Val 2-fold probe matching D7 Phase 1's EXACT per-active-cell FiLM predictor interface."""
    seed_everything(7142)
    ch = meta["ch"]
    N, K_act = top_idx_all.shape
    D_cell = int(y_all_32.shape[-1])
    ep_val = ch["ep_idx"][val_ch_idx]
    tr_m = (ep_val % 2) == 0
    ev_m = ~tr_m

    # Gather Top-8 active cells: (N, 8, ...)
    b_idx = torch.arange(N)[:, None].expand(N, K_act)
    Y_act = y_all_32[b_idx, top_idx_all].to(device=device, dtype=torch.float32)       # (N, 8, D_cell)
    C_act = ctx_all[b_idx, top_idx_all].to(device=device, dtype=torch.float32)        # (N, 8, 384)
    # Also include same-camera pooled static context ctx_cam_mean (strictly from ctx_0!)
    ctx_cam = torch.stack([ctx_all[:, :16].mean(dim=1), ctx_all[:, 16:].mean(dim=1)], dim=1).to(device=device, dtype=torch.float32)  # (N, 2, 384)
    cam_act = (top_idx_all // 16).to(device=device, dtype=torch.long)                 # (N, 8)
    C_cam_act = ctx_cam.gather(1, cam_act[..., None].expand(N, K_act, OP_DIM))        # (N, 8, 384)
    Z_act = (zop_all * gate_all.unsqueeze(-1))[b_idx, top_idx_all].to(device=device, dtype=torch.float32)
    CID_act = top_idx_all.to(device=device, dtype=torch.long)

    # Global RMS normalization computed strictly on Fold 0
    y_rms = Y_act[tr_m].square().mean().sqrt().clamp_min(1e-5)
    Y_act = Y_act / y_rms

    class CellInteractionProbe(nn.Module):
        def __init__(self, d_out: int, hidden: int = 256):
            super().__init__()
            self.q_proj = nn.Sequential(nn.LayerNorm(2 * OP_DIM), nn.Linear(2 * OP_DIM, hidden), nn.GELU())
            self.pos_emb = nn.Embedding(32, hidden)
            self.d_proj = nn.Sequential(nn.LayerNorm(OP_DIM), nn.Linear(OP_DIM, hidden), nn.GELU())
            self.film = nn.Linear(hidden, 2 * hidden)
            self.head = nn.Sequential(
                nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden), nn.Linear(hidden, d_out)
            )

        def forward(self, c_loc: torch.Tensor, c_cam: torch.Tensor, z_d: torch.Tensor, cid: torch.Tensor) -> torch.Tensor:
            hc = self.q_proj(torch.cat([c_loc, c_cam], dim=-1)) + self.pos_emb(cid)
            hd = self.d_proj(z_d)
            g, b = self.film(hd).chunk(2, dim=-1)
            h = hc * (1.0 + 0.5 * torch.tanh(g)) + b + 0.5 * hd
            return self.head(h)

    probe = CellInteractionProbe(D_cell, hidden=256).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-2)
    tr_idx = torch.from_numpy(np.where(tr_m)[0]).to(device)

    probe.train()
    for _ in range(500):
        bi = tr_idx[torch.randint(0, len(tr_idx), (256,), device=device)]
        cl = C_act[bi].reshape(-1, OP_DIM)
        cc = C_cam_act[bi].reshape(-1, OP_DIM)
        zd = Z_act[bi].reshape(-1, OP_DIM)
        cid = CID_act[bi].reshape(-1)
        yb = Y_act[bi].reshape(-1, D_cell)
        p_self = probe(cl, cc, zd, cid)
        p_null = probe(cl, cc, torch.zeros_like(zd), cid)
        loss = F.smooth_l1_loss(p_self, yb, beta=1.0) + 0.25 * F.smooth_l1_loss(p_null, yb, beta=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    probe.eval()
    ev_loc = np.where(ev_m)[0]
    ev_glob = val_ch_idx[ev_loc]
    rng = np.random.default_rng(7199)

    with torch.inference_mode():
        cl_e = C_act[ev_loc]
        cc_e = C_cam_act[ev_loc]
        zd_e = Z_act[ev_loc]
        cid_e = CID_act[ev_loc]
        y_e = Y_act[ev_loc]

        p_null = probe(cl_e, cc_e, torch.zeros_like(zd_e), cid_e)
        p_self = probe(cl_e, cc_e, zd_e, cid_e)
        perm = torch.from_numpy(rng.permutation(len(ev_loc))).to(device)
        p_shuf = probe(cl_e, cc_e, zd_e[perm], cid_e)

        var_y = (y_e - y_e.mean(dim=(0, 1), keepdim=True)).square().mean().clamp_min(1e-6).item()
        r2_null = 1.0 - float((p_null - y_e).square().mean().item()) / var_y
        r2_self = 1.0 - float((p_self - y_e).square().mean().item()) / var_y
        r2_shuf = 1.0 - float((p_shuf - y_e).square().mean().item()) / var_y

        def _clip_err(pred: torch.Tensor, tgt: torch.Tensor) -> np.ndarray:
            return F.smooth_l1_loss(pred, tgt, beta=1.0, reduction="none").mean(dim=(-2, -1)).cpu().numpy()

        l_null = _clip_err(p_null, y_e)
        l_shuf = _clip_err(p_shuf, y_e)

        # Cross-task release donor evaluation using cosine-matched active cell pairing (same-camera best cell match)
        rel_sub = np.where(ch["macro_stage"][ev_glob] == 3)[0]
        g_rel = ev_glob[rel_sub]
        tid = ch["task_id"][g_rel]
        src = ch["src_loc_id"][g_rel]
        gex = ch["goal_exact_id"][g_rel]
        gloc = ch["goal_loc_id"][g_rel]
        bib = ch["is_bib"][g_rel]
        z_rel_n = F.normalize(zd_e[rel_sub], dim=-1, eps=1e-6)  # (R, 8, 384)
        cam_rel = cid_e[rel_sub] // 16                          # (R, 8)

        def _eval_cat(cond_fn) -> Dict[str, Any]:
            gn_l, gs_l = [], []
            for ii in range(len(rel_sub)):
                cond = np.asarray(cond_fn(ii), dtype=bool)
                cand = np.where(cond)[0]
                if len(cand) == 0:
                    continue
                pick = cand if len(cand) <= 6 else rng.choice(cand, size=6, replace=False)
                qi = rel_sub[ii]
                # Match each query active cell to best donor active cell (preferring same camera)
                zq = z_rel_n[ii]  # (8, 384)
                cq = cam_rel[ii]  # (8,)
                errs = []
                for pj in pick.tolist():
                    di = rel_sub[pj]
                    sim = zq @ z_rel_n[pj].T  # (8, 8)
                    same_c = cq[:, None] == cam_rel[pj][None, :]
                    sim = sim + 0.5 * same_c.float()
                    best_d = sim.argmax(dim=-1)  # (8,)
                    z_pick = zd_e[di, best_d]    # (8, 384)
                    pred_d = probe(cl_e[qi], cc_e[qi], z_pick, cid_e[qi])
                    errs.append(float(F.smooth_l1_loss(pred_d, y_e[qi], beta=1.0).item()))
                e_m = float(np.mean(errs))
                gn_l.append(float(l_null[qi] - e_m))
                gs_l.append(float(l_shuf[qi] - e_m))
            if not gn_l:
                return {"n": 0}
            return {
                "n": len(gn_l),
                "gain_vs_null": round(float(np.mean(gn_l)), 5),
                "gain_vs_shuf": round(float(np.mean(gs_l)), 5),
            }

        rel_probe = {
            "all_DS_SG": _eval_cat(lambda i: (tid != tid[i]) & (src != src[i]) & (gex == gex[i])),
            "all_SameGL_OppBib": _eval_cat(lambda i: (tid != tid[i]) & (gloc == gloc[i]) & (bib != bib[i])),
            "all_DS_DG": _eval_cat(lambda i: (tid != tid[i]) & (src != src[i]) & (gloc != gloc[i]) & (bib != bib[i])),
            "bib_DS_SG": _eval_cat(lambda i: (tid != tid[i]) & (src != src[i]) & (gex == gex[i]) if bib[i] else np.zeros(len(rel_sub), bool)),
            "bib_SameGL_OppBib": _eval_cat(lambda i: (tid != tid[i]) & (gloc == gloc[i]) & (~bib) if bib[i] else np.zeros(len(rel_sub), bool)),
            "bib_xLoc_SameBib": _eval_cat(lambda i: (tid != tid[i]) & (gloc != gloc[i]) & bib if bib[i] else np.zeros(len(rel_sub), bool)),
        }

    return {
        "d_cell": D_cell,
        "y_rms": round(float(y_rms.item()), 5),
        "r2_null": round(r2_null, 4),
        "r2_self": round(r2_self, 4),
        "r2_shuf": round(r2_shuf, 4),
        "self_gain_over_null_r2": round(r2_self - r2_null, 4),
        "donor_shuf_drop_r2": round(r2_self - r2_shuf, 4),
        "release_cross_task_probe": rel_probe,
    }


def main() -> None:
    ensure_dirs()
    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    meta = torch.load(D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    m_d3 = torch.load(D63_CACHE_DIR / "model_d3_cell_reuse.pt", map_location="cpu", weights_only=False)

    val_ch_idx, clip_curr, clip_fut = _load_val_clips_only(meta)
    frame0 = clip_curr[:, 0]
    N_val = len(val_ch_idx)

    cam_audit = _audit_active_cell_cameras(meta, val_ch_idx)
    print(f"[Phase0.2b] Active-cell camera split: {cam_audit['overall']}", flush=True)
    for s_nm, d in cam_audit["by_stage"].items():
        print(f"  {s_nm:10s}: cam0={100*d['cam0_frac']:5.1f}% cam1={100*d['cam1_frac']:5.1f}% (mean cam1 cells={d['mean_cam1_in_top8']:.2f}/8)", flush=True)

    pair_sets = _build_val_pair_sets(meta, val_ch_idx, seed=7001)
    ctrl_rel = compute_pair_physical_and_visual_features(
        pair_sets["release"]["q_glob"], pair_sets["release"]["d_glob"], meta, device
    )
    ctrl_grp = compute_pair_physical_and_visual_features(
        pair_sets["grasp"]["q_glob"], pair_sets["grasp"]["d_glob"], meta, device
    )

    tgt_val = meta["tgt_reuse"][val_ch_idx].float()
    ctx_val = meta["ctx_reuse"][val_ch_idx].float()
    gate_val = meta["saliency_gate"][val_ch_idx].float()
    top_idx_val = meta["saliency_top_idx"][val_ch_idx].long()
    zop_val = m_d3["z_op"][val_ch_idx].float()

    base_tgt_cos_rel, _ = _compute_cosine_sim_for_pairs(
        tgt_val.reshape(N_val, -1), pair_sets["release"]["q_loc"], pair_sets["release"]["d_loc"], device
    )
    base_tgt_cos_grp, _ = _compute_cosine_sim_for_pairs(
        tgt_val.reshape(N_val, -1), pair_sets["grasp"]["q_loc"], pair_sets["grasp"]["d_loc"], device
    )

    modes = [
        "abs_ssm_ref",
        "rel5x5_ssm_ref",
        "rel3x3_ssm_ref",
        "rel5x5_ssm_flow",
        "rel5x5_ssm_coup",
        "rel5x5_ssm_flow_coup",
        "abs_ssm_flow_coup",
    ]
    out: Dict[str, Any] = {
        "split": "val_only_zero_test",
        "active_cell_camera_audit": cam_audit,
        "modes": {},
    }

    for mode in modes:
        ys = []
        bs = 256
        for s in range(0, N_val, bs):
            e = min(s + bs, N_val)
            cf_b = clip_fut[s:e].to(device=device, dtype=torch.float32)
            f0_b = frame0[s:e].to(device=device, dtype=torch.float32)
            ys.append(extract_per_cell_interaction_targets(cf_b, f0_b, mode=mode, sigma=1.5).cpu())
        y_32 = torch.cat(ys, dim=0)  # (N_val, 32, D_cell)

        # Evaluate full-32 representation & saliency-gated active-cell representation on D6.3 Val diagnostics
        res_full32 = _eval_signal_on_val(
            f"cell32_{mode}", y_32.reshape(N_val, -1), base_tgt_cos_rel, base_tgt_cos_grp, pair_sets, ctrl_rel, ctrl_grp, meta, device
        )
        y_act_flat = (y_32 * gate_val.unsqueeze(-1)).reshape(N_val, -1)
        res_act = _eval_signal_on_val(
            f"cellact_{mode}", y_act_flat, base_tgt_cos_rel, base_tgt_cos_grp, pair_sets, ctrl_rel, ctrl_grp, meta, device
        )
        probe_res = _per_cell_film_probe_val(
            mode, y_32, ctx_val, zop_val, gate_val, top_idx_val, val_ch_idx, meta, device
        )
        out["modes"][mode] = {
            "d_cell": int(y_32.shape[-1]),
            "full32_diag": res_full32,
            "saliency_gated_diag": res_act,
            "per_cell_film_probe": probe_res,
        }

        d32 = res_full32["disc"]
        inc32 = res_full32["incremental_over_tgt_reuse"]
        rc = probe_res["release_cross_task_probe"]
        print(
            f"\n[{mode:20s}] D_cell={y_32.shape[-1]:3d}\n"
            f"  Full32 : BiB Ex/Opp AUC={d32['bib_exact_vs_sameGL_oppBib']['auc']:.3f}(d={d32['bib_exact_vs_sameGL_oppBib']['d']:+.2f}) "
            f"xLoc/Opp AUC={d32['bib_xLocSameCont_vs_sameGL_oppBib']['auc']:.3f} | "
            f"inc_sGL_cont β={inc32['sameGL_I_same_container']['beta_sig']:+.4f}(t={inc32['sameGL_I_same_container']['t_sig']:+.1f}, ΔR²={inc32['sameGL_I_same_container']['delta_r2']:.4f}) | "
            f"inc_sGL_dZ ΔR²={inc32['sameGL_neg_abs_d_rel_dz']['delta_r2']:.4f} | "
            f"ρ(sGL RMSE/dZ)={res_full32['spearman']['release_same_gloc']['traj_prerel_rmse_cm']['rho']:+.3f}/{res_full32['spearman']['release_same_gloc']['abs_d_ep_rel_dz_cm']['rho']:+.3f}\n"
            f"  ActGate: BiB Ex/Opp AUC={res_act['disc']['bib_exact_vs_sameGL_oppBib']['auc']:.3f}(d={res_act['disc']['bib_exact_vs_sameGL_oppBib']['d']:+.2f}) "
            f"xLoc/Opp AUC={res_act['disc']['bib_xLocSameCont_vs_sameGL_oppBib']['auc']:.3f} | "
            f"inc_sGL_cont ΔR²={res_act['incremental_over_tgt_reuse']['sameGL_I_same_container']['delta_r2']:.4f}\n"
            f"  Probe  : R2(null/self/shuf)={probe_res['r2_null']:.3f}/{probe_res['r2_self']:.3f}/{probe_res['r2_shuf']:.3f} "
            f"(+self={probe_res['self_gain_over_null_r2']:+.3f}, shufDrop={probe_res['donor_shuf_drop_r2']:+.3f}) | "
            f"BiB gain(DS_SG / xLocSameBib / SameGL_OppBib)={rc['bib_DS_SG'].get('gain_vs_null', 0):+.5f} / "
            f"{rc['bib_xLoc_SameBib'].get('gain_vs_null', 0):+.5f} / {rc['bib_SameGL_OppBib'].get('gain_vs_null', 0):+.5f}",
            flush=True,
        )

    out_path = D7_PHASE0_DIR / "phase0_cell_signal_check.json"
    atomic_write_json(out, out_path)
    print(f"\n[Phase0.2b] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
