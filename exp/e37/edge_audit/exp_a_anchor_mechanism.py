#!/usr/bin/env python3
"""Supplementary Mechanism Audit for Experiment A: Decomposing Anchor Δz⁰, Mean-Reversion,
Directed Cross-Time Compatibility, and Temporal Visual Change (Δv_wrist / Δv_ext).

Saves `results/exp_a_anchor_mechanism.json` covering all 4 frozen models (`0x`, `M10`, `M20`, `M50`)
on all 1,536 queries (exact within-query Spearman + within-dataset vs cross-dataset).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

REPO_EXP = Path(__file__).resolve().parent.parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e37.edge_audit import (
    AUDIT_BANK_NPZ,
    DATA_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    MODELS_DATA_DIR,
    RESULTS_DIR,
    ensure_audit_dirs,
)
from e37.edge_audit.exp_a_attribution import _bootstrap_mean_ci, _row_ranks_torch
from e37.edge_audit.pairwise_features import build_pairwise_feature_dict


def _cos_xy(A: np.ndarray, B: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    An = A.astype(np.float32)
    Bn = B.astype(np.float32)
    An = An / np.maximum(np.linalg.norm(An, axis=-1, keepdims=True), eps)
    Bn = Bn / np.maximum(np.linalg.norm(Bn, axis=-1, keepdims=True), eps)
    return (An @ Bn.T).astype(np.float32)


def run_mechanism_audit(device: torch.device) -> None:
    ensure_audit_dirs()
    t0 = time.monotonic()
    bank = np.load(AUDIT_BANK_NPZ, allow_pickle=False)
    anc = np.load(DATA_DIR / "anchor_dz0_1536.npz", allow_pickle=False)
    feats, _ = build_pairwise_feature_dict()
    ds_id = bank["ds_id"]
    N = len(ds_id)

    off_np = ~np.eye(N, dtype=bool)
    within_np = off_np & (ds_id[:, None] == ds_id[None, :])
    cross_np = off_np & (ds_id[:, None] != ds_id[None, :])
    masks = {
        "all": torch.from_numpy(off_np).to(device),
        "within_ds": torch.from_numpy(within_np).to(device),
        "cross_ds": torch.from_numpy(cross_np).to(device),
    }

    z0 = anc["z0_curr"].astype(np.float32)
    dz0 = anc["dz0_norm"].astype(np.float32)
    z0_fut = z0 + dz0 * 0.914894
    z0_u = z0 / np.maximum(np.linalg.norm(z0, axis=-1, keepdims=True), 1e-6)
    dz0_u = dz0 / np.maximum(np.linalg.norm(dz0, axis=-1, keepdims=True), 1e-6)
    z0f_u = z0_fut / np.maximum(np.linalg.norm(z0_fut, axis=-1, keepdims=True), 1e-6)

    self_mean_rev = np.sum(dz0_u * (-z0_u), axis=-1)
    self_persist = np.sum(z0_u * z0f_u, axis=-1)

    dv_ext = bank["v_ext_fut_mean"] - bank["v_ext_mean"]
    dv_wri = bank["v_wrist_fut_mean"] - bank["v_wrist_mean"]
    dv_both = np.concatenate([dv_ext, dv_wri], axis=-1)

    diag_mats = {
        "cur_traj_cos": feats["cur_traj_cos"],
        "fut_traj_cos": feats["fut_traj_cos"],
        "delta_v_phys_cos": feats["delta_v_phys_cos"],
        "cross_futQ_curD_dpos": _cos_xy(bank["fut_dpos_net"], bank["cur_dpos_net"]),
        "cross_curQ_futD_dpos": _cos_xy(bank["cur_dpos_net"], bank["fut_dpos_net"]),
        "cross_dvPhysQ_curD": _cos_xy(bank["delta_v_phys"], bank["cur_dpos_net"]),
        "vis_ext_cos": feats["vis_ext_cos"],
        "vis_wrist_cos": feats["vis_wrist_cos"],
        "vis_both_cos": feats["vis_both_cos"],
        "dv_vis_ext_cos": _cos_xy(dv_ext, dv_ext),
        "dv_vis_wrist_cos": _cos_xy(dv_wri, dv_wri),
        "dv_vis_both_cos": _cos_xy(dv_both, dv_both),
        "anchor_z0_cos": anc["anchor_z0_cos"],
        "anchor_dz_cos": anc["anchor_dz_cos"],
        "anchor_z0fut_cos": _cos_xy(z0_fut, z0_fut),
        "cross_dz0Q_z0D": _cos_xy(dz0, z0),
        "cross_z0Q_dz0D": _cos_xy(z0, dz0),
        "cross_z0futQ_z0curD": _cos_xy(z0_fut, z0),
    }

    # Pre-rank diagnostic matrices per scope
    r_diag = {
        sc: {k: _row_ranks_torch(torch.from_numpy(m).to(device), vm) for k, m in diag_mats.items()}
        for sc, vm in masks.items()
    }

    def _corrs(Yr: torch.Tensor, sc: str) -> Dict[str, Any]:
        vm_f = masks[sc].float()
        cnt = vm_f.sum(dim=1).clamp_min(2.0)
        out = {}
        for k, Xr in r_diag[sc].items():
            rho = ((Yr * Xr * vm_f).sum(dim=1) / cnt).cpu().numpy()
            out[k] = _bootstrap_mean_ci(rho, n_boot=1000, seed=42)
        return out

    # What drives Anchor Δz⁰ itself?
    anc_dz_drivers = {}
    for sc in ("all", "within_ds", "cross_ds"):
        anc_dz_drivers[sc] = _corrs(r_diag[sc]["anchor_dz_cos"], sc)

    models_out: Dict[str, Any] = {}
    for mk in MODEL_ORDER:
        d = np.load(MODELS_DATA_DIR / mk / "matrices_1536.npz", allow_pickle=False)
        m_dict: Dict[str, Any] = {"label": MODEL_SPECS[mk]["label"], "targets": {}}
        for tn in ("C_raw", "S_scaled", "U_mat"):
            Yt = torch.from_numpy(d[tn]).to(device)
            m_dict["targets"][tn] = {}
            for sc in ("all", "within_ds", "cross_ds"):
                Yr = _row_ranks_torch(Yt, masks[sc])
                m_dict["targets"][tn][sc] = _corrs(Yr, sc)
        models_out[mk] = m_dict

    out = {
        "anchor_e0_self_properties": {
            "mean_reversion_cos_dz0_vs_neg_z0_mean": round(float(self_mean_rev.mean()), 5),
            "mean_reversion_cos_dz0_vs_neg_z0_median": round(float(np.median(self_mean_rev)), 5),
            "temporal_persistence_cos_z0cur_vs_z0fut_mean": round(float(self_persist.mean()), 5),
            "temporal_persistence_cos_z0cur_vs_z0fut_median": round(float(np.median(self_persist)), 5),
        },
        "anchor_dz0_cosine_drivers": anc_dz_drivers,
        "models": models_out,
    }
    out_p = RESULTS_DIR / "exp_a_anchor_mechanism.json"
    atomic_write_json(out, out_p)
    print(f"[Mechanism Audit DONE] {time.monotonic()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_mechanism_audit(dev)
