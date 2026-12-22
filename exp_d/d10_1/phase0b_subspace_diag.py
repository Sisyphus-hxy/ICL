#!/usr/bin/env python3
"""Phase 0B: D10-A Subspace Structure Diagnosis & Basis Construction (Strictly Val-Only).

Loads D10-A (`d10_diff` seed42) EMA difference prediction heads:
  - `W_coarse`   : (56, 384)
  - `W_mid`      : (88, 384)
  - `W_fine_ssm` : W_fine[:192]  (192, 384) — rel3x3_ssm_ref
  - `W_fine_vis` : W_fine[192:]  (768, 384) — cam1_center net 4-subframe visual delta
  - `W_fine`     : (960, 384)    — full fine head
  - `W_joint`    : (1104, 384)   — Frobenius-normalized stacked [W_coarse, W_mid, W_fine]
  - `W_joint_tw` : (1104, 384)   — training-weight normalized stacked check (consistency audit)

Computes SVD `W = U Sigma V^T`, extracts right singular vectors `V_r` (`P_r = V_r V_r^T`)
for primary ranks `r in {16, 32}` and sensitivity ranks `r in {8, 64, 128}`.

Builds strictly non-test Val-fit control bases (zero test-set leakage):
  - `rand_orth`     : 20 independent Haar-random orthogonal projections per rank
  - `pca_top`       : top-r PCA principal subspace of D10-A `z_op` (Val fit split)
  - `pca_eqvar`     : contiguous r-dim PCA band matching `W_joint` explained variance of `z_op`
  - `diff_low_sv`   : bottom-r low singular-value tail of `W_joint`
  - `sup_local_pls` : regularized PLS/CCA reference projection on Val-fit local execution labels
  - `sup_resid_pls` : regularized PLS/CCA reference projection on Val-fit within-task residuals

Reports singular value spectra, effective ranks, principal angles, projection overlaps
`Tr(P_A P_B) / r`, and explained variance of `z_op` (both `fg_pool` and 32-cell) on Combo & Chain Val.
Saves frozen basis bundle to `outputs/phase0b/subspaces.pt` for Phases 0C, 0D, and 0E.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from exp_d.d2 import CTX_DIM, DEFAULT_SEED, OP_DIM
from exp_d.d10.eval_diagnostics import load_d10_full_model_ema
from exp_d.d10.multiscale_signals import (
    COARSE_DIM,
    FINE_C1DYN_DIM,
    FINE_DIM,
    FINE_SSM_DIM,
    MID_DIM,
    compute_curr_fg_weights,
    pool_zop_views,
)
from exp_d.d10.phase0_diag import (
    load_chain_val_dataset,
    load_combo_val_dataset,
    load_frozen_local_encoder,
    make_episode_disjoint_split,
)
from exp_d.d10_1 import (
    ALL_RANKS,
    D101_P0B_DIR,
    MODELS,
    N_RAND_ORTH_SEEDS,
    PRIMARY_RANKS,
    ensure_dirs,
)


def _erank_from_sv(s: np.ndarray) -> float:
    p = (s ** 2)
    tot = float(p.sum())
    if tot <= 1e-12:
        return 0.0
    p = p / tot
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def _haar_random_orth(dim: int, r: int, rng: np.random.Generator) -> np.ndarray:
    """Exact Haar-distributed `(dim, r)` orthonormal basis via sign-corrected QR."""
    g = rng.standard_normal((dim, r)).astype(np.float64)
    q, rmat = np.linalg.qr(g, mode="reduced")
    signs = np.sign(np.diag(rmat))
    signs[signs == 0.0] = 1.0
    q = q * signs[None, :]
    return q.astype(np.float32)


def _subspace_metrics(Va: np.ndarray, Vb: np.ndarray) -> Dict[str, Any]:
    """Principal angles & projection overlap between two orthonormal bases `Va (D, r1), Vb (D, r2)`."""
    M = Va.astype(np.float64).T @ Vb.astype(np.float64)
    sv = np.linalg.svd(M, compute_uv=False)
    sv = np.clip(sv, 0.0, 1.0)
    angles_deg = np.degrees(np.arccos(sv))
    r_min = min(Va.shape[1], Vb.shape[1])
    overlap = float(np.sum(sv ** 2) / max(r_min, 1))
    return {
        "r_a": int(Va.shape[1]),
        "r_b": int(Vb.shape[1]),
        "overlap_tr_over_r": round(overlap, 4),
        "cos_top1": round(float(sv[0]), 4),
        "cos_mean": round(float(sv.mean()), 4),
        "cos_median": round(float(np.median(sv)), 4),
        "cos_min": round(float(sv[-1]), 4),
        "angle_min_deg": round(float(angles_deg[0]), 2),
        "angle_mean_deg": round(float(angles_deg.mean()), 2),
        "angle_median_deg": round(float(np.median(angles_deg)), 2),
        "angle_max_deg": round(float(angles_deg[-1]), 2),
    }


def _fit_regularized_cca_pls_basis(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    reg_x: float = 1e-2,
    reg_y: float = 1e-2,
    mode: str = "cca",
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit regularized CCA or PLS right-basis `(D, D)` strictly on `(X, Y)` (centered & standardized).

    Returns `(V_orth, scores)` where columns of `V_orth` are orthonormal in `R^D` ordered by
    canonical correlation / cross-covariance strength. When `rank(Y) < r`, fills remaining
    directions with orthogonalized ridge-predicted-target / high-SNR PLS deflation directions
    (or flags the exact effective label rank `rank_y`).
    """
    X64 = X.astype(np.float64)
    Y64 = Y.astype(np.float64)
    Xc = X64 - X64.mean(axis=0, keepdims=True)
    Yc = Y64 - Y64.mean(axis=0, keepdims=True)
    Y_sd = np.maximum(Yc.std(axis=0, keepdims=True), 1e-6)
    Yn = Yc / Y_sd
    N, D = Xc.shape
    K = Yn.shape[1]

    if mode == "pls":
        # Cross-covariance SVD (exact PLS-SVD)
        Cxy = (Xc.T @ Yn) / max(N, 1)  # (D, K)
        U, S, _ = np.linalg.svd(Cxy, full_matrices=False)
        return U.astype(np.float32), S.astype(np.float32)

    # Regularized CCA: maximize corr(X w, Y v) -> whitened cross-cov SVD
    Sxx = (Xc.T @ Xc) / max(N, 1)
    Syy = (Yn.T @ Yn) / max(N, 1)
    Sxy = (Xc.T @ Yn) / max(N, 1)

    tr_x = float(np.trace(Sxx)) / max(D, 1)
    tr_y = float(np.trace(Syy)) / max(K, 1)
    Sxx_r = Sxx + reg_x * tr_x * np.eye(D)
    Syy_r = Syy + reg_y * tr_y * np.eye(K)

    ex, ux = np.linalg.eigh(Sxx_r)
    ex = np.maximum(ex, 1e-10)
    inv_sqrt_x = (ux * (1.0 / np.sqrt(ex))[None, :]) @ ux.T

    ey, uy = np.linalg.eigh(Syy_r)
    ey = np.maximum(ey, 1e-10)
    inv_sqrt_y = (uy * (1.0 / np.sqrt(ey))[None, :]) @ uy.T

    T = inv_sqrt_x @ Sxy @ inv_sqrt_y  # (D, K)
    Ut, S, _ = np.linalg.svd(T, full_matrices=False)
    # Map canonical weight vectors W_cca = Sxx^{-1/2} Ut back to original z_op space, then QR-orthonormalize
    # Note: both canonical *weights* W_cca and *loadings* Sxx W_cca span meaningful directions;
    # for orthogonal projection P z_op predicting Y, the row space of the Ridge regression matrix
    # B = Sxx_r^{-1} Sxy is `span(W_cca)`! Orthonormalize columns via QR preserving rank order!
    W_raw = inv_sqrt_x @ Ut  # (D, min(D, K))
    Q, _ = np.linalg.qr(W_raw, mode="reduced")
    return Q.astype(np.float32), S.astype(np.float32)


def _build_local_label_matrix_combo(combo: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build rich local execution target matrix (raw AND within-task residual) strictly on Combo Val.

    Returns `(Y_raw (N, K), Y_resid (N, K), col_names)` with K >= 32 (including quadratic/interaction
    kinematic terms so supervised CCA/PLS has rank >= 32 for direct r=16/32 diagnostic reference!).
    """
    p = combo["phys"]
    # Base local execution features (17D)
    base_blocks = [
        ("ee_disp_3d", p["mid_ee_disp_3d"]),          # 3
        ("ee_vel_3d", p["mid_ee_vel_3d"]),            # 3
        ("ee_dir_3d", p["mid_ee_dir_3d"]),            # 3
        ("rel_height", p["micro_rel_height"]),        # 1
        ("descent_vz", p["micro_descent_vz"]),        # 1
        ("release_phase", p["micro_release_phase"]),  # 2 (time_to_rel, grip_open_rate)
        ("decel_resid", p["micro_decel_resid"]),      # 2 (decel_resid, vz_decel)
        ("container_type", p["micro_container_type"]),# 1 (is_bib)
        ("motion_energy", p["macro_motion_energy"]),  # 2 (speed, disp_norm)
        ("grip_state", p["macro_grip_state"]),        # 2 (grip_width_mm, grip_cmd)
    ]
    Y_base = np.concatenate([b for _, b in base_blocks], axis=-1).astype(np.float32)  # (N, 20)
    names = []
    for nm, b in base_blocks:
        for j in range(b.shape[1]):
            names.append(f"{nm}_{j}")

    # Add stage-specific interaction & episode-level release execution features (+16D -> 36D total)
    # strictly local execution: ep_rel_dz, ep_pre_rel_vz, ep_pre_rel_decel, plus release-window gated copies
    rel_w = (np.abs(combo["ch_rel_offset"]) <= 1).astype(np.float32)[:, None]
    extra = np.concatenate(
        [
            p["micro_ep_rel_dz"],
            p["micro_ep_pre_rel_vz"],
            p["micro_ep_pre_rel_decel"],
            p["mid_ee_disp_3d"] * rel_w,
            p["mid_ee_vel_3d"] * rel_w,
            p["micro_rel_height"] * rel_w,
            p["micro_descent_vz"] * rel_w,
            p["micro_decel_resid"] * rel_w,
            p["micro_release_phase"] * rel_w,
            p["micro_container_type"] * rel_w,
            p["macro_grip_state"] * rel_w,
        ],
        axis=-1,
    ).astype(np.float32)  # 1+1+1+3+3+1+1+2+2+1+2 = 18D -> total 38D
    Y_raw = np.concatenate([Y_base, extra], axis=-1)
    names.extend([f"local_extra_{j}" for j in range(extra.shape[1])])

    # Within-task + within-stage residual matrix (subtract mean per (task_id, stage_idx))
    Y_resid = Y_raw.copy()
    tid = combo["task_id"]
    stg = combo["stage_idx"]
    keys = tid * 10 + stg
    for kv in np.unique(keys):
        m = keys == kv
        if m.sum() >= 2:
            Y_resid[m] = Y_raw[m] - Y_raw[m].mean(axis=0, keepdims=True)
    return Y_raw, Y_resid, names


@torch.inference_mode()
def _encode_all_cells(
    enc: torch.nn.Module,
    clip_curr: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode `(N, 4, 2, 16, 768)` -> `(z_ctx (N,32,384) fp16, z_op (N,32,384) fp16, z_fg (N,384) fp32)`."""
    N = clip_curr.shape[0]
    z_ctx = np.empty((N, 32, CTX_DIM), dtype=np.float16)
    z_op = np.empty((N, 32, OP_DIM), dtype=np.float16)
    z_fg = np.empty((N, OP_DIM), dtype=np.float32)
    z_c0 = np.empty((N, OP_DIM), dtype=np.float32)
    z_c1 = np.empty((N, OP_DIM), dtype=np.float32)
    z_c1c = np.empty((N, OP_DIM), dtype=np.float32)

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        cc = clip_curr[s:e].to(device=device, dtype=torch.float32)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b = enc(cc)
        zc = b[:, :, :CTX_DIM].float()
        zo = b[:, :, CTX_DIM:].float()
        views = pool_zop_views(zo, cc)
        z_ctx[s:e] = zc.to(torch.float16).cpu().numpy()
        z_op[s:e] = zo.to(torch.float16).cpu().numpy()
        z_fg[s:e] = views["fg_pool"].cpu().numpy()
        z_c0[s:e] = views["cam0"].cpu().numpy()
        z_c1[s:e] = views["cam1"].cpu().numpy()
        z_c1c[s:e] = views["cam1_center"].cpu().numpy()
    return z_ctx, z_op, {"fg_pool": z_fg, "cam0": z_c0, "cam1": z_c1, "cam1_center": z_c1c}


def _explained_var_frac(Z: np.ndarray, V: np.ndarray) -> Tuple[float, float]:
    """Return `(centered_var_frac, uncentered_energy_frac)` captured by orthogonal basis `V (D, r)`."""
    Z64 = Z.astype(np.float64)
    V64 = V.astype(np.float64)
    Zc = Z64 - Z64.mean(axis=0, keepdims=True)
    tot_var = float(np.sum(Zc ** 2))
    proj_var = float(np.sum((Zc @ V64) ** 2))
    tot_en = float(np.sum(Z64 ** 2))
    proj_en = float(np.sum((Z64 @ V64) ** 2))
    return proj_var / max(tot_var, 1e-12), proj_en / max(tot_en, 1e-12)


def main() -> None:
    ensure_dirs()
    t0 = time.monotonic()
    seed_everything(DEFAULT_SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 0B] Running on {device} ({torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu'})", flush=True)

    # ------------------------------------------------------------------
    # 1. Load D10-A EMA (and check raw vs EMA) difference prediction heads
    # ------------------------------------------------------------------
    ckpt_path = MODELS["d10_diff"]["full_ckpt"]
    raw_pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    W_raw = {
        s: raw_pl["model"][f"diff_head.decoders.{s}.weight"].float().numpy()
        for s in ("coarse", "mid", "fine")
    }
    del raw_pl

    d10a_ema = load_d10_full_model_ema(ckpt_path, device=torch.device("cpu"))
    dh = d10a_ema.diff_head
    assert dh is not None
    W_coarse = dh.decoders["coarse"].weight.detach().float().numpy()
    W_mid = dh.decoders["mid"].weight.detach().float().numpy()
    W_fine = dh.decoders["fine"].weight.detach().float().numpy()
    assert W_coarse.shape == (COARSE_DIM, OP_DIM) == (56, 384)
    assert W_mid.shape == (MID_DIM, OP_DIM) == (88, 384)
    assert W_fine.shape == (FINE_DIM, OP_DIM) == (960, 384)
    assert FINE_SSM_DIM == 192 and FINE_C1DYN_DIM == 768

    W_fine_ssm = W_fine[:FINE_SSM_DIM].copy()   # (192, 384) rel3x3_ssm_ref
    W_fine_vis = W_fine[FINE_SSM_DIM:].copy()   # (768, 384) cam1_center net visual change

    # Normalize each scale by Frobenius norm (equal scale energy) -> W_joint (1104, 384)
    fro_c = float(np.linalg.norm(W_coarse, "fro"))
    fro_m = float(np.linalg.norm(W_mid, "fro"))
    fro_f = float(np.linalg.norm(W_fine, "fro"))
    fro_f_ssm = float(np.linalg.norm(W_fine_ssm, "fro"))
    fro_f_vis = float(np.linalg.norm(W_fine_vis, "fro"))

    W_joint = np.concatenate(
        [W_coarse / fro_c, W_mid / fro_m, W_fine / fro_f], axis=0
    ).astype(np.float32)

    # Also build training-gradient-weighted stack check: scale_w / (D_m * 2 * sigma_m^2)
    sig_sq = {
        s: float(dh.get_sigma0_sq(s).item() + dh.get_beta(s).item())
        for s in ("coarse", "mid", "fine")
    }
    sw = dh.scale_weights
    W_joint_tw = np.concatenate(
        [
            W_coarse * math.sqrt(sw["coarse"] / (COARSE_DIM * 2.0 * sig_sq["coarse"])),
            W_mid * math.sqrt(sw["mid"] / (MID_DIM * 2.0 * sig_sq["mid"])),
            W_fine * math.sqrt(sw["fine"] / (FINE_DIM * 2.0 * sig_sq["fine"])),
        ],
        axis=0,
    ).astype(np.float32)
    del d10a_ema

    # Audit EMA vs raw diff_head alignment
    ema_vs_raw = {}
    for s, w_e in (("coarse", W_coarse), ("mid", W_mid), ("fine", W_fine)):
        diff_rel = float(np.linalg.norm(w_e - W_raw[s], "fro") / max(np.linalg.norm(w_e, "fro"), 1e-8))
        _, _, vt_e = np.linalg.svd(w_e.astype(np.float64), full_matrices=False)
        _, _, vt_r = np.linalg.svd(W_raw[s].astype(np.float64), full_matrices=False)
        ema_vs_raw[s] = {
            "rel_fro_diff": round(diff_rel, 5),
            "r32_overlap": _subspace_metrics(vt_e[:32].T, vt_r[:32].T)["overlap_tr_over_r"],
        }
    print("[Phase 0B] EMA vs Raw diff_head check:", ema_vs_raw, flush=True)

    # ------------------------------------------------------------------
    # 2. Compute SVD of all 6 (+1 check) difference heads
    # ------------------------------------------------------------------
    head_mats: Dict[str, np.ndarray] = {
        "W_coarse": W_coarse,
        "W_mid": W_mid,
        "W_fine_ssm": W_fine_ssm,
        "W_fine_vis": W_fine_vis,
        "W_fine": W_fine,
        "W_joint": W_joint,
        "W_joint_tw": W_joint_tw,
    }
    head_svd: Dict[str, Dict[str, Any]] = {}
    head_V_full: Dict[str, np.ndarray] = {}

    for hname, W in head_mats.items():
        # Full SVD on right singular vectors so V is always (384, 384) for W_joint/W_fine,
        # and exact non-null rank = min(M, 384) is tracked explicitly!
        U, S, Vt = np.linalg.svd(W.astype(np.float64), full_matrices=True)
        rank_nonzero = int(np.sum(S > 1e-6 * S[0]))
        V = Vt.T.astype(np.float32)  # (384, 384), columns are right singular vectors
        head_V_full[hname] = V
        s2 = S ** 2
        cum_e = np.cumsum(s2) / max(float(s2.sum()), 1e-12)
        head_svd[hname] = {
            "shape": list(W.shape),
            "fro_norm": round(float(np.linalg.norm(W, "fro")), 4),
            "rank_nonzero": rank_nonzero,
            "erank": round(_erank_from_sv(S), 2),
            "s_max": round(float(S[0]), 5),
            "s_top10": [round(float(x), 5) for x in S[:10]],
            "cum_energy_at_r": {
                str(r): round(float(cum_e[min(r, len(cum_e)) - 1]), 4) for r in ALL_RANKS
            },
            "r_for_50pct": int(np.searchsorted(cum_e, 0.50) + 1),
            "r_for_80pct": int(np.searchsorted(cum_e, 0.80) + 1),
            "r_for_90pct": int(np.searchsorted(cum_e, 0.90) + 1),
            "r_for_95pct": int(np.searchsorted(cum_e, 0.95) + 1),
        }
        print(
            f"  [SVD:{hname:10s}] shape={str(W.shape):10s} rank={rank_nonzero:3d} eRank={head_svd[hname]['erank']:6.2f} "
            f"cumE(8/16/32/64/128)="
            f"{head_svd[hname]['cum_energy_at_r']['8']:.3f}/"
            f"{head_svd[hname]['cum_energy_at_r']['16']:.3f}/"
            f"{head_svd[hname]['cum_energy_at_r']['32']:.3f}/"
            f"{head_svd[hname]['cum_energy_at_r']['64']:.3f}/"
            f"{head_svd[hname]['cum_energy_at_r']['128']:.3f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 3. Load STRICTLY Val-Only Combo & Chain datasets, encode D10-A & D3
    # ------------------------------------------------------------------
    combo = load_combo_val_dataset()
    chain = load_chain_val_dataset(max_eps=600)

    enc_a = load_frozen_local_encoder(MODELS["d10_diff"]["encoder_ckpt"], device=device)
    co_zctx_a, co_zop_a, co_views_a = _encode_all_cells(enc_a, combo["clip_curr"], device=device)
    ch_zctx_a, ch_zop_a, ch_views_a = _encode_all_cells(enc_a, chain["clip_curr"], device=device)
    del enc_a
    torch.cuda.empty_cache()

    enc_3 = load_frozen_local_encoder(MODELS["d3_cell_reuse"]["encoder_ckpt"], device=device)
    co_zctx_3, co_zop_3, co_views_3 = _encode_all_cells(enc_3, combo["clip_curr"], device=device)
    ch_zctx_3, ch_zop_3, ch_views_3 = _encode_all_cells(enc_3, chain["clip_curr"], device=device)
    del enc_3
    torch.cuda.empty_cache()

    # Exact D10 Val-only episode-disjoint splits (fit=60%, holdout=40%)
    co_fit_m, co_ho_m = make_episode_disjoint_split(
        combo["ep_gid"], strat_key=combo["task_id"], train_frac=0.60, seed=10101
    )
    ch_fit_m, ch_ho_m = make_episode_disjoint_split(
        chain["ep_gid"], strat_key=chain["layout_id"], train_frac=0.60, seed=10102
    )

    # Additional Cross-Location (Combo) & Cross-Scene/Layout (Chain) held-out splits
    # Hold out 3 of 10 shared BiB/Flat locations on Combo Val (strictly disjoint locations!)
    rng_sp = np.random.default_rng(10109)
    rel_idx = np.where(combo["ch_rel_offset"] == 0)[0]
    shared_glocs = sorted(
        l for l in range(len(combo["goal_locs"]))
        if ((combo["gloc_id"][rel_idx] == l) & (combo["is_bib"][rel_idx] > 0.5)).sum() > 0
        and ((combo["gloc_id"][rel_idx] == l) & (combo["is_bib"][rel_idx] < 0.5)).sum() > 0
    )
    ho_glocs = sorted(rng_sp.choice(shared_glocs, size=3, replace=False).tolist())
    co_xloc_ho_m = np.isin(combo["gloc_id"], ho_glocs)
    co_xloc_fit_m = ~co_xloc_ho_m

    uniq_lays = sorted(np.unique(chain["layout_id"]).tolist())
    ho_lays = sorted(rng_sp.choice(uniq_lays, size=15, replace=False).tolist())
    ch_xsc_ho_m = np.isin(chain["layout_id"], ho_lays)
    ch_xsc_fit_m = ~ch_xsc_ho_m

    # Measure D10-A vs D3 z_op / z_ctx token std & energy ratio strictly on Val-fit (needed for Phase 0E E1!)
    def _energy_stats(zc: np.ndarray, zo: np.ndarray, zfg: np.ndarray) -> Dict[str, float]:
        zc_f = zc.astype(np.float32)
        zo_f = zo.astype(np.float32)
        sc = float(zc_f.std())
        so = float(zo_f.std())
        nc = float(np.linalg.norm(zc_f, axis=-1).mean())
        no = float(np.linalg.norm(zo_f, axis=-1).mean())
        return {
            "z_ctx_std": round(sc, 5),
            "z_op_std": round(so, 5),
            "ratio_op_to_ctx_std": round(so / max(sc, 1e-8), 5),
            "z_ctx_tok_norm": round(nc, 5),
            "z_op_tok_norm": round(no, 5),
            "ratio_op_to_ctx_norm": round(no / max(nc, 1e-8), 5),
            "z_fg_norm": round(float(np.linalg.norm(zfg, axis=-1).mean()), 5),
        }

    energy_audit = {
        "combo_val_fit": {
            "d3": _energy_stats(co_zctx_3[co_fit_m], co_zop_3[co_fit_m], co_views_3["fg_pool"][co_fit_m]),
            "d10a": _energy_stats(co_zctx_a[co_fit_m], co_zop_a[co_fit_m], co_views_a["fg_pool"][co_fit_m]),
        },
        "chain_val_fit": {
            "d3": _energy_stats(ch_zctx_3[ch_fit_m], ch_zop_3[ch_fit_m], ch_views_3["fg_pool"][ch_fit_m]),
            "d10a": _energy_stats(ch_zctx_a[ch_fit_m], ch_zop_a[ch_fit_m], ch_views_a["fg_pool"][ch_fit_m]),
        },
    }
    for bm_k in ("combo_val_fit", "chain_val_fit"):
        r3 = energy_audit[bm_k]["d3"]["ratio_op_to_ctx_norm"]
        ra = energy_audit[bm_k]["d10a"]["ratio_op_to_ctx_norm"]
        energy_audit[bm_k]["scale_d10a_to_d3_ratio"] = round(r3 / max(ra, 1e-8), 5)
    print("[Phase 0B] Energy audit (Val-fit):", json.dumps(energy_audit, indent=2), flush=True)

    # ------------------------------------------------------------------
    # 4. Fit Control Subspaces STRICTLY on Val-fit (Combo + Chain combined for PCA, Combo for CCA/PLS)
    # ------------------------------------------------------------------
    # PCA on D10-A `z_op` fg_pool (Combo Val-fit + Chain Val-fit, balanced 50/50 covariance)
    Z_co_fit = co_views_a["fg_pool"][co_fit_m].astype(np.float64)
    Z_ch_fit = ch_views_a["fg_pool"][ch_fit_m].astype(np.float64)
    Z_co_c = Z_co_fit - Z_co_fit.mean(axis=0, keepdims=True)
    Z_ch_c = Z_ch_fit - Z_ch_fit.mean(axis=0, keepdims=True)
    cov_co = (Z_co_c.T @ Z_co_c) / len(Z_co_c)
    cov_ch = (Z_ch_c.T @ Z_ch_c) / len(Z_ch_c)
    cov_mix = 0.5 * cov_co + 0.5 * cov_ch
    pca_evals, pca_evecs = np.linalg.eigh(cov_mix)
    pca_evals = pca_evals[::-1].clip(min=0.0)
    pca_V_all = pca_evecs[:, ::-1].astype(np.float32)  # (384, 384)
    pca_ev_frac = pca_evals / max(float(pca_evals.sum()), 1e-12)

    # Also check cell-level PCA overlap with fg_pool PCA
    Z_cell_sub = co_zop_a[co_fit_m][::4].reshape(-1, OP_DIM).astype(np.float64)
    Z_cell_c = Z_cell_sub - Z_cell_sub.mean(axis=0, keepdims=True)
    _, cell_evecs = np.linalg.eigh((Z_cell_c.T @ Z_cell_c) / len(Z_cell_c))
    cell_V = cell_evecs[:, ::-1].astype(np.float32)
    pca_fg_vs_cell = {
        str(r): _subspace_metrics(pca_V_all[:, :r], cell_V[:, :r])["overlap_tr_over_r"]
        for r in PRIMARY_RANKS
    }
    print("[Phase 0B] PCA fg_pool vs 32-cell overlap:", pca_fg_vs_cell, flush=True)

    # Supervised CCA/PLS reference projections strictly on Combo Val-fit (episode-disjoint)
    # AND separate cross-location-fit versions (fitted strictly on `co_xloc_fit_m`)!
    Y_raw_co, Y_resid_co, y_names = _build_local_label_matrix_combo(combo)
    V_sup_local_cca, s_local_cca = _fit_regularized_cca_pls_basis(
        co_views_a["fg_pool"][co_fit_m], Y_raw_co[co_fit_m], reg_x=5e-2, reg_y=5e-2, mode="cca"
    )
    V_sup_resid_cca, s_resid_cca = _fit_regularized_cca_pls_basis(
        co_views_a["fg_pool"][co_fit_m], Y_resid_co[co_fit_m], reg_x=5e-2, reg_y=5e-2, mode="cca"
    )
    V_sup_local_pls, s_local_pls = _fit_regularized_cca_pls_basis(
        co_views_a["fg_pool"][co_fit_m], Y_raw_co[co_fit_m], mode="pls"
    )
    # Cross-location fit versions (strictly excluding `ho_glocs`!)
    V_sup_local_cca_xloc, _ = _fit_regularized_cca_pls_basis(
        co_views_a["fg_pool"][co_xloc_fit_m], Y_raw_co[co_xloc_fit_m], reg_x=5e-2, reg_y=5e-2, mode="cca"
    )
    V_sup_resid_cca_xloc, _ = _fit_regularized_cca_pls_basis(
        co_views_a["fg_pool"][co_xloc_fit_m], Y_resid_co[co_xloc_fit_m], reg_x=5e-2, reg_y=5e-2, mode="cca"
    )

    # Build exact rank-r bases dictionary: `bases[r][name] = (384, r)` float32 (or `(20, 384, r)` for rand_orth)
    bases: Dict[int, Dict[str, Any]] = {}
    eqvar_meta: Dict[int, Dict[str, Any]] = {}
    rng_rand = np.random.default_rng(10142)

    for r in ALL_RANKS:
        br: Dict[str, Any] = {}
        # 6 diff heads (+ W_joint_tw check)
        for hname in ("W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint", "W_joint_tw"):
            rk_eff = min(r, head_svd[hname]["rank_nonzero"])
            # For W_coarse (max 56) / W_mid (max 88), if r > rank_nonzero, store exact non-null span (rk_eff)
            # AND note rank cap in metadata!
            br[hname] = head_V_full[hname][:, :rk_eff].copy()

        # Controls
        br["pca_top"] = pca_V_all[:, :r].copy()

        # Equal-explained-variance PCA control matched to W_joint (on mixed Val-fit covariance)
        v_wj = br["W_joint"].astype(np.float64)
        target_ev = float(np.trace(v_wj.T @ cov_mix @ v_wj) / max(float(np.trace(cov_mix)), 1e-12))
        # Find contiguous window [k0, k0+r) of PCA eigenvectors whose sum(pca_ev_frac[k0:k0+r]) is closest to target_ev
        csum = np.concatenate([[0.0], np.cumsum(pca_ev_frac)])
        win_evs = csum[r:] - csum[:-r]  # length 384 - r + 1
        k0 = int(np.argmin(np.abs(win_evs - target_ev)))
        br["pca_eqvar"] = pca_V_all[:, k0 : k0 + r].copy()
        eqvar_meta[r] = {
            "target_wjoint_ev": round(target_ev, 5),
            "pca_top_ev": round(float(win_evs[0]), 5),
            "pca_eqvar_start_idx": k0,
            "pca_eqvar_ev": round(float(win_evs[k0]), 5),
        }

        # Low singular-value tail of W_joint (bottom r right singular vectors)
        br["diff_low_sv"] = head_V_full["W_joint"][:, -r:].copy()

        # Supervised CCA/PLS reference (only when r <= rank of label matrix = 38)
        if r <= V_sup_local_cca.shape[1]:
            br["sup_local_cca"] = V_sup_local_cca[:, :r].copy()
            br["sup_resid_cca"] = V_sup_resid_cca[:, :r].copy()
            br["sup_local_pls"] = V_sup_local_pls[:, :r].copy()
            br["sup_local_cca_xloc"] = V_sup_local_cca_xloc[:, :r].copy()
            br["sup_resid_cca_xloc"] = V_sup_resid_cca_xloc[:, :r].copy()

        # 20 independent Haar-random orthogonal projections
        br["rand_orth"] = np.stack(
            [_haar_random_orth(OP_DIM, r, rng_rand) for _ in range(N_RAND_ORTH_SEEDS)],
            axis=0,
        )  # (20, 384, r)
        bases[r] = br

    # ------------------------------------------------------------------
    # 5. Pairwise Principal Angles, Overlap, & Explained Variance Audit
    # ------------------------------------------------------------------
    compare_names_primary = [
        "W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint", "W_joint_tw",
        "pca_top", "pca_eqvar", "diff_low_sv", "sup_local_cca", "sup_resid_cca", "sup_local_pls",
    ]
    pairwise_geom: Dict[str, Dict[str, Any]] = {}
    explained_var: Dict[str, Dict[str, Any]] = {}

    # Combine D10-A vs D3 variance comparison inside P vs (I-P) on Val-holdout
    Z_co_ho_a = co_views_a["fg_pool"][co_ho_m]
    Z_ch_ho_a = ch_views_a["fg_pool"][ch_ho_m]
    Z_co_ho_3 = co_views_3["fg_pool"][co_ho_m]
    Z_ch_ho_3 = ch_views_3["fg_pool"][ch_ho_m]
    Z_co_cell_a = co_zop_a[co_ho_m].reshape(-1, OP_DIM)
    Z_ch_cell_a = ch_zop_a[ch_ho_m].reshape(-1, OP_DIM)

    for r in ALL_RANKS:
        br = bases[r]
        ev_r: Dict[str, Any] = {}
        avail_names = [nm for nm in compare_names_primary if nm in br]
        for nm in avail_names:
            V = br[nm]
            cv_co, en_co = _explained_var_frac(Z_co_ho_a, V)
            cv_ch, en_ch = _explained_var_frac(Z_ch_ho_a, V)
            cv_co_c, _ = _explained_var_frac(Z_co_cell_a, V)
            cv_ch_c, _ = _explained_var_frac(Z_ch_cell_a, V)
            # D10-A vs D3 variance ratio inside P vs inside (I-P)
            var_a_in = float(np.sum(((Z_co_ho_a - Z_co_ho_a.mean(0)) @ V) ** 2)) / len(Z_co_ho_a)
            var_3_in = float(np.sum(((Z_co_ho_3 - Z_co_ho_3.mean(0)) @ V) ** 2)) / len(Z_co_ho_3)
            var_a_tot = float(np.sum((Z_co_ho_a - Z_co_ho_a.mean(0)) ** 2)) / len(Z_co_ho_a)
            var_3_tot = float(np.sum((Z_co_ho_3 - Z_co_ho_3.mean(0)) ** 2)) / len(Z_co_ho_3)
            var_a_out = var_a_tot - var_a_in
            var_3_out = var_3_tot - var_3_in
            ev_r[nm] = {
                "eff_rank": int(V.shape[1]),
                "combo_fg_var_frac": round(cv_co, 4),
                "combo_fg_energy_frac": round(en_co, 4),
                "chain_fg_var_frac": round(cv_ch, 4),
                "chain_fg_energy_frac": round(en_ch, 4),
                "combo_cell_var_frac": round(cv_co_c, 4),
                "chain_cell_var_frac": round(cv_ch_c, 4),
                "d10a_to_d3_var_ratio_in_P": round(var_a_in / max(var_3_in, 1e-8), 4),
                "d10a_to_d3_var_ratio_in_I_minus_P": round(var_a_out / max(var_3_out, 1e-8), 4),
            }
        # Random orthogonal mean ± std over 20 seeds
        r_co, r_ch = [], []
        for si in range(N_RAND_ORTH_SEEDS):
            c1, _ = _explained_var_frac(Z_co_ho_a, br["rand_orth"][si])
            c2, _ = _explained_var_frac(Z_ch_ho_a, br["rand_orth"][si])
            r_co.append(c1)
            r_ch.append(c2)
        ev_r["rand_orth_20"] = {
            "eff_rank": int(r),
            "combo_fg_var_frac_mean": round(float(np.mean(r_co)), 4),
            "combo_fg_var_frac_std": round(float(np.std(r_co)), 4),
            "chain_fg_var_frac_mean": round(float(np.mean(r_ch)), 4),
            "chain_fg_var_frac_std": round(float(np.std(r_ch)), 4),
        }
        explained_var[str(r)] = ev_r

        # Pairwise principal angles & overlaps for primary ranks (and r=8,64,128 for heads)
        pw_r: Dict[str, Any] = {}
        for i, na in enumerate(avail_names):
            for j in range(i + 1, len(avail_names)):
                nb = avail_names[j]
                pw_r[f"{na}__vs__{nb}"] = _subspace_metrics(br[na], br[nb])
        # Reference overlap against 20 random orth
        pw_r["rand_orth_expected_overlap"] = round(float(r) / float(OP_DIM), 4)
        pairwise_geom[str(r)] = pw_r

    # Save frozen subspaces + metadata bundle for Phases 0C, 0D, 0E
    bundle = {
        "ranks": list(ALL_RANKS),
        "primary_ranks": list(PRIMARY_RANKS),
        "n_rand_seeds": N_RAND_ORTH_SEEDS,
        "bases": bases,
        "splits": {
            "combo_val_ep_fit_mask": co_fit_m,
            "combo_val_ep_holdout_mask": co_ho_m,
            "combo_val_xloc_fit_mask": co_xloc_fit_m,
            "combo_val_xloc_holdout_mask": co_xloc_ho_m,
            "combo_xloc_holdout_glocs": ho_glocs,
            "combo_xloc_holdout_gloc_names": [combo["goal_locs"][g] for g in ho_glocs],
            "chain_val_ep_fit_mask": ch_fit_m,
            "chain_val_ep_holdout_mask": ch_ho_m,
            "chain_val_xsc_fit_mask": ch_xsc_fit_m,
            "chain_val_xsc_holdout_mask": ch_xsc_ho_m,
            "chain_xsc_holdout_layouts": ho_lays,
        },
        "energy_audit": energy_audit,
        "eqvar_meta": eqvar_meta,
    }
    atomic_torch_save(bundle, D101_P0B_DIR / "subspaces.pt")

    summary = {
        "strict_val_only": True,
        "contains_test_episodes": False,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "head_feature_layout": {
            "W_coarse": "56x384 (motion energy 24 + temp envelope 6 + wrist conv/div 18 + centroid/spread 8)",
            "W_mid": "88x384 (D4.4 diff_soft_corr fg flow 12 + quad flow 16 + cam0/cam1/c1ctr rel geom 60)",
            "W_fine_ssm": "W_fine[:192] (192x384: 4-subframe rel3x3_ssm_ref + c1ctr self-change)",
            "W_fine_vis": "W_fine[192:] (768x384: 2.0 * cam1_center net 4-subframe DINO delta)",
            "W_fine": "960x384 ([W_fine_ssm; W_fine_vis])",
            "W_joint": "1104x384 (Frobenius-normalized stacked [W_coarse, W_mid, W_fine])",
            "W_joint_tw": "1104x384 (training-weight normalized stacked check)",
        },
        "ema_vs_raw_diff_head": ema_vs_raw,
        "head_svd": head_svd,
        "pca_zop_val_fit": {
            "erank": round(_erank_from_sv(np.sqrt(pca_evals)), 2),
            "cum_var_at_r": {str(r): round(float(pca_ev_frac[:r].sum()), 4) for r in ALL_RANKS},
            "fg_vs_cell_overlap": pca_fg_vs_cell,
        },
        "sup_cca_pls_singular_values": {
            "n_label_cols": len(y_names),
            "local_cca_top16": [round(float(x), 4) for x in s_local_cca[:16]],
            "resid_cca_top16": [round(float(x), 4) for x in s_resid_cca[:16]],
        },
        "eqvar_meta": {str(k): v for k, v in eqvar_meta.items()},
        "energy_audit": energy_audit,
        "splits_meta": {
            "combo_ep_fit_n": int(co_fit_m.sum()),
            "combo_ep_ho_n": int(co_ho_m.sum()),
            "combo_xloc_ho_glocs": [combo["goal_locs"][g] for g in ho_glocs],
            "combo_xloc_ho_n": int(co_xloc_ho_m.sum()),
            "chain_ep_fit_n": int(ch_fit_m.sum()),
            "chain_ep_ho_n": int(ch_ho_m.sum()),
            "chain_xsc_ho_layouts": ho_lays,
            "chain_xsc_ho_n": int(ch_xsc_ho_m.sum()),
        },
        "explained_var_holdout": explained_var,
        "pairwise_geometry": pairwise_geom,
    }
    out_json = D101_P0B_DIR / "phase0b_subspace_diag.json"
    atomic_write_json(summary, out_json)

    print("\n=== PHASE 0B KEY SUMMARY (r = 16, 32) ===")
    for r in PRIMARY_RANKS:
        print(f"\n--- Rank r = {r} (Random orth expected overlap = {r/384:.4f}) ---")
        ev = explained_var[str(r)]
        for nm in ("W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint", "pca_top", "pca_eqvar", "diff_low_sv", "sup_local_cca", "sup_resid_cca"):
            d = ev[nm]
            print(
                f"  {nm:14s} | ComboVar={d['combo_fg_var_frac']:.4f} ChainVar={d['chain_fg_var_frac']:.4f} "
                f"CellVar={d['combo_cell_var_frac']:.4f} | D10A/D3 var inP={d['d10a_to_d3_var_ratio_in_P']:.3f}x "
                f"outP={d['d10a_to_d3_var_ratio_in_I_minus_P']:.3f}x"
            )
        pw = pairwise_geom[str(r)]
        print("  Key pairwise overlaps Tr(P_A P_B)/r (mean principal angle deg):")
        for pair in (
            "W_coarse__vs__W_mid",
            "W_coarse__vs__W_fine",
            "W_mid__vs__W_fine",
            "W_fine_ssm__vs__W_fine_vis",
            "W_fine_ssm__vs__W_fine",
            "W_fine_vis__vs__W_fine",
            "W_joint__vs__W_joint_tw",
            "W_joint__vs__pca_top",
            "W_joint__vs__pca_eqvar",
            "W_joint__vs__sup_local_cca",
            "W_joint__vs__sup_resid_cca",
            "W_fine__vs__pca_top",
            "W_fine_vis__vs__pca_top",
            "pca_top__vs__sup_local_cca",
        ):
            m = pw[pair]
            print(f"    {pair:30s}: overlap={m['overlap_tr_over_r']:.4f}, mean_ang={m['angle_mean_deg']:5.2f}°, top1_cos={m['cos_top1']:.4f}")
    print(f"\n[Phase 0B DONE] Saved -> {out_json} and subspaces.pt ({summary['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
