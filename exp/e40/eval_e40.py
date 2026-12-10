#!/usr/bin/env python3
"""E40 Unified Comprehensive Evaluation Suite.

Evaluates any model (`raw_clip`, `e37_0x`, `e38_b`, `e40_base`, `e40_a`, `e40_b`, `e40_c`)
across ALL 6 required E40 benchmarks with exact comparability to E37/E38/E39:
  1. DROID Strict Zero-Shared-Camera (`masked_wrist` + `dup_ext` + `zero_wrist`):
       - Left <-> Right state retrieval (R@1, R@5, R@10, MRR, Median Rank, margin)
       - Delta consistency Δz_L ≈ Δz_R (gap=16 & gap=32, 95% CI, centered, win rate, Δ-R@1)
       - Within-Episode Correct-Time vs Time-Mismatched (6x6 matrix, R@1, 2AFC, AUROC,
         margin, High- vs Low-Motion stratification) — verifies true motion vs background!
       - Within-Episode Cross-View Analogy (W1->W2 & W1->W3)
       - DROID ext-only eRank & Anisotropy
  2. Cross-View Reuse Donor Ablation (Held-Out DROID Val N=1,000, tau in {4, 8, 15}):
       - Native CVR Predictor (for E40-B / E40-C)
       - Standardized Frozen-Feature CVR Probe (for ALL models including Raw CLIP, E37-0x,
         E38-B, Baseline, E40-A, E40-B, E40-C)
       - Compares True Donor vs Null / Random / Time-Shuffled Same-Episode Donor
  3. LIBERO & RLBench Cross-Scene / Cross-Object Retrieval + Action / Interaction / Phase Probes:
       - Chain val_v100, Zero-Shot libero_unseen, Combination Unseen-10, RLBench-18
       - Evaluated on BOTH standard dual-camera `raw` AND strict zero-wrist `no_wrist`!
       - Pooled 3-Dataset Effective Rank, Anisotropy, Uniformity, xDS-kNN@1
  4. E39 Analogy Benchmark (exact cached e39_eval_bank.npz / e39_eval_clips.npz):
       - consec_16f, cross_stage_nonadj, cross_object slice, cross_dataset_transfer
       - Evaluated on BOTH `raw` (dual-cam) AND `no_wrist` (ext-only)!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json, seed_everything
from e9 import DEFAULT_DENSE_CACHE_DIR
from e12.eval_suite import _ridge_fit_predict
from e18 import GEN_CACHE_DIR
from e25.phase_a_retrieval import load_shared_segment_context
from e29.eval_representation import (
    compute_macro_f1,
    encode_all_segments,
    encode_clips_from_arrays,
    fast_roc_auc,
    fit_gpu_linear_classifier,
)
from e32 import E32_CACHE_DIR, E32_PAIRS_DIR
from e32.run_diagnostics import (
    compute_geometry_and_controls,
    compute_spectral_and_collapse_stats,
    evaluate_retrieval_and_multiscale,
    extract_repr_array,
)
from e34 import E30_COMBO_CACHE_DIR, E30_RLBENCH_CACHE_DIR
from e34.eval_repr_multidata import (
    _build_rlbench_eval_kinematics,
    _compute_geom_metrics,
    _extract_combo_test_3d_kinematics,
)
from e37 import E37_DROID_CACHE_DIR, E37_MANIFEST_DIR, LOCAL_WINDOW_LEN, OP_DIM, Z_OP_DIM
from e37.data import _gather_windows_from_mm, _open_feat_memmap
from e37_metric_calibration.audit_eval import (
    _encode_single_cam_masked_wrist,
    _lr_retrieval_stats,
    build_libero_unseen_scene_controlled_pairs,
    run_libero_unseen_audit,
)
from e38.edge_audit_e38 import load_e38_model
from e39.analogy_audit import (
    DATASET_NAMES as E39_DATASET_NAMES,
    EVAL_BANK_NPZ,
    EVAL_CLIPS_NPZ,
    EVAL_META_JSON,
)
from e39.analogy_audit.exp_a_cross_view import (
    EXP_A_SEED,
    _bootstrap_ci,
    _eval_delta_alignment,
    _eval_within_episode_cross_view_analogy,
    _encode_clips as _e39_encode_clips,
)
from e39.analogy_audit.exp_b_analogy import (
    EXP_B_SEED,
    _eval_cross_dataset_transfer,
    _score_queries_on_pools,
    build_candidate_pools,
    build_consec_quadruples_for_ds,
    build_nonadj_cross_stage_quadruples_for_ds,
)

from e40 import (
    CVR_TAUS,
    E37_0X_8K_CKPT,
    E37_0X_24K_CKPT,
    E38_B_8K_CKPT,
    E38_B_24K_CKPT,
    E40_DIAG_EVAL_DIR,
    E40_FULL_EVAL_DIR,
    EMBED_DIM,
    VARIANT_SPECS,
    encoder_ckpt,
    ensure_dirs,
)
from e40.model import CrossViewReusePredictor, E40CrossViewModel


def _r2(pred: np.ndarray, gt: np.ndarray) -> float:
    var = float(((gt - gt.mean(axis=0, keepdims=True)) ** 2).mean())
    return float(1.0 - np.mean((pred - gt) ** 2) / max(var, 1e-12))


def load_any_model(
    model_key: str, ckpt_path: Optional[Path], device: torch.device
) -> Tuple[Optional[nn.Module], Optional[nn.Module], Dict[str, Any]]:
    """Return `(full_model, local_encoder, meta)` for any E40/E38/E37 checkpoint or `raw_clip`."""
    if model_key == "raw_clip":
        return None, None, {"model_key": "raw_clip", "label": "Raw CLIP (Zero-Train)", "step": 0, "ckpt": "none"}

    if model_key in VARIANT_SPECS:
        assert ckpt_path is not None and ckpt_path.is_file(), f"Missing E40 ckpt: {ckpt_path}"
        spec = VARIANT_SPECS[model_key]
        pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        fm = E40CrossViewModel(
            use_cvc=bool(spec["use_cvc"]),
            use_cvr=bool(spec["use_cvr"]),
            init_seed=42,
        ).to(device)
        fm.load_state_dict(pl["model"], strict=True)
        fm.eval()
        return fm, fm.local_encoder, {
            "model_key": model_key,
            "label": str(spec["label"]),
            "step": int(pl.get("step", -1)),
            "ckpt": str(ckpt_path),
            "is_e40": True,
            "use_cvr": bool(spec["use_cvr"]),
        }

    if model_key in ("e37_0x", "e38_b"):
        assert ckpt_path is not None and ckpt_path.is_file(), f"Missing ref ckpt: {ckpt_path}"
        fm, pl = load_e38_model(ckpt_path, model_key, device)
        fm.eval()
        label = "E37-0x (Ref)" if model_key == "e37_0x" else "E38-B (Ref)"
        return fm, fm.local_encoder, {
            "model_key": model_key,
            "label": label,
            "step": int(pl.get("step", -1)),
            "ckpt": str(ckpt_path),
            "is_e40": False,
            "use_cvr": False,
        }

    raise ValueError(f"Unknown model_key: {model_key}")


@torch.inference_mode()
def _encode_clips_array_general(
    enc: Optional[nn.Module],
    ff: np.ndarray,
    fo: np.ndarray,
    el: np.ndarray,
    ep_ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    *,
    mode: str = "raw",
    batch_size: int = 1024,
) -> np.ndarray:
    """Encode `(N, 16, 2, 768)` clips into `Z` `(N, D)` for either learned encoder or Raw CLIP.
    Supports `mode='raw'` (dual-camera) and `mode='no_wrist'` (strictly masked camera-1!)."""
    N = len(ep_ids)
    if enc is None:
        # Raw CLIP baseline: temporal mean of dual-camera concat (1536D) or external-only (768D)
        outs = []
        win = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            ep_b = ep_ids[s:e]
            st_b = starts[s:e]
            lens = el[ep_b]
            offs = fo[ep_b]
            raw = st_b[:, None] + win
            pad = raw >= lens[:, None]
            clamped = np.minimum(raw, np.maximum(lens - 1, 0)[:, None])
            arr = np.array(ff[offs[:, None] + clamped], dtype=np.float32)  # (B, 16, 2, 768)
            valid = (~pad).astype(np.float32)[:, :, None, None]
            cnt = np.maximum(valid.sum(axis=1), 1.0)
            mean_f = (arr * valid).sum(axis=1) / cnt  # (B, 2, 768)
            if mode == "no_wrist":
                outs.append(mean_f[:, 0, :])  # (B, 768)
            else:
                outs.append(mean_f.reshape(e - s, 2 * EMBED_DIM))  # (B, 1536)
        return np.concatenate(outs, axis=0).astype(np.float32)

    if mode == "raw":
        z_f32, _ = encode_clips_from_arrays(enc, ff, fo, el, ep_ids, starts, device, batch_size=batch_size)
        return extract_repr_array(torch.from_numpy(z_f32).half(), "z_op")

    if mode == "no_wrist":
        outs = []
        win = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
        for s in range(0, N, 256):
            e = min(s + 256, N)
            ep_b = ep_ids[s:e]
            st_b = starts[s:e]
            lens = el[ep_b]
            offs = fo[ep_b]
            raw = st_b[:, None] + win
            pad = raw >= lens[:, None]
            clamped = np.minimum(raw, np.maximum(lens - 1, 0)[:, None])
            arr = np.array(ff[offs[:, None] + clamped], dtype=np.float32)
            if pad.any():
                arr[pad] = 0.0
            zb = _encode_single_cam_masked_wrist(enc, arr, pad, device)
            outs.append(zb.cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    raise ValueError(f"Unknown mode: {mode}")


def _eval_within_episode_time_match(
    Z_l_seq: torch.Tensor,
    Z_r_seq: torch.Tensor,
    motion_mag_per_ep: np.ndarray,
    seed: int = 40200,
) -> Dict[str, Any]:
    """Same-episode Correct-Time vs Time-Mismatched benchmark across N episodes x M=6 windows.

    For each episode `i`, computes the `M x M` cross-view cosine matrix:
      `S_i[a, b] = cos(z_L(W_a), z_R(W_b))`
    Because all M windows come from the EXACT SAME episode, room, table, and camera pose,
    a static-background encoder gets ~0.000 margin, ~50.0% 2AFC, and ~16.7% R@1.
    """
    N, M, D = Z_l_seq.shape
    ul = F.normalize(Z_l_seq.float(), dim=-1, eps=1e-6)
    ur = F.normalize(Z_r_seq.float(), dim=-1, eps=1e-6)
    S = torch.einsum("nmd,nkd->nmk", ul, ur)  # (N, M, M)

    eye = torch.eye(M, device=S.device, dtype=torch.bool)
    diag = S[:, eye]  # (N, M)
    off = S[:, ~eye].reshape(N, M, M - 1)  # (N, M, M-1)

    same_ep = diag.mean(dim=1).cpu().numpy()
    mism_ep = off.mean(dim=(1, 2)).cpu().numpy()
    margin_ep = same_ep - mism_ep

    # Symmetric 1-of-M exact temporal matching R@1 (L->R and R->L)
    ar = torch.arange(M, device=S.device)[None, :]
    r1_l2r = (S.argmax(dim=2) == ar).float().mean(dim=1).cpu().numpy() * 100.0
    r1_r2l = (S.argmax(dim=1) == ar).float().mean(dim=1).cpu().numpy() * 100.0
    r1_ep = 0.5 * (r1_l2r + r1_r2l)

    # Symmetric pairwise 2AFC: P(S[a, a] > S[a, b]) for b != a
    off_l2r = S.masked_fill(eye[None, :, :], -1e9)
    # Compare each diag[n, a] against all off-diag entries in row a and col a
    win_l2r = (diag[:, :, None] > S).float()
    win_l2r = win_l2r.masked_fill(eye[None, :, :], 0.0).sum(dim=2) / float(M - 1)
    win_r2l = (diag[:, None, :] > S).float()
    win_r2l = win_r2l.masked_fill(eye[None, :, :], 0.0).sum(dim=1) / float(M - 1)
    acc_2afc_ep = 50.0 * (win_l2r.mean(dim=1) + win_r2l.mean(dim=1)).cpu().numpy()

    # Within-episode AUROC pooled across all N*M positive pairs and N*M*(M-1) negative pairs
    pos_all = diag.reshape(-1).cpu().numpy()
    neg_all = off.reshape(-1).cpu().numpy()
    y = np.concatenate([np.ones(len(pos_all), dtype=np.int64), np.zeros(len(neg_all), dtype=np.int64)])
    s = np.concatenate([pos_all, neg_all])
    auroc_pooled = float(fast_roc_auc(y, s))

    # Motion stratification (above vs below median visual motion magnitude)
    med = float(np.median(motion_mag_per_ep))
    hi = motion_mag_per_ep >= med
    lo = ~hi

    return {
        "n_episodes": int(N),
        "n_windows": int(M),
        "chance_r1_pct": round(100.0 / float(M), 2),
        "same_time_cos": _bootstrap_ci(same_ep, seed=seed),
        "mism_time_cos": _bootstrap_ci(mism_ep, seed=seed + 1),
        "time_margin": _bootstrap_ci(margin_ep, seed=seed + 2),
        "time_match_r1_pct": _bootstrap_ci(r1_ep, seed=seed + 3),
        "time_match_2afc_pct": _bootstrap_ci(acc_2afc_ep, seed=seed + 4),
        "time_match_auroc_pooled": round(auroc_pooled, 4),
        "high_motion_margin": round(float(margin_ep[hi].mean()), 5),
        "low_motion_margin": round(float(margin_ep[lo].mean()), 5),
        "high_motion_r1_pct": round(float(r1_ep[hi].mean()), 2),
        "low_motion_r1_pct": round(float(r1_ep[lo].mean()), 2),
        "high_motion_2afc_pct": round(float(acc_2afc_ep[hi].mean()), 2),
        "low_motion_2afc_pct": round(float(acc_2afc_ep[lo].mean()), 2),
    }


def _eval_cvr_predictor_on_val(
    predictor: CrossViewReusePredictor,
    delta_v_rms: torch.Tensor,
    v_l1: torch.Tensor,
    v_r1: torch.Tensor,
    z_l1: torch.Tensor,
    z_r1: torch.Tensor,
    z_l4: torch.Tensor,
    z_r4: torch.Tensor,
    seed: int = 40300,
) -> Dict[str, Any]:
    """Evaluate Cross-View Reuse Predictor on N held-out DROID val episodes under 4 donor regimes:
      1. `true_donor`:      synchronized opposite camera at same window W_1
      2. `null_donor`:      zeros
      3. `random_donor`:    opposite camera from random different episode (5-seed average)
      4. `timeshuf_donor`:  opposite camera from SAME episode at W_4 (48 frames away!)
    """
    predictor.eval()
    dev = v_l1.device
    N = v_l1.shape[0]
    tau_idx = list(CVR_TAUS)
    rms = delta_v_rms.to(device=dev, dtype=torch.float32).clamp_min(1e-3)[None, :, None]

    c_r1 = v_r1[:, 0, :].float()
    c_l1 = v_l1[:, 0, :].float()
    tgt_r1 = (v_r1[:, tau_idx, :].float() - c_r1[:, None, :]) / rms  # (N, 3, 768)
    tgt_l1 = (v_l1[:, tau_idx, :].float() - c_l1[:, None, :]) / rms
    var_r = (tgt_r1 - tgt_r1.mean(dim=0, keepdim=True)).square().mean(dim=(0, 2)).clamp_min(1e-8)
    var_l = (tgt_l1 - tgt_l1.mean(dim=0, keepdim=True)).square().mean(dim=(0, 2)).clamp_min(1e-8)

    @torch.inference_mode()
    def _score_pair(zd_for_r: torch.Tensor, zd_for_l: torch.Tensor) -> Dict[str, Any]:
        pr = predictor(c_r1, zd_for_r.float())
        pl = predictor(c_l1, zd_for_l.float())
        mse_r_k = (pr - tgt_r1).square().mean(dim=(0, 2))
        mse_l_k = (pl - tgt_l1).square().mean(dim=(0, 2))
        r2_r_k = 1.0 - mse_r_k / var_r
        r2_l_k = 1.0 - mse_l_k / var_l
        cos_r_k = F.cosine_similarity(pr, tgt_r1, dim=-1, eps=1e-6).mean(dim=0)
        cos_l_k = F.cosine_similarity(pl, tgt_l1, dim=-1, eps=1e-6).mean(dim=0)

        mse_k = 0.5 * (mse_r_k + mse_l_k)
        r2_k = 0.5 * (r2_r_k + r2_l_k)
        cos_k = 0.5 * (cos_r_k + cos_l_k)
        per_sample_mse = 0.5 * (
            (pr - tgt_r1).square().mean(dim=(1, 2)) + (pl - tgt_l1).square().mean(dim=(1, 2))
        ).cpu().numpy()
        return {
            "mse_mean": round(float(mse_k.mean().item()), 5),
            "r2_mean": round(float(r2_k.mean().item()), 4),
            "cos_mean": round(float(cos_k.mean().item()), 4),
            "per_tau": {
                f"tau_{t}": {
                    "mse": round(float(mse_k[i].item()), 5),
                    "r2": round(float(r2_k[i].item()), 4),
                    "cos": round(float(cos_k[i].item()), 4),
                }
                for i, t in enumerate(tau_idx)
            },
            "_per_sample_mse": per_sample_mse,
        }

    res_true = _score_pair(z_l1, z_r1)
    res_null = _score_pair(torch.zeros_like(z_l1), torch.zeros_like(z_r1))
    res_tshuf = _score_pair(z_l4, z_r4)

    # 5-seed random other-episode donor average
    rng = np.random.default_rng(seed)
    rand_runs = []
    for _ in range(5):
        perm = torch.from_numpy(rng.permutation(N)).to(device=dev)
        # Ensure zero fixed points
        fixed = perm == torch.arange(N, device=dev)
        if fixed.any():
            perm = torch.roll(perm, shifts=1)
        rand_runs.append(_score_pair(z_l1[perm], z_r1[perm]))

    res_rand = {
        "mse_mean": round(float(np.mean([r["mse_mean"] for r in rand_runs])), 5),
        "r2_mean": round(float(np.mean([r["r2_mean"] for r in rand_runs])), 4),
        "cos_mean": round(float(np.mean([r["cos_mean"] for r in rand_runs])), 4),
        "per_tau": {
            f"tau_{t}": {
                "mse": round(float(np.mean([r["per_tau"][f"tau_{t}"]["mse"] for r in rand_runs])), 5),
                "r2": round(float(np.mean([r["per_tau"][f"tau_{t}"]["r2"] for r in rand_runs])), 4),
                "cos": round(float(np.mean([r["per_tau"][f"tau_{t}"]["cos"] for r in rand_runs])), 4),
            }
            for t in tau_idx
        },
    }

    mse_true_s = res_true.pop("_per_sample_mse")
    mse_null_s = res_null.pop("_per_sample_mse")
    mse_tshuf_s = res_tshuf.pop("_per_sample_mse")
    mse_rand_s = np.mean([r.pop("_per_sample_mse") for r in rand_runs], axis=0)

    return {
        "true_donor": res_true,
        "null_donor": res_null,
        "random_donor": res_rand,
        "timeshuf_same_ep_donor": res_tshuf,
        "gains": {
            "r2_gain_vs_null": round(res_true["r2_mean"] - res_null["r2_mean"], 4),
            "r2_gain_vs_random": round(res_true["r2_mean"] - res_rand["r2_mean"], 4),
            "r2_gain_vs_timeshuf": round(res_true["r2_mean"] - res_tshuf["r2_mean"], 4),
            "cos_gain_vs_null": round(res_true["cos_mean"] - res_null["cos_mean"], 4),
            "cos_gain_vs_random": round(res_true["cos_mean"] - res_rand["cos_mean"], 4),
            "cos_gain_vs_timeshuf": round(res_true["cos_mean"] - res_tshuf["cos_mean"], 4),
            "mse_reduction_vs_null": _bootstrap_ci(mse_null_s - mse_true_s, seed=seed + 10),
            "mse_reduction_vs_random": _bootstrap_ci(mse_rand_s - mse_true_s, seed=seed + 11),
            "mse_reduction_vs_timeshuf": _bootstrap_ci(mse_tshuf_s - mse_true_s, seed=seed + 12),
            "win_rate_vs_null_pct": round(100.0 * float((mse_true_s < mse_null_s).mean()), 2),
            "win_rate_vs_random_pct": round(100.0 * float((mse_true_s < mse_rand_s).mean()), 2),
            "win_rate_vs_timeshuf_pct": round(100.0 * float((mse_true_s < mse_tshuf_s).mean()), 2),
        },
    }


def _train_frozen_cvr_probe(
    enc: Optional[nn.Module],
    device: torch.device,
    n_train_eps: int = 6144,
    steps: int = 800,
    batch_size: int = 256,
    seed: int = 40900,
) -> Tuple[CrossViewReusePredictor, torch.Tensor]:
    """Train a standardized, well-regularized CrossViewReusePredictor on FROZEN encoder
    outputs (or frozen Raw CLIP ext features) from DROID train episodes so EVERY model
    can be compared fairly on Cross-View Reuse predictive utility without overfitting."""
    seed_everything(seed)
    splits = json.loads((E37_MANIFEST_DIR / "selected_splits.json").read_text())
    d_tr = splits["droid_train_eps"]
    tr_mm = _open_feat_memmap(E37_DROID_CACHE_DIR / "train_feats.raw")
    tr_off = np.load(E37_DROID_CACHE_DIR / "train_offsets.npy", allow_pickle=False).astype(np.int64)
    tr_len = np.load(E37_DROID_CACHE_DIR / "train_lengths.npy", allow_pickle=False).astype(np.int64)

    rng = np.random.default_rng(seed)
    k = min(int(n_train_eps), len(d_tr))
    chosen = rng.choice(len(d_tr), size=k, replace=False)
    loc_ep = np.array([int(d_tr[i]["local_ep_idx"]) for i in chosen], dtype=np.int64)
    lens = tr_len[loc_ep]
    starts = np.array([int(rng.integers(0, max(1, int(L) - LOCAL_WINDOW_LEN))) for L in lens], dtype=np.int64)
    cam_lr = np.tile(np.array([[0, 1]], dtype=np.int64), (k, 1))
    lr, pad = _gather_windows_from_mm(tr_mm, tr_off, tr_len, loc_ep, starts, cam_sel=cam_lr)
    vl = np.ascontiguousarray(lr[:, :, 0, :].astype(np.float32))  # (K, 16, 768)
    vr = np.ascontiguousarray(lr[:, :, 1, :].astype(np.float32))

    # Calibrate per-horizon RMS identically
    tau_idx = list(CVR_TAUS)
    rms_np = []
    for t in tau_idx:
        dv = np.concatenate([vl[:, t, :] - vl[:, 0, :], vr[:, t, :] - vr[:, 0, :]], axis=0)
        rms_np.append(max(float(np.sqrt(np.mean(dv.astype(np.float64) ** 2))), 1e-3))
    rms_t = torch.tensor(rms_np, dtype=torch.float32, device=device)

    # Encode frozen Z_L, Z_R
    with torch.inference_mode():
        if enc is None:
            z_l = torch.from_numpy(vl.mean(axis=1)).to(device=device, dtype=torch.float32)
            z_r = torch.from_numpy(vr.mean(axis=1)).to(device=device, dtype=torch.float32)
            donor_dim = EMBED_DIM
        else:
            zl_arr = np.stack([vl, np.zeros_like(vl)], axis=2)
            zr_arr = np.stack([vr, np.zeros_like(vr)], axis=2)
            z_l = _encode_single_cam_masked_wrist(enc, zl_arr, pad, device).float()
            z_r = _encode_single_cam_masked_wrist(enc, zr_arr, pad, device).float()
            donor_dim = Z_OP_DIM

    c_l = torch.from_numpy(vl[:, 0, :]).to(device=device, dtype=torch.float32)
    c_r = torch.from_numpy(vr[:, 0, :]).to(device=device, dtype=torch.float32)
    tgt_l = (torch.from_numpy(vl[:, tau_idx, :]).to(device=device, dtype=torch.float32) - c_l[:, None, :]) / rms_t[None, :, None]
    tgt_r = (torch.from_numpy(vr[:, tau_idx, :]).to(device=device, dtype=torch.float32) - c_r[:, None, :]) / rms_t[None, :, None]

    # Stack both L->R and R->L directions (2*K pairs)
    C_all = torch.cat([c_r, c_l], dim=0)
    Z_all = torch.cat([z_l, z_r], dim=0)
    T_all = torch.cat([tgt_r, tgt_l], dim=0)
    M_tot = C_all.shape[0]

    probe = CrossViewReusePredictor(
        ctx_dim=EMBED_DIM, donor_dim=donor_dim, out_dim=EMBED_DIM, num_taus=len(tau_idx), hidden_dim=256, dropout=0.25
    ).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=5e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 1)

    probe.train()
    for _ in range(steps):
        idx = torch.randint(0, M_tot, (batch_size,), generator=gen, device=device)
        cb, zb, tb = C_all[idx], Z_all[idx], T_all[idx]
        opt.zero_grad(set_to_none=True)
        pred = probe(cb, zb)
        l_main = (pred - tb).square().mean() + 0.25 * (1.0 - F.cosine_similarity(pred, tb, dim=-1, eps=1e-6)).mean()
        pred_null = probe(cb, torch.zeros_like(zb))
        l_null = (pred_null - tb).square().mean() + 0.25 * (1.0 - F.cosine_similarity(pred_null, tb, dim=-1, eps=1e-6)).mean()
        loss = l_main + 0.25 * l_null
        loss.backward()
        opt.step()
        sched.step()

    probe.eval()
    return probe, rms_t


def run_droid_and_cvr_eval(
    model_key: str,
    fm: Optional[nn.Module],
    enc: Optional[nn.Module],
    device: torch.device,
    n_eps: int = 1000,
    run_frozen_probe: bool = True,
) -> Dict[str, Any]:
    """Benchmark 1 (DROID zero-wrist L↔R retrieval, Δz, within-ep time-match) + Benchmark 2 (CVR donor gain)."""
    splits = json.loads((E37_MANIFEST_DIR / "selected_splits.json").read_text())
    d_va = splits["droid_val_eps"]
    va_mm = _open_feat_memmap(E37_DROID_CACHE_DIR / "val_feats.raw")
    va_off = np.load(E37_DROID_CACHE_DIR / "val_offsets.npy", allow_pickle=False).astype(np.int64)
    va_len = np.load(E37_DROID_CACHE_DIR / "val_lengths.npy", allow_pickle=False).astype(np.int64)

    # Exact E39 Experiment A episode & window sampling (seed=39100, M=6 windows W_0..W_5, length >= 96)
    elig = [i for i, e in enumerate(d_va) if int(va_len[int(e["local_ep_idx"])]) >= 6 * LOCAL_WINDOW_LEN]
    rng = np.random.default_rng(EXP_A_SEED)
    k = min(int(n_eps), len(elig))
    chosen_idx = np.sort(rng.choice(elig, size=k, replace=False))
    loc_ep = np.array([int(d_va[i]["local_ep_idx"]) for i in chosen_idx], dtype=np.int64)
    lens = va_len[loc_ep]

    M = 6
    base_t = np.array(
        [int(rng.integers(0, max(1, int(L) - M * LOCAL_WINDOW_LEN + 1))) for L in lens],
        dtype=np.int64,
    )
    cam_l = np.tile(np.array([[0, 2]], dtype=np.int64), (k, 1))
    cam_r = np.tile(np.array([[1, 2]], dtype=np.int64), (k, 1))

    cl_list, pl_list, cr_list, pr_list = [], [], [], []
    for m in range(M):
        st = base_t + m * LOCAL_WINDOW_LEN
        cl_m, pl_m = _gather_windows_from_mm(va_mm, va_off, va_len, loc_ep, st, cam_sel=cam_l)
        cr_m, pr_m = _gather_windows_from_mm(va_mm, va_off, va_len, loc_ep, st, cam_sel=cam_r)
        cl_list.append(cl_m)
        pl_list.append(pl_m)
        cr_list.append(cr_m)
        pr_list.append(pr_m)

    # Visual motion magnitude for stratification (W1->W2 and overall across 6 windows)
    clip_l_seq = torch.stack(
        [torch.from_numpy(cl_list[m][:, :, 0, :].astype(np.float32).mean(axis=1)).to(device) for m in range(M)],
        dim=1,
    )
    clip_r_seq = torch.stack(
        [torch.from_numpy(cr_list[m][:, :, 0, :].astype(np.float32).mean(axis=1)).to(device) for m in range(M)],
        dim=1,
    )
    motion_mag_12 = (
        0.5
        * (
            (clip_l_seq[:, 2] - clip_l_seq[:, 1]).norm(dim=-1) / clip_l_seq[:, 1].norm(dim=-1).clamp_min(1e-6)
            + (clip_r_seq[:, 2] - clip_r_seq[:, 1]).norm(dim=-1) / clip_r_seq[:, 1].norm(dim=-1).clamp_min(1e-6)
        )
    ).cpu().numpy()
    motion_mag_13 = (
        0.5
        * (
            (clip_l_seq[:, 3] - clip_l_seq[:, 1]).norm(dim=-1) / clip_l_seq[:, 1].norm(dim=-1).clamp_min(1e-6)
            + (clip_r_seq[:, 3] - clip_r_seq[:, 1]).norm(dim=-1) / clip_r_seq[:, 1].norm(dim=-1).clamp_min(1e-6)
        )
    ).cpu().numpy()
    motion_mag_ep = (
        0.5
        * (
            (clip_l_seq[:, 1:] - clip_l_seq[:, :-1]).norm(dim=-1).mean(dim=1)
            / clip_l_seq.norm(dim=-1).mean(dim=1).clamp_min(1e-6)
            + (clip_r_seq[:, 1:] - clip_r_seq[:, :-1]).norm(dim=-1).mean(dim=1)
            / clip_r_seq.norm(dim=-1).mean(dim=1).clamp_min(1e-6)
        )
    ).cpu().numpy()

    out_droid: Dict[str, Any] = {"n_episodes": k, "modes": {}}

    if enc is None:
        # Raw CLIP ext-only
        Z_l_seq = clip_l_seq
        Z_r_seq = clip_r_seq
        d12, _ = _eval_delta_alignment(Z_l_seq[:, 1], Z_l_seq[:, 2], Z_r_seq[:, 1], Z_r_seq[:, 2], motion_mag_12, seed=39190)
        d13, _ = _eval_delta_alignment(Z_l_seq[:, 1], Z_l_seq[:, 3], Z_r_seq[:, 1], Z_r_seq[:, 3], motion_mag_13, seed=39195)
        gm = _compute_geom_metrics(torch.cat([Z_l_seq[:, 1], Z_r_seq[:, 1]], dim=0).cpu().numpy(), device, seed=42)
        out_droid["modes"]["masked_wrist"] = {
            "lr_retrieval_1000": _lr_retrieval_stats(Z_l_seq[:, 1], Z_r_seq[:, 1]),
            "within_ep_time_match": _eval_within_episode_time_match(Z_l_seq, Z_r_seq, motion_mag_ep),
            "delta_gap16": d12,
            "delta_gap32": d13,
            "within_ep_analogy": _eval_within_episode_cross_view_analogy(Z_l_seq, Z_r_seq),
            "geom": {k_: round(float(v_), 4) for k_, v_ in gm.items()},
        }
        Z_l_primary, Z_r_primary = Z_l_seq, Z_r_seq
    else:
        Z_l_primary, Z_r_primary = None, None
        for mode in ("masked_wrist", "dup_ext", "zero_wrist"):
            if mode == "masked_wrist":
                zl_m = [_e39_encode_clips(enc, cl_list[m], pl_list[m], mode, device) for m in range(M)]
                zr_m = [_e39_encode_clips(enc, cr_list[m], pr_list[m], mode, device) for m in range(M)]
                Z_l_seq = torch.stack(zl_m, dim=1)
                Z_r_seq = torch.stack(zr_m, dim=1)
                Z_l_primary, Z_r_primary = Z_l_seq, Z_r_seq
                d12, _ = _eval_delta_alignment(Z_l_seq[:, 1], Z_l_seq[:, 2], Z_r_seq[:, 1], Z_r_seq[:, 2], motion_mag_12, seed=39190)
                d13, _ = _eval_delta_alignment(Z_l_seq[:, 1], Z_l_seq[:, 3], Z_r_seq[:, 1], Z_r_seq[:, 3], motion_mag_13, seed=39195)
                gm = _compute_geom_metrics(torch.cat([Z_l_seq[:, 1], Z_r_seq[:, 1]], dim=0).cpu().numpy(), device, seed=42)
                out_droid["modes"][mode] = {
                    "lr_retrieval_1000": _lr_retrieval_stats(Z_l_seq[:, 1], Z_r_seq[:, 1]),
                    "within_ep_time_match": _eval_within_episode_time_match(Z_l_seq, Z_r_seq, motion_mag_ep),
                    "delta_gap16": d12,
                    "delta_gap32": d13,
                    "within_ep_analogy": _eval_within_episode_cross_view_analogy(Z_l_seq, Z_r_seq),
                    "geom": {k_: round(float(v_), 4) for k_, v_ in gm.items()},
                }
            else:
                # Lightweight robustness controls (W1, W2, W4)
                zl1 = _e39_encode_clips(enc, cl_list[1], pl_list[1], mode, device)
                zl2 = _e39_encode_clips(enc, cl_list[2], pl_list[2], mode, device)
                zr1 = _e39_encode_clips(enc, cr_list[1], pr_list[1], mode, device)
                zr2 = _e39_encode_clips(enc, cr_list[2], pr_list[2], mode, device)
                d12, _ = _eval_delta_alignment(zl1, zl2, zr1, zr2, motion_mag_12, seed=39190)
                out_droid["modes"][mode] = {
                    "lr_retrieval_1000": _lr_retrieval_stats(zl1, zr1),
                    "delta_gap16": d12,
                }

    # ---- Benchmark 2: Cross-View Reuse Donor Ablation (W_1 target, W_4 same-ep time-shuffled donor) ----
    v_l1_t = torch.from_numpy(np.ascontiguousarray(cl_list[1][:, :, 0, :].astype(np.float32))).to(device)
    v_r1_t = torch.from_numpy(np.ascontiguousarray(cr_list[1][:, :, 0, :].astype(np.float32))).to(device)
    out_cvr: Dict[str, Any] = {}

    if isinstance(fm, E40CrossViewModel) and fm.use_cvr:
        out_cvr["native_predictor"] = _eval_cvr_predictor_on_val(
            fm.cvr_predictor,
            fm.cvr_delta_v_rms,
            v_l1_t, v_r1_t,
            Z_l_primary[:, 1], Z_r_primary[:, 1],
            Z_l_primary[:, 4], Z_r_primary[:, 4],
        )

    if run_frozen_probe:
        probe, rms_t = _train_frozen_cvr_probe(enc, device, n_train_eps=6144, steps=800, batch_size=256, seed=40900)
        out_cvr["frozen_probe"] = _eval_cvr_predictor_on_val(
            probe,
            rms_t,
            v_l1_t, v_r1_t,
            Z_l_primary[:, 1], Z_r_primary[:, 1],
            Z_l_primary[:, 4], Z_r_primary[:, 4],
        )

    return {"droid_cross_view": out_droid, "cvr_donor_eval": out_cvr}


def _eval_probes_single(
    Z: np.ndarray,
    tr_mask: np.ndarray,
    act_gt: np.ndarray,
    obj_gt: np.ndarray,
    stage_gt: np.ndarray,
    num_stages: int,
    device: torch.device,
) -> Dict[str, float]:
    te_mask = ~tr_mask
    p_act, _ = _ridge_fit_predict(Z[tr_mask], act_gt[tr_mask], Z[te_mask], device=device)
    p_obj, _ = _ridge_fit_predict(Z[tr_mask], obj_gt[tr_mask], Z[te_mask], device=device)
    st_pred = fit_gpu_linear_classifier(
        Z[tr_mask], stage_gt[tr_mask], Z[te_mask], num_stages, device, steps=400, lr=0.05, wd=1e-3, seed=42
    )
    return {
        "act_r2": round(_r2(p_act, act_gt[te_mask]), 4),
        "obj_r2": round(_r2(p_obj, obj_gt[te_mask]), 4),
        "stage_f1_pct": round(100.0 * compute_macro_f1(stage_gt[te_mask], st_pred, num_stages), 2),
    }


def _eval_geom_ret_pack(
    Z: np.ndarray,
    kin: Dict[str, Any],
    pairs: Dict[str, Any],
    device: torch.device,
    ctrl_pairs: Any = None,
) -> Dict[str, Any]:
    spec = compute_spectral_and_collapse_stats(Z, device)
    geom, _ = compute_geometry_and_controls(Z, kin, pairs, device)
    ret, _ = evaluate_retrieval_and_multiscale(Z, kin, pairs, device, save_top10=False)
    out: Dict[str, Any] = {
        "erank": round(float(spec["effective_rank"]), 2),
        "aniso": round(float(geom["alignment_uniformity"]["anisotropy_mean_cos_raw"]), 4),
        "unif_raw": round(float(geom["alignment_uniformity"]["uniformity_t2_raw"]), 4),
        "xsc_mAP": round(float(ret["retrieval"]["cross_scene"]["mAP_pct"]), 2),
        "xobj_mAP": round(float(ret["retrieval"]["cross_object"]["mAP_pct"]), 2),
        "hn_auroc": round(float(geom["ratios_and_aurocs"]["auroc_xscene_vs_samescene_raw"]), 4),
        "auroc_2x2": round(float(geom["ratios_and_aurocs"]["auroc_beh_over_vis_2x2_raw"]), 4),
        "rho_beh_given_vis": round(float(geom["correlations"]["partial_spearman_dbeh_given_vis"]), 4),
        "rho_vis_given_beh": round(float(geom["correlations"]["partial_spearman_vis_given_dbeh"]), 4),
    }
    if ctrl_pairs is not None:
        a1 = run_libero_unseen_audit(Z, kin, pairs, ctrl_pairs)["model_aurocs"]
        out["lu_sameSc_beh"] = round(float(a1["scene_controlled_same_scene_same_vs_diff_beh"]["auroc"]), 4)
        out["lu_xSc_beh"] = round(float(a1["scene_controlled_xscene_same_vs_diff_beh"]["auroc"]), 4)
    return out


def _compute_cross_group_map(
    Z: np.ndarray,
    ep_ids: np.ndarray,
    group_ids: np.ndarray,
    stage_ids: np.ndarray,
    device: torch.device,
    max_queries: int = 1024,
) -> Dict[str, float]:
    """Compute Cross-Scene / Cross-Task Stage-Match mAP and R@1 on Combo / RLBench."""
    N = len(Z)
    zt = F.normalize(torch.from_numpy(Z).to(device=device, dtype=torch.float32), dim=-1, eps=1e-6)
    rng = np.random.default_rng(4042)
    q_idx = rng.choice(N, size=min(max_queries, N), replace=False) if N > max_queries else np.arange(N)
    sim = (zt[q_idx] @ zt.T).cpu().numpy()  # (Q, N)
    aps, r1s = [], []
    for qi, idx in enumerate(q_idx):
        valid = (ep_ids != ep_ids[idx]) & (group_ids != group_ids[idx])
        if not np.any(valid):
            continue
        rel = (stage_ids[valid] == stage_ids[idx])
        if not np.any(rel):
            continue
        sc = sim[qi, valid]
        order = np.argsort(-sc)
        rel_ord = rel[order].astype(np.float64)
        r1s.append(float(rel_ord[0]))
        # Average Precision
        pos_ranks = np.flatnonzero(rel_ord > 0.5)
        prec = np.arange(1, len(pos_ranks) + 1, dtype=np.float64) / (pos_ranks + 1.0)
        aps.append(float(prec.mean()))
    return {
        "xgroup_stage_mAP": round(100.0 * float(np.mean(aps)), 2) if aps else float("nan"),
        "xgroup_stage_r1": round(100.0 * float(np.mean(r1s)), 2) if r1s else float("nan"),
    }


def _pooled_3ds_geom(
    Z_ch: np.ndarray, Z_co: np.ndarray, Z_rl: np.ndarray, device: torch.device
) -> Dict[str, float]:
    rng = np.random.default_rng(42)
    parts, ds_ids = [], []
    for di, Z in enumerate((Z_ch, Z_co, Z_rl)):
        k = min(500, len(Z))
        idx = rng.choice(len(Z), size=k, replace=False)
        parts.append(Z[idx])
        ds_ids.append(np.full(k, di, dtype=np.int64))
    Zp = np.concatenate(parts, axis=0)
    dp = np.concatenate(ds_ids, axis=0)
    gm = _compute_geom_metrics(Zp, device, seed=42)
    zt = F.normalize(torch.from_numpy(Zp).to(device).float(), dim=-1, eps=1e-6)
    sim = (zt @ zt.T).fill_diagonal_(-1e9)
    nn1 = sim.argmax(dim=-1).cpu().numpy()
    xds_knn1 = round(100.0 * float(np.mean(dp[nn1] != dp)), 2)
    return {
        "pooled_erank": round(float(gm["effective_rank"]), 2),
        "pooled_aniso": round(float(gm["anisotropy_raw"]), 4),
        "pooled_unif_raw": round(float(gm["uniformity_raw"]), 4),
        "pooled_xds_knn1_pct": xds_knn1,
    }


def run_libero_rlbench_eval(enc: Optional[nn.Module], device: torch.device) -> Dict[str, Any]:
    """Benchmark 3: LIBERO Chain, Zero-Shot libero_unseen, Combination Unseen-10, RLBench-18
    for BOTH dual-camera `raw` AND strict zero-wrist `no_wrist`!"""
    out: Dict[str, Any] = {}

    # 1. LIBERO Goal Chain val_v100
    ctx_ch = load_shared_segment_context()
    v100_ff = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    v100_fo = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    v100_kin = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
    v100_pairs = torch.load(E32_PAIRS_DIR / "val_v100_pairs.pt", map_location="cpu", weights_only=False)
    ch_ep = ctx_ch["seg_ep_ids"][ctx_ch["val_global_seg_idx"]].astype(np.int64)
    ch_st = ctx_ch["anchor_steps"][ctx_ch["val_global_seg_idx"]].astype(np.int64)
    ch_el = ctx_ch["ep_lengths"]

    # 2. Zero-Shot libero_unseen
    lu_dir = GEN_CACHE_DIR / "libero_unseen"
    lu_ff = np.load(lu_dir / "frame_features.npy", mmap_mode="r")
    lu_fo = np.load(lu_dir / "frame_offsets.npy", allow_pickle=False)
    lu_el = np.load(lu_dir / "ep_lengths.npy", allow_pickle=False)
    lu_kin = torch.load(E32_CACHE_DIR / "libero_unseen_kinematics.pt", map_location="cpu", weights_only=False)
    lu_pairs = torch.load(E32_PAIRS_DIR / "libero_unseen_pairs.pt", map_location="cpu", weights_only=False)
    ctrl_pairs = build_libero_unseen_scene_controlled_pairs(lu_kin, lu_pairs, seed=37321)
    lu_ep = np.asarray(lu_kin["ep_ids"], dtype=np.int64)
    lu_st = np.asarray(lu_kin["seg_starts"], dtype=np.int64)

    # 3. Combination Unseen-10 test
    co_kin = _extract_combo_test_3d_kinematics()
    co_ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    co_fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    co_el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    co_ep = np.asarray(co_kin["ep_arr"], dtype=np.int64)
    co_st = np.asarray(co_kin["fr_arr"], dtype=np.int64)
    co_tr = (co_ep % 2) == 0
    co_group = np.asarray(co_kin.get("task_arr", co_ep // 50), dtype=np.int64)

    # 4. RLBench-18 val+test
    rl_kin = _build_rlbench_eval_kinematics()
    rl_ff = np.load(E30_RLBENCH_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    rl_fo = np.load(E30_RLBENCH_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    rl_el = np.load(E30_RLBENCH_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    rl_ep = np.asarray(rl_kin["ep_arr"], dtype=np.int64)
    rl_st = np.asarray(rl_kin["fr_arr"], dtype=np.int64)
    rl_tr = (rl_ep % 2) == 0
    rl_group = np.asarray(rl_kin.get("task_arr", rl_ep // 20), dtype=np.int64)

    for mode in ("raw", "no_wrist"):
        Z_ch = _encode_clips_array_general(enc, v100_ff, v100_fo, ch_el, ch_ep, ch_st, device, mode=mode)
        Z_lu = _encode_clips_array_general(enc, lu_ff, lu_fo, lu_el, lu_ep, lu_st, device, mode=mode)
        Z_co = _encode_clips_array_general(enc, co_ff, co_fo, co_el, co_ep, co_st, device, mode=mode)
        Z_rl = _encode_clips_array_general(enc, rl_ff, rl_fo, rl_el, rl_ep, rl_st, device, mode=mode)

        ch_g = _eval_geom_ret_pack(Z_ch, v100_kin, v100_pairs, device)
        ch_p = _eval_probes_single(
            Z_ch, v100_kin["probe_is_train"],
            v100_kin["a10"].reshape(len(Z_ch), -1).astype(np.float32),
            v100_kin["obj_motion_12d"].astype(np.float32),
            v100_kin["manip_stage"], 8, device,
        )

        lu_g = _eval_geom_ret_pack(Z_lu, lu_kin, lu_pairs, device, ctrl_pairs=ctrl_pairs)
        lu_p = _eval_probes_single(
            Z_lu, lu_kin["probe_is_train"],
            lu_kin["a10"].reshape(len(Z_lu), -1).astype(np.float32),
            lu_kin["obj_motion_12d"].astype(np.float32),
            lu_kin["manip_stage"], 8, device,
        )

        co_g = {k: round(float(v), 4) for k, v in _compute_geom_metrics(Z_co, device, seed=42).items()}
        co_g.update(_compute_cross_group_map(Z_co, co_ep, co_group, co_kin["manip_stage"].astype(np.int64), device))
        co_p = _eval_probes_single(
            Z_co, co_tr,
            co_kin["a7_seq"].reshape(len(Z_co), -1).astype(np.float32),
            co_kin["obj_motion_12d"].astype(np.float32),
            co_kin["manip_stage"].astype(np.int64), 6, device,
        )

        rl_g = {k: round(float(v), 4) for k, v in _compute_geom_metrics(Z_rl, device, seed=42).items()}
        rl_g.update(_compute_cross_group_map(Z_rl, rl_ep, rl_group, rl_kin["manip_stage"].astype(np.int64), device))
        rl_p = _eval_probes_single(
            Z_rl, rl_tr,
            rl_kin["a7_seq"].reshape(len(Z_rl), -1).astype(np.float32),
            rl_kin["obj_motion_3d"].astype(np.float32),
            rl_kin["manip_stage"].astype(np.int64), 6, device,
        )

        out[mode] = {
            "chain_val_v100": {"geom_ret": ch_g, "probes": ch_p},
            "libero_unseen": {"geom_ret": lu_g, "probes": lu_p},
            "combination_test": {"geom_ret": co_g, "probes": co_p},
            "rlbench_eval": {"geom_ret": rl_g, "probes": rl_p},
            "pooled_3ds": _pooled_3ds_geom(Z_ch, Z_co, Z_rl, device),
        }
    return out


@torch.inference_mode()
def run_e39_analogy_eval(enc: Optional[nn.Module], device: torch.device) -> Dict[str, Any]:
    """Benchmark 4: Exact E39 Cross-Scene Behavior Analogy Benchmark on cached e39_eval_bank.npz."""
    bank = dict(np.load(EVAL_BANK_NPZ, allow_pickle=False))
    clips = np.load(EVAL_CLIPS_NPZ, allow_pickle=False)["clips"]  # (N, 16, 2, 768)
    N = len(clips)
    pad_zero = np.zeros((N, LOCAL_WINDOW_LEN), dtype=bool)

    if enc is None:
        Z_raw = torch.from_numpy(bank["v_both_mean"]).to(device=device, dtype=torch.float32)
        Z_nowri = torch.from_numpy(clips[:, :, 0, :].astype(np.float32).mean(axis=1)).to(device=device, dtype=torch.float32)
    else:
        zr_l = []
        for s in range(0, N, 256):
            e = min(s + 256, N)
            cc = torch.from_numpy(clips[s:e]).to(device=device, dtype=torch.float32)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b = enc(cc, clip_pad_mask=None)
            zr_l.append(b[:, :, :OP_DIM].float().reshape(e - s, Z_OP_DIM))
        Z_raw = torch.cat(zr_l, dim=0)
        Z_nowri = _encode_single_cam_masked_wrist(enc, clips, pad_zero, device)

    out: Dict[str, Any] = {"datasets": {}, "cross_dataset_transfer": {}}
    for ds_idx, ds_name in enumerate(E39_DATASET_NAMES):
        pack_c = build_consec_quadruples_for_ds(bank, ds_idx, max_queries=800)
        pools_c = build_candidate_pools(bank, ds_idx, pack_c["records"], seed=EXP_B_SEED + 900)
        pack_n = build_nonadj_cross_stage_quadruples_for_ds(bank, ds_idx, max_queries=800)
        pools_n = build_candidate_pools(bank, ds_idx, pack_n["records"], seed=EXP_B_SEED + 1900)

        ds_out: Dict[str, Any] = {"consec_16f": {}, "cross_stage_nonadj": {}}
        for rname, Zt in (("raw", Z_raw), ("no_wrist", Z_nowri)):
            rc = _score_queries_on_pools(Zt, None, bank, pack_c, pools_c, eval_symmetric_past=True)
            rc.pop("_per_query_same_ep", None)
            rn = _score_queries_on_pools(Zt, None, bank, pack_n, pools_n, eval_symmetric_past=False)
            rn.pop("_per_query_same_ep", None)
            ds_out["consec_16f"][rname] = rc
            ds_out["cross_stage_nonadj"][rname] = rn
        out["datasets"][ds_name] = ds_out

    for rname, Zt in (("raw", Z_raw), ("no_wrist", Z_nowri)):
        out["cross_dataset_transfer"][rname] = {
            "chain_to_combo": _eval_cross_dataset_transfer(Zt, bank, 0, 1),
            "combo_to_chain": _eval_cross_dataset_transfer(Zt, bank, 1, 0),
            "chain_to_rlbench": _eval_cross_dataset_transfer(Zt, bank, 0, 2),
        }
    return out


def evaluate_model(
    model_key: str,
    step_tag: str,
    ckpt_path: Optional[Path],
    out_dir: Path,
    device: torch.device,
    *,
    n_droid_eps: int = 1000,
    run_frozen_probe: bool = True,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    ensure_dirs()
    out_dir.mkdir(parents=True, exist_ok=True)
    fm, enc, meta = load_any_model(model_key, ckpt_path, device)

    dr_cvr = run_droid_and_cvr_eval(
        model_key, fm, enc, device, n_eps=n_droid_eps, run_frozen_probe=run_frozen_probe
    )
    lr_repr = run_libero_rlbench_eval(enc, device)
    e39_an = run_e39_analogy_eval(enc, device)

    res = {
        **meta,
        "step_tag": step_tag,
        "droid_cross_view": dr_cvr["droid_cross_view"],
        "cvr_donor_eval": dr_cvr["cvr_donor_eval"],
        "libero_rlbench": lr_repr,
        "e39_analogy": e39_an,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    out_p = out_dir / f"eval_{model_key}_{step_tag}.json"
    atomic_write_json(res, out_p)

    # Compact summary log
    dm = dr_cvr["droid_cross_view"]["modes"]["masked_wrist"]
    tm = dm["within_ep_time_match"]
    d16 = dm["delta_gap16"]
    ch_r = lr_repr["raw"]["chain_val_v100"]
    ch_nw = lr_repr["no_wrist"]["chain_val_v100"]
    lu_r = lr_repr["raw"]["libero_unseen"]["geom_ret"]
    p3 = lr_repr["raw"]["pooled_3ds"]
    cvr_p = dr_cvr["cvr_donor_eval"].get("frozen_probe", {})
    cvr_n = dr_cvr["cvr_donor_eval"].get("native_predictor", {})
    print(
        f"[E40Eval:{model_key}@{step_tag}] ({res['elapsed_sec']}s)\n"
        f"  DROID Zero-Wrist (N={n_droid_eps}): L↔R R@1={dm['lr_retrieval_1000']['lr_retrieval_r1_pct']:.1f}% "
        f"(R@5={dm['lr_retrieval_1000']['lr_retrieval_r5_pct']:.1f}%, m={dm['lr_retrieval_1000']['lr_cos_margin']:+.3f}) | "
        f"SameEp TimeMatch R@1={tm['time_match_r1_pct']['mean']:.1f}% 2AFC={tm['time_match_2afc_pct']['mean']:.1f}% "
        f"margin={tm['time_margin']['mean']:+.4f} | Δcos16={d16['delta_cos_same']['mean']:+.4f} Δ-R@1={d16['delta_ret_r1_pct']['mean']:.2f}% | "
        f"DR eRank/Aniso={dm['geom']['effective_rank']:.1f}/{dm['geom']['anisotropy_raw']:.4f}\n"
        f"  CVR Probe R² True/Null/Rand/TShuf="
        f"{cvr_p.get('true_donor',{}).get('r2_mean', float('nan')):+.4f}/"
        f"{cvr_p.get('null_donor',{}).get('r2_mean', float('nan')):+.4f}/"
        f"{cvr_p.get('random_donor',{}).get('r2_mean', float('nan')):+.4f}/"
        f"{cvr_p.get('timeshuf_same_ep_donor',{}).get('r2_mean', float('nan')):+.4f}"
        + (
            f" | Native R² True/Null/TShuf={cvr_n['true_donor']['r2_mean']:+.4f}/"
            f"{cvr_n['null_donor']['r2_mean']:+.4f}/{cvr_n['timeshuf_same_ep_donor']['r2_mean']:+.4f}"
            if cvr_n
            else ""
        )
        + f"\n  LIBERO/RLB Raw: Chain xSc/xObj={ch_r['geom_ret']['xsc_mAP']:.2f}/{ch_r['geom_ret']['xobj_mAP']:.2f}% "
        f"HN={ch_r['geom_ret']['hn_auroc']:.4f} Act/Obj/Stg={ch_r['probes']['act_r2']:.4f}/{ch_r['probes']['obj_r2']:.4f}/{ch_r['probes']['stage_f1_pct']:.1f}% | "
        f"LU xScB={lu_r['lu_xSc_beh']:.4f} | Chain NoWri xSc={ch_nw['geom_ret']['xsc_mAP']:.2f}% | "
        f"Pooled eRank/Aniso={p3['pooled_erank']:.1f}/{p3['pooled_aniso']:.4f}",
        flush=True,
    )
    return res


def _resolve_default_ckpt(model_key: str, step_tag: str) -> Optional[Path]:
    if model_key == "raw_clip":
        return None
    if model_key in VARIANT_SPECS:
        return encoder_ckpt(model_key, step_tag=step_tag, seed=42)
    if model_key == "e37_0x":
        return E37_0X_8K_CKPT if "8000" in step_tag else E37_0X_24K_CKPT
    if model_key == "e38_b":
        return E38_B_8K_CKPT if "8000" in step_tag else E38_B_24K_CKPT
    raise ValueError(f"Unknown model_key: {model_key}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model-key",
        type=str,
        required=True,
        choices=("raw_clip", "e37_0x", "e38_b", "e40_base", "e40_a", "e40_b", "e40_c"),
    )
    p.add_argument("--step-tag", type=str, default="step_8000_ema")
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=E40_DIAG_EVAL_DIR)
    p.add_argument("--n-droid-eps", type=int, default=1000)
    p.add_argument("--no-frozen-probe", action="store_true")
    args = p.parse_args()

    ckpt = args.ckpt if args.ckpt is not None else _resolve_default_ckpt(args.model_key, args.step_tag)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluate_model(
        args.model_key,
        args.step_tag,
        ckpt,
        args.out_dir,
        dev,
        n_droid_eps=args.n_droid_eps,
        run_frozen_probe=not args.no_frozen_probe,
    )


if __name__ == "__main__":
    main()
