"""E37-Metric Calibration Unified Representation Evaluator + Mandatory Audits #1 & #2.

Runs bit-identical E37 offline representation evaluation PLUS two mandatory audits:
  Audit #1 (`libero_unseen_audit`):
    - Verifies `fast_roc_auc` exactness against `sklearn.metrics.roc_auc_score`, positive/negative
      pair definitions, scoring direction (-d_cos), and raw CLIP `v0_both` baseline AUROC.
    - Decomposes the root cause of `libero_unseen` Hard-Negative AUROC < 0.5 (93.2% cross-suite
      visual shift in positives vs 100% same-suite / 67.2% same-task in negatives).
    - Adds unconfounded scene-controlled behavioral AUROCs on `libero_unseen`:
        * `same_scene_same_beh` vs `same_scene_diff_beh` (same-scene behavioral discriminability)
        * `cross_scene_same_beh` vs `cross_scene_diff_beh` (matched visual-dissimilarity shift)
        * `within_suite_xscene_same_beh` vs `same_scene_diff_beh` (within-suite cross-scene)
        * `suite_centered_xscene_vs_samescene` (per-suite centroid removed)

  Audit #2 (`droid_non_shared_camera_audit`):
    - Exposes the shared Wrist camera shortcut in `(Left, Wrist)` vs `(Right, Wrist)`.
    - Evaluates 4 strict zero-shared-camera controls on the exact same 400 DROID val episodes:
        1. `non_shared_masked_wrist`: camera-1 masked in Transformer `src_key_padding_mask`
        2. `non_shared_zero_wrist`:   `(Left, 0)` vs `(Right, 0)` through unmodified forward
        3. `non_shared_shuffled_wrist`: `(Left, Wrist_permA)` vs `(Right, Wrist_permB)` (disjoint perms)
        4. `non_shared_dup_ext`:      `(Left, Left)` vs `(Right, Right)` through unmodified forward
      plus raw CLIP baselines (`shared_wrist` vs `ext_only`) for exact reference.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_write_json
from e9 import DEFAULT_DENSE_CACHE_DIR
from e9.stage1_local_model import LocalBehaviorEncoder
from e18 import GEN_CACHE_DIR
from e25.phase_a_retrieval import load_action_stats_and_all_actions, load_shared_segment_context
from e29.eval_representation import encode_clips_from_arrays, fast_roc_auc
from e32 import E32_CACHE_DIR, E32_PAIRS_DIR
from e32.build_kinematics_and_pairs import compute_composite_behavior_distance
from e32.run_diagnostics import extract_repr_array, l2_normalize_np
from e34.eval_repr_multidata import _build_rlbench_eval_kinematics, _extract_combo_test_3d_kinematics
from e37 import (
    E37_DROID_CACHE_DIR,
    E37_MANIFEST_DIR,
    E37_REPR_DIR,
    OP_DIM,
    RUN_FULL,
    RUN_LAM_ONLY,
    RUN_LAM_REUSE,
    RUN_NO_ANCHOR,
    Z_OP_DIM,
    encoder_ckpt,
)
from e37.data import _gather_windows_from_mm, _open_feat_memmap
from e37.eval_repr import evaluate_e37_checkpoint, load_e37_encoder_and_optional_model

from . import (
    CAL_REPR_DIR,
    E37_STAGE1_E0_EMA_CKPT,
    RUN_M10,
    RUN_M15,
    RUN_M20,
    cal_encoder_ckpt,
    ensure_dirs,
)


def _pair_auroc_from_Z(Z_unit: np.ndarray, pos_ia: np.ndarray, pos_ib: np.ndarray, neg_ia: np.ndarray, neg_ib: np.ndarray) -> Dict[str, Any]:
    if len(pos_ia) == 0 or len(neg_ia) == 0:
        return {"n_pos": int(len(pos_ia)), "n_neg": int(len(neg_ia)), "auroc": float("nan")}
    dp = (1.0 - (Z_unit[pos_ia] * Z_unit[pos_ib]).sum(axis=-1)).astype(np.float64)
    dn = (1.0 - (Z_unit[neg_ia] * Z_unit[neg_ib]).sum(axis=-1)).astype(np.float64)
    y = np.concatenate([np.ones(len(dp), dtype=np.int64), np.zeros(len(dn), dtype=np.int64)])
    s = np.concatenate([-dp, -dn])
    auc = fast_roc_auc(y, s)
    return {
        "n_pos": int(len(dp)),
        "n_neg": int(len(dn)),
        "pos_dcos_mean": round(float(dp.mean()), 5),
        "neg_dcos_mean": round(float(dn.mean()), 5),
        "ratio_pos_over_neg": round(float(dp.mean() / max(dn.mean(), 1e-8)), 5),
        "auroc": round(float(auc), 5),
    }


def build_libero_unseen_scene_controlled_pairs(
    lu_kin: Dict[str, Any],
    lu_pairs: Dict[str, Any],
    seed: int = 37321,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Build deterministic scene-controlled pair pools on `libero_unseen` for Audit #1."""
    rng = np.random.default_rng(seed)
    N = len(lu_kin["ep_ids"])
    ep = np.asarray(lu_kin["ep_ids"], dtype=np.int64)
    sc = np.asarray(lu_kin["scene_ids"], dtype=np.int64)
    su = np.asarray(lu_kin["suite_ids"], dtype=np.int64)
    st = np.asarray(lu_kin["manip_stage"], dtype=np.int64)
    gp = np.asarray(lu_kin["grip_phase"], dtype=np.int64)
    ct = np.asarray(lu_kin["contact_state"], dtype=np.int64)
    phi = np.asarray(lu_kin["phi"], dtype=np.float32)
    ee_d = np.asarray(lu_kin["ee_delta_pos"], dtype=np.float32)
    om12 = np.asarray(lu_kin["obj_motion_12d"], dtype=np.float32)
    v0_ag = np.asarray(lu_kin["v0_agent_norm"], dtype=np.float32)

    vis_low_ag = float(lu_pairs["vis_thresholds"]["v0_ag_low"])

    # Candidate pool: same-scene, within-suite cross-scene, and global random cross-ep
    ia_l, ib_l = [], []
    # 1) Same-scene cross-ep
    for s_id in np.unique(sc):
        arr = np.flatnonzero(sc == s_id)
        if len(np.unique(ep[arr])) < 2:
            continue
        pa = arr[rng.integers(0, len(arr), size=30_000)]
        pb = arr[rng.integers(0, len(arr), size=30_000)]
        m = ep[pa] != ep[pb]
        ia_l.append(pa[m])
        ib_l.append(pb[m])
    # 2) Within-suite cross-scene
    for u_id in np.unique(su):
        arr = np.flatnonzero(su == u_id)
        if len(np.unique(sc[arr])) < 2:
            continue
        pa = arr[rng.integers(0, len(arr), size=80_000)]
        pb = arr[rng.integers(0, len(arr), size=80_000)]
        m = (ep[pa] != ep[pb]) & (sc[pa] != sc[pb])
        ia_l.append(pa[m])
        ib_l.append(pb[m])
    # 3) Random cross-ep
    ra = rng.integers(0, N, size=300_000)
    rb = rng.integers(0, N, size=300_000)
    m = ep[ra] != ep[rb]
    ia_l.append(ra[m])
    ib_l.append(rb[m])

    ia_all = np.concatenate(ia_l)
    ib_all = np.concatenate(ib_l)
    lo = np.minimum(ia_all, ib_all)
    hi = np.maximum(ia_all, ib_all)
    _, uidx = np.unique(lo.astype(np.int64) * N + hi.astype(np.int64), return_index=True)
    ia, ib = lo[uidx], hi[uidx]

    res = compute_composite_behavior_distance(
        phi[ia], phi[ib], ee_d[ia], ee_d[ib], om12[ia], om12[ib],
        st[ia], st[ib], gp[ia], gp[ib], ct[ia], ct[ib],
    )
    vag_c = (v0_ag[ia] * v0_ag[ib]).sum(axis=-1)
    same_beh = res["is_same_beh"]
    diff_beh = res["is_diff_beh"]
    same_sc = sc[ia] == sc[ib]
    diff_sc = ~same_sc
    same_su = su[ia] == su[ib]

    def _cap(mask: np.ndarray, cap: int = 6000) -> Tuple[np.ndarray, np.ndarray]:
        idx = np.flatnonzero(mask)
        if len(idx) > cap:
            idx = np.sort(rng.choice(idx, size=cap, replace=False))
        return ia[idx].astype(np.int64), ib[idx].astype(np.int64)

    return {
        "same_scene_same_beh": _cap(same_sc & same_beh, 6000),
        "cross_scene_diff_beh": _cap(diff_sc & (vag_c <= vis_low_ag) & diff_beh, 6000),
        "within_suite_xscene_same_beh": _cap(same_su & diff_sc & same_beh, 6000),
        "within_suite_xscene_diff_beh": _cap(same_su & diff_sc & diff_beh, 6000),
        "random_diff_beh": _cap(diff_beh, 6000),
    }


def run_libero_unseen_audit(
    Z_lu_op: np.ndarray,
    lu_kin: Dict[str, Any],
    lu_pairs: Dict[str, Any],
    ctrl_pairs: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, Any]:
    """Audit #1: Diagnose `libero_unseen` Hard-Negative AUROC < 0.5 and compute scene-controlled AUROCs."""
    Z_raw = l2_normalize_np(Z_lu_op)
    Z_cent = l2_normalize_np(Z_lu_op - Z_lu_op.mean(axis=0, keepdims=True))

    # Per-suite centroid removal (removes static room/suite mean offset!)
    su = np.asarray(lu_kin["suite_ids"], dtype=np.int64)
    sc = np.asarray(lu_kin["scene_ids"], dtype=np.int64)
    tk = np.asarray(lu_kin["task_ids"], dtype=np.int64)
    Z_suite_c = Z_lu_op.copy()
    for u in np.unique(su):
        m = su == u
        Z_suite_c[m] = Z_suite_c[m] - Z_suite_c[m].mean(axis=0, keepdims=True)
    Z_suite_c = l2_normalize_np(Z_suite_c)

    # Original pairs
    pos_orig = lu_pairs["pairs"]["cross_scene_same_beh"]
    neg_orig = lu_pairs["pairs"]["same_scene_diff_beh"]
    p_ia, p_ib = pos_orig["ia"], pos_orig["ib"]
    n_ia, n_ib = neg_orig["ia"], neg_orig["ib"]

    # Verify fast_roc_auc vs sklearn on exact same score vector
    dp = 1.0 - (Z_raw[p_ia] * Z_raw[p_ib]).sum(axis=-1)
    dn = 1.0 - (Z_raw[n_ia] * Z_raw[n_ib]).sum(axis=-1)
    y = np.concatenate([np.ones(len(dp), dtype=np.int64), np.zeros(len(dn), dtype=np.int64)])
    s = np.concatenate([-dp, -dn])
    fast_val = fast_roc_auc(y, s)
    sklearn_diff: Optional[float] = None
    try:
        from sklearn.metrics import roc_auc_score
        sklearn_diff = float(abs(roc_auc_score(y, s) - fast_val))
    except Exception:
        pass

    # CLIP v0_both baseline for exact comparison
    v0_both = np.asarray(lu_kin["v0_both_norm"], dtype=np.float32).reshape(len(Z_lu_op), -1)
    v0_both = l2_normalize_np(v0_both)

    ss_sb_a, ss_sb_b = ctrl_pairs["same_scene_same_beh"]
    xs_db_a, xs_db_b = ctrl_pairs["cross_scene_diff_beh"]
    ws_sb_a, ws_sb_b = ctrl_pairs["within_suite_xscene_same_beh"]
    ws_db_a, ws_db_b = ctrl_pairs["within_suite_xscene_diff_beh"]
    rd_db_a, rd_db_b = ctrl_pairs["random_diff_beh"]

    return {
        "implementation_verification": {
            "positive_class": "cross_scene_same_beh (diff_scene & v0_ag_cos <= 0.82 & is_same_beh)",
            "negative_class": "same_scene_diff_beh (same_scene & v0_ag_cos >= 0.86 & is_diff_beh)",
            "score_definition": "-d_cos = cos(z_i, z_j) - 1 (higher score = closer pair)",
            "fast_roc_auc_value": round(float(fast_val), 6),
            "abs_diff_vs_sklearn_roc_auc": sklearn_diff,
            "auroc_implementation_verified": (sklearn_diff is not None and sklearn_diff < 1e-12),
        },
        "pair_confound_diagnostics": {
            "pos_same_suite_frac": round(float(np.mean(su[p_ia] == su[p_ib])), 4),
            "pos_same_scene_frac": round(float(np.mean(sc[p_ia] == sc[p_ib])), 4),
            "pos_same_task_frac": round(float(np.mean(tk[p_ia] == tk[p_ib])), 4),
            "neg_same_suite_frac": round(float(np.mean(su[n_ia] == su[n_ib])), 4),
            "neg_same_scene_frac": round(float(np.mean(sc[n_ia] == sc[n_ib])), 4),
            "neg_same_task_frac": round(float(np.mean(tk[n_ia] == tk[n_ib])), 4),
            "clip_v0_both_original_hn_auroc": _pair_auroc_from_Z(v0_both, p_ia, p_ib, n_ia, n_ib),
            "clip_v0_both_same_scene_beh_auroc": _pair_auroc_from_Z(v0_both, ss_sb_a, ss_sb_b, n_ia, n_ib),
            "clip_v0_both_cross_scene_beh_auroc": _pair_auroc_from_Z(v0_both, p_ia, p_ib, xs_db_a, xs_db_b),
        },
        "model_aurocs": {
            "original_xscene_vs_samescene_raw": _pair_auroc_from_Z(Z_raw, p_ia, p_ib, n_ia, n_ib),
            "original_xscene_vs_samescene_global_centered": _pair_auroc_from_Z(Z_cent, p_ia, p_ib, n_ia, n_ib),
            "suite_centered_xscene_vs_samescene": _pair_auroc_from_Z(Z_suite_c, p_ia, p_ib, n_ia, n_ib),
            "scene_controlled_same_scene_same_vs_diff_beh": _pair_auroc_from_Z(Z_raw, ss_sb_a, ss_sb_b, n_ia, n_ib),
            "scene_controlled_xscene_same_vs_diff_beh": _pair_auroc_from_Z(Z_raw, p_ia, p_ib, xs_db_a, xs_db_b),
            "within_suite_xscene_same_vs_diff_beh": _pair_auroc_from_Z(Z_raw, ws_sb_a, ws_sb_b, ws_db_a, ws_db_b),
            "within_suite_xscene_same_vs_samescene_diff": _pair_auroc_from_Z(Z_raw, ws_sb_a, ws_sb_b, n_ia, n_ib),
            "xscene_same_beh_vs_random_diff_beh": _pair_auroc_from_Z(Z_raw, p_ia, p_ib, rd_db_a, rd_db_b),
        },
    }


@torch.inference_mode()
def _encode_single_cam_masked_wrist(
    enc: LocalBehaviorEncoder,
    arr: np.ndarray,
    pad: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Forward pass through `LocalBehaviorEncoder` with camera-1 (wrist) tokens strictly masked out
    in `src_key_padding_mask` so ONLY camera-0 (external view) attends to the 4 behavior tokens."""
    outs = []
    for s in range(0, len(arr), 128):
        e = min(s + 128, len(arr))
        clip_rgb = torch.from_numpy(arr[s:e]).to(device).float()
        pad_b = torch.from_numpy(pad[s:e]).to(device=device, dtype=torch.bool)
        B, L, C, D = clip_rgb.shape
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            x = enc.in_norm(clip_rgb)
            x = x + enc.temporal_pos_emb[:, :L, :, :] + enc.camera_emb
            # Mask out padded frames AND ALL camera-1 (wrist) tokens!
            cam_mask = torch.zeros((B, L, C), device=device, dtype=torch.bool)
            cam_mask[:, :, 1] = True  # strictly mask camera 1 (wrist)
            full_video_mask = (pad_b.unsqueeze(-1) | cam_mask)
            x = x.masked_fill(full_video_mask.unsqueeze(-1), 0.0)
            video_tokens = x.reshape(B, L * C, D)
            lat_tokens = enc.behavior_tokens.expand(B, enc.num_behavior_tokens, D).to(dtype=video_tokens.dtype)
            lat_pad = torch.zeros((B, enc.num_behavior_tokens), device=device, dtype=torch.bool)
            src_pad = torch.cat([lat_pad, full_video_mask.reshape(B, L * C)], dim=1)
            encoded = enc.transformer(torch.cat([lat_tokens, video_tokens], dim=1), src_key_padding_mask=src_pad)
            b_t = enc.out_norm(encoded[:, : enc.num_behavior_tokens, :])
        outs.append(b_t[:, :, :OP_DIM].float().reshape(e - s, Z_OP_DIM))
    return torch.cat(outs, dim=0)


def _lr_retrieval_stats(Z_l: torch.Tensor, Z_r: torch.Tensor) -> Dict[str, float]:
    k = Z_l.shape[0]
    dev = Z_l.device
    zn_l = F.normalize(Z_l.float(), dim=-1, eps=1e-6)
    zn_r = F.normalize(Z_r.float(), dim=-1, eps=1e-6)
    sim = zn_l @ zn_r.T
    diag = torch.diag(sim)
    off = sim[~torch.eye(k, device=dev, dtype=torch.bool)]
    ar = torch.arange(k, device=dev)
    r1 = float((sim.argmax(dim=1) == ar).float().mean().item()) * 100.0
    r5 = float((torch.topk(sim, 5, dim=1).indices == ar[:, None]).any(dim=1).float().mean().item()) * 100.0
    r10 = float((torch.topk(sim, 10, dim=1).indices == ar[:, None]).any(dim=1).float().mean().item()) * 100.0
    # Median rank (1-indexed) of true Right-view match
    ranks = (sim > diag[:, None]).sum(dim=1).float() + 1.0
    med_rank = float(torch.median(ranks).item())
    mean_rank = float(ranks.mean().item())
    return {
        "same_ep_lr_cos": round(float(diag.mean().item()), 4),
        "diff_ep_lr_cos": round(float(off.mean().item()), 4),
        "lr_cos_margin": round(float(diag.mean().item() - off.mean().item()), 4),
        "lr_retrieval_r1_pct": round(r1, 2),
        "lr_retrieval_r5_pct": round(r5, 2),
        "lr_retrieval_r10_pct": round(r10, 2),
        "lr_median_rank": round(med_rank, 1),
        "lr_mean_rank": round(mean_rank, 1),
    }


@torch.inference_mode()
def run_droid_non_shared_camera_audit(
    enc: LocalBehaviorEncoder,
    device: torch.device,
    n_eps: int = 400,
) -> Dict[str, Any]:
    """Audit #2: DROID Left-Right cross-view retrieval WITH and WITHOUT shared Wrist camera."""
    splits = json.loads((E37_MANIFEST_DIR / "selected_splits.json").read_text())
    d_va = splits["droid_val_eps"]
    va_mm = _open_feat_memmap(E37_DROID_CACHE_DIR / "val_feats.raw")
    va_off = np.load(E37_DROID_CACHE_DIR / "val_offsets.npy", allow_pickle=False).astype(np.int64)
    va_len = np.load(E37_DROID_CACHE_DIR / "val_lengths.npy", allow_pickle=False).astype(np.int64)

    # Exact same episode & start sampling seed (37999) as E37 eval_repr!
    rng = np.random.default_rng(37999)
    k = min(int(n_eps), len(d_va))
    chosen = rng.choice(len(d_va), size=k, replace=False)
    loc_ep = np.array([d_va[i]["local_ep_idx"] for i in chosen], dtype=np.int64)
    lens = va_len[loc_ep]
    starts = np.array([int(rng.integers(0, max(1, int(L) - 32))) for L in lens], dtype=np.int64)

    cam_l = np.tile(np.array([[0, 2]], dtype=np.int64), (k, 1))
    cam_r = np.tile(np.array([[1, 2]], dtype=np.int64), (k, 1))
    cl_lw, pl = _gather_windows_from_mm(va_mm, va_off, va_len, loc_ep, starts, cam_sel=cam_l)
    cr_rw, pr = _gather_windows_from_mm(va_mm, va_off, va_len, loc_ep, starts, cam_sel=cam_r)

    def _enc(arr: np.ndarray, pad: np.ndarray) -> torch.Tensor:
        outs = []
        for s in range(0, len(arr), 128):
            e = min(s + 128, len(arr))
            x = torch.from_numpy(arr[s:e]).to(device).float()
            p = torch.from_numpy(pad[s:e]).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b = enc(x, clip_pad_mask=p)
            outs.append(b[:, :, :OP_DIM].float().reshape(e - s, Z_OP_DIM))
        return torch.cat(outs, dim=0)

    # 0. Original (SHARED WRIST SHORTCUT): (Left, Wrist) vs (Right, Wrist)
    Z_l_shared = _enc(cl_lw, pl)
    Z_r_shared = _enc(cr_rw, pr)

    # 1. Non-shared Control A (MASKED WRIST): camera-1 masked in Transformer attention -> pure Left vs pure Right!
    Z_l_masked = _encode_single_cam_masked_wrist(enc, cl_lw, pl, device)
    Z_r_masked = _encode_single_cam_masked_wrist(enc, cr_rw, pr, device)

    # 2. Non-shared Control B (ZERO WRIST): (Left, 0) vs (Right, 0) through unmodified forward
    cl_z = cl_lw.copy()
    cr_z = cr_rw.copy()
    cl_z[:, :, 1, :] = 0.0
    cr_z[:, :, 1, :] = 0.0
    Z_l_zero = _enc(cl_z, pl)
    Z_r_zero = _enc(cr_z, pr)

    # 3. Non-shared Control C (SHUFFLED WRIST): (Left, Wrist_permA) vs (Right, Wrist_permB)
    #    where permA[i] != i, permB[i] != i, permA[i] != permB[i] -> realistic wrist stats, ZERO shared camera!
    perm_a = np.roll(np.arange(k), shift=17)
    perm_b = np.roll(np.arange(k), shift=73)
    cl_shuf = cl_lw.copy()
    cr_shuf = cr_rw.copy()
    cl_shuf[:, :, 1, :] = cl_lw[perm_a, :, 1, :]
    cr_shuf[:, :, 1, :] = cr_rw[perm_b, :, 1, :]
    Z_l_shuf = _enc(cl_shuf, pl)
    Z_r_shuf = _enc(cr_shuf, pr)

    # 4. Non-shared Control D (DUPLICATED EXT): (Left, Left) vs (Right, Right)
    cl_dup = cl_lw.copy()
    cr_dup = cr_rw.copy()
    cl_dup[:, :, 1, :] = cl_lw[:, :, 0, :]
    cr_dup[:, :, 1, :] = cr_rw[:, :, 0, :]
    Z_l_dup = _enc(cl_dup, pl)
    Z_r_dup = _enc(cr_dup, pr)

    # 5. Raw CLIP mean-pooled baselines (exposes shortcut without any learned encoder!)
    clip_l_shared = torch.from_numpy(cl_lw.astype(np.float32).mean(axis=1).reshape(k, -1)).to(device)
    clip_r_shared = torch.from_numpy(cr_rw.astype(np.float32).mean(axis=1).reshape(k, -1)).to(device)
    clip_l_ext = torch.from_numpy(cl_lw[:, :, 0, :].astype(np.float32).mean(axis=1)).to(device)
    clip_r_ext = torch.from_numpy(cr_rw[:, :, 0, :].astype(np.float32).mean(axis=1)).to(device)

    return {
        "n_val_episodes": k,
        "shared_wrist_shortcut": _lr_retrieval_stats(Z_l_shared, Z_r_shared),
        "non_shared_masked_wrist": _lr_retrieval_stats(Z_l_masked, Z_r_masked),
        "non_shared_zero_wrist": _lr_retrieval_stats(Z_l_zero, Z_r_zero),
        "non_shared_shuffled_wrist": _lr_retrieval_stats(Z_l_shuf, Z_r_shuf),
        "non_shared_dup_ext": _lr_retrieval_stats(Z_l_dup, Z_r_dup),
        "raw_clip_baseline_shared_wrist": _lr_retrieval_stats(clip_l_shared, clip_r_shared),
        "raw_clip_baseline_ext_only": _lr_retrieval_stats(clip_l_ext, clip_r_ext),
    }


def resolve_all_models(seed: int = 42, only_tags: Optional[List[str]] = None) -> List[Tuple[str, Path, Optional[Path]]]:
    """Return `(tag, ckpt_path, existing_e37_repr_json)` for all E37 + calibration models."""
    candidates: List[Tuple[str, Path, Optional[Path]]] = [
        ("e37_stage1_E0", E37_STAGE1_E0_EMA_CKPT, E37_REPR_DIR / f"repr_e37_stage1_E0_s{seed}.json"),
        ("e37_lam_only", encoder_ckpt(RUN_LAM_ONLY, seed), E37_REPR_DIR / f"repr_{RUN_LAM_ONLY}_s{seed}.json"),
        ("e37_lam_reuse_0x", encoder_ckpt(RUN_LAM_REUSE, seed), E37_REPR_DIR / f"repr_{RUN_LAM_REUSE}_s{seed}.json"),
        ("e37_m10_0.10x", cal_encoder_ckpt(RUN_M10, seed), None),
        ("e37_m15_0.15x", cal_encoder_ckpt(RUN_M15, seed), None),
        ("e37_m20_0.20x", cal_encoder_ckpt(RUN_M20, seed), None),
        ("e37_full_0.50x", encoder_ckpt(RUN_FULL, seed), E37_REPR_DIR / f"repr_{RUN_FULL}_s{seed}.json"),
        ("e37_no_anchor", encoder_ckpt(RUN_NO_ANCHOR, seed), E37_REPR_DIR / f"repr_{RUN_NO_ANCHOR}_s{seed}.json"),
    ]
    out = []
    for tag, ckpt, existing in candidates:
        if only_tags and tag not in only_tags:
            continue
        if ckpt.is_file():
            out.append((tag, ckpt, existing if (existing is not None and existing.is_file()) else None))
        else:
            print(f"[AuditEval] Skipping missing checkpoint for {tag}: {ckpt}", flush=True)
    return out


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tags", nargs="*", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--force-base-repr", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    targets = resolve_all_models(seed=args.seed, only_tags=args.tags)
    assert targets, "No checkpoints found!"

    print("[AuditEval] Loading shared offline evaluation caches...", flush=True)
    lu_dir = GEN_CACHE_DIR / "libero_unseen"
    lu_ff = np.load(lu_dir / "frame_features.npy", mmap_mode="r")
    lu_fo = np.load(lu_dir / "frame_offsets.npy", allow_pickle=False)
    lu_el = np.load(lu_dir / "ep_lengths.npy", allow_pickle=False)
    lu_kin = torch.load(E32_CACHE_DIR / "libero_unseen_kinematics.pt", map_location="cpu", weights_only=False)
    lu_pairs = torch.load(E32_PAIRS_DIR / "libero_unseen_pairs.pt", map_location="cpu", weights_only=False)
    ctrl_pairs = build_libero_unseen_scene_controlled_pairs(lu_kin, lu_pairs, seed=37321)

    # Lazy-load heavy Chain/Combo/RLBench caches only if needed (for new checkpoints or --force-base-repr)
    need_full = any(existing is None or args.force_base_repr for _, _, existing in targets)
    ctx = v100_ff = v100_fo = v100_kin = v100_pairs = v100_a10_s5 = combo_kin = rlb_kin = None
    if need_full:
        ctx = load_shared_segment_context()
        v100_ff = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
        v100_fo = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
        v100_kin = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
        v100_pairs = torch.load(E32_PAIRS_DIR / "val_v100_pairs.pt", map_location="cpu", weights_only=False)
        _, all_a10, _, _ = load_action_stats_and_all_actions(ctx)
        v100_a10_s5 = all_a10[ctx["s5_global_seg_idx"]].reshape(len(ctx["s5_global_seg_idx"]), -1).astype(np.float32)
        combo_kin = _extract_combo_test_3d_kinematics()
        rlb_kin = _build_rlbench_eval_kinematics()

    summary: Dict[str, Any] = {}
    for tag, ckpt, existing in targets:
        out_p = CAL_REPR_DIR / f"audited_{tag}_s{args.seed}.json"
        if (not args.force) and out_p.is_file():
            print(f"[AuditEval] Reusing cached {out_p}", flush=True)
            summary[tag] = json.loads(out_p.read_text())
            continue

        t0 = time.monotonic()
        if existing is not None and (not args.force_base_repr):
            print(f"\n[AuditEval] === Loading existing E37 base repr + running Audits #1/#2 for {tag} ===", flush=True)
            base_res = json.loads(existing.read_text())
        else:
            print(f"\n[AuditEval] === Running FULL E37 repr + Audits #1/#2 for {tag} ===", flush=True)
            base_res = evaluate_e37_checkpoint(
                f"{tag}_s{args.seed}",
                ckpt,
                device,
                ctx=ctx,
                v100_ff=v100_ff,
                v100_fo=v100_fo,
                v100_kin=v100_kin,
                v100_pairs=v100_pairs,
                v100_a10_s5=v100_a10_s5,
                lu_ff=lu_ff,
                lu_fo=lu_fo,
                lu_el=lu_el,
                lu_kin=lu_kin,
                lu_pairs=lu_pairs,
                combo_kin=combo_kin,
                rlb_kin=rlb_kin,
            )

        # Load frozen encoder for Audits #1 & #2
        enc, _, _ = load_e37_encoder_and_optional_model(ckpt, device)
        z_lu_f32, _ = encode_clips_from_arrays(
            enc, lu_ff, lu_fo, lu_el,
            np.asarray(lu_kin["ep_ids"], dtype=np.int64),
            np.asarray(lu_kin["seg_starts"], dtype=np.int64),
            device, batch_size=1024,
        )
        Z_lu_op = extract_repr_array(torch.from_numpy(z_lu_f32).half(), "z_op")
        audit1 = run_libero_unseen_audit(Z_lu_op, lu_kin, lu_pairs, ctrl_pairs)
        audit2 = run_droid_non_shared_camera_audit(enc, device, n_eps=400)

        merged = dict(base_res)
        merged["tag"] = tag
        merged["ckpt_path"] = str(ckpt)
        merged["audit1_libero_unseen"] = audit1
        merged["audit2_droid_non_shared_camera"] = audit2
        merged["audit_elapsed_sec"] = round(time.monotonic() - t0, 1)
        atomic_write_json(merged, out_p)
        summary[tag] = merged

        m_auc = audit1["model_aurocs"]
        print(
            f"[AuditEval DONE] {tag} ({merged['audit_elapsed_sec']}s) | "
            f"LU orig={m_auc['original_xscene_vs_samescene_raw']['auroc']:.4f} "
            f"sameSc_beh={m_auc['scene_controlled_same_scene_same_vs_diff_beh']['auroc']:.4f} "
            f"xSc_beh={m_auc['scene_controlled_xscene_same_vs_diff_beh']['auroc']:.4f} "
            f"suiteC={m_auc['suite_centered_xscene_vs_samescene']['auroc']:.4f} | "
            f"DROID L-R R@1: shared={audit2['shared_wrist_shortcut']['lr_retrieval_r1_pct']:.1f}% "
            f"masked={audit2['non_shared_masked_wrist']['lr_retrieval_r1_pct']:.1f}% "
            f"zero={audit2['non_shared_zero_wrist']['lr_retrieval_r1_pct']:.1f}% "
            f"shuf={audit2['non_shared_shuffled_wrist']['lr_retrieval_r1_pct']:.1f}% "
            f"dup={audit2['non_shared_dup_ext']['lr_retrieval_r1_pct']:.1f}%",
            flush=True,
        )

    # Also merge any previously saved audited files into the master summary
    master: Dict[str, Any] = {}
    for f in sorted(CAL_REPR_DIR.glob(f"audited_*_s{args.seed}.json")):
        if f.name.startswith("audited_repr_summary"):
            continue
        d = json.loads(f.read_text())
        master[d["tag"]] = d
    atomic_write_json(master, CAL_REPR_DIR / f"audited_repr_summary_s{args.seed}.json")
    print(f"\n[AuditEval ALL DONE] -> {CAL_REPR_DIR / f'audited_repr_summary_s{args.seed}.json'}", flush=True)


if __name__ == "__main__":
    main()
