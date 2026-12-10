#!/usr/bin/env python3
"""E45 Mandatory Offline Space Audit & Hard Compute Gate.

Reuses `e43.audit_leakage_e43` directly on full `z_op` (reporting Pick->A@1, Trans->B@1/@5,
Trans A_leak, Place->B@1, eRank (ph), V-Info, CIRCE, CKA within/sameB/ratio, and prefix-swap
drift), adds separate subspace X-Ray + eRank for `Slot 0` (384-D) vs `Slots 1..3` (1152-D),
and for gated checkpoints (`e45_subspace_bgate_w6`) reports validation `c_t` quantiles
(`p10, p50, p90`) and zero-shot boundary F1 (`+-1` segment tolerance) against gripper-contact
state switches on both LIBERO Spatial Combination val and LIBERO Goal Chain val.

Hard Compute Gate for `e45_subspace_w4` / `e45_subspace_bgate_w6`:
  `eRank (ph) >= 85.0` AND `Pick->A@1 >= 94.0%`.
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
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e20 import BEHAVIOR_STRIDE, EMBED_DIM, LOCAL_WINDOW_LEN
from e34 import E5_CACHE_DIR, E9_DENSE_CACHE_DIR, E30_COMBO_CACHE_DIR, OP_DIM
from e43.audit_leakage_e43 import (
    PHASES,
    compute_circe_hsic,
    compute_cka_ratios,
    compute_conditional_v_info,
    compute_erank,
    compute_prefix_swap_drift,
    compute_xray_metrics,
    encode_combo_folds,
)
from e45_subspace import E45_AUDIT_DIR, ensure_dirs
from e45_subspace.pretrain_e45 import extract_local_peaks, match_boundaries_f1
from e45_subspace.wholevid_encoder import E45WholeVidEncoder, load_e45_encoder


def _eval_boundary_scores(
    gate_scores: List[np.ndarray],
    dist_scores: List[np.ndarray],
    gt_bounds: List[List[int]],
    tol: int = 1,
) -> Dict[str, Any]:
    g_cat = np.concatenate(gate_scores)
    d_cat = np.concatenate(dist_scores)

    def _run_suite(scores: List[np.ndarray], cat: np.ndarray) -> Dict[str, Any]:
        p80 = float(np.percentile(cat, 80.0))
        res_p80 = match_boundaries_f1([extract_local_peaks(s, threshold=p80) for s in scores], gt_bounds, tol=tol)
        res_z = match_boundaries_f1([extract_local_peaks(s, threshold=None) for s in scores], gt_bounds, tol=tol)
        best_res = None
        best_pct = 80
        for pct in range(50, 96, 5):
            thr = float(np.percentile(cat, float(pct)))
            r = match_boundaries_f1([extract_local_peaks(s, threshold=thr) for s in scores], gt_bounds, tol=tol)
            if best_res is None or r["f1"] > best_res["f1"]:
                best_res = r
                best_pct = pct
        at_b, off_b = [], []
        for s, gts in zip(scores, gt_bounds):
            mask = np.zeros(len(s), dtype=bool)
            for g in gts:
                lo, hi = max(0, g - tol), min(len(s), g + tol + 1)
                mask[lo:hi] = True
            if mask.any():
                at_b.append(s[mask])
            if (~mask).any():
                off_b.append(s[~mask])
        mean_at = float(np.concatenate(at_b).mean()) if at_b else 0.0
        mean_off = float(np.concatenate(off_b).mean()) if off_b else 0.0
        return {
            "p80": res_p80,
            "ep_mean_plus_0.5std": res_z,
            "best_pct": int(best_pct),
            "best": best_res,
            "score_mean_at_boundary": round(mean_at, 4),
            "score_mean_off_boundary": round(mean_off, 4),
            "boundary_contrast": round(mean_at - mean_off, 4),
        }

    return {
        "n_episodes": len(gt_bounds),
        "total_gt_boundaries": int(sum(len(g) for g in gt_bounds)),
        "gate_1_minus_c": _run_suite(gate_scores, g_cat),
        "single_video_cos_dist": _run_suite(dist_scores, d_cat),
    }


def _slice_fold_data_slots(fold_data: Dict[str, Dict[str, Any]], slot_slice: slice) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for fold, fd in fold_data.items():
        z_sub = {}
        for pn, _ in PHASES:
            z4 = fd["z"][pn].reshape(-1, 4, OP_DIM)
            z_sub[pn] = z4[:, slot_slice, :].reshape(z4.shape[0], -1).contiguous()
        out[fold] = {
            "ep_indices": fd["ep_indices"],
            "A": fd["A"],
            "B": fd["B"],
            "z": z_sub,
        }
    return out


@torch.no_grad()
def _eval_gate_and_boundary(enc: E45WholeVidEncoder, device: torch.device) -> Dict[str, Any]:
    """Compute validation `c_t` quantiles and zero-shot boundary F1 (`+-1` segment tol) on Combo & Chain."""
    enc.eval()
    clip_offs = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)

    def _encode_gate(ff: np.ndarray, off: int, T: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sts = np.arange(0, T, BEHAVIOR_STRIDE, dtype=np.int64)
        M = len(sts)
        fr = sts[:, None] + clip_offs[None, :]
        pad = fr >= T
        safe = np.minimum(fr, T - 1)
        clips_np = np.asarray(ff[off + safe], dtype=np.float16)
        clips = torch.from_numpy(clips_np).to(device).float()
        pad_t = torch.from_numpy(pad).to(device)
        clips = clips.masked_fill(pad_t[:, :, None, None], 0.0)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b_loc = enc.encode_local(clips, clip_pad_mask=pad_t)
            _, aux = enc.traj_encoder.forward_op_with_aux(b_loc[:, :, :OP_DIM].unsqueeze(0))
        c_probs = aux["c_probs"].squeeze(0).float().cpu().numpy()
        h_s0 = b_loc[:, 0, :OP_DIM].float()
        h_mean = b_loc[:, :, :OP_DIM].float().mean(dim=1)
        cos_s0 = (1.0 - F.cosine_similarity(h_s0[:-1], h_s0[1:], dim=-1)).cpu().numpy() if M > 1 else np.zeros(0)
        cos_mean = (1.0 - F.cosine_similarity(h_mean[:-1], h_mean[1:], dim=-1)).cpu().numpy() if M > 1 else np.zeros(0)
        return c_probs, cos_s0, cos_mean

    def _quantiles(arr: np.ndarray) -> Dict[str, float]:
        return {
            "c_mean": round(float(arr.mean()), 4),
            "c_std": round(float(arr.std()), 4),
            "c_p10": round(float(np.percentile(arr, 10)), 4),
            "c_p50": round(float(np.percentile(arr, 50)), 4),
            "c_p90": round(float(np.percentile(arr, 90)), 4),
        }

    # 1. Combination val (N=670)
    c_eps = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())
    c_ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    c_fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy")
    c_el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy")
    c_a10 = np.load(E30_COMBO_CACHE_DIR / "actions_10d.npy", mmap_mode="r")
    c_val_idx = [i for i, e in enumerate(c_eps) if e["fold"] == "val"]

    c_gate_sc, c_cos0_sc, c_cosm_sc, c_gt, c_all = [], [], [], [], []
    for ei in c_val_idx:
        T, off = int(c_el[ei]), int(c_fo[ei])
        c_probs, cos_s0, cos_m = _encode_gate(c_ff, off, T)
        if len(c_probs) == 0:
            continue
        M = len(c_probs) + 1
        g = np.asarray(c_a10[off : off + T, -1], dtype=np.float32)
        flips = np.where((g[1:] > 0) != (g[:-1] > 0))[0]
        gt_segs = sorted(set(int(min(max(round(f / BEHAVIOR_STRIDE) - 1, 0), M - 2)) for f in flips))
        c_all.append(c_probs)
        c_gt.append(gt_segs)
        c_gate_sc.append(1.0 - c_probs)
        c_cos0_sc.append(cos_s0)
        c_cosm_sc.append(cos_m)

    # 2. Goal Chain val (N=1,555; 2-step subset N=720)
    g_eps = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    g_ff = np.load(E9_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    g_fo = np.load(E9_DENSE_CACHE_DIR / "frame_offsets.npy")
    g_el = np.load(E9_DENSE_CACHE_DIR / "ep_lengths.npy")
    g_a10 = np.load(E5_CACHE_DIR / "actions_10d.npy", mmap_mode="r")
    g_ao = np.load(E5_CACHE_DIR / "action_offsets.npy")
    g_val_idx = [i for i, e in enumerate(g_eps) if e["fold"] == "val"]

    g_gate_all, g_cos0_all, g_cosm_all, g_gt_all, g_all = [], [], [], [], []
    g_gate_2s, g_cos0_2s, g_cosm_2s, g_gt_2s = [], [], [], []
    for ei in g_val_idx:
        T, off, aoff = int(g_el[ei]), int(g_fo[ei]), int(g_ao[ei])
        c_probs, cos_s0, cos_m = _encode_gate(g_ff, off, T)
        if len(c_probs) == 0:
            continue
        M = len(c_probs) + 1
        g = np.asarray(g_a10[aoff : aoff + T, -1], dtype=np.float32)
        flips = np.where((g[1:] > 0) != (g[:-1] > 0))[0]
        gt_segs = sorted(set(int(min(max(round(f / BEHAVIOR_STRIDE) - 1, 0), M - 2)) for f in flips))
        g_all.append(c_probs)
        g_gt_all.append(gt_segs)
        g_gate_all.append(1.0 - c_probs)
        g_cos0_all.append(cos_s0)
        g_cosm_all.append(cos_m)
        if g_eps[ei].get("steps", 1) == 2:
            g_gt_2s.append(gt_segs)
            g_gate_2s.append(1.0 - c_probs)
            g_cos0_2s.append(cos_s0)
            g_cosm_2s.append(cos_m)

    combo_bf1_s0 = _eval_boundary_scores(c_gate_sc, c_cos0_sc, c_gt, tol=1)
    combo_bf1_mean = _eval_boundary_scores(c_gate_sc, c_cosm_sc, c_gt, tol=1)
    chain_bf1_all = _eval_boundary_scores(g_gate_all, g_cosm_all, g_gt_all, tol=1)
    chain_bf1_2step = _eval_boundary_scores(g_gate_2s, g_cosm_2s, g_gt_2s, tol=1)
    return {
        "gate_stats_combo_val": _quantiles(np.concatenate(c_all)),
        "gate_stats_chain_val": _quantiles(np.concatenate(g_all)),
        "boundary_f1_combo_val": combo_bf1_mean,
        "boundary_f1_combo_val_vs_slot0_cos": combo_bf1_s0["single_video_cos_dist"],
        "boundary_f1_chain_val_all": chain_bf1_all,
        "boundary_f1_chain_val_2step": chain_bf1_2step,
    }


def audit_e45_checkpoint(
    name: str,
    ckpt_path: Path,
    device: torch.device,
    *,
    n_perm: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    enc = load_e45_encoder(ckpt_path, device=device)

    eps = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())
    ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy")
    el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy")

    fold_data = encode_combo_folds(enc, eps, ff, fo, el, device)
    xray_full = compute_xray_metrics(fold_data)
    vinfo_trans = compute_conditional_v_info(fold_data, "trans", device, n_perm=n_perm, seed=seed)
    vinfo_place = compute_conditional_v_info(fold_data, "place", device, n_perm=n_perm, seed=seed)
    circe_trans = compute_circe_hsic(fold_data, "trans", device, n_perm=n_perm, seed=seed)
    circe_place = compute_circe_hsic(fold_data, "place", device, n_perm=n_perm, seed=seed)
    cka = compute_cka_ratios(fold_data, seed=seed)
    drift = compute_prefix_swap_drift(enc, eps, ff, fo, el, fold_data, device, seed=seed)

    # Separate subspace X-Ray and eRank: Slot 0 (384-D) vs Slots 1..3 (1152-D)
    fd_slot0 = _slice_fold_data_slots(fold_data, slice(0, 1))
    fd_slots123 = _slice_fold_data_slots(fold_data, slice(1, 4))
    xray_slot0 = compute_xray_metrics(fd_slot0)
    xray_slots123 = compute_xray_metrics(fd_slots123)

    erank_ph = float(xray_full["erank_pooled"])
    pick_a1 = float(xray_full["pick_a_at1"])
    gate_pass = bool((erank_ph >= 85.0) and (pick_a1 >= 94.0))

    res: Dict[str, Any] = {
        "name": name,
        "ckpt": str(ckpt_path.resolve()),
        "use_bgate": enc.use_bgate,
        "lookahead_window": enc.lookahead_window,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "xray": xray_full,
        "xray_slot0": xray_slot0,
        "xray_slots123": xray_slots123,
        "vinfo_trans": vinfo_trans,
        "vinfo_place": vinfo_place,
        "circe_trans": circe_trans,
        "circe_place": circe_place,
        "cka": cka,
        "prefix_swap_drift": drift,
        "hard_compute_gate": {
            "erank_ph": erank_ph,
            "erank_threshold": 85.0,
            "pick_a_at1": pick_a1,
            "pick_threshold": 94.0,
            "passed": gate_pass,
        },
    }

    if enc.use_bgate:
        res["bgate_audit"] = _eval_gate_and_boundary(enc, device)
        res["elapsed_sec"] = round(time.monotonic() - t0, 1)

    print(
        f"[E45 Audit:{name:<24}] Pick@1={xray_full['pick_a_at1']:5.2f}% "
        f"T->B@1={xray_full['trans_b_at1']:5.2f}%(@5={xray_full['trans_b_at5']:5.2f}%,A_lk={xray_full['trans_a_leak']:5.2f}%) "
        f"P->B@1={xray_full['place_b_at1']:5.2f}% | "
        f"eRk(full={erank_ph:5.2f}, s0={xray_slot0['erank_pooled']:5.2f}, s123={xray_slots123['erank_pooled']:5.2f}) | "
        f"VInfo(T={vinfo_trans['I_V_bits']:.3f}, P={vinfo_place['I_V_bits']:.3f}) | "
        f"CIRCE(T={circe_trans['nhsic_rbf']:.4f}, P={circe_place['nhsic_rbf']:.4f}) | "
        f"CKA(in={cka['cka_within_place_pick']:.3f}, sB={cka['cka_sameB_place']:.3f}, rat={cka['cka_ratio_place_sameB_over_within']:.2f}) | "
        f"GATE={'PASS' if gate_pass else 'FAIL'} ({res['elapsed_sec']}s)",
        flush=True,
    )
    if "bgate_audit" in res:
        ba = res["bgate_audit"]
        gc = ba["gate_stats_combo_val"]
        gg = ba["gate_stats_chain_val"]
        cb = ba["boundary_f1_combo_val"]["gate_1_minus_c"]
        gb2 = ba["boundary_f1_chain_val_2step"]["gate_1_minus_c"]
        print(
            f"  [BGate:{name}] Combo c_t: mean={gc['c_mean']:.3f} [p10={gc['c_p10']:.3f}, p50={gc['c_p50']:.3f}, p90={gc['c_p90']:.3f}] "
            f"BF1(p80/ep/best)={cb['p80']['f1']}/{cb['ep_mean_plus_0.5std']['f1']}/{cb['best']['f1']}% | "
            f"Chain c_t: mean={gg['c_mean']:.3f} [p10={gg['c_p10']:.3f}, p50={gg['c_p50']:.3f}, p90={gg['c_p90']:.3f}] "
            f"2step BF1(p80/ep/best)={gb2['p80']['f1']}/{gb2['ep_mean_plus_0.5std']['f1']}/{gb2['best']['f1']}%",
            flush=True,
        )
    return res


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n-perm", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    res = audit_e45_checkpoint(args.name, args.ckpt, device, n_perm=args.n_perm, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(res, args.output)
    print(f"[E45 Audit DONE] Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
