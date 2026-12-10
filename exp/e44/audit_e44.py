#!/usr/bin/env python3
"""E44 Offline Representation & Zero-Shot Boundary F1 Audit (Zero Simulator Rollouts).

Evaluates E44 checkpoints (Arm A `e44_bgate_frozen`, Arm B `e44_bgate_ordered`):
  1. Unseen-10 Combination X-Ray (`Pick->A@1`, `Trans->B@1/@5`, `Trans A_leak`, `Place->B@1`) + `eRank`.
     For Arm B, also reports per-slot breakdown (`Slot 0 z_core` vs `Slots 1-3 z_detail`) and FSQ code usage.
  2. Zero-Shot Boundary F1 (`+-1` segment tolerance) against simulator gripper-contact transition
     timestamps (used strictly for evaluation) on:
       - LIBERO Spatial Combination validation episodes (N=670)
       - LIBERO Goal Chain validation episodes (N=1,555; plus 2-step chain subset N=720)
     Comparing local peaks of `1 - c_t` against single-video feature-distance peaks `1 - cos(h_t, h_{t+1})`
     at matched thresholds (80th percentile, mean + 0.5*std, and best-F1 threshold sweep).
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

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e20 import BEHAVIOR_STRIDE, EMBED_DIM, LOCAL_WINDOW_LEN
from e34 import E5_CACHE_DIR, E9_DENSE_CACHE_DIR, E30_COMBO_CACHE_DIR, OP_DIM
from e43.audit_leakage_e43 import compute_erank
from e44 import E44_AUDIT_DIR, ensure_dirs
from e44.pretrain_e44 import extract_local_peaks, match_boundaries_f1
from e44.wholevid_encoder import E44WholeVidEncoder, load_e44_encoder


def _eval_boundary_scores(
    gate_scores: List[np.ndarray],
    dist_scores: List[np.ndarray],
    gt_bounds: List[List[int]],
    tol: int = 1,
) -> Dict[str, Any]:
    g_cat = np.concatenate(gate_scores)
    d_cat = np.concatenate(dist_scores)

    def _run_suite(scores: List[np.ndarray], cat: np.ndarray) -> Dict[str, Any]:
        # 1. Fixed global 80th percentile threshold
        p80 = float(np.percentile(cat, 80.0))
        res_p80 = match_boundaries_f1([extract_local_peaks(s, threshold=p80) for s in scores], gt_bounds, tol=tol)
        # 2. Per-episode mean + 0.5*std threshold
        res_z = match_boundaries_f1([extract_local_peaks(s, threshold=None) for s in scores], gt_bounds, tol=tol)
        # 3. Best percentile operating point (grid 50..95 step 5) for fair peak comparison
        best_res = None
        best_pct = 80
        for pct in range(50, 96, 5):
            thr = float(np.percentile(cat, float(pct)))
            r = match_boundaries_f1([extract_local_peaks(s, threshold=thr) for s in scores], gt_bounds, tol=tol)
            if best_res is None or r["f1"] > best_res["f1"]:
                best_res = r
                best_pct = pct
        # 4. Mean score AT ground-truth boundaries vs AWAY from boundaries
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


@torch.no_grad()
def _encode_episode_clips(
    enc: E44WholeVidEncoder,
    ff: np.ndarray,
    off: int,
    T: int,
    device: torch.device,
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    sts = np.arange(0, T, BEHAVIOR_STRIDE, dtype=np.int64)
    M = len(sts)
    offs = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)
    fr = sts[:, None] + offs[None, :]
    pad = fr >= T
    safe = np.minimum(fr, T - 1)
    clips_np = np.asarray(ff[off + safe], dtype=np.float16)
    clips = torch.from_numpy(clips_np).to(device).float()
    pad_t = torch.from_numpy(pad).to(device)
    clips = clips.masked_fill(pad_t[:, :, None, None], 0.0)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        b_loc = enc.encode_local(clips, clip_pad_mask=pad_t)
        z_op_out, aux = enc.traj_encoder.forward_op_with_aux(b_loc[:, :, :OP_DIM].unsqueeze(0))
    z_op = z_op_out.squeeze(0).float()
    c_probs = aux["c_probs"].squeeze(0).float().cpu().numpy()
    h_loc = b_loc[:, :, :OP_DIM].float().mean(dim=1)
    cos_dist = (1.0 - F.cosine_similarity(h_loc[:-1], h_loc[1:], dim=-1)).cpu().numpy() if M > 1 else np.zeros(0)
    codes = aux["fsq_code_idx"].squeeze(0).cpu().numpy() if "fsq_code_idx" in aux else None
    return z_op, c_probs, cos_dist, codes


def _compute_xray_cross_split(
    v_pick: torch.Tensor,
    v_trans: torch.Tensor,
    v_place: torch.Tensor,
    t_pick: torch.Tensor,
    t_trans: torch.Tensor,
    t_place: torch.Tensor,
    va: List[str],
    vb: List[str],
    ta: List[str],
    tb: List[str],
    device: torch.device,
) -> Dict[str, float]:
    def _ret(Zq: torch.Tensor, Zg: torch.Tensor, q_tgt: List[str], g_tgt: List[str], q_lk: List[str], g_lk: List[str]) -> Tuple[float, float, float]:
        sim = F.normalize(Zq.to(device), dim=-1) @ F.normalize(Zg.to(device), dim=-1).T
        top1 = sim.argmax(dim=-1).cpu().numpy()
        top5 = sim.topk(5, dim=-1).indices.cpu().numpy()
        at1 = float(np.mean([g_tgt[j] == q_tgt[i] for i, j in enumerate(top1)])) * 100.0
        at5 = float(np.mean([any(g_tgt[j] == q_tgt[i] for j in top5[i]) for i in range(len(top1))])) * 100.0
        lk = float(np.mean([g_lk[j] == q_lk[i] for i, j in enumerate(top1)])) * 100.0
        return round(at1, 1), round(at5, 1), round(lk, 1)

    p1, p5, _ = _ret(t_pick, v_pick, ta, va, tb, vb)
    t1, t5, t_lk = _ret(t_trans, v_trans, tb, vb, ta, va)
    pl1, pl5, pl_lk = _ret(t_place, v_place, tb, vb, ta, va)
    pooled = torch.cat([v_pick, v_trans, v_place, t_pick, t_trans, t_place], dim=0).to(device)
    return {
        "pick_a_at1": p1,
        "pick_a_at5": p5,
        "trans_b_at1": t1,
        "trans_b_at5": t5,
        "trans_a_leak": t_lk,
        "place_b_at1": pl1,
        "place_b_at5": pl5,
        "place_a_leak": pl_lk,
        "erank_pooled": round(compute_erank(pooled), 2),
        "erank_trans": round(compute_erank(torch.cat([v_trans, t_trans], dim=0).to(device)), 2),
        "erank_place": round(compute_erank(torch.cat([v_place, t_place], dim=0).to(device)), 2),
    }


def audit_e44_checkpoint(name: str, ckpt_path: Path, device: torch.device) -> Dict[str, Any]:
    t0 = time.monotonic()
    enc = load_e44_encoder(ckpt_path, device=device)

    # 1. LIBERO Spatial Combination (Unseen-10 test -> val gallery for X-Ray + val for Boundary F1)
    c_eps = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())
    c_ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    c_fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy")
    c_el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy")
    c_a10 = np.load(E30_COMBO_CACHE_DIR / "actions_10d.npy", mmap_mode="r")

    test_idx = [i for i, e in enumerate(c_eps) if e["fold"] == "test"]
    val_idx = [i for i, e in enumerate(c_eps) if e["fold"] == "val"]

    def _parse_ab(t: str) -> Tuple[str, str]:
        a, b = t.split("_and_place_it_")
        return a.replace("pick_up_the_black_bowl_", ""), b

    v_pick, v_trans, v_place, va, vb = [], [], [], [], []
    c_gate_scores, c_dist_scores, c_gt_bounds, c_all_c = [], [], [], []
    for eidx in val_idx:
        a_s, b_s = _parse_ab(c_eps[eidx]["task"])
        va.append(a_s)
        vb.append(b_s)
        T = int(c_el[eidx])
        off = int(c_fo[eidx])
        z_op, c_probs, cos_dist, _ = _encode_episode_clips(enc, c_ff, off, T, device)
        M = z_op.shape[0]
        v_pick.append(z_op[min(max(0, int(round(0.20 * (M - 1)))), M - 1)].cpu())
        v_trans.append(z_op[min(max(0, int(round(0.52 * (M - 1)))), M - 1)].cpu())
        v_place.append(z_op[min(max(0, int(round(0.78 * (M - 1)))), M - 1)].cpu())
        if len(c_probs) > 0:
            c_all_c.append(c_probs)
            g = np.asarray(c_a10[off : off + T, -1], dtype=np.float32)
            flips = np.where((g[1:] > 0) != (g[:-1] > 0))[0]
            gt_segs = sorted(set(int(min(max(round(f / BEHAVIOR_STRIDE) - 1, 0), M - 2)) for f in flips))
            c_gt_bounds.append(gt_segs)
            c_gate_scores.append(1.0 - c_probs)
            c_dist_scores.append(cos_dist)

    t_pick, t_trans, t_place, ta, tb = [], [], [], [], []
    all_codes_test = []
    for eidx in test_idx:
        a_s, b_s = _parse_ab(c_eps[eidx]["task"])
        ta.append(a_s)
        tb.append(b_s)
        z_op, _, _, codes = _encode_episode_clips(enc, c_ff, int(c_fo[eidx]), int(c_el[eidx]), device)
        if codes is not None:
            all_codes_test.append(codes)
        M = z_op.shape[0]
        t_pick.append(z_op[min(max(0, int(round(0.20 * (M - 1)))), M - 1)].cpu())
        t_trans.append(z_op[min(max(0, int(round(0.52 * (M - 1)))), M - 1)].cpu())
        t_place.append(z_op[min(max(0, int(round(0.78 * (M - 1)))), M - 1)].cpu())

    VP4, VT4, VPl4 = torch.stack(v_pick, 0), torch.stack(v_trans, 0), torch.stack(v_place, 0)
    TP4, TT4, TPl4 = torch.stack(t_pick, 0), torch.stack(t_trans, 0), torch.stack(t_place, 0)

    xray_full = _compute_xray_cross_split(
        VP4.reshape(len(val_idx), -1), VT4.reshape(len(val_idx), -1), VPl4.reshape(len(val_idx), -1),
        TP4.reshape(len(test_idx), -1), TT4.reshape(len(test_idx), -1), TPl4.reshape(len(test_idx), -1),
        va, vb, ta, tb, device,
    )
    xray_slot0 = _compute_xray_cross_split(VP4[:, 0], VT4[:, 0], VPl4[:, 0], TP4[:, 0], TT4[:, 0], TPl4[:, 0], va, vb, ta, tb, device)
    xray_slots123 = _compute_xray_cross_split(
        VP4[:, 1:].reshape(len(val_idx), -1), VT4[:, 1:].reshape(len(val_idx), -1), VPl4[:, 1:].reshape(len(val_idx), -1),
        TP4[:, 1:].reshape(len(test_idx), -1), TT4[:, 1:].reshape(len(test_idx), -1), TPl4[:, 1:].reshape(len(test_idx), -1),
        va, vb, ta, tb, device,
    )

    combo_bf1 = _eval_boundary_scores(c_gate_scores, c_dist_scores, c_gt_bounds, tol=1)
    c_flat = np.concatenate(c_all_c)

    # 2. LIBERO Goal Chain val Boundary F1 (all val + 2-step chain subset)
    g_eps = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    g_ff = np.load(E9_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    g_fo = np.load(E9_DENSE_CACHE_DIR / "frame_offsets.npy")
    g_el = np.load(E9_DENSE_CACHE_DIR / "ep_lengths.npy")
    g_a10 = np.load(E5_CACHE_DIR / "actions_10d.npy", mmap_mode="r")
    g_ao = np.load(E5_CACHE_DIR / "action_offsets.npy")

    g_val_idx = [i for i, e in enumerate(g_eps) if e["fold"] == "val"]
    g_gate_all, g_dist_all, g_gt_all, g_c_all = [], [], [], []
    g_gate_2s, g_dist_2s, g_gt_2s = [], [], []
    for eidx in g_val_idx:
        T = int(g_el[eidx])
        off = int(g_fo[eidx])
        aoff = int(g_ao[eidx])
        _, c_probs, cos_dist, _ = _encode_episode_clips(enc, g_ff, off, T, device)
        if len(c_probs) == 0:
            continue
        g_c_all.append(c_probs)
        g = np.asarray(g_a10[aoff : aoff + T, -1], dtype=np.float32)
        flips = np.where((g[1:] > 0) != (g[:-1] > 0))[0]
        M = len(c_probs) + 1
        gt_segs = sorted(set(int(min(max(round(f / BEHAVIOR_STRIDE) - 1, 0), M - 2)) for f in flips))
        g_gt_all.append(gt_segs)
        g_gate_all.append(1.0 - c_probs)
        g_dist_all.append(cos_dist)
        if g_eps[eidx].get("steps", 1) == 2:
            g_gt_2s.append(gt_segs)
            g_gate_2s.append(1.0 - c_probs)
            g_dist_2s.append(cos_dist)

    chain_bf1_all = _eval_boundary_scores(g_gate_all, g_dist_all, g_gt_all, tol=1)
    chain_bf1_2step = _eval_boundary_scores(g_gate_2s, g_dist_2s, g_gt_2s, tol=1)
    g_flat = np.concatenate(g_c_all)

    out: Dict[str, Any] = {
        "name": name,
        "ckpt": str(ckpt_path.resolve()),
        "ordered_slots": bool(enc.traj_encoder.ordered_slots),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "xray_full": xray_full,
        "xray_slot0": xray_slot0,
        "xray_slots123": xray_slots123,
        "gate_stats_combo_val": {
            "c_mean": round(float(c_flat.mean()), 4),
            "c_std": round(float(c_flat.std()), 4),
            "c_p10": round(float(np.percentile(c_flat, 10)), 4),
            "c_p50": round(float(np.percentile(c_flat, 50)), 4),
            "c_p90": round(float(np.percentile(c_flat, 90)), 4),
        },
        "gate_stats_chain_val": {
            "c_mean": round(float(g_flat.mean()), 4),
            "c_std": round(float(g_flat.std()), 4),
            "c_p10": round(float(np.percentile(g_flat, 10)), 4),
            "c_p50": round(float(np.percentile(g_flat, 50)), 4),
            "c_p90": round(float(np.percentile(g_flat, 90)), 4),
        },
        "boundary_f1_combo_val": combo_bf1,
        "boundary_f1_chain_val_all": chain_bf1_all,
        "boundary_f1_chain_val_2step": chain_bf1_2step,
    }
    if all_codes_test:
        cf = np.concatenate(all_codes_test)
        uniq, cnts = np.unique(cf, return_counts=True)
        probs = cnts / cnts.sum()
        ent = -float(np.sum(probs * np.log(probs + 1e-12)))
        out["fsq_test"] = {
            "unique_codes": int(len(uniq)),
            "codebook_size": 1000,
            "perplexity": round(float(math.exp(ent)), 1),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", required=True, help="Pairs of name=ckpt_path")
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    results: Dict[str, Any] = {}
    for spec in args.models:
        name, ckpt_s = spec.split("=", 1)
        res = audit_e44_checkpoint(name, Path(ckpt_s), device)
        results[name] = res
        xf = res["xray_full"]
        cb = res["boundary_f1_combo_val"]
        gb = res["boundary_f1_chain_val_2step"]
        print(
            f"[E44 Audit:{name}] Pick={xf['pick_a_at1']}% T->B={xf['trans_b_at1']}%(@5={xf['trans_b_at5']}%,Alk={xf['trans_a_leak']}%) "
            f"P->B={xf['place_b_at1']}% eRk={xf['erank_pooled']} | "
            f"Combo BF1(p80/best): gate={cb['gate_1_minus_c']['p80']['f1']}/{cb['gate_1_minus_c']['best']['f1']}% "
            f"vs cos={cb['single_video_cos_dist']['p80']['f1']}/{cb['single_video_cos_dist']['best']['f1']}% | "
            f"Chain-2step BF1(p80/best): gate={gb['gate_1_minus_c']['p80']['f1']}/{gb['gate_1_minus_c']['best']['f1']}% "
            f"vs cos={gb['single_video_cos_dist']['p80']['f1']}/{gb['single_video_cos_dist']['best']['f1']}%",
            flush=True,
        )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2))
    print(f"Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
