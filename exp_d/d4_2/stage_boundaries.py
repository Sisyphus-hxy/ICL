#!/usr/bin/env python3
"""D4.2 Unsupervised Visual Stage Boundary Detection & Pseudo-Label Cache Generator.

Strictly video-only — uses ONLY the frozen offline DINOv2 Reg-B/14 4x4 patch cache
`(L_s4, 2, 16, 768)` (Camera 0 = third-person agentview, Camera 1 = wrist/eye-in-hand):
  - ZERO ground-truth actions (zero U95 leakage).
  - ZERO simulator object states or gripper kinematics.
  - ZERO Task IDs or manual stage labels.

Three physically grounded visual cues per stride-4 frame `k`:
  1. Third-person multi-scale trajectory turning (`turn_cam0`):
       `mean_{w in {2,3,4}} [1 - cos(X0[k]-X0[k-w], X0[k+w]-X0[k])]`
       Captures arm/object motion direction reversals & subgoal transitions while naturally
       canceling static background patches (where `Delta X0 ~ 0`).
  2. Wrist-camera multi-scale trajectory turning (`turn_cam1`):
       `mean_{w in {2,3,4}} [1 - cos(X1[k]-X1[k-w], X1[k+w]-X1[k])]`
       Directly captures gripper-object contact lock (approach -> grasp -> lift) and
       release transitions (descend -> place -> open/retract).
  3. Local kinetic stability / deceleration dip (`dwell`):
       `max(0, 1 - v[k] / mean(v[k-3:k+4]))`
       Captures momentary pauses/stabilization at grasp contact, placement, and subgoal completion.

Combined per-episode z-scored boundary score:
  `S[k] = 0.325 * z(turn_cam0) + 0.325 * z(turn_cam1) + 0.350 * z(dwell)`

Peak detection (`z > 0.45`, `min_dist = 5` s4-frames = 1.0s) produces interior stage boundaries
`b_1 < ... < b_M` with calibrated confidences `c_m = sigmoid(1.5 * (S[b_m] - 0.35))`, plus
terminal boundary `L - 1` (`conf = 0.85`).

For every stride-4 clip start `k` in `[0, L - 1]`:
  - `stage_id[k]`     : integer pseudo-stage index `0 .. M` (partitioned by interior boundaries).
  - `k_stage_start[k]`: start index of the 4-frame terminal window `[b*-3, b*-2, b*-1, b*]`
                        arriving INTO the next stage boundary `b* >= k + 8` (so `k_stage_start >= k + 5`,
                        strictly beyond local `t+16` start `k + 4`!).
  - `stage_conf[k]`   : confidence in `[0, 1]` (`0.0` if no valid stage endpoint exists beyond `t+16`;
                        scaled by `0.5` if horizon was clamped at `k + 27`).

Outputs:
  1. `exp_d/d4_2/outputs/stage_pseudo/stage_pseudo_labels.npz`:
       Compact flat arrays indexed by global episode ID `gid` for all train & val episodes (~2 MB).
  2. `exp_d/d4_2/outputs/stage_pseudo/stage_boundary_validation.json`:
       Read-only held-out validation report against ground-truth kinematics on Chain Val (500 eps)
       and Combination Unseen-10 Test (500 eps).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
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

from e5.train import atomic_write_json
from e34.eval_repr_multidata import _extract_combo_test_3d_kinematics
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2.eval_repr import extract_chain_val_kinematics

from exp_d.d4_2 import (
    CHUNK_FRAMES_S4,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    STAGE_MARGIN,
    STAGE_MAX_END_OFFSET,
    STAGE_MAX_PEAKS,
    STAGE_MIN_DIST,
    STAGE_MIN_END_OFFSET,
    STAGE_PSEUDO_CACHE_PATH,
    STAGE_TERMINAL_CONF,
    STAGE_TURN_SCALES,
    STAGE_VALIDATION_PATH,
    STAGE_WEIGHT_DWELL,
    STAGE_WEIGHT_TURN_CAM0,
    STAGE_WEIGHT_TURN_CAM1,
    STAGE_Z_THRESH,
    TEMPORAL_STRIDE_S4,
    ensure_dirs,
)


def _znorm_interior(a: np.ndarray, margin: int = 3) -> np.ndarray:
    L = len(a)
    out = np.full(L, -10.0, dtype=np.float32)
    if L <= 2 * margin + 2:
        return out
    s = a[margin : L - margin]
    sd = float(s.std())
    out[margin : L - margin] = 0.0 if sd < 1e-8 else (s - float(s.mean())) / sd
    return out


def compute_episode_stage_boundaries(
    ep_feats: np.ndarray | torch.Tensor,
    *,
    w_cam0: float = STAGE_WEIGHT_TURN_CAM0,
    w_cam1: float = STAGE_WEIGHT_TURN_CAM1,
    w_dwell: float = STAGE_WEIGHT_DWELL,
    scales: Tuple[int, ...] = STAGE_TURN_SCALES,
    z_thresh: float = STAGE_Z_THRESH,
    min_dist: int = STAGE_MIN_DIST,
    margin: int = STAGE_MARGIN,
    max_peaks: int = STAGE_MAX_PEAKS,
    min_end_offset: int = STAGE_MIN_END_OFFSET,
    max_end_offset: int = STAGE_MAX_END_OFFSET,
    terminal_conf: float = STAGE_TERMINAL_CONF,
) -> Dict[str, Any]:
    """Compute purely visual stage boundaries and per-frame stage-endpoint lookup arrays for one episode.

    Args:
        ep_feats: `(L, 2, 16, 768)` FP16/FP32 DINOv2 stride-4 patches for one episode.
    Returns:
        dict with:
          - `boundary_ks`  : sorted list of interior boundary s4-frame indices
          - `boundary_conf`: corresponding confidence scores in `(0, 1)`
          - `stage_id`     : `(L,)` uint8 pseudo-stage index per s4-frame
          - `k_stage_start`: `(L,)` int16 start index of 4-frame stage-endpoint window
          - `stage_conf`   : `(L,)` float16 confidence weight (`0.0` when no endpoint strictly > t+16)
    """
    if isinstance(ep_feats, np.ndarray):
        xf = torch.from_numpy(np.asarray(ep_feats, dtype=np.float32))
    else:
        xf = ep_feats.detach().float().cpu()
    L = int(xf.shape[0])

    turn_c0 = np.zeros(L, dtype=np.float32)
    turn_c1 = np.zeros(L, dtype=np.float32)
    n_sc = float(len(scales))
    for w in scales:
        if L <= 2 * w + 1:
            continue
        dp = xf[w : L - w] - xf[: L - 2 * w]
        dq = xf[2 * w :] - xf[w : L - w]
        c0 = F.cosine_similarity(dp[:, 0].flatten(1), dq[:, 0].flatten(1), dim=-1, eps=1e-6).numpy()
        c1 = F.cosine_similarity(dp[:, 1].flatten(1), dq[:, 1].flatten(1), dim=-1, eps=1e-6).numpy()
        turn_c0[w : L - w] += (1.0 - c0) / n_sc
        turn_c1[w : L - w] += (1.0 - c1) / n_sc

    # Local kinetic stability / deceleration dip (camera-balanced normalized speed)
    if L >= 2:
        dv0 = torch.norm(xf[1:, 0] - xf[:-1, 0], dim=-1).mean(dim=-1).numpy()
        dv1 = torch.norm(xf[1:, 1] - xf[:-1, 1], dim=-1).mean(dim=-1).numpy()
        dv = 0.5 * (dv0 / max(float(dv0.mean()), 1e-6) + dv1 / max(float(dv1.mean()), 1e-6))
    else:
        dv = np.zeros(max(L - 1, 1), dtype=np.float32)
    vel = np.zeros(L, dtype=np.float32)
    if L >= 3:
        vel[1:-1] = 0.5 * (dv[:-1] + dv[1:])
        vel[0], vel[-1] = dv[0], dv[-1]
    elif L == 2:
        vel[0], vel[1] = dv[0], dv[0]

    dwell = np.zeros(L, dtype=np.float32)
    for k in range(3, L - 3):
        loc_m = float(vel[k - 3 : k + 4].mean())
        dwell[k] = max(0.0, 1.0 - vel[k] / max(loc_m, 1e-5))

    score = (
        float(w_cam0) * _znorm_interior(turn_c0, margin=3)
        + float(w_cam1) * _znorm_interior(turn_c1, margin=3)
        + float(w_dwell) * _znorm_interior(dwell, margin=3)
    )

    # Greedy NMS local peak detection
    cands: List[Tuple[float, int]] = []
    for k in range(margin, L - margin):
        if score[k] > z_thresh and score[k] >= float(np.max(score[max(margin, k - 2) : min(L - margin, k + 3)])):
            if score[k] > score[k - 1] or score[k] > score[k + 1]:
                cands.append((float(score[k]), k))
    cands.sort(reverse=True)

    chosen: List[Tuple[int, float]] = []
    for val, k in cands:
        if all(abs(k - ck) >= min_dist for ck, _ in chosen):
            conf = float(1.0 / (1.0 + np.exp(-1.5 * (val - 0.35))))
            chosen.append((k, conf))
        if len(chosen) >= max_peaks:
            break
    chosen.sort(key=lambda t: t[0])

    b_ks = [c[0] for c in chosen]
    b_cs = [c[1] for c in chosen]

    # Partition frames into pseudo-stages 0 .. len(b_ks)
    ks_all = np.arange(L, dtype=np.int64)
    stage_id = np.searchsorted(np.asarray(b_ks, dtype=np.int64), ks_all, side="right").astype(np.uint8)

    # Map each start frame k to the terminal 4-frame window `[b*-3 .. b*]` of its stage
    # Require `b* >= k + min_end_offset` (default 8 => `k_stage_start = b* - 3 >= k + 5`, strictly > local k+4!)
    b_ext = b_ks + [L - 1]
    c_ext = b_cs + [float(terminal_conf)]

    k_stage_start = np.zeros(L, dtype=np.int16)
    stage_conf = np.zeros(L, dtype=np.float16)

    for k in range(L):
        # Default fallback (masked out with conf=0.0)
        k_fallback = min(k + CHUNK_FRAMES_S4, max(L - 1, 0))
        k_stage_start[k] = k_fallback
        stage_conf[k] = 0.0

        # Find earliest boundary strictly beyond local t+16 horizon
        found_b = -1
        found_c = 0.0
        for bk, bc in zip(b_ext, c_ext):
            if bk >= k + min_end_offset:
                found_b = bk
                found_c = bc
                break
        if found_b < 0:
            continue

        # Clamp excessively long gaps to max_end_offset with halved confidence
        if found_b > k + max_end_offset:
            b_eff = k + max_end_offset
            c_eff = 0.50 * found_c
        else:
            b_eff = found_b
            c_eff = found_c

        ks_st = max(k + CHUNK_FRAMES_S4 + 1, b_eff - (CHUNK_FRAMES_S4 - 1))
        if ks_st <= L - 2:
            k_stage_start[k] = int(ks_st)
            stage_conf[k] = np.float16(c_eff)

    return {
        "boundary_ks": b_ks,
        "boundary_conf": b_cs,
        "stage_id": stage_id,
        "k_stage_start": k_stage_start,
        "stage_conf": stage_conf,
    }


def validate_stage_detector_heldout() -> Dict[str, Any]:
    """Read-only validation of visual stage boundary quality against GT kinematics on Chain Val & Combo Test."""
    t0 = time.monotonic()
    chain_kin = extract_chain_val_kinematics(max_eps=500, seed=42)
    combo_kin_raw = _extract_combo_test_3d_kinematics()
    combo_kin = {k: v[(combo_kin_raw["fr_arr"] % 16) == 0] for k, v in combo_kin_raw.items()}

    report: Dict[str, Any] = {
        "detector": {
            "w_cam0": STAGE_WEIGHT_TURN_CAM0,
            "w_cam1": STAGE_WEIGHT_TURN_CAM1,
            "w_dwell": STAGE_WEIGHT_DWELL,
            "scales": list(STAGE_TURN_SCALES),
            "z_thresh": STAGE_Z_THRESH,
            "min_dist_s4": STAGE_MIN_DIST,
            "margin_s4": STAGE_MARGIN,
            "min_end_offset_s4": STAGE_MIN_END_OFFSET,
            "max_end_offset_s4": STAGE_MAX_END_OFFSET,
            "uses_actions": False,
            "uses_sim_states": False,
            "uses_task_ids": False,
            "uses_manual_labels": False,
        },
        "benchmarks": {},
    }

    for bm, kin in (("chain", chain_kin), ("combination", combo_kin)):
        bm_meta = load_benchmark_metadata_and_actions(bm)
        ep_base = int(bm_meta["ep_id_base"])
        idx = P4x4ShardIndex(
            p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
            s4_cache_dir=DINOV2_S4_CACHE_DIR,
            benchmark=bm,
        )
        ep_arr, fr_arr = kin["ep_arr"], kin["fr_arr"]
        st_arr, gr_arr = kin["manip_stage"], kin["grip_bin"]
        uniq = np.unique(ep_arr)
        s4_feats, loc = idx.load_episodes_to_gpu([ep_base + int(e) for e in uniq], device=torch.device("cpu"))

        tp = fp = fn = 0
        tp_g = fp_g = fn_g = 0
        # Confidence-bucket calibration: [0.5, 0.65), [0.65, 0.75), [0.75, 1.0]
        buckets = {"low_0.50_0.65": [0, 0], "mid_0.65_0.75": [0, 0], "high_0.75_1.00": [0, 0]}
        tp_hi = fp_hi = 0
        dists: List[int] = []
        n_pks: List[int] = []
        horizons: List[int] = []
        valid_fracs: List[float] = []
        diff_tot = diff_ok = same_tot = same_ok = 0

        for e in uniq:
            m = ep_arr == e
            frs = fr_arr[m]
            order = np.argsort(frs)
            frs, st, gr = frs[order], st_arr[m][order], gr_arr[m][order]
            k_ch = frs // TEMPORAL_STRIDE_S4
            st_chg = [int(k_ch[i]) for i in range(1, len(st)) if st[i] != st[i - 1]]
            gr_chg = [int(k_ch[i]) for i in range(1, len(gr)) if gr[i] != gr[i - 1]]

            o, ln = loc[ep_base + int(e)]
            res = compute_episode_stage_boundaries(s4_feats[o : o + ln])
            b_ks = res["boundary_ks"]
            b_cs = res["boundary_conf"]
            n_pks.append(len(b_ks))

            used = set()
            for kp, cp in zip(b_ks, b_cs):
                hit = False
                if st_chg:
                    bi = int(np.argmin([abs(kp - g) for g in st_chg]))
                    d = abs(kp - st_chg[bi])
                    dists.append(d)
                    if d <= 4 and bi not in used:
                        hit = True
                        used.add(bi)
                if hit:
                    tp += 1
                    if cp >= 0.70:
                        tp_hi += 1
                else:
                    fp += 1
                    if cp >= 0.70:
                        fp_hi += 1
                bname = (
                    "low_0.50_0.65"
                    if cp < 0.65
                    else ("mid_0.65_0.75" if cp < 0.75 else "high_0.75_1.00")
                )
                buckets[bname][0 if hit else 1] += 1
            fn += max(0, len(st_chg) - len(used))

            used_g = set()
            for kp in b_ks:
                if gr_chg:
                    bi = int(np.argmin([abs(kp - g) for g in gr_chg]))
                    if abs(kp - gr_chg[bi]) <= 3 and bi not in used_g:
                        tp_g += 1
                        used_g.add(bi)
                    else:
                        fp_g += 1
                else:
                    fp_g += 1
            fn_g += max(0, len(gr_chg) - len(used_g))

            # Stage endpoint horizon stats over valid training clip starts `[0 .. ln - 5]`
            max_curr = max(ln - CHUNK_FRAMES_S4 - 1, 0)
            ks_tr = np.arange(max_curr + 1, dtype=np.int64)
            cf_tr = res["stage_conf"][ks_tr].astype(np.float32)
            v_mask = cf_tr > 0.0
            valid_fracs.append(float(v_mask.mean()))
            if v_mask.any():
                hs = res["k_stage_start"][ks_tr[v_mask]].astype(np.int64) - ks_tr[v_mask]
                horizons.extend(hs.tolist())

            ps_ids = res["stage_id"][np.minimum(k_ch, ln - 1)]
            for i in range(len(k_ch)):
                for j in range(i + 1, len(k_ch)):
                    if ps_ids[i] != ps_ids[j]:
                        diff_tot += 1
                        if st[i] != st[j]:
                            diff_ok += 1
                    else:
                        same_tot += 1
                        if st[i] == st[j]:
                            same_ok += 1

        P = tp / max(tp + fp, 1)
        R = tp / max(tp + fn, 1)
        F1 = 2 * P * R / max(P + R, 1e-8)
        P_hi = tp_hi / max(tp_hi + fp_hi, 1)
        Rg = tp_g / max(tp_g + fn_g, 1)
        h_arr = np.asarray(horizons, dtype=np.float32)

        report["benchmarks"][bm] = {
            "n_episodes": int(len(uniq)),
            "mean_interior_boundaries_per_ep": round(float(np.mean(n_pks)), 3),
            "gt_stage_precision_tol4s4": round(float(P), 4),
            "gt_stage_recall_tol4s4": round(float(R), 4),
            "gt_stage_f1_tol4s4": round(float(F1), 4),
            "high_conf_precision_ge070": round(float(P_hi), 4),
            "median_boundary_err_s4": round(float(np.median(dists)) if dists else -1.0, 2),
            "gt_grip_transition_recall_tol3s4": round(float(Rg), 4),
            "diff_pseudo_stage_gt_diff_purity": round(float(diff_ok / max(diff_tot, 1)), 4),
            "same_pseudo_stage_gt_same_purity": round(float(same_ok / max(same_tot, 1)), 4),
            "valid_stage_target_clip_frac": round(float(np.mean(valid_fracs)), 4),
            "stage_horizon_s4_mean": round(float(h_arr.mean()) if len(h_arr) else 0.0, 2),
            "stage_horizon_s4_median": round(float(np.median(h_arr)) if len(h_arr) else 0.0, 2),
            "stage_horizon_s4_p90": round(float(np.percentile(h_arr, 90)) if len(h_arr) else 0.0, 2),
            "confidence_bucket_precision": {
                k: {
                    "n": int(v[0] + v[1]),
                    "precision": round(float(v[0] / max(v[0] + v[1], 1)), 4),
                }
                for k, v in buckets.items()
            },
        }
        r = report["benchmarks"][bm]
        print(
            f"[StageVal:{bm}] N={r['n_episodes']} | bnd/ep={r['mean_interior_boundaries_per_ep']:.2f} | "
            f"Stg P={r['gt_stage_precision_tol4s4']:.3f} R={r['gt_stage_recall_tol4s4']:.3f} "
            f"F1={r['gt_stage_f1_tol4s4']:.3f} (hiP>=0.7: {r['high_conf_precision_ge070']:.3f}, med={r['median_boundary_err_s4']:.1f}s4) | "
            f"GripR={r['gt_grip_transition_recall_tol3s4']:.3f} | DiffPur={r['diff_pseudo_stage_gt_diff_purity']:.3f} | "
            f"valid={r['valid_stage_target_clip_frac']*100:.1f}% hor_med={r['stage_horizon_s4_median']:.1f}s4",
            flush=True,
        )

    report["elapsed_sec"] = round(time.monotonic() - t0, 2)
    atomic_write_json(report, STAGE_VALIDATION_PATH)
    print(f"[StageVal] Saved {STAGE_VALIDATION_PATH}", flush=True)
    return report


def build_stage_pseudo_label_cache(
    *,
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
    out_path: Path = STAGE_PSEUDO_CACHE_PATH,
) -> Dict[str, Any]:
    """Generate compact stage pseudo-label cache for ALL train + val episodes (sequential shard scan)."""
    t0 = time.monotonic()
    recs: Dict[int, Dict[str, Any]] = {}
    for bm in ("chain", "combination"):
        idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, s4_cache_dir=s4_cache_dir, benchmark=bm)
        for gid, rec in idx.records_by_gid.items():
            if rec["split"] in ("train", "val") and int(rec["length"]) >= CHUNK_FRAMES_S4 + 1:
                recs[int(gid)] = rec

    ordered_gids = sorted(
        recs.keys(),
        key=lambda g: (recs[g]["patches_file"], int(recs[g]["offset"])),
    )
    total_frames = sum(int(recs[g]["length"]) for g in ordered_gids)
    n_eps = len(ordered_gids)
    print(
        f"[StageCache] Detecting visual stage boundaries for {n_eps:,} train+val eps "
        f"({total_frames:,} s4-frames)...",
        flush=True,
    )

    ep_gids = np.empty(n_eps, dtype=np.int64)
    ep_offs = np.empty(n_eps, dtype=np.int64)
    ep_lens = np.empty(n_eps, dtype=np.int32)
    ep_n_bnd = np.empty(n_eps, dtype=np.uint8)

    stage_id_all = np.empty(total_frames, dtype=np.uint8)
    k_stage_start_all = np.empty(total_frames, dtype=np.int16)
    stage_conf_all = np.empty(total_frames, dtype=np.float16)

    by_shard: Dict[str, List[int]] = defaultdict(list)
    for g in ordered_gids:
        by_shard[recs[g]["patches_file"]].append(g)

    cur_ep = 0
    cur_f = 0
    for s_i, pf in enumerate(sorted(by_shard.keys()), start=1):
        sgids = by_shard[pf]
        mm = np.load(p4x4_cache_dir / pf, mmap_mode="r")
        # Read contiguous runs sequentially into CPU RAM for fast streaming
        i = 0
        n_g = len(sgids)
        while i < n_g:
            g0 = sgids[i]
            r_off = int(recs[g0]["offset"])
            r_end = r_off + int(recs[g0]["length"])
            run_gs = [g0]
            i += 1
            while i < n_g:
                gn = sgids[i]
                n_off = int(recs[gn]["offset"])
                n_len = int(recs[gn]["length"])
                if n_off == r_end and (n_off + n_len - r_off) <= 4096:
                    r_end = n_off + n_len
                    run_gs.append(gn)
                    i += 1
                else:
                    break
            block = np.array(mm[r_off:r_end], dtype=np.float16, copy=True)
            b_cur = 0
            for rg in run_gs:
                ln = int(recs[rg]["length"])
                ep_x = block[b_cur : b_cur + ln]
                b_cur += ln
                res = compute_episode_stage_boundaries(ep_x)
                ep_gids[cur_ep] = rg
                ep_offs[cur_ep] = cur_f
                ep_lens[cur_ep] = ln
                ep_n_bnd[cur_ep] = min(len(res["boundary_ks"]), 255)
                stage_id_all[cur_f : cur_f + ln] = res["stage_id"]
                k_stage_start_all[cur_f : cur_f + ln] = res["k_stage_start"]
                stage_conf_all[cur_f : cur_f + ln] = res["stage_conf"]
                cur_ep += 1
                cur_f += ln
            del block
        del mm
        if s_i % 5 == 0 or s_i == len(by_shard):
            print(
                f"[StageCache] Shard {s_i}/{len(by_shard)} | eps={cur_ep:,}/{n_eps:,} "
                f"({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    assert cur_ep == n_eps and cur_f == total_frames
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_path,
        ep_gids=ep_gids,
        ep_offs=ep_offs,
        ep_lens=ep_lens,
        ep_n_bnd=ep_n_bnd,
        stage_id=stage_id_all,
        k_stage_start=k_stage_start_all,
        stage_conf=stage_conf_all,
    )
    tmp_path.replace(out_path)

    valid_mask = stage_conf_all.astype(np.float32) > 0.0
    dt = time.monotonic() - t0
    size_mb = out_path.stat().st_size / 1e6
    stats = {
        "n_episodes": int(n_eps),
        "total_frames": int(total_frames),
        "mean_boundaries_per_ep": round(float(ep_n_bnd.mean()), 3),
        "valid_stage_frame_frac": round(float(valid_mask.mean()), 4),
        "mean_valid_conf": round(float(stage_conf_all[valid_mask].astype(np.float32).mean()), 4),
        "cache_size_mb": round(size_mb, 3),
        "elapsed_sec": round(dt, 1),
    }
    print(f"[StageCache] Saved {out_path} ({size_mb:.2f} MB) in {dt:.1f}s | {stats}", flush=True)
    return stats


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--skip-build", action="store_true")
    args = p.parse_args()
    if not args.skip_val:
        validate_stage_detector_heldout()
    if not args.skip_build:
        build_stage_pseudo_label_cache()


if __name__ == "__main__":
    main()
