#!/usr/bin/env python3
"""D4.4 Phase 0 — Audit & Fix Historical `manip_stage` Gripper Sign Bug.

Background:
  `exp/e34/eval_repr_multidata.py::_classify_kinematic_stage_and_grip` assumed the RLBench
  gripper convention (`+1 = open, -1 = closed`). However, LIBERO (robosuite Panda OSC) uses
  the OPPOSITE convention:
      `a[6] = +1.0` -> CLOSED (object moved rate: 95.4%-96.7%)
      `a[6] = -1.0` -> OPEN   (object moved rate: 6.8%-18.1%)
      `-1 -> +1`    -> GRASP  (mean frame 67.6 Combo / 93.9 Chain)
      `+1 -> -1`    -> RELEASE(mean frame 175.2 Combo / 171.8 Chain)

This module:
  1. Implements the canonical `classify_kinematic_stage_and_grip(..., closed_sign=+1 for LIBERO, -1 for RLBench)`
     plus a 7-class release-separated `manip_stage_7` (splitting `5=release` vs `6=retreat_up`).
  2. Audits the exact confusion matrix between historical (buggy) vs fixed `manip_stage` on
     both LIBERO Chain val (N=6,952) and Combination test (N=5,938).
  3. Re-evaluates `D2 E38-B`, `D4.1-Full`, and `D4.3-Unified` under BOTH historical and fixed
     `manip_stage` so all D4.4 comparisons are 100% apples-to-apples and transparent.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from e34.eval_repr_multidata import _extract_combo_test_3d_kinematics
from exp_d.d2.eval_cl import load_frozen_d2_encoder
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d4.eval_repr import encode_d4_clips, eval_feature_set

from exp_d.d4_4 import BASELINE_REGISTRY, D44_PHASE0_DIR, ensure_dirs

STAGE6_NAMES = (
    "0_approach_down",
    "1_grasp",
    "2_lift_up",
    "3_transport_closed",
    "4_place_down",
    "5_release_or_retreat",
)

STAGE7_NAMES = (
    "0_approach",
    "1_grasp",
    "2_lift_up",
    "3_transport_closed",
    "4_place_down",
    "5_release_open",
    "6_retreat_up",
)


def classify_kinematic_stage_and_grip(
    dpos_xyz: np.ndarray,
    grip_seq: np.ndarray,
    *,
    closed_sign: int = +1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Explicit-polarity kinematic stage & gripper phase classifier.

    Args:
        dpos_xyz   : `(N, L, 3)` EE position deltas.
        grip_seq   : `(N, L)` signed gripper command.
        closed_sign: `+1` for LIBERO (`+1=closed, -1=open`), `-1` for RLBench (`-1=closed, +1=open`).

    Returns:
        - `grip_bin`: `(N,)` 0=closed, 1=open (at clip midpoint; matches semantic docstring!)
        - `grip_phase`: `(N,)` 5-class: 0=open_static, 1=open_move, 2=closing(grasp), 3=closed_move, 4=opening(release)
        - `manip_stage`: `(N,)` 6-class: 0=approach, 1=grasp, 2=lift_up, 3=transport_closed, 4=place_down, 5=release/retreat
        - `manip_stage_7`: `(N,)` 7-class splitting `5=release_open` vs `6=retreat_up`
    """
    assert closed_sign in (-1, +1), f"closed_sign must be -1 or +1, got {closed_sign}"
    # Normalize to canonical open_score where >0 means OPEN and <0 means CLOSED
    open_seq = (-float(closed_sign)) * np.asarray(grip_seq, dtype=np.float32)

    N = len(dpos_xyz)
    net = dpos_xyz.sum(axis=1)  # (N, 3)
    dz = net[:, 2]
    dxy = np.linalg.norm(net[:, :2], axis=-1)
    spd = np.linalg.norm(net, axis=-1)
    spd_med = float(np.median(spd)) if N > 0 else 1e-3

    o_start = open_seq[:, :4].mean(axis=1)
    o_end = open_seq[:, -4:].mean(axis=1)
    o_mid = open_seq[:, 6:10].mean(axis=1)

    grip_bin = (o_mid > 0.0).astype(np.int64)  # 1=open, 0=closed
    closing = (o_start > 0.0) & (o_end < 0.0)  # open -> closed (GRASP)
    opening = (o_start < 0.0) & (o_end > 0.0)  # closed -> open (RELEASE)
    is_closed = (o_mid <= 0.0) & (~closing) & (~opening)

    grip_phase = np.zeros(N, dtype=np.int64)
    grip_phase[(~is_closed) & (spd > 0.35 * spd_med)] = 1
    grip_phase[closing] = 2
    grip_phase[is_closed] = 3
    grip_phase[opening] = 4

    manip_stage = np.zeros(N, dtype=np.int64)
    manip_stage_7 = np.zeros(N, dtype=np.int64)
    for i in range(N):
        if closing[i]:
            manip_stage[i] = 1
            manip_stage_7[i] = 1
        elif opening[i]:
            manip_stage[i] = 5
            manip_stage_7[i] = 5
        elif is_closed[i]:
            if dz[i] > 0.25 * max(dxy[i], 0.3 * spd_med):
                manip_stage[i] = 2
                manip_stage_7[i] = 2
            elif dz[i] < -0.25 * max(dxy[i], 0.3 * spd_med):
                manip_stage[i] = 4
                manip_stage_7[i] = 4
            else:
                manip_stage[i] = 3
                manip_stage_7[i] = 3
        else:
            if dz[i] > 0.25 * max(dxy[i], 0.3 * spd_med):
                manip_stage[i] = 5
                manip_stage_7[i] = 6
            else:
                manip_stage[i] = 0
                manip_stage_7[i] = 0

    return grip_bin, grip_phase, manip_stage, manip_stage_7


def fix_libero_kinematics(kin: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Return a copy of LIBERO kinematics dict with corrected `closed_sign=+1` labels."""
    out = dict(kin)
    a7 = kin["a7_seq"]
    gb, gp, ms6, ms7 = classify_kinematic_stage_and_grip(a7[:, :, :3], a7[:, :, 6], closed_sign=+1)
    out["legacy_grip_bin"] = kin["grip_bin"].astype(np.int64)
    out["legacy_grip_phase"] = kin["grip_phase"].astype(np.int64)
    out["legacy_manip_stage"] = kin["manip_stage"].astype(np.int64)
    out["grip_bin"] = gb
    out["grip_phase"] = gp
    out["manip_stage"] = ms6
    out["manip_stage_7"] = ms7
    return out


def _summarize_stage_audit(name: str, kin_fixed: Dict[str, np.ndarray]) -> Dict[str, Any]:
    leg = kin_fixed["legacy_manip_stage"]
    fix = kin_fixed["manip_stage"]
    fix7 = kin_fixed["manip_stage_7"]
    fr = kin_fixed["fr_arr"].astype(np.float64)
    obj = kin_fixed["obj_motion_12d"]
    obj_spd = np.linalg.norm(obj[:, :3], axis=-1)
    dz = kin_fixed["a7_seq"][:, :, 2].sum(axis=1)

    cm = np.zeros((6, 6), dtype=np.int64)
    for l_i, f_i in zip(leg.tolist(), fix.tolist()):
        cm[l_i, f_i] += 1

    per_stage_fixed = {}
    for k, sname in enumerate(STAGE7_NAMES):
        m = fix7 == k
        n = int(m.sum())
        per_stage_fixed[sname] = {
            "count": n,
            "frac_pct": round(100.0 * n / max(len(fix7), 1), 2),
            "mean_frame": round(float(fr[m].mean()), 1) if n else None,
            "obj_moved_gt1cm_pct": round(100.0 * float((obj_spd[m] > 0.01).mean()), 2) if n else None,
            "mean_dz": round(float(dz[m].mean()), 3) if n else None,
        }

    per_stage_legacy = {}
    for k, sname in enumerate(STAGE6_NAMES):
        m = leg == k
        n = int(m.sum())
        per_stage_legacy[sname] = {
            "count": n,
            "frac_pct": round(100.0 * n / max(len(leg), 1), 2),
            "mean_frame": round(float(fr[m].mean()), 1) if n else None,
            "obj_moved_gt1cm_pct": round(100.0 * float((obj_spd[m] > 0.01).mean()), 2) if n else None,
            "mean_dz": round(float(dz[m].mean()), 3) if n else None,
        }

    agree_pct = round(100.0 * float((leg == fix).mean()), 2)
    return {
        "benchmark": name,
        "n_clips": int(len(fix)),
        "legacy_vs_fixed_exact_agreement_pct": agree_pct,
        "legacy_vs_fixed_confusion_6x6": cm.tolist(),
        "fixed_stage7_stats": per_stage_fixed,
        "legacy_stage6_stats": per_stage_legacy,
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D4.4 Phase 0 manip_stage gripper sign audit")
    p.add_argument("--eval-baselines", action="store_true", help="Also compare legacy vs fixed repr probes on D2/D4.1/D4.3-Unified")
    args = p.parse_args()

    t0 = time.monotonic()
    chain_raw = extract_chain_val_kinematics(max_eps=500, seed=42)
    combo_raw_all = _extract_combo_test_3d_kinematics()
    co_keep = (combo_raw_all["fr_arr"] % 16) == 0
    combo_raw = {k: v[co_keep] for k, v in combo_raw_all.items()}

    chain_fix = fix_libero_kinematics(chain_raw)
    combo_fix = fix_libero_kinematics(combo_raw)

    # Sanity assertions on fixed LIBERO labels
    for nm, kf in (("chain", chain_fix), ("combination", combo_fix)):
        s7 = kf["manip_stage_7"]
        obj_spd = np.linalg.norm(kf["obj_motion_12d"][:, :3], axis=-1)
        fr = kf["fr_arr"]
        # Closed transport (3) must move objects >85%; open approach (0) <25%
        assert float((obj_spd[s7 == 3] > 0.01).mean()) > 0.85, f"{nm}: transport obj_moved too low!"
        assert float((obj_spd[s7 == 0] > 0.01).mean()) < 0.25, f"{nm}: approach obj_moved too high!"
        # Grasp (1) must occur earlier than Release (5)
        assert float(fr[s7 == 1].mean()) < float(fr[s7 == 5].mean()), f"{nm}: grasp mean_fr >= release mean_fr!"

    report: Dict[str, Any] = {
        "convention_verified": {
            "libero": "+1.0 = closed, -1.0 = open; -1->+1 = grasp, +1->-1 = release",
            "rlbench": "+1.0 = open, -1.0 = closed; +1->-1 = grasp, -1->+1 = release",
            "bug_location": "exp/e34/eval_repr_multidata.py::_classify_kinematic_stage_and_grip (lines 121-174) & exp_d/d2/eval_repr.py:339",
            "training_impact": "ZERO — pretraining and downstream BC policy never consume manip_stage",
        },
        "benchmarks": {
            "chain": _summarize_stage_audit("chain", chain_fix),
            "combination": _summarize_stage_audit("combination", combo_fix),
        },
        "repr_impact": {},
    }

    for bm in ("chain", "combination"):
        b = report["benchmarks"][bm]
        print(f"\n=== [{bm}] N={b['n_clips']} | Legacy vs Fixed Agreement = {b['legacy_vs_fixed_exact_agreement_pct']:.2f}% ===")
        print("  Fixed 7-stage physics:")
        for sname, st in b["fixed_stage7_stats"].items():
            print(f"    {sname:20s}: n={st['count']:4d} ({st['frac_pct']:5.1f}%) | fr={st['mean_frame']:5.1f} | obj>1cm={st['obj_moved_gt1cm_pct']:5.1f}% | dz={st['mean_dz']:+.3f}")

    if args.eval_baselines:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        for arm in ("d2_e38b", "d41_full", "d43_unified"):
            ckpt = BASELINE_REGISTRY[arm]["encoder_ckpt"]
            enc = load_frozen_d2_encoder(ckpt, device=device)
            arm_out: Dict[str, Any] = {}
            for bm, kf in (("chain", chain_fix), ("combination", combo_fix)):
                ep_arr = kf["ep_arr"]
                fr_arr = kf["fr_arr"]
                act_flat = kf["a7_seq"].reshape(len(ep_arr), -1).astype(np.float32)
                obj_12d = kf["obj_motion_12d"].astype(np.float32)
                feats = encode_d4_clips(enc, benchmark=bm, ep_arr=ep_arr, fr_arr=fr_arr, device=device)
                res_leg = eval_feature_set(
                    feats["z_op"], ep_arr=ep_arr, act_flat=act_flat, obj_12d=obj_12d,
                    stage=kf["legacy_manip_stage"], grip_bin=kf["legacy_grip_bin"],
                    benchmark=bm, device=device, layout_arr=kf.get("layout_arr"),
                    obj_cat_arr=kf.get("obj_cat_arr"), tid_arr=kf.get("tid_arr"),
                )
                res_fix = eval_feature_set(
                    feats["z_op"], ep_arr=ep_arr, act_flat=act_flat, obj_12d=obj_12d,
                    stage=kf["manip_stage"], grip_bin=kf["grip_bin"],
                    benchmark=bm, device=device, layout_arr=kf.get("layout_arr"),
                    obj_cat_arr=kf.get("obj_cat_arr"), tid_arr=kf.get("tid_arr"),
                )
                arm_out[bm] = {"legacy": res_leg, "fixed": res_fix}
                if bm == "chain":
                    print(
                        f"  [{arm}/chain] StgF1: {res_leg['stage_f1_pct']:.2f}% -> {res_fix['stage_f1_pct']:.2f}% | "
                        f"xSc mAP: {res_leg['xsc_retrieval']['mAP_pct']:.2f}% -> {res_fix['xsc_retrieval']['mAP_pct']:.2f}% | "
                        f"xObj mAP: {res_leg['xobj_retrieval']['mAP_pct']:.2f}% -> {res_fix['xobj_retrieval']['mAP_pct']:.2f}%",
                        flush=True,
                    )
                else:
                    print(
                        f"  [{arm}/combo] StgF1: {res_leg['stage_f1_pct']:.2f}% -> {res_fix['stage_f1_pct']:.2f}% | "
                        f"xTask mAP: {res_leg['xtask_retrieval']['mAP_pct']:.2f}% -> {res_fix['xtask_retrieval']['mAP_pct']:.2f}%",
                        flush=True,
                    )
            report["repr_impact"][arm] = arm_out

    report["elapsed_sec"] = round(time.monotonic() - t0, 1)
    out_path = D44_PHASE0_DIR / "manip_stage_audit.json"
    atomic_write_json(report, out_path)
    print(f"\n[D4.4 StageAudit] Saved {out_path} ({report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
