#!/usr/bin/env python3
"""Refined, Physically-Audited P0 Combination Placement Failure Attribution & Full Summary.

Reads the 480 saved MuJoCo rollout telemetry records (`4 models x 120 stratified episodes`:
`d41_full`, `d43_unified`, `d3_cell_reuse`, `d43_dino`) and computes a clean, physically
exact 6-way mutually-exclusive breakdown of `wp` (`grasped_wrong_place_or_drop`) without
false-positive contact triggers:

  1. `wrong_target_approach`     (错误目标趋近):
       - Either transported away from true goal (`min_d_goal_xy > r_near` & `d_rel > 0.14m`)
         toward a wrong container (`d_dist < 0.11m`) or intentionally released far from goal (`> 0.15m`);
       - OR placed directly onto an adjacent wrong container (e.g., ramekin next to target bowl:
         `d_dist < 0.055m`, `d_dist < 0.55 * d_goal_at_rel_xy`, and `d_goal_at_rel_xy > 0.055m`)!
  2. `drop_in_transit`           (搬运掉落):
       - Never cleanly lifted (`not ever_cleanly_grasped`, i.e., nudged >5cm / slipped on grasp),
       - OR slipped out of closed gripper (`slipped_while_closed`) before reaching goal (`min_d_goal_xy > r_tight`),
       - OR released/dropped mid-transit far from goal (`min_d_goal_xy > r_near`) without approaching a wrong target.
  3. `timeout_stall`             (超时):
       - Reached `MAX_STEPS=550` while still holding the bowl or never completing release (`still_held_at_end` or `t_release < 0`).
  4. `release_or_collision_fail` (松爪/碰撞失败):
       - Reached the correct goal vicinity (`min_d_goal_xy <= r_near`), NOT placed onto a closer distractor,
         AND experienced a physical release/collision failure:
           * knocked/displaced the movable goal container (`max_goal_disp_m > 0.035m`), OR
           * tipped/flipped bowl (`final_bowl_up_z < 0.75`), OR
           * bounced/rolled off the goal rim (`final_d_goal_xy - min_d_goal_xy > 0.035m`), OR
           * released from excessive height (`z_excess_at_rel_m > 0.095m`), OR
           * released right over the goal center (`d_goal_at_rel_xy <= 0.045m`) yet failed `check_ontop`
             (unstable rim perch / gripper snag on release).
  5. `near_goal_offset`          (正确目标附近放置偏移):
       - Reached the correct goal vicinity (`min_d_goal_xy <= r_near`), intentionally released upright
         without knock-away/bounce/high-drop, yet released with a local lateral placement offset
         (`0.045m < d_goal_at_rel_xy <= r_near`, sitting cleanly beside or on the outer edge of the goal).
  6. `undetermined`              (无法判断):
       - Any residual case not matching 1–5.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d4_3_1 import D431_P0_PLACE_DIR, D431_P1_READER_DIR, MODEL_REGISTRY

SUBCATS = (
    "wrong_target_approach",
    "drop_in_transit",
    "near_goal_offset",
    "release_or_collision_fail",
    "timeout_stall",
    "undetermined",
)


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)


def refine_wp_subcat(r: Dict[str, Any]) -> Tuple[str, str]:
    """Return `(wp_subcat, fine_reason)` for one rollout row."""
    if r["success"]:
        return "success", "success"
    if r["failure_type"] != "grasped_wrong_place_or_drop":
        return r["failure_type"], r["failure_type"]

    goal = str(r["goal_entity"])
    is_wide = any(k in goal for k in ("plate", "wooden_cabinet", "flat_stove", "table_center", "between_plate"))
    r_tight = 0.105 if is_wide else 0.085
    r_near = 0.155 if is_wide else 0.135

    ever_g = bool(r["ever_cleanly_grasped"])
    t_rel = int(r["t_release"])
    i_rel = bool(r["intentional_release"])
    slip = bool(r["slipped_while_closed"])
    h_end = bool(r["still_held_at_end"])
    steps = int(r["steps"])
    min_xy = float(r["min_d_goal_xy_m"])
    rel_xy = float(r["d_goal_at_release_xy_m"])
    fin_xy = float(r["final_d_goal_xy_m"])
    z_exc = float(r["z_excess_at_rel_m"])
    g_disp = float(r["max_goal_disp_m"])
    up_z = float(r["final_bowl_up_z"])
    dist_xy = r["nearest_distractor_xy_m"]
    dist_gain = float(r["nearest_distractor_gain_m"])
    dist_name = str(r["nearest_distractor_name"])

    # 1. Timeout: hit max steps while never releasing / still holding
    if steps >= 550 and (h_end or t_rel < 0):
        return "timeout_stall", "still_held_at_timeout"

    # 2. Drop in transit / grasp slip before reaching goal
    if not ever_g:
        return "drop_in_transit", "grasp_slip_never_lifted"
    if slip and min_xy > r_tight:
        return "drop_in_transit", "slipped_while_closed_in_transit"

    # 3. Wrong target approach:
    #    (a) Placed directly on an adjacent wrong container far from start (`dist_gain > 0.20m`,
    #        excluding merely flying over a container adjacent to the initial grasp position!)
    if (
        dist_xy is not None
        and float(dist_xy) < 0.055
        and dist_gain > 0.20
        and float(dist_xy) < 0.55 * rel_xy
        and rel_xy > 0.055
    ):
        return "wrong_target_approach", f"adjacent_wrong_container:{dist_name}"
    #    (b) Carried to a distant wrong container or intentionally released far from goal
    if (min_xy > r_near and dist_xy is not None and float(dist_xy) < 0.11 and float(dist_xy) + 0.03 < min_xy) or (
        i_rel and min_xy > r_near and rel_xy > r_near
    ):
        return "wrong_target_approach", f"far_wrong_target:{dist_name or 'table'}"

    # 4. Mid-transit unintentional drop far from goal
    if min_xy > r_near:
        return "drop_in_transit", "dropped_mid_transit"

    # 5. Reached correct goal vicinity (`min_xy <= r_near`):
    #    Distinguish physical release/collision failure vs clean local lateral placement offset!
    knocked_goal = g_disp > 0.035
    tipped = up_z < 0.75
    bounced = (fin_xy - min_xy) > 0.035
    high_drop = i_rel and (z_exc > 0.095)
    direct_center_snag = (rel_xy <= 0.045) or (min_xy <= 0.040 and rel_xy > 0.065)

    if knocked_goal:
        return "release_or_collision_fail", "knocked_goal_container"
    if tipped:
        return "release_or_collision_fail", "bowl_tipped_on_rim"
    if bounced:
        return "release_or_collision_fail", "bounced_or_rolled_off_rim"
    if high_drop:
        return "release_or_collision_fail", "released_too_high"
    if direct_center_snag:
        return "release_or_collision_fail", "center_release_rim_perch_or_snag"

    if i_rel and rel_xy <= r_near:
        return "near_goal_offset", "clean_lateral_offset_near_goal"

    return "undetermined", "residual"


def main() -> None:
    models = ["d41_full", "d43_unified", "d3_cell_reuse", "d43_dino"]
    out: Dict[str, Any] = {"models": {}}

    print("=== REFINED P0 PLACEMENT PHYSICAL ATTRIBUTION (N=120/model, 480 total) ===")
    for mk in models:
        rows = json.loads((D431_P0_PLACE_DIR / mk / "episodes_all.json").read_text())
        # Also pull full-1000 stats from official CSV
        full_c = Counter()
        for proto in ("default", "shifted"):
            p_csv = MODEL_REGISTRY[mk]["eval_combo_dir"] / proto / "rollout_results.csv"
            with open(p_csv) as f:
                for rr in csv.DictReader(f):
                    full_c[rr["failure_type"]] += 1

        reason_c = Counter()
        subcat_c = Counter()
        wp_rows = []
        succ_rows = []
        for r in rows:
            sc, reason = refine_wp_subcat(r)
            r["wp_subcat_refined"] = sc
            r["wp_reason_refined"] = reason
            if r["success"]:
                succ_rows.append(r)
            elif r["failure_type"] == "grasped_wrong_place_or_drop":
                wp_rows.append(r)
                subcat_c[sc] += 1
                reason_c[reason] += 1

        N = len(rows)
        n_s = len(succ_rows)
        n_wp = len(wp_rows)
        n_wb = sum(1 for r in rows if r["failure_type"] == "wrong_bowl_grasped")
        n_ng = sum(1 for r in rows if r["failure_type"] == "never_grasped_approach_fail")
        n_grasp = n_s + n_wp
        cond_sr = 100.0 * n_s / max(n_grasp, 1)
        cond_ci = wilson_ci(n_s, n_grasp)
        full_cond_sr = 100.0 * full_c["success"] / max(full_c["success"] + full_c["grasped_wrong_place_or_drop"], 1)
        full_cond_ci = wilson_ci(full_c["success"], full_c["success"] + full_c["grasped_wrong_place_or_drop"])

        def _dstat(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
            if not sub:
                return {"n": 0}
            mxy = np.array([r["min_d_goal_xy_m"] for r in sub])
            rxy = np.array([r["d_goal_at_release_xy_m"] for r in sub])
            m3d = np.array([r["min_d_goal_3d_m"] for r in sub])
            r3d = np.array([r["d_goal_at_release_3d_m"] for r in sub])
            return {
                "n": len(sub),
                "min_xy_mean": round(float(mxy.mean()), 4),
                "min_xy_med": round(float(np.median(mxy)), 4),
                "rel_xy_mean": round(float(rxy.mean()), 4),
                "rel_xy_med": round(float(np.median(rxy)), 4),
                "min_3d_mean": round(float(m3d.mean()), 4),
                "rel_3d_mean": round(float(r3d.mean()), 4),
            }

        # Split bowl-in-bowl (3 tasks, 36 eps) vs non-bowl-in-bowl (7 tasks, 84 eps)
        split_bib = {}
        for lbl, flag in (("bowl_in_bowl", True), ("non_bowl_in_bowl", False)):
            sub_all = [r for r in rows if bool(r["is_bowl_in_bowl"]) == flag]
            sub_wp = [r for r in sub_all if r["failure_type"] == "grasped_wrong_place_or_drop"]
            ns0 = sum(1 for r in sub_all if r["success"])
            sc0 = Counter(r["wp_subcat_refined"] for r in sub_wp)
            split_bib[lbl] = {
                "n": len(sub_all),
                "succ": ns0,
                "wp": len(sub_wp),
                "cond_sr_pct": round(100.0 * ns0 / max(ns0 + len(sub_wp), 1), 2),
                "subcats": {k: int(sc0[k]) for k in SUBCATS},
            }

        wp_bk = {}
        for sc in SUBCATS:
            cnt = int(subcat_c[sc])
            wp_bk[sc] = {
                "count": cnt,
                "pct_of_wp": round(100.0 * cnt / max(n_wp, 1), 2),
                "ci95_of_wp": list(wilson_ci(cnt, n_wp)),
                "pct_of_all": round(100.0 * cnt / max(N, 1), 2),
            }

        # Aggregate "local execution near true goal" = near_goal_offset + release_or_collision_fail
        n_local = subcat_c["near_goal_offset"] + subcat_c["release_or_collision_fail"]
        n_wrong = subcat_c["wrong_target_approach"]

        out["models"][mk] = {
            "label": MODEL_REGISTRY[mk]["label"],
            "full_1000": {
                "sr_pct": round(full_c["success"] / 10.0, 2),
                "wp": int(full_c["grasped_wrong_place_or_drop"]),
                "wb": int(full_c["wrong_bowl_grasped"]),
                "ng": int(full_c["never_grasped_approach_fail"]),
                "cond_sr_pct": round(full_cond_sr, 2),
                "cond_sr_ci95": list(full_cond_ci),
            },
            "subsample_120": {
                "n": N, "succ": n_s, "wp": n_wp, "wb": n_wb, "ng": n_ng,
                "sr_pct": round(100.0 * n_s / N, 2),
                "cond_sr_pct": round(cond_sr, 2),
                "cond_sr_ci95": list(cond_ci),
            },
            "wp_breakdown_refined": wp_bk,
            "local_exec_share_of_wp_pct": round(100.0 * n_local / max(n_wp, 1), 2),
            "local_exec_ci95": list(wilson_ci(n_local, n_wp)),
            "wrong_target_share_of_wp_pct": round(100.0 * n_wrong / max(n_wp, 1), 2),
            "wrong_target_ci95": list(wilson_ci(n_wrong, n_wp)),
            "fine_reasons": dict(reason_c.most_common()),
            "distances": {
                "success": _dstat(succ_rows),
                "wp_all": _dstat(wp_rows),
                "by_subcat": {sc: _dstat([r for r in wp_rows if r["wp_subcat_refined"] == sc]) for sc in SUBCATS},
            },
            "split_bowl_in_bowl": split_bib,
        }

        print(
            f"\n[{MODEL_REGISTRY[mk]['label']:12s}] Full1000 condSR={full_cond_sr:.1f}% | Sub120: succ={n_s} wp={n_wp} wb={n_wb} ng={n_ng} condSR={cond_sr:.1f}% [{cond_ci[0]:.1f},{cond_ci[1]:.1f}]"
        )
        print(
            f"  wp={n_wp}: wrong_tgt={subcat_c['wrong_target_approach']} ({wp_bk['wrong_target_approach']['pct_of_wp']:.1f}%), "
            f"drop={subcat_c['drop_in_transit']} ({wp_bk['drop_in_transit']['pct_of_wp']:.1f}%), "
            f"near_offset={subcat_c['near_goal_offset']} ({wp_bk['near_goal_offset']['pct_of_wp']:.1f}%), "
            f"rel_col={subcat_c['release_or_collision_fail']} ({wp_bk['release_or_collision_fail']['pct_of_wp']:.1f}%), "
            f"timeout={subcat_c['timeout_stall']} ({wp_bk['timeout_stall']['pct_of_wp']:.1f}%), "
            f"undet={subcat_c['undetermined']}"
        )
        print(
            f"  => Local-near-goal (offset+rel_col): {n_local}/{n_wp} = {100*n_local/max(n_wp,1):.1f}% | "
            f"Succ minXY={_dstat(succ_rows)['min_xy_mean']*100:.1f}cm relXY={_dstat(succ_rows)['rel_xy_mean']*100:.1f}cm | "
            f"WP minXY={_dstat(wp_rows)['min_xy_mean']*100:.1f}cm relXY={_dstat(wp_rows)['rel_xy_mean']*100:.1f}cm"
        )
        print(f"  => Reasons: {dict(reason_c.most_common())}")
        print(f"  => Bowl-in-Bowl (n=36): {split_bib['bowl_in_bowl']} | Non-BiB (n=84): {split_bib['non_bowl_in_bowl']}")

    atomic_write_json(out, D431_P0_PLACE_DIR / "placement_refined_summary.json")

    # Also print full 4-layer Reader Addressing table
    r_path = D431_P1_READER_DIR / "reader_addressing_summary.json"
    if r_path.is_file():
        rd = json.loads(r_path.read_text())
        print("\n=== P1 READER ADDRESSING ACROSS ALL 4 LAYERS (L0..L3 & L_mean) ===")
        for mk in models:
            if mk not in rd["models"]:
                continue
            m = rd["models"][mk]
            print(f"\n[{m['label']}] n_grasped={m['n_grasped_episodes']} (succ={m['success']['n_episodes']}, wp={m['wp_fail']['n_episodes']})")
            rb = m["all_grasped"]["mean_rand_baselines"]
            print(f"  Random baselines: stage={rb['stage']:.3f}, src_ag={rb['src_ag']:.4f}, goal_ag={rb['goal_ag']:.4f}, sg_ag={rb['sg_ag']:.4f}")
            for lk in ("L0", "L1", "L2", "L3", "L_mean"):
                la = m["all_grasped"]["layers"][lk]
                ls = m["success"]["layers"][lk]
                lw = m["wp_fail"]["layers"][lk]
                print(
                    f"  {lk:6s} | sink={la['sink_mass']['mean']:.4f} agShare={la['ag_cam_share']['mean']:.3f} | "
                    f"Stage={la['stage_mass']['mean']:.3f} ({la['stage_lift']['mean']:.2f}x; S={ls['stage_lift']['mean']:.2f} vs WP={lw['stage_lift']['mean']:.2f}) | "
                    f"SrcAg={la['src_ag_mass']['mean']:.3f} ({la['src_ag_lift']['mean']:.2f}x) | "
                    f"GoalAg={la['goal_ag_mass']['mean']:.3f} ({la['goal_ag_lift']['mean']:.2f}x; S={ls['goal_ag_lift']['mean']:.2f} vs WP={lw['goal_ag_lift']['mean']:.2f}) | "
                    f"Stg∩GolAg={la['sg_ag_mass']['mean']:.3f} ({la['sg_ag_lift']['mean']:.2f}x; S={ls['sg_ag_lift']['mean']:.2f} vs WP={lw['sg_ag_lift']['mean']:.2f})"
                )


if __name__ == "__main__":
    main()
