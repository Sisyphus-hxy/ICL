#!/usr/bin/env python3
"""D4.4 Combination 120-Episode Stratified Physical Rollout & Refined 6-Way `wp` Breakdown.

Cleanly reuses D4.3.1's exact MuJoCo physical rollout telemetry (`diag_p0_placement_rollout.py`)
and refined 6-way mutually-exclusive `wp` classifier (`analyze_p0_placement.py::refine_wp_subcat`)
for `d44_arm_a` and `d44_arm_b` without modifying `exp_d/d4_3_1/`.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
import exp_d.d4_3_1 as d431_pkg
import exp_d.d4_3_1.diag_p0_placement_rollout as d431_roll
from exp_d.d4_3_1.analyze_p0_placement import SUBCATS, refine_wp_subcat, wilson_ci

from exp_d.d4_4 import (
    D44_DIAG_DIR,
    DEFAULT_SEED,
    VARIANT_SPECS,
    ensure_dirs,
    variant_eval_dir,
    variant_policy_dir,
    variant_pretrain_dir,
)


def _register_d44_models(seed: int = DEFAULT_SEED) -> Path:
    out_root = D44_DIAG_DIR / "wp_breakdown"
    out_root.mkdir(parents=True, exist_ok=True)
    for v, spec in VARIANT_SPECS.items():
        entry = {
            "label": spec["label"],
            "family": "d2",
            "encoder_ckpt": variant_pretrain_dir(v, seed) / "encoder_ema.pt",
            "combo_policy_ckpt": variant_policy_dir(v, "combination", seed) / "best.pt",
            "chunk_cache": variant_pretrain_dir(v, seed) / "chunk_cache_32x768.pt",
            "eval_combo_dir": variant_eval_dir(v, "combination", seed),
            "corr_cfg": {"mode": "fixed"},
        }
        d431_pkg.MODEL_REGISTRY[v] = entry
        d431_roll.MODEL_REGISTRY[v] = entry
    d431_pkg.D431_P0_PLACE_DIR = out_root
    d431_roll.D431_P0_PLACE_DIR = out_root
    # Redirect server/client subprocess spawning to this wrapper script so D4.4 models stay registered!
    d431_roll.__file__ = str(Path(__file__).resolve())
    return out_root


def summarize_refined_wp(model_key: str, out_root: Path) -> Dict[str, Any]:
    rows_path = out_root / model_key / "episodes_all.json"
    rows = json.loads(rows_path.read_text())
    N = len(rows)
    n_succ = sum(1 for r in rows if r["success"])
    n_wp = sum(1 for r in rows if (not r["success"]) and r["failure_type"] == "grasped_wrong_place_or_drop")
    n_wb = sum(1 for r in rows if (not r["success"]) and r["failure_type"] == "wrong_bowl_grasped")
    n_ng = sum(1 for r in rows if (not r["success"]) and r["failure_type"] == "never_grasped_approach_fail")
    n_grasped = N - n_ng

    sub_c = Counter()
    reason_c = Counter()
    wp_rows = []
    bib_s, bib_g, nbib_s, nbib_g = 0, 0, 0, 0
    for r in rows:
        is_bib = ("bowl" in str(r["goal_entity"]).lower())
        grasped = r["failure_type"] != "never_grasped_approach_fail"
        if is_bib:
            bib_g += int(grasped)
            bib_s += int(r["success"])
        else:
            nbib_g += int(grasped)
            nbib_s += int(r["success"])
        if (not r["success"]) and r["failure_type"] == "grasped_wrong_place_or_drop":
            sc, fr = refine_wp_subcat(r)
            sub_c[sc] += 1
            reason_c[fr] += 1
            wp_rows.append((r, sc, fr))

    loc_exec = sub_c["near_goal_offset"] + sub_c["release_or_collision_fail"]
    wp_bd = {
        sc: {
            "count": int(sub_c[sc]),
            "pct_of_wp": round(100.0 * sub_c[sc] / max(n_wp, 1), 2),
        }
        for sc in SUBCATS
    }
    res = {
        "model": model_key,
        "n_episodes": N,
        "sr_pct": round(100.0 * n_succ / max(N, 1), 2),
        "cond_sr_pct": round(100.0 * n_succ / max(n_grasped, 1), 2),
        "cond_sr_ci95": list(wilson_ci(n_succ, n_grasped)),
        "counts": {"succ": n_succ, "wp": n_wp, "wb": n_wb, "ng": n_ng, "grasped": n_grasped},
        "bowl_in_bowl_cond_sr_pct": round(100.0 * bib_s / max(bib_g, 1), 2),
        "bowl_in_bowl_counts": {"succ": bib_s, "grasped": bib_g},
        "non_bowl_in_bowl_cond_sr_pct": round(100.0 * nbib_s / max(nbib_g, 1), 2),
        "non_bowl_in_bowl_counts": {"succ": nbib_s, "grasped": nbib_g},
        "wp_breakdown_refined": wp_bd,
        "local_exec_count": int(loc_exec),
        "local_exec_pct_of_wp": round(100.0 * loc_exec / max(n_wp, 1), 2),
        "local_exec_ci95": list(wilson_ci(loc_exec, n_wp)),
        "wp_fine_reasons": dict(reason_c.most_common()),
        "wp_minxy_le_10cm_pct": round(
            100.0 * sum(1 for r, _, _ in wp_rows if float(r["min_d_goal_xy_m"]) <= 0.10) / max(n_wp, 1), 2
        ),
    }
    atomic_write_json(res, out_root / model_key / "wp_refined_summary.json")
    return res


def main() -> None:
    ensure_dirs()
    out_root = _register_d44_models(DEFAULT_SEED)
    # Run D4.3.1's exact CLI (eval / server / client)
    d431_roll.main()
    # If this was the parent `--role eval` invocation, also compute refined wp summary!
    if "--role" in sys.argv:
        r_idx = sys.argv.index("--role")
        if r_idx + 1 < len(sys.argv) and sys.argv[r_idx + 1] == "eval" and "--model" in sys.argv:
            m_key = sys.argv[sys.argv.index("--model") + 1]
            res = summarize_refined_wp(m_key, out_root)
            wb = res["wp_breakdown_refined"]
            print(
                f"[D4.4 RefinedWP:{m_key}] N={res['n_episodes']} SR={res['sr_pct']}% condSR={res['cond_sr_pct']}% | "
                f"wp={res['counts']['wp']}: wrong_tgt={wb['wrong_target_approach']['count']} "
                f"drop={wb['drop_in_transit']['count']} offset={wb['near_goal_offset']['count']} "
                f"rel_col={wb['release_or_collision_fail']['count']} to={wb['timeout_stall']['count']} "
                f"undet={wb['undetermined']['count']} | loc_exec={res['local_exec_pct_of_wp']}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
