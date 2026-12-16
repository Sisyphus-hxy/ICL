#!/usr/bin/env python3
"""D4.4 Unified Closed-Loop & Statistical Analysis (`exp_d/d4_4/outputs/d44_summary.json`).

Compares D4.4 Arm A and Arm B against ALL required baselines:
  - D2 E38-B
  - D3-CellReuse
  - D4.1-Full
  - D4.3-Unified

Reports for BOTH Combination (N=1,000) and Goal Chain (N=1,000):
  - Default (500), Shifted (500), Pooled (1,000), CF, No-Demo SR & failure breakdown
  - Combination Bowl-in-Bowl (3 tasks, N=300) vs Non-Bowl-in-Bowl (7 tasks, N=700) SR & Conditional SR
  - Post-Grasp Conditional SR (`succ / (N - ng)`) with Wilson 95% CI
  - Paired McNemar significance tests & bootstrap 95% CIs across all key model pairs
  - Refined 6-way `wp` breakdown (120-episode stratified physical rollouts)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_2_slim4x4.analyze import (
    _fmt_p,
    _load_chain_map,
    _load_combo_map,
    _load_json,
    summarize_eval_dir,
)
from exp_d.d2.analyze_and_report import _compare_pair, _summarize_policy_metrics
from exp_d.d4_3_1.analyze_p0_placement import wilson_ci

from exp_d.d4_4 import (
    BASELINE_REGISTRY,
    D44_DIAG_DIR,
    D44_OUTPUT_DIR,
    D44_REPR_DIR,
    DEFAULT_SEED,
    VARIANT_SPECS,
    variant_eval_dir,
    variant_policy_dir,
    variant_pretrain_dir,
)


def _arm_paths(arm: str, seed: int) -> Dict[str, Any]:
    if arm in BASELINE_REGISTRY:
        reg = BASELINE_REGISTRY[arm]
        return {
            "pre": Path(reg["pretrain_dir"]),
            "pol": {bm: Path(reg["policy_dir"][bm]) for bm in ("combination", "chain")},
            "eval": {bm: Path(reg["eval_dir"][bm]) for bm in ("combination", "chain")},
        }
    return {
        "pre": variant_pretrain_dir(arm, seed),
        "pol": {bm: variant_policy_dir(arm, bm, seed) for bm in ("combination", "chain")},
        "eval": {bm: variant_eval_dir(arm, bm, seed) for bm in ("combination", "chain")},
    }


def _has_eval(eval_dir: Path) -> bool:
    return (eval_dir / "default" / "test_summary.json").is_file() and (
        eval_dir / "shifted" / "test_summary.json"
    ).is_file()


def _is_bowl_in_bowl_task(task_name: str) -> bool:
    t = task_name.lower()
    # LIBERO Combination unseen-10 has 3 bowl-in-bowl tasks ("place_it_in_the_black_bowl...")
    return ("place_it_in_the_black_bowl" in t) or ("in_the_bowl" in t) or ("in the black bowl" in t)


def _extract_combo_detailed_splits(eval_dir: Path) -> Dict[str, Any]:
    """Compute Bowl-in-Bowl vs Non-Bowl-in-Bowl SR and Post-Grasp Conditional SR on full N=1,000."""
    rows: List[Dict[str, Any]] = []
    for proto in ("default", "shifted"):
        csv_path = eval_dir / proto / "episodes.csv"
        if not csv_path.is_file():
            # Fallback: look for per-task json or any csv
            cands = list((eval_dir / proto).glob("*.csv"))
            csv_path = cands[0] if cands else csv_path
        if not csv_path.is_file():
            continue
        with open(csv_path, "r") as f:
            for r in csv.DictReader(f):
                r["_proto"] = proto
                rows.append(r)

    if not rows:
        return {}

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        succ = sum(1 for r in sub if str(r.get("success", "")).lower() in ("1", "true"))
        ng = sum(1 for r in sub if "never_grasped" in str(r.get("failure_type", "")))
        wb = sum(1 for r in sub if "wrong_bowl" in str(r.get("failure_type", "")))
        wp = sum(1 for r in sub if "wrong_place" in str(r.get("failure_type", "")))
        grasped = n - ng
        return {
            "n": n,
            "succ": succ,
            "sr_pct": round(100.0 * succ / n, 2),
            "sr_ci95": list(wilson_ci(succ, n)),
            "grasped": grasped,
            "cond_sr_pct": round(100.0 * succ / max(grasped, 1), 2),
            "cond_sr_ci95": list(wilson_ci(succ, grasped)),
            "wp": wp,
            "wb": wb,
            "ng": ng,
        }

    # Find task column name
    tcol = "task" if "task" in rows[0] else ("task_name" if "task_name" in rows[0] else "bddl")
    bib_rows = [r for r in rows if _is_bowl_in_bowl_task(str(r.get(tcol, "")))]
    nbib_rows = [r for r in rows if not _is_bowl_in_bowl_task(str(r.get(tcol, "")))]
    return {
        "pooled": _agg(rows),
        "bowl_in_bowl": _agg(bib_rows),
        "non_bowl_in_bowl": _agg(nbib_rows),
        "bib_tasks": sorted({str(r.get(tcol, "")) for r in bib_rows}),
        "nbib_tasks": sorted({str(r.get(tcol, "")) for r in nbib_rows}),
    }


def _extract_chain_post_grasp(ev: Dict[str, Any]) -> Dict[str, Any]:
    if not ev:
        return {}
    ft = ev.get("failure_types_def_shf") or {}
    n = 1000
    succ = int(round(float(ev["pooled_def_shf"]) * n / 100.0))
    ng = int(ft.get("never_grasped_or_approach_fail", 0))
    grasped = n - ng
    return {
        "n": n,
        "succ": succ,
        "grasped": grasped,
        "cond_sr_pct": round(100.0 * succ / max(grasped, 1), 2),
        "cond_sr_ci95": list(wilson_ci(succ, grasped)),
    }


def _pct(v: Any) -> str:
    return "—" if v is None else f"{float(v):.1f}%"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()
    seed = int(args.seed)

    arms = [
        ("d2_e38b", "D2 E38-B"),
        ("d3_cell_reuse", "D3-CellReuse"),
        ("d41_full", "D4.1-Full"),
        ("d43_unified", "D4.3-Unified"),
        ("d44_arm_a", "D4.4 Arm A (RelRepr)"),
        ("d44_arm_b", "D4.4 Arm B (RelCond)"),
    ]

    d44_repr = _load_json(D44_REPR_DIR / f"repr_summary_seed{seed}.json") or {}
    d431_wp = _load_json(REPO_ROOT / "exp_d/d4_3_1/outputs/p0_placement/placement_refined_summary.json") or {}

    summary: Dict[str, Any] = {
        "seed": seed,
        "arms": {},
        "comparisons": {"combination": [], "chain": []},
    }

    for key, label in arms:
        paths = _arm_paths(key, seed)
        ev_combo = summarize_eval_dir("combination", paths["eval"]["combination"]) if _has_eval(paths["eval"]["combination"]) else {}
        ev_chain = summarize_eval_dir("chain", paths["eval"]["chain"]) if _has_eval(paths["eval"]["chain"]) else {}
        combo_splits = _extract_combo_detailed_splits(paths["eval"]["combination"]) if ev_combo else {}
        chain_pg = _extract_chain_post_grasp(ev_chain) if ev_chain else {}

        # Load refined 6-way wp breakdown (D4.3.1 for baselines, D4.4 for Arm A/B)
        wp_ref = _load_json(D44_DIAG_DIR / "wp_breakdown" / key / "wp_refined_summary.json")
        if wp_ref is None and key in (d431_wp.get("models") or {}):
            wp_ref = d431_wp["models"][key]

        summary["arms"][key] = {
            "label": label,
            "repr": (d44_repr.get(key) or {}).get("benchmarks") or {},
            "policy": {bm: _summarize_policy_metrics(paths["pol"][bm]) for bm in ("combination", "chain")},
            "eval": {"combination": ev_combo, "chain": ev_chain},
            "combo_splits": combo_splits,
            "chain_post_grasp": chain_pg,
            "wp_refined": wp_ref or {},
        }

    pairs: List[Tuple[str, str]] = [
        ("d44_arm_a", "d2_e38b"),
        ("d44_arm_a", "d3_cell_reuse"),
        ("d44_arm_a", "d41_full"),
        ("d44_arm_a", "d43_unified"),
        ("d44_arm_b", "d2_e38b"),
        ("d44_arm_b", "d3_cell_reuse"),
        ("d44_arm_b", "d41_full"),
        ("d44_arm_b", "d43_unified"),
        ("d44_arm_b", "d44_arm_a"),
    ]
    labels = dict(arms)
    for bm, loader in (("combination", _load_combo_map), ("chain", _load_chain_map)):
        for a, b in pairs:
            pa = _arm_paths(a, seed)["eval"][bm]
            pb = _arm_paths(b, seed)["eval"][bm]
            if _has_eval(pa) and _has_eval(pb):
                summary["comparisons"][bm].append(_compare_pair(loader, labels[a], pa, labels[b], pb))

    atomic_write_json(summary, D44_OUTPUT_DIR / "d44_summary.json")
    print(f"[D4.4Analyze] Saved {D44_OUTPUT_DIR / 'd44_summary.json'}", flush=True)

    for bm in ("combination", "chain"):
        print(f"\n=== {bm.upper()} CLOSED-LOOP (N=1,000) ===")
        for key, label in arms:
            ev = summary["arms"][key]["eval"][bm]
            if not ev:
                print(f"  {label:24s}: PENDING")
                continue
            ft = ev.get("failure_types_def_shf") or {}
            if bm == "combination":
                cs = summary["arms"][key]["combo_splits"]
                bib = (cs.get("bowl_in_bowl") or {}).get("sr_pct")
                nbib = (cs.get("non_bowl_in_bowl") or {}).get("sr_pct")
                csr = (cs.get("pooled") or {}).get("cond_sr_pct")
                print(
                    f"  {label:24s}: def={_pct(ev.get('default'))} shf={_pct(ev.get('shifted'))} "
                    f"pooled={_pct(ev.get('pooled_def_shf'))} condSR={_pct(csr)} "
                    f"BiB={_pct(bib)} nonBiB={_pct(nbib)} | CF={_pct(ev.get('counterfactual'))} "
                    f"NoD={_pct(ev.get('no_demo'))} | wb={ft.get('wrong_bowl_grasped', 0)} "
                    f"wp={ft.get('grasped_wrong_place_or_drop', 0)} ng={ft.get('never_grasped_approach_fail', 0)}"
                )
            else:
                pg = summary["arms"][key]["chain_post_grasp"]
                print(
                    f"  {label:24s}: def={_pct(ev.get('default'))} shf={_pct(ev.get('shifted'))} "
                    f"pooled={_pct(ev.get('pooled_def_shf'))} condSR={_pct(pg.get('cond_sr_pct'))} "
                    f"CF_DFR={_pct(ev.get('cf_dfr'))} OrigSR={_pct(ev.get('cf_orig_sr'))} "
                    f"NoD={_pct(ev.get('no_demo'))} | s1_to={ft.get('step1_only_timeout', 0)} "
                    f"s1_reg={ft.get('step1_regressed', 0)} g_nosg={ft.get('grasped_no_subgoal', 0)} "
                    f"ng={ft.get('never_grasped_or_approach_fail', 0)}"
                )
        print(f"  --- Paired McNemar ({bm}) ---")
        for c in summary["comparisons"][bm]:
            p0, pd, ps = c["pooled"], c["default"], c["shifted"]
            print(
                f"  {c['comparison']:46s}: {p0['diff_pp']:+.2f} pp "
                f"[{p0['ci95_lo']:+.2f}, {p0['ci95_hi']:+.2f}] n10/n01={p0['n10_a_only']}/{p0['n01_b_only']} "
                f"p={_fmt_p(p0['mcnemar_p'])} (def={pd['diff_pp']:+.2f}, shf={ps['diff_pp']:+.2f})"
            )


if __name__ == "__main__":
    main()
