#!/usr/bin/env python3
"""D5.1 Unified Summary & Statistical Comparison Aggregator (`exp_d/d5_1/outputs/d5_1_summary.json`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_2_slim4x4.analyze import _load_chain_map, _load_combo_map, _load_json, summarize_eval_dir
from exp_d.d2.analyze_and_report import _compare_pair, _summarize_policy_metrics
from exp_d.d4_4.analyze_and_report import (
    _extract_chain_post_grasp,
    _extract_combo_detailed_splits,
    _has_eval,
)
from exp_d.d5 import HISTORICAL_4X4_REGISTRY, variant_eval_dir, variant_policy_dir
from exp_d.d5.analyze_and_report import _compare_combo_split, _load_wp_refined, _summarize_d5_extra
from exp_d.d5_1 import (
    ARM_SPECS,
    D51_DIAG_DIR,
    D51_EVAL_DIR,
    D51_OUTPUT_DIR,
    DEFAULT_SEED,
    arm_eval_dir,
    arm_policy_dir,
    ensure_dirs,
)


def _load_d51_wp_refined(key: str) -> Dict[str, Any]:
    p = D51_DIAG_DIR / "wp_breakdown" / key / "wp_refined_summary.json"
    if p.is_file():
        return _load_json(p) or {}
    return _load_wp_refined(key)


def _summarize_d51_extra(pol_dir: Path, eval_dir: Path) -> Dict[str, Any]:
    base = _summarize_d5_extra(pol_dir, eval_dir)
    met = _load_json(pol_dir / "metrics.json") or {}
    rdiag = _load_json(pol_dir / "reader_diagnostics.json") or {}
    best_val = met.get("best_val") or {}
    base["h_to_z_std_ratio"] = best_val.get("h_to_z_std_ratio", rdiag.get("h_to_z_std_ratio"))
    base["z_part_std"] = best_val.get("z_part_std", rdiag.get("z_part_std"))
    base["h_part_std"] = best_val.get("h_part_std", rdiag.get("h_part_std"))
    base["local_detail_stats"] = best_val.get("local_detail_stats", rdiag.get("local_detail_stats"))
    base["arm_c_offline_ablations"] = _load_json(pol_dir / "arm_c_offline_ablations.json")
    return base


def _entry_paths(key: str, seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    if key == "d3_cell_reuse":
        reg = HISTORICAL_4X4_REGISTRY["d3_cell_reuse"]
        return {
            "label": reg["label"],
            "pol": {bm: Path(reg["policy_dir"][bm]) for bm in ("combination", "chain")},
            "eval": {bm: Path(reg["eval_dir"][bm]) for bm in ("combination", "chain")},
        }
    if key == "d5_cell_reuse":
        return {
            "label": "D5-CellReuse (Q16x16)",
            "pol": {bm: variant_policy_dir("d5_cell_reuse", bm, seed) for bm in ("combination", "chain")},
            "eval": {bm: variant_eval_dir("d5_cell_reuse", bm, seed) for bm in ("combination", "chain")},
        }
    spec = ARM_SPECS[key]
    return {
        "label": spec["short_label"],
        "pol": {bm: arm_policy_dir(key, bm, seed) for bm in ("combination", "chain")},
        "eval": {bm: arm_eval_dir(key, bm, seed) for bm in ("combination", "chain")},
    }


def build_summary(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    ensure_dirs()
    keys = ["d3_cell_reuse", "d5_cell_reuse", "arm_a", "arm_b", "arm_c"]
    arms_out: Dict[str, Any] = {}
    paths_by_key = {k: _entry_paths(k, seed) for k in keys}

    for k in keys:
        p = paths_by_key[k]
        rec: Dict[str, Any] = {
            "label": p["label"],
            "policy": {},
            "extra": {},
            "eval": {},
            "combo_splits": {},
            "chain_post_grasp": {},
            "wp_refined": _load_d51_wp_refined(k),
        }
        for bm in ("combination", "chain"):
            pol_d, ev_d = p["pol"][bm], p["eval"][bm]
            if (pol_d / "metrics.json").is_file():
                rec["policy"][bm] = _summarize_policy_metrics(pol_d)
            rec["extra"][bm] = _summarize_d51_extra(pol_d, ev_d)
            if _has_eval(ev_d):
                rec["eval"][bm] = summarize_eval_dir(bm, ev_d)
                if bm == "combination":
                    rec["combo_splits"] = _extract_combo_detailed_splits(ev_d)
                else:
                    rec["chain_post_grasp"] = _extract_chain_post_grasp(rec["eval"][bm])
        arms_out[k] = rec

    # Arm C closed-loop ablations (Combination N=500 + Chain N=200)
    arm_c_cl_ablations: Dict[str, Any] = {}
    for abl_name in ("arm_c_ablate_no_detail", "arm_c_ablate_shuffle_q"):
        ev_d = D51_EVAL_DIR / abl_name / "combination" / f"seed{seed}"
        if _has_eval(ev_d):
            arm_c_cl_ablations[abl_name] = {
                "eval": summarize_eval_dir("combination", ev_d),
                "combo_splits": _extract_combo_detailed_splits(ev_d),
                "vs_arm_c_paired": _compare_pair(
                    _load_combo_map, abl_name, ev_d, "arm_c", paths_by_key["arm_c"]["eval"]["combination"]
                )
                if _has_eval(paths_by_key["arm_c"]["eval"]["combination"])
                else {},
            }
    chain_abl_d = D51_EVAL_DIR / "arm_c_ablate_no_detail" / "chain" / f"seed{seed}"
    if _has_eval(chain_abl_d):
        arm_c_cl_ablations["arm_c_chain_ablate_no_detail"] = {
            "eval": summarize_eval_dir("chain", chain_abl_d),
            "vs_arm_c_paired": _compare_pair(
                _load_chain_map,
                "arm_c_chain_no_detail",
                chain_abl_d,
                "arm_c",
                paths_by_key["arm_c"]["eval"]["chain"],
            )
            if _has_eval(paths_by_key["arm_c"]["eval"]["chain"])
            else {},
        }

    # Paired comparisons (Combination & Chain)
    comparisons: Dict[str, List[Dict[str, Any]]] = {"combination": [], "chain": []}
    combo_subset_comparisons: List[Dict[str, Any]] = []
    pair_specs = [
        ("arm_a", "d3_cell_reuse"),
        ("arm_a", "d5_cell_reuse"),
        ("arm_b", "d3_cell_reuse"),
        ("arm_b", "d5_cell_reuse"),
        ("arm_c", "d3_cell_reuse"),
        ("arm_c", "d5_cell_reuse"),
        ("arm_c", "arm_a"),
        ("arm_c", "arm_b"),
        ("arm_a", "arm_b"),
    ]
    for bm, loader in (("combination", _load_combo_map), ("chain", _load_chain_map)):
        for ka, kb in pair_specs:
            da, db = paths_by_key[ka]["eval"][bm], paths_by_key[kb]["eval"][bm]
            if _has_eval(da) and _has_eval(db):
                comparisons[bm].append(_compare_pair(loader, ka, da, kb, db))
                if bm == "combination":
                    for is_bib in (True, False):
                        combo_subset_comparisons.append(
                            _compare_combo_split(ka, da, kb, db, bowl_in_bowl=is_bib)
                        )

    summary = {
        "seed": seed,
        "audit_parity": _load_json(D51_DIAG_DIR / "audit_parity.json"),
        "baselines_extra": _load_json(D51_DIAG_DIR / "baselines_extra.json"),
        "arm_c_local_query_mech": _load_json(D51_DIAG_DIR / "arm_c_local_query_mech.json"),
        "zero_train_h_scale": _load_json(D51_DIAG_DIR / "h_scale_diag" / "h_scale_summary.json"),
        "arms": arms_out,
        "arm_c_cl_ablations": arm_c_cl_ablations,
        "comparisons": comparisons,
        "combo_subset_comparisons": combo_subset_comparisons,
    }
    out_path = D51_OUTPUT_DIR / "d5_1_summary.json"
    atomic_write_json(summary, out_path)
    print(f"Wrote {out_path}")
    return summary


if __name__ == "__main__":
    build_summary()
