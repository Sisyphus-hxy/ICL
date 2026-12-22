#!/usr/bin/env python3
"""D7 Unified Statistical Analysis (`exp_d/d7/outputs/d7_summary.json`).

Compares `d7_self_int` (Arm A) and `d7_cross_int` (Arm B) against ALL requested baselines:
  - `raw_125hz`     (`Base Q4x4 1.25Hz`)
  - `raw_5hz`       (`Raw 5Hz Base Q4x4` from `d5_2/eval_a_horizon/h12/base_q4`)
  - `lam_base`      (`dino32_base`, Reuse OFF)
  - `d2_e38b`       (`D2 E38-B`)
  - `d3_cell_reuse` (`D3-CellReuse`, primary baseline control)
  - `d41_full`      (`D4.1-Full`)
  - `d6_proj`       (`D6-Proj`)
  - `d6_norm`       (`D6-Norm`)
Reporting paired differences (Δpp), 95% bootstrap CI, exact McNemar p-values, BiB / Non-BiB splits,
post-grasp conditional SR (cSR), 120-ep 6-way `wp` physical breakdown, and Goal Chain stage failure breakdown.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_2_slim4x4.analyze import _load_chain_map, _load_combo_map, _load_json, summarize_eval_dir
from exp_d.d2.analyze_and_report import _compare_pair, _summarize_policy_metrics
from exp_d.d4_4.analyze_and_report import _extract_chain_post_grasp, _extract_combo_detailed_splits, _has_eval
from exp_d.d6.analyze_and_report import _paired_combo_subset

from exp_d.d7 import (
    BASELINE_MODELS,
    D7_DIAG_DIR,
    D7_OUTPUT_DIR,
    D7_REPR_DIR,
    DEFAULT_SEED,
    VARIANT_SPECS,
    ensure_dirs,
    variant_eval_dir,
    variant_policy_dir,
    variant_pretrain_dir,
)


def _arm_registry(seed: int) -> Dict[str, Dict[str, Any]]:
    reg: Dict[str, Dict[str, Any]] = {}
    for k, b in BASELINE_MODELS.items():
        cp = b.get("combo_policy_ckpt")
        chp = b.get("chain_policy_ckpt")
        reg[k] = {
            "label": b["label"],
            "pol": {
                "combination": cp.parent if cp is not None else None,
                "chain": chp.parent if chp is not None else None,
            },
            "eval": {
                "combination": b.get("combo_eval_dir"),
                "chain": b.get("chain_eval_dir"),
            },
        }
    for v, spec in VARIANT_SPECS.items():
        reg[v] = {
            "label": spec["label"],
            "pre": variant_pretrain_dir(v, seed),
            "pol": {
                "combination": variant_policy_dir(v, "combination", seed),
                "chain": variant_policy_dir(v, "chain", seed),
            },
            "eval": {
                "combination": variant_eval_dir(v, "combination", seed),
                "chain": variant_eval_dir(v, "chain", seed),
            },
        }
    return reg


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D7 Statistical Summary Generator")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    reg = _arm_registry(args.seed)
    all_arms = [
        "raw_125hz", "raw_5hz", "lam_base", "d2_e38b", "d3_cell_reuse",
        "d41_full", "d6_proj", "d6_norm", "d7_self_int", "d7_cross_int",
    ]

    summary: Dict[str, Any] = {
        "seed": args.seed,
        "offline": _load_json(D7_REPR_DIR / f"d7_offline_summary_seed{args.seed}.json"),
        "policies": {"combination": {}, "chain": {}},
        "eval": {"combination": {}, "chain": {}},
        "combo_splits": {},
        "chain_post_grasp": {},
        "wp_breakdown": {},
        "paired": {"combination": {}, "chain": {}},
    }

    for bm in ("combination", "chain"):
        for arm in all_arms:
            pdir = reg[arm]["pol"].get(bm)
            if pdir is not None and (pdir / "metrics.json").is_file():
                summary["policies"][bm][arm] = _summarize_policy_metrics(pdir)
            edir = reg[arm]["eval"].get(bm)
            if edir is not None and _has_eval(edir):
                ev = summarize_eval_dir(bm, edir)
                summary["eval"][bm][arm] = ev
                if bm == "combination":
                    summary["combo_splits"][arm] = _extract_combo_detailed_splits(edir)
                else:
                    summary["chain_post_grasp"][arm] = _extract_chain_post_grasp(ev)

    # WP 6-way breakdown summaries (D7 arms + D3-CellReuse + D6 arms)
    wp_paths = [
        ("d3_cell_reuse", REPO_ROOT / "exp_d" / "d4_3_1" / "outputs" / "p0_placement" / "placement_refined_summary.json"),
        ("d6_proj", REPO_ROOT / "exp_d" / "d6" / "outputs" / "diagnostics" / "wp_breakdown" / "d6_proj" / "wp_refined_summary.json"),
        ("d6_norm", REPO_ROOT / "exp_d" / "d6" / "outputs" / "diagnostics" / "wp_breakdown" / "d6_norm" / "wp_refined_summary.json"),
        ("d7_self_int", D7_DIAG_DIR / "wp_breakdown" / "d7_self_int" / "wp_refined_summary.json"),
        ("d7_cross_int", D7_DIAG_DIR / "wp_breakdown" / "d7_cross_int" / "wp_refined_summary.json"),
    ]
    for arm, wp_path in wp_paths:
        if wp_path.is_file():
            d = json.loads(wp_path.read_text())
            summary["wp_breakdown"][arm] = (
                d.get("models", {}).get("d3_cell_reuse", d.get("d3_cell_reuse", d))
                if arm == "d3_cell_reuse"
                else d
            )

    # Paired McNemar & Bootstrap 95% CI comparisons
    baselines_for_pair = ["d3_cell_reuse", "lam_base", "d2_e38b", "d41_full", "d6_proj", "d6_norm", "raw_125hz", "raw_5hz"]
    combo_pairs = [("d7_cross_int", "d7_self_int")] + [
        (arm, b) for arm in ("d7_cross_int", "d7_self_int") for b in baselines_for_pair
    ]
    for a, b in combo_pairs:
        ea, eb = reg[a]["eval"]["combination"], reg[b]["eval"]["combination"]
        if ea is not None and eb is not None and _has_eval(ea) and _has_eval(eb):
            res = _compare_pair(_load_combo_map, reg[a]["label"], ea, reg[b]["label"], eb)
            res["bib"] = _paired_combo_subset(ea, eb, bib_only=True)
            res["non_bib"] = _paired_combo_subset(ea, eb, bib_only=False)
            summary["paired"]["combination"][f"{a}_vs_{b}"] = res

    chain_pairs = [("d7_cross_int", "d7_self_int"), ("d3_cell_reuse", "raw_125hz"), ("raw_125hz", "raw_5hz")] + [
        (arm, b) for arm in ("d7_cross_int", "d7_self_int") for b in baselines_for_pair
    ]
    for a, b in chain_pairs:
        ea, eb = reg[a]["eval"]["chain"], reg[b]["eval"]["chain"]
        if ea is not None and eb is not None and _has_eval(ea) and _has_eval(eb):
            summary["paired"]["chain"][f"{a}_vs_{b}"] = _compare_pair(
                _load_chain_map, reg[a]["label"], ea, reg[b]["label"], eb
            )

    out_path = D7_OUTPUT_DIR / "d7_summary.json"
    atomic_write_json(summary, out_path)
    print(f"[D7Analyze] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
