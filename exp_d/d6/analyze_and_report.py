#!/usr/bin/env python3
"""D6 Unified Statistical Analysis (`exp_d/d6/outputs/d6_summary.json`).

Compares `d6_proj` (Conflict-Projected Reuse) and `d6_norm` (Norm-Matched Reuse) against:
  - `d3_cell_reuse` (historical unmodified D3-CellReuse control)
  - `lam_base`      (`dino32_base`, Reuse OFF)
  - `d2_e38b`       (`dino32_e38b`, chunk-level Reuse)
  - `raw_125hz`     (`Base Q4x4 1.25Hz`, Combination baseline)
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
from exp_d.d0_2_slim4x4.analyze import _load_chain_map, _load_combo_map, _load_json, summarize_eval_dir
from exp_d.d2.analyze_and_report import _compare_pair, _summarize_policy_metrics
from exp_d.d4_3_1.analyze_p0_placement import wilson_ci
from exp_d.d4_4.analyze_and_report import _extract_chain_post_grasp, _extract_combo_detailed_splits, _has_eval, _is_bowl_in_bowl_task

from exp_d.d6 import (
    BASELINE_MODELS,
    D6_DIAG_DIR,
    D6_OUTPUT_DIR,
    D6_REPR_DIR,
    DEFAULT_SEED,
    RAW_125HZ_EVAL_COMBO_DIR,
    VARIANT_SPECS,
    ensure_dirs,
    variant_eval_dir,
    variant_policy_dir,
    variant_pretrain_dir,
)


def _mcnemar_exact(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    return min(1.0, 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(0, k + 1)))


def _paired_combo_subset(eval_a: Path, eval_b: Path, bib_only: bool) -> Dict[str, Any]:
    """Paired McNemar + bootstrap 95% CI on Combination BiB (N=300) or Non-BiB (N=700)."""
    def _load_sub(ed: Path) -> Dict[Tuple[str, str, int], int]:
        out: Dict[Tuple[str, str, int], int] = {}
        for proto in ("default", "shifted"):
            cp = ed / proto / "episodes.csv"
            if not cp.is_file():
                cands = list((ed / proto).glob("*.csv"))
                cp = cands[0] if cands else cp
            if not cp.is_file():
                continue
            with open(cp, "r") as f:
                for idx, r in enumerate(csv.DictReader(f)):
                    tcol = "task" if "task" in r else ("task_name" if "task_name" in r else "bddl")
                    tname = str(r.get(tcol, ""))
                    if _is_bowl_in_bowl_task(tname) != bib_only:
                        continue
                    key_id = int(r.get("layout", r.get("query_idx", idx)))
                    out[(proto, tname, key_id)] = int(str(r.get("success", "")).lower() in ("1", "true"))
        return out

    ma, mb = _load_sub(eval_a), _load_sub(eval_b)
    keys = sorted(set(ma.keys()) & set(mb.keys()))
    if not keys:
        return {}
    va = np.array([ma[k] for k in keys], dtype=np.int64)
    vb = np.array([mb[k] for k in keys], dtype=np.int64)
    n = len(keys)
    n10 = int(((va == 1) & (vb == 0)).sum())
    n01 = int(((va == 0) & (vb == 1)).sum())
    diff = (va - vb) * 100.0
    rng = np.random.default_rng(6000)
    idx_b = rng.integers(0, n, size=(10000, n))
    boot = diff[idx_b].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n": n,
        "sr_a_pct": round(float(va.mean() * 100.0), 2),
        "sr_b_pct": round(float(vb.mean() * 100.0), 2),
        "diff_pp": round(float(diff.mean()), 2),
        "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        "n10": n10,
        "n01": n01,
        "mcnemar_p": round(_mcnemar_exact(n10, n01), 6),
    }


def _arm_registry(seed: int) -> Dict[str, Dict[str, Any]]:
    reg: Dict[str, Dict[str, Any]] = {}
    for k, b in BASELINE_MODELS.items():
        reg[k] = {
            "label": b["label"],
            "pol": {
                "combination": b["combo_policy_ckpt"].parent,
                "chain": b["chain_policy_ckpt"].parent,
            },
            "eval": {
                "combination": b["combo_eval_dir"],
                "chain": b["chain_eval_dir"],
            },
        }
    reg["raw_125hz"] = {
        "label": "Raw 1.25Hz",
        "pol": {"combination": None, "chain": None},
        "eval": {"combination": RAW_125HZ_EVAL_COMBO_DIR, "chain": None},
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
    p = argparse.ArgumentParser(description="D6 Statistical Summary Generator")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    reg = _arm_registry(args.seed)
    arms = ["raw_125hz", "lam_base", "d2_e38b", "d3_cell_reuse", "d6_proj", "d6_norm"]

    summary: Dict[str, Any] = {
        "seed": args.seed,
        "offline": _load_json(D6_REPR_DIR / f"d6_offline_summary_seed{args.seed}.json"),
        "policies": {"combination": {}, "chain": {}},
        "eval": {"combination": {}, "chain": {}},
        "combo_splits": {},
        "chain_post_grasp": {},
        "wp_breakdown": {},
        "paired": {"combination": {}, "chain": {}},
    }

    for bm in ("combination", "chain"):
        for arm in arms:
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

    # WP 6-way breakdown summaries (D6 arms + historical D3-CellReuse from D4.3.1)
    for arm, wp_path in (
        ("d3_cell_reuse", REPO_ROOT / "exp_d" / "d4_3_1" / "outputs" / "p0_placement" / "placement_refined_summary.json"),
        ("d6_proj", D6_DIAG_DIR / "wp_breakdown" / "d6_proj" / "wp_refined_summary.json"),
        ("d6_norm", D6_DIAG_DIR / "wp_breakdown" / "d6_norm" / "wp_refined_summary.json"),
    ):
        if wp_path.is_file():
            d = json.loads(wp_path.read_text())
            summary["wp_breakdown"][arm] = (
                d.get("models", {}).get("d3_cell_reuse", d.get("d3_cell_reuse", d))
                if arm == "d3_cell_reuse"
                else d
            )

    # Paired McNemar & Bootstrap 95% CI comparisons
    combo_pairs = [
        ("d6_proj", "d3_cell_reuse"),
        ("d6_norm", "d3_cell_reuse"),
        ("d6_proj", "d6_norm"),
        ("d6_proj", "lam_base"),
        ("d6_norm", "lam_base"),
        ("d6_proj", "d2_e38b"),
        ("d6_norm", "d2_e38b"),
        ("d6_proj", "raw_125hz"),
        ("d6_norm", "raw_125hz"),
    ]
    for a, b in combo_pairs:
        ea, eb = reg[a]["eval"]["combination"], reg[b]["eval"]["combination"]
        if ea is not None and eb is not None and _has_eval(ea) and _has_eval(eb):
            res = _compare_pair(_load_combo_map, reg[a]["label"], ea, reg[b]["label"], eb)
            res["bib"] = _paired_combo_subset(ea, eb, bib_only=True)
            res["non_bib"] = _paired_combo_subset(ea, eb, bib_only=False)
            summary["paired"]["combination"][f"{a}_vs_{b}"] = res

    chain_pairs = [
        ("d6_proj", "d3_cell_reuse"),
        ("d6_norm", "d3_cell_reuse"),
        ("d6_proj", "d6_norm"),
        ("d6_proj", "lam_base"),
        ("d6_norm", "lam_base"),
        ("d6_proj", "d2_e38b"),
        ("d6_norm", "d2_e38b"),
    ]
    for a, b in chain_pairs:
        ea, eb = reg[a]["eval"]["chain"], reg[b]["eval"]["chain"]
        if ea is not None and eb is not None and _has_eval(ea) and _has_eval(eb):
            summary["paired"]["chain"][f"{a}_vs_{b}"] = _compare_pair(
                _load_chain_map, reg[a]["label"], ea, reg[b]["label"], eb
            )

    out_path = D6_OUTPUT_DIR / "d6_summary.json"
    atomic_write_json(summary, out_path)
    print(f"[D6Analyze] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
