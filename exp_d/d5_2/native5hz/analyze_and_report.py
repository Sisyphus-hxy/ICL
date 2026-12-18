#!/usr/bin/env python3
"""Unified Statistical Analysis & Report Generator for 1.25Hz / Sliding-5Hz / Native-5Hz Matrix.

Computes exact paired McNemar tests, paired 95% Bootstrap CIs (`N_boot=10,000`), downstream val
(`Wrong/Cross`, `NoDemo/Cross`), closed-loop failure breakdowns (`wb/wp/ng`, BiB/Non-BiB, `CF_DFR`,
`s1_to/s1_reg/grasp_no_sg/ng`), encoder diagnostics (per-frame `z_op` similarity, temporal variance,
`eRank`, `Act/Obj R²`, `Reuse Gain`, `Donor Shuffle`), and encoding overhead across:
  - Rows: `Raw DINO`, `LAM_Base`, `D3-CellReuse`
  - Cols: `1.25Hz`, `Sliding-5Hz`, `Native-5Hz`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d5_2 import D52_OUTPUT_DIR, D52_ROOT, DEFAULT_SEED, MODEL_SPECS, eval_a_dir, policy_dir
from exp_d.d5_2.analyze_and_report import (
    _is_bowl_in_bowl,
    _load_eval_rows,
    _load_json,
    _paired_binary_map,
    paired_mcnemar_and_ci,
)
from exp_d.d5_2.native5hz import (
    NATIVE5HZ_OUTPUT_DIR,
    NATIVE5HZ_REPR_DIR,
    arm_eval_dir,
    arm_policy_dir,
    arm_pretrain_dir,
)
from exp_d.d5_2.run_dense_5hz import dense_eval_dir, dense_policy_dir


def _resolve_cell_paths(benchmark: str, seed: int = DEFAULT_SEED) -> Dict[str, Dict[str, Optional[Path]]]:
    """Return `(eval_root, policy_dir)` for every cell in the 3x3 matrix."""
    return {
        "raw_1_25hz": {
            "label": "Raw DINO (1.25Hz)",
            "row": "Raw DINO",
            "freq": "1.25Hz",
            "eval_root": dense_eval_dir("base_1_25hz", benchmark, 12, seed),
            "policy_dir": dense_policy_dir("base_1_25hz", benchmark, seed),
        },
        "raw_5hz": {
            "label": "Raw DINO (5Hz)",
            "row": "Raw DINO",
            "freq": "5Hz",
            "eval_root": eval_a_dir("base_q4", benchmark, 12, seed),
            "policy_dir": policy_dir("base_q4", benchmark, "uniform", seed),
        },
        "lam_1_25hz": {
            "label": "LAM_Base (1.25Hz)",
            "row": "LAM_Base",
            "freq": "1.25Hz",
            "eval_root": MODEL_SPECS["lam_base"]["hist_eval_dir"] / benchmark / f"seed{seed}",
            "policy_dir": MODEL_SPECS["lam_base"]["hist_policy_dir"] / benchmark / f"seed{seed}",
        },
        "lam_sliding_5hz": {
            "label": "LAM_Base (Sliding-5Hz)",
            "row": "LAM_Base",
            "freq": "Sliding-5Hz",
            "eval_root": dense_eval_dir("lam_5hz", benchmark, 12, seed),
            "policy_dir": dense_policy_dir("lam_5hz", benchmark, seed),
        },
        "lam_native_5hz": {
            "label": "Native5Hz-LAM",
            "row": "LAM_Base",
            "freq": "Native-5Hz",
            "eval_root": arm_eval_dir("native5hz_lam", benchmark, 12, seed),
            "policy_dir": arm_policy_dir("native5hz_lam", benchmark, seed),
        },
        "cellreuse_1_25hz": {
            "label": "D3-CellReuse (1.25Hz)",
            "row": "D3-CellReuse",
            "freq": "1.25Hz",
            "eval_root": MODEL_SPECS["d3_cell_reuse"]["hist_eval_dir"] / benchmark / f"seed{seed}",
            "policy_dir": MODEL_SPECS["d3_cell_reuse"]["hist_policy_dir"] / benchmark / f"seed{seed}",
        },
        "cellreuse_sliding_5hz": {
            "label": "D3-CellReuse (Sliding-5Hz)",
            "row": "D3-CellReuse",
            "freq": "Sliding-5Hz",
            "eval_root": dense_eval_dir("d3_5hz", benchmark, 12, seed),
            "policy_dir": dense_policy_dir("d3_5hz", benchmark, seed),
        },
        "cellreuse_native_5hz": {
            "label": "Native5Hz-CellReuse",
            "row": "D3-CellReuse",
            "freq": "Native-5Hz",
            "eval_root": arm_eval_dir("native5hz_cell_reuse", benchmark, 12, seed),
            "policy_dir": arm_policy_dir("native5hz_cell_reuse", benchmark, seed),
        },
    }


def _extract_best_val(pdir: Optional[Path]) -> Dict[str, Any]:
    if pdir is None or not pdir.is_dir():
        return {}
    ts = _load_json(pdir / "train_summary.json")
    if ts:
        bv = ts.get("best_val_metrics") or ts.get("best_val") or {}
        if bv:
            return {
                "best_step": ts.get("best_step"),
                "val_cross_mse10": bv.get("val_cross_mse10"),
                "wrong_over_cross": bv.get("wrong_over_cross"),
                "no_demo_over_cross": bv.get("no_demo_over_cross"),
                "val_cross_grip_acc": bv.get("val_cross_grip_acc"),
            }
    mj = pdir / "metrics.jsonl"
    if mj.is_file():
        best = None
        for line in mj.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if best is None or rec.get("val_cross_mse10", 1e9) < best.get("val_cross_mse10", 1e9):
                best = rec
        if best:
            return {
                "best_step": best.get("step"),
                "val_cross_mse10": best.get("val_cross_mse10"),
                "wrong_over_cross": best.get("wrong_over_cross"),
                "no_demo_over_cross": best.get("no_demo_over_cross"),
                "val_cross_grip_acc": best.get("val_cross_grip_acc"),
            }
    mjson = _load_json(pdir / "metrics.json")
    if mjson and isinstance(mjson.get("best_val"), dict):
        bv = mjson["best_val"]
        dd = bv.get("ddim", {}).get("cross", {})
        return {
            "best_step": mjson.get("best_step"),
            "val_cross_mse10": dd.get("action10_mse", mjson.get("best_val_cross_mse10")),
            "wrong_over_cross": bv.get("wrong_demo_ratio"),
            "no_demo_over_cross": bv.get("no_demo_ratio"),
            "val_cross_grip_acc": dd.get("grip_sign_acc"),
        }
    return {}


def _summarize_cell(eval_root: Path, benchmark: str) -> Optional[Dict[str, Any]]:
    def_s = _load_json(eval_root / "default" / "test_summary.json")
    shf_s = _load_json(eval_root / "shifted" / "test_summary.json")
    if def_s is None or shf_s is None:
        return None
    cf_s = _load_json(eval_root / "counterfactual" / "test_summary.json")
    nd_s = _load_json(eval_root / "no_demo" / "test_summary.json")

    bmap = _paired_binary_map(eval_root, benchmark)
    rows_by_proto = _load_eval_rows(eval_root, benchmark)

    def _sr(s: Dict[str, Any]) -> Tuple[int, int]:
        if benchmark == "chain":
            succ = int(s.get("demo_following_successes", s.get("successes", 0)))
        else:
            succ = int(s.get("successes", 0))
        return succ, int(s.get("trials", 0))

    d_ok, d_n = _sr(def_s)
    s_ok, s_n = _sr(shf_s)
    tot_ok = d_ok + s_ok
    tot_n = d_n + s_n

    out: Dict[str, Any] = {
        "n": tot_n,
        "successes": tot_ok,
        "sr_pct": round(100.0 * tot_ok / max(tot_n, 1), 2),
        "default_sr_pct": round(100.0 * d_ok / max(d_n, 1), 2),
        "shifted_sr_pct": round(100.0 * s_ok / max(s_n, 1), 2),
        "binary_map": bmap,
    }
    if cf_s is not None:
        c_ok, c_n = _sr(cf_s)
        out["cf_sr_pct"] = round(100.0 * c_ok / max(c_n, 1), 2)
        if benchmark == "chain":
            out["cf_orig_sr_pct"] = round(100.0 * int(cf_s.get("orig_successes", 0)) / max(c_n, 1), 2)
    if nd_s is not None:
        n_ok, n_n = _sr(nd_s)
        out["no_demo_sr_pct"] = round(100.0 * n_ok / max(n_n, 1), 2)

    # Aggregate failures across default + shifted
    fails: Dict[str, int] = {}
    for s in (def_s, shf_s):
        for k, v in (s.get("failure_types") or {}).items():
            fails[k] = fails.get(k, 0) + int(v)
    out["failure_types"] = fails

    if benchmark == "combination":
        wb = fails.get("wrong_bowl_grasped", 0)
        wp = fails.get("grasped_wrong_place_or_drop", 0)
        ng = fails.get("never_grasped_approach_fail", 0)
        out["wb"] = wb
        out["wp"] = wp
        out["ng"] = ng
        out["cond_sr_after_grasp_pct"] = round(100.0 * tot_ok / max(tot_ok + wp, 1), 2)

        bib_ok = bib_n = non_ok = non_n = 0
        for (proto, task, _), ok in bmap.items():
            if _is_bowl_in_bowl(task):
                bib_n += 1
                bib_ok += ok
            else:
                non_n += 1
                non_ok += ok
        out["bib_sr_pct"] = round(100.0 * bib_ok / max(bib_n, 1), 2) if bib_n else None
        out["non_bib_sr_pct"] = round(100.0 * non_ok / max(non_n, 1), 2) if non_n else None
    else:
        out["s1_to"] = fails.get("step1_only_timeout", 0)
        out["s1_reg"] = fails.get("step1_regressed", 0)
        out["grasp_no_sg"] = fails.get("grasped_no_subgoal", 0)
        out["ng"] = fails.get("never_grasped_or_approach_fail", 0)

    return out


def analyze_benchmark(benchmark: str, seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    specs = _resolve_cell_paths(benchmark, seed)
    cells: Dict[str, Any] = {}
    bmaps: Dict[str, Dict[Tuple[str, str, int], int]] = {}
    for key, sp in specs.items():
        ev = _summarize_cell(sp["eval_root"], benchmark)
        val = _extract_best_val(sp["policy_dir"])
        if ev is not None:
            bmaps[key] = ev.pop("binary_map")
            cells[key] = {"label": sp["label"], "row": sp["row"], "freq": sp["freq"], "val": val, **ev}

    pair_defs = [
        # Same frequency: 1.25Hz
        ("1.25Hz: LAM - Raw", "lam_1_25hz", "raw_1_25hz"),
        ("1.25Hz: CellReuse - LAM", "cellreuse_1_25hz", "lam_1_25hz"),
        ("1.25Hz: CellReuse - Raw", "cellreuse_1_25hz", "raw_1_25hz"),
        # Same frequency: Sliding-5Hz (Raw 5Hz is identical across Sliding/Native)
        ("Sliding-5Hz: LAM - Raw", "lam_sliding_5hz", "raw_5hz"),
        ("Sliding-5Hz: CellReuse - LAM", "cellreuse_sliding_5hz", "lam_sliding_5hz"),
        ("Sliding-5Hz: CellReuse - Raw", "cellreuse_sliding_5hz", "raw_5hz"),
        # Same frequency: Native-5Hz
        ("Native-5Hz: LAM - Raw", "lam_native_5hz", "raw_5hz"),
        ("Native-5Hz: CellReuse - LAM", "cellreuse_native_5hz", "lam_native_5hz"),
        ("Native-5Hz: CellReuse - Raw", "cellreuse_native_5hz", "raw_5hz"),
        # Cross frequency: Native - Sliding, Native - 1.25Hz, Sliding - 1.25Hz
        ("LAM: Native-5Hz - Sliding-5Hz", "lam_native_5hz", "lam_sliding_5hz"),
        ("CellReuse: Native-5Hz - Sliding-5Hz", "cellreuse_native_5hz", "cellreuse_sliding_5hz"),
        ("Raw DINO: 5Hz - 1.25Hz", "raw_5hz", "raw_1_25hz"),
        ("LAM: Native-5Hz - 1.25Hz", "lam_native_5hz", "lam_1_25hz"),
        ("CellReuse: Native-5Hz - 1.25Hz", "cellreuse_native_5hz", "cellreuse_1_25hz"),
        ("LAM: Sliding-5Hz - 1.25Hz", "lam_sliding_5hz", "lam_1_25hz"),
        ("CellReuse: Sliding-5Hz - 1.25Hz", "cellreuse_sliding_5hz", "cellreuse_1_25hz"),
        # Cross-frequency reference (1.25Hz Encoder vs Raw 5Hz, e.g. Goal Chain)
        ("LAM (1.25Hz) - Raw (5Hz)", "lam_1_25hz", "raw_5hz"),
        ("CellReuse (1.25Hz) - Raw (5Hz)", "cellreuse_1_25hz", "raw_5hz"),
    ]
    comparisons: List[Dict[str, Any]] = []
    for name, ka, kb in pair_defs:
        if ka in bmaps and kb in bmaps:
            st = paired_mcnemar_and_ci(bmaps[ka], bmaps[kb], n_boot=10000, seed=42)
            if st is not None:
                comparisons.append({"name": name, "a": ka, "b": kb, **st})

    return {"benchmark": benchmark, "cells": cells, "comparisons": comparisons}


def main() -> None:
    combo = analyze_benchmark("combination")
    chain = analyze_benchmark("chain")
    repr_data = _load_json(NATIVE5HZ_REPR_DIR / f"native5hz_repr_seed{DEFAULT_SEED}.json") or {}

    summary = {"combination": combo, "chain": chain, "repr": repr_data}
    out_json = NATIVE5HZ_OUTPUT_DIR / "native5hz_unified_summary.json"
    atomic_write_json(summary, out_json)

    for bm_name, res in (("COMBINATION", combo), ("GOAL CHAIN", chain)):
        print(f"\n================ {bm_name} (H=12, N=1,000) ================")
        for k, c in res["cells"].items():
            v = c.get("val", {})
            wc = f"{v['wrong_over_cross']:.3f}x" if v.get("wrong_over_cross") else "-"
            ndc = f"{v['no_demo_over_cross']:.3f}x" if v.get("no_demo_over_cross") else "-"
            if bm_name == "COMBINATION":
                print(
                    f"  {c['label']:28s} | SR={c['sr_pct']:5.2f}% ({c['default_sr_pct']:5.2f}/{c['shifted_sr_pct']:5.2f}) "
                    f"| BiB={c.get('bib_sr_pct')}% NonBiB={c.get('non_bib_sr_pct')}% | wb/wp/ng={c['wb']}/{c['wp']}/{c['ng']} "
                    f"| CF={c.get('cf_sr_pct')}% ND={c.get('no_demo_sr_pct')}% | W/C={wc} ND/C={ndc}"
                )
            else:
                print(
                    f"  {c['label']:28s} | SR={c['sr_pct']:5.2f}% ({c['default_sr_pct']:5.2f}/{c['shifted_sr_pct']:5.2f}) "
                    f"| CF_DFR={c.get('cf_sr_pct')}% ND={c.get('no_demo_sr_pct')}% "
                    f"| s1_to/s1_reg/g_no_sg/ng={c['s1_to']}/{c['s1_reg']}/{c['grasp_no_sg']}/{c['ng']} "
                    f"| W/C={wc} ND/C={ndc}"
                )
        print(f"--- Paired Comparisons ({bm_name}) ---")
        for cp in res["comparisons"]:
            ci = cp["ci95_pp"]
            print(
                f"  {cp['name']:36s} | Δ={cp['diff_pp']:+6.2f} pp [{ci[0]:+6.2f}, {ci[1]:+6.2f}] "
                f"| McNemar p={cp['mcnemar_p']:.4g} (n10={cp['n10']}, n01={cp['n01']})"
            )

    print(f"\n[Saved] {out_json}")


if __name__ == "__main__":
    main()
