#!/usr/bin/env python3
"""D4.2 Unified Analysis & Summary Generator (`exp_d/d4_2/outputs/d42_summary.json`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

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
from exp_d.d2 import D2_EVAL_DIR, D2_POLICY_DIR, D2_PRETRAIN_DIR, D2_REPR_DIR
from exp_d.d2.analyze_and_report import _compare_pair, _summarize_policy_metrics
from exp_d.d4_1 import D41_EVAL_DIR, D41_POLICY_DIR, D41_PRETRAIN_DIR, D41_REPR_DIR

from exp_d.d4_2 import (
    D42_DIAG_DIR,
    D42_OUTPUT_DIR,
    D42_REPR_DIR,
    DEFAULT_SEED,
    STAGE_VALIDATION_PATH,
    variant_eval_dir,
    variant_policy_dir,
    variant_pretrain_dir,
)


def _arm_paths(arm: str, seed: int) -> Dict[str, Any]:
    if arm == "d2_e38b":
        return {
            "pre": D2_PRETRAIN_DIR / "dino32_e38b" / f"seed{seed}",
            "pol": {bm: D2_POLICY_DIR / "dino32_e38b" / bm / f"seed{seed}" for bm in ("combination", "chain")},
            "eval": {bm: D2_EVAL_DIR / "dino32_e38b" / bm / f"seed{seed}" for bm in ("combination", "chain")},
        }
    if arm == "d41_full":
        return {
            "pre": D41_PRETRAIN_DIR / "d41_full" / f"seed{seed}",
            "pol": {bm: D41_POLICY_DIR / "d41_full" / bm / f"seed{seed}" for bm in ("combination", "chain")},
            "eval": {bm: D41_EVAL_DIR / "d41_full" / bm / f"seed{seed}" for bm in ("combination", "chain")},
        }
    return {
        "pre": variant_pretrain_dir(arm, seed),
        "pol": {bm: variant_policy_dir(arm, bm, seed) for bm in ("combination", "chain")},
        "eval": {bm: variant_eval_dir(arm, bm, seed) for bm in ("combination", "chain")},
    }


def _extract_pretrain_final(pre_dir: Path) -> Dict[str, Any]:
    m = _load_json(pre_dir / "metrics.json") or {}
    hist = m.get("history") or []
    last = hist[-1] if hist else {}
    val = last.get("val") or {}
    cfg = m.get("config") or {}
    return {
        "encoder_params": cfg.get("encoder_params"),
        "stage_pred_params": cfg.get("stage_pred_params", 0),
        "total_trainable_params": cfg.get("total_trainable_params"),
        "peak_vram_gib": m.get("peak_vram_gib"),
        "elapsed_sec": m.get("elapsed_sec"),
        "it_per_sec": last.get("it_per_sec"),
        "z_op": val.get("pooled_z_op") or {},
        "z_ctx": val.get("pooled_z_ctx") or {},
        "val": val,
        "train_avg": last.get("train_avg") or {},
        "grad_calib_history": m.get("grad_calib_history") or [],
    }


def _extract_repr_entry(
    arm: str,
    d2_repr: Dict[str, Any],
    d41_repr: Dict[str, Any],
    d42_repr: Dict[str, Any],
) -> Dict[str, Any]:
    if arm == "d2_e38b":
        d = d2_repr.get("dino32_e38b") or {}
        return {"chain": d.get("chain_val") or {}, "combination": d.get("combo_unseen10") or {}}
    if arm == "d41_full":
        d = d41_repr.get("d41_full") or d42_repr.get("d41_full") or {}
        return d.get("benchmarks") or {}
    d = d42_repr.get(arm) or {}
    return d.get("benchmarks") or {}


def _pct(v: Any) -> str:
    return "—" if v is None else f"{float(v):.1f}%"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument(
        "--arms",
        nargs="+",
        default=["d2_e38b", "d2_continue", "d41_full", "d42_l", "d42_l_v2", "d42_l_v3", "d42_ln", "d42_ln_s0", "d42_ln_lite"],
    )
    args = p.parse_args()
    seed = int(args.seed)

    arm_labels = {
        "d2_e38b": "D2 E38-B (16K)",
        "d2_continue": "D2-Continue (28K)",
        "d41_full": "D4.1-Full (28K)",
        "d42_l": "D4.2-L v1 (28K)",
        "d42_l_v2": "D4.2-L v2 (28K)",
        "d42_l_v3": "D4.2-L v3 (28K)",
        "d42_ln": "D4.2-LN (28K)",
        "d42_ln_s0": "D4.2-LN-s0 (28K)",
        "d42_ln_lite": "D4.2-LN-lite (28K)",
    }

    d2_repr = _load_json(D2_REPR_DIR / "repr_summary.json") or {}
    d41_repr = _load_json(D41_REPR_DIR / f"repr_summary_seed{seed}.json") or {}
    d42_repr = _load_json(D42_REPR_DIR / f"repr_summary_seed{seed}.json") or {}
    diag_all = _load_json(D42_DIAG_DIR / f"graph_diag_seed{seed}.json") or {}
    stage_val = _load_json(STAGE_VALIDATION_PATH) or {}

    summary: Dict[str, Any] = {
        "seed": seed,
        "stage_boundary_validation": stage_val,
        "arms": {},
        "comparisons": {"combination": [], "chain": []},
    }

    present_eval: Dict[str, List[str]] = {"combination": [], "chain": []}
    for key in args.arms:
        paths = _arm_paths(key, seed)
        ev_dict = {}
        for bm in ("combination", "chain"):
            ev = summarize_eval_dir(bm, paths["eval"][bm])
            ev_dict[bm] = ev
            if ev.get("default") is not None and ev.get("shifted") is not None:
                present_eval[bm].append(key)
        summary["arms"][key] = {
            "label": arm_labels.get(key, key),
            "pretrain": _extract_pretrain_final(paths["pre"]),
            "repr": _extract_repr_entry(key, d2_repr, d41_repr, d42_repr),
            "graph_diag": diag_all.get(key) or {},
            "policy": {bm: _summarize_policy_metrics(paths["pol"][bm]) for bm in ("combination", "chain")},
            "eval": ev_dict,
        }

    cand_pairs = [
        ("d2_continue", "d2_e38b"),
        ("d41_full", "d2_continue"),
        ("d42_l", "d2_continue"),
        ("d42_l", "d41_full"),
        ("d42_l_v2", "d41_full"),
        ("d42_l_v2", "d42_l"),
        ("d42_l_v2", "d2_continue"),
        ("d42_l_v3", "d41_full"),
        ("d42_l_v3", "d42_l"),
        ("d42_l_v3", "d42_l_v2"),
        ("d42_l_v3", "d2_continue"),
        ("d42_ln", "d41_full"),
        ("d42_ln", "d42_l_v2"),
        ("d42_ln", "d42_l_v3"),
        ("d42_ln", "d2_continue"),
        ("d42_ln_s0", "d41_full"),
        ("d42_ln_s0", "d42_l_v2"),
        ("d42_ln_s0", "d42_ln"),
        ("d42_ln_s0", "d2_continue"),
        ("d42_ln_lite", "d41_full"),
        ("d42_ln_lite", "d42_l_v2"),
        ("d42_ln_lite", "d42_l_v3"),
        ("d42_ln_lite", "d42_ln"),
        ("d42_ln_lite", "d2_continue"),
    ]
    for bm, loader in (("combination", _load_combo_map), ("chain", _load_chain_map)):
        for a, b in cand_pairs:
            if a in present_eval[bm] and b in present_eval[bm]:
                pa = _arm_paths(a, seed)["eval"][bm]
                pb = _arm_paths(b, seed)["eval"][bm]
                summary["comparisons"][bm].append(
                    _compare_pair(loader, arm_labels[a], pa, arm_labels[b], pb)
                )

    atomic_write_json(summary, D42_OUTPUT_DIR / "d42_summary.json")
    print(f"[D4.2Analyze] Saved {D42_OUTPUT_DIR / 'd42_summary.json'}", flush=True)

    for bm in ("combination", "chain"):
        print(f"\n=== {bm.upper()} CLOSED-LOOP (N=1,000) ===")
        for key in args.arms:
            ev = summary["arms"][key]["eval"][bm]
            if ev.get("pooled_def_shf") is None:
                continue
            ft = ev.get("failure_types_def_shf") or {}
            lbl = arm_labels.get(key, key)
            if bm == "combination":
                print(
                    f"  {lbl:20s}: def={_pct(ev.get('default'))} shf={_pct(ev.get('shifted'))} "
                    f"pooled={_pct(ev.get('pooled_def_shf'))} CF={_pct(ev.get('counterfactual'))} "
                    f"NoDemo={_pct(ev.get('no_demo'))} | wb={ft.get('wrong_bowl_grasped', 0)} "
                    f"wp={ft.get('grasped_wrong_place_or_drop', 0)} ng={ft.get('never_grasped_approach_fail', 0)}"
                )
            else:
                print(
                    f"  {lbl:20s}: def={_pct(ev.get('default'))} shf={_pct(ev.get('shifted'))} "
                    f"pooled={_pct(ev.get('pooled_def_shf'))} CF_DFR={_pct(ev.get('cf_dfr'))} "
                    f"OrigSR={_pct(ev.get('cf_orig_sr'))} NoDemo={_pct(ev.get('no_demo'))} | "
                    f"s1_to={ft.get('step1_only_timeout', 0)} s1_reg={ft.get('step1_regressed', 0)} "
                    f"grasp_no_sg={ft.get('grasped_no_subgoal', 0)} ng={ft.get('never_grasped_or_approach_fail', 0)}"
                )
        if summary["comparisons"][bm]:
            print(f"  --- Paired McNemar ({bm}) ---")
            for c in summary["comparisons"][bm]:
                p0, pd, ps = c["pooled"], c["default"], c["shifted"]
                print(
                    f"  {c['comparison']:40s}: {p0['diff_pp']:+.2f} pp "
                    f"[{p0['ci95_lo']:+.2f}, {p0['ci95_hi']:+.2f}] n10/n01={p0['n10_a_only']}/{p0['n01_b_only']} "
                    f"p={_fmt_p(p0['mcnemar_p'])} (def={pd['diff_pp']:+.2f}, shf={ps['diff_pp']:+.2f})"
                )


if __name__ == "__main__":
    main()
