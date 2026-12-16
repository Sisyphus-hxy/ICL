#!/usr/bin/env python3
"""D4 Unified Analysis & REPORT.md Generator (`exp_d/d4/REPORT.md` & `outputs/d4_summary.json`)."""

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
from exp_d.d2 import (
    D2_EVAL_DIR,
    D2_POLICY_DIR,
    D2_PRETRAIN_DIR,
    D2_REPR_DIR,
)
from exp_d.d2.analyze_and_report import _compare_pair, _fmt_f, _summarize_policy_metrics

from exp_d.d4 import (
    D4_DIAG_DIR,
    D4_OUTPUT_DIR,
    D4_REPR_DIR,
    D4_ROOT,
    DEFAULT_SEED,
    variant_eval_dir,
    variant_policy_dir,
    variant_pretrain_dir,
    warmup_dir,
)


def _arm_paths(arm: str, seed: int) -> Dict[str, Any]:
    if arm == "d2_e38b":
        return {
            "pre": D2_PRETRAIN_DIR / "dino32_e38b" / f"seed{seed}",
            "pol": {bm: D2_POLICY_DIR / "dino32_e38b" / bm / f"seed{seed}" for bm in ("combination", "chain")},
            "eval": {bm: D2_EVAL_DIR / "dino32_e38b" / bm / f"seed{seed}" for bm in ("combination", "chain")},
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
        "bilinear_pred_params": cfg.get("bilinear_pred_params"),
        "rel_distill_params": cfg.get("rel_distill_params"),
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


def _extract_repr_entry(arm: str, d2_repr_all: Dict[str, Any], d4_repr_all: Dict[str, Any]) -> Dict[str, Any]:
    if arm == "d2_e38b":
        d = d2_repr_all.get("dino32_e38b") or {}
        return {
            "chain": d.get("chain_val") or {},
            "combination": d.get("combo_unseen10") or {},
        }
    d = d4_repr_all.get(arm) or {}
    return d.get("benchmarks") or {}


def _pct(v: Any) -> str:
    return "—" if v is None else f"{float(v):.1f}%"


def _pct2(v: Any) -> str:
    return "—" if v is None else f"{float(v):.2f}%"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()
    seed = int(args.seed)

    arms = [
        ("d2_e38b", "D2 E38-B (对照)", "关闭", "关闭"),
        ("d4_bilinear", "D4-Bilinear", "开启", "关闭"),
        ("d4_dyngraph", "D4-DynGraph", "开启", "开启"),
    ]

    d2_repr_all = _load_json(D2_REPR_DIR / "repr_summary.json") or {}
    d4_repr_all = _load_json(D4_REPR_DIR / f"repr_summary_seed{seed}.json") or {}
    diag_all = _load_json(D4_DIAG_DIR / f"graph_diag_seed{seed}.json") or {}
    warmup_m = _load_json(warmup_dir(seed) / "metrics.json") or {}

    summary: Dict[str, Any] = {
        "seed": seed,
        "warmup_gate": warmup_m.get("gate") or {},
        "arms": {},
        "comparisons": {"combination": [], "chain": []},
    }

    for key, label, graph_on, distill_on in arms:
        paths = _arm_paths(key, seed)
        summary["arms"][key] = {
            "label": label,
            "pairwise_graph": graph_on == "开启",
            "rel_distill": distill_on == "开启",
            "pretrain": _extract_pretrain_final(paths["pre"]),
            "repr": _extract_repr_entry(key, d2_repr_all, d4_repr_all),
            "graph_diag": diag_all.get(key) or {},
            "policy": {bm: _summarize_policy_metrics(paths["pol"][bm]) for bm in ("combination", "chain")},
            "eval": {bm: summarize_eval_dir(bm, paths["eval"][bm]) for bm in ("combination", "chain")},
        }

    pairs = [
        ("d4_bilinear", "d2_e38b"),
        ("d4_dyngraph", "d2_e38b"),
        ("d4_dyngraph", "d4_bilinear"),
    ]
    labels = {k: lbl for k, lbl, _, _ in arms}
    for bm, loader in (("combination", _load_combo_map), ("chain", _load_chain_map)):
        for a, b in pairs:
            pa = _arm_paths(a, seed)["eval"][bm]
            pb = _arm_paths(b, seed)["eval"][bm]
            summary["comparisons"][bm].append(_compare_pair(loader, labels[a], pa, labels[b], pb))

    atomic_write_json(summary, D4_OUTPUT_DIR / "d4_summary.json")
    print(f"[D4Analyze] Saved {D4_OUTPUT_DIR / 'd4_summary.json'}", flush=True)

    # Print crisp terminal summary table so we can inspect and craft REPORT.md with full mechanistic insight
    for bm in ("combination", "chain"):
        print(f"\n=== {bm.upper()} CLOSED-LOOP (N=1,000) ===")
        for key, label, _, _ in arms:
            ev = summary["arms"][key]["eval"][bm]
            ft = ev.get("failure_types_def_shf") or {}
            if bm == "combination":
                print(
                    f"  {label:18s}: def={_pct(ev.get('default'))} shf={_pct(ev.get('shifted'))} "
                    f"pooled={_pct(ev.get('pooled_def_shf'))} CF={_pct(ev.get('counterfactual'))} "
                    f"NoDemo={_pct(ev.get('no_demo'))} | wb={ft.get('wrong_bowl_grasped', 0)} "
                    f"wp={ft.get('grasped_wrong_place_or_drop', 0)} ng={ft.get('never_grasped_approach_fail', 0)}"
                )
            else:
                print(
                    f"  {label:18s}: def={_pct(ev.get('default'))} shf={_pct(ev.get('shifted'))} "
                    f"pooled={_pct(ev.get('pooled_def_shf'))} CF_DFR={_pct(ev.get('cf_dfr'))} "
                    f"OrigSR={_pct(ev.get('cf_orig_sr'))} NoDemo={_pct(ev.get('no_demo'))} | "
                    f"s1_to={ft.get('step1_only_timeout', 0)} s1_reg={ft.get('step1_regressed', 0)} "
                    f"grasp_no_sg={ft.get('grasped_no_subgoal', 0)} ng={ft.get('never_grasped_or_approach_fail', 0)}"
                )
        print(f"  --- Paired McNemar ({bm}) ---")
        for c in summary["comparisons"][bm]:
            p0, pd, ps = c["pooled"], c["default"], c["shifted"]
            print(
                f"  {c['comparison']:36s}: {p0['diff_pp']:+.2f} pp "
                f"[{p0['ci95_lo']:+.2f}, {p0['ci95_hi']:+.2f}] n10/n01={p0['n10_a_only']}/{p0['n01_b_only']} "
                f"p={_fmt_p(p0['mcnemar_p'])} (def={pd['diff_pp']:+.2f}, shf={ps['diff_pp']:+.2f})"
            )


if __name__ == "__main__":
    main()
