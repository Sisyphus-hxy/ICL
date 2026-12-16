#!/usr/bin/env python3
"""D4.3 Unified Analysis & Summary Generator (`exp_d/d4_3/outputs/d43_summary.json`)."""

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
from exp_d.d4_1 import (
    D41_EVAL_DIR,
    D41_POLICY_DIR,
    D41_PRETRAIN_DIR,
    D41_REPR_DIR,
)
from exp_d.d4_3 import (
    D43_DIAG_DIR,
    D43_OUTPUT_DIR,
    D43_REPR_DIR,
    DEFAULT_SEED,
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


def _pct(v: Any) -> str:
    return "—" if v is None else f"{float(v):.1f}%"


def _has_eval(eval_dir: Path) -> bool:
    return (eval_dir / "default" / "test_summary.json").is_file() and (
        eval_dir / "shifted" / "test_summary.json"
    ).is_file()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()
    seed = int(args.seed)

    arms = [
        ("d2_e38b", "D2 E38-B (对照)"),
        ("d41_full", "D4.1-Full (固定格号)"),
        ("d43_dino", "D4.3-DINO (稠密角色)"),
        ("d43_sharp", "D4.3-Sharp (稀疏锐化)"),
        ("d43_unified", "D4.3-Unified (同起点+Sharp+一致Rel)"),
    ]

    d2_repr = _load_json(D2_REPR_DIR / "repr_summary.json") or {}
    d41_repr = _load_json(D41_REPR_DIR / f"repr_summary_seed{seed}.json") or {}
    d43_repr = _load_json(D43_REPR_DIR / f"repr_summary_seed{seed}.json") or {}

    summary: Dict[str, Any] = {
        "seed": seed,
        "arms": {},
        "comparisons": {"combination": [], "chain": []},
    }

    for key, label in arms:
        paths = _arm_paths(key, seed)
        if key == "d2_e38b":
            d = d2_repr.get("dino32_e38b") or {}
            repr_d = {"chain": d.get("chain_val") or {}, "combination": d.get("combo_unseen10") or {}}
        elif key == "d41_full":
            repr_d = (d41_repr.get("d41_full") or {}).get("benchmarks") or {}
        else:
            repr_d = (d43_repr.get(key) or {}).get("benchmarks") or {}

        ora_diag = _load_json(D43_DIAG_DIR / f"oracle_corr_diag_{key}_seed{seed}.json") or {}
        summary["arms"][key] = {
            "label": label,
            "repr": repr_d,
            "oracle_diag": ora_diag,
            "policy": {bm: _summarize_policy_metrics(paths["pol"][bm]) for bm in ("combination", "chain")},
            "eval": {
                bm: (summarize_eval_dir(bm, paths["eval"][bm]) if _has_eval(paths["eval"][bm]) else {})
                for bm in ("combination", "chain")
            },
        }

    pairs: List[tuple[str, str]] = [
        ("d43_dino", "d41_full"),
        ("d43_dino", "d2_e38b"),
        ("d43_sharp", "d41_full"),
        ("d43_sharp", "d2_e38b"),
        ("d43_sharp", "d43_dino"),
        ("d43_unified", "d41_full"),
        ("d43_unified", "d2_e38b"),
        ("d43_unified", "d43_dino"),
        ("d43_unified", "d43_sharp"),
    ]
    labels = dict(arms)
    for bm, loader in (("combination", _load_combo_map), ("chain", _load_chain_map)):
        for a, b in pairs:
            pa = _arm_paths(a, seed)["eval"][bm]
            pb = _arm_paths(b, seed)["eval"][bm]
            if _has_eval(pa) and _has_eval(pb):
                summary["comparisons"][bm].append(_compare_pair(loader, labels[a], pa, labels[b], pb))

    atomic_write_json(summary, D43_OUTPUT_DIR / "d43_summary.json")
    print(f"[D4.3Analyze] Saved {D43_OUTPUT_DIR / 'd43_summary.json'}", flush=True)

    for bm in ("combination", "chain"):
        print(f"\n=== {bm.upper()} CLOSED-LOOP (N=1,000) ===")
        for key, label in arms:
            ev = summary["arms"][key]["eval"][bm]
            if not ev:
                print(f"  {label:24s}: PENDING")
                continue
            ft = ev.get("failure_types_def_shf") or {}
            if bm == "combination":
                print(
                    f"  {label:24s}: def={_pct(ev.get('default'))} shf={_pct(ev.get('shifted'))} "
                    f"pooled={_pct(ev.get('pooled_def_shf'))} CF={_pct(ev.get('counterfactual'))} "
                    f"NoDemo={_pct(ev.get('no_demo'))} | max_w={ev.get('mean_max_w_def_shf')} "
                    f"wb={ft.get('wrong_bowl_grasped', 0)} wp={ft.get('grasped_wrong_place_or_drop', 0)} "
                    f"ng={ft.get('never_grasped_approach_fail', 0)}"
                )
            else:
                print(
                    f"  {label:24s}: def={_pct(ev.get('default'))} shf={_pct(ev.get('shifted'))} "
                    f"pooled={_pct(ev.get('pooled_def_shf'))} CF_DFR={_pct(ev.get('cf_dfr'))} "
                    f"OrigSR={_pct(ev.get('cf_orig_sr'))} NoDemo={_pct(ev.get('no_demo'))} | "
                    f"max_w={ev.get('mean_max_w_def_shf')} s1_to={ft.get('step1_only_timeout', 0)} "
                    f"s1_reg={ft.get('step1_regressed', 0)} grasp_no_sg={ft.get('grasped_no_subgoal', 0)} "
                    f"ng={ft.get('never_grasped_or_approach_fail', 0)}"
                )
        print(f"  --- Paired McNemar ({bm}) ---")
        for c in summary["comparisons"][bm]:
            p0, pd, ps = c["pooled"], c["default"], c["shifted"]
            print(
                f"  {c['comparison']:44s}: {p0['diff_pp']:+.2f} pp "
                f"[{p0['ci95_lo']:+.2f}, {p0['ci95_hi']:+.2f}] n10/n01={p0['n10_a_only']}/{p0['n01_b_only']} "
                f"p={_fmt_p(p0['mcnemar_p'])} (def={pd['diff_pp']:+.2f}, shf={ps['diff_pp']:+.2f})"
            )


if __name__ == "__main__":
    main()
