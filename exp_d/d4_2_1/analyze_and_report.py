#!/usr/bin/env python3
"""D4.2.1 Unified Analysis & Comparison Generator (`exp_d/d4_2_1/outputs/d421_summary.json`).

Compares read-only baselines (`d41_full`, `d42_l_v3`, `d42_ln_lite`) against all D4.2.1 arms across:
  - Primary endpoints: Combination SR (> 44.3%), Goal Chain SR (> 52.8%), McNemar p-values & 95% CIs
  - Failure modes: Combo `wp`, `ng`, `wb`; Chain `grasp_no_sg`, `s1_to`, `s1_reg`, `ng`, `CF DFR`
  - Core protection metrics: separate Chain/Combo `eRank`, `Anisotropy`, `ReferenceReader mean_max_w`
    (val & closed-loop), `Act R^2`, `Obj R^2`, `Wrong/Cross`, `Same-BG Stage Margin`
"""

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
from exp_d.d2.analyze_and_report import _compare_pair, _summarize_policy_metrics
from exp_d.d4_1 import D41_REPR_DIR
from exp_d.d4_2 import D42_DIAG_DIR, D42_REPR_DIR
from exp_d.d4_2.analyze_and_report import _extract_pretrain_final

from exp_d.d4_2_1 import (
    D421_DIAG_DIR,
    D421_OUTPUT_DIR,
    D421_REPR_DIR,
    DEFAULT_SEED,
    READONLY_REF_ARMS,
    VARIANT_SPECS,
    ensure_dirs,
    variant_eval_dir,
    variant_policy_dir,
    variant_pretrain_dir,
)


def _arm_label(arm: str) -> str:
    base_labels = {
        "d41_full": "D4.1-Full (28K)",
        "d42_l_v3": "D4.2-L v3 (28K)",
        "d42_ln_lite": "D4.2-LN-lite (28K)",
    }
    if arm in base_labels:
        return base_labels[arm]
    if arm in VARIANT_SPECS:
        return VARIANT_SPECS[arm]["label"]
    return arm


def _pct(v: Any) -> str:
    return "—" if v is None else f"{float(v):.1f}%"


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument(
        "--arms",
        nargs="+",
        default=list(READONLY_REF_ARMS)
        + ["d421_cond_b", "d421_m030", "d421_m045", "d421_m055", "d421_tan_m030", "d421_tan_m045", "d421_tan_m055"],
    )
    args = p.parse_args()
    seed = int(args.seed)

    d41_repr = _load_json(D41_REPR_DIR / f"repr_summary_seed{seed}.json") or {}
    d42_repr = _load_json(D42_REPR_DIR / f"repr_summary_seed{seed}.json") or {}
    d421_repr = _load_json(D421_REPR_DIR / f"repr_summary_seed{seed}.json") or {}
    d42_diag = _load_json(D42_DIAG_DIR / f"graph_diag_seed{seed}.json") or {}
    d421_diag = _load_json(D421_DIAG_DIR / f"graph_diag_seed{seed}.json") or {}

    summary: Dict[str, Any] = {
        "seed": seed,
        "arms": {},
        "comparisons": {"combination": [], "chain": []},
    }

    present_eval: Dict[str, List[str]] = {"combination": [], "chain": []}
    for key in args.arms:
        pre_dir = variant_pretrain_dir(key, seed)
        pol_dirs = {bm: variant_policy_dir(key, bm, seed) for bm in ("combination", "chain")}
        ev_dirs = {bm: variant_eval_dir(key, bm, seed) for bm in ("combination", "chain")}

        ev_dict = {}
        for bm in ("combination", "chain"):
            ev = summarize_eval_dir(bm, ev_dirs[bm])
            ev_dict[bm] = ev
            if ev.get("default") is not None and ev.get("shifted") is not None:
                present_eval[bm].append(key)

        if key == "d41_full":
            r_entry = (d41_repr.get("d41_full") or d42_repr.get("d41_full") or {}).get("benchmarks") or {}
            g_entry = d42_diag.get("d41_full") or {}
        elif key in ("d42_l_v3", "d42_ln_lite"):
            r_entry = (d42_repr.get(key) or {}).get("benchmarks") or {}
            g_entry = d42_diag.get(key) or {}
        else:
            r_entry = (d421_repr.get(key) or {}).get("benchmarks") or {}
            g_entry = d421_diag.get(key) or {}

        summary["arms"][key] = {
            "label": _arm_label(key),
            "pretrain": _extract_pretrain_final(pre_dir),
            "repr": r_entry,
            "graph_diag": g_entry,
            "policy": {bm: _summarize_policy_metrics(pol_dirs[bm]) for bm in ("combination", "chain")},
            "eval": ev_dict,
        }

    # Build paired comparisons: every D4.2.1 arm vs each baseline + vs d421_cond_b
    d421_arms = [k for k in args.arms if k not in READONLY_REF_ARMS]
    cand_pairs = []
    for a in d421_arms:
        for b in ("d41_full", "d42_l_v3", "d42_ln_lite"):
            cand_pairs.append((a, b))
        if a != "d421_cond_b" and "d421_cond_b" in args.arms:
            cand_pairs.append((a, "d421_cond_b"))

    for bm, loader in (("combination", _load_combo_map), ("chain", _load_chain_map)):
        for a, b in cand_pairs:
            if a in present_eval[bm] and b in present_eval[bm]:
                pa = variant_eval_dir(a, bm, seed)
                pb = variant_eval_dir(b, bm, seed)
                summary["comparisons"][bm].append(
                    _compare_pair(loader, _arm_label(a), pa, _arm_label(b), pb)
                )

    out_path = D421_OUTPUT_DIR / "d421_summary.json"
    atomic_write_json(summary, out_path)
    print(f"[D4.2.1Analyze] Saved {out_path}", flush=True)

    print("\n=== RANK PROTECTION & OFFLINE DIAGNOSTICS (SEPARATE CHAIN vs COMBO) ===")
    for key in args.arms:
        a = summary["arms"][key]
        gd = (a.get("graph_diag") or {}).get("benchmarks") or {}
        rp = a.get("repr") or {}
        if not gd:
            continue
        ch_g = gd["chain"]["z_op_geom"]
        co_g = gd["combination"]["z_op_geom"]
        ch_sbg = gd["chain"]["same_bg_stage"]
        co_sbg = gd["combination"]["same_bg_stage"]
        ch_act = rp.get("chain", {}).get("z_op", {}).get("act_r2", 0.0)
        ch_obj = rp.get("chain", {}).get("z_op", {}).get("obj_r2", 0.0)
        co_act = rp.get("combination", {}).get("z_op", {}).get("act_r2", 0.0)
        co_obj = rp.get("combination", {}).get("z_op", {}).get("obj_r2", 0.0)
        print(
            f"  {a['label']:26s} | Ch: eRank={ch_g['erank_tok']:6.2f} aniso={ch_g['aniso']:.4f} "
            f"SameBG(cos={ch_sbg['cos_stage_margin']:+.4f},u={ch_sbg['u_stage_margin']:+.4f}) Act/Obj={ch_act:.4f}/{ch_obj:.4f} | "
            f"Co: eRank={co_g['erank_tok']:6.2f} aniso={co_g['aniso']:.4f} "
            f"SameBG(cos={co_sbg['cos_stage_margin']:+.4f},u={co_sbg['u_stage_margin']:+.4f}) Act/Obj={co_act:.4f}/{co_obj:.4f}"
        )

    for bm in ("combination", "chain"):
        print(f"\n=== {bm.upper()} CLOSED-LOOP (N=1,000) & POLICY DIAGNOSTICS ===")
        for key in args.arms:
            a = summary["arms"][key]
            ev = a["eval"][bm]
            po = a["policy"][bm] or {}
            if ev.get("pooled_def_shf") is None:
                continue
            ft = ev.get("failure_types_def_shf") or {}
            wc = po.get("wrong_demo_ratio")
            wc_s = f"{wc:.3f}x" if wc is not None else "—"
            mw_cl = ev.get("mean_max_w")
            mw_s = f"{mw_cl:.4f}" if mw_cl is not None else "—"
            if bm == "combination":
                print(
                    f"  {a['label']:26s}: def={_pct(ev.get('default'))} shf={_pct(ev.get('shifted'))} "
                    f"pooled={_pct(ev.get('pooled_def_shf'))} CF={_pct(ev.get('counterfactual'))} "
                    f"NoDemo={_pct(ev.get('no_demo'))} | W/C={wc_s} cl_maxw={mw_s} | "
                    f"wb={ft.get('wrong_bowl_grasped', 0)} wp={ft.get('grasped_wrong_place_or_drop', 0)} "
                    f"ng={ft.get('never_grasped_approach_fail', 0)}"
                )
            else:
                print(
                    f"  {a['label']:26s}: def={_pct(ev.get('default'))} shf={_pct(ev.get('shifted'))} "
                    f"pooled={_pct(ev.get('pooled_def_shf'))} CF_DFR={_pct(ev.get('cf_dfr'))} "
                    f"OrigSR={_pct(ev.get('cf_orig_sr'))} NoDemo={_pct(ev.get('no_demo'))} | "
                    f"W/C={wc_s} cl_maxw={mw_s} | s1_to={ft.get('step1_only_timeout', 0)} "
                    f"s1_reg={ft.get('step1_regressed', 0)} grasp_no_sg={ft.get('grasped_no_subgoal', 0)} "
                    f"ng={ft.get('never_grasped_or_approach_fail', 0)}"
                )
        if summary["comparisons"][bm]:
            print(f"  --- Paired McNemar ({bm}) ---")
            for c in summary["comparisons"][bm]:
                p0, pd, ps = c["pooled"], c["default"], c["shifted"]
                print(
                    f"  {c['comparison']:48s}: {p0['diff_pp']:+.2f} pp "
                    f"[{p0['ci95_lo']:+.2f}, {p0['ci95_hi']:+.2f}] n10/n01={p0['n10_a_only']}/{p0['n01_b_only']} "
                    f"p={_fmt_p(p0['mcnemar_p'])} (def={pd['diff_pp']:+.2f}, shf={ps['diff_pp']:+.2f})"
                )


if __name__ == "__main__":
    main()
