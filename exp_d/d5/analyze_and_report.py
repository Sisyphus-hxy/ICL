#!/usr/bin/env python3
"""D5 Unified Closed-Loop, Physical Placement & Statistical Analysis (`exp_d/d5/outputs/d5_summary.json`).

Computes ALL required diagnostics for D5 — Asymmetric Resolution Robot ICL:
  1. Paired comparisons against each group's historical Query 4x4 counterpart
     (`D5-E38B vs D2 E38-B`, `D5-CellReuse vs D3-CellReuse`, `D5-Relation vs D4.4 Arm A`),
     plus pairwise comparisons among the 4 D5 arms (and `D5-Base` vs all pretrained encoders):
     SR, Δpp, exact two-sided McNemar p, and 95% bootstrap CI (`N=1,000`).
  2. Combination Bowl-in-Bowl (`N=300`) vs Non-Bowl-in-Bowl (`N=700`) SR (with paired McNemar),
     Post-Grasp Conditional SR (`[95% Wilson CI]`), `wb / wp / ng`, CF, NoDemo.
  3. 120-episode physical placement diagnosis (`eval_wp_breakdown.py` + historical D4.3.1/D4.4):
     release horizontal error (`rel_xy`), min XY, near-goal offset, collision/knock/tip/bounce,
     and high-release (`z_excess > 9.5 cm`).
  4. Goal Chain `CF_DFR`, `CF OrigSR`, `NoDemo`, `s1_to / s1_reg / grasp_no_sg / ng`, post-grasp SR.
  5. Offline `MSE10`, `Wrong/Cross`, `NoDemo/Cross`, attention diagnostics (`max_w`, `chunk_max_w`,
     `sink_mass`, `alpha_m`, layer entropy), and compute cost (params, tokens, VRAM, latency).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from exp_d.d4_4.analyze_and_report import (
    _extract_chain_post_grasp,
    _extract_combo_detailed_splits,
    _has_eval,
    _is_bowl_in_bowl_task,
)

from exp_d.d5 import (
    D5_DIAG_DIR,
    D5_OUTPUT_DIR,
    DEFAULT_SEED,
    HISTORICAL_4X4_REGISTRY,
    VARIANT_SPECS,
    variant_eval_dir,
    variant_policy_dir,
)


def _arm_paths(arm: str, seed: int) -> Dict[str, Any]:
    if arm in HISTORICAL_4X4_REGISTRY:
        reg = HISTORICAL_4X4_REGISTRY[arm]
        return {
            "label": reg["label"],
            "is_d5": False,
            "pol": {bm: Path(reg["policy_dir"][bm]) for bm in ("combination", "chain")},
            "eval": {bm: Path(reg["eval_dir"][bm]) for bm in ("combination", "chain")},
        }
    spec = VARIANT_SPECS[arm]
    return {
        "label": spec["short_label"],
        "is_d5": True,
        "pol": {bm: variant_policy_dir(arm, bm, seed) for bm in ("combination", "chain")},
        "eval": {bm: variant_eval_dir(arm, bm, seed) for bm in ("combination", "chain")},
    }


def _summarize_d5_extra(pol_dir: Path, eval_dir: Path) -> Dict[str, Any]:
    cfg = _load_json(pol_dir / "config.json") or {}
    met = _load_json(pol_dir / "metrics.json") or {}
    rdiag = _load_json(pol_dir / "reader_diagnostics.json") or {}
    sdiag_def = _load_json(eval_dir / "default" / "server_diagnostics.json") or {}
    sdiag_shf = _load_json(eval_dir / "shifted" / "server_diagnostics.json") or {}

    hist = met.get("history") or []
    its = [float(h["it_per_sec"]) for h in hist if "it_per_sec" in h]
    best_val = met.get("best_val") or {}
    layers = rdiag.get("layers") or []
    ent_mean = round(float(np.mean([l["attn_entropy"] for l in layers])), 4) if layers else None

    return {
        "trainable_params": cfg.get("trainable_params"),
        "num_query_tokens": cfg.get("num_query_tokens", 64),
        "demo_mode": cfg.get("demo_mode", "chunk_32"),
        "demo_token_stats": cfg.get("demo_token_stats"),
        "peak_vram_gib": met.get("peak_vram_gib"),
        "elapsed_min": round(float(met["elapsed_sec"]) / 60.0, 1) if met.get("elapsed_sec") else None,
        "mean_it_per_sec": round(float(np.mean(its)), 2) if its else None,
        "val_chunk_max_w": (best_val.get("losses") or {}).get("chunk_max_w"),
        "alpha_m": best_val.get("alpha_m"),
        "reader_attn_entropy_mean": ent_mean,
        "reader_last_sink_mass": rdiag.get("last_layer_sink_mass"),
        "cl_b1_benchmark": sdiag_def.get("b1_benchmark"),
        "cl_b1_median_ms": sdiag_def.get("b1_median_ms"),
        "cl_avg_batch_dinov2_ms": sdiag_def.get("avg_batch_dinov2_ms"),
        "cl_avg_batch_policy_ms": sdiag_def.get("avg_batch_policy_ms"),
        "cl_avg_batch_total_ms": sdiag_def.get("avg_batch_total_ms"),
        "cl_mean_chunk_max_w_def": sdiag_def.get("mean_chunk_max_w"),
        "cl_mean_chunk_max_w_shf": sdiag_shf.get("mean_chunk_max_w"),
        "cl_server_peak_vram_gib": sdiag_def.get("server_peak_vram_gib"),
        "cl_prompt_step_stats": sdiag_def.get("prompt_step_stats"),
    }


def _compare_combo_split(
    label_a: str,
    dir_a: Path,
    label_b: str,
    dir_b: Path,
    *,
    bowl_in_bowl: bool,
) -> Dict[str, Any]:
    """Paired McNemar on Bowl-in-Bowl (N=300) or Non-Bowl-in-Bowl (N=700) Combination subset."""
    from scipy.stats import binomtest

    def _load_sub(d: Path) -> Dict[Tuple[str, str, int], int]:
        out: Dict[Tuple[str, str, int], int] = {}
        for proto in ("default", "shifted"):
            csv_p = d / proto / "rollout_results.csv"
            if not csv_p.is_file():
                csv_p = d / proto / "episodes.csv"
            if not csv_p.is_file():
                continue
            with open(csv_p) as f:
                for r in csv.DictReader(f):
                    tname = str(r.get("task") or r.get("task_name") or "")
                    if _is_bowl_in_bowl_task(tname) != bowl_in_bowl:
                        continue
                    lay = int(r.get("layout", r.get("query_idx", r.get("ep_idx", 0))))
                    s = 1 if str(r.get("success", "")).lower() in ("1", "true") else 0
                    out[(proto, tname, lay)] = s
        return out

    ma = _load_sub(dir_a)
    mb = _load_sub(dir_b)
    keys = sorted(set(ma.keys()) & set(mb.keys()))
    if not keys:
        return {}
    a = np.array([ma[k] for k in keys], dtype=np.int32)
    b = np.array([mb[k] for k in keys], dtype=np.int32)
    n = len(keys)
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    diff_pp = 100.0 * float((a - b).mean())
    p_val = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    rng = np.random.default_rng(202605)
    diffs = a - b
    boot = rng.choice(diffs, size=(4000, n), replace=True).mean(axis=1) * 100.0
    ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return {
        "comparison": f"{label_a} vs {label_b}",
        "subset": "bowl_in_bowl" if bowl_in_bowl else "non_bowl_in_bowl",
        "n": n,
        "a_sr_pct": round(100.0 * float(a.mean()), 2),
        "b_sr_pct": round(100.0 * float(b.mean()), 2),
        "diff_pp": round(diff_pp, 2),
        "ci95_lo": round(ci_lo, 2),
        "ci95_hi": round(ci_hi, 2),
        "n10_a_only": n10,
        "n01_b_only": n01,
        "mcnemar_p": p_val,
    }


def _load_wp_refined(key: str) -> Dict[str, Any]:
    # 1. Check D5 diagnostics dir first
    p_d5 = D5_DIAG_DIR / "wp_breakdown" / key / "wp_refined_summary.json"
    if p_d5.is_file():
        return _load_json(p_d5) or {}
    # 2. Check D4.4 diagnostics dir (for d44_arm_a)
    p_d44 = REPO_ROOT / "exp_d/d4_4/outputs/diagnostics/wp_breakdown" / key / "wp_refined_summary.json"
    if p_d44.is_file():
        d = _load_json(p_d44) or {}
        # Enrich with physics distance stats from episodes_all.json if missing
        ep_p = p_d44.parent / "episodes_all.json"
        if ep_p.is_file() and "physics_wp" not in d:
            from exp_d.d5.eval_wp_breakdown import _dist_stats

            rows = json.loads(ep_p.read_text())
            s_rows = [r for r in rows if r["success"]]
            w_rows = [r for r in rows if (not r["success"]) and r["failure_type"] == "grasped_wrong_place_or_drop"]
            d["physics_all_grasped"] = _dist_stats(s_rows + w_rows)
            d["physics_success"] = _dist_stats(s_rows)
            d["physics_wp"] = _dist_stats(w_rows)
        return d
    # 3. Check D4.3.1 dir (for d3_cell_reuse, d43_unified)
    p_d431_ep = REPO_ROOT / "exp_d/d4_3_1/outputs/p0_placement" / key / "episodes_all.json"
    if p_d431_ep.is_file():
        from exp_d.d5.eval_wp_breakdown import summarize_refined_wp

        # Compute summary directly in memory without modifying d4_3_1 dir
        from exp_d.d4_3_1.analyze_p0_placement import SUBCATS, refine_wp_subcat
        from exp_d.d5.eval_wp_breakdown import _dist_stats
        from collections import Counter

        rows = json.loads(p_d431_ep.read_text())
        N = len(rows)
        succ_rows = [r for r in rows if r["success"]]
        wp_rows_raw = [r for r in rows if (not r["success"]) and r["failure_type"] == "grasped_wrong_place_or_drop"]
        n_succ, n_wp = len(succ_rows), len(wp_rows_raw)
        n_wb = sum(1 for r in rows if (not r["success"]) and r["failure_type"] == "wrong_bowl_grasped")
        n_ng = sum(1 for r in rows if (not r["success"]) and r["failure_type"] == "never_grasped_approach_fail")
        n_grasped = N - n_ng
        sub_c, reason_c = Counter(), Counter()
        for r in wp_rows_raw:
            sc, fr = refine_wp_subcat(r)
            sub_c[sc] += 1
            reason_c[fr] += 1
        loc_exec = sub_c["near_goal_offset"] + sub_c["release_or_collision_fail"]
        return {
            "model": key,
            "n_episodes": N,
            "sr_pct": round(100.0 * n_succ / max(N, 1), 2),
            "cond_sr_pct": round(100.0 * n_succ / max(n_grasped, 1), 2),
            "counts": {"succ": n_succ, "wp": n_wp, "wb": n_wb, "ng": n_ng, "grasped": n_grasped},
            "wp_breakdown_refined": {
                sc: {"count": int(sub_c[sc]), "pct_of_wp": round(100.0 * sub_c[sc] / max(n_wp, 1), 2)}
                for sc in SUBCATS
            },
            "local_exec_count": int(loc_exec),
            "local_exec_pct_of_wp": round(100.0 * loc_exec / max(n_wp, 1), 2),
            "collision_and_high_release": {
                "knocked_goal_container": int(reason_c["knocked_goal_container"]),
                "bowl_tipped_on_rim": int(reason_c["bowl_tipped_on_rim"]),
                "bounced_or_rolled_off_rim": int(reason_c["bounced_or_rolled_off_rim"]),
                "released_too_high": int(reason_c["released_too_high"]),
                "center_release_rim_perch_or_snag": int(reason_c["center_release_rim_perch_or_snag"]),
            },
            "wp_fine_reasons": dict(reason_c.most_common()),
            "wp_minxy_le_10cm_pct": round(
                100.0 * sum(1 for r in wp_rows_raw if float(r["min_d_goal_xy_m"]) <= 0.10) / max(n_wp, 1),
                2,
            ),
            "physics_all_grasped": _dist_stats(succ_rows + wp_rows_raw),
            "physics_success": _dist_stats(succ_rows),
            "physics_wp": _dist_stats(wp_rows_raw),
        }
    return {}


def _pct(v: Any) -> str:
    return "—" if v is None else f"{float(v):.1f}%"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()
    seed = int(args.seed)

    arms = [
        ("d2_base", "D2 DINO-32 Base (Q4x4)"),
        ("d2_e38b", "D2 E38-B (Q4x4)"),
        ("d3_cell_reuse", "D3-CellReuse (Q4x4)"),
        ("d44_arm_a", "D4.4 Arm A (Q4x4)"),
        ("d43_unified", "D4.3-Unified (Q4x4)"),
        ("d5_base", "D5-Base (Q16x16)"),
        ("d5_e38b", "D5-E38B (Q16x16)"),
        ("d5_cell_reuse", "D5-CellReuse (Q16x16)"),
        ("d5_relation", "D5-Relation (Q16x16)"),
    ]

    summary: Dict[str, Any] = {
        "seed": seed,
        "arms": {},
        "comparisons": {"combination": [], "chain": []},
        "combo_subset_comparisons": [],
    }

    for key, label in arms:
        paths = _arm_paths(key, seed)
        ev_combo = summarize_eval_dir("combination", paths["eval"]["combination"]) if _has_eval(paths["eval"]["combination"]) else {}
        ev_chain = summarize_eval_dir("chain", paths["eval"]["chain"]) if _has_eval(paths["eval"]["chain"]) else {}
        combo_splits = _extract_combo_detailed_splits(paths["eval"]["combination"]) if ev_combo else {}
        chain_pg = _extract_chain_post_grasp(ev_chain) if ev_chain else {}
        wp_ref = _load_wp_refined(key)

        summary["arms"][key] = {
            "label": label,
            "is_d5": paths["is_d5"],
            "policy": {bm: _summarize_policy_metrics(paths["pol"][bm]) for bm in ("combination", "chain")},
            "extra": {bm: _summarize_d5_extra(paths["pol"][bm], paths["eval"][bm]) for bm in ("combination", "chain")},
            "eval": {"combination": ev_combo, "chain": ev_chain},
            "combo_splits": combo_splits,
            "chain_post_grasp": chain_pg,
            "wp_refined": wp_ref,
        }

    # Key paired comparisons:
    #   (A) Q16x16 vs own Q4x4 historical counterpart
    #   (B) D5 pretrained Behavior Encoders vs D5-Base (raw 4x4 DINO demo)
    #   (C) Pairwise among D5 pretrained Behavior Encoders
    #   (D) D5 vs D4.3-Unified (previous Combo best) & D2 Base
    pairs: List[Tuple[str, str]] = [
        ("d5_e38b", "d2_e38b"),
        ("d5_cell_reuse", "d3_cell_reuse"),
        ("d5_relation", "d44_arm_a"),
        ("d5_base", "d2_base"),
        ("d5_base", "d2_e38b"),
        ("d5_e38b", "d5_base"),
        ("d5_cell_reuse", "d5_base"),
        ("d5_relation", "d5_base"),
        ("d5_cell_reuse", "d5_e38b"),
        ("d5_relation", "d5_e38b"),
        ("d5_relation", "d5_cell_reuse"),
        ("d5_e38b", "d43_unified"),
        ("d5_cell_reuse", "d43_unified"),
        ("d5_relation", "d43_unified"),
    ]
    labels = dict(arms)
    for bm, loader in (("combination", _load_combo_map), ("chain", _load_chain_map)):
        for a, b in pairs:
            pa = _arm_paths(a, seed)["eval"][bm]
            pb = _arm_paths(b, seed)["eval"][bm]
            if _has_eval(pa) and _has_eval(pb):
                summary["comparisons"][bm].append(_compare_pair(loader, labels[a], pa, labels[b], pb))

    for a, b in pairs:
        pa = _arm_paths(a, seed)["eval"]["combination"]
        pb = _arm_paths(b, seed)["eval"]["combination"]
        if _has_eval(pa) and _has_eval(pb):
            for flag in (True, False):
                res_sub = _compare_combo_split(labels[a], pa, labels[b], pb, bowl_in_bowl=flag)
                if res_sub:
                    summary["combo_subset_comparisons"].append(res_sub)

    D5_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(summary, D5_OUTPUT_DIR / "d5_summary.json")
    print(f"[D5Analyze] Saved {D5_OUTPUT_DIR / 'd5_summary.json'}", flush=True)

    for bm in ("combination", "chain"):
        print(f"\n=== {bm.upper()} CLOSED-LOOP (N=1,000) ===")
        for key, label in arms:
            ev = summary["arms"][key]["eval"][bm]
            if not ev:
                print(f"  {label:26s}: PENDING")
                continue
            ft = ev.get("failure_types_def_shf") or {}
            if bm == "combination":
                cs = summary["arms"][key]["combo_splits"]
                bib = (cs.get("bowl_in_bowl") or {}).get("sr_pct")
                nbib = (cs.get("non_bowl_in_bowl") or {}).get("sr_pct")
                csr = (cs.get("pooled") or {}).get("cond_sr_pct")
                print(
                    f"  {label:26s}: def={_pct(ev.get('default'))} shf={_pct(ev.get('shifted'))} "
                    f"pooled={_pct(ev.get('pooled_def_shf'))} condSR={_pct(csr)} "
                    f"BiB={_pct(bib)} nonBiB={_pct(nbib)} | CF={_pct(ev.get('counterfactual'))} "
                    f"NoD={_pct(ev.get('no_demo'))} | wb={ft.get('wrong_bowl_grasped', 0)} "
                    f"wp={ft.get('grasped_wrong_place_or_drop', 0)} ng={ft.get('never_grasped_approach_fail', 0)}"
                )
            else:
                pg = summary["arms"][key]["chain_post_grasp"]
                print(
                    f"  {label:26s}: def={_pct(ev.get('default'))} shf={_pct(ev.get('shifted'))} "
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
                f"  {c['comparison']:52s}: {p0['diff_pp']:+.2f} pp "
                f"[{p0['ci95_lo']:+.2f}, {p0['ci95_hi']:+.2f}] n10/n01={p0['n10_a_only']}/{p0['n01_b_only']} "
                f"p={_fmt_p(p0['mcnemar_p'])} (def={pd['diff_pp']:+.2f}, shf={ps['diff_pp']:+.2f})"
            )


if __name__ == "__main__":
    main()
