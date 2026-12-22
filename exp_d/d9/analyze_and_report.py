#!/usr/bin/env python3
"""D9 Unified Statistical Analysis (`exp_d/d9/outputs/d9_summary.json`).

Aggregates Phase 0, Pretrain overhead & encoder gradient contributions, Offline / D6.3 /
Selective Audit / Container Probe / D6.1 diagnostics, Downstream 5% S5 BC policy metrics,
120-ep refined 6-way `wp` breakdown, and Official MuJoCo N=1,000 (Default+Shifted) closed-loop
evaluation with paired Exact McNemar & 95% Bootstrap CIs against:
  - `d9_selective` vs `d9_global` (Primary Arm B vs Arm A selective reuse increment)
  - `lam_base`      (Fixed-16 Reuse-OFF baseline)
  - `d2_e38b`       (Chunk-level E38-B Reuse baseline)
  - `d3_cell_reuse` (Primary Active-Cell Reuse baseline: Combo 44.6%, Chain 52.7%)
  - `d6_norm`       (Norm-matched gradient attenuation baseline)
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
from exp_d.d4_3_1.analyze_p0_placement import wilson_ci
from exp_d.d4_4.analyze_and_report import _extract_combo_detailed_splits, _has_eval
from exp_d.d6.analyze_and_report import _paired_combo_subset

from exp_d.d9 import (
    BASELINE_MODELS,
    D3_CELL_REUSE_PRETRAIN_DIR,
    D9_DIAG_DIR,
    D9_OUTPUT_DIR,
    D9_PHASE0_DIR,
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
            "pre": D3_CELL_REUSE_PRETRAIN_DIR if k == "d3_cell_reuse" else None,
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


def _extract_pretrain_overhead(pre_dir: Path | None) -> Dict[str, Any] | None:
    if pre_dir is None or not (pre_dir / "metrics.json").is_file():
        return None
    m = json.loads((pre_dir / "metrics.json").read_text())
    cfg = m.get("config", {})
    hist = m.get("history", [])
    ips_list = [h["it_per_sec"] for h in hist if "it_per_sec" in h]
    mean_ips = round(sum(ips_list) / len(ips_list), 2) if ips_list else None
    last_val = hist[-1]["val"] if hist else {}
    return {
        "label": cfg.get("label"),
        "selective": cfg.get("selective"),
        "encoder_params": cfg.get("encoder_params"),
        "reuse_module_params": cfg.get("reuse_module_params"),
        "total_trainable_params": cfg.get("total_trainable_params"),
        "device_name": cfg.get("device_name"),
        "peak_vram_gib": m.get("peak_vram_gib"),
        "elapsed_sec": m.get("elapsed_sec"),
        "mean_it_per_sec": mean_ips,
        "grad_calibration": m.get("grad_calibration", []),
        "final_val": last_val,
        "export_info": m.get("export_info"),
    }


def _extract_chain_stage_breakdown(eval_dir: Path) -> Dict[str, Any]:
    """Extract exact Goal Chain conditional stage success rates across N=1,000 (default + shifted)."""
    tot_trials = 0
    tot_succ = 0
    tot_s1_ever = 0
    tot_s1_final = 0
    ft_tot: Dict[str, int] = {}
    per_proto: Dict[str, Any] = {}

    for proto in ("default", "shifted"):
        p = eval_dir / proto / "test_summary.json"
        if not p.is_file():
            continue
        js = json.loads(p.read_text())
        tr = int(js["trials"])
        su = int(js["successes"])
        s1e = int(round(float(js.get("step1_ever_rate", 0.0)) * tr))
        s1f = int(round(float(js.get("step1_final_rate", 0.0)) * tr))
        tot_trials += tr
        tot_succ += su
        tot_s1_ever += s1e
        tot_s1_final += s1f
        for fk, fv in (js.get("failure_types") or {}).items():
            ft_tot[fk] = ft_tot.get(fk, 0) + int(fv)
        per_proto[proto] = {
            "trials": tr,
            "sr_pct": round(100.0 * su / max(tr, 1), 2),
            "step1_ever_pct": round(100.0 * s1e / max(tr, 1), 2),
            "step1_final_pct": round(100.0 * s1f / max(tr, 1), 2),
            "step2_given_s1_ever_pct": round(100.0 * su / max(s1e, 1), 2),
        }

    if tot_trials == 0:
        return {}
    ng = int(ft_tot.get("never_grasped_or_approach_fail", 0))
    grasped = tot_trials - ng
    regressed = int(ft_tot.get("step1_regressed", 0))
    return {
        "n": tot_trials,
        "succ": tot_succ,
        "sr_pct": round(100.0 * tot_succ / tot_trials, 2),
        "sr_ci95": list(wilson_ci(tot_succ, tot_trials)),
        "grasp_rate_pct": round(100.0 * grasped / tot_trials, 2),
        "step1_ever_count": tot_s1_ever,
        "step1_ever_pct": round(100.0 * tot_s1_ever / tot_trials, 2),
        "step1_given_grasp_pct": round(100.0 * tot_s1_ever / max(grasped, 1), 2),
        "step1_final_count": tot_s1_final,
        "step1_final_pct": round(100.0 * tot_s1_final / tot_trials, 2),
        "step1_regress_given_s1_ever_pct": round(100.0 * regressed / max(tot_s1_ever, 1), 2),
        "step2_given_s1_ever_pct": round(100.0 * tot_succ / max(tot_s1_ever, 1), 2),
        "step2_given_s1_ever_ci95": list(wilson_ci(tot_succ, tot_s1_ever)),
        "step2_given_s1_final_pct": round(100.0 * tot_succ / max(tot_s1_final, 1), 2),
        "cond_sr_given_grasp_pct": round(100.0 * tot_succ / max(grasped, 1), 2),
        "failure_types": ft_tot,
        "per_proto": per_proto,
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D9 Statistical Summary Generator")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    reg = _arm_registry(args.seed)
    all_arms = ["lam_base", "d2_e38b", "d3_cell_reuse", "d6_norm", "d9_global", "d9_selective"]

    summary: Dict[str, Any] = {
        "seed": args.seed,
        "phase0": _load_json(D9_PHASE0_DIR / "phase0_diag.json"),
        "phase0_unified": _load_json(D9_PHASE0_DIR / "phase0_unified_target_selection.json"),
        "pretrain_overhead": {
            arm: _extract_pretrain_overhead(reg[arm]["pre"])
            for arm in ("d3_cell_reuse", "d9_global", "d9_selective")
        },
        "offline": _load_json(D9_DIAG_DIR / "offline" / f"d9_offline_summary_seed{args.seed}.json"),
        "d63": _load_json(D9_DIAG_DIR / "d63" / f"d9_d63_summary_seed{args.seed}.json"),
        "selective_audit": _load_json(D9_DIAG_DIR / "selective" / f"d9_selective_audit_seed{args.seed}.json"),
        "container_probe": _load_json(
            D9_DIAG_DIR / "container" / f"same_loc_container_probe_seed{args.seed}.json"
        ),
        "d61_probe": _load_json(D9_DIAG_DIR / "d61" / f"d9_d61_probe_summary_seed{args.seed}.json"),
        "wp_breakdown": {
            arm: _load_json(D9_DIAG_DIR / "wp_breakdown" / arm / "wp_refined_summary.json")
            for arm in ("d9_global", "d9_selective")
        },
        "policies": {"combination": {}, "chain": {}},
        "eval": {"combination": {}, "chain": {}},
        "combo_splits": {},
        "chain_stages": {},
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
                    summary["chain_stages"][arm] = _extract_chain_stage_breakdown(edir)

    baselines = ["lam_base", "d2_e38b", "d3_cell_reuse", "d6_norm"]
    pairs = [("d9_selective", "d9_global")] + [
        (arm, b) for arm in ("d9_global", "d9_selective") for b in baselines
    ]

    for a, b in pairs:
        ea, eb = reg[a]["eval"]["combination"], reg[b]["eval"]["combination"]
        if ea is not None and eb is not None and _has_eval(ea) and _has_eval(eb):
            res = _compare_pair(_load_combo_map, reg[a]["label"], ea, reg[b]["label"], eb)
            res["bib"] = _paired_combo_subset(ea, eb, bib_only=True)
            res["non_bib"] = _paired_combo_subset(ea, eb, bib_only=False)
            summary["paired"]["combination"][f"{a}_vs_{b}"] = res

        ea_c, eb_c = reg[a]["eval"]["chain"], reg[b]["eval"]["chain"]
        if ea_c is not None and eb_c is not None and _has_eval(ea_c) and _has_eval(eb_c):
            summary["paired"]["chain"][f"{a}_vs_{b}"] = _compare_pair(
                _load_chain_map, reg[a]["label"], ea_c, reg[b]["label"], eb_c
            )

    out_path = D9_OUTPUT_DIR / "d9_summary.json"
    atomic_write_json(summary, out_path)
    print(f"[D9Analyze] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
