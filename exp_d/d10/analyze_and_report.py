#!/usr/bin/env python3
"""D10 Unified Statistical Analysis (`exp_d/d10/outputs/d10_summary.json`).

Aggregates Phase 0, Pretrain overhead & encoder/router/diff/rel gradient audits,
Phase 0 Repeat, Offline, Relation Pool Audit, D6.3, Container Probe, D6.1,
Downstream 5% S5 BC policy metrics, 120-ep refined 6-way `wp` physical breakdown,
and Official MuJoCo N=1,000 + CF + NoDemo closed-loop evaluation with paired
Exact McNemar & 95% Bootstrap CIs against:
  - `d10_relational` vs `d10_diff` (Arm B vs Arm A)
  - `d3_cell_reuse` (Combo 44.6%, Chain 52.7%)
  - `lam_base`
  - `d6_norm`
  - `d81_aligned`
  - `d9_selective`
  - `d91_selective` & `d91_shuffled`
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
from exp_d.d4_4.analyze_and_report import _extract_combo_detailed_splits, _has_eval
from exp_d.d6.analyze_and_report import _paired_combo_subset
from exp_d.d9.analyze_and_report import _extract_chain_stage_breakdown

from exp_d.d10 import (
    BASELINE_MODELS,
    D10_DIAG_DIR,
    D10_OUTPUT_DIR,
    D10_PHASE0_DIR,
    D3_CELL_REUSE_PRETRAIN_DIR,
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
        "arm": cfg.get("arm"),
        "w_diff": cfg.get("w_diff"),
        "w_rel": cfg.get("w_rel"),
        "encoder_params": cfg.get("encoder_params"),
        "reuse_module_params": cfg.get("reuse_module_params"),
        "diff_head_params_train_only": cfg.get("diff_head_params_train_only"),
        "total_trainable_params": cfg.get("total_trainable_params"),
        "device_name": cfg.get("device_name"),
        "storage_device": cfg.get("storage_device"),
        "peak_vram_gib": m.get("peak_vram_gib"),
        "elapsed_sec": m.get("elapsed_sec"),
        "mean_it_per_sec": mean_ips,
        "grad_calibration": m.get("grad_calibration", []),
        "final_val": last_val,
        "export_info": m.get("export_info"),
    }


def _extract_per_task_sr(bm: str, eval_dir: Path) -> Dict[str, Dict[str, Any]]:
    loader = _load_combo_map if bm == "combination" else _load_chain_map
    task_stats: Dict[str, Dict[str, int]] = {}
    for proto in ("default", "shifted"):
        mp = loader(eval_dir, proto)
        if not mp:
            continue
        for (task, _qid), succ in mp.items():
            d = task_stats.setdefault(
                task,
                {"n": 0, "succ": 0, "default_n": 0, "default_s": 0, "shifted_n": 0, "shifted_s": 0},
            )
            d["n"] += 1
            d["succ"] += int(succ)
            d[f"{proto}_n"] += 1
            d[f"{proto}_s"] += int(succ)
    out: Dict[str, Dict[str, Any]] = {}
    for t in sorted(task_stats.keys()):
        d = task_stats[t]
        out[t] = {
            "n": d["n"],
            "succ": d["succ"],
            "sr_pct": round(100.0 * d["succ"] / max(d["n"], 1), 2),
            "default_sr_pct": round(100.0 * d["default_s"] / max(d["default_n"], 1), 2),
            "shifted_sr_pct": round(100.0 * d["shifted_s"] / max(d["shifted_n"], 1), 2),
        }
    return out


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D10 Unified Statistical Summary Generator")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    reg = _arm_registry(args.seed)
    baselines = [
        "lam_base",
        "d3_cell_reuse",
        "d6_norm",
        "d81_aligned",
        "d9_selective",
        "d91_shuffled",
        "d91_selective",
    ]
    all_arms = baselines + ["d10_diff", "d10_relational"]

    summary: Dict[str, Any] = {
        "seed": args.seed,
        "phase0": _load_json(D10_PHASE0_DIR / "phase0_diag.json"),
        "phase0_repeat": _load_json(D10_DIAG_DIR / "phase0_repeat" / f"d10_phase0_repeat_seed{args.seed}.json"),
        "pretrain_overhead": {
            arm: _extract_pretrain_overhead(reg[arm]["pre"])
            for arm in ("d3_cell_reuse", "d10_diff", "d10_relational")
        },
        "offline": _load_json(D10_DIAG_DIR / "offline" / f"d10_offline_summary_seed{args.seed}.json"),
        "rel_audit": _load_json(D10_DIAG_DIR / "rel_audit" / f"d10_rel_audit_seed{args.seed}.json"),
        "d63": _load_json(D10_DIAG_DIR / "d63" / f"d10_d63_summary_seed{args.seed}.json"),
        "container_probe": _load_json(
            D10_DIAG_DIR / "container" / f"same_loc_container_probe_seed{args.seed}.json"
        ),
        "d61_probe": _load_json(D10_DIAG_DIR / "d61" / f"d10_d61_probe_summary_seed{args.seed}.json"),
        "wp_breakdown": {
            arm: _load_json(D10_DIAG_DIR / "wp_breakdown" / arm / "wp_refined_summary.json")
            for arm in ("d10_diff", "d10_relational")
        },
        "policies": {"combination": {}, "chain": {}},
        "eval": {"combination": {}, "chain": {}},
        "per_task_sr": {"combination": {}, "chain": {}},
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
                summary["per_task_sr"][bm][arm] = _extract_per_task_sr(bm, edir)
                if bm == "combination":
                    summary["combo_splits"][arm] = _extract_combo_detailed_splits(edir)
                else:
                    summary["chain_stages"][arm] = _extract_chain_stage_breakdown(edir)

    pairs = [("d10_relational", "d10_diff")] + [
        (arm, b) for arm in ("d10_diff", "d10_relational") for b in baselines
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

    out_path = D10_OUTPUT_DIR / "d10_summary.json"
    atomic_write_json(summary, out_path)
    print(f"[D10Analyze] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
