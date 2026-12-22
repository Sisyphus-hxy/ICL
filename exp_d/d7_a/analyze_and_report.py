#!/usr/bin/env python3
"""D7.A Unified Statistical Analysis (`exp_d/d7_a/outputs/d7a_summary.json`).

Compares `d7a_w1` (W=1, 1.6s) and `d7a_w2` (W=2, 2.4s) against ALL required baselines:
  - `d3_cell_reuse` (W=0, primary base control)
  - `lam_base`      (`dino32_base`, Reuse OFF)
  - `raw_125hz`     (`Raw 1.25Hz`)
  - `raw_5hz`       (`Raw 5Hz Q4x4`)
  - `d2_e38b`       (`D2 E38-B`)

Aggregates:
  1. Pretrain compute & VRAM overhead (`it/s`, `step_ms`, `peak_vram_gib`, `elapsed_sec`, params, export_sec).
  2. Offline / D6.3 / Same-Location Different-Container / D6.1 / Real-vs-Masked History diagnostics.
  3. Downstream 37.54M Diffusion Policy validation metrics (Combo 20K, Chain 32,178).
  4. Official MuJoCo N=1,000 Closed-Loop Evaluation:
     - Combo: Default, Shifted, Pooled SR, post-grasp cSR, BiB / Non-BiB SR, `wb / wp / ng`, CF, NoDemo.
     - Chain: Default, Shifted, Pooled SR, CF_DFR, CF_OrigSR, NoDemo, stage failure breakdown (`s1_to/s1_reg/grasp_no_sg/ng`).
     - Paired McNemar p-values & 95% bootstrap CIs (overall, BiB, Non-BiB).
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

from exp_d.d7_a import (
    BASELINE_MODELS,
    D3_CELL_REUSE_PRETRAIN_DIR,
    D7A_DIAG_DIR,
    D7A_OUTPUT_DIR,
    D7A_REPR_DIR,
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
    return {
        "label": cfg.get("label"),
        "history_chunks": cfg.get("history_chunks", 0),
        "window_frames_s4": cfg.get("window_frames_s4", 4),
        "st_tokens_per_chunk": cfg.get("st_tokens_per_chunk", 128),
        "encoder_params": cfg.get("encoder_params"),
        "extra_temporal_pos_params": cfg.get("extra_temporal_pos_params", 0),
        "total_trainable_params": cfg.get("total_trainable_params"),
        "device_name": cfg.get("device_name"),
        "peak_vram_gib": m.get("peak_vram_gib"),
        "elapsed_sec": m.get("elapsed_sec"),
        "mean_it_per_sec": m.get("mean_it_per_sec", mean_ips),
        "mean_step_ms": m.get("mean_step_ms", round(1000.0 / mean_ips, 2) if mean_ips else None),
        "export_info": m.get("export_info"),
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D7.A Statistical Summary Generator")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    reg = _arm_registry(args.seed)
    all_arms = ["raw_125hz", "raw_5hz", "lam_base", "d2_e38b", "d3_cell_reuse", "d7a_w1", "d7a_w2"]

    summary: Dict[str, Any] = {
        "seed": args.seed,
        "pretrain_overhead": {
            arm: _extract_pretrain_overhead(reg[arm]["pre"])
            for arm in ("d3_cell_reuse", "d7a_w1", "d7a_w2")
        },
        "offline": _load_json(D7A_REPR_DIR / f"d7a_offline_summary_seed{args.seed}.json"),
        "d63": _load_json(D7A_DIAG_DIR / "d63" / f"d7a_d63_summary_seed{args.seed}.json"),
        "container_probe": _load_json(D7A_DIAG_DIR / "container" / f"same_loc_container_probe_seed{args.seed}.json"),
        "d61_probe": _load_json(D7A_DIAG_DIR / "d61" / f"d7a_d61_probe_summary_seed{args.seed}.json"),
        "policies": {"combination": {}, "chain": {}},
        "eval": {"combination": {}, "chain": {}},
        "combo_splits": {},
        "chain_post_grasp": {},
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

    baselines_for_pair = ["d3_cell_reuse", "lam_base", "raw_125hz", "raw_5hz", "d2_e38b"]
    combo_pairs = [("d7a_w2", "d7a_w1")] + [
        (arm, b) for arm in ("d7a_w1", "d7a_w2") for b in baselines_for_pair
    ]
    for a, b in combo_pairs:
        ea, eb = reg[a]["eval"]["combination"], reg[b]["eval"]["combination"]
        if ea is not None and eb is not None and _has_eval(ea) and _has_eval(eb):
            res = _compare_pair(_load_combo_map, reg[a]["label"], ea, reg[b]["label"], eb)
            res["bib"] = _paired_combo_subset(ea, eb, bib_only=True)
            res["non_bib"] = _paired_combo_subset(ea, eb, bib_only=False)
            summary["paired"]["combination"][f"{a}_vs_{b}"] = res

    chain_pairs = [("d7a_w2", "d7a_w1")] + [
        (arm, b) for arm in ("d7a_w1", "d7a_w2") for b in baselines_for_pair
    ]
    for a, b in chain_pairs:
        ea, eb = reg[a]["eval"]["chain"], reg[b]["eval"]["chain"]
        if ea is not None and eb is not None and _has_eval(ea) and _has_eval(eb):
            summary["paired"]["chain"][f"{a}_vs_{b}"] = _compare_pair(
                _load_chain_map, reg[a]["label"], ea, reg[b]["label"], eb
            )

    out_path = D7A_OUTPUT_DIR / "d7a_summary.json"
    atomic_write_json(summary, out_path)
    print(f"[D7.AAnalyze] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
