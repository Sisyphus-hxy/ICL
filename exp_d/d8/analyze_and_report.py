#!/usr/bin/env python3
"""D8 Unified Statistical Analysis (`exp_d/d8/outputs/d8_summary.json`).

Compares all five core arms on Combination (`N=1,000 + CF + NoDemo`) and Goal Chain (`N=1,000 + CF + NoDemo`):
  - `lam_base`      (`D2 LAM_Base`, fixed-16 Reuse OFF)
  - `d3_cell_reuse` (`D3-CellReuse`, fixed-16 Active-Cell Reuse ON)
  - `d8_lam`        (`D8-LAM`, variable-duration `d42_mid_cap12`, Reuse OFF)
  - `d8_reuse`      (`D8-Reuse`, variable-duration `d42_mid_cap12`, Active-Cell Reuse ON)
  - `d8_aligned`    (`D8-Aligned`, `D8-Reuse` + within-segment relative temporal progress alignment)

Computes all 5 core comparisons with exact two-sided McNemar p-values & 10,000-resample paired 95% Bootstrap CIs:
  1. `D8-LAM vs LAM_Base`
  2. `D8-Reuse vs D8-LAM`
  3. `D8-Reuse vs D3-CellReuse`
  4. `D8-Aligned vs D8-Reuse`
  5. Reuse increment interaction (Difference-in-Differences):
     `(D8-Reuse - D8-LAM) - (D3-CellReuse - LAM_Base)` and
     `(D8-Aligned - D8-LAM) - (D3-CellReuse - LAM_Base)`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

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
from exp_d.d8 import (
    D2_LAM_BASE_PRETRAIN_DIR,
    D3_CELL_REUSE_PRETRAIN_DIR,
    D8_DIAG_DIR,
    D8_OUTPUT_DIR,
    D8_PHASE0_DIR,
    DEFAULT_SEED,
    VARIANT_SPECS,
    ensure_dirs,
    variant_eval_dir,
    variant_policy_dir,
    variant_pretrain_dir,
)


def _baseline_registry(seed: int) -> Dict[str, Dict[str, Any]]:
    d2_out = REPO_ROOT / "exp_d" / "d2" / "outputs"
    d3_out = REPO_ROOT / "exp_d" / "d3" / "outputs"
    d02_out = REPO_ROOT / "exp_d" / "d0_2_slim4x4" / "outputs"
    d52_out = REPO_ROOT / "exp_d" / "d5_2" / "outputs"
    return {
        "lam_base": {
            "label": "D2 LAM_Base",
            "pre": D2_LAM_BASE_PRETRAIN_DIR,
            "pol": {
                "combination": d2_out / "policies" / "dino32_base" / "combination" / f"seed{seed}",
                "chain": d2_out / "policies" / "dino32_base" / "chain" / f"seed{seed}",
            },
            "eval": {
                "combination": d2_out / "eval" / "dino32_base" / "combination" / f"seed{seed}",
                "chain": d2_out / "eval" / "dino32_base" / "chain" / f"seed{seed}",
            },
        },
        "d3_cell_reuse": {
            "label": "D3-CellReuse",
            "pre": D3_CELL_REUSE_PRETRAIN_DIR,
            "pol": {
                "combination": d3_out / "policies" / "d3_cell_reuse" / "combination" / f"seed{seed}",
                "chain": d3_out / "policies" / "d3_cell_reuse" / "chain" / f"seed{seed}",
            },
            "eval": {
                "combination": d3_out / "eval" / "d3_cell_reuse" / "combination" / f"seed{seed}",
                "chain": d3_out / "eval" / "d3_cell_reuse" / "chain" / f"seed{seed}",
            },
        },
        "raw_125hz": {
            "label": "Raw 1.25Hz Q4x4",
            "pre": None,
            "pol": {
                "combination": d02_out / "policies" / "base_q4" / "combination" / f"seed{seed}",
                "chain": d02_out / "policies" / "base_q4" / "chain" / f"seed{seed}",
            },
            "eval": {
                "combination": d02_out / "eval" / "base_q4" / "combination" / f"seed{seed}",
                "chain": d02_out / "eval" / "base_q4" / "chain" / f"seed{seed}",
            },
        },
        "raw_5hz": {
            "label": "Raw 5Hz Q4x4",
            "pre": None,
            "pol": {
                "combination": d52_out / "eval_a_horizon" / "h12" / "policies" / "base_q4" / "combination" / f"seed{seed}",
                "chain": d52_out / "eval_a_horizon" / "h12" / "policies" / "base_q4" / "chain" / f"seed{seed}",
            },
            "eval": {
                "combination": d52_out / "eval_a_horizon" / "h12" / "eval" / "base_q4" / "combination" / f"seed{seed}",
                "chain": d52_out / "eval_a_horizon" / "h12" / "eval" / "base_q4" / "chain" / f"seed{seed}",
            },
        },
    }


def _arm_registry(seed: int) -> Dict[str, Dict[str, Any]]:
    reg = _baseline_registry(seed)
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


def _load_full_1000_binary(loader: Callable[[Path, str], Dict[Any, int]], eval_dir: Path) -> Dict[Tuple[str, Any], int]:
    out: Dict[Tuple[str, Any], int] = {}
    for proto in ("default", "shifted"):
        m = loader(eval_dir, proto)
        for k, v in m.items():
            out[(proto, k)] = int(v)
    return out


def _paired_did(
    loader: Callable[[Path, str], Dict[Any, int]],
    e_var_reu: Path,
    e_var_lam: Path,
    e_fix_reu: Path,
    e_fix_lam: Path,
    *,
    key_filter: Optional[Callable[[Tuple[str, Any]], bool]] = None,
    n_boot: int = 10000,
    seed: int = 42888,
) -> Dict[str, Any]:
    """Paired Difference-in-Differences: `(VarReuse - VarLAM) - (FixReuse - FixLAM)` on matched episodes."""
    m_vr = _load_full_1000_binary(loader, e_var_reu)
    m_vl = _load_full_1000_binary(loader, e_var_lam)
    m_fr = _load_full_1000_binary(loader, e_fix_reu)
    m_fl = _load_full_1000_binary(loader, e_fix_lam)
    keys = sorted(set(m_vr) & set(m_vl) & set(m_fr) & set(m_fl))
    if key_filter is not None:
        keys = [k for k in keys if key_filter(k)]
    n = len(keys)
    if n == 0:
        return {"n": 0}
    vr = np.array([m_vr[k] for k in keys], dtype=np.float64)
    vl = np.array([m_vl[k] for k in keys], dtype=np.float64)
    fr = np.array([m_fr[k] for k in keys], dtype=np.float64)
    fl = np.array([m_fl[k] for k in keys], dtype=np.float64)
    d_var = vr - vl
    d_fix = fr - fl
    did = d_var - d_fix

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_did = did[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(boot_did, [2.5, 97.5])
    # Two-sided paired bootstrap / sign-test p-value (fraction of centered/bootstrapped crossing 0)
    obs = float(did.mean() * 100.0)
    p_le = float(np.mean(boot_did <= 0.0))
    p_ge = float(np.mean(boot_did >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "n": int(n),
        "var_reuse_sr_pct": round(float(vr.mean() * 100.0), 2),
        "var_lam_sr_pct": round(float(vl.mean() * 100.0), 2),
        "var_reuse_gain_pp": round(float(d_var.mean() * 100.0), 2),
        "fix_reuse_sr_pct": round(float(fr.mean() * 100.0), 2),
        "fix_lam_sr_pct": round(float(fl.mean() * 100.0), 2),
        "fix_reuse_gain_pp": round(float(d_fix.mean() * 100.0), 2),
        "did_pp": round(obs, 2),
        "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        "p_boot_two_sided": round(p_two, 5),
    }


def _combo_is_bib_key(k: Tuple[str, Any]) -> bool:
    # k = (proto, (task, ep_idx))
    task = str(k[1][0]).lower() if isinstance(k[1], tuple) else str(k[1]).lower()
    return "in_the_black_bowl" in task


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D8 Statistical Summary Generator")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    reg = _arm_registry(args.seed)
    all_arms = ["lam_base", "d3_cell_reuse", "d8_lam", "d8_reuse", "d8_aligned", "raw_125hz", "raw_5hz"]

    summary: Dict[str, Any] = {
        "seed": args.seed,
        "phase0": _load_json(D8_PHASE0_DIR / "phase0_summary.json"),
        "pretrain": {},
        "offline_diag": _load_json(D8_DIAG_DIR / f"d8_d61_d63_diag_seed{args.seed}.json"),
        "policies": {"combination": {}, "chain": {}},
        "eval": {"combination": {}, "chain": {}},
        "combo_splits": {},
        "chain_post_grasp": {},
        "paired": {"combination": {}, "chain": {}},
        "reuse_increment_did": {"combination": {}, "chain": {}},
    }

    for arm in ("lam_base", "d3_cell_reuse", "d8_lam", "d8_reuse", "d8_aligned"):
        pdir = reg[arm]["pre"]
        if pdir is not None and (pdir / "metrics.json").is_file():
            md = json.loads((pdir / "metrics.json").read_text())
            last_h = md.get("history", [])[-1] if md.get("history") else {}
            summary["pretrain"][arm] = {
                "config": md.get("config", {}),
                "peak_vram_gib": md.get("peak_vram_gib"),
                "elapsed_sec": md.get("elapsed_sec"),
                "compute_budget": md.get("compute_budget"),
                "export_info": md.get("export_info"),
                "grad_calib_history": md.get("grad_calib_history"),
                "final_step": last_h.get("step"),
                "final_it_per_sec": last_h.get("it_per_sec"),
                "final_train_avg": last_h.get("train_avg"),
                "final_val": last_h.get("val"),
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

    core_pairs: List[Tuple[str, str]] = [
        # 1. D8-LAM vs LAM_Base
        ("d8_lam", "lam_base"),
        # 2. D8-Reuse vs D8-LAM
        ("d8_reuse", "d8_lam"),
        # 3. D8-Reuse vs D3-CellReuse
        ("d8_reuse", "d3_cell_reuse"),
        # 4. D8-Aligned vs D8-Reuse
        ("d8_aligned", "d8_reuse"),
        # Extra direct comparisons
        ("d8_aligned", "d8_lam"),
        ("d8_aligned", "d3_cell_reuse"),
        ("d8_aligned", "lam_base"),
        ("d8_reuse", "lam_base"),
        ("d8_lam", "d3_cell_reuse"),
        ("d3_cell_reuse", "lam_base"),
        # Historical raw references
        ("d8_reuse", "raw_125hz"),
        ("d8_aligned", "raw_125hz"),
        ("d8_reuse", "raw_5hz"),
        ("d8_aligned", "raw_5hz"),
    ]

    for a, b in core_pairs:
        ea_c, eb_c = reg[a]["eval"]["combination"], reg[b]["eval"]["combination"]
        if ea_c is not None and eb_c is not None and _has_eval(ea_c) and _has_eval(eb_c):
            res = _compare_pair(_load_combo_map, reg[a]["label"], ea_c, reg[b]["label"], eb_c)
            res["bib"] = _paired_combo_subset(ea_c, eb_c, bib_only=True)
            res["non_bib"] = _paired_combo_subset(ea_c, eb_c, bib_only=False)
            summary["paired"]["combination"][f"{a}_vs_{b}"] = res

        ea_h, eb_h = reg[a]["eval"]["chain"], reg[b]["eval"]["chain"]
        if ea_h is not None and eb_h is not None and _has_eval(ea_h) and _has_eval(eb_h):
            summary["paired"]["chain"][f"{a}_vs_{b}"] = _compare_pair(
                _load_chain_map, reg[a]["label"], ea_h, reg[b]["label"], eb_h
            )

    # 5. Difference-in-Differences (Reuse increment: Variable vs Fixed)
    did_specs = [
        ("d8_reuse_minus_d8_lam__vs__d3_minus_lam_base", "d8_reuse", "d8_lam", "d3_cell_reuse", "lam_base"),
        ("d8_aligned_minus_d8_lam__vs__d3_minus_lam_base", "d8_aligned", "d8_lam", "d3_cell_reuse", "lam_base"),
    ]
    for name, vr, vl, fr, fl in did_specs:
        ec = [reg[x]["eval"]["combination"] for x in (vr, vl, fr, fl)]
        if all(e is not None and _has_eval(e) for e in ec):
            summary["reuse_increment_did"]["combination"][name] = {
                "overall": _paired_did(_load_combo_map, ec[0], ec[1], ec[2], ec[3]),
                "bib": _paired_did(
                    _load_combo_map, ec[0], ec[1], ec[2], ec[3], key_filter=_combo_is_bib_key
                ),
                "non_bib": _paired_did(
                    _load_combo_map, ec[0], ec[1], ec[2], ec[3], key_filter=lambda k: not _combo_is_bib_key(k)
                ),
            }
        eh = [reg[x]["eval"]["chain"] for x in (vr, vl, fr, fl)]
        if all(e is not None and _has_eval(e) for e in eh):
            summary["reuse_increment_did"]["chain"][name] = {
                "overall": _paired_did(_load_chain_map, eh[0], eh[1], eh[2], eh[3]),
            }

    out_path = D8_OUTPUT_DIR / "d8_summary.json"
    atomic_write_json(summary, out_path)
    print(f"[D8Analyze] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
