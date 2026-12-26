#!/usr/bin/env python3
"""Phase 5 — Unified Analysis, Paired Statistics, Tables & Figures for D13.1.

Computes exact paired episode-level tests (McNemar exact p, paired bootstrap 95% CI,
paired permutation interaction p) for the Phase 3 E0 counterfactual 2x2 matrix:
  A = D3        + D3-E0 (baseline)
  B = D13-Reuse + D13-E0 (baseline)
  C = D13-Reuse + D3-E0
  D = D3        + D13-E0
  E = D13-Reuse + D13-E0 (per-cam Top-4)

And aggregates Phase 0, 1, 2, 3 (LIBERO + RoboLab + D6.3 + 0E-KV + 0F), and 4 into
`exp_d/d13_1/outputs/d13_1_summary.json`, CSV tables, and figures.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d3 import D3_EVAL_DIR
from exp_d.d13 import D13_DIAG_DIR, D13_EVAL_DIR
from exp_d.d13.robolab import ROBOLAB_EVAL_DIR
from exp_d.d13_1 import (
    D13_1_OUT_DIR,
    FIGURES_DIR,
    PHASE0_DIR,
    PHASE1_DIR,
    PHASE2_DIR,
    PHASE3_DIAG_DIR,
    PHASE3_EVAL_DIR,
    PHASE3_ROBOLAB_DIR,
    PHASE4_DIR,
    SWAP_ARMS,
    TABLES_DIR,
    ensure_d13_1_dirs,
)


def _eval_root_for_arm(arm_key: str, bm: str, seed: int = 42) -> Path:
    if arm_key == "arm_a_d3_d3e0":
        return D3_EVAL_DIR / "d3_cell_reuse" / bm / f"seed{seed}"
    if arm_key == "arm_b_d13_d13e0":
        return D13_EVAL_DIR / "d13_reuse" / bm / f"seed{seed}"
    return PHASE3_EVAL_DIR / arm_key / bm / f"seed{seed}"


def _robolab_eval_root_for_arm(arm_key: str, seed: int = 42) -> Path:
    if arm_key == "arm_a_d3_d3e0":
        return ROBOLAB_EVAL_DIR / "d3_cell_reuse" / f"seed{seed}"
    if arm_key == "arm_b_d13_d13e0":
        return ROBOLAB_EVAL_DIR / "d13_reuse" / f"seed{seed}"
    return PHASE3_ROBOLAB_DIR / "eval" / arm_key / f"seed{seed}"


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _bool_val(v: Any) -> int:
    s = str(v).strip().lower()
    return 1 if s in ("1", "true", "yes") else 0


def _load_libero_arm_benchmark(arm_key: str, bm: str, seed: int = 42) -> Optional[Dict[str, Any]]:
    root = _eval_root_for_arm(arm_key, bm, seed)
    def_csv = root / "default" / "rollout_results.csv"
    shf_csv = root / "shifted" / "rollout_results.csv"
    if not def_csv.is_file() or not shf_csv.is_file():
        return None

    def _parse_proto(csv_p: Path, key_col: str = "success") -> Tuple[Dict[Tuple[str, str, str], int], Dict[str, int]]:
        rows = _read_csv_rows(csv_p)
        by_id: Dict[Tuple[str, str, str], int] = {}
        fail_counts: Dict[str, int] = {}
        for row_i, r in enumerate(rows):
            tk = r.get("task") or r.get("task_name") or ""
            qi = str(r.get("layout", r.get("query_idx", r.get("episode_idx", row_i))))
            di = str(r.get("donor_slot", r.get("demo_slot", r.get("prompt_slot", ""))))
            uid = (tk, qi, di)
            if uid in by_id:
                uid = (tk, f"{qi}_{row_i}", di)
            val = _bool_val(r.get(key_col, r.get("success", r.get("demo_following_success", "0"))))
            by_id[uid] = val
            ft = r.get("failure_type", "") or r.get("outcome", "")
            if val == 0 and ft:
                fail_counts[ft] = fail_counts.get(ft, 0) + 1
        return by_id, fail_counts

    def_map, def_fail = _parse_proto(def_csv, "success")
    shf_map, shf_fail = _parse_proto(shf_csv, "success")
    pooled_map = {("default", *k): v for k, v in def_map.items()}
    pooled_map.update({("shifted", *k): v for k, v in shf_map.items()})

    # Read official summary JSONs for failure breakdowns / clean grasp / CF / NoDemo
    def _rj(proto: str) -> Dict[str, Any]:
        p = root / proto / "test_summary.json"
        return json.loads(p.read_text()) if p.is_file() else {}

    sd, ss, scf, snd = _rj("default"), _rj("shifted"), _rj("counterfactual"), _rj("no_demo")
    def_sr = 100.0 * sum(def_map.values()) / max(len(def_map), 1)
    shf_sr = 100.0 * sum(shf_map.values()) / max(len(shf_map), 1)
    pool_sr = 100.0 * sum(pooled_map.values()) / max(len(pooled_map), 1)

    cf_raw = scf.get("success_rate")
    cf_dfr = scf.get("demo_following_rate_pct", scf.get("dfr_pct", scf.get("follow_rate_pct")))
    if cf_dfr is None and cf_raw is not None:
        cf_dfr = 100.0 * float(cf_raw)
    cf_orig = scf.get("orig_task_success_rate_pct", scf.get("orig_sr_pct"))
    nd_raw = snd.get("success_rate")
    nd_sr = snd.get("success_rate_pct", snd.get("sr_pct"))
    if nd_sr is None and nd_raw is not None:
        nd_sr = 100.0 * float(nd_raw)

    # Failure counts summed over default + shifted
    tot_fail: Dict[str, int] = {}
    for d in (def_fail, shf_fail):
        for k, v in d.items():
            tot_fail[k] = tot_fail.get(k, 0) + v

    return {
        "arm_key": arm_key,
        "arm": SWAP_ARMS[arm_key]["arm"],
        "label": SWAP_ARMS[arm_key]["label"],
        "benchmark": bm,
        "n_default": len(def_map),
        "n_shifted": len(shf_map),
        "n_pooled": len(pooled_map),
        "default_sr_pct": round(def_sr, 2),
        "shifted_sr_pct": round(shf_sr, 2),
        "pooled_sr_pct": round(pool_sr, 2),
        "cf_dfr_pct": round(float(cf_dfr), 2) if cf_dfr is not None else None,
        "cf_orig_sr_pct": round(float(cf_orig), 2) if cf_orig is not None else None,
        "no_demo_sr_pct": round(float(nd_sr), 2) if nd_sr is not None else None,
        "failure_counts": tot_fail,
        "default_summary": sd,
        "shifted_summary": ss,
        "pooled_map": pooled_map,
    }


def _mcnemar_exact_p(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def _paired_diff_stats(map_a: Dict[Any, int], map_b: Dict[Any, int], seed: int = 42, n_boot: int = 4000) -> Dict[str, Any]:
    """Compute paired `a - b` in percentage points with exact McNemar p & bootstrap 95% CI."""
    keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    assert len(keys) > 0, "No overlapping episode keys for paired test!"
    xa = np.array([map_a[k] for k in keys], dtype=np.int64)
    xb = np.array([map_b[k] for k in keys], dtype=np.int64)
    diff = xa - xb
    n01 = int(((xa == 0) & (xb == 1)).sum())
    n10 = int(((xa == 1) & (xb == 0)).sum())
    rng = np.random.default_rng(seed)
    boot_means = []
    N = len(diff)
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        boot_means.append(float(diff[idx].mean() * 100.0))
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": N,
        "diff_pp": round(float(diff.mean() * 100.0), 2),
        "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        "n_a_only": n10,
        "n_b_only": n01,
        "mcnemar_exact_p": round(_mcnemar_exact_p(n01, n10), 6),
    }


def _interaction_stats(
    mA: Dict[Any, int], mB: Dict[Any, int], mC: Dict[Any, int], mD: Dict[Any, int], seed: int = 42, n_perm: int = 4000
) -> Dict[str, Any]:
    """2x2 interaction = `(C - B) - (A - D)` = `(D13|D3E0 - D13|D13E0) - (D3|D3E0 - D3|D13E0)`."""
    keys = sorted(set(mA) & set(mB) & set(mC) & set(mD))
    d_d13 = np.array([mC[k] - mB[k] for k in keys], dtype=np.float64)
    d_d3 = np.array([mA[k] - mD[k] for k in keys], dtype=np.float64)
    inter = d_d13 - d_d3
    obs = float(inter.mean() * 100.0)
    rng = np.random.default_rng(seed)
    N = len(keys)
    boot = []
    perm_hits = 0
    for _ in range(n_perm):
        idx = rng.integers(0, N, size=N)
        boot.append(float(inter[idx].mean() * 100.0))
        signs = rng.choice([-1.0, 1.0], size=N)
        if abs(float((inter * signs).mean() * 100.0)) >= abs(obs) - 1e-12:
            perm_hits += 1
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n": N,
        "interaction_pp": round(obs, 2),
        "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        "perm_p": round((perm_hits + 1) / (n_perm + 1), 6),
    }


def _plot_phase3_2x2(libero_res: Dict[str, Dict[str, Any]]) -> Optional[Path]:
    arms = ["arm_a_d3_d3e0", "arm_b_d13_d13e0", "arm_c_d13_d3e0", "arm_d_d3_d13e0", "arm_e_d13_d13e0_pc4"]
    bms = [bm for bm in ("combination", "chain") if bm in libero_res and len(libero_res[bm]["arms"]) >= 2]
    if not bms:
        return None
    fig, axes = plt.subplots(1, len(bms), figsize=(6.2 * len(bms), 4.6), constrained_layout=True)
    if len(bms) == 1:
        axes = [axes]
    colors = {"A": "#2ca02c", "B": "#d62728", "C": "#1f77b4", "D": "#ff7f0e", "E": "#9467bd"}
    for ax, bm in zip(axes, bms):
        a_dict = libero_res[bm]["arms"]
        xs, ys, lbls, cols = [], [], [], []
        for i, ak in enumerate(arms):
            if ak not in a_dict:
                continue
            r = a_dict[ak]
            xs.append(i)
            ys.append(r["pooled_sr_pct"])
            lbls.append(f"{r['arm']}\n{r['label'].split('(')[0].strip()}")
            cols.append(colors[r["arm"]])
        bars = ax.bar(xs, ys, color=cols, width=0.62)
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, y + 0.6, f"{y:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(lbls, fontsize=8)
        ax.set_ylim(0, max(ys) + 10)
        ax.set_ylabel("Pooled Closed-Loop SR (%, N=1,000)")
        ax.set_title(f"LIBERO {bm.title()} — E0 Counterfactual Swap")
    fig.suptitle("Phase 3 — Behavior Encoder × Export Anchor E0 Counterfactual Matrix (seed=42)", fontsize=11, fontweight="bold")
    p = FIGURES_DIR / "fig_phase3_swap_2x2.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main() -> None:
    ensure_d13_1_dirs()
    summary: Dict[str, Any] = {"seed": 42}

    # Load Phase 0/1/2/4 if present
    for key, path in [
        ("phase0", PHASE0_DIR / "phase0_audit.json"),
        ("phase1", PHASE1_DIR / "phase1_repr_diag.json"),
        ("phase2", PHASE2_DIR / "phase2_active_cell_diag.json"),
        ("phase4", PHASE4_DIR / "phase4_cross_reuse.json"),
    ]:
        summary[f"{key}_exists"] = path.is_file()
        if path.is_file():
            summary[f"{key}_path"] = str(path)

    # Phase 3 LIBERO results & paired contrasts
    lib_out: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []
    contrast_rows: List[Dict[str, Any]] = []
    for bm in ("combination", "chain"):
        bm_arms: Dict[str, Any] = {}
        maps: Dict[str, Dict[Any, int]] = {}
        for ak in SWAP_ARMS:
            r = _load_libero_arm_benchmark(ak, bm, seed=42)
            if r is not None:
                maps[ak] = r.pop("pooled_map")
                bm_arms[ak] = r
                csv_rows.append({
                    "benchmark": bm,
                    "arm": r["arm"],
                    "arm_key": ak,
                    "label": r["label"],
                    "n_pooled": r["n_pooled"],
                    "default_sr_pct": r["default_sr_pct"],
                    "shifted_sr_pct": r["shifted_sr_pct"],
                    "pooled_sr_pct": r["pooled_sr_pct"],
                    "cf_dfr_pct": r["cf_dfr_pct"],
                    "cf_orig_sr_pct": r["cf_orig_sr_pct"],
                    "no_demo_sr_pct": r["no_demo_sr_pct"],
                })

        contrasts: Dict[str, Any] = {}
        pairs = [
            ("C_minus_B", "arm_c_d13_d3e0", "arm_b_d13_d13e0"),
            ("D_minus_A", "arm_d_d3_d13e0", "arm_a_d3_d3e0"),
            ("C_minus_A", "arm_c_d13_d3e0", "arm_a_d3_d3e0"),
            ("E_minus_B", "arm_e_d13_d13e0_pc4", "arm_b_d13_d13e0"),
            ("B_minus_A", "arm_b_d13_d13e0", "arm_a_d3_d3e0"),
        ]
        for cname, ka, kb in pairs:
            if ka in maps and kb in maps:
                st = _paired_diff_stats(maps[ka], maps[kb], seed=42)
                contrasts[cname] = st
                contrast_rows.append({"benchmark": bm, "contrast": cname, **st})
        if all(k in maps for k in ("arm_a_d3_d3e0", "arm_b_d13_d13e0", "arm_c_d13_d3e0", "arm_d_d3_d13e0")):
            contrasts["interaction_enc_x_e0"] = _interaction_stats(
                maps["arm_a_d3_d3e0"], maps["arm_b_d13_d13e0"], maps["arm_c_d13_d3e0"], maps["arm_d_d3_d13e0"]
            )
        lib_out[bm] = {"arms": bm_arms, "contrasts": contrasts}
    summary["phase3_libero"] = lib_out

    # Save CSVs
    if csv_rows:
        with open(TABLES_DIR / "table_phase3_libero_arms.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    if contrast_rows:
        with open(TABLES_DIR / "table_phase3_libero_contrasts.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(contrast_rows[0].keys()))
            w.writeheader()
            w.writerows(contrast_rows)

    # Load Phase 3 diagnostics (0E-KV / 0F / D6.3) if available
    for dname, fname in [
        ("phase0e_kv", "d13_phase0e_kv_seed42.json"),
        ("phase0f", "d13_phase0f_seed42.json"),
        ("d63", "d13_d63_summary_seed42.json"),
    ]:
        p = PHASE3_DIAG_DIR / dname / fname
        if p.is_file():
            summary[f"phase3_{dname}_path"] = str(p)

    # Load RoboLab eval summaries if present
    rb_out: Dict[str, Any] = {}
    for ak in SWAP_ARMS:
        root = _robolab_eval_root_for_arm(ak, seed=42)
        protos = {}
        for pr in ("default", "shifted", "counterfactual", "no_demo", "real_demo"):
            sp = root / pr / "test_summary.json"
            if sp.is_file():
                d = json.loads(sp.read_text())
                protos[pr] = d
        if protos:
            rb_out[ak] = protos
    summary["phase3_robolab"] = rb_out

    fig_p = _plot_phase3_2x2(lib_out)
    if fig_p:
        summary["phase3_figure"] = str(fig_p)

    out_p = D13_1_OUT_DIR / "d13_1_summary.json"
    atomic_write_json(summary, out_p)

    print("\n=== PHASE 3 LIBERO SUMMARY ===")
    for bm in ("combination", "chain"):
        if bm not in lib_out:
            continue
        print(f"\n  [{bm}]")
        for ak, r in lib_out[bm]["arms"].items():
            print(f"    Arm {r['arm']} ({ak:20s}): Def={r['default_sr_pct']:5.2f}% Shf={r['shifted_sr_pct']:5.2f}% Pool={r['pooled_sr_pct']:5.2f}% (N={r['n_pooled']}) CF={r['cf_dfr_pct']} ND={r['no_demo_sr_pct']}")
        for cn, st in lib_out[bm]["contrasts"].items():
            print(f"    {cn:22s}: {st}")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
