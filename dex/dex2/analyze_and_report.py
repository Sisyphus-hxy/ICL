#!/usr/bin/env python3
"""Aggregate DEX2-1 multi-seed offline & closed-loop evaluation results and generate figures/CSV tables."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from dex.dex2 import OUTPUT_DIR

VARIANT_ORDER = ["xattn_preserve_res", "xattn_noreuse", "xattn_compact", "random_init", "no_demo"]
VARIANT_LABELS = {
    "xattn_preserve_res": "DEX1 Preserve-Res",
    "xattn_noreuse": "DEX1 NoReuse",
    "xattn_compact": "DEX1 Compact G2",
    "random_init": "Random-Init Enc",
    "no_demo": "No-Demo Policy",
}
VARIANT_COLORS = {
    "xattn_preserve_res": "#1f77b4",
    "xattn_noreuse": "#ff7f0e",
    "xattn_compact": "#2ca02c",
    "random_init": "#9467bd",
    "no_demo": "#7f7f7f",
}


def mean_std(vals: List[float]) -> str:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) <= 1:
        return f"{float(arr[0]):.4f}" if len(arr) == 1 else "n/a"
    return f"{float(arr.mean()):.4f} ± {float(arr.std(ddof=0)):.4f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", type=Path, default=OUTPUT_DIR / "eval_offline")
    p.add_argument("--cl-path", type=Path, default=OUTPUT_DIR / "eval_closed_loop" / "closed_loop_summary.json")
    p.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    args = p.parse_args()

    all_json = json.loads((args.eval_dir / "offline_eval_all.json").read_text())["results"]
    by_var: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in all_json:
        by_var[r["encoder"]].append(r)

    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Master Comparison CSV
    master_rows: List[Dict[str, Any]] = []
    for v in VARIANT_ORDER:
        runs = by_var.get(v, [])
        if not runs:
            continue
        row: Dict[str, Any] = {"encoder": v, "n_seeds": len(runs)}

        def _agg(path_fn, key: str) -> None:
            vals = [float(path_fn(r)) for r in runs]
            row[f"{key}_mean"] = round(float(np.mean(vals)), 4)
            row[f"{key}_std"] = round(float(np.std(vals)), 4)

        _agg(lambda r: r["test_id_all"]["pos_l2_mm"], "id_pos_mm")
        _agg(lambda r: r["test_id_all"]["rot_deg"], "id_rot_deg")
        _agg(lambda r: r["test_id_all"]["hand_mae_rad"], "id_hand_rad")
        _agg(lambda r: r["test_id_all"]["mse_52d"], "id_mse_52d")
        _agg(lambda r: r["test_id_all"]["contact_comp_mae"], "id_comp_mae")
        _agg(lambda r: r["test_id_unseen_tbl"]["pos_l2_mm"], "utbl_pos_mm")
        _agg(lambda r: r["test_unseen_same_demo"]["pos_l2_mm"], "unseen_same_pos_mm")
        _agg(lambda r: r["test_unseen_same_demo"]["rot_deg"], "unseen_same_rot_deg")
        _agg(lambda r: r["test_unseen_same_demo"]["hand_mae_rad"], "unseen_same_hand_rad")
        _agg(lambda r: r["test_unseen_same_demo"]["mse_52d"], "unseen_same_mse_52d")
        _agg(lambda r: r["test_unseen_xobj_demo"]["pos_l2_mm"], "unseen_xobj_pos_mm")
        if v != "no_demo":
            _agg(lambda r: r["test_id_demo_swap"]["demo_sensitivity_mm"], "id_sens_mm")
            _agg(lambda r: r["test_id_demo_swap"]["wrong_degrad_mm"], "id_wrg_degrad_mm")
            _agg(lambda r: r["test_id_demo_swap"]["random_degrad_mm"], "id_rnd_degrad_mm")
            _agg(lambda r: r["test_unseen_demo_swap"]["demo_sensitivity_mm"], "unseen_sens_mm")
            _agg(lambda r: r["test_unseen_demo_swap"]["wrong_degrad_mm"], "unseen_wrg_degrad_mm")
            _agg(lambda r: r["test_unseen_demo_swap"]["random_degrad_mm"], "unseen_rnd_degrad_mm")
        else:
            for k in ("id_sens_mm", "id_wrg_degrad_mm", "id_rnd_degrad_mm", "unseen_sens_mm", "unseen_wrg_degrad_mm", "unseen_rnd_degrad_mm"):
                row[f"{k}_mean"] = 0.0
                row[f"{k}_std"] = 0.0
        master_rows.append(row)

    csv_path = args.out_dir / "dex2_master_comparison.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(master_rows[0].keys()))
        w.writeheader()
        w.writerows(master_rows)

    # 2. Per-Unseen-Task Breakdown CSV (averaged across seeds per variant)
    unseen_tasks = sorted(by_var[master_rows[0]["encoder"]][0]["test_unseen_per_task"].keys())
    task_rows: List[Dict[str, Any]] = []
    for t in unseen_tasks:
        for v in VARIANT_ORDER:
            runs = by_var.get(v, [])
            if not runs:
                continue
            pos_v = [r["test_unseen_per_task"][t]["pos_l2_mm"] for r in runs]
            rot_v = [r["test_unseen_per_task"][t]["rot_deg"] for r in runs]
            hnd_v = [r["test_unseen_per_task"][t]["hand_mae_rad"] for r in runs]
            deg_v = [r["test_unseen_per_task"][t].get("wrong_degrad_mm", 0.0) for r in runs]
            task_rows.append(
                {
                    "task": t,
                    "encoder": v,
                    "n_seeds": len(runs),
                    "pos_l2_mm_mean": round(float(np.mean(pos_v)), 3),
                    "pos_l2_mm_std": round(float(np.std(pos_v)), 3),
                    "rot_deg_mean": round(float(np.mean(rot_v)), 3),
                    "hand_mae_rad_mean": round(float(np.mean(hnd_v)), 4),
                    "wrong_degrad_mm_mean": round(float(np.mean(deg_v)), 3),
                }
            )
    with (args.out_dir / "dex2_unseen_per_task.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(task_rows[0].keys()))
        w.writeheader()
        w.writerows(task_rows)

    # 3. Figures
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    variants_present = [r["encoder"] for r in master_rows]
    labels = [VARIANT_LABELS[v] for v in variants_present]
    colors = [VARIANT_COLORS[v] for v in variants_present]
    x = np.arange(len(variants_present))

    # Fig 1: Overview (ID Pos Error, Unseen Same-Demo Pos Error, ID & Unseen Wrong-Demo Degradation)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].bar(x, [r["id_pos_mm_mean"] for r in master_rows], yerr=[r["id_pos_mm_std"] for r in master_rows], color=colors, capsize=4)
    axes[0].set_title("Seen Behaviors (`test_id`) Palm Pos Error (mm ↓)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")

    axes[1].bar(x, [r["unseen_same_pos_mm_mean"] for r in master_rows], yerr=[r["unseen_same_pos_mm_std"] for r in master_rows], color=colors, capsize=4)
    axes[1].set_title("8 Unseen Tasks (`test_unseen`) Palm Pos Error (mm ↓)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right")

    w_width = 0.35
    axes[2].bar(x - w_width / 2, [r["id_wrg_degrad_mm_mean"] for r in master_rows], width=w_width, label="test_id", color="#1f77b4")
    axes[2].bar(x + w_width / 2, [r["unseen_wrg_degrad_mm_mean"] for r in master_rows], width=w_width, label="test_unseen", color="#ff7f0e")
    axes[2].set_title("Wrong-Demo Degradation (mm ↑ = Uses Demo)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=20, ha="right")
    axes[2].legend()

    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_dex2_ablation_overview.png", dpi=180)
    plt.close(fig)

    # Fig 2: Demo Swap (Correct vs Wrong vs Random) for Demo-Conditioned Variants
    demo_vars = [r for r in master_rows if r["encoder"] != "no_demo"]
    if demo_vars:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        dx = np.arange(len(demo_vars))
        dl = [VARIANT_LABELS[r["encoder"]] for r in demo_vars]
        bw = 0.25
        for ax, prefix, title in (
            (axes[0], "id", "Seen Behaviors (`test_id`) Demo Swap"),
            (axes[1], "unseen", "8 Unseen Tasks (`test_unseen`) Demo Swap"),
        ):
            base_k = "id_pos_mm_mean" if prefix == "id" else "unseen_same_pos_mm_mean"
            cor_v = [r[base_k] for r in demo_vars]
            wrg_v = [r[base_k] + r[f"{prefix}_wrg_degrad_mm_mean"] for r in demo_vars]
            rnd_v = [r[base_k] + r[f"{prefix}_rnd_degrad_mm_mean"] for r in demo_vars]
            ax.bar(dx - bw, cor_v, width=bw, label="Correct Demo", color="#2ca02c")
            ax.bar(dx, wrg_v, width=bw, label="Wrong-Task Demo", color="#d62728")
            ax.bar(dx + bw, rnd_v, width=bw, label="Random Demo", color="#9467bd")
            ax.set_ylabel("Palm Position Error (mm ↓)")
            ax.set_title(title)
            ax.set_xticks(dx)
            ax.set_xticklabels(dl, rotation=15, ha="right")
            ax.legend()
        plt.tight_layout()
        fig.savefig(fig_dir / "fig2_dex2_demo_swap.png", dpi=180)
        plt.close(fig)

    # Fig 3: Per-task unseen breakdown comparing Preserve-Res vs No-Demo vs Random-Init
    fig, ax = plt.subplots(figsize=(12, 4.8))
    tx = np.arange(len(unseen_tasks))
    short_t = [t.replace("_", " ")[:24] for t in unseen_tasks]
    bw = 0.25
    for idx_v, v in enumerate(["xattn_preserve_res", "random_init", "no_demo"]):
        if v not in by_var:
            continue
        vals = [
            float(np.mean([r["test_unseen_per_task"][t]["pos_l2_mm"] for r in by_var[v]]))
            for t in unseen_tasks
        ]
        ax.bar(tx + (idx_v - 1) * bw, vals, width=bw, label=VARIANT_LABELS[v], color=VARIANT_COLORS[v])
    ax.set_ylabel("Palm Position Error (mm ↓)")
    ax.set_title("8 Held-Out Unseen Object/Interaction Tasks Breakdown")
    ax.set_xticks(tx)
    ax.set_xticklabels(short_t, rotation=22, ha="right")
    ax.legend()
    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_dex2_unseen_tasks.png", dpi=180)
    plt.close(fig)

    print(f"[DEX2-Analyze] Saved CSVs & figures to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
