#!/usr/bin/env python3
"""Master Aggregation, Paired Scaling/Interaction Statistics & Report Generator for D13-RoboLab.

Produces:
  - `outputs/robolab_summary.json`
  - `outputs/tables/table_robolab_5model_main.csv`
  - `outputs/tables/table_robolab_paired_scaling_interaction.csv`
  - `outputs/tables/table_robolab_per_task.csv`
  - `outputs/figures/fig_robolab_5model_scaling_interaction.png`
  - `REPORT_ROBOLAB.md`
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d12.stats_utils import benjamini_hochberg, paired_episode_test
from exp_d.d13 import resolve_model_artifacts
from exp_d.d13.analyze_and_report import paired_interaction_test

from exp_d.d13.robolab import (
    ALL_FIVE_MODELS,
    DEFAULT_SEED,
    ROBOLAB_EVAL_DIR,
    ROBOLAB_EXP_ROOT,
    ROBOLAB_FIGURES_DIR,
    ROBOLAB_OUTPUT_DIR,
    ROBOLAB_POLICY_DIR,
    ROBOLAB_TABLES_DIR,
    ensure_robolab_dirs,
    robolab_eval_dir,
    robolab_policy_dir,
)


def _load_proto_csv(path: Path) -> Optional[List[Dict[str, Any]]]:
    if not path.is_file():
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _bool(v: Any) -> int:
    return 1 if str(v).strip().lower() in ("true", "1", "yes") else 0


def load_robolab_model_eval(model_key: str, seed: int = DEFAULT_SEED) -> Optional[Dict[str, Any]]:
    ev_root = robolab_eval_dir(model_key, seed)
    r_def = _load_proto_csv(ev_root / "default" / "rollout_results.csv")
    r_shf = _load_proto_csv(ev_root / "shifted" / "rollout_results.csv")
    if r_def is None or r_shf is None:
        return None
    r_cf = _load_proto_csv(ev_root / "counterfactual" / "rollout_results.csv")
    r_nd = _load_proto_csv(ev_root / "no_demo" / "rollout_results.csv")
    r_real = _load_proto_csv(ev_root / "real_demo" / "rollout_results.csv")

    r_def.sort(key=lambda r: (r["task"], int(r["episode"])))
    r_shf.sort(key=lambda r: (r["task"], int(r["episode"])))
    y_def = np.array([_bool(r["orig_task_success"]) for r in r_def], dtype=np.int64)
    y_shf = np.array([_bool(r["orig_task_success"]) for r in r_shf], dtype=np.int64)
    y_pool = np.concatenate([y_def, y_shf], axis=0)

    tasks = sorted({r["task"] for r in r_def})
    per_task = {}
    for tn in tasks:
        td = [_bool(r["orig_task_success"]) for r in r_def if r["task"] == tn]
        ts = [_bool(r["orig_task_success"]) for r in r_shf if r["task"] == tn]
        per_task[tn] = {
            "default_sr_pct": round(100.0 * float(np.mean(td)), 2),
            "shifted_sr_pct": round(100.0 * float(np.mean(ts)), 2),
            "pooled_sr_pct": round(100.0 * float(np.mean(td + ts)), 2),
        }

    gate_p = robolab_policy_dir(model_key, seed) / "val_gate.json"
    gate = json.loads(gate_p.read_text()) if gate_p.is_file() else {}

    out: Dict[str, Any] = {
        "model": model_key,
        "label": resolve_model_artifacts(model_key)["label"],
        "n_pooled": int(len(y_pool)),
        "default_sr_pct": round(100.0 * float(y_def.mean()), 2),
        "shifted_sr_pct": round(100.0 * float(y_shf.mean()), 2),
        "pooled_sr_pct": round(100.0 * float(y_pool.mean()), 2),
        "cf_dfr_pct": round(100.0 * float(np.mean([_bool(r["demo_following_success"]) for r in r_cf])), 2) if r_cf else None,
        "cf_orig_sr_pct": round(100.0 * float(np.mean([_bool(r["orig_task_success"]) for r in r_cf])), 2) if r_cf else None,
        "no_demo_sr_pct": round(100.0 * float(np.mean([_bool(r["orig_task_success"]) for r in r_nd])), 2) if r_nd else None,
        "real_demo_sr_pct": round(100.0 * float(np.mean([_bool(r["orig_task_success"]) for r in r_real])), 2) if r_real else None,
        "val_cross_mse8": gate.get("best_cross_mse8"),
        "val_wrong_over_cross": gate.get("wrong_over_cross"),
        "val_sink_mass": gate.get("val_sink_mass"),
        "per_task": per_task,
        "y_def": y_def,
        "y_shf": y_shf,
        "y_pool": y_pool,
        "y_real": np.array([_bool(r["orig_task_success"]) for r in sorted(r_real, key=lambda r: (r["task"], int(r["episode"])))], dtype=np.int64) if r_real else None,
    }
    return out


def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ensure_robolab_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    loaded: Dict[str, Dict[str, Any]] = {}
    for mk in ALL_FIVE_MODELS:
        r = load_robolab_model_eval(mk, args.seed)
        if r is not None:
            loaded[mk] = r

    pair_list = [
        ("d13_lam", "lam_base"),
        ("d13_reuse", "d3_cell_reuse"),
        ("d13_reuse", "d13_lam"),
        ("d13_reuse", "raw_125hz"),
        ("d13_lam", "raw_125hz"),
        ("d3_cell_reuse", "lam_base"),
    ]
    paired_rows: List[Dict[str, Any]] = []
    pvals: List[float] = []
    for ma, mb in pair_list:
        if ma in loaded and mb in loaded:
            t = paired_episode_test(loaded[ma]["y_pool"], loaded[mb]["y_pool"])
            paired_rows.append({"model_a": ma, "model_b": mb, **t})
            pvals.append(float(t["mcnemar_p"]))
    for r, q in zip(paired_rows, benjamini_hochberg(pvals)):
        r["bh_fdr_q"] = q

    interaction = None
    if all(m in loaded for m in ("d13_reuse", "d3_cell_reuse", "d13_lam", "lam_base")):
        interaction = paired_interaction_test(
            loaded["d13_reuse"]["y_pool"],
            loaded["d3_cell_reuse"]["y_pool"],
            loaded["d13_lam"]["y_pool"],
            loaded["lam_base"]["y_pool"],
        )

    interaction_real = None
    if all(m in loaded and loaded[m]["y_real"] is not None for m in ("d13_reuse", "d3_cell_reuse", "d13_lam", "lam_base")):
        interaction_real = paired_interaction_test(
            loaded["d13_reuse"]["y_real"],
            loaded["d3_cell_reuse"]["y_real"],
            loaded["d13_lam"]["y_real"],
            loaded["lam_base"]["y_real"],
        )

    main_rows = []
    for mk in ALL_FIVE_MODELS:
        if mk in loaded:
            r = loaded[mk]
            main_rows.append({
                "model": mk,
                "label": r["label"],
                "n_pooled": r["n_pooled"],
                "default_sr_pct": r["default_sr_pct"],
                "shifted_sr_pct": r["shifted_sr_pct"],
                "pooled_sr_pct": r["pooled_sr_pct"],
                "cf_dfr_pct": r["cf_dfr_pct"],
                "cf_orig_sr_pct": r["cf_orig_sr_pct"],
                "no_demo_sr_pct": r["no_demo_sr_pct"],
                "real_demo_sr_pct": r["real_demo_sr_pct"],
                "val_cross_mse8": r["val_cross_mse8"],
                "val_wrong_over_cross": r["val_wrong_over_cross"],
                "val_sink_mass": r["val_sink_mass"],
            })
    _write_csv(main_rows, ROBOLAB_TABLES_DIR / "table_robolab_5model_main.csv")

    if interaction:
        _write_csv(
            [{
                "regime": "sim_prompt_pooled",
                "scaling_lam_pp": interaction["scaling_lam"]["diff_pp"],
                "scaling_lam_p": interaction["scaling_lam"]["mcnemar_p"],
                "scaling_reuse_pp": interaction["scaling_reuse"]["diff_pp"],
                "scaling_reuse_p": interaction["scaling_reuse"]["mcnemar_p"],
                "interaction_pp": interaction["interaction_pp"],
                "interaction_ci95": str(interaction["interaction_ci95_pp"]),
                "interaction_perm_p": interaction["interaction_perm_p"],
            }],
            ROBOLAB_TABLES_DIR / "table_robolab_paired_scaling_interaction.csv",
        )

    # Per-task CSV
    present = [m for m in ALL_FIVE_MODELS if m in loaded]
    if present:
        tasks = sorted(loaded[present[0]]["per_task"].keys())
        pt_rows = []
        for tn in tasks:
            row: Dict[str, Any] = {"task": tn}
            for mk in present:
                row[f"{mk}_pooled_sr"] = loaded[mk]["per_task"][tn]["pooled_sr_pct"]
                row[f"{mk}_shifted_sr"] = loaded[mk]["per_task"][tn]["shifted_sr_pct"]
            pt_rows.append(row)
        _write_csv(pt_rows, ROBOLAB_TABLES_DIR / "table_robolab_per_task.csv")

    # Figure
    fig_path = None
    if len(present) >= 2:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        colors = {
            "raw_125hz": "#718096",
            "lam_base": "#63b3ed",
            "d3_cell_reuse": "#fc8181",
            "d13_lam": "#2b6cb0",
            "d13_reuse": "#c53030",
        }
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=160)
        vals_p = [loaded[m]["pooled_sr_pct"] for m in present]
        vals_cf = [loaded[m]["cf_dfr_pct"] or 0.0 for m in present]
        lbls = [resolve_model_artifacts(m)["short"] for m in present]

        bars = axes[0].bar(range(len(present)), vals_p, color=[colors[m] for m in present], edgecolor="black", lw=0.7)
        for b, v in zip(bars, vals_p):
            axes[0].text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
        axes[0].set_xticks(range(len(present)))
        axes[0].set_xticklabels(lbls, rotation=15, ha="right")
        axes[0].set_ylim(0, max(vals_p + [50.0]) + 10.0)
        axes[0].set_ylabel("Pooled Success Rate (%)")
        axes[0].set_title("RoboLab-DROID Closed-Loop SR (Default + Shifted)")
        axes[0].grid(axis="y", alpha=0.25)
        if interaction:
            txt = (
                f"Scaling_LAM: {interaction['scaling_lam']['diff_pp']:+.1f} pp\n"
                f"Scaling_Reuse: {interaction['scaling_reuse']['diff_pp']:+.1f} pp\n"
                f"Interaction: {interaction['interaction_pp']:+.1f} pp (p={interaction['interaction_perm_p']:.3f})"
            )
            axes[0].text(0.03, 0.96, txt, transform=axes[0].transAxes, va="top", fontsize=8.5,
                         bbox=dict(boxstyle="round", facecolor="white", alpha=0.88))

        bars2 = axes[1].bar(range(len(present)), vals_cf, color=[colors[m] for m in present], edgecolor="black", lw=0.7)
        for b, v in zip(bars2, vals_cf):
            axes[1].text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
        axes[1].set_xticks(range(len(present)))
        axes[1].set_xticklabels(lbls, rotation=15, ha="right")
        axes[1].set_ylim(0, max(vals_cf + [50.0]) + 10.0)
        axes[1].set_ylabel("Counterfactual Demo-Following Rate (%)")
        axes[1].set_title("Same-Scene Counterfactual DFR")
        axes[1].grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig_path = ROBOLAB_FIGURES_DIR / "fig_robolab_5model_scaling_interaction.png"
        fig.savefig(fig_path)
        plt.close(fig)

    clean = {
        mk: {k: v for k, v in r.items() if not isinstance(v, np.ndarray)}
        for mk, r in loaded.items()
    }
    summary = {
        "seed": int(args.seed),
        "models": clean,
        "paired_tests": paired_rows,
        "interaction": interaction,
        "interaction_real_demo": interaction_real,
        "figure": str(fig_path) if fig_path else None,
    }
    atomic_write_json(summary, ROBOLAB_OUTPUT_DIR / "robolab_summary.json")

    lines = [
        "# D13-RoboLab — Cross-Embodiment DROID Closed-Loop Simulation Report",
        "",
        f"> **Seed**: `seed={args.seed}` | **Simulator**: NVIDIA RoboLab (Isaac Sim 5.0 / Isaac Lab 2.2.0, Franka + Robotiq 2F-85, 15 Hz jointpos, `WRIST_LEFT`).",
        "> **Protocol**: All 5 Behavior Encoders strictly frozen (zero RoboLab sim data in Encoder pretraining). Identical ~37.6M `DroidCompactPolicy` trained on RoboLab scripted multi-layout demos; evaluated on unseen test demos & unseen randomized layouts via MsgPack WebSocket Server-Client.",
        "",
        "## 1. Five-Model Closed-Loop Comparison",
        "",
        "| Model | Default SR | Shifted SR | **Pooled SR** | CF DFR (Orig SR) | NoDemo SR | Real-DROID Prompt SR | Val MSE8 (W/C) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def _f(x, suf="%"):
        return "—" if x is None else f"{x:.2f}{suf}"

    for mk in ALL_FIVE_MODELS:
        if mk in clean:
            r = clean[mk]
            cf_str = f"{_f(r['cf_dfr_pct'])} ({_f(r['cf_orig_sr_pct'])})" if r["cf_dfr_pct"] is not None else "—"
            val_str = f"{r['val_cross_mse8']:.5f} ({r['val_wrong_over_cross']:.2f}x)" if r["val_cross_mse8"] is not None else "—"
            lines.append(
                f"| **{r['label']}** | {_f(r['default_sr_pct'])} | {_f(r['shifted_sr_pct'])} | "
                f"**{_f(r['pooled_sr_pct'])}** | {cf_str} | {_f(r['no_demo_sr_pct'])} | {_f(r['real_demo_sr_pct'])} | {val_str} |"
            )

    lines.extend(["", "## 2. Paired Scaling & Interaction (`Scaling_LAM`, `Scaling_Reuse`, `Interaction`)", ""])
    if interaction:
        sl = interaction["scaling_lam"]
        sr = interaction["scaling_reuse"]
        lines.extend([
            "| Regime | `Scaling_LAM` (`D13-LAM − LAM_Base`) | `Scaling_Reuse` (`D13-Reuse − D3`) | **`Interaction`** |",
            "|---|---|---|---|",
            f"| **Sim Prompt Pooled** | `{sl['diff_pp']:+.2f} pp` (`{sl['ci95_pp']}`, p=`{sl['mcnemar_p']}`) | "
            f"`{sr['diff_pp']:+.2f} pp` (`{sr['ci95_pp']}`, p=`{sr['mcnemar_p']}`) | "
            f"**`{interaction['interaction_pp']:+.2f} pp`** (`{interaction['interaction_ci95_pp']}`, perm p=`{interaction['interaction_perm_p']}`) |",
        ])
        if interaction_real:
            slr = interaction_real["scaling_lam"]
            srr = interaction_real["scaling_reuse"]
            lines.append(
                f"| **Real-DROID Video Prompt** | `{slr['diff_pp']:+.2f} pp` (`{slr['ci95_pp']}`, p=`{slr['mcnemar_p']}`) | "
                f"`{srr['diff_pp']:+.2f} pp` (`{srr['ci95_pp']}`, p=`{srr['mcnemar_p']}`) | "
                f"**`{interaction_real['interaction_pp']:+.2f} pp`** (`{interaction_real['interaction_ci95_pp']}`, perm p=`{interaction_real['interaction_perm_p']}`) |"
            )
    else:
        lines.append("*Pending completion of all 4 core models (`lam_base`, `d3_cell_reuse`, `d13_lam`, `d13_reuse`).*")

    (ROBOLAB_EXP_ROOT / "REPORT_ROBOLAB.md").write_text("\n".join(lines) + "\n")
    print(f"[RoboLabReport] Wrote {ROBOLAB_EXP_ROOT / 'REPORT_ROBOLAB.md'} and {ROBOLAB_OUTPUT_DIR / 'robolab_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
