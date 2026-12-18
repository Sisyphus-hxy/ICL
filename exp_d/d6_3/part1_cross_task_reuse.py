#!/usr/bin/env python3
"""D6.3 Part 1: Cross-Task Local Reuse Structure Diagnosis.

Reads cached routing arrays from `cache/routing_<model>_<channel>.pt` and produces:
  - Full 5-stage (`approach`, `grasp`, `carry`, `release`, `retreat` + `overall`) tables of:
      * Top-1 (%)
      * Top-K (`K=16` & `K=5`, %)
      * Routing Weight `W` (%)
      * Lift vs exact per-query random baseline (both ratio-of-means and per-query mean lift)
      * Same-stage retrieval accuracy (%)
  - Both Natural Pool (`nat_all`, `nat_same`) AND Category-Balanced Pools (`bal3_all`, `bal3_same`,
    `bal4_all`, `bal4_same`), with explicit candidate coverage reporting.
  - Slicing by: `all_heldout`, `test_unseen10`, `val_only`, `bib_all`, `non_bib_all`, `bib_test`, `non_bib_test`.
  - Goal-Container vs Goal-Location confusion breakdown at release & grasp (`SS_sameGL_oppBib`,
    `DS_sameGL_oppBib`, `same_bib_w`, `same_goal_loc_w`, plus Lift over exact random prior).
  - Paired statistical tests across episodes (Wilcoxon signed-rank + 95% bootstrap CI) comparing:
      * Each model's `router` vs its own bare `z_op_cos`
      * Reuse models vs `lam_base` and `raw_125hz`.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d6_3 import (
    CAT_NAMES,
    D63_CACHE_DIR,
    D63_PART1_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    STAGE_NAMES,
    ensure_dirs,
)
from exp_d.d6_3.run_routing_all import channels_for_model


def _paired_ep_stats(a: np.ndarray, b: np.ndarray, seed: int = 42) -> Dict[str, Any]:
    """Paired episode-level difference `a - b` with Wilcoxon p-value and 95% bootstrap CI."""
    valid = np.isfinite(a) & np.isfinite(b)
    da = a[valid]
    db = b[valid]
    diff = da - db
    n = int(len(diff))
    if n < 5:
        return {"n": n, "mean_a": None, "mean_b": None, "diff": None, "ci95": None, "p_wilcoxon": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(2000, n))
    boot = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    if np.allclose(diff, 0.0):
        p_val = 1.0
    else:
        try:
            _, p_val = wilcoxon(diff)
            p_val = float(p_val)
        except Exception:
            p_val = 1.0
    return {
        "n": n,
        "mean_a": round(float(da.mean()), 4),
        "mean_b": round(float(db.mean()), 4),
        "diff": round(float(diff.mean()), 4),
        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "p_wilcoxon": float(f"{p_val:.3e}") if p_val < 1e-3 else round(p_val, 6),
    }


def _summarize_natural_pool(
    res: Dict[str, np.ndarray],
    priors: np.ndarray,
    conf_priors: np.ndarray,
    stage: np.ndarray,
    subset_mask: np.ndarray,
) -> Dict[str, Any]:
    """Summarize Top-1, Top-5, Top-16, W, Lift (ratio-of-means & per-query), same_stage, goal-loc conf by stage."""
    w_cat = res["w_cat"]
    t1_cat = res["top1_cat"]
    t5_cat = res["top5_cat"]
    tk_cat = res["topk_cat"]
    ss_w = res["same_stage_w"]
    ss_t1 = res["same_stage_t1"]
    gl_conf = res["goal_loc_conf"]
    has_cell_t1 = "cell_top1_cat" in res
    cell_t1 = res.get("cell_top1_cat")

    out: Dict[str, Any] = {}
    stage_slices = [("overall", np.ones(len(stage), dtype=bool))] + [
        (STAGE_NAMES[s], stage == s) for s in range(5)
    ]

    for sname, smask in stage_slices:
        m = subset_mask & smask
        n = int(m.sum())
        if n == 0:
            out[sname] = {"n": 0}
            continue
        rec: Dict[str, Any] = {
            "n": n,
            "same_stage_w_pct": round(100.0 * float(ss_w[m].mean()), 2),
            "same_stage_t1_pct": round(100.0 * float(ss_t1[m].mean()), 2),
            "categories": {},
            "goal_loc_confusion": {},
        }
        for c, cname in enumerate(CAT_NAMES):
            p_c = priors[m, c]
            cov_m = p_c > 0
            cov_pct = 100.0 * float(cov_m.mean())
            wc = w_cat[m, c]
            t1c = (t1_cat[m] == c).astype(np.float32)
            t5c = t5_cat[m, c]
            tkc = tk_cat[m, c]

            mean_p = float(p_c.mean())
            mean_w = float(wc.mean())
            mean_t1 = float(t1c.mean())
            mean_t5 = float(t5c.mean())
            mean_tk = float(tkc.mean())

            # Ratio-of-means Lift (well-defined over all queries) & per-query mean Lift (on covered queries)
            lift_w_rom = mean_w / mean_p if mean_p > 1e-9 else None
            lift_t1_rom = mean_t1 / mean_p if mean_p > 1e-9 else None
            lift_tk_rom = mean_tk / mean_p if mean_p > 1e-9 else None
            if cov_m.any():
                lift_w_pq = float((wc[cov_m] / p_c[cov_m]).mean())
                lift_t1_pq = float((t1c[cov_m] / p_c[cov_m]).mean())
                w_cov = float(wc[cov_m].mean())
                t1_cov = float(t1c[cov_m].mean())
            else:
                lift_w_pq = lift_t1_pq = w_cov = t1_cov = None

            crec: Dict[str, Any] = {
                "coverage_pct": round(cov_pct, 2),
                "rand_prior_pct": round(100.0 * mean_p, 3),
                "top1_pct": round(100.0 * mean_t1, 2),
                "top5_pct": round(100.0 * mean_t5, 2),
                "top16_pct": round(100.0 * mean_tk, 2),
                "weight_pct": round(100.0 * mean_w, 2),
                "lift_w": round(lift_w_rom, 3) if lift_w_rom is not None else None,
                "lift_t1": round(lift_t1_rom, 3) if lift_t1_rom is not None else None,
                "lift_top16": round(lift_tk_rom, 3) if lift_tk_rom is not None else None,
                "lift_w_per_query": round(lift_w_pq, 3) if lift_w_pq is not None else None,
                "lift_t1_per_query": round(lift_t1_pq, 3) if lift_t1_pq is not None else None,
                "weight_on_covered_pct": round(100.0 * w_cov, 2) if w_cov is not None else None,
                "top1_on_covered_pct": round(100.0 * t1_cov, 2) if t1_cov is not None else None,
            }
            if has_cell_t1 and cell_t1 is not None:
                ct1 = float(cell_t1[m, c].mean())
                crec["cell_top1_pct"] = round(100.0 * ct1, 2)
                crec["cell_lift_t1"] = round(ct1 / mean_p, 3) if mean_p > 1e-9 else None
            rec["categories"][cname] = crec

        # Goal-location vs goal-container confusion breakdown
        conf_names = ["SS_sameGoalLoc_oppBib", "DS_sameGoalLoc_oppBib", "same_bib", "same_goal_loc"]
        for ci, cn in enumerate(conf_names):
            val_w = float(gl_conf[m, ci].mean())
            val_p = float(conf_priors[m, ci].mean())
            rec["goal_loc_confusion"][cn] = {
                "weight_pct": round(100.0 * val_w, 2),
                "rand_prior_pct": round(100.0 * val_p, 3),
                "lift": round(val_w / val_p, 3) if val_p > 1e-9 else None,
            }

        out[sname] = rec
    return out


def _summarize_balanced_pool(
    res: Dict[str, np.ndarray],
    cats: Tuple[int, ...],
    ch_stage: np.ndarray,
    subset_mask_full: np.ndarray,
) -> Dict[str, Any]:
    """Summarize exact category-balanced pool (`bal3_*` or `bal4_*`) where random baseline is 1/|cats|."""
    q_idx = res["q_idx"]
    w_cat = res["w_cat"]
    t1_cat = res["top1_cat_prob"]
    t5_cat = res["top5_cat"]
    tk_cat = res["topk_cat"]
    ss_w = res["same_stage_w"]

    st_q = ch_stage[q_idx]
    sub_q = subset_mask_full[q_idx]
    rand_p = 1.0 / float(len(cats))

    out: Dict[str, Any] = {"rand_prior_pct": round(100.0 * rand_p, 2), "cats": [CAT_NAMES[c] for c in cats]}
    stage_slices = [("overall", np.ones(len(q_idx), dtype=bool))] + [
        (STAGE_NAMES[s], st_q == s) for s in range(5)
    ]

    for sname, smask in stage_slices:
        m = sub_q & smask
        n = int(m.sum())
        if n == 0:
            out[sname] = {"n": 0}
            continue
        rec: Dict[str, Any] = {
            "n": n,
            "same_stage_w_pct": round(100.0 * float(ss_w[m].mean()), 2),
            "categories": {},
        }
        for c in cats:
            cname = CAT_NAMES[c]
            mw = float(w_cat[m, c].mean())
            mt1 = float(t1_cat[m, c].mean())
            mt5 = float(t5_cat[m, c].mean())
            mtk = float(tk_cat[m, c].mean())
            rec["categories"][cname] = {
                "top1_pct": round(100.0 * mt1, 2),
                "top5_pct": round(100.0 * mt5, 2),
                "top16_pct": round(100.0 * mtk, 2),
                "weight_pct": round(100.0 * mw, 2),
                "lift_w": round(mw / rand_p, 3),
                "lift_t1": round(mt1 / rand_p, 3),
                "lift_top16": round(mtk / rand_p, 3),
            }
        out[sname] = rec
    return out


def _ep_stage_metric(
    values: np.ndarray,
    ep_idx: np.ndarray,
    stage: np.ndarray,
    target_stage: int,
    n_eps: int,
) -> np.ndarray:
    """Aggregate chunk metric to per-episode mean within `target_stage` (NaN if missing)."""
    out = np.full(n_eps, np.nan, dtype=np.float64)
    sums = np.zeros(n_eps, dtype=np.float64)
    cnts = np.zeros(n_eps, dtype=np.int64)
    m = stage == target_stage
    np.add.at(sums, ep_idx[m], values[m])
    np.add.at(cnts, ep_idx[m], 1)
    ok = cnts > 0
    out[ok] = sums[ok] / cnts[ok]
    return out


def main() -> None:
    ensure_dirs()
    t0 = time.monotonic()
    meta = torch.load(D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    priors = torch.load(D63_CACHE_DIR / "exact_priors.pt", map_location="cpu", weights_only=False)
    bal_pools = torch.load(D63_CACHE_DIR / "balanced_pools.pt", map_location="cpu", weights_only=False)

    ch = meta["ch"]
    N = len(ch["task_id"])
    E = len(meta["ep"]["gid"])
    st = ch["macro_stage"]
    sp = ch["split"]
    bib = ch["is_bib"]
    ep_idx = ch["ep_idx"]

    slices = {
        "all_heldout": np.ones(N, dtype=bool),
        "test_unseen10": sp == 1,
        "val_only": sp == 0,
        "bib_all": bib,
        "non_bib_all": ~bib,
        "bib_test": bib & (sp == 1),
        "non_bib_test": (~bib) & (sp == 1),
    }

    summary: Dict[str, Any] = {
        "meta": {
            "n_episodes": E,
            "n_chunks": N,
            "pools": ["nat_all", "nat_same", "bal3_all", "bal3_same", "bal4_all", "bal4_same"],
            "slices": {k: int(v.sum()) for k, v in slices.items()},
        },
        "models": {},
        "paired_tests": {},
    }

    # Keep per-episode vectors for paired statistical tests
    ep_vectors: Dict[Tuple[str, str, str], np.ndarray] = {}
    csv_rows: List[Dict[str, Any]] = []

    for mk in MODEL_ORDER:
        chs = channels_for_model(mk)
        summary["models"][mk] = {"label": MODEL_SPECS[mk]["label"], "channels": {}}
        for ch_name in chs:
            r = torch.load(D63_CACHE_DIR / f"routing_{mk}_{ch_name}.pt", map_location="cpu", weights_only=False)
            ch_out: Dict[str, Any] = {}

            for pool_name, pr_key, cpr_key in (
                ("nat_all", "nat_all", "conf_nat_all"),
                ("nat_same", "nat_same", "conf_nat_same"),
            ):
                ch_out[pool_name] = {}
                for sl_name, sl_mask in slices.items():
                    ch_out[pool_name][sl_name] = _summarize_natural_pool(
                        r[pool_name], priors[pr_key], priors[cpr_key], st, sl_mask
                    )

            for pool_name in ("bal3_all", "bal3_same", "bal4_all", "bal4_same"):
                cats = bal_pools[pool_name]["cats"]
                ch_out[pool_name] = {}
                for sl_name, sl_mask in slices.items():
                    ch_out[pool_name][sl_name] = _summarize_balanced_pool(r[pool_name], cats, st, sl_mask)

            summary["models"][mk]["channels"][ch_name] = ch_out

            # Collect episode-level vectors for paired tests (grasp w_SS_DG, release w_DS_SG on nat_all & bal3_all & bal3_same)
            ep_vectors[(mk, ch_name, "nat_all_grasp_ssdg")] = _ep_stage_metric(
                r["nat_all"]["w_cat"][:, 1], ep_idx, st, 1, E
            )
            ep_vectors[(mk, ch_name, "nat_all_rel_dssg")] = _ep_stage_metric(
                r["nat_all"]["w_cat"][:, 2], ep_idx, st, 3, E
            )
            q3 = r["bal3_all"]["q_idx"]
            ep_vectors[(mk, ch_name, "bal3_all_grasp_ssdg")] = _ep_stage_metric(
                r["bal3_all"]["w_cat"][:, 1], ep_idx[q3], st[q3], 1, E
            )
            ep_vectors[(mk, ch_name, "bal3_all_rel_dssg")] = _ep_stage_metric(
                r["bal3_all"]["w_cat"][:, 2], ep_idx[q3], st[q3], 3, E
            )
            q3s = r["bal3_same"]["q_idx"]
            ep_vectors[(mk, ch_name, "bal3_same_grasp_ssdg")] = _ep_stage_metric(
                r["bal3_same"]["w_cat"][:, 1], ep_idx[q3s], st[q3s], 1, E
            )
            ep_vectors[(mk, ch_name, "bal3_same_rel_dssg")] = _ep_stage_metric(
                r["bal3_same"]["w_cat"][:, 2], ep_idx[q3s], st[q3s], 3, E
            )

            # Append clean flat CSV rows for nat_all and bal3_all across 5 stages
            for pool_name in ("nat_all", "nat_same", "bal3_all", "bal3_same", "bal4_all"):
                for sname in STAGE_NAMES:
                    srec = ch_out[pool_name]["all_heldout"].get(sname, {})
                    if srec.get("n", 0) == 0:
                        continue
                    row = {
                        "model": mk,
                        "label": MODEL_SPECS[mk]["label"],
                        "channel": ch_name,
                        "pool": pool_name,
                        "stage": sname,
                        "n": srec["n"],
                        "same_stage_w_pct": srec.get("same_stage_w_pct"),
                    }
                    for cname in CAT_NAMES:
                        cd = srec["categories"].get(cname)
                        if cd:
                            row[f"{cname}_t1"] = cd["top1_pct"]
                            row[f"{cname}_t16"] = cd["top16_pct"]
                            row[f"{cname}_w"] = cd["weight_pct"]
                            row[f"{cname}_lift_w"] = cd["lift_w"]
                    csv_rows.append(row)

    # Paired tests: (1) Router vs own bare z_op_cos; (2) each Reuse model vs lam_base & raw_125hz
    pt_router_vs_zop: Dict[str, Any] = {}
    pt_vs_baselines: Dict[str, Any] = {}
    metrics_to_test = [
        "nat_all_grasp_ssdg",
        "nat_all_rel_dssg",
        "bal3_all_grasp_ssdg",
        "bal3_all_rel_dssg",
        "bal3_same_grasp_ssdg",
        "bal3_same_rel_dssg",
    ]
    for mk in MODEL_ORDER:
        if MODEL_SPECS[mk]["has_router"]:
            pt_router_vs_zop[mk] = {
                m: _paired_ep_stats(ep_vectors[(mk, "router", m)], ep_vectors[(mk, "z_op_cos", m)])
                for m in metrics_to_test
            }
            if MODEL_SPECS[mk].get("has_pz_router"):
                pt_router_vs_zop[f"{mk}_pz_vs_zop"] = {
                    m: _paired_ep_stats(ep_vectors[(mk, "router_pz", m)], ep_vectors[(mk, "z_op_cos", m)])
                    for m in metrics_to_test
                }
        if mk not in ("raw_125hz", "lam_base"):
            pt_vs_baselines[f"{mk}_zop_vs_lam"] = {
                m: _paired_ep_stats(ep_vectors[(mk, "z_op_cos", m)], ep_vectors[("lam_base", "z_op_cos", m)])
                for m in metrics_to_test
            }
            pt_vs_baselines[f"{mk}_router_vs_lam"] = {
                m: _paired_ep_stats(ep_vectors[(mk, "router", m)], ep_vectors[("lam_base", "z_op_cos", m)])
                for m in metrics_to_test
            }
            pt_vs_baselines[f"{mk}_zop_vs_raw"] = {
                m: _paired_ep_stats(ep_vectors[(mk, "z_op_cos", m)], ep_vectors[("raw_125hz", "raw_cos", m)])
                for m in metrics_to_test
            }
    pt_vs_baselines["lam_zop_vs_raw"] = {
        m: _paired_ep_stats(ep_vectors[("lam_base", "z_op_cos", m)], ep_vectors[("raw_125hz", "raw_cos", m)])
        for m in metrics_to_test
    }

    summary["paired_tests"] = {
        "router_vs_own_zop": pt_router_vs_zop,
        "vs_lam_and_raw": pt_vs_baselines,
    }

    out_json = D63_PART1_DIR / "part1_summary.json"
    atomic_write_json(summary, out_json)

    out_csv = D63_PART1_DIR / "part1_stage_table.csv"
    fieldnames = sorted({k for row in csv_rows for k in row.keys()})
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    # Print crisp console summary
    print(f"\n=== D6.3 PART 1 SUMMARY (nat_all & bal3_all, All Held-out N=14,113) ===", flush=True)
    print(f"{'Model':14s} {'Chan':9s} | {'Grasp SS_DG W(Lift)':20s} | {'Rel DS_SG W(Lift)':18s} | {'Bal3 Grasp/Rel W':17s} | {'Bal3Same Grp/Rel':17s} | {'SameStgW':8s}", flush=True)
    for mk in MODEL_ORDER:
        for ch_name in channels_for_model(mk):
            if ch_name in ("z_ctx_cos", "full_cos"):
                continue
            d_na = summary["models"][mk]["channels"][ch_name]["nat_all"]["all_heldout"]
            d_b3 = summary["models"][mk]["channels"][ch_name]["bal3_all"]["all_heldout"]
            d_b3s = summary["models"][mk]["channels"][ch_name]["bal3_same"]["all_heldout"]
            g_na = d_na["grasp"]["categories"]["SS_DG"]
            r_na = d_na["release"]["categories"]["DS_SG"]
            g_b3 = d_b3["grasp"]["categories"]["SS_DG"]
            r_b3 = d_b3["release"]["categories"]["DS_SG"]
            g_b3s = d_b3s["grasp"]["categories"]["SS_DG"]
            r_b3s = d_b3s["release"]["categories"]["DS_SG"]
            print(
                f"{mk:14s} {ch_name:9s} | "
                f"{g_na['weight_pct']:5.1f}% ({g_na['lift_w']:5.2f}x)      | "
                f"{r_na['weight_pct']:5.1f}% ({r_na['lift_w']:5.2f}x)    | "
                f"{g_b3['weight_pct']:5.1f}% / {r_b3['weight_pct']:5.1f}%   | "
                f"{g_b3s['weight_pct']:5.1f}% / {r_b3s['weight_pct']:5.1f}%   | "
                f"{d_na['overall']['same_stage_w_pct']:5.1f}%",
                flush=True,
            )
    print(f"\n[D6.3 Part 1 DONE] Saved -> {out_json} & {out_csv} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
