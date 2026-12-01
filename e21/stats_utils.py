"""Statistical analysis utilities for E21: multi-seed aggregation, exact 2x2x2 3-way ANOVA,
trial-level paired McNemar / 10k Bootstrap CI, seed-level paired t-tests, and failure-case mining.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from e20_1.analyze_and_report import _fmt_p, _load_rollout_csv, _paired_stats, _short_task

from . import ARCH_REGISTRY, E21_OUTPUT_DIR, EXP1_ARCH_KEYS, REPO_ROOT, SEEDS

PROTOS_MAIN = ("default", "shifted", "oracle_gt", "counterfactual", "no_demo")


def load_run_bundle(arch_key: str, model_key: str, seed: int) -> Optional[Dict[str, Any]]:
    """Load config, best offline val metrics, and 5-protocol closed-loop rollouts for one run."""
    pdir = E21_OUTPUT_DIR / "policies" / arch_key / model_key / f"seed{seed}"
    edir = E21_OUTPUT_DIR / "eval" / arch_key / model_key / f"seed{seed}"
    cfg_path = pdir / "config.json"
    met_path = pdir / "metrics.json"
    if not (cfg_path.is_file() and met_path.is_file()):
        return None

    cfg = json.loads(cfg_path.read_text())
    met = json.loads(met_path.read_text())
    best_ep = int(met["best_epoch"])
    hist = next((h for h in met["history"] if int(h["epoch"]) == best_ep), met["history"][-1])

    protos: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]] = {}
    summaries: Dict[str, Dict[str, Any]] = {}
    for pr in PROTOS_MAIN:
        csv_p = edir / pr / "rollout_results.csv"
        sum_p = edir / pr / "test_summary.json"
        if not (csv_p.is_file() and sum_p.is_file()):
            return None
        protos[pr] = _load_rollout_csv(csv_p, use_dfr=(pr == "counterfactual"))
        summaries[pr] = json.loads(sum_p.read_text())

    def _rate(pr: str, field: str = "ok") -> float:
        rows = protos[pr]
        return 100.0 * sum(1 for r in rows.values() if r[field]) / max(len(rows), 1)

    d_sr = _rate("default")
    s_sr = _rate("shifted")
    o_sr = _rate("oracle_gt")
    cf_dfr = _rate("counterfactual", "ok")
    cf_orig = _rate("counterfactual", "orig_ok")
    nd_sr = _rate("no_demo")
    m3 = (d_sr + s_sr + o_sr) / 3.0

    n_l3 = sum(len(protos[p]) for p in ("default", "shifted", "oracle_gt"))
    ok_l3 = sum(sum(1 for r in protos[p].values() if r["ok"]) for p in ("default", "shifted", "oracle_gt"))
    pooled_l3 = 100.0 * ok_l3 / max(n_l3, 1)

    n_all = n_l3 + len(protos["counterfactual"])
    ok_all = ok_l3 + sum(1 for r in protos["counterfactual"].values() if r["ok"])
    pooled_all = 100.0 * ok_all / max(n_all, 1)

    val = hist["val"]
    return {
        "arch_key": arch_key,
        "model_key": model_key,
        "seed": int(seed),
        "trainable_params": int(cfg["trainable_params"]),
        "lambda_align": float(cfg["lambda_align"]),
        "best_epoch": best_ep,
        "val_cross_mse10": float(val["ddim"]["cross"]["action10_mse"]),
        "val_mae7": float(val["ddim"]["cross"]["action7_mae"]),
        "val_grip_acc": 100.0 * float(val["ddim"]["cross"]["grip_sign_acc"]),
        "val_wrong_ratio": float(val["wrong_demo_ratio"]),
        "val_nodemo_ratio": float(val["no_demo_ratio"]),
        "val_align_cos": float(val["losses"]["align_cos_sim"]),
        "val_max_w": float(val["losses"]["max_w"]),
        "val_hn": float(val["losses"]["norm_entropy"]),
        "default": d_sr,
        "shifted": s_sr,
        "oracle_gt": o_sr,
        "mean3": m3,
        "pooled_l3": pooled_l3,
        "counterfactual_dfr": cf_dfr,
        "wrong_demo_orig": cf_orig,
        "no_demo": nd_sr,
        "pooled_all": pooled_all,
        "protos": protos,
        "summaries": summaries,
        "config": cfg,
    }


def load_e20_c_res_lat_bundle(model_key: str) -> Optional[Dict[str, Any]]:
    """Load E20's original `C_Res_Lat` (seed 42) run for a frozen encoder for Exp 4 comparison."""
    edir = REPO_ROOT / "e20/outputs/eval" / model_key / "joint_action_align"
    pdir = REPO_ROOT / "e20/outputs/policies" / model_key / "joint_action_align"
    if not (edir / "default/rollout_results.csv").is_file():
        return None
    protos: Dict[str, Dict[Tuple[str, int], Dict[str, Any]]] = {}
    summaries: Dict[str, Dict[str, Any]] = {}
    for pr in PROTOS_MAIN:
        csv_p = edir / pr / "rollout_results.csv"
        sum_p = edir / pr / "test_summary.json"
        if not csv_p.is_file():
            return None
        protos[pr] = _load_rollout_csv(csv_p, use_dfr=(pr == "counterfactual"))
        summaries[pr] = json.loads(sum_p.read_text()) if sum_p.is_file() else {}

    def _rate(pr: str, field: str = "ok") -> float:
        rows = protos[pr]
        return 100.0 * sum(1 for r in rows.values() if r[field]) / max(len(rows), 1)

    d_sr, s_sr, o_sr = _rate("default"), _rate("shifted"), _rate("oracle_gt")
    cf_dfr, cf_orig, nd_sr = _rate("counterfactual"), _rate("counterfactual", "orig_ok"), _rate("no_demo")
    m3 = (d_sr + s_sr + o_sr) / 3.0
    n_l3 = sum(len(protos[p]) for p in ("default", "shifted", "oracle_gt"))
    ok_l3 = sum(sum(1 for r in protos[p].values() if r["ok"]) for p in ("default", "shifted", "oracle_gt"))
    n_all = n_l3 + len(protos["counterfactual"])
    ok_all = ok_l3 + sum(1 for r in protos["counterfactual"].values() if r["ok"])
    met = json.loads((pdir / "metrics.json").read_text()) if (pdir / "metrics.json").is_file() else {}
    return {
        "arch_key": "E20_C_Res_Lat",
        "model_key": model_key,
        "seed": 42,
        "trainable_params": 152_344_714,
        "val_cross_mse10": float(met.get("best_val_cross_ddim_mse10", float("nan"))),
        "default": d_sr,
        "shifted": s_sr,
        "oracle_gt": o_sr,
        "mean3": m3,
        "pooled_l3": 100.0 * ok_l3 / max(n_l3, 1),
        "counterfactual_dfr": cf_dfr,
        "wrong_demo_orig": cf_orig,
        "no_demo": nd_sr,
        "pooled_all": 100.0 * ok_all / max(n_all, 1),
        "protos": protos,
        "summaries": summaries,
    }


def load_external_bpp_references() -> Dict[str, Dict[str, Any]]:
    """Load official non-strictly-aligned BPP / E20_1 reference benchmarks."""
    refs: Dict[str, Dict[str, Any]] = {}

    def _sr_csv(path: Path, use_dfr: bool = False) -> Optional[float]:
        if not path.is_file():
            return None
        rows = _load_rollout_csv(path, use_dfr=use_dfr)
        return 100.0 * sum(1 for r in rows.values() if r["ok"]) / max(len(rows), 1)

    def _orig_csv(path: Path) -> Optional[float]:
        if not path.is_file():
            return None
        rows = _load_rollout_csv(path, use_dfr=True)
        return 100.0 * sum(1 for r in rows.values() if r["orig_ok"]) / max(len(rows), 1)

    # 1. BPP RGB-only (Pretrained 6L Reader, 214.9M, 8ep)
    d = _sr_csv(REPO_ROOT / "e5/outputs/evaluation/bpp_rgb_only_fullpass/liberogen_goal_chain/rollout_results.csv")
    s = _sr_csv(REPO_ROOT / "e6/outputs/demoswap/shifted/bpp_rgb_only/rollout_results.csv")
    o = _sr_csv(REPO_ROOT / "e6/outputs/demoswap/oracle_gt/bpp_rgb_only/rollout_results.csv")
    if d is not None and s is not None and o is not None:
        refs["BPP_RGB_Pretrained"] = {
            "label": "BPP RGB-only (Pretrained 6L Reader, 215M, 8ep)",
            "params_m": 214.9,
            "epochs": 8,
            "default": d,
            "shifted": s,
            "oracle_gt": o,
            "mean3": (d + s + o) / 3.0,
            "counterfactual_dfr": None,
            "wrong_demo_orig": None,
            "no_demo": None,
        }

    # 2. BPP Full (Pretrained 6L Reader + Proprio + Demo Actions, 347.2M, 8ep)
    bf_sum = REPO_ROOT / "e5/outputs/evaluation/bpp_full_fullpass/liberogen_goal_chain/test_summary.json"
    if bf_sum.is_file():
        bf_d = 100.0 * float(json.loads(bf_sum.read_text())["success_rate"])
        refs["BPP_Full_Pretrained"] = {
            "label": "BPP Full (Pretrained 6L + Proprio/Act, 347M, 8ep)",
            "params_m": 347.2,
            "epochs": 8,
            "default": bf_d,
            "shifted": None,
            "oracle_gt": None,
            "mean3": None,
            "counterfactual_dfr": None,
            "wrong_demo_orig": None,
            "no_demo": None,
        }

    # 3. E20_1 (Frozen E19 G2 + Pretrained 6L BPP Convex Reader + 151M UNet, 246.8M, 8ep)
    e201_root = REPO_ROOT / "e20_1/outputs/eval/e19_g2_aligned"
    if (e201_root / "default/rollout_results.csv").is_file():
        d1 = _sr_csv(e201_root / "default/rollout_results.csv")
        s1 = _sr_csv(e201_root / "shifted/rollout_results.csv")
        o1 = _sr_csv(e201_root / "oracle_gt/rollout_results.csv")
        c1 = _sr_csv(e201_root / "counterfactual/rollout_results.csv", use_dfr=True)
        w1 = _orig_csv(e201_root / "counterfactual/rollout_results.csv")
        n1 = _sr_csv(e201_root / "no_demo/rollout_results.csv")
        refs["E20_1_PretrainedReader"] = {
            "label": "E20_1 (Frozen G2 + Pretrained 6L Convex + 151M UNet, 247M, 8ep)",
            "params_m": 246.8,
            "epochs": 8,
            "default": d1,
            "shifted": s1,
            "oracle_gt": o1,
            "mean3": (d1 + s1 + o1) / 3.0 if (d1 and s1 and o1) else None,
            "counterfactual_dfr": c1,
            "wrong_demo_orig": w1,
            "no_demo": n1,
        }
    return refs


def aggregate_seeds(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute multi-seed mean & sample std (ddof=1) across seeds for one architecture."""
    fields = [
        "val_cross_mse10",
        "val_mae7",
        "val_grip_acc",
        "val_wrong_ratio",
        "val_nodemo_ratio",
        "val_align_cos",
        "val_max_w",
        "val_hn",
        "default",
        "shifted",
        "oracle_gt",
        "mean3",
        "pooled_l3",
        "counterfactual_dfr",
        "wrong_demo_orig",
        "no_demo",
        "pooled_all",
    ]
    out: Dict[str, Any] = {
        "arch_key": runs[0]["arch_key"],
        "model_key": runs[0]["model_key"],
        "n_seeds": len(runs),
        "seeds": [r["seed"] for r in runs],
        "trainable_params": runs[0]["trainable_params"],
        "lambda_align": runs[0]["lambda_align"],
    }
    for f in fields:
        vals = np.array([float(r[f]) for r in runs], dtype=np.float64)
        out[f"{f}_mean"] = float(np.mean(vals))
        out[f"{f}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out[f"{f}_vals"] = [float(v) for v in vals]
    return out


def pool_multiseed_trials(
    runs: List[Dict[str, Any]],
    proto_names: Tuple[str, ...],
) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Pool exact trial-level outcomes keyed by `(seed::proto::task, layout)` for paired tests."""
    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for r in runs:
        s = r["seed"]
        for pr in proto_names:
            for (task, layout), rec in r["protos"][pr].items():
                out[(f"s{s}::{pr}::{task}", layout)] = rec
    return out


def paired_multiseed_comparison(
    runs_b: List[Dict[str, Any]],
    runs_a: List[Dict[str, Any]],
    *,
    label: str,
) -> List[Dict[str, Any]]:
    """Compute trial-paired McNemar + 10k Bootstrap CI across matched seeds AND seed-level t-test."""
    by_seed_b = {r["seed"]: r for r in runs_b}
    by_seed_a = {r["seed"]: r for r in runs_a}
    common_seeds = sorted(set(by_seed_b.keys()) & set(by_seed_a.keys()))
    rb = [by_seed_b[s] for s in common_seeds]
    ra = [by_seed_a[s] for s in common_seeds]

    proto_groups = [
        ("default", ("default",)),
        ("shifted", ("shifted",)),
        ("oracle_gt", ("oracle_gt",)),
        ("counterfactual", ("counterfactual",)),
        ("pooled_l3", ("default", "shifted", "oracle_gt")),
        ("pooled_all", ("default", "shifted", "oracle_gt", "counterfactual")),
    ]
    metric_map = {
        "default": "default",
        "shifted": "shifted",
        "oracle_gt": "oracle_gt",
        "counterfactual": "counterfactual_dfr",
        "pooled_l3": "pooled_l3",
        "pooled_all": "pooled_all",
    }

    rows: List[Dict[str, Any]] = []
    for pname, plist in proto_groups:
        pb = pool_multiseed_trials(rb, plist)
        pa = pool_multiseed_trials(ra, plist)
        st = _paired_stats(pb, pa, n_boot=10000, seed=42)

        # Seed-level paired t-test (n = len(common_seeds))
        mkey = metric_map[pname]
        vb = np.array([r[mkey] for r in rb], dtype=np.float64)
        va = np.array([r[mkey] for r in ra], dtype=np.float64)
        if len(common_seeds) >= 2:
            t_stat, t_p = stats.ttest_rel(vb, va)
            seed_delta = float(np.mean(vb - va))
            seed_sd = float(np.std(vb - va, ddof=1))
        else:
            t_stat, t_p = float("nan"), float("nan")
            seed_delta, seed_sd = float(vb[0] - va[0]), 0.0

        rows.append(
            {
                "pair": label,
                "protocol": pname,
                "n_seeds": len(common_seeds),
                **st,
                "seed_delta_pp": seed_delta,
                "seed_delta_sd": seed_sd,
                "seed_ttest_t": float(t_stat) if math.isfinite(t_stat) else None,
                "seed_ttest_p": float(t_p) if math.isfinite(t_p) else None,
            }
        )
    return rows


def run_2x2x2_anova(exp1_runs: Dict[str, List[Dict[str, Any]]], metric: str) -> Dict[str, Any]:
    """Exact orthogonal 2x2x2 3-way factorial ANOVA on balanced multi-seed Exp 1 observations.

    Coding:
      R (Reader):  -1 = convex,      +1 = xattn
      A (Adapter): -1 = residual,    +1 = direct
      D (Decoder): -1 = latent_only, +1 = visual_skip
    """
    obs: List[Tuple[int, int, int, float]] = []
    cell_means: Dict[Tuple[int, int, int], float] = {}
    for ak in EXP1_ARCH_KEYS:
        spec = ARCH_REGISTRY[ak]
        r_c = 1 if spec.reader_type == "xattn" else -1
        a_c = 1 if spec.adapter_type == "direct" else -1
        d_c = 1 if spec.decoder_type == "visual_skip" else -1
        vals = [float(run[metric]) for run in exp1_runs[ak]]
        cell_means[(r_c, a_c, d_c)] = float(np.mean(vals))
        for v in vals:
            obs.append((r_c, a_c, d_c, v))

    N = len(obs)
    y = np.array([o[3] for o in obs], dtype=np.float64)
    grand_mean = float(np.mean(y))
    ss_total = float(np.sum((y - grand_mean) ** 2))

    # Within-cell residual SS (df = N - 8)
    ss_err = 0.0
    for r_c, a_c, d_c, v in obs:
        ss_err += (v - cell_means[(r_c, a_c, d_c)]) ** 2
    df_err = N - 8
    ms_err = ss_err / max(df_err, 1)

    contrasts = [
        ("Reader (CrossAttn - Convex)", lambda r, a, d: r),
        ("Adapter (Direct - Residual)", lambda r, a, d: a),
        ("Decoder (VisualSkip - Latent)", lambda r, a, d: d),
        ("Reader x Adapter", lambda r, a, d: r * a),
        ("Reader x Decoder", lambda r, a, d: r * d),
        ("Adapter x Decoder", lambda r, a, d: a * d),
        ("Reader x Adapter x Decoder", lambda r, a, d: r * a * d),
    ]

    effects: List[Dict[str, Any]] = []
    for name, fn in contrasts:
        c = np.array([fn(r, a, d) for r, a, d, _ in obs], dtype=np.float64)
        pos_mean = float(np.mean(y[c > 0]))
        neg_mean = float(np.mean(y[c < 0]))
        delta = pos_mean - neg_mean
        # Orthogonal contrast SS for balanced 2^3 design: (sum c_i y_i)^2 / N
        ss = float((np.dot(c, y) ** 2) / N)
        f_val = ss / max(ms_err, 1e-12)
        p_val = float(stats.f.sf(f_val, 1, df_err))
        eta2_p = ss / max(ss + ss_err, 1e-12)
        effects.append(
            {
                "term": name,
                "pos_mean": pos_mean,
                "neg_mean": neg_mean,
                "delta": delta,
                "ss": ss,
                "df": 1,
                "f_stat": f_val,
                "p_value": p_val,
                "partial_eta2": eta2_p,
                "significant": bool(p_val < 0.05),
            }
        )

    return {
        "metric": metric,
        "N": N,
        "df_error": df_err,
        "ms_error": ms_err,
        "ss_total": ss_total,
        "ss_error": ss_err,
        "grand_mean": grand_mean,
        "effects": effects,
    }


def aggregate_failure_types(
    runs: List[Dict[str, Any]],
    protocol: str,
) -> Dict[str, Any]:
    """Pool mutually-exclusive physical failure types across all seeds for a given protocol."""
    ft_order = [
        "success",
        "step1_only_timeout",
        "step1_regressed",
        "wrong_task_executed",
        "grasped_no_subgoal",
        "never_grasped_or_approach_fail",
    ]
    counts: Counter = Counter()
    total = 0
    for r in runs:
        s = r["summaries"][protocol]
        for k, v in s.get("failure_types", {}).items():
            counts[k] += int(v)
            total += int(v)
    return {
        "total": total,
        "counts": {k: int(counts.get(k, 0)) for k in ft_order},
        "rates_pct": {k: 100.0 * counts.get(k, 0) / max(total, 1) for k in ft_order},
    }


def per_task_rates(runs: List[Dict[str, Any]], protocol: str) -> Dict[str, float]:
    """Mean per-task success rate pooled across seeds."""
    ok_by_t: Dict[str, int] = defaultdict(int)
    n_by_t: Dict[str, int] = defaultdict(int)
    for r in runs:
        for (task, _layout), rec in r["protos"][protocol].items():
            n_by_t[task] += 1
            if rec["ok"]:
                ok_by_t[task] += 1
    return {t: 100.0 * ok_by_t[t] / max(n_by_t[t], 1) for t in sorted(n_by_t.keys())}


def mine_failure_cases(
    runs_by_arch: Dict[str, List[Dict[str, Any]]],
    *,
    protocol: str = "oracle_gt",
) -> Dict[str, Any]:
    """Mine concrete paired episode-level case studies across 3 seeds."""

    def _per_episode_stats(arch: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
        by_ep: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
        for r in runs_by_arch[arch]:
            csv_p = E21_OUTPUT_DIR / "eval" / arch / r["model_key"] / f"seed{r['seed']}" / protocol / "rollout_results.csv"
            with open(csv_p) as f:
                for row in csv.DictReader(f):
                    key = (row["task"], int(row["layout"]))
                    by_ep[key].append(
                        {
                            "seed": r["seed"],
                            "ok": row["demo_following_success"].lower() == "true",
                            "failure_type": row["failure_type"],
                            "steps": int(row["steps"]),
                            "mean_max_w": float(row.get("mean_max_w", 0.0)),
                            "donor": row.get("donor", ""),
                        }
                    )
        out = {}
        for k, lst in by_ep.items():
            n_ok = sum(1 for x in lst if x["ok"])
            fts = [x["failure_type"] for x in lst if not x["ok"]]
            out[k] = {
                "n_ok": n_ok,
                "n_tot": len(lst),
                "top_fail": Counter(fts).most_common(1)[0][0] if fts else "success",
                "mean_steps": float(np.mean([x["steps"] for x in lst])),
                "mean_max_w": float(np.mean([x["mean_max_w"] for x in lst])),
                "donor": lst[0]["donor"],
            }
        return out

    ep_c = _per_episode_stats("C_Res_Lat")
    ep_cv = _per_episode_stats("C_Res_Vis")
    ep_x = _per_episode_stats("X_Res_Vis")
    ep_d = _per_episode_stats("Direct_XAttn_Matched")
    ep_b = _per_episode_stats("BPP_Scratch")

    all_keys = sorted(set(ep_c) & set(ep_x) & set(ep_d) & set(ep_b))

    def _select(pred, sort_key, limit: int = 8) -> List[Dict[str, Any]]:
        matched = [k for k in all_keys if pred(k)]
        matched.sort(key=sort_key, reverse=True)
        res = []
        for task, layout in matched[:limit]:
            res.append(
                {
                    "task": _short_task(task),
                    "full_task": task,
                    "layout": layout,
                    "donor": ep_c[(task, layout)]["donor"],
                    "C_Res_Lat": f"{ep_c[(task, layout)]['n_ok']}/3 ({ep_c[(task, layout)]['top_fail']})",
                    "C_Res_Vis": f"{ep_cv[(task, layout)]['n_ok']}/3 ({ep_cv[(task, layout)]['top_fail']})",
                    "X_Res_Vis": f"{ep_x[(task, layout)]['n_ok']}/3 ({ep_x[(task, layout)]['top_fail']})",
                    "Direct_XAttn_Matched": f"{ep_d[(task, layout)]['n_ok']}/3 ({ep_d[(task, layout)]['top_fail']})",
                    "BPP_Scratch": f"{ep_b[(task, layout)]['n_ok']}/3 ({ep_b[(task, layout)]['top_fail']})",
                }
            )
        return res

    # Case 1: Convex fails (0/3), CrossAttn rescues (3/3 on both X_Res_Vis and Direct_XAttn_Matched)
    convex_rescued = _select(
        lambda k: ep_c[k]["n_ok"] == 0 and ep_x[k]["n_ok"] == 3 and ep_d[k]["n_ok"] == 3,
        lambda k: (ep_c[k]["mean_steps"], -k[1]),
        limit=8,
    )
    # Case 2: Latent-only fails (0/3 on C_Res_Lat), Visual-Skip rescues (3/3 on C_Res_Vis & X_Res_Vis)
    viskip_rescued = _select(
        lambda k: ep_c[k]["n_ok"] == 0 and ep_cv[k]["n_ok"] == 3 and ep_x[k]["n_ok"] == 3,
        lambda k: (ep_c[k]["mean_steps"], -k[1]),
        limit=6,
    )
    # Case 3: Frozen G2 policies struggle (<=1/3 on X_Res_Vis & Direct), BPP_Scratch succeeds (3/3)
    bpp_only_wins = _select(
        lambda k: ep_x[k]["n_ok"] <= 1 and ep_d[k]["n_ok"] <= 1 and ep_b[k]["n_ok"] == 3,
        lambda k: (3 - ep_x[k]["n_ok"] - ep_d[k]["n_ok"], ep_x[k]["mean_steps"]),
        limit=8,
    )
    # Case 4: Frozen G2 succeeds (3/3 on X_Res_Vis & Direct), BPP_Scratch struggles (<=1/3)
    g2_beats_bpp = _select(
        lambda k: ep_x[k]["n_ok"] == 3 and ep_d[k]["n_ok"] >= 2 and ep_b[k]["n_ok"] <= 1,
        lambda k: (ep_x[k]["n_ok"] + ep_d[k]["n_ok"] - ep_b[k]["n_ok"], -k[1]),
        limit=6,
    )
    # Case 5: Universal hard failures (0/3 on ALL 4 architectures)
    universal_hard = _select(
        lambda k: ep_c[k]["n_ok"] == 0 and ep_x[k]["n_ok"] == 0 and ep_d[k]["n_ok"] == 0 and ep_b[k]["n_ok"] == 0,
        lambda k: (ep_b[k]["mean_steps"], -k[1]),
        limit=8,
    )

    return {
        "protocol": protocol,
        "total_episodes": len(all_keys),
        "counts": {
            "convex_0of3_rescued_3of3_by_xattn": sum(
                1 for k in all_keys if ep_c[k]["n_ok"] == 0 and ep_x[k]["n_ok"] == 3 and ep_d[k]["n_ok"] == 3
            ),
            "convex_lat_0of3_rescued_3of3_by_viskip": sum(
                1 for k in all_keys if ep_c[k]["n_ok"] == 0 and ep_cv[k]["n_ok"] == 3 and ep_x[k]["n_ok"] == 3
            ),
            "g2_le1_bpp_3of3": sum(
                1 for k in all_keys if ep_x[k]["n_ok"] <= 1 and ep_d[k]["n_ok"] <= 1 and ep_b[k]["n_ok"] == 3
            ),
            "g2_3of3_bpp_le1": sum(
                1 for k in all_keys if ep_x[k]["n_ok"] == 3 and ep_d[k]["n_ok"] >= 2 and ep_b[k]["n_ok"] <= 1
            ),
            "universal_0of3_all_archs": sum(
                1 for k in all_keys if ep_c[k]["n_ok"] == 0 and ep_x[k]["n_ok"] == 0 and ep_d[k]["n_ok"] == 0 and ep_b[k]["n_ok"] == 0
            ),
        },
        "convex_rescued_by_xattn": convex_rescued,
        "viskip_rescued": viskip_rescued,
        "bpp_only_wins": bpp_only_wins,
        "g2_beats_bpp": g2_beats_bpp,
        "universal_hard": universal_hard,
    }
