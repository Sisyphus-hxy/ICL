"""Exp 3 - Layout robustness: does the same behaviour stay close in feature
space when the object layout changes?

libero   : the 50 episodes per task differ in initial object poses (audit:
           median bowl position delta ~0.13 m). We recover per-episode object
           xyz from states[0] free joints, take pairwise layout distance, and
           ask whether same-phase features stay closer than different-phase
           features as layout distance grows.
procedural: explicit layout_XX labels + crossed conditions; reuses the
           triplet of exp 2 but reports it from the layout side:
           same-proc/diff-layout must beat diff-proc/same-layout.

Metrics
  spearman(feature_dist, layout_dist)      same-phase frame pairs
  same-phase cross-layout distance /       phase-consistency ratio (lower>
  diff-phase same-layout distance          1 means phase beats layout)
  alignment acc vs layout quartile         does retrieval degrade with shift
  clip-level task retrieval                sanity: embeddings cluster by task

Outputs: outputs/layout_robustness/{libero_pairs.csv,procedural.csv,
         figs/*.png, summary.json}
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eval_shared as es

OUT = pathlib.Path(__file__).resolve().parent / "outputs" / "layout_robustness"


def layout_dist(a: np.ndarray, b: np.ndarray) -> float:
    """L2 between stacked initial object positions (aligned by object name
    order, both rows come from the same file so ordering matches)."""
    if a.shape != b.shape or not len(a):
        return np.nan
    return float(np.linalg.norm(a - b))


def frame_cos_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(1 - es.cosine(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-per-task", type=int, default=30)
    ap.add_argument("--frames-per-pair", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    idx = es.load_index()
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "figs").mkdir(exist_ok=True)

    rows, clip_rows = [], []
    cache = {}

    def load(n):
        if n not in cache:
            cache[n] = es.load_episode(n)
        return cache[n]

    # ------------------------------------------------------------- libero --
    for task, g in idx[idx.group == "libero"].groupby("task"):
        names = list(g.name)
        objs = {n: load(n) for n in names}
        have_obj = [n for n in names if len(objs[n]["init_obj_xyz"]) and objs[n]["init_obj_xyz"].shape == objs[names[0]]["init_obj_xyz"].shape]
        combos = list(itertools.combinations(have_obj, 2))
        rng.shuffle(combos)

        clipD, clipL = [], []
        for a, b in combos[: args.pairs_per_task]:
            A, B = objs[a], objs[b]
            ld = layout_dist(A["init_obj_xyz"], B["init_obj_xyz"])
            if np.isnan(ld):
                continue
            na, nb = A["pooled"].shape[0], B["pooled"].shape[0]
            # DTW-aligned same-phase pairs
            path = es.dtw_path(es.eef_tub(A["eef"], na), es.eef_tub(B["eef"], nb))
            step = max(1, len(path) // args.frames_per_pair)
            same_d, same_l = [], []
            for i, j in path[::step]:
                same_d.append(frame_cos_dist(A["pooled"][i], B["pooled"][j]))
                same_l.append(ld)
            # different-phase controls: same episode pair, shifted alignment
            diff_d = []
            for i, j in path[::step]:
                j2 = (j + nb // 3) % nb
                diff_d.append(frame_cos_dist(A["pooled"][i], B["pooled"][j2]))
            rows.append({"task": task, "pair": f"{a}|{b}", "layout_dist": ld,
                         "samephase_d": float(np.mean(same_d)),
                         "diffphase_d": float(np.mean(diff_d)),
                         "phase_margin": float(np.mean(diff_d) - np.mean(same_d))})
            # clip-level embed distance for task clustering
            ea, eb = es.clip_embed(A["pooled"]), es.clip_embed(B["pooled"])
            clipD.append(frame_cos_dist(es.l2n(ea), es.l2n(eb)))
            clipL.append(ld)
        if clipD:
            clip_rows.append({"task": task,
                              "spearman_clipfeat_layout": float(spearmanr(clipD, clipL).statistic)})
        print(f"  [libero] {task}: {min(len(combos), args.pairs_per_task)} pairs", flush=True)

    lp = pd.DataFrame(rows)
    lp.to_csv(OUT / "libero_pairs.csv", index=False)
    sp = lp.groupby("task").apply(
        lambda d: float(spearmanr(d.layout_dist, d.samephase_d).statistic), include_groups=False)
    pd.DataFrame({"spearman_samephase": sp}).to_csv(OUT / "libero_spearman.csv")

    lp["ld_q"] = pd.qcut(lp.layout_dist, 4, labels=["q1", "q2", "q3", "q4"])
    marg = lp.groupby("ld_q", observed=True)[["samephase_d", "diffphase_d", "phase_margin"]].mean()
    marg.to_csv(OUT / "libero_by_layoutquartile.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(lp.layout_dist, lp.samephase_d, s=8, alpha=.5, label="same-phase")
    axes[0].scatter(lp.layout_dist, lp.diffphase_d, s=8, alpha=.4, label="diff-phase", c="#e83")
    axes[0].set_xlabel("layout distance (init obj m)"); axes[0].set_ylabel("cosine dist")
    axes[0].legend(); axes[0].set_title("frame feature dist vs layout dist")
    marg[["samephase_d", "diffphase_d"]].plot.bar(ax=axes[1])
    axes[1].set_title("by layout-distance quartile")
    fig.tight_layout(); fig.savefig(OUT / "figs" / "libero_layout_vs_featdist.png", dpi=130); plt.close(fig)

    # clip-level task clustering sanity
    clips = []
    for task, g in idx[idx.group == "libero"].groupby("task"):
        for n in g.name:
            clips.append((task, es.clip_embed(load(n)["pooled"])))
    E = es.l2n(np.stack([c[1] for c in clips]))
    sim = E @ E.T
    np.fill_diagonal(sim, -np.inf)
    task_arr = np.array([c[0] for c in clips])
    task_acc = float((task_arr[sim.argmax(1)] == task_arr).mean())
    pd.DataFrame({"metric": ["clip_task_nn_acc"], "value": [task_acc]}).to_csv(OUT / "libero_task_cluster.csv", index=False)

    # ---------------------------------------------------------- procedural --
    prows = []
    for task, g in idx[idx.group == "procedural"].groupby("task"):
        names = list(g.name)
        data = {n: load(n) for n in names}
        metas = {n: data[n]["meta"] for n in names}
        procs = np.array([m["procedure"] for m in metas.values()])
        layouts = np.array([m["layout"] for m in metas.values()])
        mats = np.array([m["material"] for m in metas.values()])
        n = len(names)
        E = np.stack([es.tprofile(data[nm]["pooled"], 10) for nm in names])
        sim = es.l2n(E) @ es.l2n(E).T
        same_l, diff_l, same_p, diff_p = [], [], [], []
        for i, j in itertools.combinations(range(n), 2):
            d = 1 - sim[i, j]
            (same_l if layouts[i] == layouts[j] else diff_l).append(d)
            (same_p if procs[i] == procs[j] else diff_p).append(d)
        prows.append({"task": task,
                      "d_sameproc_difflayout": float(np.mean([1 - sim[i, j] for i, j in itertools.combinations(range(n), 2)
                                                            if procs[i] == procs[j] and layouts[i] != layouts[j]
                                                            and mats[i] == mats[j]] or [np.nan])),
                      "d_diffproc_samelayout": float(np.mean([1 - sim[i, j] for i, j in itertools.combinations(range(n), 2)
                                                            if procs[i] != procs[j] and layouts[i] == layouts[j]
                                                            and mats[i] == mats[j]] or [np.nan])),
                      "d_sameproc_samelayout": float(np.mean([1 - sim[i, j] for i, j in itertools.combinations(range(n), 2)
                                                            if procs[i] == procs[j] and layouts[i] == layouts[j]
                                                            and mats[i] == mats[j]] or [np.nan])),
                      })
    pr = pd.DataFrame(prows)
    pr["layout_margin"] = pr.d_diffproc_samelayout - pr.d_sameproc_difflayout
    pr.to_csv(OUT / "procedural.csv", index=False)

    (OUT / "summary.json").write_text(json.dumps({
        "libero_spearman_samephase_median": float(sp.median()),
        "libero_phase_margin_by_quartile": marg.phase_margin.round(4).to_dict(),
        "libero_clip_task_nn_acc": task_acc,
        "procedural": pr.set_index("task").round(4).to_dict("index"),
    }, indent=2))
    print("[done] ->", OUT)


if __name__ == "__main__":
    main()
