"""Exp 2 - Behavior discrimination: same goal, different execution.

Procedural clips pair identical task goals with different procedures:
  obstacle : narrow (through the gap) vs wide (detour +25mm, ~2x duration)
  cup      : normal vs gentle (same path, ~3-5x slower, levelled orientation)

The material confound of the source demos (plastic<->narrow, glass<->wide) is
resolved in cross_obstacle_grasped where material x procedure are crossed.

Clip embeddings compared (all frozen features, no learning):
  mean      global mean-pooled vector
  meanstd   [mean||std] over tubelets
  tprofile  10 normalized-time bins -> duration-invariant temporal aggregate

Tests per task:
  loso      leave-one-out nearest-neighbour procedure accuracy
  triplet   d(anchor, same-proc/diff-layout) < d(anchor, diff-proc/same-layout)
  knn_xval  3-NN procedure classifier trained on a subset of layouts,
            evaluated on held-out layouts
  duration  baseline that classifies procedure from clip length alone, plus
            loso restricted to duration-matched negatives

Outputs: outputs/behavior_discrimination/{loso.csv,triplets.csv,knn.csv,
         duration.csv, figs/*.png, summary.json}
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

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eval_shared as es

OUT = pathlib.Path(__file__).resolve().parent / "outputs" / "behavior_discrimination"

EMBEDS = ["mean", "meanstd", "tprofile"]


def embed_of(kind: str, pooled: np.ndarray) -> np.ndarray:
    if kind == "mean":
        return pooled.mean(0)
    if kind == "meanstd":
        return es.clip_embed(pooled)
    return es.tprofile(pooled, 10)


def pairwise_cos(embs: np.ndarray) -> np.ndarray:
    e = es.l2n(embs)
    return e @ e.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    idx = es.load_index()
    OUT.mkdir(parents=True, exist_ok=True)

    loso_rows, trip_rows, knn_rows, dur_rows = [], [], [], []

    for task, g in idx[idx.group == "procedural"].groupby("task"):
        names = list(g.name)
        metas = []
        pooleds = []
        for n in names:
            e = es.load_episode(n)
            metas.append(e["meta"]); pooleds.append(e["pooled"])
        procs = np.array([m["procedure"] for m in metas])
        layouts = np.array([m["layout"] for m in metas])
        mats = np.array([m["material"] for m in metas])
        seeds = np.array([m["seed"] for m in metas])
        ntubs = np.array([m["n_tub"] for m in metas], float)
        if len(set(procs)) < 2:
            continue

        for emb in EMBEDS:
            E = np.stack([embed_of(emb, p) for p in pooleds])
            sim = pairwise_cos(E)
            np.fill_diagonal(sim, -np.inf)

            # ---- LOSO procedure NN
            nn = sim.argmax(1)
            hit = procs[nn] == procs
            loso_rows.append({"task": task, "embed": emb, "metric": "loso_all",
                              "value": float(hit.mean()), "n": len(names)})
            # (a same-leaf LOSO test is degenerate: each layout+material+seed
            # leaf holds exactly one clip per procedure, so the only candidate
            # always has the opposite procedure — covered by the triplet below)
            # duration-matched negatives only
            mask_d = np.abs(ntubs[:, None] - ntubs[None, :]) / ntubs[:, None] <= 0.15
            np.fill_diagonal(mask_d, False)
            sim_d = np.where(mask_d, sim, -np.inf)
            nn_d = sim_d.argmax(1); okd = mask_d.any(1)
            loso_rows.append({"task": task, "embed": emb, "metric": "loso_durmatched",
                              "value": float((procs[nn_d[okd]] == procs[okd]).mean()),
                              "n": int(okd.sum())})

            # ---- triplets: proc vs layout
            t_acc, t_n = [], 0
            for i in range(len(names)):
                pos = (procs == procs[i]) & (layouts != layouts[i])
                neg = (procs != procs[i]) & (layouts == layouts[i]) & (mats == mats[i])
                if "grasped" in task or task.startswith("cross"):
                    pos &= (mats == mats[i]) & (seeds == seeds[i])
                    neg &= seeds == seeds[i]
                pi_, ni_ = np.where(pos)[0], np.where(neg)[0]
                if not len(pi_) or not len(ni_):
                    continue
                t_acc += [float(sim[i, p] > sim[i, nn]) for p in pi_ for nn in ni_]
                t_n += len(pi_) * len(ni_)
            if t_acc:
                trip_rows.append({"task": task, "embed": emb, "metric": "triplet_proc_vs_layout",
                                  "value": float(np.mean(t_acc)), "n": len(t_acc)})

            # ---- triplets: material (cross_* only, same procedure both sides)
            if len(set(mats) - {""}) > 1:
                m_acc = []
                for i in range(len(names)):
                    pos = (mats == mats[i]) & (layouts != layouts[i]) & (procs == procs[i])
                    neg = (mats != mats[i]) & (layouts == layouts[i]) & (procs == procs[i]) & (seeds == seeds[i])
                    pi_, ni_ = np.where(pos)[0], np.where(neg)[0]
                    m_acc += [float(sim[i, p] > sim[i, nn]) for p in pi_ for nn in ni_]
                if m_acc:
                    trip_rows.append({"task": task, "embed": emb, "metric": "triplet_material_vs_layout",
                                      "value": float(np.mean(m_acc)), "n": len(m_acc)})

            # ---- cross-layout kNN
            uniq = sorted(set(layouts))
            if len(uniq) >= 3:
                holdout = uniq[::2]
                tr = ~np.isin(layouts, holdout); te = ~tr
                X = es.l2n(E)
                simx = X[te] @ X[tr].T
                pred = []
                for r in simx:
                    k = min(3, tr.sum())
                    top = np.argsort(-r)[:k]
                    vals, cnt = np.unique(procs[tr][top], return_counts=True)
                    pred.append(vals[cnt.argmax()])
                acc = float((np.array(pred) == procs[te]).mean())
                knn_rows.append({"task": task, "embed": emb, "metric": "knn3_crosslayout",
                                 "value": acc, "n": int(te.sum()),
                                 "holdout": ";".join(holdout)})

        # ---- duration-only baseline (best of the two label assignments)
        lo = np.median(ntubs)
        a_, b_ = sorted(set(procs))
        pred = np.where(ntubs >= lo, a_, b_)
        pred2 = np.where(ntubs >= lo, b_, a_)
        dur_rows.append({"task": task, "metric": "duration_threshold",
                         "value": float(max((pred == procs).mean(), (pred2 == procs).mean())),
                         "n": len(names)})

    loso = pd.DataFrame(loso_rows); trip = pd.DataFrame(trip_rows)
    knn = pd.DataFrame(knn_rows); dur = pd.DataFrame(dur_rows)
    for df, f in [(loso, "loso.csv"), (trip, "triplets.csv"), (knn, "knn.csv"), (dur, "duration.csv")]:
        df.to_csv(OUT / f, index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    piv = loso.pivot_table(index="embed", columns="metric", values="value", aggfunc="mean").reindex(EMBEDS)
    piv.plot.bar(ax=axes[0]); axes[0].set_title("LOSO NN procedure acc"); axes[0].set_ylim(0, 1)
    tp = trip.pivot_table(index="embed", columns="metric", values="value", aggfunc="mean").reindex(EMBEDS)
    tp.plot.bar(ax=axes[1]); axes[1].set_title("triplet acc"); axes[1].set_ylim(0, 1)
    if len(knn):
        k = knn.groupby("embed").value.mean().reindex(EMBEDS)
        k.plot.bar(ax=axes[2]); axes[2].set_title("3NN cross-layout proc acc"); axes[2].set_ylim(0, 1)
    (OUT / "figs").mkdir(exist_ok=True)
    fig.tight_layout(); fig.savefig(OUT / "figs" / "overview.png", dpi=130); plt.close(fig)

    def flat(df, keys):
        return {"/".join(map(str, k)): round(float(v), 4)
                for k, v in df.groupby(keys).value.mean().items()}

    (OUT / "summary.json").write_text(json.dumps({
        "loso": flat(loso, ["embed", "metric"]),
        "triplet": flat(trip, ["embed", "metric"]),
        "knn": {str(k): round(float(v), 4) for k, v in knn.groupby("embed").value.mean().items()},
        "duration_baseline": {str(k): round(float(v), 4) for k, v in dur.set_index("task").value.items()},
    }, indent=2))
    print("[done] ->", OUT)


if __name__ == "__main__":
    main()
