"""Exp 1 - Temporal alignment: retrieve the corresponding execution stage of a
current observation inside a *different* demonstration.

Two ground truths:
  procedural : semantic `phase` labels (grasp/transport/place) from the
               trajectory csv — a real execution-stage label.
  libero     : DTW pseudo-GT on the end-effector trajectory (same-task pairs).

Controls that keep the score honest:
  px          raw-pixel descriptor retrieval (low-level appearance)
  normtime    retrieve s = t/n_q * n_s (constant-speed prior, no vision)
  episodevec  one clip-level JEPA vector broadcast to every query frame —
              wins only by global appearance, contains no temporal info
  eef         retrieval on proprioception itself (sensor baseline)

Feature variants compared:
  pooled   spatial mean per tubelet
  smooth   pooled + +/-2-tubelet temporal mean (simple temporal aggregation)
  patch    symmetric Chamfer match on the 6x6 token grid (spatial tokens)

Outputs: outputs/temporal_alignment/{procedural,libero}/metrics.csv,
         *_by_pair.csv, figs/*.png, failures/*.png, summary.json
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
import data_lib
import eval_shared as es

OUT = pathlib.Path(__file__).resolve().parent / "outputs" / "temporal_alignment"

METHODS = ["jepa_pooled", "jepa_smooth", "jepa_patch", "px", "normtime", "episodevec", "eef"]


def method_retrieve(m: str, Q: dict, S: dict, rng) -> np.ndarray:
    nq, ns = Q["pooled"].shape[0], S["pooled"].shape[0]
    if m == "normtime":
        return np.clip((np.arange(nq) / nq * ns).astype(int), 0, ns - 1)
    if m == "episodevec":
        q = np.repeat(es.clip_embed(Q["pooled"])[None], nq, axis=0)
        s = np.repeat(es.clip_embed(S["pooled"])[None], ns, axis=0)
        return es.retrieve(q, s)
    if m == "px":
        return es.retrieve(Q["px"], S["px"])
    if m == "eef":
        return es.retrieve(es.eef_tub(Q["eef"], nq), es.eef_tub(S["eef"], ns))
    if m == "jepa_pooled":
        return es.retrieve(Q["pooled"], S["pooled"])
    if m == "jepa_smooth":
        return es.retrieve(es.smooth(Q["pooled"], 2), es.smooth(S["pooled"], 2))
    if m == "jepa_patch":
        return es.retrieve_patchmatch(Q["patch"], S["patch"])
    raise ValueError(m)


def score_pair(Q, S, ret, gt_idx) -> dict:
    """ret: retrieved support idx per query tub; gt_idx: GT support idx per tub."""
    nq = len(ret)
    err_tub = np.abs(ret - gt_idx)
    nerr = np.abs(ret / S["pooled"].shape[0] - np.arange(nq) / nq)
    return {
        "acc_tub2": float((err_tub <= 2).mean()),
        "acc_tub5": float((err_tub <= 5).mean()),
        "err_tub_mean": float(err_tub.mean()),
        "nphase_err_mean": float(nerr.mean()),
        "acc_nphase10": float((nerr <= 0.10).mean()),
    }


def phase_score_pair(Q, S, ret) -> dict:
    hit = S["phase"][ret] == Q["phase"]
    out = {"phase_acc": float(hit.mean())}
    for p, pid in data_lib.PHASE_TO_ID.items():
        m = Q["phase"] == pid
        out[f"phase_acc_{p}"] = float(hit[m].mean()) if m.any() else np.nan
    return out


# ------------------------------------------------------------- procedural --


def run_procedural(idx: pd.DataFrame, rng) -> tuple[pd.DataFrame, dict]:
    rows, cache = [], {}
    eps = idx[(idx.group == "procedural")]

    def load(name):
        if name not in cache:
            cache[name] = es.load_episode(name)
        return cache[name]

    pairs = []
    for task, g in eps.groupby("task"):
        names = list(g.name)
        for a, b in itertools.permutations(names, 2):
            qa, qb = load(a), load(b)
            if (qa["phase"] >= 0).all() and (qb["phase"] >= 0).all():
                pairs.append((a, b))
    patch_budget = 300
    for pi, (a, b) in enumerate(pairs):
        Q, S = load(a), load(b)
        ma, mb = Q["meta"], S["meta"]
        nq, ns = Q["pooled"].shape[0], S["pooled"].shape[0]
        path = es.dtw_path(es.eef_tub(Q["eef"], nq), es.eef_tub(S["eef"], ns))
        gt = np.array([int(np.median(path[path[:, 0] == i, 1]))
                       if (path[:, 0] == i).any() else -1 for i in range(nq)])
        valid = gt >= 0
        same_proc = ma["procedure"] == mb["procedure"]
        same_layout = ma["layout"] == mb["layout"]
        for m in METHODS:
            if m == "jepa_patch" and pi >= patch_budget:
                continue
            ret = method_retrieve(m, Q, S, rng)
            r = score_pair(Q, S, ret, np.clip(gt, 0, ns - 1))
            ev = np.abs(ret[valid] - gt[valid])
            r["acc_tub2"] = float((ev <= 2).mean())
            r["acc_tub5"] = float((ev <= 5).mean())
            r["err_tub_mean"] = float(ev.mean())
            r |= phase_score_pair(Q, S, ret)
            rows.append({"pair": f"{a}->{b}", "task": ma["task"], "method": m,
                         "same_proc": same_proc, "same_layout": same_layout,
                         "same_material": ma["material"] == mb["material"],
                         "q_proc": ma["procedure"], "s_proc": mb["procedure"],
                         "q_layout": ma["layout"], "s_layout": mb["layout"], **r})
        if (pi + 1) % 200 == 0:
            print(f"  [proc] {pi+1}/{len(pairs)} pairs", flush=True)
    return pd.DataFrame(rows), cache


# ----------------------------------------------------------------- libero --


def run_libero(idx: pd.DataFrame, rng, pairs_per_task=40, patch_pairs=150) -> tuple[pd.DataFrame, dict]:
    rows, cache = [], {}
    eps = idx[(idx.group == "libero")]

    def load(name):
        if name not in cache:
            cache[name] = es.load_episode(name)
        return cache[name]

    patch_done = 0
    for task, g in eps.groupby("task"):
        names = list(g.name)
        combos = list(itertools.combinations(names, 2))
        rng.shuffle(combos)
        for a, b in combos[:pairs_per_task]:
            Q, S = load(a), load(b)
            nq, ns = Q["pooled"].shape[0], S["pooled"].shape[0]
            path = es.dtw_path(es.eef_tub(Q["eef"], nq), es.eef_tub(S["eef"], ns))
            gt = np.zeros(nq, int)                      # a-tub -> b-tub (DTW)
            for i in range(nq):
                js = path[path[:, 0] == i, 1]
                gt[i] = int(np.median(js)) if len(js) else -1
            valid = gt >= 0
            for m in METHODS:
                if m == "jepa_patch":
                    if patch_done >= patch_pairs:
                        continue
                ret = method_retrieve(m, Q, S, rng)
                r = score_pair(Q, S, ret, gt)
                r = {k: (float(np.array(v)) if not isinstance(v, float) else v) for k, v in r.items()}
                # recompute on valid only
                ev = np.abs(ret[valid] - gt[valid])
                r["acc_tub2"] = float((ev <= 2).mean())
                r["acc_tub5"] = float((ev <= 5).mean())
                r["err_tub_mean"] = float(ev.mean())
                ne = np.abs(ret[valid] / ns - np.arange(nq)[valid] / nq)
                r["nphase_err_mean"] = float(ne.mean())
                r["acc_nphase10"] = float((ne <= 0.10).mean())
                # monotonicity: concordance of retrieved order
                rv = ret[valid]
                conc = sum(1 for x in range(len(rv)) for y in range(x + 1, len(rv)) if rv[y] >= rv[x])
                r["concordance"] = float(conc / max(1, len(rv) * (len(rv) - 1) / 2))
                rows.append({"pair": f"{a}->{b}", "task": task, "method": m, **r})
            patch_done += 1
        print(f"  [libero] {task} done ({min(pairs_per_task, len(combos))} pairs)", flush=True)
    return pd.DataFrame(rows), cache


# -------------------------------------------------------------------- figs --


def fig_bars(df: pd.DataFrame, metric: str, title: str, path: pathlib.Path, split=None):
    g = df.groupby("method")[metric].mean().reindex(METHODS)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    g.plot.bar(ax=ax, color=["#2a7", "#2a7", "#5ad", "#bbb", "#e83", "#e83", "#99d"])
    ax.set_ylabel(metric); ax.set_title(title); ax.set_ylim(0, 1)
    for i, v in enumerate(g):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_sim_heatmap(Q, S, ret, gt, path: pathlib.Path, title=""):
    sim = es.l2n(Q["pooled"]) @ es.l2n(S["pooled"]).T
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(sim, aspect="auto", origin="lower", cmap="viridis")
    n = np.arange(len(ret))
    ax.plot(ret, n, ".", ms=1.5, color="red", label="retrieved")
    ax.plot(gt, n, ".", ms=1.5, color="white", label="DTW GT")
    ax.set_xlabel("support tub"); ax.set_ylabel("query tub"); ax.legend()
    ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def dump_failures(dfl: pd.DataFrame, cache: dict, idx: pd.DataFrame, outdir: pathlib.Path, k: int = 3):
    """Montage worst retrievals: query frame | retrieved | DTW-GT frame."""
    import data_lib as dl
    import cv2
    outdir.mkdir(parents=True, exist_ok=True)
    sub = dfl[dfl.method == "jepa_pooled"].nsmallest(k * 4, "acc_tub5")
    made = 0
    seen = set()
    for _, row in sub.iterrows():
        a, b = row.pair.split("->")
        if (a, b) in seen:
            continue
        seen.add((a, b))
        Q, S = cache[a], cache[b]
        nq, ns = Q["pooled"].shape[0], S["pooled"].shape[0]
        path = es.dtw_path(es.eef_tub(Q["eef"], nq), es.eef_tub(S["eef"], ns))
        gt = np.array([int(np.median(path[path[:, 0] == i, 1])) if (path[:, 0] == i).any() else -1 for i in range(nq)])
        ret = es.retrieve(Q["pooled"], S["pooled"])
        err = np.abs(ret - gt); err[gt < 0] = 0
        worst = np.argsort(-err)[:3]
        ra = idx.set_index("name").loc[a]
        rb = idx.set_index("name").loc[b]
        fa = dl.load_frames(dl.Episode(name=a, group="libero", task=ra.task,
                                       source=ra.source, demo=ra.demo))
        fb = dl.load_frames(dl.Episode(name=b, group="libero", task=rb.task,
                                       source=rb.source, demo=rb.demo))
        tiles = []
        for t in worst:
            trio = np.concatenate([cv2.resize(fa[2 * t], (128, 128)),
                                   cv2.resize(fb[2 * ret[t]], (128, 128)),
                                   cv2.resize(fb[2 * gt[t]], (128, 128))], axis=1)
            tiles.append(trio)
        img = np.concatenate(tiles, axis=0)
        cv2.putText(img, "query | retrieved | GT", (5, 14), 0, 0.45, (255, 255, 255), 1)
        fn = outdir / f"fail_{made}_{a.split('/')[-2][:24]}_{a.split('/')[-1]}_to_{b.split('/')[-1]}.png"
        cv2.imwrite(str(fn), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        made += 1
        if made >= k:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-per-task", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    idx = es.load_index()

    (OUT / "procedural" / "figs").mkdir(parents=True, exist_ok=True)
    (OUT / "libero" / "figs").mkdir(parents=True, exist_ok=True)

    print("[1/2] procedural phase retrieval")
    dfp, cachep = run_procedural(idx, rng)
    dfp.to_csv(OUT / "procedural" / "by_pair.csv", index=False)
    summ = dfp.groupby(["method"])[["phase_acc", "acc_nphase10", "nphase_err_mean"]].mean()
    summ.to_csv(OUT / "procedural" / "metrics.csv")
    fig_bars(dfp, "phase_acc", "procedural: retrieved-phase accuracy", OUT / "procedural" / "figs" / "phase_acc.png")
    # conditioned on pair kind
    dfp["pair_kind"] = np.where(dfp.same_proc, np.where(dfp.same_layout, "same_proc_same_layout", "same_proc_diff_layout"),
                                np.where(dfp.same_layout, "diff_proc_same_layout", "diff_proc_diff_layout"))
    piv = dfp.groupby(["method", "pair_kind"]).phase_acc.mean().unstack()
    piv.to_csv(OUT / "procedural" / "metrics_by_pair_kind.csv")
    piv.reindex(METHODS).plot.bar(figsize=(8, 4), ylabel="phase acc")
    plt.tight_layout(); plt.savefig(OUT / "procedural" / "figs" / "phase_acc_by_kind.png", dpi=130); plt.close()

    print("[2/2] libero DTW alignment")
    dfl, cachel = run_libero(idx, rng, args.pairs_per_task)
    dfl.to_csv(OUT / "libero" / "by_pair.csv", index=False)
    dfl.groupby("method")[["acc_tub2", "acc_tub5", "acc_nphase10", "nphase_err_mean", "concordance"]].mean().to_csv(OUT / "libero" / "metrics.csv")
    fig_bars(dfl, "acc_tub5", "libero: alignment acc @±5 tubelets (DTW GT)", OUT / "libero" / "figs" / "acc_tub5.png")
    fig_bars(dfl, "nphase_err_mean", "libero: normalized phase error (lower=better)", OUT / "libero" / "figs" / "nphase_err.png")

    # one illustrative heatmap + failure cases
    t = dfl.task.iloc[0]
    a, b = list(idx[idx.task == t].name[:2])
    Q, S = cachel[a], cachel[b]
    ret = method_retrieve("jepa_pooled", Q, S, rng)
    path = es.dtw_path(es.eef_tub(Q["eef"], Q["pooled"].shape[0]), es.eef_tub(S["eef"], S["pooled"].shape[0]))
    gt = np.array([int(np.median(path[path[:, 0] == i, 1])) if (path[:, 0] == i).any() else -1 for i in range(len(ret))])
    fig_sim_heatmap(Q, S, ret, gt, OUT / "libero" / "figs" / "sim_heatmap_example.png", title=a.split("/")[-2][:40])

    dump_failures(dfl, cachel, idx, OUT / "libero" / "failures")

    (OUT / "summary.json").write_text(json.dumps({
        "procedural": dfp.groupby("method")[["phase_acc", "acc_nphase10"]].mean().round(4).to_dict("index"),
        "libero": dfl.groupby("method")[["acc_tub5", "nphase_err_mean", "concordance"]].mean().round(4).to_dict("index"),
        "n_pairs_procedural": int(len(dfp.pair.unique())),
        "n_pairs_libero": int(len(dfl.pair.unique())),
    }, indent=2))
    print("[done] ->", OUT)


if __name__ == "__main__":
    main()
