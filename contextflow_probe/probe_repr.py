"""Representation probe for ContextFlow demo latents (z_D).

Inputs: latents/index.csv + latents/latents.npy produced by encode_latents.py.

Analyses (all on held-out layout seeds unless stated):
  1. Pairwise cosine similarity grouped by relation:
       same_task_diff_layout | diff_task_same_layout | diff_task_diff_layout
     reported for pooled z_D and per token-group (img_base/wrist/state/action).
  2. Leave-one-out retrieval: does the top-k nearest z_D share the task?
     (chance = #eps_of_task / (N-1) ~ 10%)
  3. Linear probe (ridge classifier): z_D -> task, trained on train-split
     layouts, evaluated on test-split layouts = cross-layout generalization.
     Secondary: z_D -> pick-source "process" group on the 4 tasks that share a
     pick region with another task.
  4. Layout sensitivity: within each task, Spearman corr between pairwise
     z_D distance and pairwise static-object-pose distance.

Outputs under <out>/repr/: *.csv, *.png, repr_summary.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ICL_ROOT = pathlib.Path(__file__).resolve().parents[1]

GROUPS = {"img_base": (0, 32), "img_wrist": (32, 64), "state": (64, 96), "action": (96, 128)}

# Tasks sharing a pick region => shared "pick process" (different place target).
PICK_PROCESS = {
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_in_the_black_bowl_on_the_wooden_cabinet": "cookie_box",
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_wooden_cabinet": "cookie_box",
    "pick_up_the_black_bowl_on_the_plate_and_place_it_in_the_black_bowl_on_the_table_center": "plate",
    "pick_up_the_black_bowl_on_the_plate_and_place_it_on_the_table_center": "plate",
}


def load_latents(lat_root: pathlib.Path):
    df = pd.read_csv(lat_root / "index.csv", dtype={"seed": "string"})
    z = np.load(lat_root / "latents.npy").astype(np.float32)  # (N,128,2048)
    assert len(df) == len(z)
    order = json.loads((lat_root / "order.json").read_text())
    assert order == df["ep_key"].tolist()
    return df, z


def pooled(z: np.ndarray, sl: tuple[int, int] | None = None) -> np.ndarray:
    t = z[:, sl[0] : sl[1]] if sl else z
    v = t.mean(axis=1)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)


def relation(df_i: pd.Series, df_j: pd.Series) -> str:
    same_task = df_i.task == df_j.task
    si, sj = df_i.seed, df_j.seed
    same_layout = pd.notna(si) and si == sj
    if same_task:
        return "same_task_diff_layout"  # unique seeds per task => layout always differs
    return "diff_task_same_layout" if same_layout else "diff_task_diff_layout"


def cosine_by_relation(df, z, out_dir):
    idx = np.arange(len(df))
    iu = np.triu_indices(len(df), k=1)
    rel = np.empty((len(df), len(df)), dtype=object)
    tasks = df.task.to_numpy()
    seeds = df.seed.to_numpy()
    same_task = tasks[:, None] == tasks[None]
    seeded = np.array([pd.notna(s) and s != "" for s in seeds])
    sobj = np.where(seeded, seeds, None)
    same_seed = (sobj[:, None] == sobj[None]) & seeded[:, None] & seeded[None]
    rel[same_task] = "same_task_diff_layout"
    rel[~same_task & same_seed] = "diff_task_same_layout"
    rel[~same_task & ~same_seed] = "diff_task_diff_layout"

    rows = []
    for name, sl in [("all", None), *GROUPS.items()]:
        P = pooled(z, sl)
        sim = P @ P.T
        for r in ("same_task_diff_layout", "diff_task_same_layout", "diff_task_diff_layout"):
            mask = rel[iu[0], iu[1]] == r
            vals = sim[iu][mask]
            rows.append(
                {
                    "group": name,
                    "relation": r,
                    "n_pairs": int(mask.sum()),
                    "cos_mean": float(vals.mean()),
                    "cos_std": float(vals.std()),
                    "cos_p25": float(np.percentile(vals, 25)),
                    "cos_p75": float(np.percentile(vals, 75)),
                }
            )
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "cosine_by_relation.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.25
    rels = ["same_task_diff_layout", "diff_task_same_layout", "diff_task_diff_layout"]
    for k, r in enumerate(rels):
        sub = res[res.relation == r].set_index("group").loc[["all", *GROUPS]]
        ax.bar(np.arange(len(sub)) + k * width, sub.cos_mean, width, label=r)
        ax.errorbar(
            np.arange(len(sub)) + k * width, sub.cos_mean, yerr=sub.cos_std, fmt="none", ecolor="k", elinewidth=0.5
        )
    ax.set_xticks(np.arange(1 + len(GROUPS)) + width, ["all", *GROUPS])
    ax.set_ylabel("cosine similarity")
    ax.set_title("z_D pairwise cosine by pair relation")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "cosine_by_relation.png", dpi=150)
    plt.close(fig)
    return res


def retrieval(df, z, out_dir):
    P = pooled(z)
    sim = P @ P.T
    np.fill_diagonal(sim, -np.inf)
    tasks = df.task.to_numpy()
    top1 = sim.argmax(1)
    top5 = np.argsort(-sim, axis=1)[:, :5]
    acc1 = float((tasks[top1] == tasks).mean())
    acc5 = float((tasks[top5] == tasks[:, None]).any(1).mean())
    chance = float(np.mean([(tasks == t).sum() - 1 for t in tasks]) / (len(tasks) - 1))
    per_group = []
    for name, sl in GROUPS.items():
        Pg = pooled(z, sl)
        sg = Pg @ Pg.T
        np.fill_diagonal(sg, -np.inf)
        per_group.append(
            {
                "group": name,
                "top1": float((tasks[sg.argmax(1)] == tasks).mean()),
                "top5": float((tasks[np.argsort(-sg, axis=1)[:, :5]] == tasks[:, None]).any(1).mean()),
            }
        )
    per_group = pd.DataFrame(per_group)
    per_group.to_csv(out_dir / "retrieval_by_group.csv", index=False)
    out = {"all_pooled": {"top1": acc1, "top5": acc5, "chance_top1": chance}}
    return out, per_group


def ridge_fit(X, Y_onehot, lam=1e-3):
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-8)
    A = Xs.T @ Xs + lam * np.eye(Xs.shape[1])
    W = np.linalg.solve(A, Xs.T @ Y_onehot)
    return W, X.mean(0), X.std(0) + 1e-8


def ridge_acc(W, mu, sd, X, Y):
    pred = ((X - mu) / sd @ W).argmax(1)
    truth = Y.argmax(1) if Y.ndim == 2 else Y
    return float((pred == truth).mean())


def linear_probe(df, z, out_dir):
    P = pooled(z)
    tasks = np.sort(df.task.unique())
    t2i = {t: i for i, t in enumerate(tasks)}
    Y = np.eye(len(tasks))[df.task.map(t2i).to_numpy()]
    tr = (df.split == "train").to_numpy()
    te = (df.split == "test").to_numpy()
    W, mu, sd = ridge_fit(P[tr], Y[tr], lam=1.0)
    acc_tr = ridge_acc(W, mu, sd, P[tr], Y[tr])
    acc_te = ridge_acc(W, mu, sd, P[te], Y[te])
    rows = [
        {"probe": "task", "group": "all", "train_acc": acc_tr, "test_acc_crosslayout": acc_te,
         "chance": 1.0 / len(tasks), "n_train": int(tr.sum()), "n_test": int(te.sum())}
    ]
    # per token-group task probe
    for name, sl in GROUPS.items():
        Pg = pooled(z, sl)
        Wg, mug, sdg = ridge_fit(Pg[tr], Y[tr], lam=1.0)
        rows.append(
            {
                "probe": "task",
                "group": name,
                "train_acc": ridge_acc(Wg, mug, sdg, Pg[tr], Y[tr]),
                "test_acc_crosslayout": ridge_acc(Wg, mug, sdg, Pg[te], Y[te]),
                "chance": 1.0 / len(tasks),
                "n_train": int(tr.sum()),
                "n_test": int(te.sum()),
            }
        )
    # pick-source process probe (2-class on the 4 grouped tasks)
    mask = df.task.isin(PICK_PROCESS).to_numpy()
    procs = sorted(set(PICK_PROCESS.values()))
    p2i = {p: i for i, p in enumerate(procs)}
    pidx = df.task.map(PICK_PROCESS).map(lambda p: p2i.get(p, 0)).to_numpy()
    Yp = np.eye(len(procs))[pidx]
    for name, sl in [("all", None), *GROUPS.items()]:
        Pg = pooled(z, sl)
        m_tr = mask & tr
        m_te = mask & te
        if m_tr.sum() == 0 or m_te.sum() == 0:
            continue
        Wp, mup, sdp = ridge_fit(Pg[m_tr], Yp[m_tr], lam=1.0)
        rows.append(
            {
                "probe": "pick_process",
                "group": name,
                "train_acc": ridge_acc(Wp, mup, sdp, Pg[m_tr], Yp[m_tr]),
                "test_acc_crosslayout": ridge_acc(Wp, mup, sdp, Pg[m_te], Yp[m_te]),
                "chance": 1.0 / len(procs),
                "n_train": int(m_tr.sum()),
                "n_test": int(m_te.sum()),
            }
        )
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "linear_probe.csv", index=False)
    return res


def layout_sensitivity(df, z, out_dir):
    """Within-task Spearman corr(z_D dist, static-layout dist) per token group."""
    from scipy.stats import spearmanr

    rows = []
    layout = np.stack(df.layout.map(json.loads).to_numpy())
    for task, sub in df.groupby("task"):
        if len(sub) < 8:
            continue
        ii = sub.index.to_numpy()
        lay = layout[ii]
        dl = np.linalg.norm(lay[:, None] - lay[None], axis=-1)
        iu = np.triu_indices(len(ii), k=1)
        for name, sl in [("all", None), *GROUPS.items()]:
            P = pooled(z[ii], sl)
            dz = 1 - (P @ P.T)
            r = spearmanr(dz[iu], dl[iu]).statistic
            rows.append({"task": task[:60], "group": name, "spearman_r": float(r), "n_pairs": int(len(iu[0]))})
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "layout_sensitivity.csv", index=False)
    return res


def task_similarity_heatmap(df, z, out_dir):
    P = pooled(z)
    sim = P @ P.T
    tasks = np.sort(df.task.unique())
    M = np.zeros((len(tasks), len(tasks)))
    for i, a in enumerate(tasks):
        for j, b in enumerate(tasks):
            ia, ib = (df.task == a).to_numpy(), (df.task == b).to_numpy()
            if i == j:
                iu = np.triu_indices(ia.sum(), 1)
                M[i, j] = sim[np.ix_(ia, ia)][iu].mean()
            else:
                M[i, j] = sim[np.ix_(ia, ib)].mean()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(M, cmap="viridis")
    labels = [t.replace("pick_up_the_black_bowl_", "").replace("_demo", "")[:38] for t in tasks]
    ax.set_xticks(range(len(tasks)), labels, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(tasks)), labels, fontsize=7)
    fig.colorbar(im, label="mean cosine")
    ax.set_title("Task x task mean z_D cosine similarity")
    fig.tight_layout()
    fig.savefig(out_dir / "task_sim_heatmap.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents", default="contextflow_probe/outputs/demo_repr/latents")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    lat_root = pathlib.Path(args.latents)
    if not lat_root.is_absolute():
        lat_root = ICL_ROOT / lat_root
    out_dir = pathlib.Path(args.out) if args.out else lat_root.parent / "repr"
    out_dir.mkdir(parents=True, exist_ok=True)

    df, z = load_latents(lat_root)
    print(f"[probe] {len(df)} latents, {df.task.nunique()} tasks", flush=True)

    rel = cosine_by_relation(df, z, out_dir)
    print(rel[rel.group == "all"].to_string(index=False), flush=True)
    retr, retr_g = retrieval(df, z, out_dir)
    print("[probe] retrieval:", retr, flush=True)
    print(retr_g.to_string(index=False), flush=True)
    probe = linear_probe(df, z, out_dir)
    print(probe.to_string(index=False), flush=True)
    sens = layout_sensitivity(df, z, out_dir)
    print(sens[sens.group == "all"].to_string(index=False), flush=True)
    task_similarity_heatmap(df, z, out_dir)

    summary = {
        "n_episodes": int(len(df)),
        "n_tasks": int(df.task.nunique()),
        "retrieval": retr,
        "probe_task_test_acc": float(probe[(probe.probe == "task") & (probe.group == "all")].test_acc_crosslayout.iloc[0]),
    }
    (out_dir / "repr_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[probe] wrote -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
