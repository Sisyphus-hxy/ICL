"""Action-decoding probe: G(o_t, z_D) -> action chunk.

Frozen encoder. A lightweight Perceiver decoder (identical architecture and
training budget across conditions) predicts a 50x7 action chunk from the
normalized proprio state + a demo latent z_D.

Conditions (demo z_D source; queries identical across conditions):
    self                  z_D of the query episode itself (oracle upper bound)
    same_task_diff_layout same task, different seed  (ContextFlow's regime)
    diff_task_same_layout different task, same seed (shared static layout)
    diff_task_diff_layout different task, different seed
    no_demo               zero latent (state-only baseline)

Eval ablations on each trained decoder: shuffled z tokens (structure test) and
wrong-demo inputs (robustness). All conditions evaluated on the SAME test
queries => paired comparisons.

Splits are by layout seed (global: seed%10 in {7,8,9} -> test), so train/test
layouts and episodes are disjoint everywhere.

Outputs under <out>/decode/<condition>/: metrics.json, losses.csv, ckpt.pt
and <out>/decode/summary.csv, comparison.png.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ICL_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import libero_gen  # noqa: E402
import lerobot_src  # noqa: E402

NORM_STATS = (
    ICL_ROOT / "ContextFlow/checkpoints/ContextFlow/ContextFlow_run1/19999"
    / "assets/physical-intelligence/libero/norm_stats.json"
)

CONDITIONS = [
    "self",
    "default_ep",
    "canon2_ep",
    "other_ep",
    "same_task_diff_layout",
    "diff_task_same_layout",
    "diff_task_diff_layout",
    "no_demo",
]
HORIZON = 50
ACTION_DIM = 7

_norm_raw = None


def _act_stats():
    global _norm_raw
    if _norm_raw is None:
        raw = json.loads(NORM_STATS.read_text())["norm_stats"]["actions"]
        _norm_raw = (
            np.asarray(raw["mean"], np.float32)[:ACTION_DIM],
            np.asarray(raw["std"], np.float32)[:ACTION_DIM],
        )
    return _norm_raw


ACT_MEAN, ACT_STD = _act_stats()


def _seed32(*parts) -> int:
    h = hashlib.sha256("::".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16)


def load_norm():
    raw = json.loads(NORM_STATS.read_text())["norm_stats"]
    return {
        "state_mean": np.asarray(raw["state"]["mean"], np.float32),
        "state_std": np.asarray(raw["state"]["std"], np.float32),
        "act_mean": np.asarray(raw["actions"]["mean"], np.float32),
        "act_std": np.asarray(raw["actions"]["std"], np.float32),
    }


def pad_to(a, dim):
    return np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, dim - a.shape[-1])])


def build_query_table(df: pd.DataFrame, family_dir: pathlib.Path, queries_per_ep: int = 8,
                      src: str = "hdf5") -> tuple[pd.DataFrame, dict]:
    """One row per (episode, query t); full 50-step chunks only."""
    norm = load_norm()
    eps_store: dict[str, dict] = {}
    rows = []
    h5_by_task = {t: family_dir / f"{t}_demo.hdf5" for t in df.task.unique()}
    for _, r in df.iterrows():
        if src == "lerobot":
            ep = lerobot_src.load_episode(r.hdf5, load_images=False)
            T = ep["n_frames"]
            raw_states, raw_actions = ep["states_full"], ep["actions_full"]
        else:
            h5 = h5_by_task[r.task]
            ep = libero_gen.load_episode(h5, r.demo_name, load_images=False)
            T = ep.n_frames
            raw_states, raw_actions = ep.states, ep.actions
        if T < HORIZON + 1:
            continue
        ts = np.unique(np.linspace(0, T - HORIZON, num=queries_per_ep, dtype=int))
        st32 = pad_to(raw_states, 32)
        st32 = (st32 - norm["state_mean"]) / (norm["state_std"] + 1e-6)
        act = (raw_actions - norm["act_mean"][:ACTION_DIM]) / (norm["act_std"][:ACTION_DIM] + 1e-6)
        eps_store[r.ep_key] = {"state32": st32.astype(np.float32), "act": act.astype(np.float32)}
        for t in ts:
            rows.append({"ep_key": r.ep_key, "task": r.task, "seed": r.seed, "split": r.split, "t": int(t)})
    return pd.DataFrame(rows), eps_store


def _seednorm(s) -> str | None:
    if s is None or s is pd.NA or (isinstance(s, float) and math.isnan(s)) or s == "":
        return None
    return str(s)


def assign_demos(qdf: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Deterministically assign a demo ep_key per query row per condition."""
    df = df.copy()
    qdf = qdf.copy()
    df["seed_n"] = df.seed.map(_seednorm)
    qdf["seed_n"] = qdf.seed.map(_seednorm)
    pools = {}
    for split in ("train", "test"):
        sdf = df[df.split == split]
        by_task = {t: g[["ep_key", "seed_n", "ep_index"]].to_dict("records") for t, g in sdf.groupby("task")}
        pools[split] = {"by_task": by_task, "all": sdf[["ep_key", "task", "seed_n", "ep_index"]].to_dict("records")}

    # canonical "default" demo = the task's ep_index==0 episode (deployment-like:
    # a single fixed demo shared by all queries; lives in the train split).
    first_ep, second_ep = {}, {}
    for t, g in df.groupby("task"):
        gg = g.sort_values("ep_index")
        if len(gg):
            first_ep[t] = {"ep_key": gg.iloc[0].ep_key, "seed_n": _seednorm(gg.iloc[0].seed)}
        if len(gg) > 1:
            second_ep[t] = {"ep_key": gg.iloc[1].ep_key, "seed_n": _seednorm(gg.iloc[1].seed)}

    def pick(q, cond):
        rng = np.random.default_rng(_seed32(cond, q.ep_key, q.t))
        P = pools[q.split]
        if cond == "self":
            return q.ep_key
        if cond == "same_task_diff_layout" or cond == "other_ep":
            first_key = first_ep.get(q.task, {}).get("ep_key")
            cand = [
                e["ep_key"]
                for e in P["by_task"][q.task]
                if e["ep_key"] != q.ep_key and e["seed_n"] != q.seed_n
                and (cond == "same_task_diff_layout" or e["ep_key"] != first_key)
            ]
            if not cand:
                cand = [
                    e["ep_key"]
                    for e in P["by_task"][q.task]
                    if e["ep_key"] != q.ep_key and (cond == "same_task_diff_layout" or e["ep_key"] != first_key)
                ]
            if not cand:
                cand = [e["ep_key"] for e in P["by_task"][q.task] if e["ep_key"] != q.ep_key]
            return cand[rng.integers(len(cand))]
        if cond in ("default_ep", "canon2_ep"):
            ep0 = (first_ep if cond == "default_ep" else second_ep).get(q.task)
            same_seed = (
                ep0 is not None and ep0["seed_n"] is not None
                and q.seed_n is not None and ep0["seed_n"] == q.seed_n
            )
            if ep0 is not None and ep0["ep_key"] != q.ep_key and not same_seed:
                return ep0["ep_key"]
            # query is the canonical ep or shares its layout seed -> fall back
            cand = [
                e["ep_key"]
                for e in P["by_task"][q.task]
                if e["ep_key"] != q.ep_key and e["seed_n"] != q.seed_n
            ]
            if not cand:
                cand = [e["ep_key"] for e in P["by_task"][q.task] if e["ep_key"] != q.ep_key]
            return cand[rng.integers(len(cand))]
        others = [e for e in P["all"] if e["task"] != q.task]
        if cond == "diff_task_same_layout" and q.seed_n is not None:
            cand = [e["ep_key"] for e in others if e["seed_n"] == q.seed_n]
            if not cand:
                cand = [e["ep_key"] for e in others]
        elif cond == "diff_task_same_layout":
            cand = [e["ep_key"] for e in others]
        else:  # diff_task_diff_layout
            cand = [e["ep_key"] for e in others if e["seed_n"] != q.seed_n]
            if not cand:
                cand = [e["ep_key"] for e in others]
        if not cand:
            cand = [e["ep_key"] for e in P["all"] if e["ep_key"] != q.ep_key]
        return cand[rng.integers(len(cand))]

    out = qdf.copy()
    for cond in CONDITIONS:
        out[f"demo_{cond}"] = "" if cond == "no_demo" else [pick(q, cond) for q in qdf.itertuples()]
    return out


class PerceiverDecoder(nn.Module):
    def __init__(self, z_dim=2048, n_tokens=128, d=256, nq=16, heads=8, layers=2, out_dim=HORIZON * ACTION_DIM):
        super().__init__()
        self.n_tokens = n_tokens
        self.z_norm = nn.LayerNorm(z_dim)
        self.z_proj = nn.Linear(z_dim, d)
        self.state_proj = nn.Linear(32, d)
        self.queries = nn.Parameter(torch.randn(nq, d) * 0.02)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "xattn": nn.MultiheadAttention(d, heads, batch_first=True),
                        "ln1": nn.LayerNorm(d),
                        "ffn": nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)),
                        "ln2": nn.LayerNorm(d),
                    }
                )
                for _ in range(layers)
            ]
        )
        self.head = nn.Sequential(nn.Linear((nq + 1) * d, 1024), nn.GELU(), nn.Linear(1024, out_dim))

    def forward(self, z, state):
        """z: (B,128,z_dim) float32; state: (B,32). Returns (B,HORIZON,7)."""
        kv = self.z_proj(self.z_norm(z))
        b = z.shape[0]
        q = torch.cat([self.state_proj(state).unsqueeze(1), self.queries.unsqueeze(0).expand(b, -1, -1)], 1)
        for blk in self.blocks:
            h = blk.ln1(q)
            q = q + blk.xattn(h, kv, kv, need_weights=False)[0]
            q = q + blk.ffn(blk.ln2(q))
        return self.head(q.flatten(1)).view(b, HORIZON, ACTION_DIM)


class QueryDataset(torch.utils.data.Dataset):
    def __init__(self, qdf, eps_store, latents, lat_index, cond, shuffle_tokens=False, wrong_demo=False):
        self.q = qdf.reset_index(drop=True)
        self.eps_store = eps_store
        self.z = latents
        self.lat_index = lat_index
        self.cond = cond
        self.shuffle_tokens = shuffle_tokens
        self.wrong_demo = wrong_demo
        self.col = f"demo_{cond}"

    def __len__(self):
        return len(self.q)

    def __getitem__(self, i):
        r = self.q.iloc[i]
        st = self.eps_store[r.ep_key]["state32"][r.t]
        act = self.eps_store[r.ep_key]["act"][r.t : r.t + HORIZON]
        if self.cond == "no_demo":
            z = np.zeros((128, 2048), np.float32)
        else:
            demo_key = r[self.col]
            if self.wrong_demo:
                # feed the same query's assigned wrong-task demo
                demo_key = r["demo_diff_task_diff_layout"] or r["demo_diff_task_same_layout"]
            z = self.z[self.lat_index[demo_key]].astype(np.float32)
            if self.shuffle_tokens:
                z = z[np.random.default_rng(_seed32("shuf", r.ep_key)).permutation(128)]
        return (
            torch.from_numpy(st),
            torch.from_numpy(z),
            torch.from_numpy(act),
        )


def run_condition(cond, qdf, eps_store, latents, lat_index, device, out_dir, steps=8000, bs=128, lr=3e-4):
    out_dir.mkdir(parents=True, exist_ok=True)
    train_q = qdf[qdf.split == "train"].reset_index(drop=True)
    test_q = qdf[qdf.split == "test"].reset_index(drop=True)
    ds = QueryDataset(train_q, eps_store, latents, lat_index, cond)
    g = torch.Generator().manual_seed(_seed32("loader", cond))
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True, generator=g,
                                     num_workers=4, drop_last=True, persistent_workers=True)
    model = PerceiverDecoder().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))
    )
    it = iter(dl)
    losses = []
    model.train()
    for step in range(steps):
        try:
            st, z, act = next(it)
        except StopIteration:
            it = iter(dl)
            st, z, act = next(it)
        st, z, act = st.to(device, non_blocking=True), z.to(device, non_blocking=True), act.to(device, non_blocking=True)
        pred = model(z, st)
        loss = ((pred - act) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == steps - 1:
            losses.append({"step": step, "loss": float(loss.item())})
            if step % 500 == 0:
                print(f"  [{cond}] step {step} loss {loss.item():.5f}", flush=True)
    torch.save(model.state_dict(), out_dir / "ckpt.pt")
    pd.DataFrame(losses).to_csv(out_dir / "losses.csv", index=False)

    # ---- eval on the fixed test query set under several input ablations ----
    results = {}
    model.eval()
    eval_conds = CONDITIONS + ["__shuffled__", "__wrong__"]
    if len(test_q) == 0:
        print(f"  [{cond}] WARNING: empty test split, skipping eval", flush=True)
        eval_conds = []
    for eval_cond in eval_conds:
        if eval_cond == "__shuffled__":
            eds = QueryDataset(test_q, eps_store, latents, lat_index, cond, shuffle_tokens=True)
        elif eval_cond == "__wrong__":
            if cond in ("no_demo", "diff_task_diff_layout", "diff_task_same_layout"):
                continue
            eds = QueryDataset(test_q, eps_store, latents, lat_index, cond, wrong_demo=True)
        else:
            eds = QueryDataset(test_q, eps_store, latents, lat_index, eval_cond)
        edl = torch.utils.data.DataLoader(eds, batch_size=256, num_workers=4)
        mses, maes_raw = [], []
        act_mean = torch.tensor(ACT_MEAN, device=device)
        act_std = torch.tensor(ACT_STD, device=device)
        with torch.no_grad():
            for st, z, act in edl:
                st, z, act = st.to(device), z.to(device), act.to(device)
                pred = model(z, st)
                mses.append(((pred - act) ** 2).mean((1, 2)).cpu().numpy())
                pred_raw = pred * act_std + act_mean
                act_raw = act * act_std + act_mean
                maes_raw.append((pred_raw - act_raw).abs().mean((1, 2)).cpu().numpy())
        results[eval_cond] = np.concatenate(mses)
        results[eval_cond + "::mae_raw"] = np.concatenate(maes_raw)
    np.savez(out_dir / "eval.npz", **results, ep_key=test_q.ep_key.to_numpy(), task=test_q.task.to_numpy())
    m = {"condition": cond, "steps": steps, "batch_size": bs, "lr": lr,
         "n_params": sum(p.numel() for p in model.parameters()),
         "eval_mse": {k: float(v.mean()) for k, v in results.items()}}
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    return results, test_q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", choices=["hdf5", "lerobot"], default="hdf5")
    ap.add_argument("--latents", default="contextflow_probe/outputs/demo_repr/latents")
    ap.add_argument("--family-dir", default=str(libero_gen.DEFAULT_FAMILY_DIR))
    ap.add_argument("--out", default="contextflow_probe/outputs/demo_repr/decode")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--queries-per-ep", type=int, default=8)
    ap.add_argument("--conditions", nargs="*", default=CONDITIONS)
    args = ap.parse_args()

    lat_root = pathlib.Path(args.latents)
    if not lat_root.is_absolute():
        lat_root = ICL_ROOT / lat_root
    out_root = pathlib.Path(args.out)
    if not out_root.is_absolute():
        out_root = ICL_ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(lat_root / "index.csv", dtype={"seed": "string"})
    latents = np.load(lat_root / "latents.npy", mmap_mode="r")
    order = json.loads((lat_root / "order.json").read_text())
    lat_index = {k: i for i, k in enumerate(order)}
    assert order == df.ep_key.tolist()

    print("[decode] building query table ...", flush=True)
    qdf, eps_store = build_query_table(df, pathlib.Path(args.family_dir), args.queries_per_ep, src=args.src)
    qdf = assign_demos(qdf, df)
    qdf.to_csv(out_root / "queries.csv", index=False)
    print(f"[decode] {len(qdf)} queries ({(qdf.split=='train').sum()} train / {(qdf.split=='test').sum()} test)", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_results, test_q = {}, None
    for cond in args.conditions:
        print(f"[decode] === condition {cond} ===", flush=True)
        res, test_q = run_condition(
            cond, qdf, eps_store, latents, lat_index, device,
            out_root / cond, steps=args.steps, bs=args.batch_size, lr=args.lr,
        )
        all_results[cond] = res

    # Fold in results from earlier runs (partial --conditions runs must not
    # clobber the summary): any condition dir with eval.npz is included.
    for d in sorted(out_root.iterdir()):
        if d.is_dir() and d.name in CONDITIONS and d.name not in all_results:
            npz = d / "eval.npz"
            if npz.exists():
                all_results[d.name] = dict(np.load(npz, allow_pickle=True))

    # ---- aggregate ----
    rows = []
    for cond, res in all_results.items():
        for eval_cond in CONDITIONS + ["__shuffled__", "__wrong__"]:
            if eval_cond not in res:
                continue
            mses = res[eval_cond]
            maes = res[eval_cond + "::mae_raw"]
            rows.append(
                {"decoder": cond, "eval_input": eval_cond,
                 "mse_mean": float(mses.mean()), "mse_ci95": float(1.96 * mses.std() / math.sqrt(len(mses))),
                 "mae_raw_mean": float(maes.mean()), "mae_raw_ci95": float(1.96 * maes.std() / math.sqrt(len(maes))),
                 "n": len(mses)}
            )
    summ = pd.DataFrame(rows)
    summ.to_csv(out_root / "summary.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    main_eval = summ[summ.decoder == summ.eval_input] if len(summ) else summ
    order = [c for c in CONDITIONS if c in set(main_eval.decoder)] if len(main_eval) else []
    if order:
        vals = [main_eval[main_eval.decoder == c].mse_mean.iloc[0] for c in order]
        cis = [main_eval[main_eval.decoder == c].mse_ci95.iloc[0] for c in order]
        ax.bar(order, vals, yerr=cis, capsize=4)
        ax.set_ylabel("test MSE (normalized action chunk 50x7)")
        ax.set_title("Action-decoding probe: demo condition vs prediction error")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_root / "comparison.png", dpi=150)
    print(summ.to_string(index=False), flush=True)
    print(f"[decode] wrote -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
