"""Training primitives and the historical task-specific pilot. Use shared.py for benchmark runs."""

import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
import torch

from e1_common import (
    N_STEPS,
    cases,
    distinct_native_layouts,
    geom_vector,
    leaf,
    pose_metrics,
    resample_trajectory,
    save_csv,
)
from model import E1Model, traj_loss


def make_split(manifest, seed):
    """Select episodes before constructing pairs. Test donors are also unseen."""
    rows = manifest["episodes"]
    names = [r["name"] for r in rows]
    if len(set(names)) != len(rows) or len({r["episode"] for r in rows}) != len(rows):
        raise ValueError("Duplicate episode in manifest")
    layouts = sorted({r["layout"] for r in rows})
    stack = manifest["stack"]
    if stack == "clearance":
        if len(layouts) != 5:
            raise ValueError("The clearance combination test requires all five validated layouts")
        # Two complementary cells on seen layouts, plus a completely unseen layout.
        train_layouts, donor_layouts, test_layouts = layouts[:3], layouts[3:4], layouts[4:]
        combo = {layouts[1] + "/wide", layouts[2] + "/narrow"}
    else:
        layouts = list(np.random.RandomState(seed).permutation(layouts))
        nd, nq = (1, 1) if stack == "obstacle" else (2, 3)
        train_layouts, donor_layouts, test_layouts = (
            layouts[: -nd - nq],
            layouts[-nd - nq : -nq],
            layouts[-nq:],
        )
        combo = set()
    train = [r for r in rows if r["layout"] in train_layouts and r["name"] not in combo]
    donors = [r for r in rows if r["layout"] in donor_layouts]
    queries = [r for r in rows if r["layout"] in test_layouts or r["name"] in combo]

    def pairs(ds, qs):
        return [
            (d["name"], q["name"])
            for d in ds
            for q in qs
            if d["layout"] != q["layout"] and d["procedure"] == q["procedure"]
        ]

    tr, te = pairs(train, train), pairs(donors, queries)
    if not tr or not te or set(q for _, q in te) != {r["name"] for r in queries}:
        raise ValueError("Insufficient independent same-procedure cross-layout pairs")
    train_episodes = {r["name"] for r in train}
    if train_episodes.intersection(n for pair in te for n in pair):
        raise ValueError("Episode leakage")
    return dict(
        train=[r["name"] for r in train],
        train_pairs=tr,
        donors=[r["name"] for r in donors],
        heldout_layouts=test_layouts,
        heldout_cells=sorted(combo),
        test_pairs=te,
    )


def load_arrays(root, manifest):
    inputs, geometries, ids = [], [], []
    signature = None
    layout_poses = {}
    seen_actions = set()
    for r in manifest["episodes"]:
        with np.load(root / (r["name"] + ".npz")) as rec:
            if not bool(rec["success"]):
                raise ValueError(r["name"])
            fingerprint = hashlib.sha256(rec["actions"].astype("<f8").tobytes()).digest()
            if fingerprint in seen_actions:
                raise ValueError("Duplicate complete action recording: " + r["name"])
            seen_actions.add(fingerprint)
            names = tuple(rec["body_names"])
            if signature is not None and names != signature:
                raise ValueError("Inconsistent oracle body order")
            signature = names
            x, fingers = resample_trajectory(rec["eef_poses"], rec["grip_cmd"], rec["gripper"])
            inputs.append(np.c_[x[:, :8], fingers, x[:, 8]])
            geom = geom_vector(rec["init_obj_poses"])
            if r["layout"] in layout_poses and not np.allclose(
                geom, layout_poses[r["layout"]], atol=1e-5
            ):
                raise ValueError("Inconsistent geometry for " + r["layout"])
            layout_poses[r["layout"]] = geom
            geometries.append(geom)
            ids.append(r["name"])
    if len({tuple(v.round(5)) for v in layout_poses.values()}) != len(layout_poses):
        raise ValueError("Identical geometry labelled as multiple layouts")
    x, g = np.stack(inputs), np.stack(geometries).astype("float32")
    if not np.isfinite(x).all() or not np.isfinite(g).all():
        raise ValueError("Invalid pose data")
    return ids, x, g


def normalization_stats(world, geom, train):
    pos = world[train, :, :3]
    k = geom.shape[1] // 7
    return dict(
        mean=pos.mean(axis=(0, 1)).tolist(),
        scale=pos.std(axis=(0, 1)).clip(0.01).tolist(),
        geometry_mean=geom[train, : 3 * k].mean(axis=0).tolist(),
    )


def normalized(world, geom, stats):
    x = np.array(world, dtype=np.float32, copy=True)
    g = np.array(geom, dtype=np.float32, copy=True)
    # Float32 here keeps training and checkpoint inference numerically identical.
    x[:, :, :3] = (x[:, :, :3] - np.float32(stats["mean"])) / np.float32(stats["scale"])
    x[:, :, 8:10] /= 0.04
    k = g.shape[-1] // 7
    g[:, : 3 * k] = (g[:, : 3 * k] - np.float32(stats["geometry_mean"])) / 0.05
    if stats.get("mask_absent"):
        present = (g[:, 3 * k :].reshape(-1, k, 4) != 0).any(axis=-1)
        g[:, : 3 * k] *= np.repeat(present, 3, axis=1)
    return torch.from_numpy(x), torch.from_numpy(g)


def fit(method, x, g, pairs, steps, seed, group_sizes=None):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = E1Model(method, g.shape[1] // 7, x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    history = []
    train_ids = np.unique(pairs)
    if group_sizes is not None:
        group_sizes = np.asarray(group_sizes)
        starts = np.cumsum(group_sizes) - group_sizes
    for step in range(steps):
        if group_sizes is None:
            sample = rng.randint(len(pairs), size=16)
        else:
            groups = rng.randint(len(group_sizes), size=16)
            sample = starts[groups] + (rng.random_sample(16) * group_sizes[groups]).astype(int)
        d, q = pairs[sample].T
        if method == "ae" and group_sizes is None:
            d = rng.choice(train_ids, size=16)
        z = model.encode(x[d])
        recon = traj_loss(model.decode(z), x[d]) if method != "raw" else x.new_zeros(())
        transfer = identity = x.new_zeros(())
        if method != "ae":
            pred = model.decode(model.transfer(z, g[d], g[q]))
            transfer = traj_loss(pred, x[q])
            identity = (model.transfer(z, g[d], g[d]) - z).square().mean()
        loss = recon + transfer + identity
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0 or step + 1 == steps:
            history.append(
                dict(
                    step=step + 1,
                    recon=float(recon.detach()),
                    transfer=float(transfer.detach()),
                    identity=float(identity.detach()),
                )
            )
    return model.eval(), history


def world_pred(out, stats):
    a = out.detach().numpy().copy()
    a[:, :3] = a[:, :3] * stats["scale"] + stats["mean"]
    norm = np.linalg.norm(a[:, 3:7], axis=-1, keepdims=True)
    if not np.all(norm > 1e-8) or not np.isfinite(a).all():
        raise ValueError("Invalid decoded pose")
    a[:, 3:7] /= norm
    a[:, 7] = np.where(a[:, 7] > 0, 1, -1)
    return a


def train(root, steps, seed):
    if steps < 1:
        raise ValueError("Training requires at least one update")
    manifest = json.loads((root / "manifest.json").read_text())
    repeated = {}
    if manifest["stack"] in {"native", "cf"}:
        manifest, repeated = distinct_native_layouts(root, manifest)
    split = make_split(manifest, seed)
    split["duplicate_layout_episodes"] = repeated
    ids, world, geom = load_arrays(root, manifest)
    tr = [ids.index(n) for n in split["train"]]
    pairs = np.array([[ids.index(d), ids.index(q)] for d, q in split["train_pairs"]])
    if set(pairs.flatten()) != set(tr):
        raise ValueError("Each training procedure needs at least two different layouts")
    stats = normalization_stats(world, geom, tr)
    x, g = normalized(world, geom, stats)
    split.update(seed=seed, steps=steps, resample_steps=N_STEPS)
    (root / "splits.json").write_text(json.dumps(split, indent=2))
    metrics, capacities = [], {}
    for method in ["raw", "e1", "ae"]:
        model, history = fit(method, x, g, pairs, steps, seed)
        weights = root / "weights" / method
        weights.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                model=model.state_dict(),
                method=method,
                k_obj=g.shape[1] // 7,
                steps=N_STEPS,
                stats=stats,
            ),
            weights / "model.pt",
        )
        save_csv(weights / "losses.csv", history)
        capacities[method] = {
            k: sum(p.numel() for p in v.parameters()) for k, v in model.named_children()
        }
        with torch.no_grad():
            for kind, donor, query in cases(split):
                d, q = ids.index(donor), ids.index(query)
                query_geometry = g[q : q + 1] if kind != "same_track" else None
                out = model(x[d : d + 1], g[d : d + 1], query_geometry)
                pred = world_pred(out[0], stats)
                path = leaf(root, kind, donor, query)
                path.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    path / (method + ".npz"), eef_poses=pred[:, :7], grip_cmd=pred[:, 7]
                )
                nearest = min(
                    np.linalg.norm(world[t, :, :3] - world[q, :, :3], axis=-1).mean() for t in tr
                )
                metrics.append(
                    dict(
                        kind=kind,
                        donor=donor,
                        query=query,
                        method=method,
                        nearest_train_pos_m=float(nearest),
                        **pose_metrics(pred, world[q]),
                    )
                )
    (root / "capacity.json").write_text(json.dumps(capacities, indent=2))
    save_csv(root / "offline_summary.csv", metrics)
    print(root, "train episodes", len(tr), "cross-test pairs", len(split["test_pairs"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task_dirs", type=Path, nargs="+")
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    torch.set_num_threads(1)
    for task in args.task_dirs:
        train(task, args.steps, args.seed)
