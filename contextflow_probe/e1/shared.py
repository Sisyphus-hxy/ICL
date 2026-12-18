"""Fit one model per benchmark and method, then evaluate frozen checkpoints on held-out episodes."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import re
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch

from e1_common import (
    cases,
    distinct_native_layouts,
    leaf,
    pose_metrics,
    resample_trajectory,
    save_csv,
    shared_geometry,
)
from run_native import HERE, BPP, CF_PY, BPP_PY
from summarize import read_csv, summarize
from train import fit, normalization_stats, normalized, world_pred

METHODS = ("raw", "e1", "ae")
BASE = {"cf": HERE / "outputs/cf", "bpp": BPP / "experiments/e1/outputs"}
DEST = {"cf": HERE / "outputs/shared/cf", "bpp": BPP / "experiments/e1/outputs/shared/bpp"}


def official_split(bench):
    if bench == "cf":
        maps = json.loads(
            (
                HERE.parents[1] / "ContextFlow/logs/eval_results/gt_replay/init_to_episode.json"
            ).read_text()
        )
        testing = [
            BASE[bench] / suite / desc.replace(" ", "_")
            for suite, group in maps.items()
            for desc in group
        ]
        training = sorted(p.parent for p in (HERE / "outputs/cf_train").glob("*/*/manifest.json"))
        if len(testing) != 8 or len(training) != 32:
            raise ValueError("Expected all 32 training and 8 test ContextFlow tasks")

        def instruction(root):
            return root.name.replace("_", " ")
    else:
        sys.path.insert(0, str(BPP / "experiments/e1"))
        import prepare_training
        from prepare_training import tasks

        training = [
            prepare_training.DATA / r["suite"] / r["task"] for r in prepare_training.inventory()
        ]
        testing = [
            BASE[bench] / suite / name
            for suite in tasks.BENCHMARKS
            for name in tasks.task_names(suite)
        ]

        def instruction(root):
            text = tasks.bddl_path(root.parent.name, root.name).read_text()
            return " ".join(re.search(r"\(:language\s+([^)]*)\)", text).group(1).split())

    labels = {root: instruction(root) for root in training + testing}
    if {labels[t] for t in training} & {labels[t] for t in testing}:
        raise ValueError("The same language instruction occurs in both task splits")
    return training, testing, labels


def relative_link(target, link):
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() and link.resolve() == target.resolve():
        return
    link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=target.is_dir())


def test_split(source):
    """Keep the original evaluation cases and record the roles in the frozen-checkpoint run."""
    return dict(
        train=[],
        train_pairs=[],
        donors=source["donors"],
        test_pairs=source["test_pairs"],
        heldout_cells=source["heldout_cells"],
        heldout_layouts=source["heldout_layouts"],
        split_seed=source["seed"],
        resample_steps=source["resample_steps"],
    )


def assemble(train_roots, test_roots):
    """Build pairs only after applying the benchmark-wide held-out episode/geometry veto."""
    roots = sorted(set(train_roots) | set(test_roots))
    items, held, test_hashes = [], defaultdict(list), set()
    tasks = {}
    if set(train_roots) & set(test_roots):
        raise ValueError("Training and testing tasks overlap")
    for root in roots:
        key = root.parent.name + "/" + root.name
        m = json.loads((root / "manifest.json").read_text())
        old = (
            json.loads((root / "splits.json").read_text())
            if (root / "splits.json").exists()
            else {}
        )
        test = {n for _, d, q in cases(old) for n in (d, q)} if root in test_roots else set()
        duplicates = {}
        if root not in train_roots:
            train = set()
        else:
            unique, duplicates = distinct_native_layouts(root, m)
            train = {r["name"] for r in unique["episodes"]}
        if train & test:
            raise ValueError("Training and evaluation episode overlap in " + key)
        tasks[key] = dict(
            source=root, old=old, train=[], excluded=dict(duplicates), test=sorted(test), indices={}
        )
        for row in m["episodes"]:
            n = row["name"]
            if n not in train | test:
                continue
            with np.load(root / (n + ".npz")) as r:
                if not bool(r["success"]):
                    raise ValueError("Unsuccessful training/eval recording: " + n)
                order = np.argsort(r["body_names"])
                names = tuple(r["body_names"][order].tolist())
                poses = r["init_obj_poses"][order]
                finger = r["gripper"]
                traj, ff = resample_trajectory(r["eef_poses"], r["grip_cmd"], finger)
                action_id = hashlib.sha256(r["actions"].astype("<f8").tobytes()).digest()
            if n in test:
                held[names].append((poses, key + "/" + n))
                test_hashes.add(action_id)
            items.append((key, n, names, poses, np.c_[traj[:, :8], ff, traj[:, 8]], action_id))
    lookup = {
        names: cKDTree(np.stack([pose[:, :3].ravel() for pose, _ in group]))
        for names, group in held.items()
    }
    slots = 16
    X, G = [], []
    for key, n, names, poses, trajectory, action_id in items:
        task = tasks[key]
        if n not in task["test"]:
            match = "duplicate test action" if action_id in test_hashes else None
            if names in lookup:
                for j in lookup[names].query_ball_point(poses[:, :3].ravel(), r=1e-4, p=np.inf):
                    other, ref = held[names][j]
                    if (np.linalg.norm(poses[:, :3] - other[:, :3], axis=1) <= 1e-4).all() and (
                        np.abs((poses[:, 3:] * other[:, 3:]).sum(axis=1)) >= np.cos(0.001 / 2)
                    ).all():
                        match = ref
                        break
            if match is not None:
                task["excluded"][n] = match
                continue
            task["train"].append(n)
        task["indices"][n] = len(X)
        X.append(trajectory)
        G.append(shared_geometry(names, poses, slots))
    groups = []
    tr = []
    for key, t in tasks.items():
        ids = t["indices"]
        train = t["train"]
        if t["source"] in train_roots:
            if len(train) < 2:
                raise ValueError("Fewer than two independent training layouts: " + key)
            # Native datasets contain one recorded procedure per task.
            groups.append([(ids[d], ids[q]) for d in train for q in train if d != q])
            tr.extend(ids[n] for n in train)
    world = np.stack(X)
    geom = np.stack(G).astype("float32")
    stats = normalization_stats(world, geom, tr)
    stats["mask_absent"] = True
    k = slots
    geom_tr = geom[tr]
    present = np.any(geom_tr[:, 3 * k :].reshape(-1, k, 4) != 0, axis=-1)
    p = geom_tr[:, : 3 * k].reshape(-1, k, 3)
    stats["geometry_mean"] = (p.sum(0) / present.sum(0).clip(1)[:, None]).ravel().tolist()
    x, g = normalized(world, geom, stats)
    return (
        tasks,
        world,
        x,
        g,
        slots,
        stats,
        tr,
        np.concatenate(groups),
        [len(group) for group in groups],
    )


def train_method(method, output, x, g, pairs, sizes, steps, seed, slots, stats):
    torch.set_num_threads(1)
    model, history = fit(
        method, torch.from_numpy(x), torch.from_numpy(g), pairs, steps, seed, sizes
    )
    weight_dir = output / "weights" / method
    weight_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = dict(
        method=method,
        model=model.state_dict(),
        k_obj=slots,
        steps=x.shape[1],
        stats=stats,
        geometry_order="body_name",
    )
    tmp = weight_dir / "model.tmp"
    torch.save(checkpoint, tmp)
    tmp.replace(weight_dir / "model.pt")
    save_csv(weight_dir / "losses.csv", history)
    return {k: sum(p.numel() for p in v.parameters()) for k, v in model.named_children()}


def train(bench, output, train_roots, test_roots, seed, steps, labels):
    from model import E1Model

    tasks, world, x, g, slots, stats, tr, pairs, sizes = assemble(train_roots, test_roots)
    local_index = np.full(len(world), -1)
    local_index[tr] = np.arange(len(tr))
    train_pairs = local_index[pairs]
    if train_pairs.min() < 0:
        raise ValueError("A held-out record occurs in a training pair")
    x_train, g_train = x[tr].numpy(), g[tr].numpy()
    steps = steps or max(800, 2 * len(tr))
    output.mkdir(parents=True, exist_ok=True)
    partition = {
        key: dict(
            source=str(t["source"].relative_to(HERE.parents[1])),
            role="test" if t["test"] else "train",
            instruction=labels[t["source"]],
            train=t["train"],
            test=t["test"],
            excluded=t["excluded"],
        )
        for key, t in tasks.items()
    }
    config = dict(
        benchmark=bench,
        seed=seed,
        updates=steps,
        batch_size=16,
        training_tasks=len(sizes),
        pairs=len(pairs),
        training_episodes=len(tr),
        geometry_order="body_name",
        tasks=partition,
        training_sha256=hashlib.sha256(
            x_train.tobytes() + g_train.tobytes() + train_pairs.tobytes()
        ).hexdigest(),
    )
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Training configuration changed. Use a fresh output directory.")
    path.write_text(json.dumps(config, indent=2))
    save_csv(
        output / "task_split.csv",
        [
            dict(
                benchmark=bench,
                suite=k.split("/")[0],
                task=k.split("/")[1],
                instruction=t["instruction"],
                split=t["role"],
                train_episodes=len(t["train"]),
                test_donors=len(tasks[k]["old"]["donors"]) if t["test"] else 0,
                test_queries=len({q for _, q in tasks[k]["old"]["test_pairs"]}) if t["test"] else 0,
                cross_pairs=len(tasks[k]["old"]["test_pairs"]) if t["test"] else 0,
                excluded_from_training=len(t["excluded"]),
            )
            for k, t in partition.items()
        ],
    )
    print(
        bench,
        "train tasks/episodes/pairs",
        len(sizes),
        len(tr),
        len(pairs),
        "updates",
        steps,
        flush=True,
    )
    if not (output / "capacity.json").exists():
        with ProcessPoolExecutor(3) as pool:
            jobs = {
                m: pool.submit(
                    train_method,
                    m,
                    output,
                    x_train,
                    g_train,
                    train_pairs,
                    sizes,
                    steps,
                    seed,
                    slots,
                    stats,
                )
                for m in METHODS
            }
            capacities = {m: job.result() for m, job in jobs.items()}
        if capacities["raw"]["transfer"] != capacities["e1"]["transfer"]:
            raise ValueError("Capacity mismatch")
        (output / "capacity.json").write_text(json.dumps(capacities, indent=2))

    models = {}
    for m in METHODS:
        state = torch.load(
            output / "weights" / m / "model.pt", map_location="cpu", weights_only=True
        )
        models[m] = E1Model(m, slots, world.shape[1]).eval()
        models[m].load_state_dict(state["model"])
    train_positions = world[tr, :, :3].copy()
    for key, t in tasks.items():
        if not t["test"]:
            continue
        root = t["source"]
        dest = output / "tasks" / key
        dest.mkdir(parents=True, exist_ok=True)
        relative_link(root / "manifest.json", dest / "manifest.json")
        for d in root.glob("layout_*"):
            relative_link(d, dest / d.name)
        split = test_split(t["old"])
        (dest / "splits.json").write_text(json.dumps(split, indent=2))
        metrics = []
        nearest = {
            q: np.linalg.norm(train_positions - world[t["indices"][q], :, :3], axis=-1)
            .mean(axis=1)
            .min()
            for q in t["test"]
        }
        with torch.inference_mode():
            for kind, donor, query in cases(split):
                d, q = t["indices"][donor], t["indices"][query]
                directory = leaf(dest, kind, donor, query)
                directory.mkdir(parents=True, exist_ok=True)
                for m, model in models.items():
                    pred = world_pred(
                        model(x[d : d + 1], g[d : d + 1], None if d == q else g[q : q + 1])[0],
                        stats,
                    )
                    np.savez_compressed(
                        directory / (m + ".npz"), eef_poses=pred[:, :7], grip_cmd=pred[:, 7]
                    )
                    metrics.append(
                        dict(
                            kind=kind,
                            donor=donor,
                            query=query,
                            method=m,
                            nearest_train_pos_m=float(nearest[query]),
                            **pose_metrics(pred, world[q]),
                        )
                    )
        save_csv(dest / "offline_summary.csv", metrics)
    print("Prepared frozen predictions for", len(test_roots), "tasks", flush=True)


def evaluate_task(dest, source, py, env, workers=1):
    if not (dest / "learned_results.csv").exists():
        with (dest / "evaluate.log").open("w") as log:
            subprocess.run(
                [py, HERE / "evaluate.py", dest, "--learned-only", "--workers", str(workers)],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    baseline = [r for r in read_csv(source / "rollout_results.csv") if r["method"] == "e0"]
    for r in baseline:
        trace = r["name"] + "_trajectory.csv"
        relative_link(source / trace, dest / trace)
    save_csv(dest / "rollout_results.csv", baseline + read_csv(dest / "learned_results.csv"))
    print("evaluated", dest.name, flush=True)


def verify_checkpoints(output, test_dirs):
    from predict import predict

    checks = {}
    for method in METHODS:
        checkpoint = output / "weights" / method / "model.pt"
        count = 0
        for root in test_dirs:
            split = json.loads((root / "splits.json").read_text())
            for kind, d, q in cases(split):
                path = leaf(root, kind, d, q) / (method + ".npz")
                with (
                    np.load(root / (d + ".npz")) as donor,
                    np.load(root / (q + ".npz")) as query,
                    np.load(path) as stored,
                ):
                    geometry = {k: query[k] for k in ("body_names", "init_obj_poses")}
                    plan = predict(checkpoint, donor, geometry, reconstruction=d == q)
                    np.testing.assert_allclose(plan[:, :7], stored["eef_poses"], rtol=0, atol=1e-6)
                    np.testing.assert_array_equal(plan[:, 7], stored["grip_cmd"])
                count += 1
        checks[method] = dict(
            plans_verified=count,
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        )
    (output / "checkpoint_validation.json").write_text(json.dumps(checks, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "evaluate", "report"])
    p.add_argument("benchmark", choices=["cf", "bpp"])
    p.add_argument("--output", type=Path)
    p.add_argument("--steps", type=int)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--jobs", type=int, default=12)
    a = p.parse_args()
    if a.jobs < 1 or (a.steps is not None and a.steps < 1):
        p.error("jobs and updates must be positive")
    torch.set_num_threads(1)
    out = a.output or DEST[a.benchmark] / "official"
    if a.stage == "train":
        training, testing, labels = official_split(a.benchmark)
        train(a.benchmark, out, training, testing, a.seed, a.steps, labels)
        return
    config = json.loads((out / "manifest.json").read_text())
    tasks = [
        (out / "tasks" / k, HERE.parents[1] / t["source"])
        for k, t in config["tasks"].items()
        if t["test"]
    ]
    if a.stage == "evaluate":
        env = dict(
            os.environ,
            PYNPUT_BACKEND="dummy",
            MUJOCO_GL="egl",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        py = CF_PY if a.benchmark == "cf" else BPP_PY
        with ThreadPoolExecutor(a.jobs) as pool:
            jobs = [pool.submit(evaluate_task, d, s, py, env) for d, s in tasks]
            for j in jobs:
                j.result()
    else:
        verify_checkpoints(out, [d for d, _ in tasks])
        save_csv(out / "metrics_summary.csv", [r for d, _ in tasks for r in summarize(d)])


if __name__ == "__main__":
    main()
