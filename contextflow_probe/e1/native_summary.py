"""Validate the full native inventory and write task-level E1 and E0 tables."""

import csv
import json
import os
import re
import sys

from e1_common import cases, distinct_native_layouts, save_csv
from run_native import BPP, HERE, native_tasks
from summarize import read_csv, summarize


def task_results(root):
    config = json.loads((root / "manifest.json").read_text())
    split = json.loads((root / "splits.json").read_text())
    donors = set(split["donors"])
    queries = {q for _, q in split["test_pairs"]}
    cross_pairs = {(d, q) for d in donors for q in queries}
    test = donors | queries
    retained = test | set(split["train"])
    recorded = {r["name"] for r in config["episodes"]}
    omitted = split.get("duplicate_layout_episodes", {})
    _, from_geometry = distinct_native_layouts(root, config)
    if (
        len(donors) != 2
        or len(queries) != 3
        or donors & queries
        or len(split["test_pairs"]) != 6
        or {tuple(pair) for pair in split["test_pairs"]} != cross_pairs
        or set(split["train"]) & test
        or retained & set(omitted)
        or retained | set(omitted) != recorded
        or omitted != from_geometry
    ):
        raise ValueError("Episode partition disagrees with manifest: " + str(root))
    expected = {("same_replay" if d == q else "cross_raw", d, q) for _, d, q in cases(split)}
    replay = read_csv(root / "e0_replay_results.csv")
    keys = {(r["arm"], r["donor"], r["query"]) for r in replay}
    if keys != expected or len(keys) != len(replay):
        raise ValueError("Incomplete E0 replay controls: " + str(root))
    for row in replay:
        with (root / (row["name"] + "_trajectory.csv")).open() as f:
            trace = list(csv.DictReader(f))
        if len(trace) != int(row["steps"]) or max(int(t["success"]) for t in trace) != int(
            row["success"]
        ):
            raise ValueError("Replay summary disagrees with trajectory: " + row["name"])

    if config["stack"] == "cf":
        instruction = root.name.replace("_", " ")
    else:
        sys.path.insert(0, str(BPP / "experiments/oracle_gt"))
        import tasks

        bddl = tasks.bddl_path(config["suite"], root.name).read_text()
        instruction = " ".join(re.search(r"\(:language\s+([^)]*)\)", bddl).group(1).split())
    counts = dict(
        instruction=instruction,
        successful_episodes=len(recorded),
        unique_layouts=len(retained),
        train_layouts=len(split["train"]),
        duplicate_layouts=len(omitted),
    )
    primary = [dict(**counts, **r) for r in summarize(root)]
    tracked = [r for r in read_csv(root / "rollout_results.csv") if r["method"] == "e0"]
    e0 = []
    for arm in ("same_replay", "same_track", "cross_raw", "cross_transfer"):
        rows = [r for r in replay + tracked if r["arm"] == arm]
        e0.append(
            dict(
                suite=config["suite"],
                task=root.name,
                instruction=instruction,
                arm=arm,
                attempts=len(rows),
                successes=sum(int(r["success"]) for r in rows),
                executed_pos_m=sum(float(r["executed_pos_m"]) for r in rows) / len(rows),
            )
        )
    return primary, e0


if __name__ == "__main__":
    primary, e0 = [], []
    for stack in ["cf", "bpp", "bpp-seen"]:
        for root, _, _ in native_tasks(
            stack, dict(os.environ, PYNPUT_BACKEND="dummy", MUJOCO_GL="egl")
        ):
            metrics, controls = task_results(root)
            primary.extend(dict(stack=stack, **r) for r in metrics)
            e0.extend(dict(stack=stack, **r) for r in controls)
    save_csv(HERE / "native_metrics_summary.csv", primary)
    save_csv(HERE.parent / "e0/native_e0_summary.csv", e0)
    print("Matched tasks:", len(e0) // 4, "Primary rollouts:", sum(r["attempts"] for r in primary))
