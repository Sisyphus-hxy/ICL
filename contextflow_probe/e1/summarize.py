"""Check matched attempts, then aggregate metrics with E0's per-attempt denominator."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from e1_common import cases, leaf, resample_trajectory, save_csv


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(root):
    splits = json.loads((root / "splits.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    rows = read_csv(root / "rollout_results.csv")
    methods = ["e0", "raw", "e1", "ae"]
    expected = {(*case, m) for case in cases(splits) for m in methods}
    actual = {(r["kind"], r["donor"], r["query"], r["method"]) for r in rows}
    if expected != actual or len(actual) != len(rows):
        raise ValueError("Missing or duplicated attempt in " + str(root))
    for episode in manifest["episodes"]:
        if not (root / (episode["name"] + ".npz")).is_file():
            raise FileNotFoundError(episode["name"])
    for row in rows:
        traj = read_csv(root / (row["name"] + "_trajectory.csv"))
        if len(traj) != int(row["steps"]) or max(int(t["success"]) for t in traj) != int(
            row["success"]
        ):
            raise ValueError("Rollout log disagrees with summary for " + row["name"])
    offline = read_csv(root / "offline_summary.csv")
    learned = {(r["kind"], r["donor"], r["query"], r["method"]): r for r in offline}
    for r in rows:
        if r["method"] == "e0":
            continue
        key = r["kind"], r["donor"], r["query"], r["method"]
        if not np.isclose(float(learned[key]["pos_m"]), float(r["plan_pos_m"]), atol=1e-7):
            raise ValueError("Offline and rollout predictions disagree for " + r["name"])
        direct = leaf(root, "same_track", r["donor"], r["donor"]) / (r["method"] + ".npz")
        with np.load(direct) as pred, np.load(root / (r["query"] + ".npz")) as query:
            target, _ = resample_trajectory(query["eef_poses"], query["grip_cmd"])
            base_error = np.linalg.norm(pred["eef_poses"][:, :3] - target[:, :3], axis=1).mean()
        r["gain_m"] = float(base_error) - float(r["plan_pos_m"])
    output = []
    for kind in sorted({r["kind"] for r in rows}):
        for method in methods:
            group = [r for r in rows if r["kind"] == kind and r["method"] == method]
            on_same = {
                r["donor"]: int(r["success"])
                for r in rows
                if r["method"] == method and r["kind"] == "same_track"
            }
            conditioned = [r for r in group if on_same[r["donor"]]]
            gt_copy = [r for r in offline if r["method"] == "e1" and r["kind"] == kind]
            keys = [
                "plan_pos_m",
                "plan_rot_rad",
                "plan_grip_acc",
                "executed_pos_m",
                "executed_rot_rad",
                "executed_grip_acc",
                "track_pos_m",
                "track_rot_rad",
            ]
            fidelity = [int(r["procedure_fidelity"]) for r in group if r["procedure_fidelity"] != ""]
            output.append(
                dict(
                    suite=manifest["suite"],
                    task=root.name,
                    kind=kind,
                    method=method,
                    attempts=len(group),
                    successes=sum(int(r["success"]) for r in group),
                    fidelity_pass=sum(fidelity) if fidelity else None,
                    fidelity_n=len(fidelity),
                    **{k: mean(float(r[k]) for r in group) for k in keys},
                    residual_gain_m=mean(r["gain_m"] for r in group) if method != "e0" else None,
                    nearest_training_pos_m=mean(float(r["nearest_train_pos_m"]) for r in gt_copy),
                    trackable_attempts=len(conditioned),
                    trackable_successes=sum(int(r["success"]) for r in conditioned),
                )
            )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task_dirs", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    save_csv(args.out, [r for task in args.task_dirs for r in summarize(task)])
