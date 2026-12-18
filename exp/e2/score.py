"""Join sealed simulator outputs to E1 query ground truth in a separate, offline pass."""

import csv
from collections import defaultdict
import sys

import numpy as np
from .common import E1, B1, OUT, ROOT, read, table, write

sys.path.insert(0, str(E1))
sys.path.insert(0, str(E1.parent / "e0"))
from e1_common import pose_metrics, resample_trajectory
from ocbt_core import detect_windows

EVAL = OUT / "evaluation"
METRICS = (
    "plan_pos_m",
    "plan_rot_rad",
    "plan_grip_acc",
    "executed_pos_m",
    "executed_rot_rad",
    "executed_grip_acc",
    "track_pos_m",
    "grip_window_count_match",
)
METHODS = ("e0", "shared_raw", "rgb_ae", "rgb_transfer", "rgb_swap")


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def group(job):
    if job["benchmark"] == "cf":
        return "CF"
    if job["benchmark"] == "external":
        return "Procedure"
    return "BPP Chain" if job["suite"] == "liberogen_goal_chain" else "BPP Spatial"


def gt_plan(poses, grip, n=192):
    return resample_trajectory(poses, grip, n=n)[0][:, :8]


def reference_clearance(src, stack, query, legacy):
    layout = query.split("/")[0]
    refs = {}
    for proc in ("narrow", "wide"):
        if stack == "clearance":
            with np.load(src / layout / (proc + ".npz")) as f:
                refs[proc] = float(f["gt_clearance"])
        else:
            refs[proc] = legacy["obstacle/" + layout + "/" + proc]
    return refs


def score_job(path, model_id, legacy):
    job = read(path)
    assert model_id == job["run_id"] and set(job["methods"]) == set(METHODS[1:])
    src, baseline = ROOT / job["source"], ROOT / job["baseline"]
    archived = {
        (r["kind"], r["donor"], r["query"]): r
        for r in csv_rows(baseline / "rollout_results.csv")
        if r["method"] == "e0" and r["donor"] != r["query"]
    }
    assert len(archived) == len(job["cases"])
    rows = []
    for case in job["cases"]:
        kind, donor, query = (case[k] for k in ("kind", "donor", "query"))
        e0 = archived[kind, donor, query]
        assert int(e0["budget"]) == case["budget"]
        key = dict(
            group=group(job),
            benchmark=job["benchmark"],
            suite=job["suite"],
            task=job["task"],
            kind=kind,
            donor=donor,
            query=query,
            budget=case["budget"],
        )
        rows.append(
            dict(
                **key,
                method="e0",
                success=int(e0["success"]),
                steps=int(e0["steps"]),
                **{k: float(e0[k]) for k in METRICS},
                clearance_m=e0["clearance_m"],
                gt_clearance_m=e0["gt_clearance_m"],
                procedure_fidelity=e0["procedure_fidelity"],
                plan_change_vs_ae_mm=None,
                first_close_error_mm=None,
                swapped_donor=None,
            )
        )
        with np.load(src / (query + ".npz")) as f:
            truth = gt_plan(f["eef_poses"], f["grip_cmd"])
            windows = len(detect_windows(f["grip_cmd"]))
        dest = path.parent / case["leaf"]
        with np.load(dest / "rgb_ae_rollout.npz") as f:
            identity = f["world"][:, :3]
        for method in job["methods"]:
            with np.load(dest / (method + "_rollout.npz")) as f:
                assert str(f["run_id"]) == model_id
                idx, poses, actions = f["indices"], f["poses"], f["actions"]
                world, grip = f["world"], f["grip"]
                assert actions.shape == (len(idx), 7) and len(idx) <= case["budget"]
                assert np.isfinite(actions).all() and np.abs(actions).max() <= 1.000001
                assert np.all(np.diff(idx) >= 0) and idx[-1] < case["cadence"]
                plan = np.c_[world, grip]
                pm = pose_metrics(plan, truth)
                em = pose_metrics(gt_plan(poses, actions[:, 6]), truth)
                ref = gt_plan(world, grip, case["cadence"])[idx]
                tracking = np.linalg.norm(ref[:, :3] - poses[:, :3], axis=1).mean()
                success = int(f["success_steps"].any())
                value = intended = fidelity = None
                if job["benchmark"] == "external":
                    refs = reference_clearance(src, job["stack"], query, legacy)
                    target = query.split("/")[1]
                    with np.load(src / (donor + ".npz")) as d:
                        mask = d["transport"].astype(bool)
                    assert len(mask) == case["cadence"] and mask.any()
                    sampled = f["clearance"][mask[idx]]
                    intended = refs[target]
                    if len(sampled):
                        value = float(sampled.min())
                    fidelity = int(
                        bool(
                            success
                            and value is not None
                            and value > 0
                            and min(refs, key=lambda p: abs(refs[p] - value)) == target
                            and idx[-1] >= np.flatnonzero(mask)[-1]
                        )
                    )
                planned_windows = detect_windows(grip)
                query_windows = detect_windows(truth[:, 7])
                first_close_error = None
                if planned_windows and query_windows:
                    displacement = (
                        world[planned_windows[0][0], :3]
                        - truth[query_windows[0][0], :3]
                    )
                    first_close_error = float(np.linalg.norm(displacement) * 1000)
                row = dict(
                    **key,
                    method=method,
                    success=success,
                    steps=len(idx),
                    plan_pos_m=pm["pos_m"],
                    plan_rot_rad=pm["rot_rad"],
                    plan_grip_acc=pm["grip_acc"],
                    executed_pos_m=em["pos_m"],
                    executed_rot_rad=em["rot_rad"],
                    executed_grip_acc=em["grip_acc"],
                    track_pos_m=float(tracking),
                    grip_window_count_match=int(
                        windows == len(detect_windows(actions[:, 6]))
                    ),
                    clearance_m=value,
                    gt_clearance_m=intended,
                    procedure_fidelity=fidelity,
                    first_close_error_mm=first_close_error,
                    plan_change_vs_ae_mm=float(
                        np.linalg.norm(world[:, :3] - identity, axis=1).mean() * 1000
                    ),
                    swapped_donor=case["swapped_donor"]
                    if method == "rgb_swap"
                    else None,
                )
                rows.append(row)
    return rows


def summarize(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    result = []
    for value, subset in groups.items():
        passed = sum(r["success"] for r in subset)
        fidelity = [
            int(r["procedure_fidelity"])
            for r in subset
            if r["procedure_fidelity"] not in ("", None)
        ]
        result.append(
            dict(
                **dict(zip(keys, value)),
                pairs=len(subset),
                successes=passed,
                success_rate=passed / len(subset),
                procedure_passes=sum(fidelity) if fidelity else None,
                procedure_cases=len(fidelity),
                **{k: np.mean([r[k] for r in subset]) for k in METRICS},
            )
        )
    return result


def main():
    plans = read(EVAL / "plans.json")
    legacy = {
        r["name"]: float(r["object_min_clearance_m"])
        for r in csv_rows(B1.parent / "procedural_demos/outputs/demo_stats.csv")
        if r["task"] == "obstacle"
    }
    rows = []
    for k, count in plans["tasks"]:
        subset = score_job(EVAL / k / "job.json", plans["run_id"], legacy)
        assert len(subset) == len(METHODS) * count
        rows += subset
    groups = summarize(rows, ("group", "method"))
    task = summarize(rows, ("group", "suite", "task", "method"))
    expected = {"CF": 48, "BPP Spatial": 60, "BPP Chain": 60, "Procedure": 6}
    assert all(r["pairs"] == expected[r["group"]] for r in groups) and len(
        groups
    ) == len(expected) * len(METHODS)
    assert sum(expected.values()) == plans["official_pairs"] + 6
    table(EVAL / "pair_results.csv", rows)
    table(EVAL / "task_results.csv", task)
    table(EVAL / "group_results.csv", groups)
    table(
        EVAL / "procedure_results.csv", [r for r in rows if r["group"] == "Procedure"]
    )
    table(EVAL / "split_results.csv", summarize(rows, ("group", "kind", "method")))
    paired = []
    for name in expected:
        subset = defaultdict(dict)
        for r in rows:
            if r["group"] == name:
                subset[r["task"], r["kind"], r["donor"], r["query"]][r["method"]] = r
        for baseline in ("rgb_ae", "rgb_swap"):
            diffs = [
                a["rgb_transfer"]["success"] - a[baseline]["success"]
                for a in subset.values()
            ]
            paired.append(
                dict(
                    group=name,
                    compared_to=baseline,
                    pairs=len(diffs),
                    wins=diffs.count(1),
                    losses=diffs.count(-1),
                    ties=diffs.count(0),
                )
            )
    diagnostics = []
    for name in expected:
        for result in (0, 1):
            subset = [
                r
                for r in rows
                if r["group"] == name
                and r["method"] == "rgb_transfer"
                and r["success"] == result
            ]
            if not subset:
                continue
            close = [
                r["first_close_error_mm"]
                for r in subset
                if r["first_close_error_mm"] is not None
            ]
            diagnostics.append(
                dict(
                    group=name,
                    success=result,
                    pairs=len(subset),
                    budget_exhausted=sum(r["steps"] == r["budget"] for r in subset),
                    plan_pos_mm=float(
                        np.mean([r["plan_pos_m"] for r in subset]) * 1000
                    ),
                    tracking_mm=float(
                        np.mean([r["track_pos_m"] for r in subset]) * 1000
                    ),
                    residual_shift_mm=float(
                        np.mean([r["plan_change_vs_ae_mm"] for r in subset])
                    ),
                    first_close_pairs=len(close),
                    first_close_error_mm=float(np.mean(close)) if close else None,
                )
            )
    table(EVAL / "failure_diagnostics.csv", diagnostics)
    table(EVAL / "paired_changes.csv", paired)
    from .figures import plot_failures

    plot_failures(rows)
    write(
        EVAL / "verified.json",
        dict(
            run_id=plans["run_id"],
            groups=expected,
            methods=METHODS,
            scored_rows=len(rows),
            simulated_rollouts=len(rows) * 4 // 5,
            archived_e0_rows=len(rows) // 5,
            all_budgets_match=True,
            all_action_paths_finite=True,
        ),
    )
    print("Scored", len(rows), "paired method results")


if __name__ == "__main__":
    main()
