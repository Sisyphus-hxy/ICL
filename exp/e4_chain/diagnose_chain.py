"""Paired execution controls and contact-point errors on verified same-query experts."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import h5py
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from contextflow_probe.e0.ocbt_core import PoseTracker
from e2.common import ROOT, read, table, write
from e2.data import relative_labels, world_pose
from behavior_transfer.build import BP_DEF
from .archives import TEST
from .data import LEGACY_FRAME, pose_reference, tracker
from .eval_chain import DEFAULT_OUTPUT, HORIZON, WARMUP, eef_pose, native_commands, paths, reset_layout, simulation

EXPERTS = ROOT.parent / "bpp/experiments/oracle_gt/outputs/liberogen_goal_chain/experts"
TRACKER_RESULTS = DEFAULT_OUTPUT / "execution/pose_tracker"
OUTPUT = TRACKER_RESULTS / "diagnostics"
PER_TASK = 6


def reset(env, state, slots):
    obs, _ = reset_layout(env, state, slots)
    env.robots[0].controller.update(force=True)
    env.robots[0].controller.reset_goal()
    env.robots[0].gripper.current_action = np.zeros(2)
    for _ in range(WARMUP):
        obs, _, done, _ = env.step(np.r_[np.zeros(6), -1.])
        if done:
            raise ValueError("Goal already satisfied at warmup")
    return obs


def first_close(grip):
    """First positive run lasting at least four consecutive resampled waypoints."""
    sign = np.r_[False, grip > 0, False].astype(int)
    starts = np.flatnonzero(np.diff(sign) > 0)
    ends = np.flatnonzero(np.diff(sign) < 0)
    return next((s for s, e in zip(starts, ends) if e - s >= 4), None)


def score_run(env, state, slots, make_policy):
    obs = reset(env, state, slots)
    policy, budget = make_policy(eef_pose(obs))
    for step in range(min(HORIZON, budget)):
        action = policy(step, eef_pose(obs))
        obs, _, done, _ = env.step(action)
        if done:
            return True
    return False


def follow(controller):
    return lambda step, pose: controller.step(pose)[0], HORIZON


def layout_response(job):
    task, body, slots, frame = job
    states = torch.load(paths(task)[1], weights_only=False, map_location="cpu")
    with np.load(DEFAULT_OUTPUT / task / "plans.npz") as f:
        plans, donors, geometry = (f[k] for k in ("plans", "donors", "query_geometry"))
    env = simulation(task)
    closes = {}
    try:
        for i, plan in enumerate(plans):
            j = first_close(plan[:, 7])
            if j is not None:
                anchor = eef_pose(reset(env, states[i], slots))
                closes[i] = tracker(plan, pose_reference(frame, anchor)).des[j, :2]
    finally:
        env.close()
    out = []
    target = geometry[:, slots.index(body), :2]
    for donor in np.unique(donors):
        for i, j in combinations(np.flatnonzero(donors == donor), 2):
            if i in closes and j in closes:
                dx = (target[j] - target[i]) * 1000
                dp = (closes[j] - closes[i]) * 1000
                out.append(dict(task=task, donor=int(donor), i=int(i), j=int(j),
                                object_xy_mm=float(np.linalg.norm(dx)), close_xy_mm=float(np.linalg.norm(dp)),
                                mismatch_xy_mm=float(np.linalg.norm(dx-dp))))
    return out


def check_layout_response(config):
    meta = yaml.safe_load((BP_DEF / TEST / "task_metadata.yaml").read_text())["tasks"]
    jobs = []
    for task in config["tasks"]:
        first = meta[task]["execution_steps"][0].split()
        if first[0] == "Grasp":
            jobs.append((task, first[1], config["geometry_slots"], config.get("pose_frame", LEGACY_FRAME)))
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        rows = [r for chunk in pool.map(layout_response, jobs) for r in chunk]
    table(OUTPUT / "layout_pairs.csv", rows)
    write(OUTPUT / "layout_response.json", dict(tasks=len(jobs), pairs=len(rows),
          selection="Every same-task, same-donor layout pair in the official grasp-first tasks with a sustained close",
          medians={key:float(np.median([r[key] for r in rows])) for key in
                   ("object_xy_mm", "close_xy_mm", "mismatch_xy_mm")}))


def run_queries(job):
    task, indices, selected, entries, slots, frame = job
    states = torch.load(paths(task)[1], weights_only=False, map_location="cpu")
    with np.load(DEFAULT_OUTPUT / task / "plans.npz") as f:
        predictions = f["plans"]
    env = simulation(task)
    rows = []
    try:
        for qi in indices:
            entry = entries[str(qi)]
            state = states[qi]
            layout = read(TRACKER_RESULTS / task / f"layout_{qi:02d}/joint.json")
            stamp = hashlib.sha256(np.asarray(state).tobytes()).hexdigest()
            if not (entry["success"] and stamp == entry["init_state_sha256"] == layout["init_sha256"]):
                raise ValueError(f"Expert and evaluation init differ for {task}/{qi}")
            with h5py.File(EXPERTS / task / f"query_{qi:02d}/demo.hdf5") as f:
                d = f["data/demo_0"]
                if d.attrs["observation_alignment"] != "post_action" or not d["dones"][-1]:
                    raise ValueError(d.name)
                poses = np.c_[d["obs/ee_pos"][:], Rotation.from_rotvec(d["obs/ee_ori"][:]).as_quat()]
                actions = d["actions"][:]
                target = relative_labels(poses, actions, d["obs/gripper_states"][:], 1)
            pred = predictions[qi]
            anchor = eef_pose(reset(env, state, slots))
            actual = world_pose(target[:, :7], poses[0])
            predicted = tracker(pred, pose_reference(frame, anchor)).des
            i, j = first_close(pred[:, 7]), first_close(target[:, 7])
            first_mm, nearest_mm = None, None
            if i is not None and j is not None:
                first_mm = 1000 * np.linalg.norm(predicted[i, :3] - actual[j, :3])
                nearest_mm = 1000 * np.linalg.norm(predicted[:, :3] - actual[j, :3], axis=-1).min()
            row = dict(task=task, query=int(qi), joint_tracker=layout["success"],
                       length=len(actions), first_close_mm=first_mm, nearest_path_mm=nearest_mm,
                       mean_eef_mm=1000 * np.linalg.norm(predicted[:, :3] - actual[:, :3], axis=-1).mean(),
                       anchor_mm=1000 * np.linalg.norm(anchor[:3] - poses[0, :3]),
                       anchor_deg=np.rad2deg((Rotation.from_quat(anchor[3:]).inv() *
                                               Rotation.from_quat(poses[0, 3:])).magnitude()),
                       paired=qi in selected)
            if qi in selected:
                row["expert_raw"] = score_run(env, state, slots,
                    lambda _: (lambda k, pose: actions[k], len(actions)))
                row["expert_tracker"] = score_run(env, state, slots,
                    lambda start: follow(tracker(target, start)))
                row["expert_world_tracker"] = score_run(env, state, slots,
                    lambda _: follow(PoseTracker(actual.copy(), np.where(target[:, 7] > 0, 1., -1.))))
                # The direct-action diagnostic gets the reference duration. It is not an evaluated policy.
                raw, _ = native_commands(pred, len(actions))
                row["joint_raw_oracle_time"] = score_run(env, state, slots,
                    lambda _: (lambda k, pose: raw[k], len(raw)))
            rows.append(row)
    finally:
        env.close()
    return rows


def main():
    config = read(DEFAULT_OUTPUT / "config.json")
    jobs = []
    for task in config["tasks"]:
        entries = read(EXPERTS / task / "generation_results.json")
        ids = sorted(int(i) for i, v in entries.items() if v["success"])
        if ids:
            selected = [ids[i] for i in np.linspace(0, len(ids)-1, PER_TASK).round().astype(int)]
            for start in range(0, len(ids), 5):
                jobs.append((task, ids[start:start+5], selected, entries, config["geometry_slots"],
                             config.get("pose_frame", LEGACY_FRAME)))
    with ProcessPoolExecutor(max_workers=20) as pool:
        rows = [r for batch in pool.map(run_queries, jobs) for r in batch]
    arms = ("joint_tracker", "expert_tracker", "expert_world_tracker", "expert_raw", "joint_raw_oracle_time")
    paired = [r for r in rows if r["paired"]]
    for r in rows:
        for a in arms:
            r.setdefault(a, None)
    table(OUTPUT / "per_query.csv", rows)
    metrics = {}
    for k in ("first_close_mm", "nearest_path_mm", "mean_eef_mm", "anchor_mm", "anchor_deg"):
        values = [r[k] for r in rows if r[k] is not None]
        metrics[k] = dict(count=len(values), median=float(np.median(values)),
                          p25=float(np.quantile(values, .25)), p75=float(np.quantile(values, .75)))
    write(OUTPUT / "diagnosis_summary.json", dict(checkpoint_sha256=config["checkpoint_sha256"],
          experts=len(rows), tasks=len({r["task"] for r in rows}), paired=len(paired),
          selection="Six evenly spaced available query IDs per task, ordered numerically",
          successes={a:sum(r[a] for r in paired) for a in arms}, metrics=metrics,
          by_task={t: {a:sum(r[a] for r in paired if r["task"] == t) for a in arms}
                   for t in sorted({r["task"] for r in paired})}))
    check_layout_response(config)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
