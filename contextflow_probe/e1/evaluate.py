"""Execute the four matched plans under the original stack's E0 trajectory tracker."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from e1_common import cases, leaf, save_csv, resample_trajectory, pose_metrics

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e0"))
import ocbt_core as oc


def record(root, name):
    with np.load(root / (name + ".npz")) as f:
        return {k: f[k] for k in f.files}


def resampled(poses, grip):
    return resample_trajectory(poses, grip)[0]


def frozen_e0(d, q, segments, resolve):
    """Offline analogue with all frame deltas taken at t=0. Rollouts use live E0."""
    names = list(d["body_names"])
    poses = d["eef_poses"].copy()
    for a, b, frame in segments:
        body = resolve(frame)
        if body in names:
            i = names.index(body)
            delta = oc.anchor_delta(q["init_obj_poses"][i], d["init_obj_poses"][i])
            poses[a:b] = oc.transform_poses(poses[a:b], delta)
    return resampled(poses, d["grip_cmd"])


def evaluate(root, subset=None, combo_ablation=False, replay=False, learned_only=False):
    manifest = json.loads((root / "manifest.json").read_text())
    split = json.loads((root / "splits.json").read_text())
    stack = manifest["stack"]
    scene = None
    if stack == "cf":
        import cf_libero as lib
        import cf_run_e0 as runner

        env, _, _, _, _ = lib.make_env(manifest["suite"], manifest["task_id"], headless=True)
        hints = lib.anchor_hints(env.env)
    else:
        sys.path.insert(0, str(HERE.parents[1] / "bpp/experiments/e1"))
        from prepare_bpp import (
            L as lib,
            BENCHMARK,
            DATA,
            native_env,
            obstacle_scene,
            reset_obstacle,
        )
        import run_e0 as runner

        if stack == "native":
            env = native_env(manifest["suite"], manifest["task"])
            hints = lib.anchor_hints(manifest["suite"], manifest["task"])
        else:
            if stack == "clearance":
                from prepare_clearance import Scene, reset_scene
                from scene import TASK as scene_task

                scene = Scene(record_images=False)
            else:
                scene = obstacle_scene()
                from scene_lib import TASK as scene_task

                reset_scene = reset_obstacle
                with (DATA / "demo_stats.csv").open() as f:
                    ref_clearances = {
                        r["name"]: float(r["object_min_clearance_m"])
                        for r in csv.DictReader(f)
                        if r["task"] == "obstacle"
                    }
            env = scene.wrapper
            hints = lib.anchor_hints(BENCHMARK, scene_task)

    movable = lib.movable_names(env.env)
    results = []
    try:
        for kind, donor, query in cases(split) if subset is None else subset:
            d, q = record(root, donor), record(root, query)
            path = leaf(root, kind, donor, query)
            arm = "same_track" if donor == query else "cross_transfer"
            gt = resampled(q["eef_poses"], q["grip_cmd"])
            T = len(d["eef_poses"])
            budget = max(3 * T + 120, lib.MAX_STEPS[manifest["suite"]] if stack == "cf" else 300)
            methods = (
                ("latent_identity", "train_copy") if combo_ablation else ("e0", "raw", "e1", "ae")
            )
            if learned_only:
                methods = ("raw", "e1", "ae")
            if replay:
                arm = "same_replay" if donor == query else "cross_raw"
                methods = (arm,)
                if stack == "cf":
                    budget = lib.MAX_STEPS[manifest["suite"]]
            for method in methods:
                fixed = None
                source = donor
                if method == "train_copy":
                    # Retrieval control with oracle donor procedure and query initial geometry only.
                    candidates = [
                        name
                        for name in split["train"]
                        if name.split("/")[-1] == donor.split("/")[-1]
                    ]

                    def distance(name):
                        geom = record(root, name)["init_obj_poses"]
                        return np.linalg.norm(geom[:, :3] - q["init_obj_poses"][:, :3])

                    source = min(candidates, key=distance)
                    copied = record(root, source)
                    plan = resampled(copied["eef_poses"], copied["grip_cmd"])[:, :8]
                elif method != "e0" and not replay:
                    prediction = (
                        leaf(root, "same_track", donor, donor) / "e1.npz"
                        if method == "latent_identity"
                        else path / (method + ".npz")
                    )
                    with np.load(prediction) as pred:
                        plan = np.c_[pred["eef_poses"], pred["grip_cmd"]]
                if method != "e0" and not replay:
                    native_grid = resample_trajectory(plan[:, :7], plan[:, 7], n=T)[0]
                    fixed = (native_grid[:, :7].copy(), native_grid[:, 7])
                options = {}
                clearances = []

                def observe(j, _):
                    if d["transport"][j]:
                        clearances.append(scene.surface_clearance(scene.object_geoms))

                if scene:
                    options.update(reset=lambda: reset_scene(scene, q), observe=observe)
                if stack == "cf":
                    env.seed(7)
                rows, _, stats, live, names = runner.run_episode(
                    env,
                    arm,
                    d,
                    q["init_state"],
                    movable,
                    hints,
                    budget,
                    log_contacts=False,
                    fixed_target=fixed,
                    **options,
                )
                initial = live[0, [list(names).index(n) for n in q["body_names"]]]
                if not np.allclose(initial, q["init_obj_poses"][: len(initial)], atol=1e-4):
                    raise ValueError("Reset disagrees with query geometry: " + query)
                if scene and not np.allclose(scene.d.mocap_pos[scene.mocap_id], q["post_xyz"]):
                    raise ValueError("Post position disagrees with query geometry")
                if method == "e0":
                    plan = frozen_e0(d, q, stats["segments"], lambda f: lib.frame_body(env.env, f))
                a = np.asarray(rows)
                executed = resampled(a[:, 3:10], a[:, 2])
                metrics = dict(
                    kind=kind,
                    donor=donor,
                    query=query,
                    method=method,
                    arm=arm,
                    success=int(stats["success"]),
                    steps=len(rows),
                    budget=budget,
                    track_pos_m=stats["track_pos_mean"],
                    track_rot_rad=stats["track_rot_mean"],
                    grip_window_count_match=int(
                        len(oc.detect_windows(a[:, 2])) == len(oc.detect_windows(q["grip_cmd"]))
                    ),
                    clearance_m=None,
                    gt_clearance_m=None,
                    procedure_fidelity=None,
                )
                if combo_ablation:
                    metrics["source_episode"] = source
                if scene:
                    # Score *after* rollout. Both GT procedure references are invisible to inference.
                    refs = {}
                    for proc in ["narrow", "wide"]:
                        other = query.split("/")[0] + "/" + proc
                        refs[proc] = (
                            float(record(root, other)["gt_clearance"])
                            if stack == "clearance"
                            else ref_clearances["obstacle/" + other]
                        )
                    procedure = query.split("/")[1]
                    value = min(clearances) if clearances else None
                    classified = (
                        min(refs, key=lambda p: abs(refs[p] - value)) if value is not None else None
                    )
                    metrics.update(
                        clearance_m=value,
                        gt_clearance_m=refs[procedure],
                        procedure_fidelity=int(
                            stats["success"]
                            and classified == procedure
                            and value > 0
                            and a[-1, 1] >= np.where(d["transport"])[0][-1]
                        ),
                    )
                if not replay:
                    metrics.update({"plan_" + k: v for k, v in pose_metrics(plan, gt).items()})
                path.mkdir(parents=True, exist_ok=True)
                metrics.update({"executed_" + k: v for k, v in pose_metrics(executed, gt).items()})
                metrics["name"] = str((path / method).relative_to(root))
                with (path / (method + "_trajectory.csv")).open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(runner.CSV_HEADER)
                    w.writerows(rows)
                results.append(metrics)
                print(kind, donor, query, method, metrics["success"], flush=True)
    finally:
        env.close()
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task_dir", type=Path)
    p.add_argument("--workers", type=int, default=1)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--learned-only", action="store_true", help="Execute Raw, E1 and AE predictions"
    )
    mode.add_argument(
        "--e0-replay",
        action="store_true",
        help="Run E0 same_replay and cross_raw on matched native pairs",
    )
    mode.add_argument(
        "--combo-ablation",
        action="store_true",
        help="Run identity-latent and nearest training-episode copy on held-out cells",
    )
    args = p.parse_args()
    root = args.task_dir
    all_cases = list(cases(json.loads((root / "splits.json").read_text())))
    if args.combo_ablation:
        all_cases = [case for case in all_cases if case[0] == "heldout_combo"]
        if not all_cases:
            p.error("This split has no held-out procedure/layout combinations")
    if args.workers == 1:
        results = evaluate(root, all_cases, args.combo_ablation, args.e0_replay, args.learned_only)
    else:
        from concurrent.futures import ProcessPoolExecutor

        workers = min(args.workers, len(all_cases))
        with ProcessPoolExecutor(workers) as pool:
            jobs = [
                pool.submit(
                    evaluate,
                    root,
                    all_cases[i::workers],
                    args.combo_ablation,
                    args.e0_replay,
                    args.learned_only,
                )
                for i in range(workers)
            ]
            results = [row for job in jobs for row in job.result()]
    output = "combo_ablation_results.csv" if args.combo_ablation else "rollout_results.csv"
    if args.e0_replay:
        output = "e0_replay_results.csv"
    if args.learned_only:
        output = "learned_results.csv"
    save_csv(root / output, results)
