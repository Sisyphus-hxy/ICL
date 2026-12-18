"""Evaluate the E4-Simplified whole-episode policy on the official unseen Chain layouts."""

import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from e2.common import read, sha, table, write
from .archives import CATALOG, OUT, TEST, verified
from .cache import CKPT, SIGNATURE, SPATIAL_ROOT, WEIGHTS, load_encoder
from .eval_chain import DEFAULT_PROMPT_SLOTS, HORIZON, N_QUERIES, WARMUP, paths, resample_osc, simulation
from .live_data import upright_pair
from .live_model import proprioception
from .simplified_model import JointTransfer, demo_features_from_rgb

CHECKPOINT = SPATIAL_ROOT / "training/simplified/stage2/best.pt"
OUTPUT = SPATIAL_ROOT / "evaluation/simplified/liberogen_goal_chain"


def save_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez(f, **arrays)
    os.replace(f.name, path)


def warm_start(env, initial):
    env.seed(7)
    env.env.reset()
    env.set_init_state(np.asarray(initial))
    robot = env.robots[0]
    robot.controller.update(force=True)
    robot.controller.reset_goal()
    robot.gripper.current_action = np.zeros(2)
    for _ in range(WARMUP):
        obs, _, done, _ = env.step([0., 0., 0., 0., 0., 0., -1.])
        if done:
            raise ValueError("Goal already satisfied during warmup")
    return proprioception(obs["robot0_eef_pos"], Rotation.from_quat(obs["robot0_eef_quat"]),
                          obs["robot0_gripper_qpos"])


def observations(job):
    task, folder = job
    states = torch.load(paths(task)[1], map_location="cpu", weights_only=False)
    if len(states) != N_QUERIES:
        raise ValueError(f"Unexpected number of query layouts in {task}")
    rgb, proprio, warm_states = [], [], []
    env = simulation(task, offscreen=True)
    try:
        for initial in states:
            proprio.append(warm_start(env, initial))
            warm_states.append(env.get_sim_state().copy())
            # Raw MuJoCo pixels use OpenGL's bottom-left origin.
            frame = env.sim.render(128, 128, camera_name="agentview")[::-1].copy()
            if frame.shape != (128, 128, 3) or frame.dtype != np.uint8 or not np.ptp(frame):
                raise ValueError(f"Invalid query camera in {task}")
            rgb.append(frame)
    finally:
        env.close()
    save_arrays(folder / "queries.npz", rgb=rgb, proprio=proprio, warm_states=warm_states)
    print(f"Captured {len(rgb)} live query observations for {task}", flush=True)


@torch.inference_mode()
def predict(tasks, output, checkpoint):
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if (ck["stage"] != "stage2" or ck["feature_recipe"] != SIGNATURE
            or ck["config"]["experiment"] != "e4_simplified_v1" or sha(CKPT) != WEIGHTS):
        raise ValueError("Incompatible E4-Simplified or JEPA checkpoint")
    model = JointTransfer().cuda().eval()
    model.load_state_dict(ck["model"], strict=True)
    encoder = load_encoder("cuda")
    donors = np.arange(N_QUERIES) % DEFAULT_PROMPT_SLOTS
    for task in tasks:
        folder = output / task
        archive = paths(task)[2]
        if not verified(archive, *CATALOG["files"][f"{TEST}/{archive.name}"]):
            raise ValueError(f"Missing official prompt archive {archive}")
        features, durations = [], []
        with h5py.File(archive) as f:
            data = f["data"]
            for i in range(DEFAULT_PROMPT_SLOTS):
                video = data[f"demo_{i}/obs/agentview_rgb"]
                durations.append(len(video))
                frames = upright_pair(video[:], data.attrs["macros_image_convention"])
                features.append(demo_features_from_rgb(encoder, frames))
        with np.load(folder / "queries.npz", allow_pickle=False) as q:
            rgb = torch.from_numpy(q["rgb"]).cuda()
            proprio = torch.from_numpy(q["proprio"]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result, _, _ = model.predict(torch.cat(features)[donors], rgb, proprio)
            actions = (result.cpu() * ck["std"] + ck["mean"]).numpy()
        if actions.shape != (N_QUERIES, 192, 7) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid action predictions for {task}")
        save_arrays(folder / "plans.npz", actions=actions, donors=donors, ticks=np.asarray(durations)[donors],
                    queries_sha256=sha(folder / "queries.npz"))
        print(f"Decoded {len(actions)} plans for {task}", flush=True)


def run_layouts(job):
    task, folder, indices = job
    with np.load(folder / "plans.npz", allow_pickle=False) as plans:
        if str(plans["queries_sha256"]) != sha(folder / "queries.npz"):
            raise ValueError(f"Plans are stale for {task}")
        actions, donors, ticks = (plans[k] for k in ("actions", "donors", "ticks"))
    with np.load(folder / "queries.npz", allow_pickle=False) as q:
        expected = q["warm_states"]
    states = torch.load(paths(task)[1], map_location="cpu", weights_only=False)
    plan_sha = sha(folder / "plans.npz")
    env = simulation(task)
    rows = []
    try:
        for qi in indices:
            donor = int(donors[qi])
            if donor != qi % DEFAULT_PROMPT_SLOTS:
                raise ValueError(f"Incorrect prompt for {task}/{qi}")
            name = f"{task}/layout_{qi:02d}/simplified"
            path = folder.parent / (name + ".json")
            stamp = hashlib.sha256(np.asarray(states[qi]).tobytes()).hexdigest()
            row = read(path) if path.is_file() else {}
            if not (row.get("plans_sha256") == plan_sha and row.get("init_sha256") == stamp and row.get("name") == name):
                warm_start(env, states[qi])
                if not np.allclose(env.get_sim_state(), expected[qi], atol=1e-7, rtol=0):
                    raise ValueError(f"Rollout state differs from the observed query for {name}")
                commands, _ = resample_osc(actions[qi], int(ticks[qi]))
                for steps, command in enumerate(commands[:HORIZON], 1):
                    _, _, done, _ = env.step(command)
                    if done:
                        break
                success = bool(env.check_success())
                predicates = {" ".join(p): bool(env.env._eval_predicate(p)) for p in env.env.parsed_problem["goal_state"]}
                row = dict(name=name, task=task, layout=qi, donor=f"demo_{donor}", steps=steps,
                           success=success, donor_rgb_frames=int(ticks[qi]), final_predicates=predicates,
                           plans_sha256=plan_sha, init_sha256=stamp)
                write(path, row)
            rows.append(row)
    finally:
        env.close()
    print(f"{task} layouts {indices.start}..{indices.stop - 1}: {sum(r['success'] for r in rows)}/{len(rows)}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("observations", "plans", "rollouts"))
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    tasks = sorted(read(OUT / "data_summary.json")["official_test_tasks"])
    if len(set(tasks)) != 10:
        raise ValueError("Expected ten official held-out Chain tasks")
    settings = dict(checkpoint_sha256=sha(args.checkpoint), split=TEST, queries_per_task=N_QUERIES,
                    prompt_slots=DEFAULT_PROMPT_SLOTS, prompt_assignment="query_index % 10", jepa_recipe=SIGNATURE,
                    reset_seed=7, warmup=WARMUP, max_steps=HORIZON, control_hz=20,
                    execution="native OSC on donor RGB clock, one plan per query", query="upright agentview RGB + proprio after warmup",
                    tasks={t: dict(bddl_sha256=sha(paths(t)[0]), init_sha256=sha(paths(t)[1]),
                                   archive_sha256=CATALOG["files"][f"{TEST}/{paths(t)[2].name}"][1]) for t in tasks})
    manifest = args.output / "config.json"
    if manifest.is_file() and read(manifest) != settings:
        raise ValueError(f"Settings changed under {args.output}")
    if args.stage == "observations":
        write(manifest, settings)
    elif not manifest.is_file():
        raise FileNotFoundError(manifest)
    torch.set_num_threads(1)
    jobs = [(t, args.output / t) for t in tasks]
    if args.stage == "plans":
        predict(tasks, args.output, args.checkpoint)
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.stage == "observations":
            list(pool.map(observations, jobs))
            return
        chunks = [(t, folder, range(i, min(i + 10, N_QUERIES))) for t, folder in jobs for i in range(0, N_QUERIES, 10)]
        rows = [r for batch in pool.map(run_layouts, chunks) for r in batch]
    if len({(r["task"], r["layout"]) for r in rows}) != len(tasks) * N_QUERIES:
        raise ValueError("Missing official query layouts")
    by_task = {t: dict(successes=sum(r["success"] for r in rows if r["task"] == t), trials=N_QUERIES) for t in tasks}
    wins = sum(r["success"] for r in rows)
    table(args.output / "rollout_results.csv", [{k: r[k] for k in ("name", "task", "layout", "donor", "steps", "success")} for r in rows])
    write(args.output / "test_summary.json", dict(checkpoint_sha256=settings["checkpoint_sha256"], split=TEST,
          successes=wins, trials=len(rows), success_rate=wins / len(rows), by_task=by_task))
    print(f"Chain success {wins}/{len(rows)} ({wins / len(rows):.2%})", flush=True)


if __name__ == "__main__":
    main()
