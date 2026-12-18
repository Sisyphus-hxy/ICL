"""Evaluate the fixed E4 Joint policy on the official BPP LIBERO-Gen Chain unseen layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import torch

from behavior_transfer.build import BP_DEF, poses_from_states
from behavior_transfer.dataset import resized_rgb, save_feature
from behavior_transfer.sampling import frame_indices
from bpp.experiments.oracle_gt.tasks import DEFAULT_PROMPT_SLOTS, N_QUERIES
from e2.common import read, sha, table, write
from .archives import CATALOG, OUT, RAW, TEST, verified
from .cache import SIGNATURE, SPATIAL_ROOT, WEIGHTS, encode
from .data import LEGACY_FRAME, pose_reference, scene_geometry, tracker
from .model import JointChain
from vjepa_probe.vjepa_common import CKPT, load_encoder

WARMUP, HORIZON = 12, 550
DEFAULT_CKPT = SPATIAL_ROOT / "training/joint/best.pt"
DEFAULT_OUTPUT = SPATIAL_ROOT / "evaluation/joint/liberogen_goal_chain"


def paths(task):
    return (BP_DEF / TEST / (task + ".bddl"),
            BP_DEF.parent / "init_files" / TEST / (task + ".pruned_init"),
            RAW / TEST / (task + "_demo.hdf5"))


def load_policy(checkpoint, device):
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if (ck["stage"] != "joint" or ck["lineage"]["feature_recipe"] != SIGNATURE
            or ck["config"]["latent_scale"] != "unit_rms_per_demo"):
        raise ValueError("Expected an E4 Joint 8x8 checkpoint")
    slots = ck["lineage"]["geometry"]
    model = JointChain(len(slots))
    model.load_state_dict(ck["model"], strict=True)
    return (model.to(device).eval(), slots, ck["mean"], ck["std"], ck["epoch"],
            ck["config"].get("pose_frame", LEGACY_FRAME))


def simulation(task, *, offscreen=False):
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(str(paths(task)[0]), use_camera_obs=False, has_offscreen_renderer=offscreen,
                     hard_reset=False, ignore_done=True, control_freq=20)
    if not env.robots[0].controller.use_delta:
        raise ValueError("Expected delta OSC_POSE actions")
    return env


def reset_layout(env, state, slots):
    env.seed(7)
    env.env.reset()
    obs = env.set_init_state(np.asarray(state))
    names = sorted(n[:-5] for n in env.sim.model.body_names if n.endswith("_main"))
    ids = [env.sim.model.body_name2id(n + "_main") for n in names]
    sim = env.sim.data
    poses = np.c_[sim.body_xpos[ids], sim.body_xquat[ids][:, [1, 2, 3, 0]]]
    return obs, scene_geometry(slots, names, poses)


def collect_layouts(job):
    task, slots, output = job
    states = torch.load(paths(task)[1], weights_only=False, map_location="cpu")
    if len(states) != N_QUERIES:
        raise ValueError(f"Unexpected initial state count for {task}")
    env = simulation(task)
    try:
        geometry = np.stack([reset_layout(env, state, slots)[1] for state in states])
    finally:
        env.close()
    save_feature(output / task / "query_geometry.npy", geometry)


def prepare_layouts(args):
    _, slots, _, _, epoch, frame = load_policy(args.checkpoint, "cpu")
    tasks = sorted(p.stem for p in (BP_DEF / TEST).glob("*.bddl"))
    if len(tasks) != 10 or tasks != sorted(read(OUT / "data_summary.json")["official_test_tasks"]):
        raise ValueError("Unexpected held-out task inventory")
    archives = {}
    for task in tasks:
        bddl, init, raw = paths(task)
        size, checksum = CATALOG["files"][f"{TEST}/{raw.name}"]
        if not verified(raw, size, checksum):
            raise FileNotFoundError(raw)
        archives[task] = dict(hdf5_sha256=checksum, bddl_sha256=sha(bddl), init_sha256=sha(init))
    config = dict(checkpoint_sha256=sha(args.checkpoint), epoch=epoch, geometry_slots=slots,
                  split=TEST, tasks=archives, data_revision=CATALOG["revision"],
                  feature_recipe=SIGNATURE, prompt_slots=DEFAULT_PROMPT_SLOTS, queries=N_QUERIES,
                  prompt_assignment="query_index % 10", reset_seed=7, warmup=WARMUP, horizon=HORIZON,
                  pose_frame=frame, query_geometry="reset body poses",
                  precision="CUDA BF16 autocast with FP32 normalized latent and output",
                  inference_gpus=2)
    manifest = args.output / "config.json"
    if manifest.exists():
        stored = read(manifest)
        stored.pop("execution", None)  # Original plan manifests also described the old tracker.
        stored.setdefault("pose_frame", LEGACY_FRAME)
        if stored != config:
            raise ValueError(f"Incompatible previous evaluation at {args.output}")
    else:
        write(manifest, config)
    with ProcessPoolExecutor(max_workers=min(len(tasks), args.workers)) as pool:
        list(pool.map(collect_layouts, [(task, slots, args.output) for task in tasks]))


@torch.inference_mode()
def predict_plans(args):
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2:
        raise ValueError("Launch plan prediction with two GPU workers")
    torch.cuda.set_device(rank)
    model, slots, mean, std, _, frame = load_policy(args.checkpoint, "cuda")
    config = read(args.output / "config.json")
    if sha(args.checkpoint) != config["checkpoint_sha256"] or sha(CKPT) != WEIGHTS:
        raise ValueError("Joint or JEPA checkpoint checksum mismatch")
    if frame != config.get("pose_frame", LEGACY_FRAME):
        raise ValueError("Checkpoint and plan pose frames differ")
    encoder = load_encoder("cuda")
    for task in sorted(config["tasks"])[rank::2]:
        folder = args.output / task
        dest = folder / "plans.npz"
        if dest.exists():
            continue
        latents, geometries = [], []
        with h5py.File(paths(task)[2]) as f:
            convention = f["data"].attrs["macros_image_convention"]
            if convention not in ("opencv", "opengl"):
                raise ValueError(f"Unknown RGB convention: {convention}")
            for idx in range(DEFAULT_PROMPT_SLOTS):
                d = f[f"data/demo_{idx}"]
                rgb = d["obs/agentview_rgb"]
                frames = rgb[:][frame_indices(len(rgb))]
                if convention == "opengl":
                    frames = frames[:, ::-1]
                patches = encode(encoder, resized_rgb(frames, 384))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = model.encode_demo(torch.from_numpy(patches)[None].cuda())
                names, poses = poses_from_states(d.attrs["model_file"], d["states"][:1])
                geometries.append(scene_geometry(slots, names, poses[0]))
                latents.append(z[0].cpu().numpy())
        queries = np.load(folder / "query_geometry.npy")
        indices = np.arange(N_QUERIES) % DEFAULT_PROMPT_SLOTS
        demos = np.stack(geometries)[indices]
        if not np.array_equal(demos[..., -1], queries[..., -1]):
            raise ValueError(f"Donor/query body set mismatch for {task}")
        zd, gd, gq = [torch.from_numpy(x).cuda() for x in (np.stack(latents)[indices], demos, queries)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            delta = model.transfer(zd, gd, gq)
            prediction = model.decoder(zd + delta)
        plans = (prediction.cpu() * std + mean).numpy()
        if not np.isfinite(plans).all():
            raise ValueError(f"Invalid decoded plans for {task}")
        with NamedTemporaryFile(dir=folder, delete=False) as f:
            np.savez(f, plans=plans, query_geometry=queries, donors=indices)
        os.replace(f.name, dest)
        print(f"rank={rank} encoded {len(latents)} donor videos and decoded {len(plans)} plans for {task}", flush=True)


def eef_pose(obs):
    return np.r_[obs["robot0_eef_pos"], obs["robot0_eef_quat"]]


def native_commands(plan, frames):
    """Map the uniform decoder grid to one control tick per donor RGB frame."""
    return resample_osc(np.column_stack((plan[:, 8:14], plan[:, 7])), frames)


def resample_osc(actions, frames):
    if frames < 1:
        raise ValueError("Empty donor RGB sequence")
    grid = np.arange(len(actions))
    time = np.linspace(0, len(actions) - 1, frames)
    nearest = np.rint(time).astype(int)
    motion = [np.interp(time, grid, channel) for channel in actions[:, :6].T]
    grip = np.where(actions[nearest, 6] > 0, 1., -1.)
    return np.column_stack([*motion, grip]), nearest


@torch.inference_mode()
def rollout_chunk(job):
    task, indices, slots, output, execution, frame = job
    folder = output / task
    with np.load(folder / "plans.npz", allow_pickle=False) as data:
        plans, geometry, donors = (data[k] for k in ("plans", "query_geometry", "donors"))
    if plans.shape != (N_QUERIES, 192, 16) or not np.isfinite(plans).all():
        raise ValueError(f"Invalid cached plans for {task}")
    if execution == "native_osc":
        with h5py.File(paths(task)[2]) as f:
            durations = [len(f[f"data/demo_{i}/obs/agentview_rgb"]) for i in range(DEFAULT_PROMPT_SLOTS)]
    states = torch.load(paths(task)[1], weights_only=False, map_location="cpu")
    env = simulation(task)
    try:
        for qi in indices:
            name = f"{task}/layout_{qi:02d}/joint"
            dest = output / "execution" / execution / (name + ".json")
            donor = qi % DEFAULT_PROMPT_SLOTS
            obs, geom = reset_layout(env, states[qi], slots)
            if donor != donors[qi] or not np.allclose(geom, geometry[qi], rtol=0, atol=1e-6):
                raise ValueError(f"Decoded plan does not match the live reset for {name}")
            controller = env.robots[0].controller
            controller.update(force=True)
            controller.reset_goal()
            env.robots[0].gripper.current_action = np.zeros(2)
            warmup_action = np.r_[np.zeros(6), -1.]
            success = False
            for _ in range(WARMUP):
                obs, _, done, _ = env.step(warmup_action)
                success |= bool(done)
            steps = 0
            waypoint = -1
            extra = {}
            if execution == "native_osc":
                commands, waypoints = native_commands(plans[qi], durations[donor])
                limit = min(len(commands), HORIZON)
                extra["donor_rgb_frames"] = durations[donor]
            else:
                policy = tracker(plans[qi], pose_reference(frame, eef_pose(obs)))
                limit = HORIZON
            while not success and steps < limit:
                if execution == "native_osc":
                    action, waypoint = commands[steps], waypoints[steps]
                else:
                    action, waypoint = policy.step(eef_pose(obs))
                obs, _, done, _ = env.step(action)
                steps += 1
                success = bool(done)
            goal = env.env.parsed_problem["goal_state"]
            conditions = {" ".join(p): bool(env.env._eval_predicate(p)) for p in goal}
            write(dest, dict(name=name, task=task, layout=qi, donor=f"demo_{donor}",
                             init_sha256=hashlib.sha256(np.asarray(states[qi]).tobytes()).hexdigest(),
                             success=success, steps=steps, final_waypoint=int(waypoint),
                             execution=execution, final_predicates=conditions, **extra))
    finally:
        env.close()
    return task, len(indices)


def evaluate(args):
    config = read(args.output / "config.json")
    if config["checkpoint_sha256"] != sha(args.checkpoint):
        raise ValueError("Prompt encoding and rollout checkpoints differ")
    frame = config.get("pose_frame", LEGACY_FRAME)
    ck = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if frame != ck["config"].get("pose_frame", LEGACY_FRAME):
        raise ValueError("Checkpoint and rollout pose frames differ")
    del ck
    result_dir = args.output / "execution" / args.execution
    manifest = result_dir / "config.json"
    settings = dict(execution=args.execution, version=1, pose_frame=frame, horizon=HORIZON,
                    warmup=WARMUP, plan_config_sha256=sha(args.output / "config.json"),
                    checkpoint_sha256=config["checkpoint_sha256"],
                    plans_sha256={t: sha(args.output / t / "plans.npz") for t in config["tasks"]})
    if manifest.exists() and read(manifest) != settings:
        raise ValueError(f"Incompatible cached rollouts at {result_dir}")
    write(manifest, settings)
    jobs = []
    for task, sources in config["tasks"].items():
        bddl, init, raw = paths(task)
        if sha(bddl) != sources["bddl_sha256"] or sha(init) != sources["init_sha256"]:
            raise ValueError(f"Changed BDDL or initial states for {task}")
        if args.execution == "native_osc":
            size, checksum = CATALOG["files"][f"{TEST}/{raw.name}"]
            if sources["hdf5_sha256"] != checksum or not verified(raw, size, checksum):
                raise ValueError(f"Changed donor RGB archive for {task}")
        missing = [i for i in range(N_QUERIES)
                   if not (result_dir / task / f"layout_{i:02d}/joint.json").exists()]
        for start in range(0, len(missing), 10):
            jobs.append((task, missing[start:start + 10], config["geometry_slots"], args.output,
                         args.execution, frame))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for task, count in pool.map(rollout_chunk, jobs):
            print(f"Finished {count} layouts of {task}", flush=True)
    rows, scores = [], {}
    for task in config["tasks"]:
        successes = 0
        for qi in range(N_QUERIES):
            name = f"{task}/layout_{qi:02d}/joint"
            r = read(result_dir / (name + ".json"))
            if (r["name"] != name or r["execution"] != args.execution
                    or r["donor"] != f"demo_{qi % DEFAULT_PROMPT_SLOTS}"):
                raise ValueError(f"Result mismatch for {name}")
            successes += r["success"]
            rows.append({k: r[k] for k in ("name", "task", "layout", "donor", "success", "steps", "final_waypoint")})
        scores[task] = dict(successes=successes, trials=N_QUERIES, rate=successes / N_QUERIES)
    wins = sum(v["successes"] for v in scores.values())
    table(result_dir / "rollout_results.csv", rows)
    write(result_dir / "test_summary.json", dict(checkpoint_sha256=config["checkpoint_sha256"], execution=args.execution,
          split=TEST, successes=wins, trials=len(rows), success_rate=wins / len(rows), by_task=scores))
    print(f"Chain success: {wins}/{len(rows)} ({wins / len(rows):.2%})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("layouts", "plans", "rollout"))
    parser.add_argument("--checkpoint", type=Path,
                        help="Selected Joint weights (prefers joint_fixed_frame/best.pt when available)")
    parser.add_argument("--output", type=Path, help="Layout and plan cache directory")
    parser.add_argument("--execution", choices=("native_osc", "pose_tracker"), default="native_osc",
                        help="Rollout executor (independent results over the same decoded plans)")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.checkpoint is None:
        fixed = SPATIAL_ROOT / "training/joint_fixed_frame/best.pt"
        args.checkpoint = fixed if fixed.is_file() else DEFAULT_CKPT
    if args.output is None:
        args.output = SPATIAL_ROOT / "evaluation" / args.checkpoint.parent.name / "liberogen_goal_chain"
    torch.set_num_threads(1)
    if args.stage == "layouts":
        prepare_layouts(args)
    elif args.stage == "plans":
        predict_plans(args)
    else:
        evaluate(args)
