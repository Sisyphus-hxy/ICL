"""Recover the 32 official training tasks from original LeRobot actions and verify successful replays."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import io
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CF_ROOT = HERE.parents[1] / "ContextFlow"
sys.path.insert(0, str(HERE.parent / "e0"))
CACHE = HERE / "outputs/cf_training_actions"
OUTPUT = HERE / "outputs/cf_train"
DATASET = Path("/data2/huangxiangyun/.cache/huggingface/lerobot/physical-intelligence/libero")


def cache_task(task_episodes):
    import pyarrow.parquet as pq
    from PIL import Image

    desc, episodes = task_episodes
    root = CACHE / desc.replace(" ", "_")
    root.mkdir(parents=True, exist_ok=True)
    for i, p in episodes:
        dest = root / ("ep_%06d.npz" % i)
        if dest.exists():
            continue
        f = pq.ParquetFile(p)
        image = next(f.iter_batches(columns=["image"], batch_size=1)).column(0)[0].as_py()["bytes"]
        frame = np.asarray(Image.open(io.BytesIO(image)).convert("RGB"))
        actions = np.asarray(f.read(columns=["actions"]).column(0).to_pylist(), dtype="float32")
        with dest.with_suffix(".tmp").open("wb") as tmp:
            np.savez_compressed(tmp, actions=actions, frame0=frame)
        dest.with_suffix(".tmp").replace(dest)
    return len(episodes)


def record_task(args):
    import cf_libero as cf
    from cf_record_donor import record
    from robosuite.utils.binding_utils import MjRenderContextOffscreen

    suite, idx = args
    env, _, _, states, desc = cf.make_env(suite, idx, headless=True)
    env.env.hard_reset = False
    root = OUTPUT / suite / cf.task_slug(desc)
    root.mkdir(parents=True, exist_ok=True)
    mpath = root / "manifest.json"
    try:
        if mpath.exists():
            return len(json.loads(mpath.read_text())["episodes"])
        files = sorted((CACHE / cf.task_slug(desc)).glob("ep_*.npz"))
        with np.load(files[0]) as first:
            h, w, _ = first["frame0"].shape
        refs = []
        for state in states:
            env.seed(7)
            cf.reset_to_init(env, state)
            sim = env.env.sim
            if sim._render_context_offscreen is None:
                ctx = MjRenderContextOffscreen(sim, device_id=-1)
                ctx.vopt.geomgroup[0] = 0
                ctx.vopt.geomgroup[1] = 1
            img = sim.render(width=w, height=h, camera_name="agentview")[::-1, ::-1]
            refs.append(img[::4, ::4].copy())
        refs = np.stack(refs).astype("float32")
        candidates = []
        for f in files:
            with np.load(f) as rec:
                mse = ((refs - rec["frame0"][None, ::4, ::4]) ** 2).mean(axis=(1, 2, 3))
            for j in np.argsort(mse)[:3]:
                candidates.append((float(mse[j]), f, int(j)))
        rows, used_ep, used_layout = [], set(), set()
        for score, f, j in sorted(candidates):
            if f in used_ep or j in used_layout:
                continue
            with np.load(f) as rec:
                actions = rec["actions"]
            env.seed(7)
            result = record(env, states[j], actions)
            if not result["success"]:
                continue
            name = "layout_%02d/demo" % j
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                root / (name + ".npz"),
                **result,
                gripper=result["gripper_qpos"],
                init_state=states[j],
            )
            ep = int(f.stem.split("_")[1])
            parquet = (
                DATASET / "data" / ("chunk-%03d" % (ep // 1000)) / ("episode_%06d.parquet" % ep)
            )
            rows.append(
                dict(
                    name=name,
                    layout=name.split("/")[0],
                    episode=str(ep),
                    procedure="demo",
                    source=str(parquet),
                    init_image_mse=score,
                )
            )
            used_ep.add(f)
            used_layout.add(j)
        if len(rows) < 2:
            raise ValueError("Insufficient distinct successful layouts: " + desc)
        out = dict(
            stack="cf",
            suite=suite,
            task_id=idx,
            episodes=sorted(rows, key=lambda r: r["name"]),
            rejected=[f.name for f in files if f not in used_ep],
            locally_available=len(files),
        )
        mpath.with_suffix(".tmp").write_text(json.dumps(out, indent=2))
        mpath.with_suffix(".tmp").replace(mpath)
        print(suite, desc, len(rows), "/", len(files), flush=True)
        return len(rows)
    finally:
        env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["cache", "record"])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    if a.stage == "cache":
        excluded = {
            s
            for group in json.loads(
                (CF_ROOT / "logs/eval_results/gt_replay/init_to_episode.json").read_text()
            ).values()
            for s in group
        }
        jobs = defaultdict(list)
        for line in (DATASET / "meta/episodes.jsonl").read_text().splitlines():
            rec = json.loads(line)
            desc = rec["tasks"][0]
            i = rec["episode_index"]
            p = DATASET / "data" / ("chunk-%03d" % (i // 1000)) / ("episode_%06d.parquet" % i)
            if desc not in excluded and p.exists():
                jobs[desc].append((i, str(p)))
        if len(jobs) != 32:
            raise ValueError("Missing cached actions for official train tasks")
        with ProcessPoolExecutor(a.jobs) as pool:
            print("Original training episodes available", sum(pool.map(cache_task, jobs.items())))
    else:
        import cf_libero as cf

        jobs = []
        for suite, unseen in cf.UNSEEN_TASKS.items():
            bench = cf.benchmark.get_benchmark_dict()[suite]()
            jobs.extend((suite, i) for i in range(bench.n_tasks) if i not in unseen)
        with ProcessPoolExecutor(a.jobs) as pool:
            print("Verified successful training replays", sum(pool.map(record_task, jobs)))
