"""Prepare native E0 traces and the historical task-specific E1 layout comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BPP = ROOT / "bpp"
CF_PY = ROOT.parent / "xvla/env/libero/bin/python"
BPP_PY = BPP / "env/bpp/bin/python"


def native_tasks(stack, env):
    if stack == "cf":
        # The replay map is keyed by language. Resolve IDs against the installed benchmark order.
        lookup = """
import json
from cf_libero import benchmark, load_init_map
tasks = []
for name, mapped in load_init_map().items():
    suite = benchmark.get_benchmark_dict()[name]()
    lookup = {suite.get_task(i).language: i for i in range(suite.n_tasks)}
    tasks.extend((name, desc.replace(' ', '_'), lookup[desc]) for desc in mapped)
print(json.dumps(tasks))
"""
        result = subprocess.check_output(
            [CF_PY, "-c", lookup], env=env, cwd=HERE.parent / "e0", text=True
        )
        for suite, slug, task_id in json.loads(result.strip().splitlines()[-1]):
            yield (
                HERE / "outputs/cf" / suite / slug,
                CF_PY,
                [CF_PY, HERE / "prepare_cf.py", "--suite", suite, "--task-id", str(task_id)],
            )
    else:
        sys.path.insert(0, str(BPP / "experiments/oracle_gt"))
        import tasks

        suites = tasks.SEEN_SPLITS if stack == "bpp-seen" else tasks.BENCHMARKS
        for suite in suites:
            for name in tasks.task_names(suite):
                if stack == "bpp-seen" and not tasks.unseen_hdf5(suite, name).is_file():
                    continue
                yield (
                    BPP / "experiments/e1/outputs" / suite / name,
                    BPP_PY,
                    [
                        BPP_PY,
                        BPP / "experiments/e1/prepare_bpp.py",
                        "native",
                        "--benchmark",
                        suite,
                        "--task",
                        name,
                    ],
                )


def run_task(item, env, rollout_workers, replay_only):
    root, sim_python, prepare = item
    root.mkdir(parents=True, exist_ok=True)
    stages = [
        ("prepare", "manifest.json", prepare),
        (
            "train",
            "offline_summary.csv",
            [BPP_PY, HERE / "train.py", root, "--seed", "7", "--steps", "800"],
        ),
        (
            "evaluate",
            "rollout_results.csv",
            [sim_python, HERE / "evaluate.py", root, "--workers", str(rollout_workers)],
        ),
        (
            "replay",
            "e0_replay_results.csv",
            [sim_python, HERE / "evaluate.py", root, "--e0-replay"],
        ),
    ]
    if replay_only:
        stages = [stages[-1]]
    for stage, artifact, command in stages:
        if (root / artifact).is_file():
            continue
        print(stage, root.name, flush=True)
        log = root / (stage + ".log")
        with log.open("w") as out:
            subprocess.run(
                command, env=env, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, check=True
            )
    print("finished", root.name, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stack", choices=["cf", "bpp", "bpp-seen"])
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--rollout-workers", type=int, default=1)
    p.add_argument("--tasks", nargs="+", help="Restrict execution to these task slugs")
    p.add_argument(
        "--replay-only", action="store_true", help="Add E0 open-loop arms to existing E1 splits"
    )
    args = p.parse_args()
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYNPUT_BACKEND="dummy",
        MUJOCO_GL="egl",
    )
    tasks = list(native_tasks(args.stack, env))
    if args.tasks:
        tasks = [t for t in tasks if t[0].name in args.tasks]
        if set(args.tasks) != {t[0].name for t in tasks}:
            p.error("Unknown task slug for selected stack")
    failures = []
    with ThreadPoolExecutor(args.jobs) as pool:
        running = {
            pool.submit(run_task, item, env, args.rollout_workers, args.replay_only): item[0]
            for item in tasks
        }
        for job in as_completed(running):
            try:
                job.result()
            except Exception as exc:
                failures.append(str(running[job]))
                print("failed", running[job], exc, flush=True)
    if failures:
        raise SystemExit("Failed task directories: " + ", ".join(failures))


if __name__ == "__main__":
    main()
