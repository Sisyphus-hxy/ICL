#!/usr/bin/env python3
"""E0 batch driver for the BPP-LIBERO-Gen side.

Per task: pick_pairs (if needed) -> extract_donor for the chosen demos ->
run_e0 for all four arms. Tasks are distributed over a small worker pool;
each worker pins one GPU via CUDA_VISIBLE_DEVICES + MUJOCO_EGL_DEVICE_ID.

Usage:
    bpp/env/bpp/bin/python experiments/e0_ocbt/bpp_e0_all.py \
        --benchmarks liberogen_spatial_combination liberogen_goal_chain \
        --workers 4 --gpus 5 6 --n-queries 8
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PY = str(Path(__file__).resolve().parents[2] / 'env' / 'bpp' / 'bin' / 'python')
import lib as L                                             # noqa: E402

N_QUERIES = 8
# (CUDA_VISIBLE_DEVICES, MUJOCO_EGL_DEVICE_ID) worker slots.
# EGL indexes the *physical* device list; robosuite only requires the value
# to appear inside CUDA_VISIBLE_DEVICES. Torch-visible cuda:0 stays an
# A6000 (CUDA index 6 -> physical 1) while EGL rendering spreads over the
# free physical cards 1, 3, 4.
GPU_SLOTS = [('6,1', '1'), ('6,3', '3'), ('6,4', '4')]


def run_task(benchmark, task, out, cuda_id, egl_id, n_queries, logdir):
    logdir = Path(logdir)
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = cuda_id
    env['MUJOCO_EGL_DEVICE_ID'] = egl_id
    # Stage 1: pick pairs if needed (must finish before donor list exists).
    td = Path(out) / benchmark / task
    if not (td / 'recommended_pairs.json').exists():
        with open(logdir / f'{benchmark}_{task[:40]}_pick.log', 'w') as lg:
            r = subprocess.call(
                [PY, str(HERE / 'pick_pairs.py'), '--benchmark', benchmark,
                 '--task', task, '--n-donors', '3',
                 '--n-queries', str(n_queries * 2), '--out', out],
                stdout=lg, stderr=subprocess.STDOUT, env=env)
        if r != 0:
            return (benchmark, task, 'pick_pairs_failed')
    rec = json.loads((td / 'recommended_pairs.json').read_text())
    donor_dir = td / 'donors'
    missing = [d for d in rec['donors']
               if not (donor_dir / f'demo_{d:02d}.npz').exists()]
    if missing:
        with open(logdir / f'{benchmark}_{task[:40]}_extract.log', 'w') as lg:
            r = subprocess.call(
                [PY, str(HERE / 'extract_donor.py'), '--benchmark', benchmark,
                 '--task', task, '--demos', *map(str, missing), '--out', out],
                stdout=lg, stderr=subprocess.STDOUT, env=env)
        if r != 0:
            return (benchmark, task, 'extract_failed')
    queries = rec['queries'][: n_queries * 2]
    with open(logdir / f'{benchmark}_{task[:40]}_run.log', 'w') as lg:
        r = subprocess.call(
            [PY, str(HERE / 'run_e0.py'), '--benchmark', benchmark,
             '--task', task, '--donors', *map(str, rec['donors']),
             '--queries', *map(str, queries), '--out', out],
            stdout=lg, stderr=subprocess.STDOUT, env=env)
    return (benchmark, task, 'done' if r == 0 else f'run_rc{r}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--benchmarks', nargs='+', default=L.BENCHMARKS)
    ap.add_argument('--tasks', nargs='*', default=None)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--gpus', nargs='+', default=None,
                    help='physical EGL device ids (must stay in '
                    'CUDA_VISIBLE_DEVICES string)')
    ap.add_argument('--n-queries', type=int, default=N_QUERIES)
    ap.add_argument('--out', default=str(HERE / 'outputs' / 'e0'))
    args = ap.parse_args()

    all_tasks = []
    for bm in args.benchmarks:
        names = L.T.task_names(bm)
        if args.tasks:
            names = [t for t in names if t in args.tasks]
        all_tasks += [(bm, t) for t in names]
    logdir = Path(args.out) / '_logs'
    logdir.mkdir(parents=True, exist_ok=True)

    slots = ([('6,%s' % g, g) for g in args.gpus]
             if args.gpus else GPU_SLOTS)
    pending = list(all_tasks)
    running = {}   # proc -> (benchmark, task, gpu_idx)
    results = []
    while pending or running:
        while pending and len(running) < args.workers:
            bm, task = pending.pop(0)
            cuda_id, egl_id = slots[len(running) % len(slots)]
            # run stages sequentially inside one shell so one proc = one task
            cmd = (f'{sys.executable} -c "import sys; sys.path.insert(0,'
                   f'\'{HERE}\'); from bpp_e0_all import run_task; import json;'
                   f' print(run_task(\'{bm}\',\'{task}\',\'{args.out}\','
                   f'\'{cuda_id}\',\'{egl_id}\','
                   f'{args.n_queries},\'{logdir}\'))"')
            log = open(logdir / f'{bm}_{task[:40]}_drv.log', 'w')
            p = subprocess.Popen(cmd, shell=True, stdout=log,
                                 stderr=subprocess.STDOUT)
            running[p] = (bm, task, egl_id)
        done = [p for p in running if p.poll() is not None]
        for p in done:
            bm, task, egl_id = running.pop(p)
            results.append((bm, task, p.returncode))
            print(f'[{bm}] {task[:55]:55s} rc={p.returncode}', flush=True)
        if not done:
            import time
            time.sleep(10)
    print('ALL_DONE', results, flush=True)


if __name__ == '__main__':
    main()
