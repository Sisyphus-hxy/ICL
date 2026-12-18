"""Paired closed-loop evaluation of the native E4 chunk policy on official Chain layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import ctypes
from functools import partial
import hashlib
import multiprocessing
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from e2.common import read, sha, table, write
from .archives import CATALOG, OUT, TEST
from .cache import SIGNATURE, SPATIAL_ROOT
from .eval_chain import DEFAULT_PROMPT_SLOTS, HORIZON, N_QUERIES, WARMUP, paths
from .live_model import CHUNK, EXECUTE
from .live_rollout import chunk_camera_names, chunk_planner, run_trial
from .simplified_eval import OUTPUT as BASELINE
from .simplified_model import CHUNK_RUNS

CHECKPOINT = SPATIAL_ROOT / 'training/simplified_chunk16/stage2/best.pt'
OUTPUT = SPATIAL_ROOT / 'evaluation/simplified_chunk16/liberogen_goal_chain'


def rollout_group(job, *, device='cpu'):
    task, donor, checkpoint, output, digest = job
    folder = output / task
    prompt = folder / 'prompts' / f'demo_{donor}.npy'
    if not prompt.exists():
        prompt = OUTPUT / task / 'prompts' / prompt.name
    feature_sha = sha(prompt)
    if read(prompt.with_suffix('.json')) != dict(recipe=SIGNATURE, task=task, donor=donor, sha256=feature_sha):
        raise ValueError(f'Incompatible prompt {prompt}')
    ck = torch.load(checkpoint, weights_only=True, map_location='cpu', mmap=True)
    policy = chunk_planner(ck, torch.from_numpy(np.load(prompt, allow_pickle=False)).float()[None],
                           device=device)
    del ck['model']
    _, init, archive = paths(task)
    states = torch.load(init, weights_only=False, map_location='cpu')
    with h5py.File(archive) as f:
        duration = len(f[f'data/demo_{donor}/obs/agentview_rgb'])
    with np.load(BASELINE / task / 'queries.npz', allow_pickle=False) as ref:
        warm_states = ref['warm_states']
    if len(states) != N_QUERIES or len(warm_states) != N_QUERIES:
        raise ValueError(f'Unexpected query inventory for {task}')

    rows = []
    budget = min(HORIZON, duration)
    for layout in range(donor, N_QUERIES, DEFAULT_PROMPT_SLOTS):
        leaf = Path(task) / f'layout_{layout:02d}'
        old = read(BASELINE / leaf / 'simplified.json')
        init_sha = hashlib.sha256(np.asarray(states[layout]).tobytes()).hexdigest()
        if (old['task'] != task or old['layout'] != layout or old['donor'] != f'demo_{donor}'
                or old['init_sha256'] != init_sha or old['donor_rgb_frames'] != duration
                or not 0 < old['steps'] <= budget or (not old['success'] and old['steps'] != budget)):
            raise ValueError(f'Mismatched baseline for {leaf}')
        path = output / leaf / 'result.json'
        if path.exists():
            result = read(path)
        else:
            result = run_trial(policy, task, layout, HORIZON, native_chunk=True,
                               camera_names=chunk_camera_names(ck['config']['experiment']),
                               expected_warm_state=warm_states[layout])
            result.update(donor=donor, checkpoint_sha256=digest, prompt_sha256=feature_sha,
                          init_sha256=init_sha)
            write(path, result)
        steps, success = result['steps'], result['success']
        if (result['task'] != task or result['layout'] != layout or result['donor'] != donor
                or result['prompt_sha256'] != feature_sha or result['checkpoint_sha256'] != digest
                or result.get('init_sha256', init_sha) != init_sha or not 0 <= steps <= HORIZON
                or (not success and steps != HORIZON) or result['replan_steps'] != list(range(0, steps, EXECUTE))):
            raise ValueError(f'Invalid rollout record at {path}')
        rows.append(dict(name=str(leaf / 'result'), task=task, layout=layout, donor=donor, steps=steps,
                         success=success, matched_budget=budget, matched_success=success and steps <= budget,
                         old_steps=old['steps'], old_success=old['success']))
    print(f'{task} demo_{donor}: {sum(r["success"] for r in rows)}/{len(rows)}', flush=True)
    return rows


def score(rows):
    return dict(trials=len(rows), successes=sum(r['success'] for r in rows),
                matched_successes=sum(r['matched_success'] for r in rows),
                old_successes=sum(r['old_success'] for r in rows),
                matched_new_only=sum(r['matched_success'] and not r['old_success'] for r in rows),
                matched_old_only=sum(r['old_success'] and not r['matched_success'] for r in rows))


def egl_devices_by_cuda():
    from mujoco.egl import egl_ext as egl

    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int,
                            ctypes.POINTER(ctypes.c_ssize_t))(egl.eglGetProcAddress('eglQueryDeviceAttribEXT'))
    devices = {}
    for index, handle in enumerate(egl.eglQueryDevicesEXT()):
        ordinal = ctypes.c_ssize_t()
        if query(handle, 0x323A, ctypes.byref(ordinal)):  # EGL_CUDA_DEVICE_NV
            devices[ordinal.value] = index
    return devices


def init_gpu_worker(cuda_device, egl_device):
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(egl_device)
    torch.set_num_threads(1)
    torch.cuda.set_device(cuda_device)


def run_groups(jobs, workers, gpus):
    if not gpus:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            return [r for group in pool.map(rollout_group, jobs) for r in group]

    if torch.cuda.device_count() != gpus:
        raise ValueError(f'Expected {gpus} visible CUDA devices, found {torch.cuda.device_count()}')
    egl_devices = egl_devices_by_cuda()
    context = multiprocessing.get_context('spawn')
    with ExitStack() as stack:
        groups = []
        for device in range(gpus):
            shard = jobs[device::gpus]
            renderer = egl_devices[device]
            print(f'CUDA {device}, EGL {renderer}: {len(shard)} prompt groups', flush=True)
            pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=workers // gpus, mp_context=context, initializer=init_gpu_worker,
                initargs=(device, renderer)))
            groups.append(pool.map(partial(rollout_group, device=f'cuda:{device}'), shard))
        return [row for shard in groups for group in shard for row in group]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--gpus', type=int, default=0, help='Run policy inference and EGL on these allocated GPUs')
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.workers < 1 or args.gpus < 0 or (args.gpus and args.workers % args.gpus):
        parser.error('Specify a positive worker count divisible by the GPU count')
    torch.set_num_threads(1)
    tasks = sorted(read(OUT / 'data_summary.json')['official_test_tasks'])
    old = read(BASELINE / 'config.json')
    old_scores = read(BASELINE / 'test_summary.json')
    task_meta = {t: dict(bddl_sha256=sha(paths(t)[0]), init_sha256=sha(paths(t)[1]),
                         archive_sha256=CATALOG['files'][f'{TEST}/{paths(t)[2].name}'][1]) for t in tasks}
    common = dict(split=TEST, queries_per_task=N_QUERIES, prompt_slots=DEFAULT_PROMPT_SLOTS,
                  prompt_assignment='query_index % 10', jepa_recipe=SIGNATURE, reset_seed=7, warmup=WARMUP,
                  max_steps=HORIZON, control_hz=20, tasks=task_meta)
    if (len(tasks) != 10 or any(old[k] != v for k, v in common.items())
            or old_scores['checkpoint_sha256'] != old['checkpoint_sha256']):
        raise ValueError('Baseline split, prompt assignment, checkpoint or simulator protocol changed')
    digest = sha(args.checkpoint)
    selected = read(args.checkpoint.parent / 'offline_validation.json')
    if selected['checkpoint_sha256'] != digest:
        raise ValueError('Expected the offline-validated best checkpoint')
    run_name = CHUNK_RUNS[selected['config']['experiment']]
    args.output = args.output or SPATIAL_ROOT / 'evaluation' / run_name / 'liberogen_goal_chain'
    manifest = dict(**common, checkpoint_sha256=digest, epoch=selected['epoch'], action_horizon=CHUNK,
                    execution_horizon=EXECUTE, baseline_checkpoint_sha256=old['checkpoint_sha256'],
                    matched_budget='min(donor RGB frames, max_steps)')
    if args.gpus:
        manifest['policy_inference'] = 'cuda_fp32'
    config = args.output / 'config.json'
    if config.is_file() and read(config) != manifest:
        raise ValueError(f'Configuration changed at {config}')
    write(config, manifest)
    jobs = [(t, d, args.checkpoint, args.output, digest) for d in range(DEFAULT_PROMPT_SLOTS) for t in tasks]
    rows = run_groups(jobs, args.workers, args.gpus)
    rows.sort(key=lambda r: (r['task'], r['layout']))
    if len({(r['task'], r['layout']) for r in rows}) != len(tasks) * N_QUERIES:
        raise ValueError('Incomplete set of official layouts')
    counts = score(rows)
    by_task = {t: score([r for r in rows if r['task'] == t]) for t in tasks}
    if any(by_task[t]['old_successes'] != old_scores['by_task'][t]['successes'] for t in tasks):
        raise ValueError('Baseline per-task counts did not reproduce')
    table(args.output / 'rollout_results.csv', rows)
    write(args.output / 'test_summary.json', dict(**counts, by_task=by_task, checkpoint_sha256=digest,
          success_rate=counts['successes']/len(rows), matched_success_rate=counts['matched_successes']/len(rows),
          old_success_rate=counts['old_successes']/len(rows)))
    print('Final Chain scores', counts, flush=True)


if __name__ == '__main__':
    main()
