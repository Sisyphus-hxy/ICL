#!/usr/bin/env python3
"""Run E0 arms for one BPP-LIBERO-Gen task.

Arms (same protocol as the ContextFlow side):
  same_replay      donor actions replayed open-loop from the demo's own
                   recorded init state (determinism sanity)
  same_track       object-centric transfer machinery on the demo's own
                   layout (anchor delta ~= identity)
  cross_raw        donor actions replayed open-loop from a .pruned_init
                   query state (eval-equivalent start)
  cross_transfer   object-centric SE(3) transfer tracked closed-loop from
                   the same query state

Output follows the <task>/<condition>/<procedure>.* convention:
  outputs/e0/<benchmark>/<task>/donors/demo_XX.npz
  outputs/e0/<benchmark>/<task>/dXX/{same_replay,same_track}_*
  outputs/e0/<benchmark>/<task>/qYY_dXX/{cross_raw,cross_transfer}_*

Usage:
    bpp/env/bpp/bin/python experiments/e0_ocbt/run_e0.py \
        --benchmark liberogen_spatial_combination --task pick_up_... \
        --donors 0 17 33 --queries 1 5 9 13
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lib as L                                             # noqa: E402
import ocbt_core as oc                                      # noqa: E402

ARMS = ('same_replay', 'same_track', 'cross_raw', 'cross_transfer')
TRACK_ARMS = ('same_track', 'cross_transfer')
REPLAY_ARMS = ('same_replay', 'cross_raw')

CSV_HEADER = ['step', 'des_idx', 'grip_cmd', 'eef_x', 'eef_y', 'eef_z',
              'eef_qx', 'eef_qy', 'eef_qz', 'eef_qw', 'des_x', 'des_y',
              'des_z', 'des_qx', 'des_qy', 'des_qz', 'des_qw',
              'pos_err', 'rot_err', 'success']

DUMMY = np.array([0.] * 6 + [-1.])


def run_episode(w, arm, donor, start_state, movable, hints, max_steps,
                log_contacts=True, fixed_target=None, reset=None, observe=None):
    """Execute one arm from ``start_state``; return (rows, contacts, stats)."""
    e = w.env
    donor_eef = np.asarray(donor['eef_poses'])
    T = len(donor_eef)
    grip = np.asarray(donor['grip_cmd'])

    if arm in TRACK_ARMS:
        seg = oc.segment_donor(
            donor_eef, donor['obj_poses'],
            [str(n) for n in donor['body_names']], movable, grip,
            anchor_hints=hints)
        segments = seg['segments']
        des = donor_eef.copy()
        if fixed_target is not None:
            des, grip = fixed_target
            if des.shape != (T, 7) or grip.shape != (T,):
                raise ValueError("Expected decoded poses and gripper at donor cadence")
        filled = [fixed_target is not None] * len(segments)
        tracker = oc.PoseTracker(des, grip, segments)
        names = [str(n) for n in donor['body_names']]
    else:
        segments, tracker = [], None
        filled = []

    if reset is None:
        L.reset_to_state(w, start_state)
    else:
        reset()
    # Let spawned bodies settle before anything reads live poses — the
    # post-reset snapshot can otherwise be ~7 cm off the resting pose and
    # the segment-0 anchor delta absorbs the settle gap as a fake shift.
    for _ in range(10):
        e.step(DUMMY)
    rows, contacts = [], []
    names_all = [str(n) for n in e.obj_body_id.keys()]
    live_obj = [L.all_body_poses(e, names_all)]
    success, done_step = False, -1
    err_pos, err_rot = [], []
    close_errs, open_errs = [], []
    win_idx = [x['window'] for x in seg['windows']] if arm in TRACK_ARMS else \
        list(oc.detect_windows(grip))
    close_steps = {x[0] for x in win_idx}
    open_steps = {x[1] - 1 for x in win_idx}
    fill_ahead = tracker.progress_window + tracker.lookahead + 8 \
        if arm in TRACK_ARMS else 0
    tail = 0

    for step in range(max_steps):
        if arm in TRACK_ARMS:
            for k, (t0, t1, frame) in enumerate(segments):
                if filled[k] or t0 > tracker.j + fill_ahead:
                    continue
                fb = 'world' if frame == 'world' else L.frame_body(e, frame)
                if fb is None or fb == 'world':
                    des[t0:t1] = donor_eef[t0:t1]
                else:
                    a_demo = donor['obj_poses'][t0, names.index(fb)]
                    a_live = L.body_pose(e, fb)
                    delta = oc.anchor_delta(a_live, a_demo) \
                        if a_live is not None else None
                    des[t0:t1] = oc.transform_poses(donor_eef[t0:t1], delta)
                filled[k] = True
            cur = L.eef_pose(e)
            action, j = tracker.step(cur)
        else:
            j = min(step, T - 1)
            action = np.asarray(donor['actions'][step]) if step < T else DUMMY
        e.step(np.asarray(action, dtype=np.float64))
        if observe is not None:
            observe(j, e)
        eef_now = L.eef_pose(e)

        ref = des[j] if arm in TRACK_ARMS else donor_eef[min(step, T - 1)]
        pe, re = oc.pose_error(eef_now, ref)
        err_pos.append(pe)
        err_rot.append(re)
        if arm in TRACK_ARMS:
            if j in close_steps:
                close_errs.append(pe)
            if j in open_steps:
                open_errs.append(pe)
        if log_contacts:
            ps = L.contact_pairs(e)
            if ps:
                contacts.append({'step': step, 'pairs': [list(p) for p in ps]})
        s = L.check_success(e)
        rows.append([step, j, float(action[6]), *eef_now, *ref, pe, re, int(s)])
        live_obj.append(L.all_body_poses(e, names_all))
        if s and not success:
            success, done_step = True, step
        if arm in TRACK_ARMS and tracker.done:
            tail += 1
            if tail >= 6:
                break
        if arm in REPLAY_ARMS and step >= T - 1 + 6:
            break
    stats = {
        'success': bool(success), 'done_step': int(done_step),
        'n_steps': len(rows),
        'track_pos_mean': float(np.mean(err_pos)),
        'track_pos_max': float(np.max(err_pos)),
        'track_rot_mean': float(np.mean(err_rot)),
        'track_rot_max': float(np.max(err_rot)),
        'close_pos_err_mean': float(np.mean(close_errs)) if close_errs else None,
        'open_pos_err_mean': float(np.mean(open_errs)) if open_errs else None,
        'segments': [[int(a), int(b), str(f)] for a, b, f in segments],
        'windows': [
            {'window': [int(x) for x in xw['window']],
             'manipulated': xw['manipulated'], 'anchor': xw['anchor'],
             'split': xw['split']}
            for xw in (seg['windows'] if arm in TRACK_ARMS else
                       [{'window': list(x), 'manipulated': None, 'anchor': None,
                         'split': None} for x in oc.detect_windows(grip)])],
    }
    return rows, contacts, stats, np.asarray(live_obj), names_all


def save_run(run_dir, name, rows, contacts, stats, live_obj, names_all):
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / f'{name}_trajectory.csv', 'w', newline='') as f:
        wcsv = csv.writer(f)
        wcsv.writerow(CSV_HEADER)
        wcsv.writerows(rows)
    (run_dir / f'{name}_contacts.json').write_text(json.dumps(contacts))
    np.savez(run_dir / f'{name}_objects.npz',
             obj_poses=live_obj, body_names=np.asarray(names_all))
    (run_dir / f'{name}_result.json').write_text(json.dumps(stats, indent=1))


def run_task(benchmark, task, donor_ids, query_ids, arms, out_root,
             max_steps=None, force=False):
    init_states = L.T.load_init_states(benchmark, task)
    w = L.make_env(L.T.bddl_path(benchmark, task))
    movable = L.movable_names(w.env)
    hints = L.anchor_hints(benchmark, task)
    task_dir = Path(out_root) / benchmark / task
    donor_dir = task_dir / 'donors'
    results = []
    try:
        for di in donor_ids:
            d = np.load(donor_dir / f'demo_{di:02d}.npz', allow_pickle=True)
            donor = {k: d[k] for k in d.files}
            T = len(donor['eef_poses'])
            if max_steps is None:
                ms = max(300, int(3.0 * T) + 120)
            else:
                ms = max_steps
            donor_init = np.asarray(donor['states'][0])
            dtag = f'd{di:02d}'
            for arm in arms:
                pairs = ([(None, donor_init, dtag)] if arm.startswith('same')
                         else [(q, np.asarray(init_states[q]),
                                f'q{q:02d}_{dtag}') for q in query_ids])
                for q_idx, state, rtag in pairs:
                    run_dir = task_dir / rtag
                    res_path = run_dir / f'{arm}_result.json'
                    if res_path.exists() and not force:
                        stats = json.loads(res_path.read_text())
                    else:
                        rows, contacts, stats, lo, na = run_episode(
                            w, arm, donor, state, movable, hints, ms)
                        save_run(run_dir, arm, rows, contacts, stats, lo, na)
                    results.append({'benchmark': benchmark, 'task': task,
                                    'arm': arm, 'donor': dtag,
                                    'query_init': q_idx, **stats})
                    print(f'{benchmark}/{task[:44]} {arm:15s} {rtag:10s} '
                          f'success={stats["success"]} '
                          f'steps={stats["n_steps"]}', flush=True)
        # Layout-shift magnitudes for every (donor, query) pair.
        names = [str(n) for n in w.env.obj_body_id.keys()]
        shifts = {}
        for di in donor_ids:
            d = np.load(donor_dir / f'demo_{di:02d}.npz', allow_pickle=True)
            s0 = np.asarray(d['states'][0])
            for q in query_ids:
                shifts[f'd{di:02d}_q{q:02d}'] = L.layout_shift(
                    w, s0, np.asarray(init_states[q]), names)
        (task_dir / 'layout_shifts.json').write_text(json.dumps(shifts, indent=1))
        (task_dir / 'e0_results.json').write_text(json.dumps(results, indent=1))
    finally:
        w.close()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--benchmark', required=True)
    ap.add_argument('--task', required=True)
    ap.add_argument('--donors', nargs='+', type=int, required=True)
    ap.add_argument('--queries', nargs='+', type=int, required=True)
    ap.add_argument('--arms', nargs='+', default=list(ARMS), choices=ARMS)
    ap.add_argument('--out', default=str(HERE / 'outputs' / 'e0'))
    ap.add_argument('--max-steps', type=int, default=None)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    run_task(args.benchmark, args.task, args.donors, args.queries, args.arms,
             args.out, max_steps=args.max_steps, force=args.force)


if __name__ == '__main__':
    main()
