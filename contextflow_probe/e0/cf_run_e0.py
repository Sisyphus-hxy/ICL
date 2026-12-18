"""Run E0 arms for one ContextFlow LIBERO task.

Arms:
  same_replay      donor actions replayed open-loop from donor init (sanity)
  same_track       object-centric transfer machinery, donor layout (Δ≈I)
  cross_raw        donor actions replayed open-loop from a query init
  cross_transfer   object-centric SE(3) transfer tracked closed-loop, query init

Usage:
    PYTHONPATH=. python cf_run_e0.py \
        --suite libero_spatial --task-id 3 \
        --donors 3:1357 9:1554 --queries 5 12 24 31 \
        --out outputs/e0/cf
"""

import argparse
import csv
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import cf_libero as cf                                       # noqa: E402
import ocbt_core as oc                                       # noqa: E402

ARMS = ("same_replay", "same_track", "cross_raw", "cross_transfer")
TRACK_ARMS = ("same_track", "cross_transfer")
REPLAY_ARMS = ("same_replay", "cross_raw")


def load_donor(donor_dir, init_idx, ep):
    d = np.load(donor_dir / f"d{init_idx:02d}_ep{ep}.npz", allow_pickle=True)
    return {k: d[k] for k in d.files}


def run_episode(env, arm, donor, init_state, movable, hints,
                max_steps, log_contacts=True, fixed_target=None):
    """Execute one arm; return (rows, contacts, stats)."""
    e = env.env
    donor_eef = np.asarray(donor["eef_poses"])
    T = len(donor_eef)
    grip = np.asarray(donor["grip_cmd"])

    # Segment the donor trajectory once per episode (transfer arms).
    if arm in TRACK_ARMS:
        seg = oc.segment_donor(
            donor_eef, donor["obj_poses"], [str(n) for n in donor["body_names"]],
            movable, grip, anchor_hints=hints)
        segments = seg["segments"]
        des = donor_eef.copy()
        if fixed_target is not None:
            des, grip = fixed_target
            if des.shape != (T, 7) or grip.shape != (T,):
                raise ValueError("Expected decoded poses and gripper at donor cadence")
        filled = [fixed_target is not None] * len(segments)
        tracker = oc.PoseTracker(des, grip, segments)
        names = [str(n) for n in donor["body_names"]]
    else:
        segments, tracker = [], None
        filled = []

    obs = cf.reset_to_init(env, init_state)
    rows, contacts = [], []
    names_all = [str(n) for n in e.obj_body_id.keys()]
    live_obj = [cf.all_body_poses(e, names_all)]
    success, done_step = False, -1
    err_pos, err_rot = [], []
    close_errs, open_errs = [], []
    win_idx = [w["window"] for w in seg["windows"]] if arm in TRACK_ARMS else \
        [w for w in oc.detect_windows(grip)]
    close_steps = {w[0] for w in win_idx}
    open_steps = {w[1] - 1 for w in win_idx}
    FILL_AHEAD = tracker.progress_window + tracker.lookahead + 8 \
        if arm in TRACK_ARMS else 0
    tail = 0

    for step in range(max_steps):
        if arm in TRACK_ARMS:
            # Anchor-fill every segment within the tracker's read horizon
            # using the query scene's *current* oracle poses.
            for k, (t0, t1, frame) in enumerate(segments):
                if filled[k] or t0 > tracker.j + FILL_AHEAD:
                    continue
                fb = "world" if frame == "world" else cf.frame_body(e, frame)
                if fb is None or fb == "world":
                    des[t0:t1] = donor_eef[t0:t1]
                else:
                    a_demo = donor["obj_poses"][t0, names.index(fb)]
                    a_live = cf.body_pose(e, fb)
                    delta = oc.anchor_delta(a_live, a_demo) \
                        if a_live is not None else None
                    des[t0:t1] = oc.transform_poses(donor_eef[t0:t1], delta)
                filled[k] = True
            cur = cf.eef_pose(obs)
            action, j = tracker.step(cur)
        else:
            j = min(step, T - 1)
            action = np.asarray(donor["actions"][step]) if step < T else \
                np.asarray(cf.LIBERO_DUMMY_ACTION)
        obs, _, done, _ = env.step(np.asarray(action, dtype=float))
        eef_now = cf.eef_pose(obs)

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
            ps = cf.contact_pairs(e)
            if ps:
                contacts.append({"step": step, "pairs": [list(p) for p in ps]})
        s = bool(done) or cf.check_success(env)
        rows.append([step, j, float(action[6]), *eef_now, *ref, pe, re, int(s)])
        live_obj.append(cf.all_body_poses(e, names_all))
        if s and not success:
            success, done_step = True, step
        if done:
            break
        if arm in TRACK_ARMS and tracker.done:
            tail += 1
            if tail >= 6:
                break
        if arm in REPLAY_ARMS and step >= T - 1 + 6:
            break
    stats = {
        "success": bool(success), "done_step": int(done_step),
        "n_steps": len(rows),
        "track_pos_mean": float(np.mean(err_pos)),
        "track_pos_max": float(np.max(err_pos)),
        "track_rot_mean": float(np.mean(err_rot)),
        "track_rot_max": float(np.max(err_rot)),
        "close_pos_err_mean": float(np.mean(close_errs)) if close_errs else None,
        "open_pos_err_mean": float(np.mean(open_errs)) if open_errs else None,
        "segments": [[int(a), int(b), str(f)] for a, b, f in segments],
        "windows": [
            {"window": [int(x) for x in w["window"]],
             "manipulated": w["manipulated"], "anchor": w["anchor"],
             "split": w["split"]}
            for w in (seg["windows"] if arm in TRACK_ARMS else
                      [{"window": list(w), "manipulated": None, "anchor": None,
                        "split": None} for w in oc.detect_windows(grip)])],
    }
    return rows, contacts, stats, np.asarray(live_obj), names_all


CSV_HEADER = ["step", "des_idx", "grip_cmd", "eef_x", "eef_y", "eef_z",
              "eef_qx", "eef_qy", "eef_qz", "eef_qw", "des_x", "des_y",
              "des_z", "des_qx", "des_qy", "des_qz", "des_qw",
              "pos_err", "rot_err", "success"]


def save_run(run_dir, name, rows, contacts, stats, live_obj, names_all):
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / f"{name}_trajectory.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        w.writerows(rows)
    (run_dir / f"{name}_contacts.json").write_text(json.dumps(contacts))
    np.savez(run_dir / f"{name}_objects.npz",
             obj_poses=live_obj, body_names=np.asarray(names_all))
    (run_dir / f"{name}_result.json").write_text(json.dumps(stats, indent=2))


def run_task(suite_name, task_id, donor_specs, query_inits, arms, out_root,
             seed=7, max_steps=None, force=False):
    env, task, suite, inits, desc = cf.make_env(suite_name, task_id, seed=seed)
    slug = cf.task_slug(desc)
    e = env.env
    movable = cf.movable_names(e)
    hints = cf.anchor_hints(e)
    donor_dir = pathlib.Path(out_root) / suite_name / slug / "donors"
    task_dir = pathlib.Path(out_root) / suite_name / slug
    if max_steps is None:
        max_steps = cf.MAX_STEPS[suite_name]
    results = []
    for d_init, d_ep in donor_specs:
        donor = load_donor(donor_dir, d_init, d_ep)
        dtag = f"d{d_init:02d}_ep{d_ep}"
        donor_init = inits[d_init]
        for arm in arms:
            if arm.startswith("same"):
                pairs = [(None, donor_init, dtag)]
            else:
                pairs = [(q, inits[q], f"q{q:02d}_{dtag}") for q in query_inits
                         if q != d_init]
            for q_idx, init, rtag in pairs:
                name = arm
                run_dir = task_dir / rtag
                res_path = run_dir / f"{name}_result.json"
                if res_path.exists() and not force:
                    stats = json.loads(res_path.read_text())
                else:
                    ms = max(max_steps, int(3.0 * len(donor["eef_poses"])) + 120) \
                        if arm in TRACK_ARMS else max_steps
                    rows, contacts, stats, lo, na = run_episode(
                        env, arm, donor, init, movable, hints, ms)
                    save_run(run_dir, name, rows, contacts, stats, lo, na)
                rec = {"suite": suite_name, "task_id": task_id, "task": desc,
                       "arm": arm, "donor": dtag,
                       "query_init": q_idx, **stats}
                results.append(rec)
                print(f"{suite_name}/{slug[:40]} {arm:15s} {rtag:18s} "
                      f"success={stats['success']} steps={stats['n_steps']}")
                sys.stdout.flush()
    # Layout-shift magnitudes for every (donor_init, query_init) pair used.
    shifts = {}
    names = [str(n) for n in e.obj_body_id.keys()]
    done_pairs = set()
    for d_init, _ in donor_specs:
        for q in query_inits:
            if q == d_init or (d_init, q) in done_pairs:
                continue
            done_pairs.add((d_init, q))
            shifts[f"d{d_init:02d}_q{q:02d}"] = cf.layout_shift(
                env, inits[d_init], inits[q], names)
    (task_dir / "layout_shifts.json").write_text(json.dumps(shifts, indent=2))
    (task_dir / "e0_results.json").write_text(json.dumps(results, indent=2))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--task-id", type=int, required=True)
    ap.add_argument("--donors", nargs="+", required=True,
                    help="init_idx:ep_idx pairs")
    ap.add_argument("--queries", nargs="+", type=int, required=True)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--out", default="outputs/e0/cf")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    donors = [tuple(int(x) for x in s.split(":")) for s in args.donors]
    run_task(args.suite, args.task_id, donors, args.queries, args.arms,
             args.out, seed=args.seed, force=args.force)
    sys.stdout.flush()
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
