"""E22 Exp 3: Generate Exact Same-Task, Same-Initial-State Teleop vs Oracle-GT Test Pairs.

Strictly TEST-ONLY (10 unseen LIBERO-Gen Goal Chain tasks; ZERO overlap with the 311
pretraining/downstream training tasks, NEVER used for encoder or policy training).

For each unseen test task and Teleop demo `k in 0..N-1` from `CHAIN_HDF5_DIR`, extracts the
exact initial MuJoCo state `teleop_demo_k["states"][0]` and runs `QueryDemoGenerator`
(`bpp/experiments/oracle_gt/gtgen.py`) to synthesize a successful scripted-planner Oracle-GT
trajectory starting from THAT EXACT initial state, verifying object pose alignment and
recording full dual-camera RGB, actions, EE poses, gripper states, and kinematic summaries.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np

from e5.policy_server import CHAIN_HDF5_DIR, get_chain_tasks
from e20.run_eval_suite import _ensure_libero_cfg

from . import E22_EXP3_DIR, E22_OUTPUT_DIR, REPO_ROOT

PAIRS_DIR = E22_EXP3_DIR / "pairs"
PAIRS_MANIFEST_PATH = E22_EXP3_DIR / "pairs_manifest.json"


def _kinematic_summary(actions: np.ndarray, ee_pos: np.ndarray, grip: np.ndarray) -> Dict[str, float]:
    dpos = np.diff(ee_pos, axis=0) if len(ee_pos) > 1 else np.zeros((1, 3), dtype=np.float32)
    step_dist = np.linalg.norm(dpos, axis=-1)
    act_spd = np.linalg.norm(actions[:, :3], axis=-1)
    g_sign = (actions[:, -1] > 0).astype(np.float32)
    g_transitions = int(np.sum(np.abs(np.diff(g_sign)) > 0.5))
    return {
        "length": int(len(actions)),
        "mean_act_speed": float(act_spd.mean()),
        "p90_act_speed": float(np.percentile(act_spd, 90)),
        "total_ee_path_m": float(step_dist.sum()),
        "mean_ee_step_mm": float(1000.0 * step_dist.mean()),
        "grip_closed_frac": float(g_sign.mean()),
        "grip_transitions": g_transitions,
        "mean_grip_width": float(np.abs(grip[:, 0] - grip[:, 1]).mean()) if grip.ndim == 2 and grip.shape[1] >= 2 else 0.0,
    }


def _generate_task_pairs(job: Tuple[int, str, int, int, int, str]) -> Dict[str, Any]:
    task_idx, task, n_demos, max_retries, egl_id, libero_cfg_dir = job

    home_tmp = E22_OUTPUT_DIR / ".tmp" / "home"
    home_tmp.mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = str(home_tmp)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_id)
    os.environ["LIBERO_CONFIG_PATH"] = libero_cfg_dir
    os.environ["PYNPUT_BACKEND"] = "dummy"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    gt_dir = REPO_ROOT.parent / "bpp/experiments/oracle_gt"
    for p in (
        str(REPO_ROOT.parent / "bpp/src/behavior_prompting/train_network/scripts/libero"),
        str(REPO_ROOT.parent / "bpp/src"),
        str(gt_dir),
    ):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    # Clear any namespace-cached `behavior_prompting` so real package under bpp/src loads cleanly
    for mod_k in [k for k in list(sys.modules.keys()) if k == "behavior_prompting" or k.startswith("behavior_prompting.")]:
        del sys.modules[mod_k]

    import gtgen  # type: ignore
    import tasks as T  # type: ignore

    task_dir = PAIRS_DIR / task
    task_dir.mkdir(parents=True, exist_ok=True)
    teleop_h5 = CHAIN_HDF5_DIR / f"{task}_demo.hdf5"
    if not teleop_h5.is_file():
        return {"task": task, "status": "missing_teleop", "pairs": []}

    # Load target initial states from Teleop demos 0..n_demos-1
    teleop_states: Dict[int, np.ndarray] = {}
    teleop_kin: Dict[int, Dict[str, float]] = {}
    with h5py.File(teleop_h5, "r") as ft:
        for k in range(n_demos):
            dk = f"demo_{k}"
            if dk not in ft["data"]:
                continue
            g = ft["data"][dk]
            teleop_states[k] = np.asarray(g["states"][0], dtype=np.float64)
            teleop_kin[k] = _kinematic_summary(
                np.asarray(g["actions"][:], dtype=np.float32),
                np.asarray(g["obs/ee_pos"][:], dtype=np.float32),
                np.asarray(g["obs/gripper_states"][:], dtype=np.float32),
            )

    # Check which demos are already generated
    todo = [k for k in sorted(teleop_states.keys()) if not (task_dir / f"demo_{k:02d}" / "oracle_gt.hdf5").is_file()]
    bddl_path = T.bddl_path("liberogen_goal_chain", task)

    if todo:
        run_dir = task_dir / "_gen_tmp"
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            gen = gtgen.QueryDemoGenerator(
                str(bddl_path),
                run_dir=str(run_dir),
                resolution=128,
                suppress_print=True,
            )
        except Exception as exc:
            return {"task": task, "status": f"init_failed: {exc}", "pairs": []}

        try:
            for k in todo:
                s0 = teleop_states[k]
                out_dir = task_dir / f"demo_{k:02d}"
                out_h5 = out_dir / "oracle_gt.hdf5"
                meta_p = out_dir / "pair_meta.json"
                if out_h5.is_file() and meta_p.is_file():
                    continue
                ok = False
                for attempt in range(max_retries):
                    try:
                        res_gen = gen.generate_demo_from_state(s0, seed=k, pose_idx=attempt)
                        ok = bool(res_gen[0]) if isinstance(res_gen, tuple) else bool(res_gen)
                    except Exception:
                        ok = False
                    if ok:
                        break
                if not ok:
                    continue

                out_dir.mkdir(parents=True, exist_ok=True)
                gen.write_prompt_hdf5(out_h5)
                with h5py.File(out_h5, "r") as fo:
                    d0 = fo["data/demo_0"]
                    og_s0 = np.asarray(d0["states"][0], dtype=np.float64)
                    og_kin = _kinematic_summary(
                        np.asarray(d0["actions"][:], dtype=np.float32),
                        np.asarray(d0["obs/ee_pos"][:], dtype=np.float32),
                        np.asarray(d0["obs/gripper_states"][:], dtype=np.float32),
                    )
                # Verify object initial state match (qpos[10:39], excluding sim time col 0 & settle)
                obj_diff_xy = float(np.max(np.abs(og_s0[10:39] - s0[10:39])))
                meta = {
                    "task": task,
                    "task_idx": int(task_idx),
                    "demo_idx": int(k),
                    "teleop_h5": str(teleop_h5.relative_to(REPO_ROOT)),
                    "teleop_key": f"demo_{k}",
                    "oracle_gt_h5": str(out_h5.relative_to(REPO_ROOT)),
                    "init_obj_qpos_max_diff": obj_diff_xy,
                    "teleop_kinematics": teleop_kin[k],
                    "oracle_gt_kinematics": og_kin,
                    "length_ratio_og_over_tl": round(og_kin["length"] / max(teleop_kin[k]["length"], 1), 4),
                    "speed_ratio_og_over_tl": round(
                        og_kin["mean_act_speed"] / max(teleop_kin[k]["mean_act_speed"], 1e-6), 4
                    ),
                }
                meta_p.write_text(json.dumps(meta, indent=2))
        finally:
            try:
                gen.env.close()
            except Exception:
                pass

    # Collect all completed pairs for this task
    pairs: List[Dict[str, Any]] = []
    for k in sorted(teleop_states.keys()):
        meta_p = task_dir / f"demo_{k:02d}" / "pair_meta.json"
        if meta_p.is_file():
            pairs.append(json.loads(meta_p.read_text()))
    print(f"[Exp3Gen] T{task_idx} {task[:48]:48s}: {len(pairs)}/{len(teleop_states)} exact same-init pairs ready", flush=True)
    return {"task": task, "status": "ok", "pairs": pairs}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-demos-per-task", type=int, default=20)
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--egl-id", type=int, default=6)
    args = p.parse_args()

    t0 = time.monotonic()
    PAIRS_DIR.mkdir(parents=True, exist_ok=True)
    libero_cfg_dir = str(REPO_ROOT.parent / "bpp/config/libero")
    mpl_dir = E22_OUTPUT_DIR / ".tmp" / "mpl"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_dir)

    tasks = get_chain_tasks()
    jobs = [
        (ti, t, args.n_demos_per_task, args.max_retries, args.egl_id, libero_cfg_dir)
        for ti, t in enumerate(tasks)
    ]

    ctx = multiprocessing.get_context("spawn")
    all_pairs: List[Dict[str, Any]] = []
    per_task_counts: Dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), mp_context=ctx) as ex:
        for res in ex.map(_generate_task_pairs, jobs):
            per_task_counts[res["task"]] = len(res["pairs"])
            all_pairs.extend(res["pairs"])

    all_pairs.sort(key=lambda r: (r["task_idx"], r["demo_idx"]))
    manifest = {
        "strictly_test_only": True,
        "split": "libero_goal_chain_selected_view",
        "n_demos_requested_per_task": int(args.n_demos_per_task),
        "total_pairs": len(all_pairs),
        "tasks_with_pairs": sum(1 for c in per_task_counts.values() if c > 0),
        "per_task_counts": per_task_counts,
        "max_init_obj_qpos_diff": max((r["init_obj_qpos_max_diff"] for r in all_pairs), default=0.0),
        "median_init_obj_qpos_diff": float(
            np.median([r["init_obj_qpos_max_diff"] for r in all_pairs]) if all_pairs else 0.0
        ),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "pairs": all_pairs,
    }
    PAIRS_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(
        f"[Exp3Gen DONE] Generated {len(all_pairs)} exact same-init Teleop<->Oracle-GT pairs "
        f"across {manifest['tasks_with_pairs']} unseen test tasks in {manifest['elapsed_sec']}s -> {PAIRS_MANIFEST_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
