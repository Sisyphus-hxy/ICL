"""E0 shared helpers for the BPP-LIBERO-Gen side.

Env creation and the reset convention mirror ``oracle_gt/replay.py`` so the
arms start from exactly the states frozen BPP was evaluated on. Pose readers
reuse the upstream ``generate_demonstrations`` accessors (body + site aware).
The geometric transfer itself lives in the repo-shared pure-numpy core
``contextflow_probe/e0/ocbt_core.py``.
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
os.environ.setdefault('PYNPUT_BACKEND', 'dummy')
os.environ.setdefault('OMP_NUM_THREADS', '4')

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
BPP_ROOT = HERE.parents[1]
ICL_ROOT = BPP_ROOT.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BPP_ROOT / 'experiments' / 'oracle_gt'))
sys.path.insert(0, str(BPP_ROOT / 'src'))
sys.path.insert(0, str(ICL_ROOT / 'contextflow_probe' / 'e0'))
sys.path.insert(0, str(BPP_ROOT /
    'src/behavior_prompting/train_network/scripts/libero'))

os.environ.setdefault('LIBERO_CONFIG_PATH', str(BPP_ROOT / 'config/libero'))

import tasks as T                                            # noqa: E402
import ocbt_core as oc                                       # noqa: E402
from behavior_prompting.train_network.env.libero.env_wrapper \
    import ControlEnvForRunner                              # noqa: E402
from generate_demonstrations import (
    get_object_pose, get_robot_poses_at_current_state,
    set_sim_state_from_flattened_with_update)               # noqa: E402

BENCHMARKS = list(T.BENCHMARKS.keys())
N_QUERIES = T.N_QUERIES

import yaml                                                  # noqa: E402


def make_env(bddl):
    """Same env as oracle_gt replay (camera obs required by the wrapper)."""
    return ControlEnvForRunner(str(bddl), camera_heights=128, camera_widths=128,
                               control_delta=True, use_camera_obs=True,
                               has_offscreen_renderer=True, ignore_done=True,
                               hard_reset=False)


def reset_to_state(w, state):
    """Canonical reset used by oracle_gt replay/evaluate."""
    w.register_init_state(None)
    w.seed(7)
    w.reset()
    w.register_init_state(np.asarray(state))
    w.reset()
    e = w.env
    e.robots[0].controller.update(force=True)
    e.robots[0].controller.reset_goal()
    e.robots[0].gripper.current_action = np.zeros(2)


def eef_pose(e):
    """Current EEF pose (pos3, quat4 xyzw) via upstream accessor."""
    return np.asarray(get_robot_poses_at_current_state(e), dtype=float)


def body_pose(e, name):
    """Pose of body or site name; None if unresolvable."""
    try:
        return np.asarray(get_object_pose(e, name), dtype=float)
    except Exception:
        return None


def all_body_poses(e, names):
    return np.stack([body_pose(e, n) for n in names])


def frame_body(e, frame):
    """Canonical body a segment frame is anchored to (site -> parent body)."""
    if frame in e.obj_body_id:
        return frame
    info = e.object_sites_dict.get(frame)
    if info is not None:
        parent = getattr(info, 'parent_name', None)
        if parent in e.obj_body_id:
            return parent
    return None


def movable_names(e):
    return list(e.objects_dict.keys())


def contact_pairs(e):
    pairs = []
    data = e.sim.data
    for i in range(data.ncon):
        c = data.contact[i]
        try:
            g1 = e.sim.model.geom_id2name(c.geom1) or f"geom{c.geom1}"
            g2 = e.sim.model.geom_id2name(c.geom2) or f"geom{c.geom2}"
        except Exception:
            g1, g2 = f"geom{c.geom1}", f"geom{c.geom2}"
        pairs.append((g1, g2))
    return pairs


def check_success(e):
    try:
        return bool(e._check_success())
    except Exception:
        return False


# ------------------------------------------------------------- task metadata


def task_metadata(benchmark):
    path = (T.bddl_root() / T.split_of(benchmark) / 'task_metadata.yaml')
    return yaml.safe_load(path.read_text())


def anchor_hints(benchmark, task):
    """manipulated -> placement anchor from task_metadata execution_steps."""
    md = task_metadata(benchmark)
    hints = {}
    steps = md['tasks'][task]['execution_steps']
    for i, s in enumerate(steps):
        parts = s.split()
        if parts[0] == 'Place' and len(parts) >= 3:
            hints[parts[1]] = parts[2]
        elif parts[0] in ('TurnOn', 'Open', 'Close') and i + 1 < len(steps):
            # Object acted on by fixture stage; next Place re-anchors later.
            hints.setdefault(parts[1], parts[1])
    return hints


# ------------------------------------------------------------- donor extract


def axis_angle_to_quat(aa):
    """(N,3) axis-angle -> (N,4) xyzw quats."""
    aa = np.asarray(aa, dtype=float)
    ang = np.linalg.norm(aa, axis=-1, keepdims=True)
    ax = np.divide(aa, ang, out=np.zeros_like(aa), where=ang > 1e-12)
    q = np.concatenate([ax * np.sin(ang / 2), np.cos(ang / 2)], axis=-1)
    return q


def extract_donor(w, benchmark, task, demo_idx):
    """Donor dict from the unseen hdf5: eef poses, actions, per-step body poses.

    ``states[k]`` is the pre-action sim state of step k; post-action object
    poses for step k are read after restoring ``states[k+1]`` (last step uses
    its own pre-action state — off by one step, negligible).
    """
    e = w.env
    names = list(e.obj_body_id.keys())
    with h5py.File(T.unseen_hdf5(benchmark, task), 'r') as f:
        d = f[f'data/demo_{demo_idx}']
        actions = np.asarray(d['actions'], dtype=float)
        states = np.asarray(d['states'])
        ee_pos = np.asarray(d['obs/ee_pos'])
        ee_ori = np.asarray(d['obs/ee_ori'])
        dones = np.asarray(d['dones'])
    eef_quat = axis_angle_to_quat(ee_ori)
    eef_poses = np.concatenate([ee_pos, eef_quat], axis=-1)
    Tn = len(actions)
    obj_poses = np.empty((Tn, len(names), 7))
    for k in range(Tn):
        set_sim_state_from_flattened_with_update(e, states[min(k + 1, Tn - 1)])
        obj_poses[k] = all_body_poses(e, names)
    # Init-state object poses (the donor's own layout).
    set_sim_state_from_flattened_with_update(e, states[0])
    init_poses = all_body_poses(e, names)
    return {
        'eef_poses': eef_poses,
        'obj_poses': obj_poses,
        'init_obj_poses': init_poses,
        'actions': actions,
        'grip_cmd': actions[:, 6],
        'states': states,
        'body_names': np.asarray(names),
        'dones': dones,
        'success': bool(dones[-1]) if len(dones) else False,
    }


def layout_shift(w, state_a, state_b, names):
    """Per-body pose change between two flattened sim states."""
    e = w.env
    set_sim_state_from_flattened_with_update(e, np.asarray(state_a))
    pa = all_body_poses(e, names)
    set_sim_state_from_flattened_with_update(e, np.asarray(state_b))
    pb = all_body_poses(e, names)
    dpos = np.linalg.norm(pb[:, :3] - pa[:, :3], axis=-1)
    drot = np.array([oc.quat_distance(pb[i, 3:7], pa[i, 3:7])
                     for i in range(len(names))])
    return {n: {'dpos': float(dpos[i]), 'drot': float(drot[i])}
            for i, n in enumerate(names)}
