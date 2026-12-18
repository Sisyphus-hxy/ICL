"""ContextFlow-LIBERO env helpers for E0.

Wraps the stock ``OffScreenRenderEnv`` used by ``replay_gt_demos.py`` with
the oracle accessors E0 needs: body/site poses, goal-predicate anchors,
contact listing, and the reset-to-init convention (reset -> set_init_state
-> 10 dummy settle steps, seed 7). Runs fully headless with
``use_camera_obs=False``.
"""

import json
import pathlib
import sys

import numpy as np

CF_ROOT = pathlib.Path("/data2/huangxiangyun/project/icl/ContextFlow")
sys.path.insert(0, str(CF_ROOT / "src"))
sys.path.insert(0, str(CF_ROOT / "third_party" / "libero"))

from libero.libero import benchmark, get_libero_path          # noqa: E402
from libero.libero.envs import OffScreenRenderEnv              # noqa: E402

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]

# Unseen tasks used by ContextFlow eval: suite -> [task_id, ...].
UNSEEN_TASKS = {
    "libero_spatial": [3, 8],
    "libero_object": [5, 7],
    "libero_goal": [1, 8],
    "libero_10": [0, 6],
}

MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}

INIT_MAP_PATH = CF_ROOT / "logs" / "eval_results" / "gt_replay" / "init_to_episode.json"
GT_DEMO_CACHE = CF_ROOT / "data" / "libero_incontext" / "gt_demo_cache"


def task_slug(task_desc):
    return task_desc.replace(" ", "_")


def load_init_map():
    """suite -> task_desc -> {init_idx_str: ep_idx} verified-replay map."""
    return json.loads(INIT_MAP_PATH.read_text())


def make_env(suite_name, task_id, seed=7, headless=False):
    """Return (env, task, suite, init_states, task_desc)."""
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    if headless:
        from libero.libero.envs.env_wrapper import ControlEnv
        env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False,
                         has_renderer=False, has_offscreen_renderer=False)
    else:
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), use_camera_obs=False)
    env.seed(seed)
    return env, task, suite, np.asarray(suite.get_task_init_states(task_id)), task.language


def reset_to_init(env, init_state, num_steps_wait=10):
    """reset -> set_init_state -> settle with open gripper."""
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(num_steps_wait):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
    return obs


def eef_pose(obs):
    """EEF world pose (pos3, quat4 xyzw) from post-action obs."""
    return np.r_[obs["robot0_eef_pos"], obs["robot0_eef_quat"]]


def gripper_qpos(obs):
    return np.asarray(obs["robot0_gripper_qpos"], dtype=float)


def body_pose(e, name):
    """Pose of a body (pos, xyzw quat) or a site; None if unresolvable."""
    if name in e.obj_body_id:
        bid = e.obj_body_id[name]
        q = np.asarray(e.sim.data.body_xquat[bid])          # wxyz in mujoco
        return np.r_[e.sim.data.body_xpos[bid], q[1:], q[:1]]
    try:
        sid = e.sim.model.site_name2id(name)
    except Exception:
        sid = -1
    if sid is not None and sid >= 0:
        m = np.asarray(e.sim.data.site_xmat[sid]).reshape(3, 3)
        from ocbt_core import mat_quat
        return np.r_[e.sim.data.site_xpos[sid], mat_quat(m)]
    return None


def all_body_poses(e, names=None):
    """(K,7) poses for obj_body_id entries (or a name subset)."""
    if names is None:
        names = list(e.obj_body_id.keys())
    return np.stack([body_pose(e, n) for n in names])


def frame_body(e, frame):
    """Canonical body a segment frame is anchored to.

    A site (region) anchor is rigidly attached to its parent body, so
    anchoring both donor and query transforms to the parent body yields the
    identical delta while only requiring recorded *body* poses.
    """
    if frame in e.obj_body_id:
        return frame
    info = e.object_sites_dict.get(frame)
    if info is not None:
        parent = getattr(info, "parent_name", None)
        if parent in e.obj_body_id:
            return parent
    return None


def movable_names(e):
    """Task objects (non-fixture), per BDDL object registry."""
    return list(e.objects_dict.keys())


def anchor_hints(e):
    """manipulated -> placement anchor name from BDDL goal predicates."""
    hints = {}
    for pred in e.parsed_problem["goal_state"]:
        if len(pred) >= 3 and pred[0] in ("on", "in", "onto", "into"):
            hints[pred[1]] = pred[2]
    return hints


def contact_pairs(e, body_names=None):
    """Names of geom pairs in contact this step.

    Returns list of (geom_name1, geom_name2); unnamed geoms -> 'geom{id}'.
    """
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


def check_success(env):
    try:
        return bool(env.check_success())
    except Exception:
        return False


def episode_actions(ep_idx):
    """(T,7) recorded actions for a cached gt_demo episode."""
    d = np.load(GT_DEMO_CACHE / f"ep_{ep_idx:06d}.npz", allow_pickle=True)
    return np.asarray(d["actions"], dtype=float)


def layout_shift(env, init_a, init_b, names):
    """Per-body pose change between two inits (pos m, rot rad).

    Resets the sim to each init and reads oracle body poses — accurate but
    costs two resets; used for the layout-shift-magnitude analysis.
    """
    reset_to_init(env, init_a)
    pa = all_body_poses(env.env, names)
    reset_to_init(env, init_b)
    pb = all_body_poses(env.env, names)
    from ocbt_core import quat_distance
    dpos = np.linalg.norm(pb[:, :3] - pa[:, :3], axis=-1)
    drot = np.array([quat_distance(pb[i, 3:7], pa[i, 3:7]) for i in range(len(names))])
    return {n: {"dpos": float(dpos[i]), "drot": float(drot[i])}
            for i, n in enumerate(names)}
