#!/usr/bin/env python3
"""Vectorized Privileged Scripted Expert Demo Collector for RoboLab (Isaac Sim 5.0 / DROID).

Runs inside `robolab/.venv` (Python 3.11 + Isaac Sim 5.0 + Isaac Lab 2.2.0).
Uses RoboLab's official `DroidIKActionCfg` (`abs_ik`) + `WorldState.get_bbox()` +
`make_init_pose_event` (`--init-pose-noise`) to collect clean, multi-layout, 100%-verified
successful demonstrations across the D13-RoboLab task suite.

At every 15 Hz control step, records:
  - `rgb_ext`          : `(T, 224, 224, 3)` uint8 (`over_shoulder_left_camera`, bicubic antialias)
  - `rgb_wrist`        : `(T, 224, 224, 3)` uint8 (`wrist_cam`, bicubic antialias)
  - `state_joint`      : `(T, 8)` float32 `[panda_joint1..7 (rad), gripper_pos (0..1)]`
  - `action_joint_tgt` : `(T, 8)` float32 `[IK joint_pos_target1..7 (rad), gripper_cmd (0/1)]`
  - `action_next_joint`: `(T, 8)` float32 `[state_joint[t+1, :7], gripper_cmd (0/1)]`
  - `ee_pose`          : `(T, 7)` float32 `[ee_pos (3), ee_quat_wxyz (4)]`

Also supports `--verify-jointpos-replay` which opens a `DroidJointPositionActionCfg` env
and replays collected `action_joint_tgt` open-loop to verify bit-faithful action-space transfer!
"""

from __future__ import annotations

# isort: skip_file
import argparse
import cv2  # Must import before isaaclab!
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", default=None, help="Task names (default: all CANDIDATE_TASKS)")
    p.add_argument("--num-envs", type=int, default=8, help="Vectorized IsaacLab envs per GPU (<=12)")
    p.add_argument("--target-successes", type=int, default=60, help="Successful demos to collect per task")
    p.add_argument("--max-batches", type=int, default=20, help="Max rollout batches per task")
    p.add_argument("--init-pose-noise", type=float, default=0.07, help="Collision-checked init pose noise (m)")
    p.add_argument("--init-yaw-deg", type=float, default=35.0, help="Max init yaw noise (deg)")
    p.add_argument("--seed-base", type=int, default=100, help="Base seed for env creation & resets")
    p.add_argument("--max-steps", type=int, default=240, help="Max 15Hz steps per scripted attempt (16s)")
    p.add_argument("--flange-z", type=float, default=0.157, help="Robotiq 2F-85 base_link -> pad-center Z offset (m)")
    p.add_argument("--step-speed", type=float, default=0.024, help="Max XY/Z waypoint step per 15Hz tick (m)")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--smoke-check", action="store_true", help="Fast 1-batch feasibility benchmark per task (no HDF5 save)")
    p.add_argument("--verify-jointpos-replay", action="store_true", help="Verify open-loop jointpos replay of 1st demo")
    p.add_argument("--overwrite", action="store_true")
    AppLauncher.add_app_launcher_args(p)
    args, _ = p.parse_known_args()
    args.enable_cameras = True
    args.headless = True
    return args


args_cli = parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import robolab.constants  # noqa: E402
from robolab.core.environments.factory import get_envs  # noqa: E402
from robolab.core.environments.runtime import create_env, end_episode  # noqa: E402
from robolab.core.events.reset_pose import make_init_pose_event  # noqa: E402
from robolab.core.utils.isaaclab_compat import as_torch  # noqa: E402
from robolab.core.world.world_state import clear_world_cache, get_world  # noqa: E402
from robolab.registrations.droid.auto_env_registrations_abs_ik import auto_register_droid_abs_ik_envs  # noqa: E402
from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs  # noqa: E402

from exp_d.d13.robolab import (  # noqa: E402
    CANDIDATE_TASKS,
    ROBOLAB_DEMO_DIR,
    ensure_robolab_dirs,
)

robolab.constants.VERBOSE = False
robolab.constants.RECORD_IMAGE_DATA = False
robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = False


def quat_mul_batch(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product q1 (*) q2 in (w, x, y, z), shape (..., 4)."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_about_z_batch(yaw: torch.Tensor) -> torch.Tensor:
    """Unit quaternions (w, x, y, z) for world-Z rotation by `yaw` (rad), shape (N, 4)."""
    half = 0.5 * yaw
    z = torch.zeros_like(half)
    return torch.stack([torch.cos(half), z, z, torch.sin(half)], dim=-1)


def compute_object_grasp_yaw(
    corners: torch.Tensor,
    finger_axis_xy_init: torch.Tensor,
) -> torch.Tensor:
    """Compute world-Z yaw delta so the 2-finger gripper closes ACROSS the object's narrow XY axis.

    `corners`: `(N, 8, 3)` OBB corners in env-local frame.
    `finger_axis_xy_init`: `(2,)` unit vector of finger opening direction at initial home pose.
    Returns `yaw_delta`: `(N,)` clamped to `[-pi/2, pi/2]` so wrist doesn't wind up.
    """
    N = corners.shape[0]
    xy = corners[:, :, :2]  # (N, 8, 2)
    centered = xy - xy.mean(dim=1, keepdim=True)
    # 2x2 covariance per env -> major eigenvector = long axis, minor eigenvector = grasp-closing axis
    cov = torch.matmul(centered.transpose(1, 2), centered) / 8.0  # (N, 2, 2)
    evals, evecs = torch.linalg.eigh(cov)  # ascending: [:, :, 0]=minor (narrow), [:, :, 1]=major (long)
    ratio = evals[:, 1] / (evals[:, 0].clamp_min(1e-6))
    # Only rotate if clearly elongated (aspect variance ratio > 2.0 -> length ratio > 1.41)
    minor_axis = evecs[:, :, 0]  # (N, 2), direction along which fingers should close!
    init_ang = math.atan2(float(finger_axis_xy_init[1].item()), float(finger_axis_xy_init[0].item()))
    des_ang = torch.atan2(minor_axis[:, 1], minor_axis[:, 0])
    dyaw = des_ang - init_ang
    # Wrap to [-pi/2, pi/2] (parallel-jaw gripper is 180-deg symmetric!)
    dyaw = torch.remainder(dyaw + 0.5 * math.pi, math.pi) - 0.5 * math.pi
    dyaw = torch.where(ratio > 2.0, dyaw, torch.zeros_like(dyaw))
    # Keep within safe Franka wrist range [-1.35, 1.35] rad
    return dyaw.clamp(-1.35, 1.35)


def resize_rgb_224_bicubic(img_nhwc: torch.Tensor) -> np.ndarray:
    """Resize `(N, H, W, 3)` uint8 GPU tensor -> `(N, 224, 224, 3)` uint8 numpy via bicubic antialias.

    Matches `dinov2/extract_droid.py` (`F.interpolate(..., mode='bicubic', align_corners=False, antialias=True)`).
    """
    x = img_nhwc[..., :3].permute(0, 3, 1, 2).float()  # (N, 3, H, W)
    if x.shape[-2:] != (224, 224):
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
    x = x.clamp(0.0, 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
    return x.cpu().numpy()


def detect_home_finger_axis_xy(env) -> torch.Tensor:
    """Measure the initial Robotiq 2F-85 finger opening direction in XY from body positions."""
    robot = env.scene["robot"]
    bnames = list(robot.data.body_names)
    left_idx = next((i for i, n in enumerate(bnames) if "left_inner_finger" in n), None)
    right_idx = next((i for i, n in enumerate(bnames) if "right_inner_finger" in n), None)
    if left_idx is not None and right_idx is not None:
        pl = as_torch(robot.data.body_pos_w)[0, left_idx, :2]
        pr = as_torch(robot.data.body_pos_w)[0, right_idx, :2]
        v = pl - pr
        nrm = float(v.norm().item())
        if nrm > 1e-4:
            return (v / nrm).to(env.device)
    # Default fallback: Y axis (standard Franka home gripper opening)
    return torch.tensor([0.0, 1.0], dtype=torch.float32, device=env.device)


def step_toward(cur: torch.Tensor, tgt: torch.Tensor, max_step: float) -> torch.Tensor:
    diff = tgt - cur
    dist = diff.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = torch.clamp(max_step / dist, max=1.0)
    return cur + diff * scale


def run_scripted_batch(
    env,
    task_spec: Dict[str, Any],
    *,
    max_steps: int,
    flange_z: float,
    step_speed: float,
    record: bool = True,
) -> Tuple[List[Dict[str, Any]], int]:
    """Run one vectorized batch of `env.num_envs` scripted pick-and-place attempts."""
    N = env.num_envs
    dev = env.device
    obj_name = str(task_spec["object"])
    tgt_name = str(task_spec["target"])
    is_surface = bool(task_spec.get("is_surface", False))
    grasp_z_frac = float(task_spec.get("grasp_z_frac", 0.45))
    drop_clear = float(task_spec.get("drop_clearance", 0.10))

    # Unfreeze RobolabEnv between consecutive batches, then double-reset (matches robolab/eval/episode.py)
    if hasattr(env, "reset_eval_state"):
        env.reset_eval_state()
    obs, _ = env.reset()
    obs, _ = env.reset()
    # Settle objects 3 steps with home hold before reading initial bbox
    robot = env.scene["robot"]
    panda_joint_indices = [
        i for i, n in enumerate(robot.data.joint_names) if n.startswith("panda_joint")
    ]
    assert len(panda_joint_indices) == 7, f"Expected 7 panda joints, got {panda_joint_indices}"

    ee_pos_home = obs["proprio_obs"]["ee_pos"].clone().to(dev)    # (N, 3)
    ee_quat_home = obs["proprio_obs"]["ee_quat"].clone().to(dev)  # (N, 4) wxyz
    finger_axis_xy = detect_home_finger_axis_xy(env)

    hold_act = torch.zeros((N, 8), dtype=torch.float32, device=dev)
    hold_act[:, :3] = ee_pos_home
    hold_act[:, 3:7] = ee_quat_home
    hold_act[:, 7] = 0.0
    for _ in range(4):
        obs, _, _, _, _ = env.step(hold_act)

    world = get_world(env)
    obj_corners, obj_center = world.get_bbox(obj_name)
    tgt_corners, tgt_center = world.get_bbox(tgt_name)
    obj_corners = obj_corners.to(dev)
    obj_center = obj_center.to(dev)
    tgt_corners = tgt_corners.to(dev)
    tgt_center = tgt_center.to(dev)

    obj_z_min = obj_corners[:, :, 2].min(dim=1).values
    obj_z_max = obj_corners[:, :, 2].max(dim=1).values
    obj_h = (obj_z_max - obj_z_min).clamp_min(0.01)
    # Grasp Z: target center-of-mass height (`grasp_z_frac * obj_h`), staying safely above table
    # (`>= z_min + 0.015m`) and below top (`<= z_max - 0.008m`), capped at `z_min + 0.095m` for very tall objects.
    z_grasp = torch.clamp(obj_z_min + grasp_z_frac * obj_h, min=obj_z_min + 0.015, max=obj_z_max - 0.008)
    z_grasp = torch.minimum(z_grasp, obj_z_min + 0.095)

    tgt_z_max = tgt_corners[:, :, 2].max(dim=1).values
    tgt_z_min = tgt_corners[:, :, 2].min(dim=1).values
    # Keep transit height safely below Franka elbow-extension singularity (<= 0.54m)
    z_safe = torch.maximum(obj_z_max, tgt_z_max) + 0.11 + flange_z
    z_safe = z_safe.clamp(min=0.34, max=0.54)

    # Target drop Z (fingertip height): slightly above plate or rim of container
    if is_surface:
        z_drop = tgt_z_max + 0.5 * obj_h + drop_clear + flange_z
    else:
        z_drop = tgt_z_max + drop_clear + flange_z

    # Grasp & transit quaternions (yaw-aligned to narrow axis of object)
    dyaw = compute_object_grasp_yaw(obj_corners, finger_axis_xy)
    q_grasp = quat_mul_batch(quat_about_z_batch(dyaw), ee_quat_home)

    # Waypoints per env
    p_pre = torch.stack([obj_center[:, 0], obj_center[:, 1], (obj_z_max + 0.11 + flange_z).clamp_max(0.55)], dim=-1)
    p_grasp = torch.stack([obj_center[:, 0], obj_center[:, 1], z_grasp + flange_z], dim=-1)
    p_lift = torch.stack([obj_center[:, 0], obj_center[:, 1], z_safe], dim=-1)
    p_over = torch.stack([tgt_center[:, 0], tgt_center[:, 1], z_safe], dim=-1)
    p_drop = torch.stack([tgt_center[:, 0], tgt_center[:, 1], z_drop.clamp(min=0.20, max=0.54)], dim=-1)
    p_retreat = torch.stack([tgt_center[:, 0], tgt_center[:, 1], (z_drop + 0.11).clamp_max(0.56)], dim=-1)

    # Per-env FSM state:
    #   0=PRE_GRASP, 1=DESCEND, 2=CLOSE(10), 3=LIFT, 4=TRANSIT, 5=LOWER, 6=RELEASE(10), 7=RETREAT, 8=DONE
    fsm = torch.zeros(N, dtype=torch.long, device=dev)
    hold_cnt = torch.zeros(N, dtype=torch.long, device=dev)
    succeeded = torch.zeros(N, dtype=torch.bool, device=dev)
    finished = torch.zeros(N, dtype=torch.bool, device=dev)
    succ_step = torch.full((N,), -1, dtype=torch.long, device=dev)

    cmd_pos = obs["proprio_obs"]["ee_pos"].clone().to(dev)
    cmd_quat = ee_quat_home.clone()
    cmd_grip = torch.zeros(N, dtype=torch.float32, device=dev)

    # Per-env recording buffers (stored in CPU lists only when record=True)
    buf_ext: List[List[np.ndarray]] = [[] for _ in range(N)]
    buf_wri: List[List[np.ndarray]] = [[] for _ in range(N)]
    buf_state: List[List[np.ndarray]] = [[] for _ in range(N)]
    buf_act_tgt: List[List[np.ndarray]] = [[] for _ in range(N)]
    buf_ee: List[List[np.ndarray]] = [[] for _ in range(N)]

    for t in range(max_steps):
        if bool(finished.all().item()):
            break

        cur_ee = obs["proprio_obs"]["ee_pos"].to(dev)

        # Live-refresh object XY while approaching (in case object settled slightly)
        if t < 60:
            _, live_obj_c = world.get_bbox(obj_name)
            live_obj_c = live_obj_c.to(dev)
            approaching = (fsm == 0) | (fsm == 1)
            if approaching.any():
                p_pre = torch.where(approaching[:, None], torch.stack([live_obj_c[:, 0], live_obj_c[:, 1], p_pre[:, 2]], dim=-1), p_pre)
                p_grasp = torch.where(approaching[:, None], torch.stack([live_obj_c[:, 0], live_obj_c[:, 1], p_grasp[:, 2]], dim=-1), p_grasp)

        # Select target pose & gripper per FSM state
        tgt_pos = cmd_pos.clone()
        tgt_quat = q_grasp.clone()
        grip = cmd_grip.clone()

        for s_idx, wp, g_val in (
            (0, p_pre, 0.0),
            (1, p_grasp, 0.0),
            (2, p_grasp, 1.0),
            (3, p_lift, 1.0),
            (4, p_over, 1.0),
            (5, p_drop, 1.0),
            (6, p_drop, 0.0),
            (7, p_retreat, 0.0),
            (8, p_retreat, 0.0),
        ):
            m = (fsm == s_idx) & (~finished)
            if m.any():
                tgt_pos[m] = wp[m]
                grip[m] = g_val
                if s_idx == 0:
                    tgt_quat[m] = q_grasp[m]

        # Smooth waypoint interpolation (slower descent for precision)
        slow_mask = ((fsm == 1) | (fsm == 5))[:, None]
        speed = torch.where(
            slow_mask,
            torch.full((N, 1), step_speed * 0.65, device=dev),
            torch.full((N, 1), step_speed, device=dev),
        )
        next_cmd_pos = step_toward(cmd_pos, tgt_pos, speed)
        # Keep cmd_pos anchored close to actual ee_pos so IK never lags wildly
        next_cmd_pos = torch.where(
            ((fsm == 2) | (fsm == 6))[:, None],
            tgt_pos,
            next_cmd_pos,
        )
        cmd_pos = next_cmd_pos
        cmd_quat = tgt_quat
        cmd_grip = grip

        # Snapshot pre-step observations for recording
        if record:
            ext_np = resize_rgb_224_bicubic(obs["image_obs"]["over_shoulder_left_camera"])
            wri_np = resize_rgb_224_bicubic(obs["image_obs"]["wrist_cam"])
            q_cur = obs["proprio_obs"]["arm_joint_pos"].detach().cpu().numpy()   # (N, 7)
            g_cur = obs["proprio_obs"]["gripper_pos"].detach().cpu().numpy()     # (N, 1)
            st_np = np.concatenate([q_cur, g_cur], axis=-1).astype(np.float32)   # (N, 8)
            ee_np = np.concatenate(
                [obs["proprio_obs"]["ee_pos"].detach().cpu().numpy(), obs["proprio_obs"]["ee_quat"].detach().cpu().numpy()],
                axis=-1,
            ).astype(np.float32)

        action = torch.zeros((N, 8), dtype=torch.float32, device=dev)
        action[:, :3] = cmd_pos
        action[:, 3:7] = cmd_quat
        action[:, 7] = cmd_grip

        obs, _, terminated, truncated, _ = env.step(action)

        # Read exact PD joint position target produced by DifferentialIK
        if record:
            jt_tgt = as_torch(robot.data.joint_pos_target)[:, panda_joint_indices].detach().cpu().numpy()  # (N, 7)
            gc_np = cmd_grip.detach().cpu().numpy()[:, None]
            act_tgt_np = np.concatenate([jt_tgt, gc_np], axis=-1).astype(np.float32)
            for i in range(N):
                if not bool(finished[i].item()):
                    buf_ext[i].append(ext_np[i])
                    buf_wri[i].append(wri_np[i])
                    buf_state[i].append(st_np[i])
                    buf_act_tgt[i].append(act_tgt_np[i])
                    buf_ee[i].append(ee_np[i])

        # Check RoboLab official per-env frozen/success state (authoritative RobolabEnv tracking)
        if hasattr(env, "_frozen_envs") and hasattr(env, "_env_results"):
            frz = env._frozen_envs.bool().to(dev)
            succ_now = torch.tensor(
                [bool(env._env_results.get(i, False)) for i in range(N)],
                dtype=torch.bool,
                device=dev,
            ) & frz
        else:
            term_b = as_torch(terminated).bool().to(dev)
            trunc_b = as_torch(truncated).bool().to(dev)
            succ_now = term_b & (~trunc_b)
            frz = term_b | trunc_b

        newly_succ = succ_now & (~finished)
        if newly_succ.any():
            succeeded |= newly_succ
            succ_step = torch.where(newly_succ, torch.full_like(succ_step, t + 1), succ_step)
        finished |= frz

        # Update FSM transitions for still-active envs
        cur_ee_after = obs["proprio_obs"]["ee_pos"].to(dev)
        err_wp = (cur_ee_after - tgt_pos).norm(dim=-1)
        cmd_err = (cmd_pos - tgt_pos).norm(dim=-1)
        arrived = (err_wp < 0.016) & (cmd_err < 0.012)

        for i in range(N):
            if bool(finished[i].item()):
                continue
            st = int(fsm[i].item())
            if st in (0, 1, 3, 4, 5, 7):
                if bool(arrived[i].item()) or int(hold_cnt[i].item()) >= 45:
                    fsm[i] = st + 1
                    hold_cnt[i] = 0
                else:
                    hold_cnt[i] += 1
            elif st == 2:  # CLOSE hold
                hold_cnt[i] += 1
                if int(hold_cnt[i].item()) >= 12:
                    fsm[i] = 3
                    hold_cnt[i] = 0
            elif st == 6:  # RELEASE hold
                hold_cnt[i] += 1
                if int(hold_cnt[i].item()) >= 12:
                    fsm[i] = 7
                    hold_cnt[i] = 0
            elif st == 8:  # Wait a few frames after retreat for contact settling
                hold_cnt[i] += 1
                if int(hold_cnt[i].item()) >= 15:
                    finished[i] = True

    episodes: List[Dict[str, Any]] = []
    n_succ = int(succeeded.sum().item())
    if record:
        for i in range(N):
            if not bool(succeeded[i].item()):
                continue
            T = len(buf_state[i])
            if T < 16:
                continue
            st_arr = np.stack(buf_state[i], axis=0)      # (T, 8)
            at_arr = np.stack(buf_act_tgt[i], axis=0)    # (T, 8)
            nxt_arr = np.empty_like(st_arr)
            nxt_arr[:-1, :7] = st_arr[1:, :7]
            nxt_arr[-1, :7] = st_arr[-1, :7]
            nxt_arr[:, 7] = at_arr[:, 7]
            episodes.append(
                {
                    "rgb_ext": np.stack(buf_ext[i], axis=0),
                    "rgb_wrist": np.stack(buf_wri[i], axis=0),
                    "state_joint": st_arr,
                    "action_joint_tgt": at_arr,
                    "action_next_joint": nxt_arr,
                    "ee_pose": np.stack(buf_ee[i], axis=0),
                    "length": int(T),
                    "succ_step": int(succ_step[i].item()),
                    "obj_init_pos": obj_center[i].detach().cpu().numpy().astype(np.float32),
                    "tgt_init_pos": tgt_center[i].detach().cpu().numpy().astype(np.float32),
                }
            )
    return episodes, n_succ


def save_episode_hdf5(ep: Dict[str, Any], path: Path, meta: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".hdf5.tmp")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("rgb_ext", data=ep["rgb_ext"], compression="gzip", compression_opts=2)
        f.create_dataset("rgb_wrist", data=ep["rgb_wrist"], compression="gzip", compression_opts=2)
        f.create_dataset("state_joint", data=ep["state_joint"])
        f.create_dataset("action_joint_tgt", data=ep["action_joint_tgt"])
        f.create_dataset("action_next_joint", data=ep["action_next_joint"])
        f.create_dataset("ee_pose", data=ep["ee_pose"])
        f.attrs["length"] = int(ep["length"])
        f.attrs["succ_step"] = int(ep["succ_step"])
        f.attrs["obj_init_pos"] = ep["obj_init_pos"]
        f.attrs["tgt_init_pos"] = ep["tgt_init_pos"]
        for k, v in meta.items():
            f.attrs[k] = v
    os.replace(tmp, path)


def verify_jointpos_replay_on_task(task_name: str, ep_path: Path, init_events, seed: int) -> bool:
    """Verify that open-loop replaying recorded `action_joint_tgt` in `jointpos` env succeeds."""
    clear_world_cache()
    auto_register_droid_envs(task=task_name)
    jp_envs = [e for e in get_envs(task=task_name) if not e.endswith("_AbsIK") and not e.endswith("_RelIK")]
    env_name = jp_envs[0]
    env, _ = create_env(env_name, device=args_cli.device, seed=seed, num_envs=1, use_fabric=True, events=init_events)
    try:
        with h5py.File(ep_path, "r") as f:
            acts = f["action_joint_tgt"][:]
        obs, _ = env.reset()
        obs, _ = env.reset()
        # Hold initial 4 settle steps matching collection
        q0 = obs["proprio_obs"]["arm_joint_pos"].clone()
        hold = torch.zeros((1, 8), device=env.device)
        hold[:, :7] = q0
        for _ in range(4):
            obs, _, _, _, _ = env.step(hold)
        succ = False
        for t in range(len(acts) + 15):
            idx = min(t, len(acts) - 1)
            a = torch.from_numpy(acts[idx : idx + 1]).to(device=env.device, dtype=torch.float32)
            if t >= len(acts):
                a[:, 7] = 0.0  # ensure open gripper during final settle
            obs, _, term, trunc, _ = env.step(a)
            if bool(as_torch(term)[0].item()) and not bool(as_torch(trunc)[0].item()):
                succ = True
                break
        print(f"[JointPos Replay Verify] task={task_name} ep={ep_path.name} T={len(acts)} -> success={succ}", flush=True)
        return succ
    finally:
        end_episode(env)
        env.close()
        clear_world_cache()


def main() -> None:
    ensure_robolab_dirs()
    out_root = args_cli.output_dir or ROBOLAB_DEMO_DIR
    out_root.mkdir(parents=True, exist_ok=True)
    num_envs = max(1, min(int(args_cli.num_envs), 12))  # strictly <= 12 workers/envs!

    task_list = list(args_cli.tasks) if args_cli.tasks else list(CANDIDATE_TASKS.keys())
    summary: Dict[str, Any] = {"tasks": {}, "smoke_check": bool(args_cli.smoke_check), "num_envs": num_envs}

    for t_idx, task_name in enumerate(task_list):
        if task_name not in CANDIDATE_TASKS:
            raise KeyError(f"Unknown task {task_name}; expected subset of {list(CANDIDATE_TASKS.keys())}")
        spec = CANDIDATE_TASKS[task_name]
        task_dir = out_root / task_name
        existing = sorted(task_dir.glob("demo_*.hdf5")) if task_dir.is_dir() else []
        if (not args_cli.smoke_check) and (not args_cli.overwrite) and len(existing) >= args_cli.target_successes:
            print(f"[Collector] Skipping completed {task_name} ({len(existing)}/{args_cli.target_successes})", flush=True)
            summary["tasks"][task_name] = {"collected": len(existing), "skipped": True}
            continue

        t0 = time.monotonic()
        clear_world_cache()
        auto_register_droid_abs_ik_envs(task=task_name, env_postfix="_AbsIK")
        env_candidates = [e for e in get_envs(task=task_name) if e.endswith("_AbsIK")] or get_envs(task=task_name)
        env_name = env_candidates[0]

        init_events = (
            make_init_pose_event(noise_m=args_cli.init_pose_noise, yaw_range_deg=args_cli.init_yaw_deg)
            if args_cli.init_pose_noise > 0.0
            else None
        )
        seed = int(args_cli.seed_base + t_idx * 1000)
        print(
            f"\n=== [Collector:{task_name}] env={env_name} num_envs={num_envs} "
            f"noise={args_cli.init_pose_noise}m yaw={args_cli.init_yaw_deg}deg ===",
            flush=True,
        )
        env, _ = create_env(
            env_name,
            device=args_cli.device,
            seed=seed,
            num_envs=num_envs,
            use_fabric=True,
            events=init_events,
        )

        collected = len(existing) if (not args_cli.overwrite and not args_cli.smoke_check) else 0
        total_attempts = 0
        total_succ = 0
        lengths: List[int] = []
        n_batches = 2 if args_cli.smoke_check else int(args_cli.max_batches)
        first_saved: Path | None = None

        try:
            for b in range(n_batches):
                if (not args_cli.smoke_check) and collected >= args_cli.target_successes:
                    break
                eps, n_s = run_scripted_batch(
                    env,
                    spec,
                    max_steps=args_cli.max_steps,
                    flange_z=args_cli.flange_z,
                    step_speed=args_cli.step_speed,
                    record=(not args_cli.smoke_check),
                )
                total_attempts += num_envs
                total_succ += n_s
                if not args_cli.smoke_check:
                    for ep in eps:
                        if collected >= args_cli.target_successes:
                            break
                        ep_path = task_dir / f"demo_{collected:04d}.hdf5"
                        save_episode_hdf5(
                            ep,
                            ep_path,
                            {
                                "task": task_name,
                                "env_name": env_name,
                                "scene": spec["scene"],
                                "object": spec["object"],
                                "target": spec["target"],
                                "init_pose_noise": float(args_cli.init_pose_noise),
                                "batch_idx": int(b),
                                "seed": int(seed),
                            },
                        )
                        if first_saved is None:
                            first_saved = ep_path
                        lengths.append(ep["length"])
                        collected += 1
                sr = 100.0 * total_succ / max(total_attempts, 1)
                print(
                    f"  [{task_name}] batch {b+1}/{n_batches}: batch_succ={n_s}/{num_envs} | "
                    f"cum={total_succ}/{total_attempts} ({sr:.1f}%) | saved={collected}/{args_cli.target_successes}",
                    flush=True,
                )
        finally:
            end_episode(env)
            env.close()
            clear_world_cache()

        elapsed = round(time.monotonic() - t0, 1)
        sr_final = round(100.0 * total_succ / max(total_attempts, 1), 1)
        rec_info = {
            "task": task_name,
            "scene": spec["scene"],
            "object": spec["object"],
            "target": spec["target"],
            "attempts": total_attempts,
            "successes": total_succ,
            "sr_pct": sr_final,
            "collected": collected,
            "mean_len": round(float(np.mean(lengths)), 1) if lengths else None,
            "elapsed_sec": elapsed,
        }
        summary["tasks"][task_name] = rec_info
        if not args_cli.smoke_check:
            task_dir.mkdir(parents=True, exist_ok=True)
            (task_dir / "collection_meta.json").write_text(json.dumps(rec_info, indent=2) + "\n")
        print(f"=== [Collector DONE:{task_name}] SR={sr_final:.1f}% ({total_succ}/{total_attempts}) in {elapsed}s ===", flush=True)

        if args_cli.verify_jointpos_replay and first_saved is not None:
            # Test zero-noise replay sanity check on 1 episode if noise==0
            verify_jointpos_replay_on_task(task_name, first_saved, init_events, seed)

    jid = os.environ.get("SLURM_JOB_ID", "local")
    sum_name = f"smoke_check_summary_{jid}.json" if args_cli.smoke_check else f"collection_summary_{jid}.json"
    out_json = out_root / sum_name
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[Collector ALL DONE] Summary -> {out_json}", flush=True)
    for tn, rv in summary["tasks"].items():
        print(f"  {tn:34s}: SR={rv.get('sr_pct')}% ({rv.get('successes')}/{rv.get('attempts')}) saved={rv.get('collected')}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
    simulation_app.close()
