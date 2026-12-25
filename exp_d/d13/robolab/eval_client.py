#!/usr/bin/env python3
"""Official RoboLab Closed-Loop Evaluator & WebSocket InferenceClient for D13 (runs in `robolab/.venv`).

Subclasses RoboLab's official `InferenceClient` + `MsgPackWebSocketTransport`
(mirroring `robolab/policies/pi0_family/client.py`) to connect to `policy_server.py`
running in `env/train/e4_chain/bin/python`.

Evaluates any of the 5 frozen-encoder DROID policies across 4+1 protocols:
  - `default`        : Canonical initial layouts, unseen `test_prompt` demos.
  - `shifted`        : Unseen randomized object layouts (`--init-pose-noise`), disjoint `test_prompt` demos.
  - `counterfactual` : Same-scene opposite `cf_partner` demo -> measures BOTH `orig_task_success`
                       AND `demo_following_success` (DFR) via live RoboLab predicates!
  - `no_demo`        : Null demo prompt (`no_demo=True`), confirming prompt reliance.
  - `real_demo`      : Plan B Real-to-Sim Prompting using real-world DROID 1.0.1 videos!

Vectorized multi-env evaluation (`--num-envs <= 8`, strictly `<= 12` workers/envs!).
"""

from __future__ import annotations

# isort: skip_file
import argparse
import csv
import cv2  # Must import before isaaclab!
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import AppLauncher  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--prompt-mode", type=str, required=True, choices=("default", "shifted", "counterfactual", "no_demo", "real_demo"))
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--tasks", nargs="+", default=None)
    p.add_argument("--num-envs", type=int, default=8, help="Vectorized IsaacLab envs per GPU (<=12)")
    p.add_argument("--num-runs", type=int, default=2, help="Batches per task (total trials/task = num_runs * num_envs)")
    p.add_argument("--max-steps", type=int, default=260, help="Max 15Hz steps per trial (~17.3s)")
    p.add_argument("--exec-horizon", type=int, default=12, help="Open-loop H_exec (default 12 = 0.80s)")
    p.add_argument("--init-pose-noise", type=float, default=0.06, help="Init pose noise for shifted/CF/real_demo (m)")
    p.add_argument("--init-yaw-deg", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seed-base", type=int, default=5000)
    p.add_argument("--renderer", type=str, default="realtime", choices=("realtime", "pathtracing"))
    p.add_argument("--pt-spp", type=int, default=2, help="PathTracing spp/totalSpp when --renderer=pathtracing")
    p.add_argument("--pt-max-bounces", type=int, default=2, help="PathTracing maxBounces when --renderer=pathtracing")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--save-sample-video", action="store_true")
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
from robolab.core.task.conditionals import object_in_container, object_on_top  # noqa: E402
from robolab.core.utils.isaaclab_compat import as_torch  # noqa: E402
from robolab.core.world.world_state import clear_world_cache, get_world  # noqa: E402
from robolab.eval.base_client import InferenceClient  # noqa: E402
from robolab.eval.websocket_transport import MsgPackWebSocketTransport  # noqa: E402
from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs  # noqa: E402

from exp_d.d13.robolab import (  # noqa: E402
    CANDIDATE_TASKS,
    ROBOLAB_CACHE_DIR,
    ensure_robolab_dirs,
    robolab_eval_dir,
)

robolab.constants.VERBOSE = False
robolab.constants.RECORD_IMAGE_DATA = False
robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = False


def resize_rgb_224_bicubic(img_nhwc: torch.Tensor) -> np.ndarray:
    x = img_nhwc[..., :3].permute(0, 3, 1, 2).float()
    if x.shape[-2:] != (224, 224):
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
    x = x.clamp(0.0, 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
    return x.cpu().numpy()


class D13RoboLabWSClient(InferenceClient):
    """Official RoboLab InferenceClient talking MsgPack/NumPy over WebSocket to `policy_server.py`."""

    def __init__(self, uri: str, *, open_loop_horizon: int = 12):
        super().__init__()
        import inspect
        import websockets.sync.client as _ws_cli
        self.open_loop_horizon = int(open_loop_horizon)
        ckw = {"proxy": None} if "proxy" in inspect.signature(_ws_cli.connect).parameters else {}
        self.transport = MsgPackWebSocketTransport(uri, connect_kwargs=ckw, metadata_timeout=60.0)
        self.metadata = self.transport.connect()
        print(f"[D13WSClient] Connected to {uri} | metadata={self.metadata}", flush=True)

    # Required InferenceClient hooks (for standard single-env RoboLab API compatibility)
    def _extract_observation(self, raw_obs: dict, *, env_id: int = 0) -> dict:
        ext = resize_rgb_224_bicubic(raw_obs["image_obs"]["over_shoulder_left_camera"][env_id : env_id + 1])[0]
        wri = resize_rgb_224_bicubic(raw_obs["image_obs"]["wrist_cam"][env_id : env_id + 1])[0]
        q = raw_obs["proprio_obs"]["arm_joint_pos"][env_id].detach().cpu().numpy().astype(np.float32)
        g = raw_obs["proprio_obs"]["gripper_pos"][env_id].detach().cpu().numpy().astype(np.float32)
        return {"ext": ext, "wri": wri, "q": q, "g": g}

    def _pack_request(self, extracted_obs: dict, instruction: Any) -> dict:
        return {
            "cmd": "infer",
            "batched": False,
            "exterior_image": extracted_obs["ext"],
            "wrist_image": extracted_obs["wri"],
            "joint_position": extracted_obs["q"],
            "gripper_position": extracted_obs["g"],
            "task": str(instruction),
            "env_id": 0,
            "prompt_slot": 0,
        }

    def _query_server(self, request: dict) -> dict:
        return self.transport.request(request)

    def _unpack_response(self, response: dict) -> np.ndarray:
        return np.asarray(response["actions"], dtype=np.float32)

    def _postprocess_chunk(self, chunk: np.ndarray) -> np.ndarray:
        out = chunk.copy()
        out[..., 7] = (out[..., 7] > 0.5).astype(np.float32)
        return out

    # Fast batched multi-env API (1 GPU forward pass across all active envs!)
    def reset_server(self, task: str, env_ids: Optional[List[int]] = None) -> None:
        self.transport.request({"cmd": "reset", "task": task, "env_ids": env_ids})

    def infer_batch(
        self,
        raw_obs: dict,
        *,
        task: str,
        active_ids: List[int],
        prompt_slots: List[int],
        step: int,
        episode_idx: int,
        prev_ext_by_env: Optional[Dict[int, np.ndarray]] = None,
        prev_wri_by_env: Optional[Dict[int, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, float, float]:
        idx_t = torch.tensor(active_ids, dtype=torch.long, device=raw_obs["proprio_obs"]["arm_joint_pos"].device)
        ext = resize_rgb_224_bicubic(raw_obs["image_obs"]["over_shoulder_left_camera"][idx_t])
        wri = resize_rgb_224_bicubic(raw_obs["image_obs"]["wrist_cam"][idx_t])
        # Assemble exact `t - 3` (5Hz, dt=0.20s) prev frames (falls back to cur at step=0)
        if prev_ext_by_env is not None and prev_wri_by_env is not None:
            p_ext = np.stack(
                [prev_ext_by_env[eid] if eid in prev_ext_by_env else ext[j] for j, eid in enumerate(active_ids)],
                axis=0,
            )
            p_wri = np.stack(
                [prev_wri_by_env[eid] if eid in prev_wri_by_env else wri[j] for j, eid in enumerate(active_ids)],
                axis=0,
            )
        else:
            p_ext, p_wri = ext, wri
        q = raw_obs["proprio_obs"]["arm_joint_pos"][idx_t].detach().cpu().numpy().astype(np.float32)
        g = raw_obs["proprio_obs"]["gripper_pos"][idx_t].detach().cpu().numpy().astype(np.float32)
        resp = self.transport.request(
            {
                "cmd": "infer",
                "batched": True,
                "task": task,
                "env_ids": active_ids,
                "prompt_slots": prompt_slots,
                "step": int(step),
                "episode_idx": int(episode_idx),
                "prev_exterior_images": p_ext,
                "prev_wrist_images": p_wri,
                "exterior_images": ext,
                "wrist_images": wri,
                "joint_positions": q,
                "gripper_positions": g,
            }
        )
        acts = np.asarray(resp["actions"], dtype=np.float32)  # (B, H_pred, 8)
        acts[..., 7] = (acts[..., 7] > 0.5).astype(np.float32)
        return acts, float(resp.get("sink_mass", 0.0)), float(resp.get("max_w", 0.0))

    def close(self) -> None:
        try:
            self.transport.close()
        except Exception:
            pass


def check_partner_predicate(env, partner_task: str) -> torch.Tensor:
    """Evaluate counterfactual partner task's official placement condition on the live scene."""
    spec = CANDIDATE_TASKS[partner_task]
    obj = spec["object"]
    tgt = spec["target"]
    tol = float(spec.get("pred_tolerance", 0.01))
    if spec.get("is_surface", False):
        return object_on_top(env, object=[obj], reference_object=tgt, tolerance=tol, require_gripper_detached=True).bool()
    return object_in_container(env, object=obj, container=tgt, tolerance=tol, require_gripper_detached=True).bool()


def main() -> None:
    ensure_robolab_dirs()
    out_root = args_cli.output_dir or (robolab_eval_dir(args_cli.model, args_cli.seed) / args_cli.prompt_mode)
    out_root.mkdir(parents=True, exist_ok=True)
    summary_path = out_root / "test_summary.json"
    csv_path = out_root / "rollout_results.csv"
    if summary_path.is_file() and csv_path.is_file() and not args_cli.overwrite:
        print(f"[RoboLabEval] Skipping completed {args_cli.model}/{args_cli.prompt_mode} ({out_root})", flush=True)
        return

    ds_manifest_p = ROBOLAB_CACHE_DIR / "dataset_manifest.json"
    assert ds_manifest_p.is_file(), f"Missing dataset manifest: {ds_manifest_p}"
    ds_manifest = json.loads(ds_manifest_p.read_text())
    all_tasks = list(args_cli.tasks) if args_cli.tasks else list(ds_manifest["tasks"])

    # In counterfactual mode, only evaluate paired same-scene tasks (where DFR is physically well-defined!)
    if args_cli.prompt_mode == "counterfactual":
        paired = []
        valid_set = set(all_tasks)
        for tn in all_tasks:
            cfp = CANDIDATE_TASKS[tn].get("cf_partner")
            if cfp and cfp in valid_set:
                paired.append(tn)
        tasks = paired
    else:
        tasks = all_tasks

    num_envs = max(1, min(int(args_cli.num_envs), 12))  # strictly <= 12!
    H_exec = int(args_cli.exec_horizon)
    robolab.constants.set_output_dir(str(out_root / "_robolab_tmp"))
    uri = f"ws://{args_cli.host}:{args_cli.port}"
    client = D13RoboLabWSClient(uri, open_loop_horizon=H_exec)

    t_start = time.monotonic()
    all_rows: List[Dict[str, Any]] = []

    try:
        for ti, task_name in enumerate(tasks):
            spec = CANDIDATE_TASKS[task_name]
            cf_partner = spec.get("cf_partner") if args_cli.prompt_mode == "counterfactual" else None

            clear_world_cache()
            auto_register_droid_envs(task=task_name)
            jp_envs = [e for e in get_envs(task=task_name) if not e.endswith("_AbsIK") and not e.endswith("_RelIK")]
            env_name = jp_envs[0]

            # Protocol noise: default uses noise=0 (or small canonical); shifted/CF/real_demo use unseen randomized layouts!
            use_noise = args_cli.prompt_mode in ("shifted", "counterfactual", "real_demo")
            init_events = (
                make_init_pose_event(noise_m=args_cli.init_pose_noise, yaw_range_deg=args_cli.init_yaw_deg)
                if (use_noise and args_cli.init_pose_noise > 0.0)
                else None
            )
            # Protocol-specific deterministic seed_base so ALL 5 models see the EXACT SAME layouts!
            proto_off = {"default": 0, "shifted": 10000, "counterfactual": 20000, "no_demo": 30000, "real_demo": 40000}[args_cli.prompt_mode]
            env_seed = int(args_cli.seed_base + proto_off + ti * 100)

            env, _ = create_env(
                env_name,
                device=args_cli.device,
                seed=env_seed,
                num_envs=num_envs,
                use_fabric=True,
                events=init_events,
                renderer=args_cli.renderer,
            )
            if args_cli.renderer == "pathtracing":
                import carb
                _cs = carb.settings.get_settings()
                _cs.set("/rtx/pathtracing/spp", int(args_cli.pt_spp))
                _cs.set("/rtx/pathtracing/totalSpp", int(args_cli.pt_spp))
                _cs.set("/rtx/pathtracing/maxBounces", int(args_cli.pt_max_bounces))
                _cs.set("/rtx/pathtracing/optixDenoiser/enabled", True)
            # Disable StreamingHDF5 episode export during eval (avoids h5py/Isaac Sim 6.0.1 SIGSEGV
            # and wasted disk IO; eval_client writes rollout_results.csv / test_summary.json directly).
            if getattr(env, "recorder_manager", None) is not None:
                env.recorder_manager.export_episodes = lambda *a, **kw: None
                for _rm_fn in ("record_pre_step", "record_post_step", "record_pre_reset", "record_post_reset"):
                    if hasattr(env.recorder_manager, _rm_fn):
                        setattr(env.recorder_manager, _rm_fn, lambda *a, **kw: None)

            task_succ = 0
            task_dfr = 0
            task_trials = 0

            try:
                for run_idx in range(args_cli.num_runs):
                    if hasattr(env, "reset_eval_state"):
                        env.reset_eval_state()
                    obs, _ = env.reset()
                    obs, _ = env.reset()
                    # Hold initial 4 settle steps matching demo collection
                    q0 = obs["proprio_obs"]["arm_joint_pos"].clone()
                    hold = torch.zeros((num_envs, 8), device=env.device)
                    hold[:, :7] = q0
                    for _ in range(4):
                        obs, _, _, _, _ = env.step(hold)

                    client.reset_server(task_name)
                    ep_base = run_idx * num_envs
                    prompt_slots_all = [ep_base + eid for eid in range(num_envs)]

                    chunk_buf = np.zeros((num_envs, 16, 8), dtype=np.float32)
                    chunk_pos = np.full(num_envs, H_exec, dtype=np.int64)
                    orig_succ = np.zeros(num_envs, dtype=bool)
                    cf_dfr = np.zeros(num_envs, dtype=bool)
                    done_mask = np.zeros(num_envs, dtype=bool)
                    end_step = np.full(num_envs, args_cli.max_steps, dtype=np.int64)
                    sink_vals: List[float] = []
                    maxw_vals: List[float] = []
                    vid_frames: List[np.ndarray] = []
                    prev_ext_by_env: Dict[int, np.ndarray] = {}
                    prev_wri_by_env: Dict[int, np.ndarray] = {}

                    for step in range(args_cli.max_steps):
                        if bool(done_mask.all()):
                            break
                        active_ids = [i for i in range(num_envs) if not done_mask[i]]
                        # Capture exact `t - 3` (`dt = 0.20s`, 5Hz) history snapshot 3 steps before replan!
                        need_prev_snap = [i for i in active_ids if chunk_pos[i] == max(0, H_exec - 3)]
                        if need_prev_snap:
                            snap_t = torch.tensor(need_prev_snap, dtype=torch.long, device=env.device)
                            s_ext = resize_rgb_224_bicubic(obs["image_obs"]["over_shoulder_left_camera"][snap_t])
                            s_wri = resize_rgb_224_bicubic(obs["image_obs"]["wrist_cam"][snap_t])
                            for j, eid in enumerate(need_prev_snap):
                                prev_ext_by_env[eid] = s_ext[j]
                                prev_wri_by_env[eid] = s_wri[j]

                        need_replan = [i for i in active_ids if chunk_pos[i] >= H_exec]
                        if need_replan:
                            slots = [prompt_slots_all[i] for i in need_replan]
                            pred_chunks, sm, mw = client.infer_batch(
                                obs,
                                task=task_name,
                                active_ids=need_replan,
                                prompt_slots=slots,
                                step=step,
                                episode_idx=ep_base,
                                prev_ext_by_env=prev_ext_by_env,
                                prev_wri_by_env=prev_wri_by_env,
                            )
                            sink_vals.append(sm)
                            maxw_vals.append(mw)
                            for j, eid in enumerate(need_replan):
                                chunk_buf[eid] = pred_chunks[j]
                                chunk_pos[eid] = 0

                        act_np = np.zeros((num_envs, 8), dtype=np.float32)
                        for eid in range(num_envs):
                            if not done_mask[eid]:
                                k = min(int(chunk_pos[eid]), chunk_buf.shape[1] - 1)
                                act_np[eid] = chunk_buf[eid, k]
                                chunk_pos[eid] += 1

                        if args_cli.save_sample_video and run_idx == 0 and step % 2 == 0:
                            f_ext = resize_rgb_224_bicubic(obs["image_obs"]["over_shoulder_left_camera"][0:1])[0]
                            f_wri = resize_rgb_224_bicubic(obs["image_obs"]["wrist_cam"][0:1])[0]
                            vid_frames.append(np.concatenate([f_ext, f_wri], axis=1))

                        obs, _, terminated, truncated, _ = env.step(
                            torch.from_numpy(act_np).to(device=env.device, dtype=torch.float32)
                        )

                        # Check official RoboLab original-task success
                        if hasattr(env, "_frozen_envs") and hasattr(env, "_env_results"):
                            frz = env._frozen_envs.bool().cpu().numpy()
                            for eid in active_ids:
                                if frz[eid]:
                                    done_mask[eid] = True
                                    end_step[eid] = step + 1
                                    if bool(env._env_results.get(eid, False)):
                                        orig_succ[eid] = True
                        else:
                            tb = as_torch(terminated).bool().cpu().numpy()
                            tr = as_torch(truncated).bool().cpu().numpy()
                            for eid in active_ids:
                                if tb[eid] or tr[eid]:
                                    done_mask[eid] = True
                                    end_step[eid] = step + 1
                                    if tb[eid] and not tr[eid]:
                                        orig_succ[eid] = True

                        # Check Counterfactual partner task predicate (demo-following success!)
                        if cf_partner is not None:
                            try:
                                cf_now = check_partner_predicate(env, cf_partner).cpu().numpy()
                                for eid in active_ids:
                                    if cf_now[eid]:
                                        cf_dfr[eid] = True
                                        done_mask[eid] = True
                                        end_step[eid] = step + 1
                            except Exception:
                                pass

                    if args_cli.save_sample_video and run_idx == 0 and vid_frames:
                        vdir = out_root / "videos"
                        vdir.mkdir(parents=True, exist_ok=True)
                        vpath = vdir / f"{task_name}_ep0.mp4"
                        vw = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), 7.5, (448, 224))
                        for fr in vid_frames:
                            vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
                        vw.release()

                    mean_sink = round(float(np.mean(sink_vals)), 5) if sink_vals else 0.0
                    mean_mw = round(float(np.mean(maxw_vals)), 5) if maxw_vals else 0.0
                    for eid in range(num_envs):
                        ep_idx = ep_base + eid
                        o_s = bool(orig_succ[eid])
                        d_s = bool(cf_dfr[eid]) if cf_partner is not None else o_s
                        task_succ += int(o_s)
                        task_dfr += int(d_s)
                        task_trials += 1
                        all_rows.append(
                            {
                                "model": args_cli.model,
                                "prompt_mode": args_cli.prompt_mode,
                                "task": task_name,
                                "pair_group": spec.get("pair_group", ""),
                                "cf_partner": cf_partner or "",
                                "episode": int(ep_idx),
                                "prompt_slot": int(prompt_slots_all[eid]),
                                "orig_task_success": o_s,
                                "demo_following_success": d_s,
                                "steps": int(end_step[eid]),
                                "mean_sink": mean_sink,
                                "mean_max_w": mean_mw,
                            }
                        )
            finally:
                if getattr(env, "recorder_manager", None) is not None and hasattr(env.recorder_manager, "clear"):
                    try:
                        env.recorder_manager.clear()
                    except Exception:
                        pass
                env.close()
                clear_world_cache()

            if cf_partner is not None:
                print(
                    f"[RoboLabEval:{args_cli.model}/{args_cli.prompt_mode}] {task_name:32s} -> "
                    f"CF_DFR={task_dfr}/{task_trials} ({100*task_dfr/max(task_trials,1):.1f}%) | "
                    f"OrigSR={task_succ}/{task_trials} ({100*task_succ/max(task_trials,1):.1f}%)",
                    flush=True,
                )
            else:
                print(
                    f"[RoboLabEval:{args_cli.model}/{args_cli.prompt_mode}] {task_name:32s} -> "
                    f"SR={task_succ}/{task_trials} ({100*task_succ/max(task_trials,1):.1f}%)",
                    flush=True,
                )
    finally:
        client.close()

    # Write rollout CSV & summary JSON atomically
    if all_rows:
        tmp_csv = csv_path.with_suffix(".csv.tmp")
        with open(tmp_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
        os.replace(tmp_csv, csv_path)

    n_tot = len(all_rows)
    n_orig = sum(1 for r in all_rows if r["orig_task_success"])
    n_dfr = sum(1 for r in all_rows if r["demo_following_success"])
    per_task = {}
    for tn in tasks:
        tr = [r for r in all_rows if r["task"] == tn]
        if not tr:
            continue
        per_task[tn] = {
            "trials": len(tr),
            "orig_successes": sum(1 for r in tr if r["orig_task_success"]),
            "orig_sr_pct": round(100.0 * sum(1 for r in tr if r["orig_task_success"]) / len(tr), 2),
            "dfr_successes": sum(1 for r in tr if r["demo_following_success"]),
            "dfr_pct": round(100.0 * sum(1 for r in tr if r["demo_following_success"]) / len(tr), 2),
        }

    summary = {
        "model": args_cli.model,
        "seed": int(args_cli.seed),
        "prompt_mode": args_cli.prompt_mode,
        "trials": n_tot,
        "orig_successes": n_orig,
        "orig_sr_pct": round(100.0 * n_orig / max(n_tot, 1), 2),
        "dfr_successes": n_dfr,
        "dfr_pct": round(100.0 * n_dfr / max(n_tot, 1), 2),
        "success_rate": (n_dfr if args_cli.prompt_mode == "counterfactual" else n_orig) / max(n_tot, 1),
        "per_task": per_task,
        "wall_seconds": round(time.monotonic() - t_start, 1),
    }
    tmp_json = summary_path.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(tmp_json, summary_path)
    print(
        f"\n[RoboLabEval DONE] {args_cli.model}/{args_cli.prompt_mode}: "
        f"OrigSR={summary['orig_sr_pct']:.2f}% | DFR={summary['dfr_pct']:.2f}% "
        f"({n_tot} trials in {summary['wall_seconds']}s) -> {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
    simulation_app.close()
