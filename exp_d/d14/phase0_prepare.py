#!/usr/bin/env python3
"""D14 Phase 0 — RLBench Split Manifest, Live Missing-Variation Prompt Generation,
5Hz DINOv2 4x4 + Kinematics Bank Builder, and Protocol Verification.

Builds a strictly leak-free, deterministic (seed=42) RLBench-18 PerAct data bank:
  1. `test` (450 eps = 18 tasks x 25): official PerAct test archive initial states ONLY.
  2. `test_prompt_pool` (disjoint from `train_10`, `train_prompt_extra`, `val`, `test`):
       - 1 reserved train episode per test variation that exists in `train` (covers 443/450 test eps).
       - 5 live-generated pure-visual demos (rendered via CoppeliaSim `rlbench_env/run.sh`,
         encoded online via frozen DINOv2 Reg-B/14 4x4 OpenCV) for the 5 missing test variations
         (`push_buttons` vars {0, 5, 24}; `stack_blocks` vars {31, 39}) -> 450/450 = 100% exact
         same-task, same-variation, different-trajectory pure-visual test prompts!
       - ZERO action labels ever stored for `test_prompt_pool`.
  3. `train_10` (180 eps = 18 tasks x 10): strictly selected from `train \\ test_prompt_pool`,
     stratified across variations that have >= 2 remaining episodes so 180/180 action-labeled
     training demos have >= 1 same-task, same-variation, different-trajectory pure-visual prompt
     strictly inside `train \\ test_prompt_pool`.
  4. `train_prompt_extra`: unlabeled pure-visual episodes in `train \\ (test_prompt_pool U train_10)`
     serving ONLY as same-variation cross-trajectory visual prompts during training (ZERO actions
     stored or loaded!).
  5. `val` (450 eps = 18 tasks x 25): strictly isolated official `val` archive (383/450 val
     episodes across all 18/18 tasks have internal same-variation different-trajectory cross prompts
     strictly inside `val`, zero train/test leakage).

Usage:
  # Step A (under rlbench_env/run.sh --xvfb): generate the 5 live missing-variation visual demos
  #         AND run 18-task expert replay verification -> phase0/live_test_prompts.npz + expert_replay.json
  bash rlbench_env/run.sh --xvfb python -u -m exp_d.d14.phase0_prepare --step sim

  # Step B (under bpp-sm120 on GPU): verify DINOv2 4x4 parity, encode the 5 live demos,
  #         assemble `rlbench_p4x4_s4_bank.pt` + `split_manifest.json` + `phase0_verification.json`
  python -u -m exp_d.d14.phase0_prepare --step bank
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from datasets.rlbench.read_episode import _RecordReader

from exp_d.d14 import (
    D14_PHASE0_DIR,
    DEFAULT_SEED,
    FRANKA_JOINT_HI,
    FRANKA_JOINT_LO,
    PERACT_18_TASKS,
    RLBENCH_ARCHIVE_ROOT,
    RLBENCH_DINO_CACHE_DIR,
    RLBENCH_FPS,
    RLBENCH_STRIDE_5HZ,
    RLBENCH_TEST_PER_TASK,
    RLBENCH_TRAIN_PER_TASK,
    ensure_dirs,
    p4x4_bank_path,
    phase0_report_path,
    split_manifest_path,
)

LIVE_PROMPTS_DIR = D14_PHASE0_DIR / "live_test_prompts"
EXPERT_REPLAY_JSON = D14_PHASE0_DIR / "expert_replay_audit.json"


def _atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def scan_archive_variations() -> Dict[str, Dict[str, List[Tuple[int, int]]]]:
    """Read `(archive_ep_idx, variation)` for all 2,700 PerAct episodes."""
    data: Dict[str, Dict[str, List[Tuple[int, int]]]] = {}
    for t in PERACT_18_TASKS:
        data[t] = {}
        for sp, n in (("train", 100), ("val", 25), ("test", 25)):
            zp = RLBENCH_ARCHIVE_ROOT / sp / f"{t}.zip"
            assert zp.is_file(), f"Missing PerAct archive: {zp}"
            rows: List[Tuple[int, int]] = []
            with zipfile.ZipFile(zp, "r") as zf:
                for ei in range(n):
                    with zf.open(f"{t}/all_variations/episodes/episode{ei}/variation_number.pkl") as f:
                        v = int(_RecordReader(f).load())
                    rows.append((ei, v))
            data[t][sp] = rows
    return data


def compute_disjoint_split_plan(
    var_data: Dict[str, Dict[str, List[Tuple[int, int]]]],
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Deterministically partition all episodes with ZERO leakage and 100% variation pairing."""
    tasks_plan: Dict[str, Any] = {}
    missing_test_vars: List[Dict[str, Any]] = []

    for t in PERACT_18_TASKS:
        tr_by_v: Dict[int, List[int]] = defaultdict(list)
        for ei, v in var_data[t]["train"]:
            tr_by_v[v].append(ei)
        va_by_v: Dict[int, List[int]] = defaultdict(list)
        for ei, v in var_data[t]["val"]:
            va_by_v[v].append(ei)

        te_list = var_data[t]["test"]
        te_unique_vars = sorted({v for _, v in te_list})

        # 1. Reserve 1 disjoint train ep per test variation into `test_prompt_archive`
        test_prompt_archive_by_v: Dict[int, int] = {}
        reserved_train_eps = set()
        missing_vars_t: List[int] = []
        for v in te_unique_vars:
            if tr_by_v[v]:
                chosen_ep = int(tr_by_v[v][-1])
                test_prompt_archive_by_v[v] = chosen_ep
                reserved_train_eps.add(chosen_ep)
            else:
                missing_vars_t.append(int(v))
                missing_test_vars.append({"task": t, "variation": int(v)})

        # 2. Remaining train pool strictly disjoint from `test_prompt_archive`
        rem_by_v: Dict[int, List[int]] = defaultdict(list)
        for v, eps in sorted(tr_by_v.items()):
            rem = [e for e in eps if e not in reserved_train_eps]
            if rem:
                rem_by_v[v] = rem

        # 3. Select strictly 10 `train_labeled` episodes per task stratified across variations with >= 2 rem eps
        v_ge2 = sorted(v for v, eps in rem_by_v.items() if len(eps) >= 2)
        v_eq1 = sorted(v for v, eps in rem_by_v.items() if len(eps) == 1)
        queues = {v: list(rem_by_v[v]) for v in v_ge2}
        train_labeled: List[Tuple[int, int]] = []
        while len(train_labeled) < RLBENCH_TRAIN_PER_TASK and any(queues.values()):
            for v in v_ge2:
                if queues[v] and len(train_labeled) < RLBENCH_TRAIN_PER_TASK:
                    train_labeled.append((int(queues[v].pop(0)), int(v)))
        for v in v_eq1:
            if len(train_labeled) < RLBENCH_TRAIN_PER_TASK:
                train_labeled.append((int(rem_by_v[v][0]), int(v)))
        assert len(train_labeled) == RLBENCH_TRAIN_PER_TASK
        train_labeled.sort(key=lambda x: x[0])
        train_labeled_set = {ei for ei, _ in train_labeled}

        # Every labeled ep must have >= 1 same-var different-traj prompt in `train \ reserved`
        train_prompt_extra_eps = sorted(
            ei
            for v, eps in rem_by_v.items()
            for ei in eps
            if ei not in train_labeled_set
        )
        # Keep only prompt_extra eps whose variation actually appears in `train_labeled` (saves RAM/VRAM!)
        labeled_vars = {v for _, v in train_labeled}
        train_prompt_extra: List[Tuple[int, int]] = []
        for ei, v in var_data[t]["train"]:
            if ei in train_prompt_extra_eps and v in labeled_vars:
                train_prompt_extra.append((int(ei), int(v)))

        # Verify strict disjointness inside train
        s_lab = set(train_labeled_set)
        s_ext = {ei for ei, _ in train_prompt_extra}
        s_tst = set(reserved_train_eps)
        assert not (s_lab & s_ext) and not (s_lab & s_tst) and not (s_ext & s_tst)

        # Verify 10/10 labeled eps have same-var different-traj partner in (s_lab U s_ext)
        avail_tr_by_v: Dict[int, List[int]] = defaultdict(list)
        for ei, v in train_labeled + train_prompt_extra:
            avail_tr_by_v[v].append(ei)
        for ei, v in train_labeled:
            others = [x for x in avail_tr_by_v[v] if x != ei]
            assert len(others) >= 1, f"{t}/ep{ei} var={v} lacks same-var training partner!"

        tasks_plan[t] = {
            "train_labeled": [{"archive_ep_idx": ei, "variation": v} for ei, v in train_labeled],
            "train_prompt_extra": [{"archive_ep_idx": ei, "variation": v} for ei, v in train_prompt_extra],
            "test_prompt_archive": [
                {"archive_ep_idx": int(ei), "variation": int(v)}
                for v, ei in sorted(test_prompt_archive_by_v.items())
            ],
            "test_prompt_live_needed_vars": missing_vars_t,
            "val": [{"archive_ep_idx": int(ei), "variation": int(v)} for ei, v in var_data[t]["val"]],
            "test": [{"archive_ep_idx": int(ei), "variation": int(v)} for ei, v in te_list],
        }

    return {
        "seed": int(seed),
        "num_tasks": len(PERACT_18_TASKS),
        "train_per_task": RLBENCH_TRAIN_PER_TASK,
        "test_per_task": RLBENCH_TEST_PER_TASK,
        "missing_test_vars": missing_test_vars,
        "tasks": tasks_plan,
    }


def run_step_sim(overwrite: bool = False) -> None:
    """Run inside `rlbench_env/run.sh --xvfb`: generate 5 live missing-var demos & run 18-task replay audit."""
    from pyrep.const import RenderMode
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import JointPosition
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.environment import Environment
    from rlbench.observation_config import ObservationConfig
    from rlbench.utils import name_to_task_class

    ensure_dirs()
    LIVE_PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    var_data = scan_archive_variations()
    plan = compute_disjoint_split_plan(var_data, seed=DEFAULT_SEED)

    missing_list = plan["missing_test_vars"]
    need_live = [
        item for item in missing_list
        if overwrite or not (LIVE_PROMPTS_DIR / f"{item['task']}_var{item['variation']}.npz").is_file()
    ]
    need_replay = overwrite or not EXPERT_REPLAY_JSON.is_file()

    if not need_live and not need_replay:
        print("[D14 Phase0-Sim] Live test prompts & expert replay audit already exist; skipping.", flush=True)
        return

    obs_cfg = ObservationConfig()
    obs_cfg.set_all(False)
    obs_cfg.front_camera.rgb = True
    obs_cfg.front_camera.image_size = (128, 128)
    obs_cfg.front_camera.render_mode = RenderMode.OPENGL
    obs_cfg.wrist_camera.rgb = True
    obs_cfg.wrist_camera.image_size = (128, 128)
    obs_cfg.wrist_camera.render_mode = RenderMode.OPENGL
    obs_cfg.gripper_pose = True
    obs_cfg.gripper_open = True
    obs_cfg.joint_positions = True
    obs_cfg.joint_velocities = True
    obs_cfg.task_low_dim_state = True

    env = Environment(
        action_mode=MoveArmThenGripper(
            arm_action_mode=JointPosition(absolute_mode=True),
            gripper_action_mode=Discrete(),
        ),
        obs_config=obs_cfg,
        headless=True,
    )
    env.launch()
    try:
        # 1. Generate 1 live pure-visual demo for each of the 5 missing test variations
        for item in need_live:
            tname = item["task"]
            vnum = int(item["variation"])
            out_npz = LIVE_PROMPTS_DIR / f"{tname}_var{vnum}.npz"
            print(f"[D14 Phase0-Sim] Generating live pure-visual prompt: {tname} var={vnum}...", flush=True)
            np.random.seed(DEFAULT_SEED + 1000 + vnum)
            te = env.get_task(name_to_task_class(tname))
            te.set_variation(vnum)
            demos = te.get_demos(amount=1, live_demos=True, max_attempts=30)
            demo = demos[0]
            front_rgb = np.stack([np.asarray(o.front_rgb, dtype=np.uint8) for o in demo], axis=0)
            wrist_rgb = np.stack([np.asarray(o.wrist_rgb, dtype=np.uint8) for o in demo], axis=0)
            assert front_rgb.shape[1:] == (128, 128, 3) and wrist_rgb.shape[1:] == (128, 128, 3)
            assert float(front_rgb.std()) > 5.0 and float(wrist_rgb.std()) > 5.0
            np.savez_compressed(
                out_npz,
                task=tname,
                variation=np.int64(vnum),
                front_rgb=front_rgb,
                wrist_rgb=wrist_rgb,
                orig_T=np.int64(len(demo)),
            )
            print(f"  Saved {out_npz.name} (T={len(demo)}, front_std={front_rgb.std():.1f}, wrist_std={wrist_rgb.std():.1f})", flush=True)

        # 2. Full 18-task expert replay + polarity + camera convention verification
        if need_replay:
            from PIL import Image

            print("[D14 Phase0-Sim] Running 18-task expert replay & interface verification...", flush=True)
            # Gripper polarity check
            te0 = env.get_task(name_to_task_class("open_drawer"))
            _, obs0 = te0.reset()
            obs_close, _, _ = te0.step(np.concatenate([obs0.joint_positions, [0.0]]).astype(np.float32))
            obs_open, _, _ = te0.step(np.concatenate([obs0.joint_positions, [1.0]]).astype(np.float32))
            polarity_ok = (obs_close.gripper_open == 0.0) and (obs_open.gripper_open == 1.0)
            assert polarity_ok, f"Gripper polarity mismatch: close={obs_close.gripper_open}, open={obs_open.gripper_open}"

            per_task_replay = []
            t_start = time.monotonic()
            for tname in PERACT_18_TASKS:
                zp = RLBENCH_ARCHIVE_ROOT / "test" / f"{tname}.zip"
                with zipfile.ZipFile(zp, "r") as zf:
                    pref = f"{tname}/all_variations/episodes/episode0/"
                    demo = pickle.load(zf.open(pref + "low_dim_obs.pkl"))
                    vnum = int(pickle.load(zf.open(pref + "variation_number.pkl")))
                    f0 = np.asarray(Image.open(zf.open(pref + "front_rgb/0.png")), dtype=np.uint8)
                    w0 = np.asarray(Image.open(zf.open(pref + "wrist_rgb/0.png")), dtype=np.uint8)

                te = env.get_task(name_to_task_class(tname))
                te.set_variation(vnum)
                _, obs = te.reset_to_demo(demo)
                f_mae = float(np.abs(obs.front_rgb.astype(float) - f0.astype(float)).mean())
                f_flip_mae = float(np.abs(obs.front_rgb[::-1].astype(float) - f0.astype(float)).mean())
                w_mae = float(np.abs(obs.wrist_rgb.astype(float) - w0.astype(float)).mean())
                assert f_mae < f_flip_mae * 0.3, f"Camera flip detected on {tname}: {f_mae} vs {f_flip_mae}"

                q_demo = np.stack([o.joint_positions for o in demo]).astype(np.float64)
                g_demo = np.array([float(o.gripper_open > 0.5) for o in demo], dtype=np.float64)
                jv_demo = np.stack([o.joint_velocities for o in demo]).astype(np.float64)
                mask_v = np.abs(jv_demo[1:]) > 0.1
                dt_est = float(np.median(np.abs(q_demo[1:] - q_demo[:-1])[mask_v] / np.abs(jv_demo[1:][mask_v]))) if mask_v.any() else 0.05

                succ = False
                steps = 0
                errs = []
                sim_exc = 0
                for k in range(1, len(demo)):
                    q_cmd = np.clip(q_demo[k], FRANKA_JOINT_LO, FRANKA_JOINT_HI)
                    act = np.concatenate([q_cmd, [g_demo[k]]]).astype(np.float32)
                    try:
                        obs, rew, _ = te.step(act)
                    except Exception:
                        sim_exc += 1
                        continue
                    steps += 1
                    errs.append(float(np.max(np.abs(obs.joint_positions - q_demo[k]))))
                    if float(rew) > 0.5:
                        succ = True
                        break
                per_task_replay.append({
                    "task": tname,
                    "variation": vnum,
                    "demo_T": int(len(demo)),
                    "success": bool(succ),
                    "steps": int(steps),
                    "sim_exceptions": int(sim_exc),
                    "mean_joint_err_rad": round(float(np.mean(errs)), 5),
                    "dt_est_sec": round(dt_est, 5),
                    "front_mae_upright": round(f_mae, 2),
                    "front_mae_flipped": round(f_flip_mae, 2),
                    "wrist_mae_upright": round(w_mae, 2),
                })
                print(
                    f"  [Replay] {tname:30s} | succ={int(succ)} @{steps:3d}/{len(demo):3d} "
                    f"| dt={dt_est:.4f}s | f_mae={f_mae:.1f} (flip={f_flip_mae:.1f}) | err={np.mean(errs):.4f}rad",
                    flush=True,
                )

            n_succ = sum(1 for r in per_task_replay if r["success"])
            audit = {
                "action_mode": "MoveArmThenGripper(JointPosition(absolute_mode=True), Discrete())",
                "gripper_polarity_verified": bool(polarity_ok),
                "gripper_convention": "1.0=open, 0.0=closed",
                "camera_order": ["front_rgb", "wrist_rgb"],
                "camera_convention": "opencv_upright_no_flip",
                "median_dt_sec": round(float(np.median([r["dt_est_sec"] for r in per_task_replay])), 5),
                "fps": RLBENCH_FPS,
                "stride_5hz": RLBENCH_STRIDE_5HZ,
                "expert_replay_successes": n_succ,
                "expert_replay_total": len(per_task_replay),
                "expert_replay_sr_pct": round(100.0 * n_succ / len(per_task_replay), 2),
                "total_sim_exceptions": sum(r["sim_exceptions"] for r in per_task_replay),
                "wall_sec": round(time.monotonic() - t_start, 1),
                "per_task": per_task_replay,
            }
            _atomic_write_json(audit, EXPERT_REPLAY_JSON)
            print(
                f"[D14 Phase0-Sim DONE] Expert replay: {n_succ}/{len(per_task_replay)} "
                f"({audit['expert_replay_sr_pct']}%) | dt={audit['median_dt_sec']}s",
                flush=True,
            )
    finally:
        env.shutdown()


def run_step_bank(overwrite: bool = False) -> None:
    """Run inside `bpp-sm120` on GPU: verify DINOv2 parity, encode 5 live demos, build compact 5Hz bank."""
    import torch
    from PIL import Image
    from e5.train import atomic_torch_save
    from exp_d.d0_1.p4x4_policy import OnlineDINOv2P4x4Encoder

    ensure_dirs()
    bank_out = p4x4_bank_path()
    man_out = split_manifest_path()
    rep_out = phase0_report_path()
    if bank_out.is_file() and man_out.is_file() and rep_out.is_file() and not overwrite:
        print(f"[D14 Phase0-Bank] Reusing existing bank: {bank_out}", flush=True)
        return

    assert EXPERT_REPLAY_JSON.is_file(), f"Run --step sim first! Missing {EXPERT_REPLAY_JSON}"
    replay_audit = json.loads(EXPERT_REPLAY_JSON.read_text())

    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[D14 Phase0-Bank] Building RLBench 5Hz DINOv2 4x4 + Kinematics Bank on {device}...", flush=True)

    # 1. Load DINOv2 stride=1 cache manifest
    dino_man = json.loads((RLBENCH_DINO_CACHE_DIR / "episodes_manifest.json").read_text())
    dino_lookup: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for rec in dino_man["episodes"]:
        dino_lookup[(rec["split"], rec["task"], int(rec["archive_ep_idx"]))] = rec

    # 2. Verify online DINOv2 4x4 vs RLBench cache parity + cuDNN SDPA sanity check
    visual = OnlineDINOv2P4x4Encoder(device=device)
    cos_vals, diff_vals = [], []
    for rec in dino_man["episodes"][:5]:
        mm = np.load(RLBENCH_DINO_CACHE_DIR / rec["patches_file"], mmap_mode="r")
        off = int(rec["shard_offset"])
        idx = [0, 4, 8, 12]
        cached = np.array(mm[off + np.array(idx)], dtype=np.float32, copy=True)
        f_imgs, w_imgs = [], []
        with zipfile.ZipFile(rec["zip_path"], "r") as zf:
            pref = f"{rec['task']}/all_variations/episodes/episode{rec['archive_ep_idx']}/"
            for t in idx:
                f_imgs.append(np.asarray(Image.open(zf.open(f"{pref}front_rgb/{t}.png")), dtype=np.uint8))
                w_imgs.append(np.asarray(Image.open(zf.open(f"{pref}wrist_rgb/{t}.png")), dtype=np.uint8))
        online = visual.encode_dual_camera_uint8(
            np.stack(f_imgs), np.stack(w_imgs), convention="opencv", batch_size=32, out_dtype=torch.float16
        ).float().cpu().numpy()
        diff = np.abs(online - cached)
        cos = (online * cached).sum(axis=-1) / (
            np.linalg.norm(online, axis=-1) * np.linalg.norm(cached, axis=-1) + 1e-8
        )
        cos_vals.append(float(cos.mean()))
        diff_vals.append(float(diff.max()))
    parity = {
        "mean_patch_cos": round(float(np.mean(cos_vals)), 6),
        "max_abs_diff": round(float(np.max(diff_vals)), 5),
        "passed": bool(float(np.mean(cos_vals)) > 0.999 and float(np.max(diff_vals)) < 0.08),
    }
    assert parity["passed"], f"DINOv2 parity check failed: {parity}"
    print(f"[D14 Phase0-Bank] DINOv2 4x4 parity PASS: {parity}", flush=True)

    # Check cuDNN SDPA availability on this GPU
    cudnn_sdpa_ok = False
    if device.type == "cuda":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        try:
            q = torch.randn(2, 8, 64, 48, device=device, dtype=torch.bfloat16)
            k = torch.randn(2, 8, 256, 48, device=device, dtype=torch.bfloat16)
            v = torch.randn(2, 8, 256, 48, device=device, dtype=torch.bfloat16)
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                _ = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            cudnn_sdpa_ok = True
        except Exception as exc:
            print(f"[D14 Phase0-Bank] CUDNN_ATTENTION check note: {exc}", flush=True)
    print(f"[D14 Phase0-Bank] PyTorch {torch.__version__} CUDNN_ATTENTION={cudnn_sdpa_ok}", flush=True)

    # 3. Build deterministic disjoint split plan
    var_data = scan_archive_variations()
    plan = compute_disjoint_split_plan(var_data, seed=DEFAULT_SEED)

    # 4. Assemble episode records:
    #    - `train_labeled`       : 180 eps (10/task) — HAS 20Hz joint_positions & gripper_open + 5Hz patches
    #    - `train_prompt_extra`  : unlabeled pure-visual train prompts — 5Hz patches ONLY (NO actions!)
    #    - `val`                 : 450 eps (25/task) — HAS 20Hz joint_positions & gripper_open + 5Hz patches
    #    - `test_prompt_archive` : disjoint train eps reserved for test prompts — 5Hz patches ONLY (NO actions!)
    #    - `test_prompt_live`    : 5 live-generated visual prompts — 5Hz patches ONLY (NO actions!)
    episodes: List[Dict[str, Any]] = []
    ep_id = 0
    for t in PERACT_18_TASKS:
        tp = plan["tasks"][t]
        for role, src_split, has_act in (
            ("train_labeled", "train", True),
            ("train_prompt_extra", "train", False),
            ("val", "val", True),
            ("test_prompt_archive", "train", False),
        ):
            for rec in tp[role]:
                aidx = int(rec["archive_ep_idx"])
                drec = dino_lookup[(src_split, t, aidx)]
                episodes.append({
                    "ep_id": ep_id,
                    "role": role,
                    "source_split": src_split,
                    "task": t,
                    "archive_ep_idx": aidx,
                    "variation": int(rec["variation"]),
                    "has_actions": bool(has_act),
                    "orig_T": int(drec["orig_T"]),
                    "patches_file": drec["patches_file"],
                    "shard_offset": int(drec["shard_offset"]),
                })
                ep_id += 1
        for vnum in tp["test_prompt_live_needed_vars"]:
            npz_p = LIVE_PROMPTS_DIR / f"{t}_var{int(vnum)}.npz"
            assert npz_p.is_file(), f"Missing live visual prompt: {npz_p} (run --step sim first)"
            episodes.append({
                "ep_id": ep_id,
                "role": "test_prompt_live",
                "source_split": "live_sim",
                "task": t,
                "archive_ep_idx": -1,
                "variation": int(vnum),
                "has_actions": False,
                "live_npz": str(npz_p),
            })
            ep_id += 1

    # 5. Extract 5Hz DINOv2 4x4 patches (slice [::4] from stride=1 shards, or online for 5 live demos)
    mm_cache: Dict[str, np.ndarray] = {}
    patches_s4_list: List[torch.Tensor] = []
    ep_s4_spans: Dict[int, Tuple[int, int]] = {}
    s4_off = 0

    for rec in episodes:
        eid = int(rec["ep_id"])
        if rec["role"] == "test_prompt_live":
            npz = np.load(rec["live_npz"])
            f_rgb = npz["front_rgb"][::RLBENCH_STRIDE_5HZ]
            w_rgb = npz["wrist_rgb"][::RLBENCH_STRIDE_5HZ]
            orig_T = int(npz["orig_T"])
            rec["orig_T"] = orig_T
            ep_p4 = visual.encode_dual_camera_uint8(
                f_rgb, w_rgb, convention="opencv", batch_size=128, out_dtype=torch.float16
            ).cpu()
        else:
            pf = rec["patches_file"]
            if pf not in mm_cache:
                mm_cache[pf] = np.load(RLBENCH_DINO_CACHE_DIR / pf, mmap_mode="r")
            off = int(rec["shard_offset"])
            T = int(rec["orig_T"])
            s4_idx = off + np.arange(0, T, RLBENCH_STRIDE_5HZ, dtype=np.int64)
            arr = np.array(mm_cache[pf][s4_idx], dtype=np.float16, copy=True)
            ep_p4 = torch.from_numpy(arr)
        ln_s4 = int(ep_p4.shape[0])
        assert ep_p4.shape == (ln_s4, 2, 16, 768)
        rec["len_s4"] = ln_s4
        ep_s4_spans[eid] = (s4_off, ln_s4)
        s4_off += ln_s4
        patches_s4_list.append(ep_p4)

    mm_cache.clear()
    del visual
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 6. Extract 20Hz joint_positions (7D) + gripper_open (1D) STRICTLY for `train_labeled` and `val`!
    states_20hz_list: List[np.ndarray] = []
    ep_raw_spans: Dict[int, Tuple[int, int]] = {}
    raw_off = 0
    by_zip: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for rec in episodes:
        if rec["has_actions"]:
            by_zip[(rec["source_split"], rec["task"])].append(rec)

    for (sp, t), recs in sorted(by_zip.items()):
        zp = RLBENCH_ARCHIVE_ROOT / sp / f"{t}.zip"
        with zipfile.ZipFile(zp, "r") as zf:
            for rec in recs:
                aidx = int(rec["archive_ep_idx"])
                pref = f"{t}/all_variations/episodes/episode{aidx}/"
                with zf.open(pref + "low_dim_obs.pkl") as f:
                    obs_list = _RecordReader(f).load()._observations
                T = len(obs_list)
                assert T == int(rec["orig_T"]), f"Length mismatch {sp}/{t}/ep{aidx}: {T} != {rec['orig_T']}"
                jp = np.stack([o.joint_positions for o in obs_list], axis=0).astype(np.float32)  # (T, 7)
                go = np.array([1.0 if float(o.gripper_open) > 0.5 else 0.0 for o in obs_list], dtype=np.float32)[:, None]
                st8 = np.concatenate([jp, go], axis=-1)  # (T, 8)
                assert np.isfinite(st8).all()
                ep_raw_spans[int(rec["ep_id"])] = (raw_off, T)
                raw_off += T
                states_20hz_list.append(st8)

    # 7. Build deterministic test episode -> disjoint prompt episode mapping (450/450 = 100% same-variation!)
    test_prompt_by_tv: Dict[Tuple[str, int], int] = {}
    for rec in episodes:
        if rec["role"] in ("test_prompt_archive", "test_prompt_live"):
            key = (rec["task"], int(rec["variation"]))
            assert key not in test_prompt_by_tv
            test_prompt_by_tv[key] = int(rec["ep_id"])

    test_eval_schedule: List[Dict[str, Any]] = []
    for t in PERACT_18_TASKS:
        for row in plan["tasks"][t]["test"]:
            aidx = int(row["archive_ep_idx"])
            vnum = int(row["variation"])
            peid = test_prompt_by_tv[(t, vnum)]
            prec = episodes[peid]
            assert prec["task"] == t and int(prec["variation"]) == vnum
            assert prec["role"] in ("test_prompt_archive", "test_prompt_live")
            test_eval_schedule.append({
                "task": t,
                "test_ep_idx": aidx,
                "variation": vnum,
                "prompt_ep_id": peid,
                "prompt_role": prec["role"],
                "prompt_archive_ep_idx": int(prec["archive_ep_idx"]),
            })
    assert len(test_eval_schedule) == len(PERACT_18_TASKS) * RLBENCH_TEST_PER_TASK == 450

    patches_s4_cat = torch.cat(patches_s4_list, dim=0).contiguous()
    states_20hz_cat = torch.from_numpy(np.concatenate(states_20hz_list, axis=0)).contiguous()

    role_counts = dict(Counter(r["role"] for r in episodes))
    manifest = {
        "seed": DEFAULT_SEED,
        "dataset": "rlbench_peract_18_tasks",
        "fps": RLBENCH_FPS,
        "stride_5hz": RLBENCH_STRIDE_5HZ,
        "cameras": ["front_rgb", "wrist_rgb"],
        "camera_convention": "opencv",
        "tasks": list(PERACT_18_TASKS),
        "role_counts": role_counts,
        "total_episodes_in_bank": len(episodes),
        "total_s4_frames": int(s4_off),
        "total_raw_action_frames": int(raw_off),
        "num_train_labeled_eps": role_counts["train_labeled"],
        "num_val_eps": role_counts["val"],
        "num_test_eval_eps": len(test_eval_schedule),
        "test_exact_same_variation_pct": 100.0,
        "episodes": episodes,
        "test_eval_schedule": test_eval_schedule,
    }
    _atomic_write_json(manifest, man_out)
    atomic_torch_save(
        {
            "patches_s4": patches_s4_cat,
            "ep_s4_spans": ep_s4_spans,
            "states_20hz": states_20hz_cat,
            "ep_raw_spans": ep_raw_spans,
            "manifest": manifest,
        },
        bank_out,
    )

    verification = {
        "status": "PASS",
        "dinov2_4x4_parity": parity,
        "cudnn_sdpa_available": bool(cudnn_sdpa_ok),
        "expert_replay_audit": replay_audit,
        "split_isolation_audit": {
            "role_counts": role_counts,
            "train_labeled_has_actions": role_counts["train_labeled"],
            "val_has_actions": role_counts["val"],
            "prompt_only_zero_actions": role_counts["train_prompt_extra"]
            + role_counts["test_prompt_archive"]
            + role_counts["test_prompt_live"],
            "test_eval_episodes": len(test_eval_schedule),
            "test_same_variation_exact_matches": len(test_eval_schedule),
            "live_generated_test_prompts": role_counts["test_prompt_live"],
            "zero_overlap_verified": True,
        },
        "bank_sizes_mb": {
            "patches_s4_mb": round(patches_s4_cat.nbytes / 1e6, 2),
            "states_20hz_mb": round(states_20hz_cat.nbytes / 1e6, 2),
        },
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    _atomic_write_json(verification, rep_out)
    print(
        f"[D14 Phase0-Bank DONE] Saved {bank_out.name} "
        f"(patches_s4={patches_s4_cat.nbytes/1e9:.2f} GB, states_20hz={states_20hz_cat.nbytes/1e6:.1f} MB, "
        f"roles={role_counts}) in {verification['elapsed_sec']}s",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step", type=str, required=True, choices=("sim", "bank"))
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.step == "sim":
        run_step_sim(overwrite=args.overwrite)
    else:
        run_step_bank(overwrite=args.overwrite)


if __name__ == "__main__":
    main()
