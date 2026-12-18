#!/usr/bin/env python3
"""Closed-Loop HandsOn Simulator Evaluation Suite for DEX2-1.

Runs real closed-loop rollouts inside HandsOn (`handson.evaluation --physics-backend newton`)
using the decoupled HTTP EEF52 Policy Server (`serve_policy.py`), evaluating:
  1. `t09_insert_peg` (`b03_peg_in_socket`): seen behavior, unseen initial peg/socket states.
  2. `t26_place_fruit_in_bucket` (`a01_fruit_to_bucket`): seen behavior, unseen initial states &
     cross-fruit Demo->Query swaps (e.g. banana/orange/pear demo on apple/fruit query).
  3. Closed-Loop Demo Swap: same Query seed tested with `correct_demo`, `wrong_demo` (different
     task), `random_demo`, and `no_demo`!

Note on Host Environment (documented in `handson_env/README.md`):
  - Server runs NVIDIA Driver 595.99.02; Isaac Sim 5.1.0 PhysX RTX rendering segfaults
    on R595 drivers, while Isaac Sim 6.0.1 + Newton supports `t09_insert_peg` and
    `t26_place_fruit_in_bucket` with full 3-camera RTX rendering and EEF52 control.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from dex.dex2 import ACTION_HORIZON, DEX1_AUDIT_DIR, GPU1_UUID, OUTPUT_DIR
from dex.dex2.train import atomic_write_json

HANDSON_RUN_SH = REPO_ROOT / "handson_env" / "run.sh"

TASK_MAP = {
    "t09_insert_peg": "b03_peg_in_socket",
    "t26_place_fruit_in_bucket": "a01_fruit_to_bucket",
}


def pick_demo_episode(
    episodes: List[Dict[str, Any]],
    source_task: str,
    *,
    split: str = "train",
    prefer_index: int = 0,
) -> int:
    cands = [e["dex1_ep_id"] for e in episodes if e["dex1_split"] == split and e["source_task"] == source_task]
    assert len(cands) > 0, f"No episodes for {source_task} in {split}"
    return int(cands[prefer_index % len(cands)])


def run_single_closed_loop_trial(
    *,
    ckpt_path: Path,
    sim_task: str,
    seed: int,
    demo_ep_id: int,
    demo_mode: str,
    out_dir: Path,
    gpu_phys_idx: str = "1",
    gpu_uuid: str = GPU1_UUID,
    max_policy_steps: int = 0,
    action_horizon: int = ACTION_HORIZON,
    ode_steps: int = 10,
) -> Dict[str, Any]:
    if (out_dir / "RESULT.json").is_file():
        return json.loads((out_dir / "RESULT.json").read_text())
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    meta_file = out_dir.parent / f".meta_{out_dir.name}.json"
    srv_log_file = out_dir.parent / f".srv_{out_dir.name}.log"
    meta_file.unlink(missing_ok=True)

    dino_python = REPO_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python"
    srv_python = str(dino_python) if dino_python.is_file() else sys.executable

    env_srv = os.environ.copy()
    env_srv["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    env_srv["HF_HUB_OFFLINE"] = "1"
    env_srv["TRANSFORMERS_OFFLINE"] = "1"
    srv_cmd = [
        srv_python,
        str(REPO_ROOT / "dex" / "dex2" / "serve_policy.py"),
        "--checkpoint", str(ckpt_path),
        "--demo-ep-id", str(demo_ep_id),
        "--demo-mode", demo_mode,
        "--ode-steps", str(ode_steps),
        "--metadata-output", str(meta_file),
    ]
    srv_log_fp = srv_log_file.open("w")
    srv = subprocess.Popen(srv_cmd, env=env_srv, stdout=srv_log_fp, stderr=subprocess.STDOUT, text=True)

    try:
        # Wait for server metadata ready (up to 180s for cold DINOv3/torch load)
        deadline = time.monotonic() + 180.0
        while not meta_file.is_file():
            if srv.poll() is not None:
                srv_log_fp.flush()
                out_log = srv_log_file.read_text() if srv_log_file.is_file() else ""
                raise RuntimeError(f"Policy server exited early ({srv.returncode}):\n{out_log}")
            if time.monotonic() > deadline:
                srv_log_fp.flush()
                out_log = srv_log_file.read_text() if srv_log_file.is_file() else ""
                raise TimeoutError(f"Timed out waiting for DEX2 policy server startup:\n{out_log}")
            time.sleep(0.5)

        meta = json.loads(meta_file.read_text())
        port = int(meta["port"])
        eval_cmd = [
            "bash",
            str(HANDSON_RUN_SH),
            "--gpu", str(gpu_phys_idx),
            "-m", "handson.evaluation",
            "--physics-backend", "newton",
            "--task", sim_task,
            "--policy-url", f"http://127.0.0.1:{port}",
            "--policy-metadata", str(meta_file),
            "--action-horizon", str(action_horizon),
            "--render-stride", str(action_horizon),
            "--seed", str(seed),
            "--output", str(out_dir),
        ]
        if max_policy_steps > 0:
            eval_cmd.extend(["--max-policy-steps", str(max_policy_steps)])

        print(
            f"[ClosedLoop] Running {sim_task} s={seed} demo={demo_ep_id}({demo_mode}) -> {out_dir.name}",
            flush=True,
        )
        import signal as _sig
        rc = -1
        for attempt in range(3):
            proc = subprocess.Popen(eval_cmd, start_new_session=True)
            try:
                rc = proc.wait(timeout=2700)
            except subprocess.TimeoutExpired:
                print(
                    f"[ClosedLoop] Timeout (>2700s) on {out_dir.name} attempt={attempt+1}, killing group...",
                    flush=True,
                )
                try:
                    os.killpg(proc.pid, _sig.SIGTERM)
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        os.killpg(proc.pid, _sig.SIGKILL)
                    except Exception:
                        pass
                rc = -9
            if rc == 0 and (out_dir / "RESULT.json").is_file():
                break
            print(
                f"[ClosedLoop] Attempt {attempt+1}/3 failed (rc={rc}) on {out_dir.name}, cleaning up and retrying...",
                flush=True,
            )
            if out_dir.exists():
                shutil.rmtree(out_dir)
            time.sleep(5.0)
        if rc != 0 or not (out_dir / "RESULT.json").is_file():
            raise RuntimeError(f"Closed-loop eval failed after retries (rc={rc}) at {out_dir}")
        result = json.loads((out_dir / "RESULT.json").read_text())
        return result
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
        srv_log_fp.close()
        srv_log_file.unlink(missing_ok=True)
        meta_file.unlink(missing_ok=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-root", type=str, default=str(OUTPUT_DIR / "checkpoints"))
    p.add_argument("--out-dir", type=str, default=str(OUTPUT_DIR / "eval_closed_loop"))
    p.add_argument(
        "--encoders",
        nargs="+",
        default=["xattn_preserve_res", "xattn_noreuse", "xattn_compact", "random_init", "no_demo"],
    )
    p.add_argument("--policy-seed", type=int, default=42)
    p.add_argument("--tasks", nargs="+", default=["t26_place_fruit_in_bucket", "t09_insert_peg"])
    p.add_argument("--env-seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--gpu", type=str, default="1")
    p.add_argument("--gpu-uuid", type=str, default=GPU1_UUID)
    p.add_argument("--max-policy-steps", type=int, default=0)
    p.add_argument("--run-demo-swap", action="store_true", default=True)
    p.add_argument("--no-demo-swap", dest="run_demo_swap", action="store_false")
    p.add_argument("--summary-name", type=str, default="closed_loop_summary.json")
    args = p.parse_args()

    episodes = json.loads((DEX1_AUDIT_DIR / "dex1_episodes.json").read_text())
    ckpt_root = Path(args.ckpt_root)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    for enc in args.encoders:
        ckpt = ckpt_root / enc / f"seed{args.policy_seed}" / "last_ema.pt"
        if not ckpt.is_file():
            print(f"[ClosedLoop] Missing {ckpt}, skipping.", flush=True)
            continue

        for sim_task in args.tasks:
            src_task = TASK_MAP[sim_task]
            other_src_task = "b03_peg_in_socket" if src_task == "a01_fruit_to_bucket" else "a01_fruit_to_bucket"

            for es in args.env_seeds:
                demo_ep = pick_demo_episode(episodes, src_task, split="train", prefer_index=es)
                trial_dir = out_root / enc / f"seed{args.policy_seed}" / sim_task / f"env_s{es}_correct"
                r = run_single_closed_loop_trial(
                    ckpt_path=ckpt,
                    sim_task=sim_task,
                    seed=es,
                    demo_ep_id=demo_ep,
                    demo_mode="real",
                    out_dir=trial_dir,
                    gpu_phys_idx=args.gpu,
                    gpu_uuid=args.gpu_uuid,
                    max_policy_steps=args.max_policy_steps,
                )
                records.append(
                    {
                        "encoder": enc,
                        "policy_seed": args.policy_seed,
                        "sim_task": sim_task,
                        "env_seed": es,
                        "demo_mode": "correct",
                        "demo_ep_id": demo_ep,
                        "success": bool(r.get("success", False)),
                        "steps": int(r.get("steps", 0)),
                        "stop_reason": r.get("stop_reason"),
                        "native_info": r.get("native_return", {}).get("info", {}),
                    }
                )

            # Closed-loop Demo Swap on seed=0 for main & key ablations
            if args.run_demo_swap and enc != "no_demo":
                wrong_ep = pick_demo_episode(episodes, other_src_task, split="train", prefer_index=0)
                for mode, d_ep in (("wrong", wrong_ep), ("random", 0)):
                    trial_dir = out_root / enc / f"seed{args.policy_seed}" / sim_task / f"env_s0_{mode}"
                    r = run_single_closed_loop_trial(
                        ckpt_path=ckpt,
                        sim_task=sim_task,
                        seed=0,
                        demo_ep_id=d_ep,
                        demo_mode=("real" if mode == "wrong" else "random"),
                        out_dir=trial_dir,
                        gpu_phys_idx=args.gpu,
                        gpu_uuid=args.gpu_uuid,
                        max_policy_steps=args.max_policy_steps,
                    )
                    records.append(
                        {
                            "encoder": enc,
                            "policy_seed": args.policy_seed,
                            "sim_task": sim_task,
                            "env_seed": 0,
                            "demo_mode": mode,
                            "demo_ep_id": d_ep,
                            "success": bool(r.get("success", False)),
                            "steps": int(r.get("steps", 0)),
                            "stop_reason": r.get("stop_reason"),
                            "native_info": r.get("native_return", {}).get("info", {}),
                        }
                    )

    atomic_write_json({"trials": records}, out_root / args.summary_name)
    print(f"[ClosedLoop] Completed {len(records)} trials -> {out_root / args.summary_name}", flush=True)


if __name__ == "__main__":
    main()
