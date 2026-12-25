#!/usr/bin/env python3
"""D13.2 RoboLab Frozen Encoding, 38.47M Policy Training & Closed-Loop Server (Isaac Sim 5.0).

Strictly reuses D13's exact 300-demo RoboLab training bank (`robolab_p4x4_s3_bank.pt`: 10 tasks x 30
train / 9 val / 11 unseen `test_prompt`) and exact curated `real_prompts_manifest.json` (real-world
DROID 1.0.1 videos), while isolating ALL D13.2 chunk caches, policies, and eval results under
`exp_d/d13_2/outputs/robolab/`.

Evaluates ONLY the 3 required protocols (NO CF, NO NoDemo):
  - `default`   : N = 240 (10 tasks x 8 envs x 3 runs)
  - `shifted`   : N = 240 (10 tasks x 8 envs x 3 runs, +/-6cm, +/-30 deg)
  - `real_demo` : N = 160 (10 tasks x 8 envs x 2 runs, real DROID 1.0.1 video prompts)

Uses `load_d13_2_frozen_encoder` so ALL 5 arms (`LAM` ungated, `A/B` E0-native, `C/D` DINO Top-2+6)
use their exact pretraining gating rule consistently on BOTH RoboLab demos and real DROID videos!
"""

from __future__ import annotations

import argparse
import json
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e5.diffusion import EMAModel
from e7.train import get_cosine_schedule_with_min_ratio

from exp_d.d2 import (
    DEFAULT_ALPHA_M_INIT,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_DROPOUT,
    DEFAULT_EMA_DECAY,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR,
    DEFAULT_MIN_LR,
    DEFAULT_SELF_RATIO,
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
    DINO_DIM,
    GATE_DOWNSTREAM_VAL_SINK_MAX,
    GATE_DOWNSTREAM_WRONG_CROSS_MIN,
    NUM_SPATIAL_TOKENS,
)
from exp_d.d13.robolab.dataset_bank import RoboLabFrozenChunkBank
from exp_d.d13.robolab.policy import DroidCompactPolicy
from exp_d.d13.robolab.policy_server import (
    D13RoboLabEngine,
    mp_pack,
    mp_unpack,
    ws_handshake,
    ws_recv_message,
    ws_send_frame,
)
from exp_d.d13.robolab.train_policy import evaluate_validation_droid

from exp_d.d13_2 import (
    D13_2_ROBOLAB_CACHE_DIR,
    D13_2_ROBOLAB_REAL_PROMPT_DIR,
    D13_2_VARIANTS,
    D13_ROBOLAB_CACHE_DIR,
    D13_ROBOLAB_REAL_PROMPT_DIR,
    DEFAULT_SEED,
    ROBOLAB_ACTION_DIM,
    ROBOLAB_ACTION_HORIZON,
    ROBOLAB_EVAL_PROTOCOLS,
    ROBOLAB_EXEC_HORIZON,
    ROBOLAB_PROPRIO_DIM,
    ensure_dirs,
    resolve_droid_cache_dir,
    resolve_model_artifacts,
    robolab_chunk_cache_path,
    robolab_policy_dir,
    robolab_real_prompts_path,
)
from exp_d.d13_2.model import load_d13_2_frozen_encoder

SHARED_P4X4_BANK = D13_ROBOLAB_CACHE_DIR / "robolab_p4x4_s3_bank.pt"
SHARED_REAL_MANIFEST = D13_ROBOLAB_REAL_PROMPT_DIR / "real_prompts_manifest.json"
EXPECTED_DROID_POLICY_PARAMS = 38_472_425


@torch.inference_mode()
def encode_robolab_for_model(
    model_key: str,
    *,
    seed: int = DEFAULT_SEED,
    device: torch.device = torch.device("cuda:0"),
    droid_cache_dir: Path | None = None,
    overwrite: bool = False,
) -> Tuple[Path, Path]:
    """Encode RoboLab sim demos + curated real DROID prompts with D13.2 frozen encoder."""
    assert SHARED_P4X4_BANK.is_file(), f"Missing shared RoboLab p4x4 bank: {SHARED_P4X4_BANK}"
    assert SHARED_REAL_MANIFEST.is_file(), f"Missing shared real_prompts_manifest: {SHARED_REAL_MANIFEST}"

    sim_out = robolab_chunk_cache_path(model_key, seed)
    real_out = robolab_real_prompts_path(model_key, seed)
    if sim_out.is_file() and real_out.is_file() and not overwrite:
        print(f"[D13.2 RoboLabEncode:{model_key}] Reusing existing caches ({sim_out.name}, {real_out.name})", flush=True)
        return sim_out, real_out

    art = resolve_model_artifacts(model_key, seed=seed)
    enc_ckpt = Path(art["encoder_ckpt"])
    assert enc_ckpt.is_file(), f"Missing frozen encoder ckpt: {enc_ckpt}"
    enc, enc_pl = load_d13_2_frozen_encoder(enc_ckpt, device=device)
    enc.eval()
    print(
        f"[D13.2 RoboLabEncode:{model_key}] Loaded frozen encoder saliency_mode={enc.saliency_mode} "
        f"active_cell={enc.active_cell_reuse}",
        flush=True,
    )

    # 1. Encode all 500 RoboLab sim episodes (exact same bank & splits as D13)
    if not sim_out.is_file() or overwrite:
        t0 = time.monotonic()
        bank = torch.load(SHARED_P4X4_BANK, map_location="cpu", weights_only=False)
        patches_s3: torch.Tensor = bank["patches_s3"]
        ep_s3_spans = bank["ep_s3_spans"]
        episodes = bank["manifest"]["episodes"]

        chunk_list: List[torch.Tensor] = []
        ep_chunk_spans: Dict[int, tuple] = {}
        c_off = 0
        for rec in episodes:
            eid = int(rec["ep_id"])
            off, ln = ep_s3_spans[eid]
            ep_s3 = patches_s3[off : off + ln]
            pm = enc.encode_s4_episode_to_chunks(ep_s3, batch_chunks=128, use_bf16=True).half().cpu()
            m = int(pm.shape[0])
            assert pm.shape == (m, NUM_SPATIAL_TOKENS, DINO_DIM)
            ep_chunk_spans[eid] = (c_off, m)
            c_off += m
            chunk_list.append(pm)

        chunk_latents = torch.cat(chunk_list, dim=0).contiguous()
        atomic_torch_save(
            {
                "model_key": model_key,
                "label": art["label"],
                "saliency_mode": enc.saliency_mode,
                "encoder_ckpt": str(enc_ckpt),
                "chunk_latents": chunk_latents,
                "ep_chunk_spans": ep_chunk_spans,
                "total_chunks": int(c_off),
            },
            sim_out,
        )
        print(
            f"[D13.2 RoboLabEncode:{model_key}] Saved {sim_out.name} "
            f"({c_off:,} chunks, {chunk_latents.nbytes / 1e6:.1f} MB) in {time.monotonic()-t0:.1f}s",
            flush=True,
        )

    # 2. Encode exact same curated Real-DROID 1.0.1 prompts (5 per task x 10 tasks)
    if not real_out.is_file() or overwrite:
        t0 = time.monotonic()
        curated = json.loads(SHARED_REAL_MANIFEST.read_text())
        droid_dir = resolve_droid_cache_dir(droid_cache_dir)
        mm_cache: Dict[str, np.ndarray] = {}
        by_task: Dict[str, List[Dict[str, Any]]] = {}
        for tn, plist in curated.items():
            t_out = []
            for rec in plist:
                eid = int(rec["ep_id"])
                ln = int(rec["length"])
                c_ext = rec["cameras"]["exterior_1_left"]
                c_wri = rec["cameras"]["wrist_left"]
                for ci in (c_ext, c_wri):
                    pf = ci["patches_file"]
                    if pf not in mm_cache:
                        mm_cache[pf] = np.load(droid_dir / pf, mmap_mode="r")
                arr_ext = np.array(
                    mm_cache[c_ext["patches_file"]][c_ext["shard_offset"] : c_ext["shard_offset"] + ln],
                    dtype=np.float16, copy=True,
                )
                arr_wri = np.array(
                    mm_cache[c_wri["patches_file"]][c_wri["shard_offset"] : c_wri["shard_offset"] + ln],
                    dtype=np.float16, copy=True,
                )
                ep_s3 = torch.from_numpy(np.stack([arr_ext, arr_wri], axis=1))  # (ln, 2, 16, 768)
                pm = enc.encode_s4_episode_to_chunks(ep_s3, batch_chunks=128, use_bf16=True)[:48].half().cpu()
                assert pm.shape[1:] == (NUM_SPATIAL_TOKENS, DINO_DIM)
                t_out.append({"ep_id": eid, "task_text": rec["task_text"], "chunks_32x768": pm})
            by_task[tn] = t_out
        mm_cache.clear()
        atomic_torch_save(
            {
                "model_key": model_key,
                "saliency_mode": enc.saliency_mode,
                "seed": int(seed),
                "by_task": by_task,
            },
            real_out,
        )
        print(f"[D13.2 RoboLabRealPrompts:{model_key}] Saved {real_out.name} in {time.monotonic()-t0:.1f}s", flush=True)

    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return sim_out, real_out


def train_robolab_policy_for_model(
    model_key: str,
    *,
    seed: int = DEFAULT_SEED,
    total_steps: int = 20_000,
    val_every: int = 2_000,
    batch_size: int = 256,
    lr: float = DEFAULT_LR,
    overwrite: bool = False,
) -> Path:
    """Train exact unmodified 38.47M DroidCompactPolicy on D13's 300 RoboLab demos."""
    out_dir = robolab_policy_dir(model_key, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "best.pt").is_file() and (out_dir / "val_gate.json").is_file() and not overwrite:
        print(f"[D13.2 RoboLabPolicy] Skipping completed {model_key}/s{seed} ({out_dir})", flush=True)
        return out_dir / "best.pt"

    seed_everything(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cc_path = robolab_chunk_cache_path(model_key, seed)
    assert SHARED_P4X4_BANK.is_file(), f"Missing p4x4 bank: {SHARED_P4X4_BANK}"
    assert cc_path.is_file(), f"Missing chunk cache: {cc_path}"

    bank = RoboLabFrozenChunkBank(
        p4x4_bank_path=SHARED_P4X4_BANK,
        chunk_cache_path=cc_path,
        device=device,
        seed=seed,
        self_ratio=DEFAULT_SELF_RATIO,
    )
    policy = DroidCompactPolicy(
        action_normalizer=bank.action_normalizer,
        proprio_normalizer=bank.proprio_normalizer,
        dropout=DEFAULT_DROPOUT,
        demo_alpha_init=DEFAULT_ALPHA_M_INIT,
    ).to(device)
    n_params = policy.total_trainable_params()
    assert n_params == EXPECTED_DROID_POLICY_PARAMS, (
        f"DroidCompactPolicy param count mismatch: {n_params:,} != {EXPECTED_DROID_POLICY_PARAMS:,}"
    )
    print(
        f"[D13.2 RoboLabPolicy:{model_key}] trainable={n_params/1e6:.2f}M ({n_params:,}) "
        f"steps={total_steps} bs={batch_size} lr={lr}",
        flush=True,
    )

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    ema = EMAModel(trainable_params, decay=DEFAULT_EMA_DECAY, min_decay=0.0, update_after_step=0, foreach=True)
    opt = torch.optim.AdamW(
        trainable_params, lr=lr, betas=(DEFAULT_BETA1, DEFAULT_BETA2), weight_decay=DEFAULT_WEIGHT_DECAY
    )
    sched = get_cosine_schedule_with_min_ratio(
        opt,
        num_warmup_steps=DEFAULT_WARMUP_STEPS,
        num_training_steps=total_steps,
        min_lr_ratio=DEFAULT_MIN_LR / lr,
    )

    config = {
        "model": model_key,
        "seed": int(seed),
        "total_steps": int(total_steps),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "trainable_params": int(n_params),
        "action_dim": ROBOLAB_ACTION_DIM,
        "proprio_dim": ROBOLAB_PROPRIO_DIM,
        "action_horizon": ROBOLAB_ACTION_HORIZON,
        "tasks": bank.tasks,
        "p4x4_bank": str(SHARED_P4X4_BANK),
        "chunk_cache": str(cc_path),
    }
    atomic_write_json(config, out_dir / "config.json")

    rng = np.random.default_rng(seed + 777)
    t_start = time.monotonic()
    t_win = t_start
    loss_acc = 0.0
    n_acc = 0
    best_mse = float("inf")
    best_step = 0
    best_val: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )

    for step in range(1, total_steps + 1):
        policy.train()
        batch = bank.sample_train_batch(batch_size, rng)
        opt.zero_grad(set_to_none=True)
        with amp_ctx:
            out = policy.compute_loss_droid(
                obs_4x4=batch["obs_4x4"],
                proprio_8d=batch["proprio_8d"],
                actions_8d=batch["actions_8d"],
                precomputed_demo_768=batch["precomputed_demo_768"],
                chunk_pad_mask=batch["chunk_pad_mask"],
            )
            loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, DEFAULT_GRAD_CLIP)
        opt.step()
        sched.step()
        ema.step(trainable_params)

        loss_acc += float(loss.item())
        n_acc += 1

        if step % 500 == 0 or step == 1:
            dt = max(time.monotonic() - t_win, 1e-6)
            print(
                f"[D13.2 RLPolicy:{model_key}] step={step}/{total_steps} "
                f"loss={loss_acc/n_acc:.5f} lr={sched.get_last_lr()[0]:.2e} "
                f"({n_acc/dt:.2f} it/s, elapsed={time.monotonic()-t_start:.0f}s)",
                flush=True,
            )
            loss_acc = 0.0
            n_acc = 0
            t_win = time.monotonic()

        if step % val_every == 0 or step == total_steps:
            ema.store(trainable_params)
            ema.copy_to(trainable_params)
            val_m = evaluate_validation_droid(policy, bank, batch_size=128, ddim_max_samples=512)
            history.append({"step": step, **val_m})
            print(
                f"  [VAL:{model_key} @{step}] cross_mse8={val_m['cross_mse8']:.5f} "
                f"W/C={val_m['wrong_over_cross']:.3f}x sink={val_m['val_sink_mass']:.4f}",
                flush=True,
            )
            if val_m["cross_mse8"] < best_mse:
                best_mse = val_m["cross_mse8"]
                best_step = step
                best_val = dict(val_m)
                atomic_torch_save(
                    {
                        "policy_state_dict": {k: v.cpu() for k, v in policy.state_dict().items()},
                        "action_normalizer": policy.action_normalizer.state_payload(),
                        "proprio_normalizer": policy.proprio_normalizer.state_payload(),
                        "config": config,
                        "step": step,
                        "val_metrics": best_val,
                    },
                    out_dir / "best.pt",
                )
            ema.restore(trainable_params)
            atomic_write_json(
                {"config": config, "best_step": best_step, "best_val": best_val, "history": history},
                out_dir / "metrics.json",
            )

    passed = (
        best_val.get("val_sink_mass", 1.0) <= GATE_DOWNSTREAM_VAL_SINK_MAX
        and best_val.get("wrong_over_cross", 0.0) >= GATE_DOWNSTREAM_WRONG_CROSS_MIN
    )
    gate = {
        "model": model_key,
        "seed": int(seed),
        "passed": bool(passed),
        "best_step": int(best_step),
        "best_cross_mse8": best_val.get("cross_mse8"),
        "val_sink_mass": best_val.get("val_sink_mass"),
        "wrong_over_cross": best_val.get("wrong_over_cross"),
        "nodemo_over_cross": best_val.get("nodemo_over_cross"),
        "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
    }
    atomic_write_json(gate, out_dir / "val_gate.json")
    print(f"[D13.2 RoboLab Gate 2 | {model_key}] PASS={passed} | {gate}", flush=True)
    return out_dir / "best.pt"


def serve_robolab_ws(
    model_key: str,
    prompt_mode: str,
    *,
    seed: int = DEFAULT_SEED,
    host: str = "127.0.0.1",
    port: int = 18300,
) -> None:
    """Run D13-compatible MsgPack WebSocket policy server using D13.2 artifacts."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = robolab_policy_dir(model_key, seed) / "best.pt"
    cc = robolab_chunk_cache_path(model_key, seed)
    rp = robolab_real_prompts_path(model_key, seed)

    engine = D13RoboLabEngine(
        model_key=model_key,
        checkpoint=ckpt,
        chunk_cache=cc,
        p4x4_bank=SHARED_P4X4_BANK,
        prompt_mode=prompt_mode,
        device=device,
        real_prompts_path=rp,
        seed=seed,
    )

    metadata = {
        "model": model_key,
        "prompt_mode": prompt_mode,
        "action_horizon": ROBOLAB_ACTION_HORIZON,
        "exec_horizon": ROBOLAB_EXEC_HORIZON,
        "tasks": engine.tasks,
    }
    meta_bytes = mp_pack(metadata)

    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_sock.bind((host, int(port)))
    srv_sock.listen(16)
    srv_sock.settimeout(1.0)
    print(f"[D13.2 RoboLabWS] Listening on ws://{host}:{port} ({model_key}/{prompt_mode})", flush=True)

    stop_evt = threading.Event()

    def _on_sig(signum, frame):
        stop_evt.set()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    def _handle_conn(conn: socket.socket) -> None:
        try:
            conn.settimeout(None)
            if not ws_handshake(conn):
                return
            ws_send_frame(conn, meta_bytes, opcode=0x2)
            while not stop_evt.is_set():
                msg = ws_recv_message(conn)
                if msg is None:
                    break
                req = mp_unpack(msg)
                resp = engine.handle_request(req)
                ws_send_frame(conn, mp_pack(resp), opcode=0x2)
        except (ConnectionError, BrokenPipeError, OSError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    try:
        while not stop_evt.is_set():
            try:
                conn, _ = srv_sock.accept()
            except socket.timeout:
                continue
            threading.Thread(target=_handle_conn, args=(conn,), daemon=True).start()
    finally:
        srv_sock.close()
        print(f"[D13.2 RoboLabWS] Stopped ({model_key}/{prompt_mode})", flush=True)


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cmd", type=str, required=True, choices=("encode", "train", "serve"))
    p.add_argument("--model", type=str, required=True, choices=D13_2_VARIANTS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--droid-cache-dir", type=Path, default=None)
    p.add_argument("--total-steps", type=int, default=20_000)
    p.add_argument("--prompt-mode", type=str, default="default", choices=ROBOLAB_EVAL_PROTOCOLS)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=18300)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.cmd == "encode":
        encode_robolab_for_model(
            args.model, seed=args.seed, device=device, droid_cache_dir=args.droid_cache_dir, overwrite=args.overwrite
        )
    elif args.cmd == "train":
        train_robolab_policy_for_model(
            args.model, seed=args.seed, total_steps=args.total_steps, overwrite=args.overwrite
        )
    elif args.cmd == "serve":
        serve_robolab_ws(
            args.model, args.prompt_mode, seed=args.seed, host=args.host, port=args.port
        )


if __name__ == "__main__":
    main()
