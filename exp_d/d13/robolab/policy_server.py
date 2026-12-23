#!/usr/bin/env python3
"""MsgPack WebSocket Policy Server for D13-RoboLab (runs in `env/train/e4_chain/bin/python`).

Implements a zero-dependency RFC-6455 binary WebSocket server compatible 100% with RoboLab's
official `robolab.eval.websocket_transport.MsgPackWebSocketTransport` (`MsgPackNumpy` wire
format + initial binary metadata handshake).

Architecture:
  - Loads frozen `OnlineDINOv2P4x4Encoder` (`convention="opencv"`, exact `extract_droid.py` parity)
    and trained `DroidCompactPolicy` (`best.pt`).
  - Pre-projects all unseen `test_prompt` demos (and optional `real_demo` DROID 1.0.1 prompts)
    onto GPU at startup (`M_d: (M, 32, 384)`).
  - Maintains per-env 5 Hz (`stride=3`) visual observation history so `[prev_5hz, cur_5hz]`
    matches training bit-for-bit!
  - Supports BOTH single-env requests (standard RoboLab `InferenceClient`) AND batched multi-env
    requests (`batch=True`, evaluating all active RoboLab parallel envs in 1 GPU forward pass!).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import signal
import socket
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import msgpack
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d0_1.p4x4_policy import OnlineDINOv2P4x4Encoder
from exp_d.d13.robolab import (
    ALL_FIVE_MODELS,
    DEFAULT_SEED,
    ROBOLAB_ACTION_HORIZON,
    ROBOLAB_CACHE_DIR,
    ROBOLAB_EXEC_HORIZON,
    ROBOLAB_REAL_PROMPT_DIR,
    ROBOLAB_STRIDE_5HZ,
    robolab_chunk_cache_path,
    robolab_policy_dir,
)
from exp_d.d13.robolab.policy import load_droid_policy_from_ckpt

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


# ---------------------------------------------------------------------------
# Exact MsgPackNumpy compatibility with robolab/eval/websocket_transport.py
# ---------------------------------------------------------------------------

def _encode_numpy(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        if not obj.flags.c_contiguous:
            obj = np.ascontiguousarray(obj)
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    raise TypeError(f"Unsupported type: {type(obj)!r}")


def _decode_numpy(obj: dict) -> Any:
    if b"__ndarray__" in obj:
        arr = np.frombuffer(obj[b"data"], dtype=np.dtype(obj[b"dtype"])).copy()
        return arr.reshape(tuple(obj[b"shape"]))
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def mp_pack(obj: Any) -> bytes:
    return msgpack.packb(obj, default=_encode_numpy)


def mp_unpack(data: bytes) -> Any:
    return msgpack.unpackb(data, object_hook=_decode_numpy, strict_map_key=False)


# ---------------------------------------------------------------------------
# Minimal RFC-6455 Binary WebSocket Connection (stdlib-only, Python 3.10+)
# ---------------------------------------------------------------------------

def _recv_exact(conn: socket.socket, n: int) -> bytes:
    chunks = []
    got = 0
    while got < n:
        buf = conn.recv(n - got)
        if not buf:
            raise ConnectionError("EOF on WebSocket")
        chunks.append(buf)
        got += len(buf)
    return b"".join(chunks)


def ws_handshake(conn: socket.socket) -> bool:
    req = b""
    while b"\r\n\r\n" not in req:
        chunk = conn.recv(4096)
        if not chunk:
            return False
        req += chunk
        if len(req) > 65536:
            return False
    lines = req.decode("utf-8", errors="ignore").split("\r\n")
    headers = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    key = headers.get("sec-websocket-key")
    if not key:
        return False
    accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode("ascii")).digest()).decode("ascii")
    resp = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
    )
    conn.sendall(resp.encode("ascii"))
    return True


def ws_send_frame(conn: socket.socket, payload: bytes, opcode: int = 0x2) -> None:
    n = len(payload)
    header = bytearray([0x80 | (opcode & 0x0F)])
    if n < 126:
        header.append(n)
    elif n < 65536:
        header.append(126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", n))
    conn.sendall(bytes(header) + payload)


def ws_recv_message(conn: socket.socket) -> Optional[bytes]:
    fragments: List[bytes] = []
    while True:
        hdr = _recv_exact(conn, 2)
        b1, b2 = hdr[0], hdr[1]
        fin = bool(b1 & 0x80)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        length = b2 & 0x7F
        if length == 126:
            length = struct.unpack("!H", _recv_exact(conn, 2))[0]
        elif length == 127:
            length = struct.unpack("!Q", _recv_exact(conn, 8))[0]
        mask_key = _recv_exact(conn, 4) if masked else None
        payload = _recv_exact(conn, length) if length > 0 else b""
        if masked and mask_key is not None and payload:
            arr = np.frombuffer(payload, dtype=np.uint8).copy()
            mk = np.frombuffer(mask_key, dtype=np.uint8)
            arr ^= mk[np.arange(len(arr)) & 3]
            payload = arr.tobytes()

        if opcode == 0x8:  # close
            try:
                ws_send_frame(conn, b"", opcode=0x8)
            except Exception:
                pass
            return None
        if opcode == 0x9:  # ping -> pong
            ws_send_frame(conn, payload, opcode=0xA)
            continue
        if opcode == 0xA:  # pong
            continue
        fragments.append(payload)
        if fin:
            return b"".join(fragments)


# ---------------------------------------------------------------------------
# D13-RoboLab Batched Inference Engine
# ---------------------------------------------------------------------------

class D13RoboLabEngine:
    def __init__(
        self,
        *,
        model_key: str,
        checkpoint: Path,
        chunk_cache: Path,
        p4x4_bank: Path,
        prompt_mode: str,
        device: torch.device,
        real_prompts_path: Optional[Path] = None,
        seed: int = DEFAULT_SEED,
        use_bf16: bool = True,
    ):
        assert prompt_mode in ("default", "shifted", "counterfactual", "no_demo", "real_demo")
        self.model_key = model_key
        self.prompt_mode = prompt_mode
        self.device = device
        self.seed = int(seed)
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")

        t0 = time.monotonic()
        self.visual = OnlineDINOv2P4x4Encoder(device=device)
        self.policy, self.payload = load_droid_policy_from_ckpt(checkpoint, device=device)
        self.policy.eval()

        # Load test_prompt demo pools & pre-project into reader space on GPU
        p_pl = torch.load(p4x4_bank, map_location="cpu", weights_only=False)
        c_pl = torch.load(chunk_cache, map_location="cpu", weights_only=False)
        manifest = p_pl["manifest"]
        self.tasks: List[str] = list(manifest["tasks"])
        self.cf_map: Dict[str, Optional[str]] = {}
        test_ids_by_task: Dict[str, List[int]] = {t: [] for t in self.tasks}
        for r in manifest["episodes"]:
            tn = str(r["task"])
            self.cf_map[tn] = r.get("cf_partner")
            if r["split"] == "test_prompt":
                test_ids_by_task[tn].append(int(r["ep_id"]))

        self.sim_prompts_proj: Dict[str, List[torch.Tensor]] = {}
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with torch.inference_mode():
            for tn in self.tasks:
                eids = sorted(test_ids_by_task[tn])
                proj_list: List[torch.Tensor] = []
                for eid in eids:
                    co, cl = c_pl["ep_chunk_spans"][eid]
                    pm = c_pl["chunk_latents"][co : co + cl].float().to(device)  # (M, 32, 768)
                    with amp_ctx:
                        md = self.policy.project_demo_tokens(pm.unsqueeze(0), chunk_pad_mask=None)
                    proj_list.append(md.squeeze(0).float().contiguous())  # (M, 32, 384)
                self.sim_prompts_proj[tn] = proj_list

            self.real_prompts_proj: Dict[str, List[torch.Tensor]] = {}
            if prompt_mode == "real_demo":
                assert real_prompts_path is not None and real_prompts_path.is_file(), (
                    f"Missing real_prompts file: {real_prompts_path}"
                )
                r_pl = torch.load(real_prompts_path, map_location="cpu", weights_only=False)
                for tn, plist in r_pl["by_task"].items():
                    r_list: List[torch.Tensor] = []
                    for item in plist:
                        pm = item["chunks_32x768"].float().to(device)
                        with amp_ctx:
                            md = self.policy.project_demo_tokens(pm.unsqueeze(0), chunk_pad_mask=None)
                        r_list.append(md.squeeze(0).float().contiguous())
                    self.real_prompts_proj[tn] = r_list

        # Per-(task, env_id) 5Hz observation history buffer (stores recent raw-step 4x4 features)
        self._obs_hist: Dict[Tuple[str, int], List[torch.Tensor]] = {}
        self._req_count = 0
        self._lock = threading.Lock()
        print(
            f"[D13RoboLabServer:{model_key}] Ready mode={prompt_mode} tasks={len(self.tasks)} "
            f"prompts/task={[len(v) for v in self.sim_prompts_proj.values()][:4]}... "
            f"dev={device} startup={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    def _select_demo_proj(self, task_name: str, prompt_slot: int) -> Optional[torch.Tensor]:
        if self.prompt_mode == "no_demo":
            return None
        if self.prompt_mode == "real_demo":
            pool = self.real_prompts_proj.get(task_name) or []
            if not pool:
                return None
            return pool[prompt_slot % len(pool)]
        if self.prompt_mode == "counterfactual":
            src = self.cf_map.get(task_name)
            if not src:
                idx = (self.tasks.index(task_name) + 1) % len(self.tasks)
                src = self.tasks[idx]
            pool = self.sim_prompts_proj[src]
            return pool[prompt_slot % len(pool)]
        if self.prompt_mode == "shifted":
            pool = self.sim_prompts_proj[task_name]
            # Offset prompt slot by half the pool so shifted always uses a disjoint prompt slot
            return pool[(prompt_slot + max(1, len(pool) // 2)) % len(pool)]
        # default
        pool = self.sim_prompts_proj[task_name]
        return pool[prompt_slot % len(pool)]

    @torch.inference_mode()
    def handle_request(self, req: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            cmd = req.get("cmd", "infer")
            if cmd == "reset":
                task = str(req.get("task", ""))
                env_ids = req.get("env_ids")
                if env_ids is None:
                    self._obs_hist.clear()
                else:
                    for eid in env_ids:
                        self._obs_hist.pop((task, int(eid)), None)
                return {"status": "ok"}

            # Support both batched (N_active) and single-env inference cleanly
            has_explicit_prev = False
            prev_ext_imgs = None
            prev_wri_imgs = None
            if req.get("batched", False):
                ext_imgs = np.asarray(req["exterior_images"], dtype=np.uint8)   # (B, H, W, 3)
                wri_imgs = np.asarray(req["wrist_images"], dtype=np.uint8)      # (B, H, W, 3)
                if "prev_exterior_images" in req and "prev_wrist_images" in req:
                    prev_ext_imgs = np.asarray(req["prev_exterior_images"], dtype=np.uint8)
                    prev_wri_imgs = np.asarray(req["prev_wrist_images"], dtype=np.uint8)
                    has_explicit_prev = True
                q_pos = np.asarray(req["joint_positions"], dtype=np.float32)    # (B, 7)
                g_pos = np.asarray(req["gripper_positions"], dtype=np.float32)  # (B, 1)
                task = str(req["task"])
                env_ids = [int(x) for x in req["env_ids"]]
                prompt_slots = [int(x) for x in req["prompt_slots"]]
                step_idx = int(req.get("step", 0))
                episode_idx = int(req.get("episode_idx", 0))
            else:
                ext_imgs = np.asarray(req["exterior_image"], dtype=np.uint8)[None, ...]
                wri_imgs = np.asarray(req["wrist_image"], dtype=np.uint8)[None, ...]
                if "prev_exterior_image" in req and "prev_wrist_image" in req:
                    prev_ext_imgs = np.asarray(req["prev_exterior_image"], dtype=np.uint8)[None, ...]
                    prev_wri_imgs = np.asarray(req["prev_wrist_image"], dtype=np.uint8)[None, ...]
                    has_explicit_prev = True
                q_pos = np.asarray(req["joint_position"], dtype=np.float32).reshape(1, 7)
                g_pos = np.asarray(req["gripper_position"], dtype=np.float32).reshape(1, 1)
                task = str(req.get("task", self.tasks[0]))
                env_ids = [int(req.get("env_id", 0))]
                prompt_slots = [int(req.get("prompt_slot", 0))]
                step_idx = int(req.get("step", 0))
                episode_idx = int(req.get("episode_idx", 0))

            B = len(env_ids)
            # 1 & 2. Encode dual-view RGB with exact `convention="opencv"` DINOv2 4x4 parity
            # When client provides exact `t - 3` (`dt=0.20s`, 5Hz) prev frames, encode [prev, cur]
            # in ONE batched DINOv2 call for bit-exact parity with `dataset_bank.py`!
            if has_explicit_prev and prev_ext_imgs is not None and prev_wri_imgs is not None:
                both_ext = np.concatenate([prev_ext_imgs, ext_imgs], axis=0)
                both_wri = np.concatenate([prev_wri_imgs, wri_imgs], axis=0)
                both_p4 = self.visual.encode_dual_camera_uint8(
                    both_ext, both_wri, convention="opencv", batch_size=64, out_dtype=torch.float32
                )  # (2B, 2, 16, 768)
                obs_4x4 = torch.stack([both_p4[:B], both_p4[B:]], dim=1)  # (B, 2, 2, 16, 768)
            else:
                cur_p4 = self.visual.encode_dual_camera_uint8(
                    ext_imgs, wri_imgs, convention="opencv", batch_size=64, out_dtype=torch.float32
                )  # (B, 2, 16, 768)
                obs_list: List[torch.Tensor] = []
                for i, eid in enumerate(env_ids):
                    key = (task, eid)
                    hist = self._obs_hist.get(key)
                    if hist is None or step_idx == 0:
                        hist = [cur_p4[i]]
                    else:
                        hist.append(cur_p4[i])
                        if len(hist) > 4:
                            hist = hist[-4:]
                    self._obs_hist[key] = hist
                    prev_f = hist[-2] if len(hist) >= 2 else hist[-1]
                    obs_list.append(torch.stack([prev_f, hist[-1]], dim=0))
                obs_4x4 = torch.stack(obs_list, dim=0)  # (B, 2, 2, 16, 768)

            proprio_8d = torch.from_numpy(np.concatenate([q_pos, g_pos], axis=-1)).to(
                device=self.device, dtype=torch.float32
            )  # (B, 8)

            # 3. Deterministic per-(episode, env, step) DDIM noise for strict paired reproducibility
            noises = []
            for i, eid in enumerate(env_ids):
                gen = torch.Generator(device="cpu").manual_seed(
                    (self.seed * 100003 + episode_idx * 997 + eid * 131 + step_idx) & 0x7FFFFFFF
                )
                noises.append(torch.randn((ROBOLAB_ACTION_HORIZON, 8), generator=gen))
            init_noise = torch.stack(noises, dim=0).to(self.device)

            # 4. Assemble pre-projected demo batch
            no_demo = (self.prompt_mode == "no_demo")
            demo_batch = None
            pad_mask = None
            if not no_demo:
                demos = [self._select_demo_proj(task, sl) for sl in prompt_slots]
                if any(d is None for d in demos):
                    no_demo = True
                else:
                    M_max = max(int(d.shape[0]) for d in demos)
                    K, D = demos[0].shape[1], demos[0].shape[2]
                    demo_batch = torch.zeros((B, M_max, K, D), device=self.device, dtype=torch.float32)
                    pad_mask = torch.ones((B, M_max), device=self.device, dtype=torch.bool)
                    for i, d in enumerate(demos):
                        m = int(d.shape[0])
                        demo_batch[i, :m] = d
                        pad_mask[i, :m] = False

            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if self.use_bf16
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with amp_ctx:
                pred = self.policy.predict_action_droid(
                    obs_4x4=obs_4x4,
                    proprio_8d=proprio_8d,
                    precomputed_demo=demo_batch,
                    chunk_pad_mask=pad_mask,
                    no_demo=no_demo,
                    init_noise=init_noise,
                    need_weights=True,
                )

            act_delta = pred["action_8d"].float().cpu().numpy()  # (B, H_pred, 8)
            # Convert relative joint delta -> absolute joint targets for RoboLab DroidJointPositionActionCfg
            act_abs = act_delta.copy()
            act_abs[:, :, :7] = q_pos[:, None, :] + act_delta[:, :, :7]
            act_abs[:, :, 7] = np.clip(act_delta[:, :, 7], 0.0, 1.0)
            sink_mass = float(pred["sink_mass"].mean().item())
            max_w = float(pred["weights"].max(dim=-1).values.mean().item())
            self._req_count += B

            if req.get("batched", False):
                return {"actions": act_abs, "sink_mass": sink_mass, "max_w": max_w}
            return {"actions": act_abs[0], "sink_mass": sink_mass, "max_w": max_w}


def serve_websocket(engine: D13RoboLabEngine, host: str, port: int) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(16)
    srv.settimeout(1.0)
    stop_flag = threading.Event()

    def _sig_handler(signum, frame):
        stop_flag.set()

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    metadata = {
        "server": "D13RoboLabWebSocketServer",
        "model": engine.model_key,
        "prompt_mode": engine.prompt_mode,
        "open_loop_horizon": ROBOLAB_EXEC_HORIZON,
        "action_horizon": ROBOLAB_ACTION_HORIZON,
    }
    print(f"[D13RoboLabServer] Listening on ws://{host}:{port} (PID={os.getpid()})", flush=True)

    def _client_loop(conn: socket.socket) -> None:
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if not ws_handshake(conn):
                return
            # Send initial binary metadata handshake (required by MsgPackWebSocketTransport!)
            ws_send_frame(conn, mp_pack(metadata), opcode=0x2)
            while not stop_flag.is_set():
                raw = ws_recv_message(conn)
                if raw is None:
                    break
                req = mp_unpack(raw)
                resp = engine.handle_request(req)
                ws_send_frame(conn, mp_pack(resp), opcode=0x2)
        except ConnectionError:
            pass
        except Exception as e:
            print(f"[D13RoboLabServer] Client error: {type(e).__name__}: {e}", flush=True)
        finally:
            try:
                conn.close()
            except Exception:
                pass

    try:
        while not stop_flag.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            t = threading.Thread(target=_client_loop, args=(conn,), daemon=True)
            t.start()
    finally:
        srv.close()
        print(f"[D13RoboLabServer] Shutdown cleanly (total requests served={engine._req_count})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, required=True, choices=ALL_FIVE_MODELS)
    p.add_argument("--prompt-mode", type=str, required=True, choices=("default", "shifted", "counterfactual", "no_demo", "real_demo"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--chunk-cache", type=Path, default=None)
    p.add_argument("--p4x4-bank", type=Path, default=ROBOLAB_CACHE_DIR / "robolab_p4x4_s3_bank.pt")
    p.add_argument("--real-prompts", type=Path, default=None)
    args = p.parse_args()

    ckpt = args.checkpoint or (robolab_policy_dir(args.model, args.seed) / "best.pt")
    cc = args.chunk_cache or robolab_chunk_cache_path(args.model, args.seed)
    rp = args.real_prompts or (ROBOLAB_REAL_PROMPT_DIR / f"{args.model}_s{args.seed}_real_prompts_32x768.pt")
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    engine = D13RoboLabEngine(
        model_key=args.model,
        checkpoint=ckpt,
        chunk_cache=cc,
        p4x4_bank=args.p4x4_bank,
        prompt_mode=args.prompt_mode,
        device=dev,
        real_prompts_path=(rp if args.prompt_mode == "real_demo" else None),
        seed=args.seed,
    )
    serve_websocket(engine, args.host, args.port)


if __name__ == "__main__":
    main()
