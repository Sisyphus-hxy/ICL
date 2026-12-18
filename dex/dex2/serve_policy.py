#!/usr/bin/env python3
"""End-to-End HTTP Physical EEF52 Policy Server for HandsOn Closed-Loop Evaluation.

Strictly causal & zero-leakage closed-loop inference:
  1. At startup, decodes the assigned Demo episode's 3-view RGB MP4s (`front`,
     `wrist_left`, `wrist_right`) at 10 Hz (`stride=3`), extracts frozen DINOv3
     CLS + 4x4 spatial features, and encodes the full Demo video into temporal
     Dual-Rank latents `z_D = [z_op, z_res]` via the FROZEN DEX1 Encoder.
     (Optionally supports `random` or `none` Demo modes for closed-loop Demo Swap!)
  2. At each closed-loop control step (`POST /`), receives ONLY:
       - `state`: measured 52D EEF52 proprioception `p_t`
       - `front`, `wrist_left`, `wrist_right`: current 3-view RGB observations `o_t`
     NEVER reads future frames, GT actions, future states, or task ID!
  3. Returns `{"actions": (action_horizon, 52)}` physical world EEF52 commands @ 30 Hz.
"""

from __future__ import annotations

import argparse
import io
import json
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import av
import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from dinov3.vision import DINOv3VisualEncoder
from dex.dex1.models import DEXPretrainModel
from dex.dex2 import (
    ACTION_HORIZON,
    CACHE_DIR,
    DEMO_MAX_WINDOWS,
    DEMO_WINDOW_STRIDE,
    DEX1_AUDIT_DIR,
    DEX1_CKPT_DIR,
    HANDSON_DATASET_ROOT,
    STRIDE_10HZ,
    VIEWS,
    WINDOW_LEN,
)
from dex.dex2.models import DemoConditionedPolicy


def compute_demo_window_starts(length_10hz: int) -> np.ndarray:
    """Compute window start indices (at 10 Hz) covering the entire Demo video."""
    max_s = max(1, int(length_10hz) - 4)
    starts = np.arange(0, max_s, DEMO_WINDOW_STRIDE, dtype=np.int32)
    if len(starts) > DEMO_MAX_WINDOWS:
        pick = np.linspace(0, len(starts) - 1, DEMO_MAX_WINDOWS, dtype=np.int32)
        starts = np.unique(starts[pick])
    if len(starts) == 0:
        starts = np.zeros(1, dtype=np.int32)
    return starts


def decode_demo_3view_10hz(ep: Dict[str, Any], img_size: int = 224) -> np.ndarray:
    """Decode full 3-view Demo MP4s at stride=3 (10 Hz) resized to (T10, 3, 224, 224, 3)."""
    n_raw = int(ep["frames"])
    n_sub = (n_raw + STRIDE_10HZ - 1) // STRIDE_10HZ
    out = np.empty((n_sub, 3, img_size, img_size, 3), dtype=np.uint8)
    for v_idx, cam in enumerate(VIEWS):
        vpath = HANDSON_DATASET_ROOT / ep["video_paths"][cam]
        k = 0
        with av.open(str(vpath)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "SLICE"
            stream.thread_count = 1
            for f_i, frame in enumerate(container.decode(stream)):
                if f_i % STRIDE_10HZ == 0:
                    img = frame.to_ndarray(format="rgb24")
                    out[k, v_idx] = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
                    k += 1
        assert k == n_sub, f"Frame mismatch decoding demo {ep['episode_index']} {cam}: {k} != {n_sub}"
    return out


class ClosedLoopDEX2Engine:
    """Self-contained DINOv3 + Frozen DEX1 Encoder + Demo-Conditioned Policy engine."""

    def __init__(
        self,
        *,
        ckpt_path: Path,
        demo_ep_id: int,
        demo_mode: str = "real",  # "real" | "wrong" | "random" | "none"
        ode_steps: int = 10,
        device: torch.device,
    ):
        self.device = device
        self.ode_steps = int(ode_steps)
        self.demo_mode = str(demo_mode)

        # 1. Load Policy checkpoint & train-only norm stats
        pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = pl["config"]
        self.encoder_name = str(self.cfg["encoder"])
        self.use_demo = bool(self.cfg["use_demo"])
        self.action_horizon = int(self.cfg["action_horizon"])
        norm_stats = json.loads((CACHE_DIR / "kinematics_30hz" / "train_norm_stats_30hz.json").read_text())

        self.policy = DemoConditionedPolicy(
            norm_stats=norm_stats,
            d_model=self.cfg["d_model"],
            num_heads=self.cfg["num_heads"],
            action_horizon=self.action_horizon,
            num_read_queries=self.cfg["num_read_queries"],
            num_decoder_layers=self.cfg["num_decoder_layers"],
            dropout=0.0,
            use_demo=self.use_demo,
            obs_dropout=0.0,
        ).to(device).eval()
        self.policy.load_state_dict(pl["policy"], strict=True)

        # 2. Load Frozen DINOv3 ViT-B/16 visual backbone
        self.dino = DINOv3VisualEncoder(local_files_only=True).to(device).eval()
        mean_list = list(getattr(self.dino.processor, "image_mean", [0.485, 0.456, 0.406]))
        std_list = list(getattr(self.dino.processor, "image_std", [0.229, 0.224, 0.225]))
        self.mean_t = torch.tensor(mean_list, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std_t = torch.tensor(std_list, device=device, dtype=torch.float32).view(1, 3, 1, 1)

        # 3. Encode Demo video end-to-end from raw 3-view MP4s using Frozen DEX1 Encoder
        episodes = json.loads((DEX1_AUDIT_DIR / "dex1_episodes.json").read_text())
        self.demo_ep = episodes[int(demo_ep_id)]

        if (not self.use_demo) or self.demo_mode == "none":
            self.demo_z = torch.zeros((1, 1, 4, 512), device=device, dtype=torch.float32)
            self.demo_pad = torch.ones((1, 1), device=device, dtype=torch.bool)
        elif self.demo_mode == "random":
            # Random Gaussian demo matched to typical encoder RMS (~0.8)
            rng = np.random.default_rng(12345)
            self.demo_z = torch.from_numpy(rng.normal(0.0, 0.8, size=(1, 16, 4, 512)).astype(np.float32)).to(device)
            self.demo_pad = torch.zeros((1, 16), device=device, dtype=torch.bool)
        else:
            if self.encoder_name == "random_init":
                torch.manual_seed(999)
                dex1_model = DEXPretrainModel(variant="xattn_preserve_res").to(device).eval()
            else:
                dex1_ckpt = DEX1_CKPT_DIR / self.encoder_name / "seed42" / "last_ema.pt"
                d_pl = torch.load(dex1_ckpt, map_location="cpu", weights_only=False)
                dex1_model = DEXPretrainModel(variant=d_pl["config"]["variant"]).to(device).eval()
                dex1_model.load_state_dict(d_pl["model"], strict=True)
            for p in dex1_model.parameters():
                p.requires_grad_(False)

            demo_rgb = decode_demo_3view_10hz(self.demo_ep, img_size=224)  # (T10, 3, 224, 224, 3)
            T10 = len(demo_rgb)
            cls_seq, sp_seq = self._encode_dino_frames(demo_rgb.reshape(T10 * 3, 224, 224, 3))
            cls_seq = cls_seq.reshape(T10, 3, 768)
            sp_seq = sp_seq.reshape(T10, 3, 16, 768)

            starts = compute_demo_window_starts(T10)
            win = torch.arange(WINDOW_LEN, device=device, dtype=torch.long)[None, :]
            s_t = torch.from_numpy(starts.astype(np.int64)).to(device)[:, None]
            raw = s_t + win
            pad = raw >= T10
            clamped = raw.clamp(max=max(T10 - 1, 0))
            c_cls = cls_seq[clamped].masked_fill(pad[:, :, None, None], 0.0)
            c_sp = sp_seq[clamped].masked_fill(pad[:, :, None, None, None], 0.0)
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z_d = dex1_model.encode(c_cls, c_sp, pad, return_view_summaries=False)  # (M, 4, 512)
            self.demo_z = z_d.float().unsqueeze(0)
            self.demo_pad = torch.zeros((1, len(starts)), device=device, dtype=torch.bool)
            del dex1_model

    @torch.inference_mode()
    def _encode_dino_frames(self, imgs_nhwc: np.ndarray, batch_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
        N = imgs_nhwc.shape[0]
        cls_l, sp_l = [], []
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            x = torch.from_numpy(imgs_nhwc[s:e]).to(device=self.device, non_blocking=True)
            x = x.permute(0, 3, 1, 2).to(dtype=torch.float32).mul_(1.0 / 255.0)
            x = (x - self.mean_t) / self.std_t
            g, sp = self.dino.forward_pixel_values(x, autocast_dtype=torch.bfloat16)
            cls_l.append(g.float())
            sp_l.append(sp.float())
        return torch.cat(cls_l, dim=0), torch.cat(sp_l, dim=0)

    @torch.inference_mode()
    def predict(
        self,
        state52: np.ndarray,
        front: np.ndarray,
        wrist_left: np.ndarray,
        wrist_right: np.ndarray,
        seed: int = 0,
    ) -> np.ndarray:
        """Causal inference using ONLY `(o_t, p_t, z_D)` — ZERO prompt/task_id/future."""
        imgs = np.stack(
            [
                cv2.resize(front, (224, 224), interpolation=cv2.INTER_LINEAR),
                cv2.resize(wrist_left, (224, 224), interpolation=cv2.INTER_LINEAR),
                cv2.resize(wrist_right, (224, 224), interpolation=cv2.INTER_LINEAR),
            ],
            axis=0,
        )  # (3, 224, 224, 3)
        obs_cls, obs_sp = self._encode_dino_frames(imgs, batch_size=3)
        obs_cls = obs_cls.unsqueeze(0)   # (1, 3, 768)
        obs_sp = obs_sp.unsqueeze(0)     # (1, 3, 16, 768)
        st_t = torch.from_numpy(np.asarray(state52, dtype=np.float32)).to(self.device).unsqueeze(0)

        gen = torch.Generator(device=self.device).manual_seed(int(seed) & 0x7FFFFFFF)
        actions = self.policy.sample_actions(
            obs_cls,
            obs_sp,
            st_t,
            self.demo_z,
            self.demo_pad,
            num_steps=self.ode_steps,
            generator=gen,
        )
        return actions[0].cpu().numpy().astype(np.float32)


def run_server(
    engine: ClosedLoopDEX2Engine,
    *,
    ckpt_path: Path,
    metadata_output: Path,
    host: str = "127.0.0.1",
    port: int = 0,
) -> Tuple[ThreadingHTTPServer, Dict[str, Any]]:
    metadata = {
        "model": f"dex2_{engine.encoder_name}",
        "checkpoint": str(ckpt_path),
        "encoder": engine.encoder_name,
        "demo_ep_id": int(engine.demo_ep["dex1_ep_id"]),
        "demo_source_task": engine.demo_ep["source_task"],
        "demo_mode": engine.demo_mode,
        "action_dim": 52,
        "action_horizon": engine.action_horizon,
        "control_hz": 30,
    }
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            payload = json.dumps(metadata).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            with np.load(io.BytesIO(raw), allow_pickle=False) as pkt:
                state = np.asarray(pkt["state"], dtype=np.float32)
                front = np.asarray(pkt["front"])
                w_left = np.asarray(pkt["wrist_left"])
                w_right = np.asarray(pkt["wrist_right"])
                seed = int(pkt["seed"].item())
                with lock:
                    actions = engine.predict(state, front, w_left, w_right, seed=seed)
            body = json.dumps({"actions": actions.tolist()}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer((host, port), Handler)
    metadata["port"] = int(server.server_address[1])
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata_output.write_text(json.dumps(metadata, indent=2))
    return server, metadata


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--demo-ep-id", type=int, required=True)
    p.add_argument("--demo-mode", type=str, default="real", choices=["real", "wrong", "random", "none"])
    p.add_argument("--ode-steps", type=int, default=10)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--metadata-output", type=Path, required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = ClosedLoopDEX2Engine(
        ckpt_path=args.checkpoint,
        demo_ep_id=args.demo_ep_id,
        demo_mode=args.demo_mode,
        ode_steps=args.ode_steps,
        device=device,
    )
    server, meta = run_server(
        engine, ckpt_path=args.checkpoint, metadata_output=args.metadata_output, host=args.host, port=args.port
    )
    print(f"[DEX2-Server] Listening on http://{args.host}:{meta['port']} | {meta['model']} demo={meta['demo_ep_id']} ({meta['demo_mode']})", flush=True)

    def _stop(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    server.serve_forever()


if __name__ == "__main__":
    main()
