"""E21 Batched GPU Policy Server over Unix domain socket for LIBERO-Gen Goal Chain eval.

Supports every `E21Policy` architecture (`convex`, `xattn`, `bpp_scratch` readers;
`residual`, `direct`, `none` adapters; `latent_only`, `visual_skip` decoders) with strict
inference-time anti-leakage invariants (zero Query future frames, zero GT actions, zero
GT progress, zero task ID entering policy).
"""

from __future__ import annotations

import argparse
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch

from e5.actions import ActionNormalizer, extract_exec_actions
from e5.policy_server import CHAIN_HDF5_DIR, DEFAULT_PROMPT_SLOTS, get_chain_tasks
from e5.vision import BPPVisualEncoder
from e7.policy_server import ORACLE_GT_EXPERTS_DIR, SHIFT_OFFSET
from e20 import ACTION_DIM_10D, ACTION_HORIZON, BEHAVIOR_STRIDE, BPP_CKPT, EXEC_HORIZON
from e20.encoders import encode_demo_clips_from_features, load_frozen_encoder
from e20.policy_server import (
    EVAL_DEMO_CLIP_CACHE,
    REQ_HEADER_BYTES,
    REQ_HEADER_FMT,
    RGB_BYTES,
    RGB_SHAPE,
    _recv_exact,
)

from . import EMBED_DIM, NUM_BEHAVIOR_TOKENS
from .policy import E21Policy, build_e21_policy


def load_e21_policy_from_ckpt(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
) -> Tuple[E21Policy, Optional[torch.nn.Module], Dict[str, Any]]:
    payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    arch_key = str(payload["arch_key"])
    model_key = str(payload["model_key"])
    cfg = payload.get("config", {})
    dev = torch.device(device)

    an_sd = payload["action_normalizer"]
    action_normalizer = ActionNormalizer(scale=an_sd["scale"], offset=an_sd["offset"])
    policy = build_e21_policy(
        arch_key=arch_key,
        z_mean=payload["z_mean"],
        latent_std_s_c=float(payload["latent_std_s_c"]),
        action_normalizer=action_normalizer,
        lambda_align=float(cfg.get("lambda_align", 0.0)),
        dropout=float(cfg.get("dropout", 0.1)),
    )
    policy.reader.load_state_dict(payload["reader"], strict=True)
    if policy.spatial_adapter is not None and payload.get("spatial_adapter") is not None:
        policy.spatial_adapter.load_state_dict(payload["spatial_adapter"], strict=True)
    if policy.visual_skip_cond is not None and payload.get("visual_skip_cond") is not None:
        policy.visual_skip_cond.load_state_dict(payload["visual_skip_cond"], strict=True)
    policy.action_decoder.load_state_dict(payload["action_decoder"], strict=True)
    policy.eval()

    encoder = load_frozen_encoder(model_key, device=dev) if policy.uses_behavior_encoder else None
    return policy.to(dev), encoder, payload


class E21BatchedEngine:
    """Pre-encodes Demo memories once onto GPU and serves deterministic batched inference."""

    def __init__(
        self,
        *,
        checkpoint: Path,
        prompt_mode: str,
        device: torch.device,
        use_bf16: bool = True,
        apply_adapter: bool = True,
        tasks: Optional[List[str]] = None,
    ):
        if prompt_mode not in ("default", "shifted", "oracle_gt", "counterfactual", "no_demo"):
            raise ValueError(f"Unsupported prompt_mode={prompt_mode!r}")

        self.checkpoint = Path(checkpoint)
        self.prompt_mode = str(prompt_mode)
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        self.apply_adapter = bool(apply_adapter)
        self.tasks = tasks if tasks is not None else get_chain_tasks()

        t0 = time.monotonic()
        self.visual = BPPVisualEncoder(ckpt_path=BPP_CKPT, load_weights=True).to(device).eval()
        self.policy, self.encoder, self.payload = load_e21_policy_from_ckpt(
            self.checkpoint, device=device
        )

        # (task_idx, donor_key) -> dict with h_mem, optional b_mem, precomputed_demo
        self.prompt_memories: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._preencode_all_prompts()

        mem_lens = [v["h_mem"].shape[0] for v in self.prompt_memories.values()]
        print(
            f"[E21Server] Ready: arch={self.payload['arch_key']} enc={self.payload['model_key']} "
            f"ep={self.payload.get('epoch')} prompt_mode={self.prompt_mode} "
            f"prompts={len(self.prompt_memories)} (M min={min(mem_lens)}, max={max(mem_lens)}) "
            f"device={device} bf16={self.use_bf16} startup={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    @torch.inference_mode()
    def _encode_from_clip_feats(self, demo_feats: torch.Tensor) -> Dict[str, Any]:
        feats_gpu = demo_feats.to(self.device, dtype=torch.float32)
        T = int(feats_gpu.shape[0])
        if self.policy.uses_behavior_encoder:
            assert self.encoder is not None
            h_mem, b_mem, _ = encode_demo_clips_from_features(
                self.encoder, feats_gpu, stride=BEHAVIOR_STRIDE, use_bf16=self.use_bf16
            )
        else:
            anchor_steps = np.arange(0, T, int(BEHAVIOR_STRIDE), dtype=np.int32)
            M = len(anchor_steps)
            t_idx = torch.from_numpy(anchor_steps.astype(np.int64)).to(self.device)
            t_prev = (t_idx - 1).clamp_min(0)
            h_mem = (
                torch.stack([feats_gpu[t_prev], feats_gpu[t_idx]], dim=1)
                .reshape(M, 4, EMBED_DIM)
                .float()
                .contiguous()
            )
            b_mem = None

        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            pre = self.policy.precompute_demo(
                h_mem.unsqueeze(0),
                b_mem.unsqueeze(0) if b_mem is not None else None,
            )

        if self.policy.reader_type == "convex":
            pre_s = pre.squeeze(0).float().contiguous()  # (M, 768)
        elif self.policy.reader_type == "xattn":
            k_d, v_d = pre
            pre_s = (k_d.squeeze(0).float().contiguous(), v_d.squeeze(0).float().contiguous())
        elif self.policy.reader_type == "bpp_scratch":
            pre_s = pre.squeeze(0).float().contiguous()  # (M, 768)
        else:
            raise RuntimeError(f"Unknown reader_type={self.policy.reader_type!r}")

        return {
            "h_mem": h_mem.contiguous(),
            "b_mem": b_mem.contiguous() if b_mem is not None else None,
            "pre": pre_s,
        }

    @torch.inference_mode()
    def _encode_single_demo(self, d: h5py.Group, conv: str) -> Dict[str, Any]:
        av = d["obs/agentview_rgb"][:]
        eh = d["obs/eye_in_hand_rgb"][:]
        demo_feats = self.visual.encode_dual_camera_uint8(
            np.ascontiguousarray(av),
            np.ascontiguousarray(eh),
            convention=conv,
            batch_size=256,
            autocast_dtype=torch.float16 if self.device.type == "cuda" else None,
        )
        return self._encode_from_clip_feats(demo_feats)

    @torch.inference_mode()
    def _preencode_all_prompts(self) -> None:
        clip_cache: Optional[Dict[str, torch.Tensor]] = None
        if EVAL_DEMO_CLIP_CACHE.is_file():
            clip_cache = torch.load(EVAL_DEMO_CLIP_CACHE, map_location="cpu", weights_only=True)

        if self.prompt_mode in ("default", "no_demo"):
            for ti, task in enumerate(self.tasks):
                h5_f = None
                for di in range(DEFAULT_PROMPT_SLOTS):
                    ck = f"default/{task}/demo_{di}"
                    if clip_cache is not None and ck in clip_cache:
                        self.prompt_memories[(ti, di)] = self._encode_from_clip_feats(clip_cache[ck])
                    else:
                        if h5_f is None:
                            h5_f = h5py.File(CHAIN_HDF5_DIR / f"{task}_demo.hdf5", "r")
                        conv = str(h5_f["data"].attrs.get("macros_image_convention", "opengl"))
                        self.prompt_memories[(ti, di)] = self._encode_single_demo(
                            h5_f[f"data/demo_{di}"], conv
                        )
                if h5_f is not None:
                    h5_f.close()
        elif self.prompt_mode == "shifted":
            for ti, task in enumerate(self.tasks):
                h5_f = None
                for di in range(DEFAULT_PROMPT_SLOTS):
                    src_di = SHIFT_OFFSET + di
                    ck = f"shifted/{task}/demo_{src_di}"
                    if clip_cache is not None and ck in clip_cache:
                        self.prompt_memories[(ti, di)] = self._encode_from_clip_feats(clip_cache[ck])
                    else:
                        if h5_f is None:
                            h5_f = h5py.File(CHAIN_HDF5_DIR / f"{task}_demo.hdf5", "r")
                        conv = str(h5_f["data"].attrs.get("macros_image_convention", "opengl"))
                        self.prompt_memories[(ti, di)] = self._encode_single_demo(
                            h5_f[f"data/demo_{src_di}"], conv
                        )
                if h5_f is not None:
                    h5_f.close()
        elif self.prompt_mode == "counterfactual":
            n_tasks = len(self.tasks)
            for ti in range(n_tasks):
                donor_task = self.tasks[(ti + 1) % n_tasks]
                h5_f = None
                for di in range(DEFAULT_PROMPT_SLOTS):
                    ck = f"default/{donor_task}/demo_{di}"
                    if clip_cache is not None and ck in clip_cache:
                        self.prompt_memories[(ti, di)] = self._encode_from_clip_feats(clip_cache[ck])
                    else:
                        if h5_f is None:
                            h5_f = h5py.File(CHAIN_HDF5_DIR / f"{donor_task}_demo.hdf5", "r")
                        conv = str(h5_f["data"].attrs.get("macros_image_convention", "opengl"))
                        self.prompt_memories[(ti, di)] = self._encode_single_demo(
                            h5_f[f"data/demo_{di}"], conv
                        )
                if h5_f is not None:
                    h5_f.close()
        elif self.prompt_mode == "oracle_gt":
            for ti, task in enumerate(self.tasks):
                tdir = ORACLE_GT_EXPERTS_DIR / task
                if not tdir.is_dir():
                    continue
                for qdir in sorted(tdir.glob("query_*")):
                    h5_path = qdir / "demo.hdf5"
                    if not h5_path.is_file():
                        continue
                    qi = int(qdir.name.split("_")[-1])
                    ck = f"oracle_gt/{task}/query_{qi:02d}"
                    if clip_cache is not None and ck in clip_cache:
                        self.prompt_memories[(ti, qi)] = self._encode_from_clip_feats(clip_cache[ck])
                    else:
                        with h5py.File(h5_path, "r") as f:
                            conv = str(f["data"].attrs.get("macros_image_convention", "opengl"))
                            self.prompt_memories[(ti, qi)] = self._encode_single_demo(
                                f["data/demo_0"], conv
                            )

    @torch.inference_mode()
    def predict_batch(
        self,
        items: List[Tuple[int, int, int, int, np.ndarray]],
    ) -> List[Tuple[np.ndarray, float, float]]:
        B = len(items)
        rgbs = np.stack([it[4] for it in items], axis=0)  # (B, 2, 2, 128, 128, 3)
        av = np.ascontiguousarray(rgbs[:, :, 0].reshape(B * 2, 128, 128, 3))
        eh = np.ascontiguousarray(rgbs[:, :, 1].reshape(B * 2, 128, 128, 3))

        q_feats = self.visual.encode_dual_camera_uint8(
            av,
            eh,
            convention="opengl",
            batch_size=B * 2,
            autocast_dtype=torch.float16 if self.device.type == "cuda" else None,
        )
        h_q = q_feats.reshape(B, 4, EMBED_DIM).float()

        mems = [self.prompt_memories[(it[0], it[1])] for it in items]
        M_max = max(m["h_mem"].shape[0] for m in mems)
        h_mem = torch.zeros((B, M_max, 4, EMBED_DIM), device=self.device, dtype=torch.float32)
        pad_mask = torch.ones((B, M_max), device=self.device, dtype=torch.bool)
        b_mem: Optional[torch.Tensor] = (
            torch.zeros((B, M_max, NUM_BEHAVIOR_TOKENS, EMBED_DIM), device=self.device, dtype=torch.float32)
            if self.policy.uses_behavior_encoder
            else None
        )

        pre_batch: Any
        if self.policy.reader_type in ("convex", "bpp_scratch"):
            pre_batch = torch.zeros((B, M_max, EMBED_DIM), device=self.device, dtype=torch.float32)
            for i, m in enumerate(mems):
                ml = m["h_mem"].shape[0]
                h_mem[i, :ml] = m["h_mem"]
                if b_mem is not None and m["b_mem"] is not None:
                    b_mem[i, :ml] = m["b_mem"]
                pre_batch[i, :ml] = m["pre"]
                pad_mask[i, :ml] = False
        elif self.policy.reader_type == "xattn":
            K = NUM_BEHAVIOR_TOKENS
            k_batch = torch.zeros((B, M_max * K, EMBED_DIM), device=self.device, dtype=torch.float32)
            v_batch = torch.zeros((B, M_max * K, EMBED_DIM), device=self.device, dtype=torch.float32)
            for i, m in enumerate(mems):
                ml = m["h_mem"].shape[0]
                h_mem[i, :ml] = m["h_mem"]
                if b_mem is not None and m["b_mem"] is not None:
                    b_mem[i, :ml] = m["b_mem"]
                k_batch[i, : ml * K] = m["pre"][0]
                v_batch[i, : ml * K] = m["pre"][1]
                pad_mask[i, :ml] = False
            pre_batch = (k_batch, v_batch)
        else:
            raise RuntimeError(f"Unknown reader_type={self.policy.reader_type!r}")

        init_noises = []
        for it in items:
            gen = torch.Generator(device="cpu").manual_seed(int(it[2]))
            init_noises.append(torch.randn((ACTION_HORIZON, ACTION_DIM_10D), generator=gen))
        z0 = torch.stack(init_noises, dim=0).to(self.device)

        override_slots = [it[3] for it in items]
        is_no_demo = (self.prompt_mode == "no_demo") or all(s == -2 for s in override_slots)

        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            out = self.policy.predict_action(
                h_q,
                h_mem,
                b_mem,
                mem_pad_mask=pad_mask,
                init_noise=z0,
                no_demo=is_no_demo,
                apply_adapter=self.apply_adapter,
                precomputed_demo=pre_batch,
                need_weights=True,
            )

        act_10d = out["action_10d"].float().cpu().numpy()
        exec_7d = extract_exec_actions(act_10d, exec_horizon=EXEC_HORIZON).astype(np.float32)
        w_np = out["weights"].float().cpu().numpy()

        results: List[Tuple[np.ndarray, float, float]] = []
        for i in range(B):
            if is_no_demo:
                arg_slot, max_w = -1.0, 0.0
            else:
                ml = mems[i]["h_mem"].shape[0]
                wi = w_np[i, :ml]
                arg_slot = float(np.argmax(wi))
                max_w = float(np.max(wi))
            results.append((exec_7d[i], arg_slot, max_w))
        return results


class E21UnixServer:
    """Thread-safe coalescing batched Unix domain socket server."""

    def __init__(
        self,
        engine: E21BatchedEngine,
        sock_path: Path,
        *,
        max_batch: int = 24,
        coalesce_ms: float = 4.0,
    ):
        self.engine = engine
        self.sock_path = Path(sock_path)
        self.max_batch = int(max_batch)
        self.coalesce_sec = float(coalesce_ms) / 1000.0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: List[Tuple[Any, threading.Event, List[Any]]] = []
        self._stop = False

    def _batch_worker(self) -> None:
        while not self._stop:
            with self._cond:
                while not self._queue and not self._stop:
                    self._cond.wait(timeout=0.05)
                if self._stop:
                    break
                deadline = time.monotonic() + self.coalesce_sec
                while len(self._queue) < self.max_batch:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    self._cond.wait(timeout=rem)
                batch = self._queue[: self.max_batch]
                del self._queue[: len(batch)]

            items = [b[0] for b in batch]
            try:
                outs = self.engine.predict_batch(items)
                for (_, ev, box), res in zip(batch, outs):
                    box.append((res, None))
                    ev.set()
            except Exception as exc:
                for _, ev, box in batch:
                    box.append((None, exc))
                    ev.set()

    def _handle_client(self, conn: socket.socket) -> None:
        try:
            while True:
                hdr = _recv_exact(conn, REQ_HEADER_BYTES)
                task_idx, donor_key, step_seed, override_slot = struct.unpack(REQ_HEADER_FMT, hdr)
                rgb_bytes = _recv_exact(conn, RGB_BYTES)
                rgb = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(RGB_SHAPE).copy()

                ev = threading.Event()
                box: List[Any] = []
                with self._cond:
                    self._queue.append(
                        ((task_idx, donor_key, step_seed, override_slot, rgb), ev, box)
                    )
                    self._cond.notify()
                ev.wait()
                res, err = box[0]
                if err is not None:
                    raise err
                exec_7d, arg_slot, max_w = res
                diag = np.array([arg_slot, max_w], dtype=np.float32)
                conn.sendall(exec_7d.tobytes() + diag.tobytes())
        except EOFError:
            pass
        finally:
            conn.close()

    def serve_forever(self) -> None:
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.sock_path.exists():
            self.sock_path.unlink()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.sock_path))
        srv.listen(128)
        worker = threading.Thread(target=self._batch_worker, daemon=True)
        worker.start()
        print(f"[E21Server] Listening on {self.sock_path}", flush=True)
        try:
            while True:
                conn, _ = srv.accept()
                threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()
        finally:
            self._stop = True
            srv.close()
            if self.sock_path.exists():
                self.sock_path.unlink()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--socket", type=Path, required=True)
    p.add_argument(
        "--prompt-mode",
        type=str,
        required=True,
        choices=("default", "shifted", "oracle_gt", "counterfactual", "no_demo"),
    )
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--coalesce-ms", type=float, default=4.0)
    p.add_argument("--no-adapter", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = E21BatchedEngine(
        checkpoint=args.checkpoint,
        prompt_mode=args.prompt_mode,
        device=device,
        use_bf16=not args.no_bf16,
        apply_adapter=not args.no_adapter,
    )
    server = E21UnixServer(
        engine,
        args.socket,
        max_batch=args.max_batch,
        coalesce_ms=args.coalesce_ms,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
