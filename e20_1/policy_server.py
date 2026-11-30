"""E20_1 Batched GPU Policy Server over Unix domain socket (compatible with `e20.eval_closed_loop`).

Implements the exact binary socket protocol of `e20/policy_server.py` so `e20.eval_closed_loop`
runs verbatim across all 5 evaluation protocols (`default`, `shifted`, `oracle_gt`,
`counterfactual`, `no_demo`) with identical MuJoCo seeds, initial states, and failure diagnostics.
"""

from __future__ import annotations

import argparse
import os
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch

from e5.actions import ActionNormalizer, action_10d_to_7d, extract_exec_actions
from e5.policy_server import CHAIN_HDF5_DIR, DEFAULT_PROMPT_SLOTS, get_chain_tasks
from e5.vision import BPPVisualEncoder
from e7.policy_server import ORACLE_GT_EXPERTS_DIR, SHIFT_OFFSET
from e20.encoders import encode_demo_clips_from_features, load_frozen_encoder
from e20.policy_server import (
    EVAL_DEMO_CLIP_CACHE,
    REQ_HEADER_BYTES,
    REQ_HEADER_FMT,
    RGB_BYTES,
    RGB_SHAPE,
    _recv_exact,
)

from . import ACTION_DIM_10D, ACTION_HORIZON, BEHAVIOR_STRIDE, BPP_CKPT, EXEC_HORIZON
from .policy import E20_1AlignedPolicy


def load_e20_1_policy_from_ckpt(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
) -> Tuple[E20_1AlignedPolicy, torch.nn.Module, Dict[str, Any]]:
    payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    model_key = str(payload["model_key"])
    cfg = payload.get("config", {})
    dev = torch.device(device)

    encoder = load_frozen_encoder(model_key, device=dev)
    an_sd = payload["action_normalizer"]
    action_normalizer = ActionNormalizer(scale=an_sd["scale"], offset=an_sd["offset"])

    policy = E20_1AlignedPolicy(
        z_mean=payload["z_mean"],
        latent_std_s_c=float(payload["latent_std_s_c"]),
        action_normalizer=action_normalizer,
        lambda_align=float(cfg.get("lambda_align", 0.1)),
        reader_layers=int(cfg.get("reader_layers", 6)),
        adapter_layers=int(cfg.get("adapter_layers", 3)),
        dropout=float(cfg.get("dropout", 0.1)),
        load_pretrained_reader=False,
    )
    policy.reader.load_state_dict(payload["reader"], strict=True)
    policy.spatial_adapter.load_state_dict(payload["spatial_adapter"], strict=True)
    policy.action_decoder.load_state_dict(payload["action_decoder"], strict=True)
    policy.eval()
    return policy.to(dev), encoder, payload


class E20_1BatchedEngine:
    """Pre-encodes Demo `(h_mem, b_mem, M_d, k_mem)` onto GPU once and serves batched inference."""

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
        if prompt_mode not in (
            "default",
            "shifted",
            "oracle_gt",
            "counterfactual",
            "no_demo",
        ):
            raise ValueError(f"Unsupported prompt_mode={prompt_mode!r}")

        self.checkpoint = Path(checkpoint)
        self.prompt_mode = str(prompt_mode)
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        self.apply_adapter = bool(apply_adapter)
        self.tasks = tasks if tasks is not None else get_chain_tasks()

        t0 = time.monotonic()
        self.visual = BPPVisualEncoder(ckpt_path=BPP_CKPT, load_weights=True).to(device).eval()
        self.policy, self.encoder, self.payload = load_e20_1_policy_from_ckpt(
            self.checkpoint, device=device
        )

        # (task_idx, donor_key) -> (h_mem, b_mem, M_d, k_mem) on GPU
        self.prompt_memories: Dict[
            Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self._preencode_all_prompts()

        mem_lens = [v[0].shape[0] for v in self.prompt_memories.values()]
        print(
            f"[E20_1Server] Ready: model={self.payload['model_key']} ep={self.payload.get('epoch')} "
            f"prompt_mode={self.prompt_mode} prompts={len(self.prompt_memories)} "
            f"(M min={min(mem_lens)}, max={max(mem_lens)}) device={device} bf16={self.use_bf16} "
            f"startup={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    @torch.inference_mode()
    def _encode_from_clip_feats(
        self, demo_feats: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_mem, b_mem, _ = encode_demo_clips_from_features(
            self.encoder,
            demo_feats.to(self.device, dtype=torch.float32),
            stride=BEHAVIOR_STRIDE,
            use_bf16=self.use_bf16,
        )
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            M_d, k_mem = self.policy.reader.precompute_demo(h_mem.unsqueeze(0))
        return (
            h_mem.contiguous(),
            b_mem.contiguous(),
            M_d.squeeze(0).float().contiguous(),
            k_mem.squeeze(0).float().contiguous(),
        )

    @torch.inference_mode()
    def _encode_single_demo(
        self, d: h5py.Group, conv: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
                        self.prompt_memories[(ti, di)] = self._encode_from_clip_feats(
                            clip_cache[ck]
                        )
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
                        self.prompt_memories[(ti, di)] = self._encode_from_clip_feats(
                            clip_cache[ck]
                        )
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
                        self.prompt_memories[(ti, di)] = self._encode_from_clip_feats(
                            clip_cache[ck]
                        )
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
                        self.prompt_memories[(ti, qi)] = self._encode_from_clip_feats(
                            clip_cache[ck]
                        )
                    else:
                        with h5py.File(h5_path, "r") as f:
                            conv = str(f["data"].attrs.get("macros_image_convention", "opengl"))
                            self.prompt_memories[(ti, qi)] = self._encode_single_demo(
                                f["data/demo_0"], conv
                            )

    @torch.inference_mode()
    def predict_batch(
        self,
        keys: List[Tuple[int, int]],
        seeds: List[int],
        override_slots: List[int],
        rgb_batch: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        B = len(keys)
        dev = self.device

        av = rgb_batch[:, :, 0].reshape(B * 2, 128, 128, 3)
        eh = rgb_batch[:, :, 1].reshape(B * 2, 128, 128, 3)
        q_feats = self.visual.encode_dual_camera_uint8(
            av,
            eh,
            convention="opengl",
            batch_size=512,
            autocast_dtype=torch.float16 if dev.type == "cuda" else None,
        )
        h_q = q_feats.reshape(B, 4, 768)

        items = [self.prompt_memories[k] for k in keys]
        lens = [it[0].shape[0] for it in items]
        M_max = max(lens)
        h_mem = torch.zeros((B, M_max, 4, 768), device=dev, dtype=torch.float32)
        b_mem = torch.zeros((B, M_max, 4, 768), device=dev, dtype=torch.float32)
        M_d = torch.zeros((B, M_max, 768), device=dev, dtype=torch.float32)
        k_mem = torch.zeros((B, M_max, 768), device=dev, dtype=torch.float32)
        pad_mask = torch.ones((B, M_max), device=dev, dtype=torch.bool)
        for i, (hm, bm, md, km) in enumerate(items):
            m = hm.shape[0]
            h_mem[i, :m] = hm
            b_mem[i, :m] = bm
            M_d[i, :m] = md
            k_mem[i, :m] = km
            pad_mask[i, :m] = False

        init_noise = torch.empty((B, ACTION_HORIZON, ACTION_DIM_10D), dtype=torch.float32)
        for i, s in enumerate(seeds):
            gen = torch.Generator(device="cpu").manual_seed(int(s) & 0x7FFFFFFF)
            init_noise[i] = torch.randn((ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
        init_noise = init_noise.to(dev, non_blocking=True)

        no_demo = self.prompt_mode == "no_demo" or all(o == -2 for o in override_slots)

        amp_ctx = (
            torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            out = self.policy.predict_action(
                h_q,
                h_mem,
                b_mem,
                pad_mask,
                init_noise=init_noise,
                no_demo=no_demo,
                apply_adapter=self.apply_adapter,
                precomputed_demo=(M_d, k_mem),
            )

        act_10d = out["action_10d"].float().cpu().numpy()
        exec_7d = np.ascontiguousarray(extract_exec_actions(act_10d), dtype=np.float32)

        w = out["weights"].float().cpu().numpy()
        argmax_slot = w.argmax(axis=-1).astype(np.float32)
        max_w = w.max(axis=-1).astype(np.float32)
        diags = np.ascontiguousarray(np.stack([argmax_slot, max_w], axis=-1), dtype=np.float32)
        return exec_7d, diags


class _BatchItem:
    __slots__ = ("key", "seed", "override_slot", "rgb", "event", "result", "error")

    def __init__(self, key: Tuple[int, int], seed: int, override_slot: int, rgb: np.ndarray):
        self.key = key
        self.seed = seed
        self.override_slot = override_slot
        self.rgb = rgb
        self.event = threading.Event()
        self.result: Optional[bytes] = None
        self.error: Optional[BaseException] = None


def serve(
    engine: E20_1BatchedEngine,
    sock_path: Path,
    *,
    max_batch: int = 32,
    batch_wait_ms: float = 4.0,
) -> None:
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    if sock_path.exists():
        sock_path.unlink()

    pending: List[_BatchItem] = []
    cond = threading.Condition()
    stop_flag = threading.Event()

    def _batch_worker() -> None:
        while not stop_flag.is_set():
            with cond:
                if not pending:
                    cond.wait(timeout=0.05)
                if not pending:
                    continue
                deadline = time.monotonic() + batch_wait_ms / 1000.0
                while len(pending) < max_batch:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    cond.wait(timeout=rem)
                batch = pending[:max_batch]
                del pending[:max_batch]

            try:
                keys = [it.key for it in batch]
                seeds = [it.seed for it in batch]
                overrides = [it.override_slot for it in batch]
                rgb = np.stack([it.rgb for it in batch], axis=0)
                acts, diags = engine.predict_batch(keys, seeds, overrides, rgb)
                for i, it in enumerate(batch):
                    it.result = acts[i].tobytes() + diags[i].tobytes()
                    it.event.set()
            except BaseException as exc:
                for it in batch:
                    it.error = exc
                    it.event.set()

    worker = threading.Thread(target=_batch_worker, daemon=True)
    worker.start()

    def _handle_client(conn: socket.socket) -> None:
        try:
            while True:
                try:
                    hdr = _recv_exact(conn, REQ_HEADER_BYTES)
                except EOFError:
                    break
                ti, dk, step_seed, ov = struct.unpack(REQ_HEADER_FMT, hdr)
                rgb_raw = _recv_exact(conn, RGB_BYTES)
                rgb = np.frombuffer(rgb_raw, dtype=np.uint8).reshape(RGB_SHAPE)
                item = _BatchItem((ti, dk), step_seed, ov, rgb)
                with cond:
                    pending.append(item)
                    cond.notify()
                item.event.wait()
                if item.error is not None:
                    raise item.error
                assert item.result is not None
                conn.sendall(item.result)
        finally:
            conn.close()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(128)
    srv.settimeout(0.5)
    print(f"[E20_1Server] Listening on {sock_path}", flush=True)
    try:
        while not stop_flag.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            threading.Thread(target=_handle_client, args=(conn,), daemon=True).start()
    except KeyboardInterrupt:
        pass
    finally:
        stop_flag.set()
        srv.close()
        if sock_path.exists():
            sock_path.unlink()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--socket", type=Path, required=True)
    p.add_argument(
        "--prompt-mode",
        type=str,
        default="default",
        choices=("default", "shifted", "oracle_gt", "counterfactual", "no_demo"),
    )
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--batch-wait-ms", type=float, default=4.0)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-adapter", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eng = E20_1BatchedEngine(
        checkpoint=args.checkpoint,
        prompt_mode=args.prompt_mode,
        device=dev,
        use_bf16=not args.no_bf16,
        apply_adapter=not args.no_adapter,
    )
    serve(eng, args.socket, max_batch=args.max_batch, batch_wait_ms=args.batch_wait_ms)
