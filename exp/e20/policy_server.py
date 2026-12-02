"""E20 Batched GPU Policy Server over Unix domain socket for LIBERO-Gen Goal Chain closed-loop eval.

Strict Inference-Time Anti-Leakage Invariants:
  1. Demo Behavior Memory `(h_mem, b_mem)` is pre-encoded ONCE from raw Demo RGB videos using
     frozen dual-camera CLIP + frozen Behavior Encoder `E` (ZERO Demo actions, ZERO proprio).
  2. Online query inference uses ONLY Query current & 1-step past RGB `[t-1, t]` (ZERO Query
     future frames, ZERO GT actions, ZERO GT progress, ZERO task ID).
  3. Supports clean controls via `prompt_mode`:
     - `default`        : same-task Demo `demo_0..9` (500 trials)
     - `shifted`        : same-task disjoint Demo `demo_10..19` (500 paired trials)
     - `oracle_gt`      : same-layout OOD-kinematics expert Demo (331 paired trials)
     - `counterfactual` : different-task Demo `(ti + 1) % 10` on Task `ti`'s exact initial scene!
     - `no_demo`        : zero/null Demo latent control (`no_demo=True`, `z_c_norm = 0`)
     - `oracle_align_oracle_gt` : DIAGNOSTIC ONLY — accepts `override_slot` in binary header
       to isolate Temporal Alignment vs Representation/Adapter bottlenecks (NEVER counted in ICL!).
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

from . import ACTION_DIM_10D, ACTION_HORIZON, BEHAVIOR_STRIDE, BPP_CKPT, E20_OUTPUT_DIR, EXEC_HORIZON
from .encoders import (
    encode_demo_clips_from_features,
    load_frozen_dec100_action_decoder,
    load_frozen_encoder,
)
from .policy import E20ICLPolicy

EVAL_DEMO_CLIP_CACHE = E20_OUTPUT_DIR / ".tmp" / "eval_demo_clip_cache.pt"

# Extended binary protocol:
# Header: 4 int32 (task_idx, donor_key, step_seed, override_slot)
#   override_slot == -1  -> normal learned ContextualTemporalReader
#   override_slot == -2  -> no_demo control
#   override_slot >= 0   -> DIAGNOSTIC ONLY: one-hot Oracle Temporal Alignment slot!
# Payload: uint8 RGB `(2, 2, 128, 128, 3)` = 196,608 bytes
# Response: float32 `(12, 7)` actions + float32 `(2,)` diagnostics `(argmax_slot, max_w)` = 344 bytes
REQ_HEADER_FMT = "<iiqi"
REQ_HEADER_BYTES = struct.calcsize(REQ_HEADER_FMT)
RGB_SHAPE = (2, 2, 128, 128, 3)
RGB_BYTES = int(np.prod(RGB_SHAPE))
RESP_ACT_BYTES = EXEC_HORIZON * 7 * 4
RESP_DIAG_BYTES = 2 * 4
RESP_TOTAL_BYTES = RESP_ACT_BYTES + RESP_DIAG_BYTES


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = conn.recv_into(mv[got:], n - got)
        if r == 0:
            raise EOFError("Client disconnected")
        got += r
    return bytes(buf)


def load_e20_policy_from_ckpt(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
) -> Tuple[E20ICLPolicy, torch.nn.Module, Dict[str, Any]]:
    payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    model_key = str(payload["model_key"])
    train_mode = str(payload["train_mode"])
    cfg = payload.get("config", {})
    dev = torch.device(device)

    encoder = load_frozen_encoder(model_key, device=dev)
    an_sd = payload["action_normalizer"]
    action_normalizer = ActionNormalizer(scale=an_sd["scale"], offset=an_sd["offset"])

    freeze_dec = bool(payload.get("freeze_decoder", train_mode in ("frozen_align_only", "frozen_action_align")))
    dec_module = (
        load_frozen_dec100_action_decoder(model_key, device=dev)
        if freeze_dec
        else None
    )

    adapter_hidden_dim = int(cfg.get("adapter_hidden_dim", 768))
    adapter_ffn_dim = cfg.get("adapter_ffn_dim", None)
    policy = E20ICLPolicy(
        z_mean=payload["z_mean"],
        latent_std_s_c=float(payload["latent_std_s_c"]),
        action_normalizer=action_normalizer,
        train_mode=train_mode,
        lambda_align=float(cfg.get("lambda_align", 0.1)),
        action_decoder=dec_module,
        reader_context_layers=int(cfg.get("reader_context_layers", 2)),
        adapter_layers=int(cfg.get("adapter_layers", 3)),
        adapter_hidden_dim=adapter_hidden_dim,
        adapter_ffn_dim=int(adapter_ffn_dim) if adapter_ffn_dim is not None else None,
        dropout=float(cfg.get("dropout", 0.1)),
    )
    policy.reader.load_state_dict(payload["reader"], strict=True)
    policy.spatial_adapter.load_state_dict(payload["spatial_adapter"], strict=True)
    if not freeze_dec:
        policy.action_decoder.load_state_dict(payload["action_decoder"], strict=True)
    policy.eval()
    return policy.to(dev), encoder, payload


class E20BatchedEngine:
    """Pre-encodes Demo Behavior Memories `(h_mem, b_mem, k_ctx)` onto GPU once and serves
    deterministic batched closed-loop inference."""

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
            "oracle_align_oracle_gt",
            "oracle_time_oracle_gt",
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
        self.policy, self.encoder, self.payload = load_e20_policy_from_ckpt(
            self.checkpoint, device=device
        )

        # (task_idx, donor_key) -> (h_mem, b_mem, k_ctx) all on GPU
        self.prompt_memories: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._preencode_all_prompts()

        mem_lens = [v[0].shape[0] for v in self.prompt_memories.values()]
        print(
            f"[E20Server] Ready: model={self.payload['model_key']} mode={self.payload['train_mode']} "
            f"ep={self.payload.get('epoch')} prompt_mode={self.prompt_mode} "
            f"prompts={len(self.prompt_memories)} (M min={min(mem_lens)}, max={max(mem_lens)}) "
            f"device={device} bf16={self.use_bf16} startup={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    @torch.inference_mode()
    def _encode_from_clip_feats(
        self, demo_feats: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc_stride = EXEC_HORIZON if self.prompt_mode == "oracle_time_oracle_gt" else BEHAVIOR_STRIDE
        h_mem, b_mem, _ = encode_demo_clips_from_features(
            self.encoder, demo_feats.to(self.device, dtype=torch.float32), stride=enc_stride, use_bf16=self.use_bf16
        )
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            k_ctx = self.policy.reader.encode_demo_keys(h_mem.unsqueeze(0)).squeeze(0)
        return h_mem.contiguous(), b_mem.contiguous(), k_ctx.float().contiguous()

    @torch.inference_mode()
    def _encode_single_demo(self, d: h5py.Group, conv: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
                        self.prompt_memories[(ti, di)] = self._encode_single_demo(h5_f[f"data/demo_{di}"], conv)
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
                        self.prompt_memories[(ti, di)] = self._encode_single_demo(h5_f[f"data/demo_{src_di}"], conv)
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
                        self.prompt_memories[(ti, di)] = self._encode_single_demo(h5_f[f"data/demo_{di}"], conv)
                if h5_f is not None:
                    h5_f.close()
        elif self.prompt_mode in ("oracle_gt", "oracle_align_oracle_gt", "oracle_time_oracle_gt"):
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
                            self.prompt_memories[(ti, qi)] = self._encode_single_demo(f["data/demo_0"], conv)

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
        )  # (B*2, 2, 768)
        h_q = q_feats.reshape(B, 4, 768).float()

        # Collate variable-length precomputed Demo memories
        mems = [self.prompt_memories[(it[0], it[1])] for it in items]
        M_max = max(m[0].shape[0] for m in mems)
        h_mem = torch.zeros((B, M_max, 4, 768), device=self.device, dtype=torch.float32)
        b_mem = torch.zeros((B, M_max, 4, 768), device=self.device, dtype=torch.float32)
        k_ctx = torch.zeros((B, M_max, 768), device=self.device, dtype=torch.float32)
        pad_mask = torch.ones((B, M_max), device=self.device, dtype=torch.bool)
        for i, (hm, bm, kc) in enumerate(mems):
            m_len = hm.shape[0]
            h_mem[i, :m_len] = hm
            b_mem[i, :m_len] = bm
            k_ctx[i, :m_len] = kc
            pad_mask[i, :m_len] = False

        # Per-request deterministic DDIM initial noise (batch-order invariant!)
        init_noises = []
        for it in items:
            gen = torch.Generator(device="cpu").manual_seed(int(it[2]))
            init_noises.append(torch.randn((ACTION_HORIZON, ACTION_DIM_10D), generator=gen))
        z0 = torch.stack(init_noises, dim=0).to(self.device)

        # Handle override modes (`no_demo` or diagnostic `oracle_slot`)
        override_slots = [it[3] for it in items]
        is_no_demo = (self.prompt_mode == "no_demo") or all(s == -2 for s in override_slots)
        override_w: Optional[torch.Tensor] = None
        if not is_no_demo and any(s >= 0 for s in override_slots):
            override_w = torch.zeros((B, M_max), device=self.device, dtype=torch.float32)
            for i, s in enumerate(override_slots):
                m_len = mems[i][0].shape[0]
                slot = min(max(int(s), 0), m_len - 1)
                override_w[i, slot] = 1.0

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
                override_weights=override_w,
                precomputed_k=k_ctx,
            )

        act_10d = out["action_10d"].float().cpu().numpy()
        exec_7d = extract_exec_actions(act_10d, exec_horizon=EXEC_HORIZON).astype(np.float32)
        w_np = out["weights"].float().cpu().numpy()

        results: List[Tuple[np.ndarray, float, float]] = []
        for i in range(B):
            if is_no_demo:
                arg_slot, max_w = -1.0, 0.0
            else:
                m_len = mems[i][0].shape[0]
                wi = w_np[i, :m_len]
                arg_slot = float(np.argmax(wi))
                max_w = float(np.max(wi))
            results.append((exec_7d[i], arg_slot, max_w))
        return results


class E20UnixServer:
    """Thread-safe coalescing batched Unix domain socket server."""

    def __init__(
        self,
        engine: E20BatchedEngine,
        sock_path: Path,
        *,
        max_batch: int = 20,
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
                    self._queue.append(((task_idx, donor_key, step_seed, override_slot, rgb), ev, box))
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
        srv.listen(64)
        worker = threading.Thread(target=self._batch_worker, daemon=True)
        worker.start()
        print(f"[E20Server] Listening on {self.sock_path}", flush=True)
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
        choices=(
            "default",
            "shifted",
            "oracle_gt",
            "counterfactual",
            "no_demo",
            "oracle_align_oracle_gt",
            "oracle_time_oracle_gt",
        ),
    )
    p.add_argument("--max-batch", type=int, default=20)
    p.add_argument("--coalesce-ms", type=float, default=4.0)
    p.add_argument("--no-adapter", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = E20BatchedEngine(
        checkpoint=args.checkpoint,
        prompt_mode=args.prompt_mode,
        device=device,
        use_bf16=not args.no_bf16,
        apply_adapter=not args.no_adapter,
    )
    server = E20UnixServer(
        engine,
        args.socket,
        max_batch=args.max_batch,
        coalesce_ms=args.coalesce_ms,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
