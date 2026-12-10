#!/usr/bin/env python3
"""E42-v2 `Reuse-ACL` Batched GPU Policy Server (Combination & Goal Chain).

Pre-encodes the single RGB test prompt demo `D_test` at `demo_stride` (default 8) using:
  - Frozen `LocalBehaviorEncoder` -> `b_mem`
  - Frozen 5%-S5-trained `Reuse-IDM` + strictly-S5 `S5ReuseActionBank` -> `a_mem_norm` (RGB-only!)
Serves the exact `E21UnixServer` binary protocol for bit-identical closed-loop evaluation with
`e21.eval_closed_loop` (Chain) and `e30.eval_combination_cl --role client` (Combination).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.actions import ActionNormalizer, extract_exec_actions
from e5.eval_libero_chain import DEFAULT_PROMPT_SLOTS, EXEC_HORIZON
from e5.vision import BPPVisualEncoder
from e20 import BPP_CKPT
from e20.encoders import encode_demo_clips_from_features
from e21 import ACTION_DIM_10D, ACTION_HORIZON, EMBED_DIM
from e5.policy_server import CHAIN_HDF5_DIR, DEFAULT_PROMPT_SLOTS, get_chain_tasks
from e21.policy_server import (
    EVAL_DEMO_CLIP_CACHE,
    E21UnixServer,
    SHIFT_OFFSET,
)
from e29.train_downstream import load_frozen_e29_local_encoder
from e30 import COMBO_TEST_SPLIT, LIBERO_DATA_ROOT, get_combo_test_tasks
from e30.cache_combination import COMBO_CACHE_DIR

from e42.acl_policy import ReuseACLPolicy
from e42.reuse_idm import (
    ReuseHindsightIDM,
    S5ReuseActionBank,
    _gather_hindsight_vis,
    encode_clips_3windows,
    load_benchmark_data_strict_s5,
)

COMBO_HDF5_DIR = LIBERO_DATA_ROOT / COMBO_TEST_SPLIT


def load_acl_policy_from_ckpt(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
) -> Tuple[ReuseACLPolicy, torch.nn.Module, Dict[str, Any]]:
    pl = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = pl["config"]
    dev = torch.device(device)
    an = pl["action_normalizer"]
    norm = ActionNormalizer(scale=an["scale"], offset=an["offset"])
    policy = ReuseACLPolicy(
        z_mean=pl["z_mean"],
        latent_std_s_c=float(pl["latent_std_s_c"]),
        action_normalizer=norm,
        lambda_align=float(cfg.get("lambda_align", 0.1)),
        dropout=float(cfg.get("dropout", 0.1)),
        visual_skip_drop_prob=0.0,
        demo_stride=int(cfg.get("demo_stride", 8)),
    )
    policy.load_state_dict(pl["policy_state_dict"], strict=True)
    policy.eval().to(dev)
    encoder = load_frozen_e29_local_encoder(cfg["encoder_ckpt"], device=dev)
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0
    return policy, encoder, pl


class E42ACLBatchedEngine:
    """Unified Reuse-ACL engine for both `combination` and `chain` closed-loop rollouts."""

    def __init__(
        self,
        *,
        benchmark: str,
        checkpoint: Path,
        prompt_mode: str,
        device: torch.device,
        use_bf16: bool = True,
    ):
        assert benchmark in ("combination", "chain")
        self.benchmark = benchmark
        self.checkpoint = Path(checkpoint)
        self.prompt_mode = str(prompt_mode)
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")

        t0 = time.monotonic()
        self.visual = BPPVisualEncoder(ckpt_path=BPP_CKPT, load_weights=True).to(device).eval()
        self.policy, self.encoder, self.payload = load_acl_policy_from_ckpt(self.checkpoint, device=device)
        cfg = self.payload["config"]
        self.demo_stride = int(cfg.get("demo_stride", 8))
        self.use_a_mem = bool(cfg.get("use_a_mem", True))

        # Load frozen 5%-S5-trained Reuse-IDM + strictly-S5 bank to infer `a_mem_norm` from RGB test demos!
        if self.use_a_mem:
            idm_ckpt = Path(cfg["idm_ckpt"])
            idm_pl = torch.load(idm_ckpt, map_location="cpu", weights_only=False)
            idm_mode = str(idm_pl["idm_mode"])
            icfg_p = idm_ckpt.parent / "config.json"
            icfg = json.loads(icfg_p.read_text()) if icfg_p.is_file() else {}
            self.idm = ReuseHindsightIDM(
                idm_mode=idm_mode,
                d_model=int(icfg.get("d_model", 512)),
                num_layers=int(icfg.get("num_layers", 6)),
                top_k=int(icfg.get("top_k", 8)),
                dropout=float(icfg.get("dropout", 0.15)),
            ).to(device).eval()
            self.idm.load_state_dict(idm_pl["model"], strict=True)
            if idm_mode == "reuse_idm":
                gpu_data = load_benchmark_data_strict_s5(benchmark, device=device)
                self.s5_bank: Optional[S5ReuseActionBank] = S5ReuseActionBank(
                    data=gpu_data, encoder=self.encoder, stride=int(icfg.get("bank_stride", 2)), device=device
                )
                del gpu_data
                torch.cuda.empty_cache()
            else:
                self.s5_bank = None
        else:
            self.idm = None
            self.s5_bank = None

        self.tasks = get_combo_test_tasks() if benchmark == "combination" else get_chain_tasks()
        self.prompt_memories: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._preencode_all_prompts()

        # Free IDM & S5 bank after pre-encoding all test prompts (maximizes GPU headroom during rollout!)
        self.idm = None
        self.s5_bank = None
        torch.cuda.empty_cache()

        mem_lens = [v["h_mem"].shape[0] for v in self.prompt_memories.values()]
        print(
            f"[E42ACLServer:{benchmark}] Ready: ckpt={self.checkpoint.name} mode={self.prompt_mode} "
            f"stride={self.demo_stride} a_mem={self.use_a_mem} prompts={len(self.prompt_memories)} "
            f"(M={min(mem_lens)}..{max(mem_lens)}) dev={device} startup={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    @torch.inference_mode()
    def _infer_rgb_a_mem(self, feats_gpu: torch.Tensor, anchor_steps: np.ndarray) -> torch.Tensor:
        """Infer `a_mem_norm (M, 16, 10)` strictly from RGB CLIP features of a single test demo."""
        M = len(anchor_steps)
        if not self.use_a_mem or self.idm is None:
            return torch.zeros((M, ACTION_HORIZON, ACTION_DIM_10D), dtype=torch.float32, device=self.device)
        T = int(feats_gpu.shape[0])
        fo = torch.zeros((1,), dtype=torch.long, device=self.device)
        el = torch.tensor([T], dtype=torch.long, device=self.device)
        ep_t = torch.zeros((M,), dtype=torch.long, device=self.device)
        fr_t = torch.from_numpy(anchor_steps.astype(np.int64)).to(self.device)

        vis_w = _gather_hindsight_vis(feats_gpu, fo, el, ep_t, fr_t)
        beh_t, z_op = (
            encode_clips_3windows(self.encoder, feats_gpu, fo, el, ep_t, fr_t, use_bf16=self.use_bf16)
            if self.idm.idm_mode in ("enc_only", "reuse_idm")
            else (None, None)
        )
        if self.s5_bank is not None and self.idm.idm_mode == "reuse_idm":
            a_don, a_pri, d_sim, d_w = self.s5_bank.retrieve_topk(z_op, ep_query=None, k=self.idm.top_k)
        else:
            a_don = a_pri = d_sim = d_w = None

        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            pred_n, _ = self.idm(vis_w, beh_t, a_don, a_pri, d_sim, d_w)
        return pred_n.float().clamp(-2.5, 2.5).contiguous()

    @torch.inference_mode()
    def _encode_from_clip_feats(self, demo_feats: torch.Tensor) -> Dict[str, Any]:
        feats_gpu = demo_feats.to(self.device, dtype=torch.float32)
        h_mem, b_mem, anchor_steps = encode_demo_clips_from_features(
            self.encoder, feats_gpu, stride=self.demo_stride, use_bf16=self.use_bf16
        )
        a_mem_norm = self._infer_rgb_a_mem(feats_gpu, anchor_steps)

        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            k_d, v_d, a_d = self.policy.precompute_demo(
                h_mem.unsqueeze(0), b_mem.unsqueeze(0), a_mem_norm.unsqueeze(0)
            )
        return {
            "h_mem": h_mem.contiguous(),
            "b_mem": b_mem.contiguous(),
            "a_mem": a_mem_norm.contiguous(),
            "pre": (
                k_d.squeeze(0).float().contiguous(),
                v_d.squeeze(0).float().contiguous(),
                a_d.squeeze(0).float().contiguous(),
            ),
        }

    @torch.inference_mode()
    def _encode_single_demo(self, d: h5py.Group, conv: str) -> Dict[str, Any]:
        av = np.ascontiguousarray(d["obs/agentview_rgb"][:])
        eh = np.ascontiguousarray(d["obs/eye_in_hand_rgb"][:])
        feats = self.visual.encode_dual_camera_uint8(
            av, eh, convention=conv, batch_size=256,
            autocast_dtype=torch.float16 if self.device.type == "cuda" else None,
        )
        return self._encode_from_clip_feats(feats)

    @torch.inference_mode()
    def _preencode_all_prompts(self) -> None:
        n_tasks = len(self.tasks)
        if self.benchmark == "combination":
            cached_map: Dict[Tuple[str, int], Tuple[int, int]] = {}
            ff_mmap = None
            if (COMBO_CACHE_DIR / "episodes.json").is_file() and (COMBO_CACHE_DIR / "frame_features.npy").is_file():
                eps = json.loads((COMBO_CACHE_DIR / "episodes.json").read_text())
                ff_mmap = np.load(COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
                for e in eps:
                    if e["fold"] == "test":
                        cached_map[(e["task"], int(e["demo_idx"]))] = (int(e["offset"]), int(e["offset"] + e["frames"]))
            for ti, task in enumerate(self.tasks):
                src_ti = (ti + 1) % n_tasks if self.prompt_mode == "counterfactual" else ti
                src_task = self.tasks[src_ti]
                h5_f = None
                for slot in range(DEFAULT_PROMPT_SLOTS):
                    di = slot + SHIFT_OFFSET if self.prompt_mode == "shifted" else slot
                    if ff_mmap is not None and (src_task, di) in cached_map:
                        lo, hi = cached_map[(src_task, di)]
                        feats = torch.from_numpy(np.array(ff_mmap[lo:hi], copy=True))
                        self.prompt_memories[(ti, slot)] = self._encode_from_clip_feats(feats)
                    else:
                        if h5_f is None:
                            h5_f = h5py.File(COMBO_HDF5_DIR / f"{src_task}_demo.hdf5", "r")
                        conv = str(h5_f["data"].attrs.get("macros_image_convention", "opengl"))
                        self.prompt_memories[(ti, slot)] = self._encode_single_demo(h5_f[f"data/demo_{di}"], conv)
                if h5_f is not None:
                    h5_f.close()
        else:
            clip_cache = (
                torch.load(EVAL_DEMO_CLIP_CACHE, map_location="cpu", weights_only=True)
                if EVAL_DEMO_CLIP_CACHE.is_file()
                else None
            )
            for ti, task in enumerate(self.tasks):
                src_ti = (ti + 1) % n_tasks if self.prompt_mode == "counterfactual" else ti
                src_task = self.tasks[src_ti]
                h5_f = None
                for slot in range(DEFAULT_PROMPT_SLOTS):
                    di = slot + SHIFT_OFFSET if self.prompt_mode == "shifted" else slot
                    prefix = "shifted" if self.prompt_mode == "shifted" else "default"
                    ck = f"{prefix}/{src_task}/demo_{di}"
                    if clip_cache is not None and ck in clip_cache:
                        self.prompt_memories[(ti, slot)] = self._encode_from_clip_feats(clip_cache[ck])
                    else:
                        if h5_f is None:
                            h5_f = h5py.File(CHAIN_HDF5_DIR / f"{src_task}_demo.hdf5", "r")
                        conv = str(h5_f["data"].attrs.get("macros_image_convention", "opengl"))
                        self.prompt_memories[(ti, slot)] = self._encode_single_demo(h5_f[f"data/demo_{di}"], conv)
                if h5_f is not None:
                    h5_f.close()

    @torch.inference_mode()
    def predict_batch(self, items: List[Tuple[int, int, int, int, np.ndarray]]) -> List[Tuple[np.ndarray, float, float]]:
        B = len(items)
        all_av = np.concatenate([it[4][:, 0] for it in items], axis=0)
        all_eh = np.concatenate([it[4][:, 1] for it in items], axis=0)
        q_feats = self.visual.encode_dual_camera_uint8(
            all_av, all_eh, convention="opengl", batch_size=max(64, 2 * B),
            autocast_dtype=torch.float16 if self.device.type == "cuda" else None,
        )
        h_q = q_feats.view(B, 2, 2, EMBED_DIM).reshape(B, 4, EMBED_DIM).float()

        mems = [self.prompt_memories[(it[0], it[1])] for it in items]
        lens = [int(m["h_mem"].shape[0]) for m in mems]
        M_max = max(lens)

        mem_pad_mask = torch.zeros((B, M_max), dtype=torch.bool, device=self.device)
        h_mem_pad = torch.zeros((B, M_max, 4, EMBED_DIM), dtype=torch.float32, device=self.device)
        b_mem_pad = torch.zeros((B, M_max, 4, EMBED_DIM), dtype=torch.float32, device=self.device)
        a_mem_pad = torch.zeros((B, M_max, ACTION_HORIZON, ACTION_DIM_10D), dtype=torch.float32, device=self.device)
        k_pad = torch.zeros((B, M_max * 4, EMBED_DIM), dtype=torch.float32, device=self.device)
        v_pad = torch.zeros((B, M_max * 4, EMBED_DIM), dtype=torch.float32, device=self.device)

        for i, m in enumerate(mems):
            L = lens[i]
            h_mem_pad[i, :L] = m["h_mem"]
            b_mem_pad[i, :L] = m["b_mem"]
            a_mem_pad[i, :L] = m["a_mem"]
            k_d, v_d, _ = m["pre"]
            k_pad[i, : L * 4] = k_d
            v_pad[i, : L * 4] = v_d
            if L < M_max:
                mem_pad_mask[i, L:] = True

        init_noise = torch.empty((B, ACTION_HORIZON, ACTION_DIM_10D), dtype=torch.float32)
        for i, it in enumerate(items):
            g = torch.Generator(device="cpu").manual_seed(int(it[2]) & 0xFFFFFFFF)
            init_noise[i] = torch.randn((ACTION_HORIZON, ACTION_DIM_10D), generator=g)
        init_noise = init_noise.to(self.device)

        no_demo = all(it[3] == -2 for it in items)
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            out = self.policy.predict_action(
                h_q,
                h_mem_pad,
                b_mem_pad,
                a_mem_pad,
                mem_pad_mask=mem_pad_mask,
                init_noise=init_noise,
                no_demo=no_demo,
                precomputed_demo=(k_pad, v_pad, a_mem_pad),
            )

        act7 = extract_exec_actions(out["action_10d"].float(), exec_horizon=EXEC_HORIZON).cpu().numpy()
        w = out["weights"].float()
        max_w, arg_w = w.max(dim=-1)
        max_w_np = max_w.cpu().numpy()
        arg_w_np = arg_w.cpu().numpy()
        return [
            (np.ascontiguousarray(act7[i], dtype=np.float32), float(arg_w_np[i]), float(max_w_np[i]))
            for i in range(B)
        ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--socket", type=Path, required=True)
    p.add_argument("--prompt-mode", type=str, required=True, choices=("default", "shifted", "counterfactual", "no_demo"))
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--coalesce-ms", type=float, default=4.0)
    p.add_argument("--no-bf16", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = E42ACLBatchedEngine(
        benchmark=args.benchmark,
        checkpoint=args.checkpoint,
        prompt_mode=args.prompt_mode,
        device=device,
        use_bf16=not args.no_bf16,
    )
    server = E21UnixServer(
        engine, args.socket, max_batch=args.max_batch, coalesce_ms=args.coalesce_ms
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
