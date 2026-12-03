"""E24 Phase B Batched GPU Policy Server with On-the-Fly V100 Local Clip Retrieval.

Strictly matches `e21.policy_server.E21BatchedEngine` & `E21UnixServer` protocol:
  - Encodes every unseen test Demo's stride-16 local clips `b_mem` using frozen `G2 Full` (`e19_g2`).
  - Uses ONLY `b_mem` (ZERO query future frames, ZERO test task labels, ZERO U_95% actions)
    to retrieve 1 auxiliary 16-frame local clip per Demo slot from the frozen V100 segment bank
    (210,701 train-only segments -> automatically 100% cross-task & cross-layout vs unseen test tasks):
      * `local_beh_aug`: Top-1 cosine match in centered G2 Full latent space (<1 ms on GPU).
      * `random_clip_aug`: Deterministic random segment from V100 bank (matched control).
  - Precomputes `(k_orig, k_aug)` and `(v_orig, v_aug)` once per Demo and serves batched DDIM
    action chunks bit-identically to `e21.policy_server` / `e22.policy_server`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.actions import ActionNormalizer, extract_exec_actions
from e20.encoders import encode_demo_clips_from_features
from e21 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    BEHAVIOR_STRIDE,
    EMBED_DIM,
    EXEC_HORIZON,
    NUM_BEHAVIOR_TOKENS,
)
from e21.policy_server import E21BatchedEngine, E21UnixServer
from e22.encoders import load_e22_frozen_encoder

from .phase_b_policy import E24PhaseBPolicy
from .phase_b_retrieval import E24_PHASE_B_TABLES_DIR


def load_phase_b_policy_from_ckpt(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
) -> Tuple[E24PhaseBPolicy, torch.nn.Module, Dict[str, Any]]:
    payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    method_key = str(payload.get("method_key", "e19_g2"))
    cfg = payload.get("config", {})
    dev = torch.device(device)

    an_sd = payload["action_normalizer"]
    action_normalizer = ActionNormalizer(scale=an_sd["scale"], offset=an_sd["offset"])
    policy = E24PhaseBPolicy(
        z_mean=payload["z_mean"],
        latent_std_s_c=float(payload["latent_std_s_c"]),
        action_normalizer=action_normalizer,
        lambda_align=float(cfg.get("lambda_align", 0.1)),
        dropout=float(cfg.get("dropout", 0.1)),
    )
    policy.reader.load_state_dict(payload["reader"], strict=True)
    policy.spatial_adapter.load_state_dict(payload["spatial_adapter"], strict=True)
    policy.visual_skip_cond.load_state_dict(payload["visual_skip_cond"], strict=True)
    policy.action_decoder.load_state_dict(payload["action_decoder"], strict=True)
    policy.aug_key_emb.data.copy_(payload["aug_key_emb"])
    policy.eval()

    encoder = load_e22_frozen_encoder(method_key, device=dev)
    assert encoder is not None
    return policy.to(dev), encoder, payload


class E24PhaseBBatchedEngine(E21BatchedEngine):
    """Exact E21/E22 batched inference engine extended with V100 local clip retrieval."""

    def __init__(
        self,
        *,
        checkpoint: Path,
        prompt_mode: str,
        aug_mode: str,
        device: torch.device,
        use_bf16: bool = True,
    ):
        assert aug_mode in ("local_beh_aug", "random_clip_aug")
        self.aug_mode = aug_mode
        self._rand_counter = 0

        # Load frozen V100 segment bank onto GPU (~1.3 GB fp16)
        bank_pl = torch.load(
            E24_PHASE_B_TABLES_DIR / "v100_seg_bank_e19_g2_fp16.pt",
            map_location="cpu",
            weights_only=False,
        )
        assert bank_pl["uses_u95_actions"] is False
        assert bank_pl["uses_val_or_test_segments"] is False
        self._bank_z_mean = bank_pl["z_mean"].to(device=device, dtype=torch.float32)  # (4, 768)
        self._bank_raw = bank_pl["b_bank_raw_fp16"].to(device=device, dtype=torch.float16)  # (N, 4, 768)
        self._bank_unit = bank_pl["b_bank_unit_fp16"].to(device=device, dtype=torch.float16)  # (N, 3072)
        self._n_bank = int(bank_pl["num_bank_segments"])

        import e21.policy_server as _e21_ps

        orig_loader = _e21_ps.load_e21_policy_from_ckpt
        _e21_ps.load_e21_policy_from_ckpt = load_phase_b_policy_from_ckpt
        try:
            super().__init__(
                checkpoint=checkpoint,
                prompt_mode=prompt_mode,
                device=device,
                use_bf16=use_bf16,
            )
        finally:
            _e21_ps.load_e21_policy_from_ckpt = orig_loader

    @torch.inference_mode()
    def _retrieve_b_aug_for_demo(self, b_mem: torch.Tensor) -> torch.Tensor:
        """Retrieve `(1, M, 4, 768)` auxiliary local clips from frozen V100 bank using ONLY `b_mem`."""
        M = b_mem.shape[0]
        if self.aug_mode == "local_beh_aug":
            q_u = F.normalize(
                (b_mem.float() - self._bank_z_mean.unsqueeze(0)).reshape(M, -1), dim=-1
            ).half()
            sims = torch.matmul(q_u, self._bank_unit.T)  # (M, 210701)
            best_idx = sims.argmax(dim=1)
            return self._bank_raw[best_idx].unsqueeze(0).float()

        self._rand_counter += 1
        rng = np.random.default_rng(249000 + self._rand_counter)
        r_idx = torch.from_numpy(rng.integers(0, self._n_bank, size=M)).to(self.device)
        return self._bank_raw[r_idx].unsqueeze(0).float()

    @torch.inference_mode()
    def _encode_from_clip_feats(self, demo_feats: torch.Tensor) -> Dict[str, Any]:
        feats_gpu = demo_feats.to(self.device, non_blocking=True).float()
        assert self.encoder is not None
        h_mem, b_mem, _ = encode_demo_clips_from_features(
            self.encoder, feats_gpu, stride=BEHAVIOR_STRIDE, use_bf16=self.use_bf16
        )
        b_aug = self._retrieve_b_aug_for_demo(b_mem)  # (1, M, 4, 768)

        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            k_d, v_d = self.policy.encode_demo_with_aug(
                h_mem.unsqueeze(0), b_mem.unsqueeze(0), mem_pad_mask=None, b_aug=b_aug
            )
        # Store split (k_orig, k_aug) and (v_orig, v_aug) of shape (M*4, 768) each
        mk = h_mem.shape[0] * NUM_BEHAVIOR_TOKENS
        k_s = k_d.squeeze(0).float().contiguous()
        v_s = v_d.squeeze(0).float().contiguous()
        return {
            "h_mem": h_mem.contiguous(),
            "b_mem": b_mem.contiguous(),
            "pre": (k_s[:mk], k_s[mk:], v_s[:mk], v_s[mk:]),
        }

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
        K = NUM_BEHAVIOR_TOKENS
        h_mem = torch.zeros((B, M_max, 4, EMBED_DIM), device=self.device, dtype=torch.float32)
        b_mem = torch.zeros((B, M_max, K, EMBED_DIM), device=self.device, dtype=torch.float32)
        pad_mask = torch.ones((B, M_max), device=self.device, dtype=torch.bool)
        k_batch = torch.zeros((B, 2 * M_max * K, EMBED_DIM), device=self.device, dtype=torch.float32)
        v_batch = torch.zeros((B, 2 * M_max * K, EMBED_DIM), device=self.device, dtype=torch.float32)

        for i, m in enumerate(mems):
            ml = m["h_mem"].shape[0]
            h_mem[i, :ml] = m["h_mem"]
            b_mem[i, :ml] = m["b_mem"]
            k_o, k_a, v_o, v_a = m["pre"]
            k_batch[i, : ml * K] = k_o
            k_batch[i, M_max * K : M_max * K + ml * K] = k_a
            v_batch[i, : ml * K] = v_o
            v_batch[i, M_max * K : M_max * K + ml * K] = v_a
            pad_mask[i, :ml] = False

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
            out = self.policy.predict_action_with_aug(
                h_q,
                h_mem,
                b_mem,
                mem_pad_mask=pad_mask,
                precomputed_demo=(k_batch, v_batch),
                init_noise=z0,
                apply_adapter=self.apply_adapter,
                no_demo=is_no_demo,
            )

        act_10d = out["actions_10d"].float().cpu().numpy()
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
    p.add_argument("--aug-mode", type=str, required=True, choices=("local_beh_aug", "random_clip_aug"))
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--coalesce-ms", type=float, default=4.0)
    p.add_argument("--no-bf16", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = E24PhaseBBatchedEngine(
        checkpoint=args.checkpoint,
        prompt_mode=args.prompt_mode,
        aug_mode=args.aug_mode,
        device=device,
        use_bf16=not args.no_bf16,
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
