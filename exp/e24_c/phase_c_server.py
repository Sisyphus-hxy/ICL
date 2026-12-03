"""E24-C Batched GPU Policy Server with On-the-Fly Retrieval Modes.

Supports:
  - `local_beh_aug`     : G2 Full centered cosine retrieval (used for B1_nometa).
  - `noreuse_retrieval` : G2-NoReuse centered cosine retrieval -> G2 Full latent lookup (B3).
  - `clip_16f_mean`     : Raw 16-frame mean-pooled CLIP retrieval -> G2 Full latent lookup (B4).
  - `temporal_shuffle`  : G2 Full retrieval + deterministic random slot permutation (B5).

Strictly maintains zero Query future frames, zero test task labels, zero U95% actions,
and zero val/test segments in the V100 bank.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

from e20.encoders import encode_demo_clips_from_features
from e21 import BEHAVIOR_STRIDE, NUM_BEHAVIOR_TOKENS
from e21.policy_server import E21BatchedEngine, E21UnixServer
from e22.encoders import load_e22_frozen_encoder
from e24.phase_b_retrieval import E24_PHASE_B_TABLES_DIR
from e24.phase_b_server import load_phase_b_policy_from_ckpt

from . import E24_C_TABLES_DIR


class E24CBatchedEngine(E21BatchedEngine):
    """Batched inference engine supporting E24-C retrieval & slot-permutation ablations."""

    def __init__(
        self,
        *,
        checkpoint: Path,
        prompt_mode: str,
        aug_mode: str,
        device: torch.device,
        use_bf16: bool = True,
    ):
        assert aug_mode in ("local_beh_aug", "noreuse_retrieval", "clip_16f_mean", "temporal_shuffle")
        self.aug_mode = aug_mode
        self._shuf_counter = 0

        # Always load G2 Full V100 raw bank (so Policy always receives G2 Full latent tokens!)
        full_bank = torch.load(
            E24_PHASE_B_TABLES_DIR / "v100_seg_bank_e19_g2_fp16.pt",
            map_location="cpu",
            weights_only=False,
        )
        assert full_bank["uses_u95_actions"] is False
        assert full_bank["uses_val_or_test_segments"] is False
        self._full_bank_raw = full_bank["b_bank_raw_fp16"].to(device=device, dtype=torch.float16)

        if aug_mode in ("local_beh_aug", "temporal_shuffle"):
            self._ret_z_mean = full_bank["z_mean"].to(device=device, dtype=torch.float32)
            self._ret_bank_unit = full_bank["b_bank_unit_fp16"].to(device=device, dtype=torch.float16)
            self.retrieval_encoder = None
        elif aug_mode == "noreuse_retrieval":
            nr_bank = torch.load(
                E24_C_TABLES_DIR / "v100_seg_bank_g2_no_reuse_fp16.pt",
                map_location="cpu",
                weights_only=False,
            )
            assert nr_bank["uses_u95_actions"] is False
            assert nr_bank["uses_val_or_test_segments"] is False
            assert np.array_equal(nr_bank["train_global_seg_idx"], full_bank["train_global_seg_idx"])
            self._ret_z_mean = nr_bank["z_mean"].to(device=device, dtype=torch.float32)
            self._ret_bank_unit = nr_bank["b_bank_unit_fp16"].to(device=device, dtype=torch.float16)
            self.retrieval_encoder = load_e22_frozen_encoder("g2_no_reuse", device=device)
        elif aug_mode == "clip_16f_mean":
            c_bank = torch.load(
                E24_C_TABLES_DIR / "v100_seg_bank_clip_16f_mean_fp16.pt",
                map_location="cpu",
                weights_only=False,
            )
            assert c_bank["uses_u95_actions"] is False
            assert c_bank["uses_val_or_test_segments"] is False
            assert np.array_equal(c_bank["train_global_seg_idx"], full_bank["train_global_seg_idx"])
            self._ret_z_mean = c_bank["z_mean"].to(device=device, dtype=torch.float32)
            self._ret_bank_unit = c_bank["b_bank_unit_fp16"].to(device=device, dtype=torch.float16)
            self.retrieval_encoder = None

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
    def _retrieve_b_aug(
        self,
        *,
        feats_gpu: torch.Tensor,
        b_mem_full: torch.Tensor,
        anchor_steps: np.ndarray,
    ) -> torch.Tensor:
        M = b_mem_full.shape[0]
        if self.aug_mode in ("local_beh_aug", "temporal_shuffle"):
            q_feat = b_mem_full.float()
        elif self.aug_mode == "noreuse_retrieval":
            assert self.retrieval_encoder is not None
            _, b_mem_nr, _ = encode_demo_clips_from_features(
                self.retrieval_encoder, feats_gpu, stride=BEHAVIOR_STRIDE, use_bf16=self.use_bf16
            )
            q_feat = b_mem_nr.float()
        elif self.aug_mode == "clip_16f_mean":
            T = int(feats_gpu.shape[0])
            offs = torch.arange(16, device=self.device, dtype=torch.long)[None, :]
            idx16 = torch.from_numpy(anchor_steps.astype(np.int64)).to(self.device)[:, None] + offs
            pad = idx16 >= T
            f16 = feats_gpu[idx16.clamp_max(T - 1)].float()
            vm = (~pad).float()[:, :, None, None]
            q_feat = (f16 * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1.0)
        else:
            raise ValueError(f"Unsupported aug_mode={self.aug_mode!r}")

        q_u = F.normalize((q_feat - self._ret_z_mean.unsqueeze(0)).reshape(M, -1), dim=-1).half()
        sims = torch.matmul(q_u, self._ret_bank_unit.T)
        best_idx = sims.argmax(dim=1)
        b_aug = self._full_bank_raw[best_idx].unsqueeze(0).float()

        if self.aug_mode == "temporal_shuffle" and M > 1:
            self._shuf_counter += 1
            rng = np.random.default_rng(245550 + self._shuf_counter)
            perm = torch.from_numpy(rng.permutation(M)).to(device=self.device, dtype=torch.long)
            b_aug = b_aug[:, perm]
        return b_aug

    @torch.inference_mode()
    def _encode_from_clip_feats(self, demo_feats: torch.Tensor) -> Dict[str, Any]:
        feats_gpu = demo_feats.to(self.device, non_blocking=True).float()
        assert self.encoder is not None
        h_mem, b_mem, anchor_steps = encode_demo_clips_from_features(
            self.encoder, feats_gpu, stride=BEHAVIOR_STRIDE, use_bf16=self.use_bf16
        )
        b_aug = self._retrieve_b_aug(feats_gpu=feats_gpu, b_mem_full=b_mem, anchor_steps=anchor_steps)

        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            k_d, v_d = self.policy.encode_demo_with_aug(
                h_mem.unsqueeze(0), b_mem.unsqueeze(0), mem_pad_mask=None, b_aug=b_aug
            )
        mk = h_mem.shape[0] * NUM_BEHAVIOR_TOKENS
        k_s = k_d.squeeze(0).float().contiguous()
        v_s = v_d.squeeze(0).float().contiguous()
        return {
            "h_mem": h_mem.contiguous(),
            "b_mem": b_mem.contiguous(),
            "pre": (k_s[:mk], k_s[mk:], v_s[:mk], v_s[mk:]),
        }

    # Reuse exact `predict_batch` from E24PhaseBBatchedEngine
    from e24.phase_b_server import E24PhaseBBatchedEngine as _PB
    predict_batch = _PB.predict_batch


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
    p.add_argument(
        "--aug-mode",
        type=str,
        required=True,
        choices=("local_beh_aug", "noreuse_retrieval", "clip_16f_mean", "temporal_shuffle"),
    )
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--coalesce-ms", type=float, default=4.0)
    p.add_argument("--no-bf16", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = E24CBatchedEngine(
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
