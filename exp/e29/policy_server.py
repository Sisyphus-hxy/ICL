"""E29 Batched GPU Policy Server over Unix Domain Socket for LIBERO-Gen Goal Chain Eval.

Loads any E29 downstream policy checkpoint and its strictly frozen `LocalBehaviorEncoder`
directly from `payload["config"]["encoder_ckpt"]`, reusing the exact bit-identical
`E21BatchedEngine` and `E21UnixServer` inference loop.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from e5.actions import ActionNormalizer
from e21.policy import E21Policy, build_e21_policy
from e21.policy_server import E21BatchedEngine, E21UnixServer

from .train_downstream import load_frozen_e29_local_encoder


def load_e29_policy_from_ckpt(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
) -> Tuple[E21Policy, Optional[torch.nn.Module], Dict[str, Any]]:
    payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    arch_key = str(payload["arch_key"])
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

    enc_ckpt = cfg["encoder_ckpt"]
    encoder = load_frozen_e29_local_encoder(enc_ckpt, device=dev) if policy.uses_behavior_encoder else None
    return policy.to(dev), encoder, payload


class E29BatchedEngine(E21BatchedEngine):
    def __init__(self, *, checkpoint: Path, prompt_mode: str, device: torch.device, use_bf16: bool = True):
        import e21.policy_server as _e21_ps

        orig_loader = _e21_ps.load_e21_policy_from_ckpt
        _e21_ps.load_e21_policy_from_ckpt = load_e29_policy_from_ckpt
        try:
            super().__init__(
                checkpoint=checkpoint,
                prompt_mode=prompt_mode,
                device=device,
                use_bf16=use_bf16,
            )
        finally:
            _e21_ps.load_e21_policy_from_ckpt = orig_loader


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
    p.add_argument("--no-bf16", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = E29BatchedEngine(
        checkpoint=args.checkpoint,
        prompt_mode=args.prompt_mode,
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
