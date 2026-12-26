#!/usr/bin/env python3
"""D14 Phase 1a — Encode RLBench-18 5Hz Bank with All Six Frozen Behavior Encoders.

Strictly preserves each model's native export mechanism with ZERO encoder retraining/finetuning:
  1. `raw_125hz`     : 4-frame mean-pooled DINOv2 4x4 -> `(M, 32, 768)`
  2. `lam_base`      : LIBERO-only `D2` `encoder_ema.pt` (ungated)
  3. `d3_cell_reuse` : LIBERO-only `D3-CellReuse` `encoder_ema.pt` (E0-native Top-8 soft gate)
  4. `d13_2_lam`     : LIBERO+DROID `D13.2-LAM` `encoder_ema.pt` (ungated)
  5. `d13_2_a`       : LIBERO+DROID `D13.2-A` `encoder_ema.pt` (E0-native Top-8 soft gate)
  6. `d13_2_d`       : LIBERO+DROID `D13.2-D` `encoder_ema.pt` (DINO Top-2+6 soft gate)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_torch_save
from exp_d.d2 import DINO_DIM, NUM_SPATIAL_TOKENS
from exp_d.d5_2.dense_5hz_bank import pool_s4_episode_to_1_25hz
from exp_d.d13_2.model import load_d13_2_frozen_encoder

from exp_d.d14 import (
    DEFAULT_SEED,
    MAX_DEMO_CHUNKS,
    SIX_MODELS,
    chunk_cache_path,
    ensure_dirs,
    p4x4_bank_path,
    resolve_d14_model,
)


@torch.inference_mode()
def encode_model_chunks(
    model_key: str,
    *,
    seed: int = DEFAULT_SEED,
    device: torch.device = torch.device("cuda:0"),
    overwrite: bool = False,
) -> Path:
    ensure_dirs()
    out_path = chunk_cache_path(model_key, seed)
    if out_path.is_file() and not overwrite:
        print(f"[D14 Encode:{model_key}] Reusing existing chunk cache: {out_path.name}", flush=True)
        return out_path

    bank_p = p4x4_bank_path()
    assert bank_p.is_file(), f"Missing Phase 0 bank: {bank_p}"
    bank = torch.load(bank_p, map_location="cpu", weights_only=False)
    patches_s4: torch.Tensor = bank["patches_s4"]
    ep_s4_spans: Dict[int, Tuple[int, int]] = bank["ep_s4_spans"]
    episodes = bank["manifest"]["episodes"]

    art = resolve_d14_model(model_key, seed=seed)
    t0 = time.monotonic()

    enc = None
    saliency_mode = "raw_mean_pool_125hz"
    active_cell = False
    if model_key != "raw_125hz":
        enc_ckpt = Path(art["encoder_ckpt"])
        assert enc_ckpt.is_file(), f"Missing frozen encoder ckpt for {model_key}: {enc_ckpt}"
        enc, _ = load_d13_2_frozen_encoder(enc_ckpt, device=device)
        enc.eval()
        assert sum(p.numel() for p in enc.parameters() if p.requires_grad) == 0
        saliency_mode = str(enc.saliency_mode)
        active_cell = bool(enc.active_cell_reuse)

    print(
        f"[D14 Encode:{model_key}] Encoding {len(episodes)} episodes | "
        f"saliency={saliency_mode} active_cell={active_cell} dev={device}",
        flush=True,
    )

    chunk_list: List[torch.Tensor] = []
    ep_chunk_spans: Dict[int, Tuple[int, int]] = {}
    c_off = 0
    n_truncated = 0

    for i, rec in enumerate(episodes):
        eid = int(rec["ep_id"])
        off, ln = ep_s4_spans[eid]
        ep_s4 = patches_s4[off : off + ln]
        if model_key == "raw_125hz":
            pm = pool_s4_episode_to_1_25hz(ep_s4).half().cpu()
        else:
            assert enc is not None
            pm = enc.encode_s4_episode_to_chunks(ep_s4, batch_chunks=128, use_bf16=True).half().cpu()

        if pm.shape[0] > MAX_DEMO_CHUNKS:
            pm = pm[:MAX_DEMO_CHUNKS].contiguous()
            n_truncated += 1
        m = int(pm.shape[0])
        assert pm.shape == (m, NUM_SPATIAL_TOKENS, DINO_DIM), f"Bad chunk shape {tuple(pm.shape)}"
        assert torch.isfinite(pm).all(), f"Non-finite chunk latent in {model_key}/ep{eid}"
        ep_chunk_spans[eid] = (c_off, m)
        c_off += m
        chunk_list.append(pm)

        if (i + 1) % 300 == 0 or (i + 1) == len(episodes):
            print(f"  [{model_key}] {i+1}/{len(episodes)} eps ({c_off:,} chunks, {time.monotonic()-t0:.1f}s)", flush=True)

    if enc is not None:
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    chunk_latents = torch.cat(chunk_list, dim=0).contiguous()
    atomic_torch_save(
        {
            "model_key": model_key,
            "label": art["display_label"],
            "saliency_mode": saliency_mode,
            "active_cell_reuse": active_cell,
            "encoder_ckpt": str(art.get("encoder_ckpt") or ""),
            "max_demo_chunks": MAX_DEMO_CHUNKS,
            "truncated_episodes": int(n_truncated),
            "chunk_latents": chunk_latents,
            "ep_chunk_spans": ep_chunk_spans,
            "total_chunks": int(c_off),
        },
        out_path,
    )
    print(
        f"[D14 Encode DONE:{model_key}] Saved {out_path.name} "
        f"({c_off:,} chunks, {chunk_latents.nbytes / 1e6:.1f} MB, trunc={n_truncated}) "
        f"in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=list(SIX_MODELS), choices=SIX_MODELS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for mk in args.models:
        encode_model_chunks(mk, seed=args.seed, device=device, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
