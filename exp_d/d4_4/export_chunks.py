#!/usr/bin/env python3
"""Export frozen 32x768 chunk_cache_32x768.pt from a completed D4.4 encoder_ema.pt."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d2.model import D2SpatialBehaviorEncoder
from exp_d.d2.pretrain import export_frozen_chunk_cache
from exp_d.d4_4 import (
    DEFAULT_SEED, DINO_DIM, DINOV2_P4X4_CACHE_DIR, DINOV2_S4_CACHE_DIR,
    ENC_NUM_ST_LAYERS, VARIANT_SPECS, variant_pretrain_dir,
)

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()
    run_dir = variant_pretrain_dir(args.variant, args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pl = torch.load(run_dir / "encoder_ema.pt", map_location="cpu", weights_only=False)
    enc = D2SpatialBehaviorEncoder(embed_dim=DINO_DIM, num_st_layers=ENC_NUM_ST_LAYERS, dropout=0.0)
    enc.load_state_dict(pl["encoder_state_dict"], strict=True)
    enc.eval()
    assert sum(x.numel() for x in enc.parameters()) == 42_573_312
    info = export_frozen_chunk_cache(
        enc, run_dir / "chunk_cache_32x768.pt", device,
        p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, s4_cache_dir=DINOV2_S4_CACHE_DIR,
    )
    print(f"[Export:{args.variant}] DONE -> {run_dir / 'chunk_cache_32x768.pt'} | {info}", flush=True)

if __name__ == "__main__":
    main()
