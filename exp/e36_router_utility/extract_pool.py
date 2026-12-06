"""Step 1: Extract and cache frozen E36 embeddings & targets for 3x512=1,536 held-out clips."""

from __future__ import annotations

import argparse
import torch

from . import DEFAULT_N_PER_DS, DEFAULT_SAMPLE_SEED, E36_FINAL_CKPT
from .common import extract_and_cache_pool, file_sha256


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-per-ds", type=int, default=DEFAULT_N_PER_DS)
    p.add_argument("--seed", type=int, default=DEFAULT_SAMPLE_SEED)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sha = file_sha256(E36_FINAL_CKPT)
    print(f"[ExtractPool] E36 checkpoint SHA-256: {sha[:16]}... | dev={device}", flush=True)
    path = extract_and_cache_pool(device, n_per_ds=args.n_per_ds, seed=args.seed, force=args.force)
    print(f"[ExtractPool] Ready: {path}", flush=True)


if __name__ == "__main__":
    main()
