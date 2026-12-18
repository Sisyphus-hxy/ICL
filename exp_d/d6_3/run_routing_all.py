#!/usr/bin/env python3
"""D6.3 Routing Cache Generator: Computes exact routing outputs for all (model, channel) pairs.

Saves compact per-(model, channel) routing results to `cache/routing_<model>_<channel>.pt`
so Part 1, Part 2, Part 3 (Router Top-1 physical compatibility), and Part 4 share identical
exact routing arrays with zero redundant GPU passes.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import seed_everything
from exp_d.d6_3 import D63_CACHE_DIR, MODEL_ORDER, MODEL_SPECS, ensure_dirs
from exp_d.d6_3.routing_engine import (
    compute_exact_priors,
    get_or_build_balanced_pools,
    run_channel_routing,
)


def channels_for_model(mk: str) -> List[str]:
    spec = MODEL_SPECS[mk]
    if mk == "raw_125hz":
        return ["raw_cos"]
    chs: List[str] = []
    if spec["has_router"]:
        chs.append("router")
    if spec.get("has_pz_router"):
        chs.append("router_pz")
    chs.extend(["z_op_cos", "z_ctx_cos", "full_cos"])
    return chs


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="Run D6.3 routing evaluations across models & channels")
    p.add_argument("--models", nargs="+", default=["all"])
    p.add_argument("--build-pools-only", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    meta = torch.load(D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    priors_path = D63_CACHE_DIR / "exact_priors.pt"
    if args.overwrite or not priors_path.is_file():
        priors = compute_exact_priors(meta)
        torch.save(priors, priors_path)
        print(f"[D6.3 Routing] Saved exact_priors.pt ({time.monotonic()-t0:.1f}s)", flush=True)

    bal_pools = get_or_build_balanced_pools(meta, seed=args.seed, overwrite=args.overwrite)
    print(
        f"[D6.3 Routing] Balanced pools ready: "
        + ", ".join(f"{k}={len(v['q_idx'])}" for k, v in bal_pools.items())
        + f" ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    if args.build_pools_only:
        return

    target_models = MODEL_ORDER if "all" in args.models else args.models
    for mk in target_models:
        chs = channels_for_model(mk)
        pending = [c for c in chs if args.overwrite or not (D63_CACHE_DIR / f"routing_{mk}_{c}.pt").is_file()]
        if not pending:
            print(f"[D6.3 Routing] {mk}: all {len(chs)} channels already cached.", flush=True)
            continue

        mcache = None if mk == "raw_125hz" else torch.load(D63_CACHE_DIR / f"model_{mk}.pt", map_location="cpu", weights_only=False)
        for ch_name in pending:
            tc = time.monotonic()
            res = run_channel_routing(mk, ch_name, meta, mcache, bal_pools, device=device)
            out_p = D63_CACHE_DIR / f"routing_{mk}_{ch_name}.pt"
            torch.save(res, out_p)
            w_all = res["nat_all"]["w_cat"]
            st_arr = meta["ch"]["macro_stage"]
            g_ss = float(w_all[st_arr == 1, 1].mean()) * 100.0
            r_ds = float(w_all[st_arr == 3, 2].mean()) * 100.0
            same_st = float(res["nat_all"]["same_stage_w"].mean()) * 100.0
            print(
                f"  [{mk:14s} | {ch_name:9s}] grasp w(SS_DG)={g_ss:5.1f}% | release w(DS_SG)={r_ds:5.1f}% | same_stage_w={same_st:5.1f}% ({time.monotonic()-tc:.1f}s)",
                flush=True,
            )
        del mcache
        torch.cuda.empty_cache()

    print(f"[D6.3 Routing DONE] Elapsed {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
