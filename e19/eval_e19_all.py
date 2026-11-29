"""E19 Unified Evaluation Suite:
  1. E15 Full 6-Axis Evaluation (Fidelity, Editability, Composability, Predictability, Robustness, Zero-Leakage Visual ICL)
  2. E17 Pillar 1 Relation Authenticity & Counterfactual Intervention Audit
  3. E17 Pillar 2 Emergent Factors & Subgoal Boundary Detection AUC
  4. Per-Task Paired Arrays & Multi-Seed Paired Bootstrap 95% CIs + Wilcoxon Tests
  5. Multi-Level Cross-Domain Generalization (4 Unseen LIBERO Suites + RLBench-18)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from e5.train import atomic_write_json
from e12.eval_suite import ValClipCache
from e13.exp3_factor_composition import _select_swap_pairs
from e15.eval_e15 import evaluate_single_model as eval_e15_model
from e16.analyze_discovered_relations import _gather_beyond_e12_targets
from e17.exp1_relation_authenticity import audit_single_model_authenticity
from e17.exp2_emergent_factors import analyze_emergent_factors
from e17.stats_paired import collect_per_task_arrays, paired_bootstrap_stats
from e18 import GEN_CACHE_DIR
from e18.eval_generalization import evaluate_model_on_libero_unseen, evaluate_model_on_rlbench

from . import OUTPUT_ROOT


def run_eval_manifest(
    manifest_path: Path,
    *,
    do_e15: bool = True,
    do_auth: bool = False,
    do_emergent: bool = False,
    do_paired: bool = False,
    do_gen: bool = False,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest: Dict[str, Dict[str, Any]] = json.loads(manifest_path.read_text())
    keys = list(manifest.keys())
    my_keys = [k for i, k in enumerate(keys) if (i % num_shards) == shard_idx]

    eval_root = OUTPUT_ROOT / "eval"
    eval_root.mkdir(parents=True, exist_ok=True)
    cache = ValClipCache(seed=42)

    beyond = None
    swap_pairs = None
    if do_emergent:
        beyond = _gather_beyond_e12_targets(cache)
        non_tail = np.flatnonzero(~beyond["is_tail"])
        swap_pairs = _select_swap_pairs(
            beyond["val_a10"][non_tail],
            beyond["val_a7"][non_tail],
            cache.val_task_ids[non_tail],
            num_pairs=256,
            seed=42,
        )

    for key in my_keys:
        info = manifest[key]
        dec_ckpt = Path(info["dec_ckpt"]) if info.get("dec_ckpt") else None
        enc_ckpt = Path(info["enc_ckpt"]) if info.get("enc_ckpt") else None
        op_dim = int(info.get("op_dim", 384))
        eval_op_dim = min(op_dim, 384)

        if do_e15 and dec_ckpt is not None and dec_ckpt.is_file():
            out_dir = eval_root / key
            out_json = out_dir / "eval_e15.json"
            if not out_json.is_file():
                out_dir.mkdir(parents=True, exist_ok=True)
                print(f"[E19 Eval-6Axis] Running {key}...", flush=True)
                eval_e15_model(model_key=key, ckpt_path=dec_ckpt, out_dir=out_dir, device=device, op_dim=eval_op_dim)

        if do_auth and enc_ckpt is not None and enc_ckpt.is_file() and info.get("has_reuse", False):
            auth_dir = OUTPUT_ROOT / "authenticity"
            auth_dir.mkdir(parents=True, exist_ok=True)
            out_a = auth_dir / f"{key}.json"
            if not out_a.is_file():
                print(f"[E19 Authenticity] Auditing {key}...", flush=True)
                res_a = audit_single_model_authenticity(
                    name=key,
                    ckpt_path=enc_ckpt,
                    regime_tag=info.get("regime_tag", "PureVideo (E19)"),
                    cache=cache,
                    device=device,
                    decoder_ckpt=dec_ckpt if (dec_ckpt and dec_ckpt.is_file()) else None,
                    op_dim=op_dim,
                )
                atomic_write_json(res_a, out_a)

        if do_emergent and dec_ckpt is not None and dec_ckpt.is_file():
            em_dir = OUTPUT_ROOT / "emergent"
            em_dir.mkdir(parents=True, exist_ok=True)
            out_e = em_dir / f"{key}.json"
            if not out_e.is_file():
                print(f"[E19 Emergent] Analyzing {key}...", flush=True)
                assert beyond is not None and swap_pairs is not None
                res_e = analyze_emergent_factors(
                    name=key,
                    ckpt_path=dec_ckpt,
                    cache=cache,
                    beyond=beyond,
                    swap_pairs=swap_pairs,
                    device=device,
                    op_dim=eval_op_dim,
                )
                atomic_write_json(res_e, out_e)

        if do_paired and dec_ckpt is not None and dec_ckpt.is_file():
            ps_dir = OUTPUT_ROOT / "paired_stats" / "per_model"
            ps_dir.mkdir(parents=True, exist_ok=True)
            out_p = ps_dir / f"{key}.json"
            if not out_p.is_file():
                print(f"[E19 PairedArrays] Collecting {key}...", flush=True)
                arrs = collect_per_task_arrays(key, dec_ckpt, cache, device, op_dim=eval_op_dim)
                atomic_write_json(arrs, out_p)

        if do_gen and (enc_ckpt is not None or dec_ckpt is not None):
            gen_dir = OUTPUT_ROOT / "generalization_eval"
            gen_dir.mkdir(parents=True, exist_ok=True)
            out_g = gen_dir / f"{key}.json"
            if not out_g.is_file():
                print(f"[E19 Gen] Evaluating {key} on Unseen LIBERO & RLBench-18...", flush=True)
                ep = enc_ckpt if (enc_ckpt is not None and enc_ckpt.is_file()) else dec_ckpt
                assert ep is not None
                r_lib = evaluate_model_on_libero_unseen(key, dec_ckpt, ep, GEN_CACHE_DIR / "libero_unseen", device)
                r_rlb = evaluate_model_on_rlbench(key, ep, GEN_CACHE_DIR / "rlbench_18", device)
                atomic_write_json({"libero_unseen": r_lib, "rlbench_18": r_rlb}, out_g)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--e15", action="store_true")
    p.add_argument("--auth", action="store_true")
    p.add_argument("--emergent", action="store_true")
    p.add_argument("--paired", action="store_true")
    p.add_argument("--gen", action="store_true")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    args = p.parse_args()

    run_eval_manifest(
        args.manifest,
        do_e15=args.e15,
        do_auth=args.auth,
        do_emergent=args.emergent,
        do_paired=args.paired,
        do_gen=args.gen,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
    )


if __name__ == "__main__":
    main()
