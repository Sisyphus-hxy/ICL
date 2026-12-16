#!/usr/bin/env python3
"""D4.2.1 Graph, Same-BG Stage Margin, Donor P@K / NDCG@K & Separate Chain/Combo Rank-Protection Diagnostics."""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from e34.eval_repr_multidata import _extract_combo_test_3d_kinematics
from exp_d.d2.eval_repr import extract_chain_val_kinematics
import exp_d.d4_2.eval_graph_diag as d42_gd

from exp_d.d4_2_1 import (
    D421_DIAG_DIR,
    DEFAULT_SEED,
    RANK_REF_DIAG,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)

ALL_DIAG_ARMS = tuple(VARIANT_SPECS.keys())


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", required=True, choices=ALL_DIAG_ARMS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--max-clips", type=int, default=1024)
    args = p.parse_args()

    # Point D4.2's model loader at D4.2.1 pretrain checkpoints (exact same state_dict structure!)
    d42_gd.variant_pretrain_dir = variant_pretrain_dir

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    chain_kin = extract_chain_val_kinematics(max_eps=500, seed=42)
    combo_kin_raw = _extract_combo_test_3d_kinematics()
    combo_kin = {k: v[(combo_kin_raw["fr_arr"] % 16) == 0] for k, v in combo_kin_raw.items()}

    out_path = D421_DIAG_DIR / f"graph_diag_seed{args.seed}.json"
    ref_d41 = RANK_REF_DIAG["d41_full"]
    ref_v3 = RANK_REF_DIAG["d42_l_v3"]

    for arm in args.arms:
        t0 = time.monotonic()
        res = d42_gd.run_diagnostics_for_arm(
            arm, chain_kin=chain_kin, combo_kin=combo_kin, seed=args.seed, device=device, max_clips=args.max_clips
        )
        res["elapsed_sec"] = round(time.monotonic() - t0, 1)

        ch_g = res["benchmarks"]["chain"]["z_op_geom"]
        co_g = res["benchmarks"]["combination"]["z_op_geom"]
        res["rank_protection"] = {
            "chain_erank": ch_g["erank_tok"],
            "chain_aniso": ch_g["aniso"],
            "chain_erank_vs_d41": round(ch_g["erank_tok"] / ref_d41["chain_erank"], 4),
            "chain_erank_vs_v3": round(ch_g["erank_tok"] / ref_v3["chain_erank"], 4),
            "combo_erank": co_g["erank_tok"],
            "combo_aniso": co_g["aniso"],
            "combo_erank_vs_d41": round(co_g["erank_tok"] / ref_d41["combo_erank"], 4),
            "combo_erank_vs_v3": round(co_g["erank_tok"] / ref_v3["combo_erank"], 4),
        }
        rp = res["rank_protection"]
        print(
            f"[D4.2.1RankCheck:{arm}] Chain eRank={rp['chain_erank']:.2f} ({rp['chain_erank_vs_d41']*100:.1f}% of D4.1, aniso={rp['chain_aniso']:.4f}) | "
            f"Combo eRank={rp['combo_erank']:.2f} ({rp['combo_erank_vs_d41']*100:.1f}% of D4.1, aniso={rp['combo_aniso']:.4f})",
            flush=True,
        )

        atomic_write_json(res, D421_DIAG_DIR / f"graph_diag_{arm}_seed{args.seed}.json")
        lock_path = D421_DIAG_DIR / f".graph_diag_seed{args.seed}.lock"
        with open(lock_path, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            cur = json.loads(out_path.read_text()) if out_path.is_file() else {}
            cur[arm] = res
            atomic_write_json(cur, out_path)
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    print(f"[D4.2.1Diag] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
