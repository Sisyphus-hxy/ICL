#!/usr/bin/env python3
"""D4.2 Unified Representation, Cross-Scene/Cross-Object/Cross-Task Retrieval & Kinematic Probes.

100% apples-to-apples with `exp_d/d2/eval_repr.py` and `exp_d/d4_1/eval_repr.py`.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from e34.eval_repr_multidata import _extract_combo_test_3d_kinematics
from exp_d.d2.eval_cl import load_frozen_d2_encoder
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d4.eval_repr import encode_d4_clips, eval_feature_set

from exp_d.d4_2 import (
    D42_REPR_DIR,
    DEFAULT_SEED,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)

ALL_REPR_ARMS = ("d2_continue", "d41_full", "d42_l", "d42_l_v2", "d42_l_v3", "d42_ln", "d42_ln_s0", "d42_ln_lite")


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D4.2 Representation & Probe Evaluation")
    p.add_argument("--arms", nargs="+", default=["d42_l"], choices=ALL_REPR_ARMS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    chain_kin = extract_chain_val_kinematics(max_eps=500, seed=42)
    combo_kin_raw = _extract_combo_test_3d_kinematics()
    combo_kin = {k: v[(combo_kin_raw["fr_arr"] % 16) == 0] for k, v in combo_kin_raw.items()}

    out_summary = D42_REPR_DIR / f"repr_summary_seed{args.seed}.json"

    for arm in args.arms:
        t0 = time.monotonic()
        ckpt = variant_pretrain_dir(arm, args.seed) / "encoder_ema.pt"
        assert ckpt.is_file(), f"Missing encoder checkpoint: {ckpt}"
        enc = load_frozen_d2_encoder(ckpt, device=device)
        lbl = "D4.1-Full" if arm == "d41_full" else VARIANT_SPECS[arm]["label"]
        arm_res: Dict[str, Any] = {"label": lbl, "benchmarks": {}}

        for bm, kin in (("chain", chain_kin), ("combination", combo_kin)):
            ep_arr = kin["ep_arr"]
            fr_arr = kin["fr_arr"]
            act_flat = kin["a7_seq"].reshape(len(ep_arr), -1).astype(np.float32)
            obj_12d = kin["obj_motion_12d"].astype(np.float32)
            stage = kin["manip_stage"].astype(np.int64)
            grip_bin = kin["grip_bin"].astype(np.int64)

            feats = encode_d4_clips(enc, benchmark=bm, ep_arr=ep_arr, fr_arr=fr_arr, device=device)
            bm_res: Dict[str, Any] = {}
            for key in ("z_op", "full"):
                bm_res[key] = eval_feature_set(
                    feats[key],
                    ep_arr=ep_arr,
                    act_flat=act_flat,
                    obj_12d=obj_12d,
                    stage=stage,
                    grip_bin=grip_bin,
                    benchmark=bm,
                    device=device,
                    layout_arr=kin.get("layout_arr"),
                    obj_cat_arr=kin.get("obj_cat_arr"),
                    tid_arr=kin.get("tid_arr"),
                )
            arm_res["benchmarks"][bm] = bm_res
            zop = bm_res["z_op"]
            full = bm_res["full"]
            if bm == "chain":
                print(
                    f"[D4.2Repr:{arm}/chain] z_op: xSc={zop['xsc_retrieval']['mAP_pct']:.2f}%/{zop['xsc_retrieval']['R1_pct']:.2f}% "
                    f"xObj={zop['xobj_retrieval']['mAP_pct']:.2f}%/{zop['xobj_retrieval']['R1_pct']:.2f}% "
                    f"Act={zop['act_r2']:.4f} Obj={zop['obj_r2']:.4f} Stg={zop['stage_f1_pct']:.2f}% | "
                    f"full: Act={full['act_r2']:.4f} Obj={full['obj_r2']:.4f} Stg={full['stage_f1_pct']:.2f}%",
                    flush=True,
                )
            else:
                print(
                    f"[D4.2Repr:{arm}/combo] z_op: xTask={zop['xtask_retrieval']['mAP_pct']:.2f}%/{zop['xtask_retrieval']['R1_pct']:.2f}% "
                    f"Act={zop['act_r2']:.4f} Obj={zop['obj_r2']:.4f} Stg={zop['stage_f1_pct']:.2f}% | "
                    f"full: Act={full['act_r2']:.4f} Obj={full['obj_r2']:.4f} Stg={full['stage_f1_pct']:.2f}%",
                    flush=True,
                )

        arm_res["elapsed_sec"] = round(time.monotonic() - t0, 1)
        atomic_write_json(arm_res, D42_REPR_DIR / f"repr_{arm}_seed{args.seed}.json")
        lock_path = D42_REPR_DIR / f".repr_summary_seed{args.seed}.lock"
        with open(lock_path, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            cur = json.loads(out_summary.read_text()) if out_summary.is_file() else {}
            cur[arm] = arm_res
            atomic_write_json(cur, out_summary)
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    print(f"[D4.2Repr] Saved {out_summary}", flush=True)


if __name__ == "__main__":
    main()
