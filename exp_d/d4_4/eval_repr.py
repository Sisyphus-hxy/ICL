#!/usr/bin/env python3
"""D4.4 Unified Representation, Cross-Scene/Object/Task Retrieval & Kinematic Probes.

Reports BOTH fixed LIBERO `manip_stage` (`closed_sign=+1`) AND legacy `manip_stage` (`closed_sign=-1`)
plus `z_op` eRank / Anisotropy so comparisons against D2, D3, D4.1-Full, and D4.3-Unified are
100% transparent and apples-to-apples.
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
from exp_d.d2.pretrain import _compute_token_geom
from exp_d.d4.eval_repr import encode_d4_clips, eval_feature_set

from exp_d.d4_4 import (
    BASELINE_REGISTRY,
    D44_REPR_DIR,
    DEFAULT_SEED,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d4_4.stage_audit import fix_libero_kinematics


def _resolve_arm_ckpt_and_label(arm: str, seed: int) -> tuple[Path, str]:
    if arm in VARIANT_SPECS:
        return variant_pretrain_dir(arm, seed) / "encoder_ema.pt", str(VARIANT_SPECS[arm]["label"])
    if arm in BASELINE_REGISTRY:
        return Path(BASELINE_REGISTRY[arm]["encoder_ckpt"]), str(BASELINE_REGISTRY[arm]["label"])
    raise ValueError(f"Unknown arm: {arm!r}")


def main() -> None:
    ensure_dirs()
    all_choices = tuple(list(VARIANT_SPECS.keys()) + list(BASELINE_REGISTRY.keys()))
    p = argparse.ArgumentParser(description="D4.4 Representation & Probe Evaluation (Fixed + Legacy Stage)")
    p.add_argument("--arms", nargs="+", default=["d44_arm_a", "d44_arm_b"], choices=all_choices)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    chain_fix = fix_libero_kinematics(extract_chain_val_kinematics(max_eps=500, seed=42))
    combo_raw_all = _extract_combo_test_3d_kinematics()
    co_keep = (combo_raw_all["fr_arr"] % 16) == 0
    combo_fix = fix_libero_kinematics({k: v[co_keep] for k, v in combo_raw_all.items()})

    out_summary = D44_REPR_DIR / f"repr_summary_seed{args.seed}.json"

    for arm in args.arms:
        t0 = time.monotonic()
        ckpt, label = _resolve_arm_ckpt_and_label(arm, args.seed)
        assert ckpt.is_file(), f"Missing encoder checkpoint: {ckpt}"
        enc = load_frozen_d2_encoder(ckpt, device=device)
        arm_res: Dict[str, Any] = {"label": label, "benchmarks": {}}

        for bm, kin in (("chain", chain_fix), ("combination", combo_fix)):
            ep_arr = kin["ep_arr"]
            fr_arr = kin["fr_arr"]
            act_flat = kin["a7_seq"].reshape(len(ep_arr), -1).astype(np.float32)
            obj_12d = kin["obj_motion_12d"].astype(np.float32)

            feats = encode_d4_clips(enc, benchmark=bm, ep_arr=ep_arr, fr_arr=fr_arr, device=device)
            # Token-level eRank & anisotropy on pooled 32x384 z_op
            z_tok = torch.from_numpy(feats["z_op_tok"][:512]).to(device).float() if "z_op_tok" in feats else None
            bm_res: Dict[str, Any] = {}
            if z_tok is not None:
                bm_res["z_op_geom"] = _compute_token_geom(z_tok)

            for key in ("z_op", "full"):
                bm_res[key] = eval_feature_set(
                    feats[key],
                    ep_arr=ep_arr,
                    act_flat=act_flat,
                    obj_12d=obj_12d,
                    stage=kin["manip_stage"],
                    grip_bin=kin["grip_bin"],
                    benchmark=bm,
                    device=device,
                    layout_arr=kin.get("layout_arr"),
                    obj_cat_arr=kin.get("obj_cat_arr"),
                    tid_arr=kin.get("tid_arr"),
                )
                # Legacy polarity comparison for z_op (exact continuity with D4.3 tables)
                if key == "z_op":
                    bm_res["z_op_legacy_stage"] = eval_feature_set(
                        feats[key],
                        ep_arr=ep_arr,
                        act_flat=act_flat,
                        obj_12d=obj_12d,
                        stage=kin["legacy_manip_stage"],
                        grip_bin=kin["legacy_grip_bin"],
                        benchmark=bm,
                        device=device,
                        layout_arr=kin.get("layout_arr"),
                        obj_cat_arr=kin.get("obj_cat_arr"),
                        tid_arr=kin.get("tid_arr"),
                    )
            arm_res["benchmarks"][bm] = bm_res
            zop = bm_res["z_op"]
            zleg = bm_res["z_op_legacy_stage"]
            if bm == "chain":
                print(
                    f"[D4.4Repr:{arm}/chain] z_op(fixed): xSc={zop['xsc_retrieval']['mAP_pct']:.2f}% "
                    f"xObj={zop['xobj_retrieval']['mAP_pct']:.2f}% Act={zop['act_r2']:.4f} Obj={zop['obj_r2']:.4f} "
                    f"Stg={zop['stage_f1_pct']:.2f}% | (legacy: xSc={zleg['xsc_retrieval']['mAP_pct']:.2f}% Stg={zleg['stage_f1_pct']:.2f}%)",
                    flush=True,
                )
            else:
                print(
                    f"[D4.4Repr:{arm}/combo] z_op(fixed): xTask={zop['xtask_retrieval']['mAP_pct']:.2f}% "
                    f"Act={zop['act_r2']:.4f} Obj={zop['obj_r2']:.4f} Stg={zop['stage_f1_pct']:.2f}% "
                    f"| (legacy: xTask={zleg['xtask_retrieval']['mAP_pct']:.2f}% Stg={zleg['stage_f1_pct']:.2f}%)",
                    flush=True,
                )

        arm_res["elapsed_sec"] = round(time.monotonic() - t0, 1)
        atomic_write_json(arm_res, D44_REPR_DIR / f"repr_{arm}_seed{args.seed}.json")
        lock_path = D44_REPR_DIR / f".repr_summary_seed{args.seed}.lock"
        with open(lock_path, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            cur = json.loads(out_summary.read_text()) if out_summary.is_file() else {}
            cur[arm] = arm_res
            atomic_write_json(cur, out_summary)
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    print(f"[D4.4Repr] Saved {out_summary}", flush=True)


if __name__ == "__main__":
    main()
