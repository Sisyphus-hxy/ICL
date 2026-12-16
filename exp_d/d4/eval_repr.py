#!/usr/bin/env python3
"""D4 Unified Representation, Cross-Scene/Cross-Object/Cross-Task Retrieval & Kinematic Probes.

100% apples-to-apples with `exp_d/d2/eval_repr.py` (identical episode-disjoint `(ep % 2) == 0` split,
112D flattened action chunk, 12D 3D object motion, 6-class manipulation stage Macro-F1,
Cross-Scene / Cross-Object / Cross-Task mAP & R@1).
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
from e29.eval_representation import compute_macro_f1
from e34.eval_repr_multidata import _extract_combo_test_3d_kinematics

from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2.eval_cl import load_frozen_d2_encoder
from exp_d.d2.eval_repr import (
    _r2,
    compute_geom,
    compute_retrieval_map_r1,
    extract_chain_val_kinematics,
    linear_cls_predict_gpu,
    ridge_cv_predict_gpu,
)

from exp_d.d4 import (
    CHUNK_FRAMES_S4,
    D4_REPR_DIR,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    TEMPORAL_STRIDE_S4,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)


@torch.inference_mode()
def encode_d4_clips(
    encoder: torch.nn.Module,
    *,
    benchmark: str,
    ep_arr: np.ndarray,
    fr_arr: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, np.ndarray]:
    bm_meta = load_benchmark_metadata_and_actions(benchmark)
    ep_base = int(bm_meta["ep_id_base"])
    idx = P4x4ShardIndex(
        p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
        s4_cache_dir=DINOV2_S4_CACHE_DIR,
        benchmark=benchmark,
    )
    need_gids = sorted({ep_base + int(e) for e in np.unique(ep_arr).tolist()})
    s4_feats, loc_gid = idx.load_episodes_to_gpu(need_gids, device=device)

    N = len(ep_arr)
    Z_full = np.empty((N, 32 * DINO_DIM), dtype=np.float32)
    Z_op = np.empty((N, 32 * (DINO_DIM // 2)), dtype=np.float32)

    ep_t = torch.from_numpy(ep_arr.astype(np.int64)).to(device)
    fr_t = torch.from_numpy(fr_arr.astype(np.int64)).to(device)
    offs_map = torch.empty((max(int(ep_arr.max()) + 1, 1),), dtype=torch.long, device=device)
    lens_map = torch.empty_like(offs_map)
    for e in np.unique(ep_arr).tolist():
        o, ln = loc_gid[ep_base + int(e)]
        offs_map[int(e)] = o
        lens_map[int(e)] = ln

    step_c = torch.arange(CHUNK_FRAMES_S4, device=device, dtype=torch.long)[None, :]
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        eb = ep_t[s:e]
        k0 = fr_t[s:e] // TEMPORAL_STRIDE_S4
        kc = torch.minimum(k0[:, None] + step_c, (lens_map[eb] - 1)[:, None])
        cc = s4_feats[offs_map[eb][:, None] + kc].float()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b_t = encoder(cc).float()
        Z_full[s:e] = b_t.reshape(e - s, -1).cpu().numpy()
        Z_op[s:e] = b_t[:, :, DINO_DIM // 2 :].reshape(e - s, -1).cpu().numpy()
    return {"full": Z_full, "z_op": Z_op}


def eval_feature_set(
    Z: np.ndarray,
    *,
    ep_arr: np.ndarray,
    act_flat: np.ndarray,
    obj_12d: np.ndarray,
    stage: np.ndarray,
    grip_bin: np.ndarray,
    benchmark: str,
    device: torch.device,
    layout_arr: np.ndarray | None = None,
    obj_cat_arr: np.ndarray | None = None,
    tid_arr: np.ndarray | None = None,
) -> Dict[str, Any]:
    tr = (ep_arr % 2) == 0
    te = ~tr

    p_act, _ = ridge_cv_predict_gpu(Z[tr], act_flat[tr], Z[te], device=device)
    p_obj, _ = ridge_cv_predict_gpu(Z[tr], obj_12d[tr], Z[te], device=device)
    p_stg = linear_cls_predict_gpu(Z[tr], stage[tr], Z[te], num_classes=6, device=device)

    res: Dict[str, Any] = {
        "dim": int(Z.shape[1]),
        "geom": compute_geom(Z, device=device),
        "act_r2": round(_r2(p_act, act_flat[te]), 4),
        "obj_r2": round(_r2(p_obj, obj_12d[te]), 4),
        "stage_f1_pct": round(100.0 * compute_macro_f1(stage[te], p_stg, 6), 2),
    }
    if benchmark == "chain":
        assert layout_arr is not None and obj_cat_arr is not None
        res["xsc_retrieval"] = compute_retrieval_map_r1(
            Z, ep_id=ep_arr, group_excl=layout_arr, stage=stage, grip_bin=grip_bin,
            act_flat=act_flat, device=device,
        )
        res["xobj_retrieval"] = compute_retrieval_map_r1(
            Z, ep_id=ep_arr, group_excl=obj_cat_arr, stage=stage, grip_bin=grip_bin,
            act_flat=act_flat, device=device,
        )
    else:
        assert tid_arr is not None
        res["xtask_retrieval"] = compute_retrieval_map_r1(
            Z, ep_id=ep_arr, group_excl=tid_arr, stage=stage, grip_bin=grip_bin,
            act_flat=act_flat, device=device,
        )
    return res


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D4 Representation & Probe Evaluation")
    p.add_argument("--arms", nargs="+", default=list(VARIANT_SPECS.keys()), choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    chain_kin = extract_chain_val_kinematics(max_eps=500, seed=42)
    combo_kin_raw = _extract_combo_test_3d_kinematics()
    co_keep = (combo_kin_raw["fr_arr"] % 16) == 0
    combo_kin = {k: v[co_keep] for k, v in combo_kin_raw.items()}

    out_summary = D4_REPR_DIR / f"repr_summary_seed{args.seed}.json"
    all_results: Dict[str, Any] = json.loads(out_summary.read_text()) if out_summary.is_file() else {}

    for arm in args.arms:
        t0 = time.monotonic()
        ckpt = variant_pretrain_dir(arm, args.seed) / "encoder_ema.pt"
        assert ckpt.is_file(), f"Missing encoder checkpoint: {ckpt}"
        enc = load_frozen_d2_encoder(ckpt, device=device)
        arm_res: Dict[str, Any] = {"label": VARIANT_SPECS[arm]["label"], "benchmarks": {}}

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
            if bm == "chain":
                print(
                    f"[D4Repr:{arm}/chain] z_op: xSc={zop['xsc_retrieval']['mAP_pct']:.2f}%/{zop['xsc_retrieval']['R1_pct']:.2f}% "
                    f"xObj={zop['xobj_retrieval']['mAP_pct']:.2f}%/{zop['xobj_retrieval']['R1_pct']:.2f}% "
                    f"Act={zop['act_r2']:.4f} Obj={zop['obj_r2']:.4f} Stg={zop['stage_f1_pct']:.2f}%",
                    flush=True,
                )
            else:
                print(
                    f"[D4Repr:{arm}/combo] z_op: xTask={zop['xtask_retrieval']['mAP_pct']:.2f}%/{zop['xtask_retrieval']['R1_pct']:.2f}% "
                    f"Act={zop['act_r2']:.4f} Obj={zop['obj_r2']:.4f} Stg={zop['stage_f1_pct']:.2f}%",
                    flush=True,
                )

        arm_res["elapsed_sec"] = round(time.monotonic() - t0, 1)
        atomic_write_json(arm_res, D4_REPR_DIR / f"repr_{arm}_seed{args.seed}.json")
        lock_path = D4_REPR_DIR / f".repr_summary_seed{args.seed}.lock"
        with open(lock_path, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            cur = json.loads(out_summary.read_text()) if out_summary.is_file() else {}
            cur[arm] = arm_res
            atomic_write_json(cur, out_summary)
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    print(f"[D4Repr] Saved {out_summary}", flush=True)


if __name__ == "__main__":
    main()
