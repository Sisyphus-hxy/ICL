#!/usr/bin/env python3
"""D3 Unified Representation, Cross-Position Retrieval & Factorization Diagnostics.

100% apples-to-apples with `exp_d/d2/eval_repr.py` (episode-disjoint `(ep % 2) == 0` probe split,
112D flattened action chunk, 12D 3D object motion, 6-class manipulation stage Macro-F1,
Cross-Scene / Cross-Object / Cross-Task mAP & R@1), plus D3 diagnostics:
  - Active Cell Precision / Recall (saliency Top-8 vs raw DINOv2 patch motion Top-8)
  - `z_proto` FSQ Code Usage / Perplexity / Top-1 Collapse
  - `z_geom` Geometry Information Retention (`Act R^2`, `Obj R^2` vs `z_proto`)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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
from exp_d.d2.eval_repr import (
    _r2,
    compute_geom,
    compute_retrieval_map_r1,
    extract_chain_val_kinematics,
    linear_cls_predict_gpu,
    ridge_cv_predict_gpu,
)

from exp_d.d3 import (
    CHUNK_FRAMES_S4,
    D3_REPR_DIR,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    FSQ_LEVELS,
    TEMPORAL_STRIDE_S4,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d3.fsq import FiniteScalarQuantizer
from exp_d.d3.model import D3FrozenBehaviorEncoder, load_frozen_d3_encoder


@torch.inference_mode()
def encode_d3_clips_for_kinematics(
    encoder: D3FrozenBehaviorEncoder,
    *,
    benchmark: str,
    ep_arr: np.ndarray,
    fr_arr: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, Any]:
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
    Z_proto = np.empty((N, 32 * (DINO_DIM // 4)), dtype=np.float32) if encoder.struct_code else None
    Z_geom = np.empty((N, 32 * (DINO_DIM // 4)), dtype=np.float32) if encoder.struct_code else None
    Z_active_pool = np.empty((N, DINO_DIM // 2), dtype=np.float32)

    all_codes: List[torch.Tensor] = []
    prec_list: List[float] = []
    rec_list: List[float] = []
    bg_suppress_ratios: List[float] = []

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
        ln_b = lens_map[eb]
        off_b = offs_map[eb]
        kc = torch.minimum(k0[:, None] + step_c, (ln_b - 1)[:, None])
        kf = torch.minimum(k0[:, None] + CHUNK_FRAMES_S4 + step_c, (ln_b - 1)[:, None])
        cc = s4_feats[off_b[:, None] + kc].float()
        cf = s4_feats[off_b[:, None] + kf].float()

        res = encoder.forward_chunks(cc, cf)
        b_full = res["b_full"]
        z_op = res["z_op"]
        Z_full[s:e] = b_full.reshape(e - s, -1).cpu().numpy()
        Z_op[s:e] = z_op.reshape(e - s, -1).cpu().numpy()

        if encoder.struct_code and res["z_proto"] is not None and res["z_geom"] is not None:
            Z_proto[s:e] = res["z_proto"].reshape(e - s, -1).cpu().numpy()
            Z_geom[s:e] = res["z_geom"].reshape(e - s, -1).cpu().numpy()
            if res["code_idx"] is not None:
                all_codes.append(res["code_idx"].cpu())

        if res["top_idx"] is not None and res["gate"] is not None:
            top_idx = res["top_idx"]
            z_act = z_op.gather(1, top_idx[..., None].expand(-1, -1, z_op.shape[-1])).mean(dim=1)
            Z_active_pool[s:e] = z_act.cpu().numpy()

            raw_motion = (cf - cc).norm(dim=-1).mean(dim=1).reshape(e - s, 32)
            _, gt_top8 = torch.topk(raw_motion, k=8, dim=-1)
            for bi in range(e - s):
                inter = len(set(top_idx[bi].tolist()) & set(gt_top8[bi].tolist()))
                prec_list.append(inter / 8.0)
                rec_list.append(inter / 8.0)

            is_top = torch.zeros((e - s, 32), device=device, dtype=torch.bool).scatter_(1, top_idx, True)
            n_top = z_op.norm(dim=-1)[is_top].mean().item()
            n_bg = z_op.norm(dim=-1)[~is_top].mean().item()
            bg_suppress_ratios.append(n_bg / max(n_top, 1e-6))
        else:
            Z_active_pool[s:e] = z_op.mean(dim=1).cpu().numpy()

    out: Dict[str, Any] = {
        "full": Z_full,
        "z_op": Z_op,
        "z_active_pool": Z_active_pool,
    }
    if Z_proto is not None:
        out["z_proto"] = Z_proto
        out["z_geom"] = Z_geom
    if all_codes:
        fsq = FiniteScalarQuantizer(levels=FSQ_LEVELS)
        out["fsq_stats"] = fsq.compute_code_stats(torch.cat(all_codes, dim=0))
    if prec_list:
        out["saliency_diag"] = {
            "active_cell_precision_at_8": round(float(np.mean(prec_list)), 4),
            "active_cell_recall_at_8": round(float(np.mean(rec_list)), 4),
            "bg_to_active_zop_norm_ratio": round(float(np.mean(bg_suppress_ratios)), 4),
        }
    return out


def eval_probes_and_retrieval_d2_protocol(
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
    run_retrieval: bool = True,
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
    if run_retrieval:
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
    p = argparse.ArgumentParser(description="D3 Representation & Factorization Diagnostics")
    p.add_argument(
        "--arms",
        nargs="+",
        default=list(VARIANT_SPECS.keys()),
        choices=tuple(VARIANT_SPECS.keys()),
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    chain_kin = extract_chain_val_kinematics(max_eps=500, seed=42)
    combo_kin_raw = _extract_combo_test_3d_kinematics()
    co_keep = (combo_kin_raw["fr_arr"] % 16) == 0
    combo_kin = {k: v[co_keep] for k, v in combo_kin_raw.items()}

    out_summary = D3_REPR_DIR / f"repr_summary_seed{args.seed}.json"
    all_results: Dict[str, Any] = {}
    if out_summary.is_file():
        import json
        all_results = json.loads(out_summary.read_text())

    for arm in args.arms:
        t0 = time.monotonic()
        ckpt = variant_pretrain_dir(arm, args.seed) / "encoder_ema.pt"
        assert ckpt.is_file(), f"Missing encoder checkpoint: {ckpt}"
        enc, _ = load_frozen_d3_encoder(ckpt, device=device)
        arm_res: Dict[str, Any] = {"label": VARIANT_SPECS[arm]["label"], "benchmarks": {}}

        for bm, kin in (("chain", chain_kin), ("combination", combo_kin)):
            ep_arr = kin["ep_arr"]
            fr_arr = kin["fr_arr"]
            act_flat = kin["a7_seq"].reshape(len(ep_arr), -1).astype(np.float32)
            obj_12d = kin["obj_motion_12d"].astype(np.float32)
            stage = kin["manip_stage"].astype(np.int64)
            grip_bin = kin["grip_bin"].astype(np.int64)

            feats = encode_d3_clips_for_kinematics(
                enc, benchmark=bm, ep_arr=ep_arr, fr_arr=fr_arr, device=device
            )
            bm_res: Dict[str, Any] = {}
            for key in ("z_op", "full", "z_active_pool"):
                bm_res[key] = eval_probes_and_retrieval_d2_protocol(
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
                    run_retrieval=True,
                )
            if "z_proto" in feats and "z_geom" in feats:
                bm_res["z_proto"] = eval_probes_and_retrieval_d2_protocol(
                    feats["z_proto"],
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
                    run_retrieval=True,
                )
                bm_res["z_geom"] = eval_probes_and_retrieval_d2_protocol(
                    feats["z_geom"],
                    ep_arr=ep_arr,
                    act_flat=act_flat,
                    obj_12d=obj_12d,
                    stage=stage,
                    grip_bin=grip_bin,
                    benchmark=bm,
                    device=device,
                    run_retrieval=False,
                )
            if "fsq_stats" in feats:
                bm_res["fsq_stats"] = feats["fsq_stats"]
            if "saliency_diag" in feats:
                bm_res["saliency_diag"] = feats["saliency_diag"]
            arm_res["benchmarks"][bm] = bm_res

        ch = arm_res["benchmarks"]["chain"]["z_op"]
        co = arm_res["benchmarks"]["combination"]["z_op"]
        print(
            f"[D3Repr:{arm}] Chain(z_op): xSc={ch['xsc_retrieval']['mAP_pct']:.2f}%/{ch['xsc_retrieval']['R1_pct']:.2f}% "
            f"xObj={ch['xobj_retrieval']['mAP_pct']:.2f}%/{ch['xobj_retrieval']['R1_pct']:.2f}% "
            f"Act={ch['act_r2']:.4f} Obj={ch['obj_r2']:.4f} Stg={ch['stage_f1_pct']:.2f}% | "
            f"Combo(z_op): xTask={co['xtask_retrieval']['mAP_pct']:.2f}%/{co['xtask_retrieval']['R1_pct']:.2f}% "
            f"Act={co['act_r2']:.4f} Obj={co['obj_r2']:.4f} Stg={co['stage_f1_pct']:.2f}% ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )
        all_results[arm] = arm_res
        atomic_write_json(arm_res, D3_REPR_DIR / f"{arm}_seed{args.seed}_repr.json")
        atomic_write_json(all_results, out_summary)


if __name__ == "__main__":
    main()
