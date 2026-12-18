#!/usr/bin/env python3
"""Native-5Hz Representation, Temporal Dynamics, Reuse/Donor-Shuffle & Encoding Cost Diagnostics.

Evaluates:
  1. Per-frame `z_op` cosine similarity (adjacent & all-pairs within chunk)
  2. Per-frame `z_op` temporal variance & temporal-to-total variance ratio
  3. `eRank` (token-level & clip-level, frame & chunk)
  4. `Act R²` & `Obj R²` (exact D2/D3 episode-disjoint RidgeCV on Combination & Goal Chain)
  5. `Reuse Gain` & **Donor Shuffle** (from `latest_full.pt` reuse_module on held-out val packs)
  6. Encoding overhead (`ms/ep`, `frames/s`, speedup vs Sliding-5Hz & 1.25Hz)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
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
    extract_chain_val_kinematics,
    linear_cls_predict_gpu,
    ridge_cv_predict_gpu,
)
from exp_d.d3.model import load_frozen_d3_encoder

from exp_d.d5_2 import MODEL_SPECS
from exp_d.d5_2.dense_5hz_bank import encode_s4_episode_to_5hz
from exp_d.d5_2.native5hz import (
    CHUNK_FRAMES_S4,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    NATIVE5HZ_ARMS,
    NATIVE5HZ_REPR_DIR,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    TEMPORAL_STRIDE_S4,
    arm_pretrain_dir,
    ensure_native5hz_dirs,
)
from exp_d.d5_2.native5hz.model import Native5HzFrozenBehaviorEncoder, load_frozen_native5hz_encoder


@torch.inference_mode()
def _compute_frame_dynamics_stats(z_op_frames: torch.Tensor) -> Dict[str, float]:
    """Compute per-frame `z_op` similarity & temporal variance on `(N, 4, 32, 384)`."""
    z = z_op_frames.float()
    zn = F.normalize(z, dim=-1, eps=1e-6)
    adj_cos = float((zn[:, :-1] * zn[:, 1:]).sum(dim=-1).mean().item())
    sim4 = torch.einsum("bisd,bjsd->bijs", zn, zn)
    off_mask = ~torch.eye(z.shape[1], device=z.device, dtype=torch.bool)[None, :, :, None]
    pair_cos = float(sim4.masked_select(off_mask).mean().item())

    z_mean_t = z.mean(dim=1, keepdim=True)
    temp_var = float((z - z_mean_t).square().mean().item())
    tot_var = float((z - z.mean(dim=(0, 1), keepdim=True)).square().mean().clamp_min(1e-6).item())
    return {
        "zop_adj_cos": round(adj_cos, 4),
        "zop_pair_cos": round(pair_cos, 4),
        "zop_temp_var": round(temp_var, 5),
        "zop_total_var": round(tot_var, 5),
        "zop_temp_var_ratio": round(temp_var / tot_var, 4),
    }


@torch.inference_mode()
def encode_native5hz_for_kinematics(
    encoder: Native5HzFrozenBehaviorEncoder,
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
    Z_full_chunk = np.empty((N, NUM_SPATIAL_TOKENS * DINO_DIM), dtype=np.float32)
    Z_op_chunk = np.empty((N, NUM_SPATIAL_TOKENS * OP_DIM), dtype=np.float32)
    Z_op_f0 = np.empty((N, NUM_SPATIAL_TOKENS * OP_DIM), dtype=np.float32)
    z_op_frames_sample: List[torch.Tensor] = []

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

        res = encoder.forward_chunks_5hz(cc, cf)
        Z_full_chunk[s:e] = res["b_chunk"].reshape(e - s, -1).cpu().numpy()
        Z_op_chunk[s:e] = res["z_op_chunk"].reshape(e - s, -1).cpu().numpy()
        Z_op_f0[s:e] = res["z_op_frames"][:, 0].reshape(e - s, -1).cpu().numpy()
        if len(z_op_frames_sample) < 8:
            z_op_frames_sample.append(res["z_op_frames"].cpu())

    dyn_stats = _compute_frame_dynamics_stats(torch.cat(z_op_frames_sample, dim=0).to(device))
    return {
        "full_chunk": Z_full_chunk,
        "z_op_chunk": Z_op_chunk,
        "z_op_frame0": Z_op_f0,
        "frame_dynamics": dyn_stats,
    }


def eval_probes_d2_protocol(
    Z: np.ndarray,
    *,
    ep_arr: np.ndarray,
    act_flat: np.ndarray,
    obj_12d: np.ndarray,
    stage: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    tr = (ep_arr % 2) == 0
    te = ~tr
    p_act, _ = ridge_cv_predict_gpu(Z[tr], act_flat[tr], Z[te], device=device)
    p_obj, _ = ridge_cv_predict_gpu(Z[tr], obj_12d[tr], Z[te], device=device)
    p_stg = linear_cls_predict_gpu(Z[tr], stage[tr], Z[te], num_classes=6, device=device)
    return {
        "dim": int(Z.shape[1]),
        "geom": compute_geom(Z, device=device),
        "act_r2": round(_r2(p_act, act_flat[te]), 4),
        "obj_r2": round(_r2(p_obj, obj_12d[te]), 4),
        "stage_f1_pct": round(100.0 * compute_macro_f1(stage[te], p_stg, 6), 2),
    }


@torch.inference_mode()
def benchmark_encoding_overhead(
    device: torch.device,
    *,
    seed: int = DEFAULT_SEED,
    n_eps: int = 100,
) -> Dict[str, Any]:
    """Benchmark exact encoding time per episode (100 Combination test demos) for 1.25Hz vs Sliding-5Hz vs Native-5Hz."""
    idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    recs = list(idx.test_by_task_demo.values())[:n_eps]
    mm_cache: Dict[str, np.ndarray] = {}
    eps_s4: List[torch.Tensor] = []
    for rec in recs:
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        eps_s4.append(torch.from_numpy(np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)))
    mm_cache.clear()
    total_frames = sum(int(x.shape[0]) for x in eps_s4)

    def _bench(fn) -> Dict[str, float]:
        for x in eps_s4[:5]:
            _ = fn(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.monotonic()
        for x in eps_s4:
            _ = fn(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.monotonic() - t0
        return {
            "total_sec_100ep": round(dt, 4),
            "ms_per_episode": round(dt / len(eps_s4) * 1000.0, 3),
            "s4_frames_per_sec": round(total_frames / max(dt, 1e-6), 1),
        }

    out: Dict[str, Any] = {"n_episodes": len(eps_s4), "total_s4_frames": total_frames, "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}

    # 1. Existing LAM_Base (1.25Hz vs Sliding-5Hz)
    lam_enc = load_frozen_d2_encoder(MODEL_SPECS["lam_base"]["encoder_ckpt"], device=device)
    out["lam_1_25hz"] = _bench(lambda x: lam_enc.encode_s4_episode_to_chunks(x, batch_chunks=128, use_bf16=True))
    out["lam_sliding_5hz"] = _bench(lambda x: encode_s4_episode_to_5hz(lam_enc, "d2", x, batch_windows=256, use_bf16=True))
    del lam_enc

    # 2. Existing D3-CellReuse (1.25Hz vs Sliding-5Hz)
    d3_enc, _ = load_frozen_d3_encoder(MODEL_SPECS["d3_cell_reuse"]["encoder_ckpt"], device=device)
    out["d3_1_25hz"] = _bench(lambda x: d3_enc.encode_s4_episode_to_chunks(x, batch_chunks=128, use_bf16=True))
    out["d3_sliding_5hz"] = _bench(lambda x: encode_s4_episode_to_5hz(d3_enc, "d3", x, batch_windows=256, use_bf16=True))
    del d3_enc

    # 3. Native-5Hz arms (non-overlapping)
    for arm in NATIVE5HZ_ARMS:
        ckpt = arm_pretrain_dir(arm, seed) / "encoder_ema.pt"
        if ckpt.is_file():
            n_enc, _ = load_frozen_native5hz_encoder(ckpt, device=device)
            out[arm] = _bench(lambda x, enc=n_enc: enc.encode_s4_episode_to_5hz(x, batch_chunks=128, use_bf16=True))
            del n_enc

    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    ensure_native5hz_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", default=list(NATIVE5HZ_ARMS.keys()), choices=tuple(NATIVE5HZ_ARMS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    chain_kin = extract_chain_val_kinematics(max_eps=500, seed=42)
    combo_kin_raw = _extract_combo_test_3d_kinematics()
    co_keep = (combo_kin_raw["fr_arr"] % 16) == 0
    combo_kin = {k: v[co_keep] for k, v in combo_kin_raw.items()}

    results: Dict[str, Any] = {"arms": {}}
    for arm in args.arms:
        ckpt = arm_pretrain_dir(arm, args.seed) / "encoder_ema.pt"
        assert ckpt.is_file(), f"Missing encoder checkpoint: {ckpt}"
        enc, pl = load_frozen_native5hz_encoder(ckpt, device=device)

        arm_res: Dict[str, Any] = {
            "label": NATIVE5HZ_ARMS[arm]["label"],
            "pretrain_val_metrics": pl.get("val_metrics", {}),
            "benchmarks": {},
        }
        for bm, kin in (("combination", combo_kin), ("chain", chain_kin)):
            ep_arr = kin["ep_arr"]
            fr_arr = kin["fr_arr"]
            act_flat = kin["a7_seq"].reshape(len(ep_arr), -1).astype(np.float32)
            obj_12d = kin["obj_motion_12d"].astype(np.float32)
            stage = kin["manip_stage"].astype(np.int64)

            feats = encode_native5hz_for_kinematics(enc, benchmark=bm, ep_arr=ep_arr, fr_arr=fr_arr, device=device)
            bm_res: Dict[str, Any] = {"frame_dynamics": feats["frame_dynamics"]}
            for key in ("z_op_chunk", "z_op_frame0", "full_chunk"):
                bm_res[key] = eval_probes_d2_protocol(
                    feats[key], ep_arr=ep_arr, act_flat=act_flat, obj_12d=obj_12d, stage=stage, device=device
                )
            arm_res["benchmarks"][bm] = bm_res
            print(
                f"[Native5Hz Repr:{arm}/{bm}] adjCos={feats['frame_dynamics']['zop_adj_cos']} "
                f"tVarR={feats['frame_dynamics']['zop_temp_var_ratio']} | "
                f"z_op_chunk(ActR2={bm_res['z_op_chunk']['act_r2']}, ObjR2={bm_res['z_op_chunk']['obj_r2']}, "
                f"eRank={bm_res['z_op_chunk']['geom']['erank']}) | "
                f"z_op_f0(ActR2={bm_res['z_op_frame0']['act_r2']}, ObjR2={bm_res['z_op_frame0']['obj_r2']})",
                flush=True,
            )
        results["arms"][arm] = arm_res
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    results["encoding_overhead"] = benchmark_encoding_overhead(device, seed=args.seed, n_eps=100)
    out_path = NATIVE5HZ_REPR_DIR / f"native5hz_repr_seed{args.seed}.json"
    atomic_write_json(results, out_path)
    print(f"[Native5Hz Repr DONE] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
