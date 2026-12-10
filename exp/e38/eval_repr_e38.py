#!/usr/bin/env python3
"""E38 Representation, Retrieval, Geometry & Dynamic-vs-Dynamic+Context Probe Evaluation.

Evaluates any E38/E37 checkpoint across:
  1. LIBERO Goal Chain (`val_v100`):
       - Raw `z_t = E_theta(V_t)` (1536D) & Dynamic-only `d_t = E_theta(V_t) - 0.5 c_t` (1536D):
           Cross-Scene mAP, Cross-Object mAP, Hard-Negative AUROC, 2x2 AUROC,
           rho(beh|vis), rho(vis|beh), Effective Rank, Anisotropy, Uniformity
       - Probes (Action R^2, 3D Object Motion R^2, Manip Stage Macro-F1):
           evaluated SEPARATELY for `raw`, `dyn_only`, and `dyn_plus_ctx` (`[d_t, c_t]`)!
  2. Zero-Shot `libero_unseen`:
       - Cross-Scene mAP, Cross-Object mAP, HN AUROC, Scene-Controlled Same/Cross-Scene Beh AUROC,
         Effective Rank, Anisotropy, and Action/ObjMotion/Stage Probes (`raw`, `dyn_only`, `dyn_plus_ctx`).
  3. LIBERO Spatial Combination (`Unseen-10` test):
       - Cross-Scene mAP, Cross-Object mAP, Effective Rank, Anisotropy,
         and Action/ObjMotion/Stage Probes (`raw`, `dyn_only`, `dyn_plus_ctx`).
  4. RLBench-18 (`val+test`):
       - Cross-Task mAP, Effective Rank, Anisotropy,
         and Velocity/SceneFlow/Stage Probes (`raw`, `dyn_only`, `dyn_plus_ctx`).
  5. Pooled 3-Dataset Geometry (`Chain + Combo + RLBench`):
       - Pooled Effective Rank, Anisotropy, `xDS-kNN@1` for `raw` and `dyn_only`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e9 import DEFAULT_DENSE_CACHE_DIR
from e12.eval_suite import _ridge_fit_predict
from e18 import GEN_CACHE_DIR
from e25.phase_a_retrieval import load_shared_segment_context
from e29.eval_representation import compute_macro_f1, encode_all_segments, encode_clips_from_arrays, fit_gpu_linear_classifier
from e32 import E32_CACHE_DIR, E32_PAIRS_DIR
from e32.run_diagnostics import (
    compute_geometry_and_controls,
    compute_spectral_and_collapse_stats,
    evaluate_retrieval_and_multiscale,
    extract_repr_array,
)
from e34 import E30_COMBO_CACHE_DIR, E30_RLBENCH_CACHE_DIR
from e34.eval_repr_multidata import (
    _build_rlbench_eval_kinematics,
    _compute_geom_metrics,
    _eval_within_dataset_probes_and_retrieval,
    _extract_combo_test_3d_kinematics,
)
from e37 import OP_DIM, Z_OP_DIM
from e37_metric_calibration.audit_eval import (
    build_libero_unseen_scene_controlled_pairs,
    run_libero_unseen_audit,
)
from e37_metric_calibration.diag_visual_decouple import encode_static_twins

from e38 import (
    E38_REPR_DIR,
    STATIC_ALPHA,
    VARIANT_SPECS,
    encoder_ckpt,
    ensure_dirs,
)
from e38.edge_audit_e38 import load_e38_model


def _r2(pred: np.ndarray, gt: np.ndarray) -> float:
    var = float(((gt - gt.mean(axis=0, keepdims=True)) ** 2).mean())
    return float(1.0 - np.mean((pred - gt) ** 2) / max(var, 1e-12))


def _eval_probes_triple(
    Z_raw: np.ndarray,
    D_only: np.ndarray,
    C_ctx: np.ndarray,
    tr_mask: np.ndarray,
    act_gt: np.ndarray,
    obj_gt: np.ndarray,
    stage_gt: np.ndarray,
    num_stages: int,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    te_mask = ~tr_mask
    DC = np.concatenate([D_only, C_ctx], axis=1)
    out: Dict[str, Dict[str, float]] = {}
    for pname, X in (("raw", Z_raw), ("dyn_only", D_only), ("dyn_plus_ctx", DC)):
        p_act, _ = _ridge_fit_predict(X[tr_mask], act_gt[tr_mask], X[te_mask], device=device)
        p_obj, _ = _ridge_fit_predict(X[tr_mask], obj_gt[tr_mask], X[te_mask], device=device)
        st_pred = fit_gpu_linear_classifier(
            X[tr_mask], stage_gt[tr_mask], X[te_mask], num_stages, device, steps=400, lr=0.05, wd=1e-3, seed=42
        )
        out[pname] = {
            "act_r2": round(_r2(p_act, act_gt[te_mask]), 4),
            "obj_r2": round(_r2(p_obj, obj_gt[te_mask]), 4),
            "stage_f1_pct": round(100.0 * compute_macro_f1(stage_gt[te_mask], st_pred, num_stages), 2),
        }
    return out


def _eval_geom_and_ret(
    Z: np.ndarray,
    kin: Dict[str, Any],
    pairs: Dict[str, Any],
    device: torch.device,
    ctrl_pairs: Any = None,
) -> Dict[str, Any]:
    spec = compute_spectral_and_collapse_stats(Z, device)
    geom, _ = compute_geometry_and_controls(Z, kin, pairs, device)
    ret, _ = evaluate_retrieval_and_multiscale(Z, kin, pairs, device, save_top10=False)
    out: Dict[str, Any] = {
        "erank": round(float(spec["effective_rank"]), 2),
        "aniso": round(float(geom["alignment_uniformity"]["anisotropy_mean_cos_raw"]), 4),
        "unif_raw": round(float(geom["alignment_uniformity"]["uniformity_t2_raw"]), 4),
        "xsc_mAP": round(float(ret["retrieval"]["cross_scene"]["mAP_pct"]), 2),
        "xobj_mAP": round(float(ret["retrieval"]["cross_object"]["mAP_pct"]), 2),
        "hn_auroc": round(float(geom["ratios_and_aurocs"]["auroc_xscene_vs_samescene_raw"]), 4),
        "auroc_2x2": round(float(geom["ratios_and_aurocs"]["auroc_beh_over_vis_2x2_raw"]), 4),
        "rho_beh_given_vis": round(float(geom["correlations"]["partial_spearman_dbeh_given_vis"]), 4),
        "rho_vis_given_beh": round(float(geom["correlations"]["partial_spearman_vis_given_dbeh"]), 4),
    }
    if ctrl_pairs is not None:
        a1 = run_libero_unseen_audit(Z, kin, pairs, ctrl_pairs)["model_aurocs"]
        out["lu_sameSc_beh"] = round(float(a1["scene_controlled_same_scene_same_vs_diff_beh"]["auroc"]), 4)
        out["lu_xSc_beh"] = round(float(a1["scene_controlled_xscene_same_vs_diff_beh"]["auroc"]), 4)
    return out


def _pooled_3ds_geom(
    Z_ch: np.ndarray, Z_co: np.ndarray, Z_rl: np.ndarray, device: torch.device
) -> Dict[str, float]:
    rng = np.random.default_rng(42)
    parts, ds_ids = [], []
    for di, Z in enumerate((Z_ch, Z_co, Z_rl)):
        k = min(500, len(Z))
        idx = rng.choice(len(Z), size=k, replace=False)
        parts.append(Z[idx])
        ds_ids.append(np.full(k, di, dtype=np.int64))
    Zp = np.concatenate(parts, axis=0)
    dp = np.concatenate(ds_ids, axis=0)
    gm = _compute_geom_metrics(Zp, device, seed=42)
    zt = F.normalize(torch.from_numpy(Zp).to(device).float(), dim=-1, eps=1e-6)
    sim = (zt @ zt.T).fill_diagonal_(-1e9)
    nn1 = sim.argmax(dim=-1).cpu().numpy()
    xds_knn1 = round(100.0 * float(np.mean(dp[nn1] != dp)), 2)
    return {
        "pooled_erank": round(float(gm["effective_rank"]), 2),
        "pooled_aniso": round(float(gm["anisotropy_raw"]), 4),
        "pooled_unif_raw": round(float(gm["uniformity_raw"]), 4),
        "pooled_xds_knn1_pct": xds_knn1,
    }


def evaluate_e38_repr(
    variant: str, step_tag: str, ckpt_path: Path, device: torch.device
) -> Dict[str, Any]:
    t0 = time.monotonic()
    ensure_dirs()
    fm, pl = load_e38_model(ckpt_path, variant, device)
    enc = fm.local_encoder
    e0 = fm.anchor_encoder

    # ---- 1. LIBERO Goal Chain val_v100 ----
    ctx_ch = load_shared_segment_context()
    v100_ff = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    v100_fo = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    v100_kin = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
    v100_pairs = torch.load(E32_PAIRS_DIR / "val_v100_pairs.pt", map_location="cpu", weights_only=False)

    b_ch = encode_all_segments(
        enc, v100_ff, v100_fo, ctx_ch["ep_lengths"], ctx_ch["seg_ep_ids"], ctx_ch["anchor_steps"],
        ctx_ch["val_global_seg_idx"], device, batch_size=2048,
    )
    Z_ch = extract_repr_array(b_ch, "z_op")
    ch_ep = ctx_ch["seg_ep_ids"][ctx_ch["val_global_seg_idx"]].astype(np.int64)
    ch_st = ctx_ch["anchor_steps"][ctx_ch["val_global_seg_idx"]].astype(np.int64)
    C_ch = encode_static_twins(e0, v100_ff, v100_fo, ctx_ch["ep_lengths"], ch_ep, ch_st, device, mode="first_frame")
    D_ch = Z_ch - STATIC_ALPHA * C_ch

    ch_geom = {
        "raw": _eval_geom_and_ret(Z_ch, v100_kin, v100_pairs, device),
        "dyn_only": _eval_geom_and_ret(D_ch, v100_kin, v100_pairs, device),
    }
    ch_probes = _eval_probes_triple(
        Z_ch, D_ch, C_ch,
        v100_kin["probe_is_train"],
        v100_kin["a10"].reshape(len(Z_ch), -1).astype(np.float32),
        v100_kin["obj_motion_12d"].astype(np.float32),
        v100_kin["manip_stage"],
        8,
        device,
    )

    # ---- 2. Zero-Shot libero_unseen ----
    lu_dir = GEN_CACHE_DIR / "libero_unseen"
    lu_ff = np.load(lu_dir / "frame_features.npy", mmap_mode="r")
    lu_fo = np.load(lu_dir / "frame_offsets.npy", allow_pickle=False)
    lu_el = np.load(lu_dir / "ep_lengths.npy", allow_pickle=False)
    lu_kin = torch.load(E32_CACHE_DIR / "libero_unseen_kinematics.pt", map_location="cpu", weights_only=False)
    lu_pairs = torch.load(E32_PAIRS_DIR / "libero_unseen_pairs.pt", map_location="cpu", weights_only=False)
    ctrl_pairs = build_libero_unseen_scene_controlled_pairs(lu_kin, lu_pairs, seed=37321)

    lu_ep = np.asarray(lu_kin["ep_ids"], dtype=np.int64)
    lu_st = np.asarray(lu_kin["seg_starts"], dtype=np.int64)
    z_lu_f32, _ = encode_clips_from_arrays(enc, lu_ff, lu_fo, lu_el, lu_ep, lu_st, device, batch_size=1024)
    Z_lu = extract_repr_array(torch.from_numpy(z_lu_f32).half(), "z_op")
    C_lu = encode_static_twins(e0, lu_ff, lu_fo, lu_el, lu_ep, lu_st, device, mode="first_frame")
    D_lu = Z_lu - STATIC_ALPHA * C_lu

    lu_geom = {
        "raw": _eval_geom_and_ret(Z_lu, lu_kin, lu_pairs, device, ctrl_pairs=ctrl_pairs),
        "dyn_only": _eval_geom_and_ret(D_lu, lu_kin, lu_pairs, device, ctrl_pairs=ctrl_pairs),
    }
    lu_probes = _eval_probes_triple(
        Z_lu, D_lu, C_lu,
        lu_kin["probe_is_train"],
        lu_kin["a10"].reshape(len(Z_lu), -1).astype(np.float32),
        lu_kin["obj_motion_12d"].astype(np.float32),
        lu_kin["manip_stage"],
        8,
        device,
    )

    # ---- 3. LIBERO Spatial Combination Unseen-10 test ----
    co_kin = _extract_combo_test_3d_kinematics()
    co_ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    co_fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    co_el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    co_ep = np.asarray(co_kin["ep_arr"], dtype=np.int64)
    co_st = np.asarray(co_kin["fr_arr"], dtype=np.int64)
    z_co_f32, _ = encode_clips_from_arrays(enc, co_ff, co_fo, co_el, co_ep, co_st, device, batch_size=1024)
    Z_co = extract_repr_array(torch.from_numpy(z_co_f32).half(), "z_op")
    C_co = encode_static_twins(e0, co_ff, co_fo, co_el, co_ep, co_st, device, mode="first_frame")
    D_co = Z_co - STATIC_ALPHA * C_co

    co_tr = (co_ep % 2) == 0
    co_probes = _eval_probes_triple(
        Z_co, D_co, C_co,
        co_tr,
        co_kin["a7_seq"].reshape(len(Z_co), -1).astype(np.float32),
        co_kin["obj_motion_12d"].astype(np.float32),
        co_kin["manip_stage"].astype(np.int64),
        6,
        device,
    )
    co_geom_raw = _compute_geom_metrics(Z_co, device, seed=42)
    co_geom_dyn = _compute_geom_metrics(D_co, device, seed=42)

    # ---- 4. RLBench-18 val+test ----
    rl_kin = _build_rlbench_eval_kinematics()
    rl_ff = np.load(E30_RLBENCH_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    rl_fo = np.load(E30_RLBENCH_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    rl_el = np.load(E30_RLBENCH_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    rl_ep = np.asarray(rl_kin["ep_arr"], dtype=np.int64)
    rl_st = np.asarray(rl_kin["fr_arr"], dtype=np.int64)
    z_rl_f32, _ = encode_clips_from_arrays(enc, rl_ff, rl_fo, rl_el, rl_ep, rl_st, device, batch_size=1024)
    Z_rl = extract_repr_array(torch.from_numpy(z_rl_f32).half(), "z_op")
    C_rl = encode_static_twins(e0, rl_ff, rl_fo, rl_el, rl_ep, rl_st, device, mode="first_frame")
    D_rl = Z_rl - STATIC_ALPHA * C_rl

    rl_tr = (rl_ep % 2) == 0
    rl_probes = _eval_probes_triple(
        Z_rl, D_rl, C_rl,
        rl_tr,
        rl_kin["a7_seq"].reshape(len(Z_rl), -1).astype(np.float32),
        rl_kin["obj_motion_3d"].astype(np.float32),
        rl_kin["manip_stage"].astype(np.int64),
        6,
        device,
    )
    rl_geom_raw = _compute_geom_metrics(Z_rl, device, seed=42)
    rl_geom_dyn = _compute_geom_metrics(D_rl, device, seed=42)

    # ---- 5. Pooled 3-Dataset Geometry ----
    pooled = {
        "raw": _pooled_3ds_geom(Z_ch, Z_co, Z_rl, device),
        "dyn_only": _pooled_3ds_geom(D_ch, D_co, D_rl, device),
    }

    out = {
        "variant": variant,
        "label": str(VARIANT_SPECS[variant]["label"]),
        "step_tag": step_tag,
        "step": int(pl.get("step", -1)),
        "ckpt": str(ckpt_path),
        "chain_val_v100": {"geom_ret": ch_geom, "probes": ch_probes},
        "libero_unseen": {"geom_ret": lu_geom, "probes": lu_probes},
        "combination_test": {
            "geom_raw": {k: round(float(v), 4) for k, v in co_geom_raw.items()},
            "geom_dyn": {k: round(float(v), 4) for k, v in co_geom_dyn.items()},
            "probes": co_probes,
        },
        "rlbench_eval": {
            "geom_raw": {k: round(float(v), 4) for k, v in rl_geom_raw.items()},
            "geom_dyn": {k: round(float(v), 4) for k, v in rl_geom_dyn.items()},
            "probes": rl_probes,
        },
        "pooled_3ds": pooled,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    out_p = E38_REPR_DIR / f"repr_{variant}_{step_tag}.json"
    atomic_write_json(out, out_p)

    print(
        f"[ReprEval:{variant}@{step_tag}] ({time.monotonic()-t0:.1f}s) | "
        f"Chain raw/dyn xSc={ch_geom['raw']['xsc_mAP']:.2f}%/{ch_geom['dyn_only']['xsc_mAP']:.2f}% "
        f"xObj={ch_geom['raw']['xobj_mAP']:.2f}%/{ch_geom['dyn_only']['xobj_mAP']:.2f}% "
        f"HN={ch_geom['raw']['hn_auroc']:.4f}/{ch_geom['dyn_only']['hn_auroc']:.4f} | "
        f"Chain ActR2(raw/dyn/d+c)={ch_probes['raw']['act_r2']:.4f}/{ch_probes['dyn_only']['act_r2']:.4f}/{ch_probes['dyn_plus_ctx']['act_r2']:.4f} "
        f"ObjR2={ch_probes['raw']['obj_r2']:.4f}/{ch_probes['dyn_only']['obj_r2']:.4f}/{ch_probes['dyn_plus_ctx']['obj_r2']:.4f} "
        f"StgF1={ch_probes['raw']['stage_f1_pct']:.1f}/{ch_probes['dyn_only']['stage_f1_pct']:.1f}/{ch_probes['dyn_plus_ctx']['stage_f1_pct']:.1f} | "
        f"Pooled eRank/Aniso raw={pooled['raw']['pooled_erank']:.1f}/{pooled['raw']['pooled_aniso']:.4f} "
        f"dyn={pooled['dyn_only']['pooled_erank']:.1f}/{pooled['dyn_only']['pooled_aniso']:.4f}",
        flush=True,
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--step-tag", type=str, required=True)
    p.add_argument("--ckpt", type=Path, default=None)
    args = p.parse_args()
    ckpt = args.ckpt if args.ckpt is not None else encoder_ckpt(args.variant, args.step_tag, seed=42)
    assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluate_e38_repr(args.variant, args.step_tag, ckpt, dev)


if __name__ == "__main__":
    main()
