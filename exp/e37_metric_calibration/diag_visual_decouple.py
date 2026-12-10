"""Fast zero-retrain diagnostic: Static-Twin Subtraction & Linear Visual-Residualization on frozen E37-M10."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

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
from e37 import E37_DROID_CACHE_DIR, E37_MANIFEST_DIR, OP_DIM, RUN_LAM_REUSE, Z_OP_DIM, encoder_ckpt
from e37.data import _gather_windows_from_mm, _open_feat_memmap
from e37.eval_repr import load_e37_encoder_and_optional_model

from . import CAL_OUTPUT_DIR, RUN_M10, cal_encoder_ckpt
from .audit_eval import (
    _encode_single_cam_masked_wrist,
    _lr_retrieval_stats,
    build_libero_unseen_scene_controlled_pairs,
    run_libero_unseen_audit,
)


@torch.inference_mode()
def encode_static_twins(
    enc: torch.nn.Module,
    frame_feats: np.ndarray,
    frame_offs: np.ndarray,
    ep_lens: np.ndarray,
    ep_ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    *,
    mode: str = "first_frame",
    batch_size: int = 1024,
) -> np.ndarray:
    """Encode static twin clips `[v0]*16` (or `[v_mean]*16`) matching exact valid padding."""
    N = len(ep_ids)
    win = np.arange(16, dtype=np.int64)[None, :]
    outs = []
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        ep_b = ep_ids[s:e]
        st_b = starts[s:e]
        lens_b = ep_lens[ep_b]
        offs_b = frame_offs[ep_b]
        raw = st_b[:, None] + win
        pad = raw >= lens_b[:, None]
        if mode == "first_frame":
            g0 = offs_b + np.minimum(st_b, np.maximum(lens_b - 1, 0))
            v0 = np.asarray(frame_feats[g0], dtype=np.float32)  # (B, 2, 768)
            clip = np.broadcast_to(v0[:, None, :, :], (e - s, 16, 2, 768)).copy()
        else:
            clamped = np.minimum(raw, np.maximum(lens_b - 1, 0)[:, None])
            arr = np.asarray(frame_feats[offs_b[:, None] + clamped], dtype=np.float32)  # (B, 16, 2, 768)
            val = (~pad)[:, :, None, None].astype(np.float32)
            vm = (arr * val).sum(axis=1, keepdims=True) / np.maximum(val.sum(axis=1, keepdims=True), 1.0)
            clip = np.broadcast_to(vm, (e - s, 16, 2, 768)).copy()
        if pad.any():
            clip[pad] = 0.0
        x = torch.from_numpy(clip).to(device)
        p = torch.from_numpy(pad).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b = enc(x, clip_pad_mask=p)
        outs.append(b[:, :, :OP_DIM].float().reshape(e - s, Z_OP_DIM).cpu().numpy())
    return np.concatenate(outs, dim=0) if False else np.concatenate(outs, axis=0)


def _r2(pred: np.ndarray, gt: np.ndarray) -> float:
    var = float(((gt - gt.mean(0, keepdims=True)) ** 2).mean())
    return float(1.0 - np.mean((pred - gt) ** 2) / max(var, 1e-12))


def eval_variant_on_bench(
    name: str,
    Z: np.ndarray,
    kin: Dict[str, Any],
    pairs: Dict[str, Any],
    device: torch.device,
    ctrl_pairs: Any = None,
) -> Dict[str, Any]:
    spec = compute_spectral_and_collapse_stats(Z, device)
    geom, _ = compute_geometry_and_controls(Z, kin, pairs, device)
    ret, _ = evaluate_retrieval_and_multiscale(Z, kin, pairs, device, save_top10=False)

    tr = kin["probe_is_train"]
    te = ~tr
    a10 = kin["a10"].reshape(len(Z), -1).astype(np.float32)
    om = kin["obj_motion_12d"].astype(np.float32)
    p_act, _ = _ridge_fit_predict(Z[tr], a10[tr], Z[te], device=device)
    p_om, _ = _ridge_fit_predict(Z[tr], om[tr], Z[te], device=device)
    st = kin["manip_stage"]
    st_pred = fit_gpu_linear_classifier(Z[tr], st[tr], Z[te], 8, device, steps=400, lr=0.05, wd=1e-3, seed=42)

    out = {
        "variant": name,
        "erank": spec["effective_rank"],
        "aniso": geom["alignment_uniformity"]["anisotropy_mean_cos_raw"],
        "xsc_mAP": ret["retrieval"]["cross_scene"]["mAP_pct"],
        "xobj_mAP": ret["retrieval"]["cross_object"]["mAP_pct"],
        "hn_auroc": geom["ratios_and_aurocs"]["auroc_xscene_vs_samescene_raw"],
        "auroc_2x2": geom["ratios_and_aurocs"]["auroc_beh_over_vis_2x2_raw"],
        "rho_beh_given_vis": geom["correlations"]["partial_spearman_dbeh_given_vis"],
        "rho_vis_given_beh": geom["correlations"]["partial_spearman_vis_given_dbeh"],
        "act_r2": round(_r2(p_act, a10[te]), 4),
        "obj_r2": round(_r2(p_om, om[te]), 4),
        "stage_f1": round(100.0 * compute_macro_f1(st[te], st_pred, 8), 2),
    }
    if ctrl_pairs is not None:
        a1 = run_libero_unseen_audit(Z, kin, pairs, ctrl_pairs)["model_aurocs"]
        out["lu_sameSc_beh"] = a1["scene_controlled_same_scene_same_vs_diff_beh"]["auroc"]
        out["lu_xSc_beh"] = a1["scene_controlled_xscene_same_vs_diff_beh"]["auroc"]
    return out


def eval_droid_static_twin(enc: torch.nn.Module, device: torch.device) -> Dict[str, Any]:
    splits = json.loads((E37_MANIFEST_DIR / "selected_splits.json").read_text())
    d_va = splits["droid_val_eps"]
    va_mm = _open_feat_memmap(E37_DROID_CACHE_DIR / "val_feats.raw")
    va_off = np.load(E37_DROID_CACHE_DIR / "val_offsets.npy", allow_pickle=False).astype(np.int64)
    va_len = np.load(E37_DROID_CACHE_DIR / "val_lengths.npy", allow_pickle=False).astype(np.int64)

    rng = np.random.default_rng(37999)
    k = min(400, len(d_va))
    chosen = rng.choice(len(d_va), size=k, replace=False)
    loc_ep = np.array([d_va[i]["local_ep_idx"] for i in chosen], dtype=np.int64)
    lens = va_len[loc_ep]
    starts = np.array([int(rng.integers(0, max(1, int(L) - 32))) for L in lens], dtype=np.int64)

    cam_l = np.tile(np.array([[0, 2]], dtype=np.int64), (k, 1))
    cam_r = np.tile(np.array([[1, 2]], dtype=np.int64), (k, 1))
    cl_lw, pl = _gather_windows_from_mm(va_mm, va_off, va_len, loc_ep, starts, cam_sel=cam_l)
    cr_rw, pr = _gather_windows_from_mm(va_mm, va_off, va_len, loc_ep, starts, cam_sel=cam_r)

    # Static twins for Left and Right
    cl_st = np.broadcast_to(cl_lw[:, :1, :, :], cl_lw.shape).copy()
    cr_st = np.broadcast_to(cr_rw[:, :1, :, :], cr_rw.shape).copy()
    cl_st[pl] = 0.0
    cr_st[pr] = 0.0

    Zl_m = _encode_single_cam_masked_wrist(enc, cl_lw, pl, device)
    Zr_m = _encode_single_cam_masked_wrist(enc, cr_rw, pr, device)
    Zl_ms = _encode_single_cam_masked_wrist(enc, cl_st, pl, device)
    Zr_ms = _encode_single_cam_masked_wrist(enc, cr_st, pr, device)

    res = {}
    for alpha in (0.0, 0.5, 0.8, 1.0):
        res[f"masked_wrist_alpha_{alpha}"] = _lr_retrieval_stats(Zl_m - alpha * Zl_ms, Zr_m - alpha * Zr_ms)
    return res


def main() -> None:
    t0 = time.monotonic()
    device = torch.device("cuda")
    ctx = load_shared_segment_context()
    v100_ff = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    v100_fo = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    v100_kin = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
    v100_pairs = torch.load(E32_PAIRS_DIR / "val_v100_pairs.pt", map_location="cpu", weights_only=False)

    lu_dir = GEN_CACHE_DIR / "libero_unseen"
    lu_ff = np.load(lu_dir / "frame_features.npy", mmap_mode="r")
    lu_fo = np.load(lu_dir / "frame_offsets.npy", allow_pickle=False)
    lu_el = np.load(lu_dir / "ep_lengths.npy", allow_pickle=False)
    lu_kin = torch.load(E32_CACHE_DIR / "libero_unseen_kinematics.pt", map_location="cpu", weights_only=False)
    lu_pairs = torch.load(E32_PAIRS_DIR / "libero_unseen_pairs.pt", map_location="cpu", weights_only=False)
    ctrl_pairs = build_libero_unseen_scene_controlled_pairs(lu_kin, lu_pairs, seed=37321)

    all_results: Dict[str, Any] = {}
    for model_tag, ckpt in (
        ("e37_m10_0.10x", cal_encoder_ckpt(RUN_M10, 42)),
        ("e37_lam_reuse_0x", encoder_ckpt(RUN_LAM_REUSE, 42)),
    ):
        print(f"\n================ {model_tag} ================", flush=True)
        enc, _, _ = load_e37_encoder_and_optional_model(ckpt, device)

        # 1. Chain val_v100
        b_ch = encode_all_segments(
            enc, v100_ff, v100_fo, ctx["ep_lengths"], ctx["seg_ep_ids"], ctx["anchor_steps"],
            ctx["val_global_seg_idx"], device, batch_size=2048,
        )
        Z_ch = extract_repr_array(b_ch, "z_op")
        ch_ep = ctx["seg_ep_ids"][ctx["val_global_seg_idx"]].astype(np.int64)
        ch_st = ctx["anchor_steps"][ctx["val_global_seg_idx"]].astype(np.int64)
        Z_ch_s0 = encode_static_twins(enc, v100_ff, v100_fo, ctx["ep_lengths"], ch_ep, ch_st, device, mode="first_frame")
        Z_ch_sm = encode_static_twins(enc, v100_ff, v100_fo, ctx["ep_lengths"], ch_ep, ch_st, device, mode="mean_frame")

        # Linear visual residualization (fit strictly on probe_is_train episodes -> transform all!)
        v0_ch_both = np.asarray(v100_kin["v0_both_norm"], dtype=np.float32).reshape(len(Z_ch), -1)
        v0_ch_ag = np.asarray(v100_kin["v0_agent_norm"], dtype=np.float32).reshape(len(Z_ch), -1)
        tr_ch = v100_kin["probe_is_train"]
        z_ch_hat_both, _ = _ridge_fit_predict(v0_ch_both[tr_ch], Z_ch[tr_ch], v0_ch_both, device=device)
        z_ch_hat_ag, _ = _ridge_fit_predict(v0_ch_ag[tr_ch], Z_ch[tr_ch], v0_ch_ag, device=device)

        ch_variants = [
            ("raw_z_op", Z_ch),
            ("static_v0_a0.5", Z_ch - 0.5 * Z_ch_s0),
            ("static_v0_a0.8", Z_ch - 0.8 * Z_ch_s0),
            ("static_v0_a1.0", Z_ch - 1.0 * Z_ch_s0),
            ("static_mean_a1.0", Z_ch - 1.0 * Z_ch_sm),
            ("resid_v0_agent", Z_ch - z_ch_hat_ag),
            ("resid_v0_both", Z_ch - z_ch_hat_both),
        ]
        ch_res = []
        print(f"--- Chain val_v100 ({model_tag}) ---", flush=True)
        for vname, Zv in ch_variants:
            r = eval_variant_on_bench(vname, Zv, v100_kin, v100_pairs, device)
            ch_res.append(r)
            print(
                f"  {vname:18s} | eRank={r['erank']:5.1f} aniso={r['aniso']:.4f} | "
                f"xSc={r['xsc_mAP']:5.2f}% xObj={r['xobj_mAP']:5.2f}% HN={r['hn_auroc']:.4f} 2x2={r['auroc_2x2']:.4f} | "
                f"rho(b|v)={r['rho_beh_given_vis']:+.3f} rho(v|b)={r['rho_vis_given_beh']:+.3f} | "
                f"ActR2={r['act_r2']:.4f} ObjR2={r['obj_r2']:.4f} StgF1={r['stage_f1']:.2f}%",
                flush=True,
            )

        # 2. Zero-Shot libero_unseen
        lu_ep = np.asarray(lu_kin["ep_ids"], dtype=np.int64)
        lu_st = np.asarray(lu_kin["seg_starts"], dtype=np.int64)
        z_lu_f32, _ = encode_clips_from_arrays(enc, lu_ff, lu_fo, lu_el, lu_ep, lu_st, device, batch_size=1024)
        Z_lu = extract_repr_array(torch.from_numpy(z_lu_f32).half(), "z_op")
        Z_lu_s0 = encode_static_twins(enc, lu_ff, lu_fo, lu_el, lu_ep, lu_st, device, mode="first_frame")
        Z_lu_sm = encode_static_twins(enc, lu_ff, lu_fo, lu_el, lu_ep, lu_st, device, mode="mean_frame")

        v0_lu_both = np.asarray(lu_kin["v0_both_norm"], dtype=np.float32).reshape(len(Z_lu), -1)
        v0_lu_ag = np.asarray(lu_kin["v0_agent_norm"], dtype=np.float32).reshape(len(Z_lu), -1)
        # Apply BOTH: (a) Chain-fitted visual projector (true zero-shot transfer!) and (b) LU-train fitted projector
        z_lu_hat_ch_both, _ = _ridge_fit_predict(v0_ch_both[tr_ch], Z_ch[tr_ch], v0_lu_both, device=device)
        tr_lu = lu_kin["probe_is_train"]
        z_lu_hat_lu_both, _ = _ridge_fit_predict(v0_lu_both[tr_lu], Z_lu[tr_lu], v0_lu_both, device=device)
        z_lu_hat_lu_ag, _ = _ridge_fit_predict(v0_lu_ag[tr_lu], Z_lu[tr_lu], v0_lu_ag, device=device)

        lu_variants = [
            ("raw_z_op", Z_lu),
            ("static_v0_a0.5", Z_lu - 0.5 * Z_lu_s0),
            ("static_v0_a0.8", Z_lu - 0.8 * Z_lu_s0),
            ("static_v0_a1.0", Z_lu - 1.0 * Z_lu_s0),
            ("static_mean_a1.0", Z_lu - 1.0 * Z_lu_sm),
            ("resid_ch_fit_both", Z_lu - z_lu_hat_ch_both),
            ("resid_lu_v0_agent", Z_lu - z_lu_hat_lu_ag),
            ("resid_lu_v0_both", Z_lu - z_lu_hat_lu_both),
        ]
        lu_res = []
        print(f"--- Zero-Shot libero_unseen ({model_tag}) ---", flush=True)
        for vname, Zv in lu_variants:
            r = eval_variant_on_bench(vname, Zv, lu_kin, lu_pairs, device, ctrl_pairs=ctrl_pairs)
            lu_res.append(r)
            print(
                f"  {vname:18s} | eRank={r['erank']:5.1f} aniso={r['aniso']:.4f} | "
                f"xSc={r['xsc_mAP']:5.2f}% xObj={r['xobj_mAP']:5.2f}% HN={r['hn_auroc']:.4f} 2x2={r['auroc_2x2']:.4f} | "
                f"sameSc={r['lu_sameSc_beh']:.4f} xScB={r['lu_xSc_beh']:.4f} | "
                f"rho(b|v)={r['rho_beh_given_vis']:+.3f} rho(v|b)={r['rho_vis_given_beh']:+.3f} | "
                f"ActR2={r['act_r2']:.4f} StgF1={r['stage_f1']:.2f}%",
                flush=True,
            )

        # 3. DROID Masked-Wrist Static-Twin Subtraction
        dr_res = eval_droid_static_twin(enc, device)
        print(f"--- DROID Masked-Wrist Static-Twin ({model_tag}) ---", flush=True)
        for k, v in dr_res.items():
            print(f"  {k:24s}: R@1={v['lr_retrieval_r1_pct']:5.2f}% R@5={v['lr_retrieval_r5_pct']:5.2f}% margin={v['lr_cos_margin']:+.4f}", flush=True)

        all_results[model_tag] = {"chain": ch_res, "libero_unseen": lu_res, "droid": dr_res}

    out_p = CAL_OUTPUT_DIR / "diag_visual_decouple.json"
    out_p.write_text(json.dumps(all_results, indent=2) + "\n")
    print(f"\n[Diag DONE in {time.monotonic()-t0:.1f}s] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
