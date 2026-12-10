"""E37 Comprehensive Representation, Behavioral Distance Structure & Cross-Dataset Evaluation.

Strict Protocol Compatibility with E36 / E35 / E34 / E32:
  1. LIBERO Goal Chain (`val_v100`):
       - Cross-Scene Behavioral Retrieval (mAP, R@1, kNN) on RAW `z_op` & Centered `z_op`
       - Cross-Object Behavioral Retrieval (mAP, R@1, kNN)
       - Same-Scene Different-Behavior Hard Negative (AUROC & Distance Ratio on RAW `z_op`!)
       - Effective Rank, Anisotropy, Uniformity (raw & centered)
       - Action Probe R^2 (full & z_op), 3D Object Motion R^2, Stage/Contact F1
  2. Zero-Shot `libero_unseen` (4 unseen LIBERO suites):
       - Cross-Scene & Cross-Object Retrieval, Hard Negative AUROC/Ratio, Probes, Geometry
  3. LIBERO Spatial Combination (`Unseen-10` test):
       - S5 & Disjoint Action R^2, 3D Obj Motion R^2, Stage/Contact F1, Cross-Scene/Obj Retrieval, Geometry
  4. RLBench-18 PerAct (`Val`, `Test`, `12->6` unseen tasks):
       - S5 Val/Test Velocity R^2, 12->6 Held-Out R^2, 3D RGB-D Scene Flow R^2, Stage/Grip/Contact F1,
         Cross-Task & Cross-Variation Retrieval, Geometry
  5. Cross-Dataset / Cross-Embodiment Retrieval (6 directed pairs across Chain <-> Combo <-> RLBench):
       - Exact E36 metrics (raw & centered `dz` sign R@1, Stage R@1/R@5, Grip R@1)
       - PLUS physically sign-aligned LIBERO<->RLBench Grip & Stage R@1 (fixing LIBERO's inverted gripper sign!)
       - Pooled Effective Rank, Anisotropy, Uniformity, 3-Way Dataset Identity Probe, MMD^2, Centroid Cosines
  6. DROID Held-Out Validation & Latent-Dynamics Reuse Utility vs Raw Cosine Alignment:
       - DROID Effective Rank, Anisotropy, Uniformity, Left-Right view cosine consistency
       - Direct proof of E37's core thesis: does Reuse + Behavioral Metric Learning genuinely improve
         raw shared `cos(z_i, z_j)` behavioral distance structure (Spearman vs Reuse Utility & physical
         behavior, Cross-Scene mAP, Hard-Negative AUROC, Cross-Dataset R@1), not just linear probes or donor R^2?
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from e5.train import atomic_write_json
from e9 import DEFAULT_DENSE_CACHE_DIR
from e9.stage1_local_model import LocalBehaviorEncoder
from e18 import GEN_CACHE_DIR
from e25.phase_a_retrieval import load_action_stats_and_all_actions, load_shared_segment_context
from e29.eval_representation import encode_all_segments, encode_clips_from_arrays
from e30.eval_probes import eval_combination_probes, eval_rlbench_complementary_probes
from e32.run_diagnostics import (
    compute_geometry_and_controls,
    compute_spectral_and_collapse_stats,
    evaluate_linear_probes,
    evaluate_retrieval_and_multiscale,
    extract_repr_array,
)
from e34 import (
    E30_COMBO_CACHE_DIR,
    E30_RLBENCH_CACHE_DIR,
    E32_CACHE_DIR,
    E32_PAIRS_DIR,
)
from e34.eval_repr_multidata import (
    _build_rlbench_eval_kinematics,
    _classify_kinematic_stage_and_grip,
    _compute_geom_metrics,
    _eval_cross_dataset_and_identity,
    _eval_within_dataset_probes_and_retrieval,
    _extract_combo_test_3d_kinematics,
    _gather_clip_rgb_sample,
)

from . import (
    ALL_RUN_NAMES,
    E37_DROID_CACHE_DIR,
    E37_MANIFEST_DIR,
    E37_REPR_DIR,
    EMBED_DIM,
    LOCAL_WINDOW_LEN,
    NUM_BEHAVIOR_TOKENS,
    NUM_HEADS,
    OP_DIM,
    RUN_FULL,
    Z_OP_DIM,
    encoder_ckpt,
    encoder_dir,
    ensure_dirs,
)
from .data import _gather_windows_from_mm, _open_feat_memmap
from .model import E37BehaviorMetricModel


class _EncoderOnlyWrapper(nn.Module):
    """Thin wrapper matching E34/E35 `_eval_cross_dataset_and_identity` interface without CLIP Δv reuse."""

    def __init__(self, local_encoder: LocalBehaviorEncoder):
        super().__init__()
        self.local_encoder = local_encoder
        self.reuse_module = None


def load_e37_encoder_and_optional_model(
    ckpt_path: Path, device: torch.device
) -> Tuple[LocalBehaviorEncoder, Optional[E37BehaviorMetricModel], Dict[str, Any]]:
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    enc = LocalBehaviorEncoder(
        embed_dim=EMBED_DIM,
        num_layers=6,
        num_heads=NUM_HEADS,
        ffn_dim=4 * EMBED_DIM,
        max_window_len=LOCAL_WINDOW_LEN,
        num_cameras=2,
        num_behavior_tokens=NUM_BEHAVIOR_TOKENS,
        dropout=0.0,
    )
    enc.load_state_dict(pl["local_encoder"], strict=True)
    enc.eval().to(device)
    for p in enc.parameters():
        p.requires_grad_(False)

    full_model: Optional[E37BehaviorMetricModel] = None
    if "model" in pl and any(k.startswith("anchor_encoder.") for k in pl["model"].keys()):
        fm = E37BehaviorMetricModel(init_seed=int(pl.get("config", {}).get("seed", 42)), dropout=0.0)
        fm.load_state_dict(pl["model"], strict=True)
        fm.eval().to(device)
        for p in fm.parameters():
            p.requires_grad_(False)
        full_model = fm
    return enc, full_model, pl


def _eval_sign_aligned_cross_dataset(
    ds_packs_raw: Dict[str, Dict[str, Any]],
    device: torch.device,
    *,
    chain_a7: np.ndarray,
    combo_a7: np.ndarray,
    rlb_a7: np.ndarray,
    ch_sub_i: np.ndarray,
    co_sub_i: np.ndarray,
    rl_sub_i: np.ndarray,
) -> Dict[str, Any]:
    """Physically sign-aligned Cross-Dataset Retrieval (negates LIBERO gripper so +1=open, -1=closed
    consistently across LIBERO and RLBench, matching e36_behavior_graph)."""
    ch_gbin, ch_gph, ch_mst = _classify_kinematic_stage_and_grip(chain_a7[:, :, :3], -chain_a7[:, :, 6])
    co_gbin, co_gph, co_mst = _classify_kinematic_stage_and_grip(combo_a7[:, :, :3], -combo_a7[:, :, 6])
    rl_gbin, rl_gph, rl_mst = _classify_kinematic_stage_and_grip(rlb_a7[:, :, :3], rlb_a7[:, :, 6])

    aligned = {
        "chain": {"Z_op": ds_packs_raw["chain"]["Z_op"], "grip_bin": ch_gbin[ch_sub_i], "manip_stage": ch_mst[ch_sub_i], "dz": ds_packs_raw["chain"]["dz"]},
        "combination": {"Z_op": ds_packs_raw["combination"]["Z_op"], "grip_bin": co_gbin[co_sub_i], "manip_stage": co_mst[co_sub_i], "dz": ds_packs_raw["combination"]["dz"]},
        "rlbench": {"Z_op": ds_packs_raw["rlbench"]["Z_op"], "grip_bin": rl_gbin[rl_sub_i], "manip_stage": rl_mst[rl_sub_i], "dz": ds_packs_raw["rlbench"]["dz"]},
    }
    ds_names = ("chain", "combination", "rlbench")
    zn_raw = {n: F.normalize(torch.from_numpy(aligned[n]["Z_op"]).to(device).float(), dim=-1, eps=1e-6) for n in ds_names}
    zn_cent = {
        n: F.normalize(
            torch.from_numpy(aligned[n]["Z_op"]).to(device).float()
            - torch.from_numpy(aligned[n]["Z_op"]).to(device).float().mean(dim=0, keepdim=True),
            dim=-1,
            eps=1e-6,
        )
        for n in ds_names
    }
    out: Dict[str, Any] = {}
    for src in ds_names:
        for dst in ds_names:
            if src == dst:
                continue
            sim_r = (zn_raw[src] @ zn_raw[dst].T).cpu().numpy()
            sim_c = (zn_cent[src] @ zn_cent[dst].T).cpu().numpy()
            t1_r = np.argmax(sim_r, axis=1)
            t1_c = np.argmax(sim_c, axis=1)
            sp, dp = aligned[src], aligned[dst]
            s_act = np.abs(sp["dz"]) > np.percentile(np.abs(sp["dz"]), 40)
            out[f"{src}_to_{dst}"] = {
                "dz_r1_raw_pct": round(100.0 * float(np.mean(np.sign(sp["dz"][s_act]) == np.sign(dp["dz"][t1_r[s_act]]))), 2),
                "dz_r1_cent_pct": round(100.0 * float(np.mean(np.sign(sp["dz"][s_act]) == np.sign(dp["dz"][t1_c[s_act]]))), 2),
                "grip_r1_raw_pct": round(100.0 * float(np.mean(sp["grip_bin"] == dp["grip_bin"][t1_r])), 2),
                "grip_r1_cent_pct": round(100.0 * float(np.mean(sp["grip_bin"] == dp["grip_bin"][t1_c])), 2),
                "stage_r1_raw_pct": round(100.0 * float(np.mean(sp["manip_stage"] == dp["manip_stage"][t1_r])), 2),
                "stage_r1_cent_pct": round(100.0 * float(np.mean(sp["manip_stage"] == dp["manip_stage"][t1_c])), 2),
            }
    return out


@torch.inference_mode()
def _eval_droid_val_and_utility_alignment(
    enc: LocalBehaviorEncoder,
    full_model: Optional[E37BehaviorMetricModel],
    device: torch.device,
    n_eps: int = 400,
) -> Dict[str, Any]:
    """Evaluate DROID held-out val geometry, Left-Right view consistency, and Reuse Utility vs Raw Cosine alignment."""
    splits = json.loads((E37_MANIFEST_DIR / "selected_splits.json").read_text())
    d_va = splits["droid_val_eps"]
    va_mm = _open_feat_memmap(E37_DROID_CACHE_DIR / "val_feats.raw")
    va_off = np.load(E37_DROID_CACHE_DIR / "val_offsets.npy", allow_pickle=False).astype(np.int64)
    va_len = np.load(E37_DROID_CACHE_DIR / "val_lengths.npy", allow_pickle=False).astype(np.int64)

    rng = np.random.default_rng(37999)
    k = min(int(n_eps), len(d_va))
    chosen = rng.choice(len(d_va), size=k, replace=False)
    loc_ep = np.array([d_va[i]["local_ep_idx"] for i in chosen], dtype=np.int64)
    glob_ep = np.array([d_va[i]["source_ep_idx"] for i in chosen], dtype=np.int64)
    lens = va_len[loc_ep]
    starts = np.array([int(rng.integers(0, max(1, int(L) - 32))) for L in lens], dtype=np.int64)
    futs = np.minimum(starts + 16, np.maximum(lens - 16, 0))

    cam_l = np.tile(np.array([[0, 2]], dtype=np.int64), (k, 1))
    cam_r = np.tile(np.array([[1, 2]], dtype=np.int64), (k, 1))
    cl_curr, pl_curr = _gather_windows_from_mm(va_mm, va_off, va_len, loc_ep, starts, cam_sel=cam_l)
    cr_curr, pr_curr = _gather_windows_from_mm(va_mm, va_off, va_len, loc_ep, starts, cam_sel=cam_r)
    cl_fut, pl_fut = _gather_windows_from_mm(va_mm, va_off, va_len, loc_ep, futs, cam_sel=cam_l)

    def _enc(arr: np.ndarray, pad: np.ndarray) -> torch.Tensor:
        outs = []
        for s in range(0, len(arr), 128):
            e = min(s + 128, len(arr))
            x = torch.from_numpy(arr[s:e]).to(device)
            p = torch.from_numpy(pad[s:e]).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b = enc(x, clip_pad_mask=p)
            outs.append(b[:, :, :OP_DIM].float().reshape(e - s, Z_OP_DIM))
        return torch.cat(outs, dim=0)

    Z_l = _enc(cl_curr, pl_curr)
    Z_r = _enc(cr_curr, pr_curr)
    Z_all = torch.cat([Z_l, Z_r], dim=0)
    geom = _compute_geom_metrics(Z_all.cpu().numpy(), device, seed=42)

    # Left-Right cross-view behavioral consistency (emergent — NEVER trained with L-R pair loss!)
    zn_l = F.normalize(Z_l, dim=-1, eps=1e-6)
    zn_r = F.normalize(Z_r, dim=-1, eps=1e-6)
    lr_sim = zn_l @ zn_r.T
    lr_diag_cos = float(torch.diag(lr_sim).mean().item())
    lr_off_cos = float(lr_sim[~torch.eye(k, device=device, dtype=torch.bool)].mean().item())
    lr_r1 = float((lr_sim.argmax(dim=1) == torch.arange(k, device=device)).float().mean().item()) * 100.0
    lr_r5 = float((torch.topk(lr_sim, 5, dim=1).indices == torch.arange(k, device=device)[:, None]).any(dim=1).float().mean().item()) * 100.0

    out: Dict[str, Any] = {
        "n_val_episodes": k,
        "geometry_zop": geom,
        "emergent_left_right_view_consistency": {
            "same_ep_lr_cos": round(lr_diag_cos, 4),
            "diff_ep_lr_cos": round(lr_off_cos, 4),
            "lr_cos_margin": round(lr_diag_cos - lr_off_cos, 4),
            "lr_retrieval_r1_pct": round(lr_r1, 2),
            "lr_retrieval_r5_pct": round(lr_r5, 2),
        },
    }

    # If full E37 model with trained Anchor/Reuse exists, measure Reuse Donor Necessity & Raw Cosine vs Utility Spearman!
    if full_model is not None and bool(full_model.anchor_frozen_ready.item()):
        m = min(192, k)
        cc_t = torch.from_numpy(cl_curr[:m]).to(device)
        pc_t = torch.from_numpy(pl_curr[:m]).to(device)
        cf_t = torch.from_numpy(cl_fut[:m]).to(device)
        pf_t = torch.from_numpy(pl_fut[:m]).to(device)
        ep_t = torch.from_numpy(glob_ep[:m]).to(device)
        z_m = Z_l[:m]

        _, ctx_m, dz_m = full_model.encode_anchor_targets(cc_t, pc_t, cf_t, pf_t, use_fixed_anchor=True)
        W, _, _ = full_model.reuse_module.compute_relation_weights(z_m, z_m, ep_t, ep_t)
        p_soft = full_model.reuse_module.forward_pred(ctx_m, W @ z_m)
        p_top1 = full_model.reuse_module.forward_pred(ctx_m, z_m[W.argmax(dim=-1)])
        p_null = full_model.reuse_module.forward_pred(ctx_m, torch.zeros_like(z_m))
        p_self = full_model.reuse_module.forward_pred(ctx_m, z_m)
        # Shuffled donor baseline
        perm = torch.roll(torch.arange(m, device=device), shifts=1)
        p_shuf = full_model.reuse_module.forward_pred(ctx_m, z_m[perm])

        var_dz = (dz_m - dz_m.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item()
        def _r2_t(pred: torch.Tensor) -> float:
            return round(float(1.0 - (pred - dz_m).square().mean().item() / var_dz), 4)

        # Pairwise utility matrix U(i, j) vs raw cosine cos(z_i, z_j) Spearman
        hc = full_model.reuse_module.forward_pred.encode_ctx(ctx_m)
        hd = full_model.reuse_module.forward_pred.encode_donor(z_m)
        l_null_i = full_model.reuse_module.per_sample_pred_loss(p_null, dz_m)
        U_mat = torch.zeros((m, m), device=device)
        for qi in range(m):
            p_row = full_model.reuse_module.forward_pred.predict_from_encoded(hc[qi : qi + 1].expand(m, -1), hd)
            l_row = full_model.reuse_module.per_sample_pred_loss(p_row, dz_m[qi : qi + 1].expand(m, -1))
            U_mat[qi] = l_null_i[qi] - l_row

        cos_mat = (F.normalize(z_m, dim=-1, eps=1e-6) @ F.normalize(z_m, dim=-1, eps=1e-6).T).cpu().numpy()
        U_np = U_mat.cpu().numpy()
        U_sym = 0.5 * (U_np + U_np.T)
        rhos_dir, rhos_sym = [], []
        for qi in range(m):
            mask = np.arange(m) != qi
            # Fast rank correlation
            r_c = np.argsort(np.argsort(cos_mat[qi, mask])).astype(np.float64)
            r_u = np.argsort(np.argsort(U_np[qi, mask])).astype(np.float64)
            r_s = np.argsort(np.argsort(U_sym[qi, mask])).astype(np.float64)
            rhos_dir.append(float(np.corrcoef(r_c, r_u)[0, 1]))
            rhos_sym.append(float(np.corrcoef(r_c, r_s)[0, 1]))

        out["droid_latent_reuse_audit"] = {
            "soft16_r2": _r2_t(p_soft),
            "top1_r2": _r2_t(p_top1),
            "shuffled_r2": _r2_t(p_shuf),
            "null_zero_r2": _r2_t(p_null),
            "self_r2": _r2_t(p_self),
            "raw_cos_vs_dir_utility_spearman": round(float(np.mean(rhos_dir)), 4),
            "raw_cos_vs_sym_utility_spearman": round(float(np.mean(rhos_sym)), 4),
        }
    return out


def evaluate_e37_checkpoint(
    name: str,
    ckpt_path: Path,
    device: torch.device,
    *,
    ctx: Dict[str, Any],
    v100_ff: np.ndarray,
    v100_fo: np.ndarray,
    v100_kin: Dict[str, Any],
    v100_pairs: Dict[str, Any],
    v100_a10_s5: np.ndarray,
    lu_ff: np.ndarray,
    lu_fo: np.ndarray,
    lu_el: np.ndarray,
    lu_kin: Dict[str, Any],
    lu_pairs: Dict[str, Any],
    combo_kin: Dict[str, Any],
    rlb_kin: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.monotonic()
    print(f"\n[E37 ReprEval] === Evaluating {name} ({ckpt_path}) ===", flush=True)
    enc, full_model, _ = load_e37_encoder_and_optional_model(ckpt_path, device)
    wrapper = _EncoderOnlyWrapper(enc)

    # 1. Chain val_v100 & S5
    b_val = encode_all_segments(
        enc, v100_ff, v100_fo, ctx["ep_lengths"], ctx["seg_ep_ids"], ctx["anchor_steps"],
        ctx["val_global_seg_idx"], device, batch_size=2048,
    )
    b_s5 = encode_all_segments(
        enc, v100_ff, v100_fo, ctx["ep_lengths"], ctx["seg_ep_ids"], ctx["anchor_steps"],
        ctx["s5_global_seg_idx"], device, batch_size=2048,
    )
    Z_val_op = extract_repr_array(b_val, "z_op")
    Z_val_res = extract_repr_array(b_val, "z_res")
    Z_val_full = extract_repr_array(b_val, "z_full")
    Z_s5_op = extract_repr_array(b_s5, "z_op")
    Z_s5_full = extract_repr_array(b_s5, "z_full")

    chain_spec = compute_spectral_and_collapse_stats(Z_val_op, device, b_tokens_fp16=b_val, repr_name="z_op")
    chain_geom, _ = compute_geometry_and_controls(Z_val_op, v100_kin, v100_pairs, device)
    chain_ret, _ = evaluate_retrieval_and_multiscale(Z_val_op, v100_kin, v100_pairs, device, save_top10=False)
    chain_probes_op = evaluate_linear_probes(Z_val_op, v100_kin, device, Z_s5=Z_s5_op, A10_s5=v100_a10_s5, seed=42)
    chain_probes_full = evaluate_linear_probes(Z_val_full, v100_kin, device, Z_s5=Z_s5_full, A10_s5=v100_a10_s5, seed=42)
    chain_geom_simple = _compute_geom_metrics(Z_val_op, device, seed=42)
    chain_geom_simple["z_op_rms"] = round(float(np.sqrt(np.mean(Z_val_op ** 2))), 4)
    chain_geom_simple["z_res_rms"] = round(float(np.sqrt(np.mean(Z_val_res ** 2))), 4)
    chain_geom_simple["z_res_energy_ratio"] = round(
        float(np.sum(Z_val_res ** 2) / max(np.sum(Z_val_full ** 2), 1e-12)), 4
    )

    # 2. Zero-Shot libero_unseen
    z_lu_f32, _ = encode_clips_from_arrays(
        enc, lu_ff, lu_fo, lu_el,
        np.asarray(lu_kin["ep_ids"], dtype=np.int64), np.asarray(lu_kin["seg_starts"], dtype=np.int64),
        device, batch_size=1024,
    )
    b_lu = torch.from_numpy(z_lu_f32).half()
    Z_lu_op = extract_repr_array(b_lu, "z_op")
    lu_spec = compute_spectral_and_collapse_stats(Z_lu_op, device, b_tokens_fp16=b_lu, repr_name="z_op")
    lu_geom, _ = compute_geometry_and_controls(Z_lu_op, lu_kin, lu_pairs, device)
    lu_ret, _ = evaluate_retrieval_and_multiscale(Z_lu_op, lu_kin, lu_pairs, device, save_top10=False)
    lu_probes_op = evaluate_linear_probes(Z_lu_op, lu_kin, device, seed=42)

    # 3. LIBERO Spatial Combination
    combo_e30_probes = eval_combination_probes(enc, device, seed=42)
    c_ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    c_fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    c_el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    Z_co4, V0_co = encode_clips_from_arrays(
        enc, c_ff, c_fo, c_el, combo_kin["ep_arr"], combo_kin["fr_arr"], device, batch_size=1024
    )
    Z_co_op = Z_co4[:, :, :OP_DIM].reshape(len(Z_co4), -1)
    Z_co_full = Z_co4.reshape(len(Z_co4), -1)
    combo_geom = _compute_geom_metrics(Z_co_op, device, seed=42)
    combo_ext = _eval_within_dataset_probes_and_retrieval(
        Z_co_op, Z_co_full,
        combo_kin["ep_arr"], combo_kin["tid_arr"], combo_kin["a7_seq"],
        combo_kin["obj_motion_12d"], combo_kin["obj_moved_flag"],
        combo_kin["grip_phase"], combo_kin["manip_stage"],
        device=device, seed=42,
    )

    # 4. RLBench-18
    rlb_e30_probes = eval_rlbench_complementary_probes(enc, device, cell="B_reuse", seed=42)
    r_ff = np.load(E30_RLBENCH_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    r_fo = np.load(E30_RLBENCH_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    r_el = np.load(E30_RLBENCH_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    Z_rl4, V0_rl = encode_clips_from_arrays(
        enc, r_ff, r_fo, r_el, rlb_kin["ep_arr"], rlb_kin["fr_arr"], device, batch_size=1024
    )
    Z_rl_op = Z_rl4[:, :, :OP_DIM].reshape(len(Z_rl4), -1)
    Z_rl_full = Z_rl4.reshape(len(Z_rl4), -1)
    rlb_geom = _compute_geom_metrics(Z_rl_op, device, seed=42)
    rlb_ext = _eval_within_dataset_probes_and_retrieval(
        Z_rl_op, Z_rl_full,
        rlb_kin["ep_arr"], rlb_kin["tid_arr"], rlb_kin["a7_seq"],
        rlb_kin["obj_motion_3d"], rlb_kin["active_contact_flag"],
        rlb_kin["grip_phase"], rlb_kin["manip_stage"],
        device=device, seed=42, var_arr=rlb_kin["var_arr"],
    )

    # 5. Cross-Dataset Retrieval (E36-exact + physically sign-aligned!)
    ch_ep = ctx["seg_ep_ids"][ctx["val_global_seg_idx"]].astype(np.int64)
    ch_fr = ctx["anchor_steps"][ctx["val_global_seg_idx"]].astype(np.int64)
    ch_a7 = np.asarray(v100_kin["a7"], dtype=np.float32)
    ch_gbin, ch_gph, ch_mst = _classify_kinematic_stage_and_grip(ch_a7[:, :, :3], ch_a7[:, :, 6])
    ch_v0 = np.asarray(v100_kin["v0_both_norm"], dtype=np.float32).reshape(len(Z_val_op), -1)

    rng_c = np.random.default_rng(35042)
    ch_sub_i = rng_c.choice(len(Z_val_op), size=min(2000, len(Z_val_op)), replace=False)
    co_sub_i = rng_c.choice(len(Z_co_op), size=min(2000, len(Z_co_op)), replace=False)
    rl_sub_i = rng_c.choice(len(Z_rl_op), size=min(2000, len(Z_rl_op)), replace=False)

    ch_rgb, ch_pad = _gather_clip_rgb_sample(v100_ff, v100_fo, ctx["ep_lengths"], ch_ep[ch_sub_i], ch_fr[ch_sub_i])
    co_rgb, co_pad = _gather_clip_rgb_sample(c_ff, c_fo, c_el, combo_kin["ep_arr"][co_sub_i], combo_kin["fr_arr"][co_sub_i])
    rl_rgb, rl_pad = _gather_clip_rgb_sample(r_ff, r_fo, r_el, rlb_kin["ep_arr"][rl_sub_i], rlb_kin["fr_arr"][rl_sub_i])

    ds_packs = {
        "chain": {
            "Z_op": Z_val_op[ch_sub_i], "Z_full": Z_val_full[ch_sub_i], "V0": ch_v0[ch_sub_i],
            "ep_id": ch_ep[ch_sub_i], "grip_bin": ch_gbin[ch_sub_i], "grip_phase": ch_gph[ch_sub_i],
            "manip_stage": ch_mst[ch_sub_i], "dz": ch_a7[ch_sub_i, :, 2].sum(axis=1),
            "clip_rgb": ch_rgb, "clip_pad": ch_pad,
        },
        "combination": {
            "Z_op": Z_co_op[co_sub_i], "Z_full": Z_co_full[co_sub_i], "V0": V0_co.reshape(len(Z_co_op), -1)[co_sub_i],
            "ep_id": combo_kin["ep_arr"][co_sub_i], "grip_bin": combo_kin["grip_bin"][co_sub_i],
            "grip_phase": combo_kin["grip_phase"][co_sub_i], "manip_stage": combo_kin["manip_stage"][co_sub_i],
            "dz": combo_kin["a7_seq"][co_sub_i, :, 2].sum(axis=1), "clip_rgb": co_rgb, "clip_pad": co_pad,
        },
        "rlbench": {
            "Z_op": Z_rl_op[rl_sub_i], "Z_full": Z_rl_full[rl_sub_i], "V0": V0_rl.reshape(len(Z_rl_op), -1)[rl_sub_i],
            "ep_id": rlb_kin["ep_arr"][rl_sub_i], "grip_bin": rlb_kin["grip_bin"][rl_sub_i],
            "grip_phase": rlb_kin["grip_phase"][rl_sub_i], "manip_stage": rlb_kin["manip_stage"][rl_sub_i],
            "dz": rlb_kin["a7_seq"][rl_sub_i, :, 2].sum(axis=1), "clip_rgb": rl_rgb, "clip_pad": rl_pad,
        },
    }
    cross_ds = _eval_cross_dataset_and_identity(ds_packs, wrapper, device, n_per_ds=2000, seed=42)
    cross_ds_sign_aligned = _eval_sign_aligned_cross_dataset(
        ds_packs, device,
        chain_a7=ch_a7, combo_a7=combo_kin["a7_seq"], rlb_a7=rlb_kin["a7_seq"],
        ch_sub_i=ch_sub_i, co_sub_i=co_sub_i, rl_sub_i=rl_sub_i,
    )

    # 6. DROID Held-Out Val & Latent Reuse Utility Alignment
    droid_eval = _eval_droid_val_and_utility_alignment(enc, full_model, device, n_eps=400)

    elapsed = round(time.monotonic() - t0, 1)
    res = {
        "encoder_name": name,
        "ckpt_path": str(ckpt_path),
        "elapsed_sec": elapsed,
        "chain_val_v100": {
            "geometry_simple": chain_geom_simple,
            "spectral": chain_spec,
            "geometry": chain_geom,
            "retrieval": chain_ret,
            "probes_zop": chain_probes_op,
            "probes_full": chain_probes_full,
        },
        "libero_unseen": {
            "spectral": lu_spec,
            "geometry": lu_geom,
            "retrieval": lu_ret,
            "probes_zop": lu_probes_op,
        },
        "combination": {
            "geometry_zop": combo_geom,
            "e30_probes": combo_e30_probes,
            "extended_3d_stage_retrieval": combo_ext,
        },
        "rlbench": {
            "geometry_zop": rlb_geom,
            "e30_probes": rlb_e30_probes,
            "extended_3d_stage_retrieval": rlb_ext,
        },
        "cross_dataset": cross_ds,
        "cross_dataset_sign_aligned": cross_ds_sign_aligned,
        "droid_val": droid_eval,
    }
    atomic_write_json(res, E37_REPR_DIR / f"repr_{name}.json")
    print(
        f"[E37 ReprEval DONE] {name} in {elapsed}s | "
        f"Chain xSc-mAP={chain_ret['retrieval']['cross_scene']['mAP_pct']:.2f}% "
        f"xObj-mAP={chain_ret['retrieval']['cross_object']['mAP_pct']:.2f}% "
        f"HN-AUROC={chain_geom['ratios_and_aurocs']['auroc_xscene_vs_samescene_raw']:.4f} "
        f"ActR2={chain_probes_op['action_probe']['disjoint_split_r2_all']:.4f} | "
        f"Pool-eRank={cross_ds['pooled_geometry_zop']['effective_rank']:.1f} "
        f"Aniso={cross_ds['pooled_geometry_zop']['anisotropy_raw']:.4f} "
        f"DS-ID={cross_ds['dataset_identity_probe_3way']['z_op_acc_pct']:.1f}% | "
        f"DROID L-R R@1={droid_eval['emergent_left_right_view_consistency']['lr_retrieval_r1_pct']:.1f}%",
        flush=True,
    )
    return res


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs", nargs="+", default=list(ALL_RUN_NAMES))
    p.add_argument("--include-stage1", action="store_true")
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    targets: List[Tuple[str, Path]] = []
    if args.ckpt is not None:
        targets.append((args.tag or args.ckpt.stem, args.ckpt))
    else:
        if args.include_stage1:
            s1_p = encoder_dir(RUN_FULL, args.seed) / "stage1_4000.pt"
            if s1_p.is_file():
                targets.append((f"{RUN_FULL}_stage1_4000_s{args.seed}", s1_p))
        for rn in args.runs:
            ck = encoder_ckpt(rn, args.seed)
            if ck.is_file():
                targets.append((f"{rn}_s{args.seed}", ck))
            else:
                print(f"[E37 ReprEval] Warning: missing {ck}, skipping.", flush=True)

    assert targets, "No checkpoints found to evaluate!"
    print("[E37 ReprEval] Loading shared offline evaluation caches...", flush=True)
    ctx = load_shared_segment_context()
    v100_ff = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    v100_fo = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    v100_kin = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
    v100_pairs = torch.load(E32_PAIRS_DIR / "val_v100_pairs.pt", map_location="cpu", weights_only=False)
    _, all_a10, _, _ = load_action_stats_and_all_actions(ctx)
    v100_a10_s5 = all_a10[ctx["s5_global_seg_idx"]].reshape(len(ctx["s5_global_seg_idx"]), -1).astype(np.float32)

    lu_dir = GEN_CACHE_DIR / "libero_unseen"
    lu_ff = np.load(lu_dir / "frame_features.npy", mmap_mode="r")
    lu_fo = np.load(lu_dir / "frame_offsets.npy", allow_pickle=False)
    lu_el = np.load(lu_dir / "ep_lengths.npy", allow_pickle=False)
    lu_kin = torch.load(E32_CACHE_DIR / "libero_unseen_kinematics.pt", map_location="cpu", weights_only=False)
    lu_pairs = torch.load(E32_PAIRS_DIR / "libero_unseen_pairs.pt", map_location="cpu", weights_only=False)

    combo_kin = _extract_combo_test_3d_kinematics()
    rlb_kin = _build_rlbench_eval_kinematics()

    summary: Dict[str, Any] = {}
    for tag, ckpt in targets:
        out_p = E37_REPR_DIR / f"repr_{tag}.json"
        if (not args.force) and out_p.is_file():
            print(f"[E37 ReprEval] Reusing cached {out_p}", flush=True)
            summary[tag] = json.loads(out_p.read_text())
            continue
        summary[tag] = evaluate_e37_checkpoint(
            tag, ckpt, device,
            ctx=ctx, v100_ff=v100_ff, v100_fo=v100_fo, v100_kin=v100_kin, v100_pairs=v100_pairs,
            v100_a10_s5=v100_a10_s5, lu_ff=lu_ff, lu_fo=lu_fo, lu_el=lu_el, lu_kin=lu_kin,
            lu_pairs=lu_pairs, combo_kin=combo_kin, rlb_kin=rlb_kin,
        )

    atomic_write_json(summary, E37_REPR_DIR / f"repr_eval_summary_s{args.seed}.json")
    print(f"\n[E37 ReprEval ALL DONE] -> {E37_REPR_DIR / f'repr_eval_summary_s{args.seed}.json'}", flush=True)


if __name__ == "__main__":
    main()
