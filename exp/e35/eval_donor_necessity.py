"""E35 Donor Necessity & Cross-Video Dependency Audit (Group A vs Group B).

Tests whether Group B (`Multi-Reuse-Dominant`, LAM-Free) genuinely depends on
other videos (donors) rather than collapsing to static scene (`v0`) shortcuts or
constant/null latents.

Evaluated on strictly held-out Val/Test clips across:
  - LIBERO Goal Chain (`val_v100`)
  - LIBERO Spatial Combination (Unseen-10)
  - RLBench-18 PerAct (Val+Test)
  - Pooled 3-Dataset (balanced across all 3 benchmarks, enabling Cross-Dataset Donor tests)

Conditions evaluated through `reuse_module.forward_pred(v0, z_input)`:
  1. Normal Donor (Learned `W_ij` Soft Top-16, strictly `ep_j != ep_i`)
  2. Normal Donor (Hard Top-1 Single Donor, strictly `ep_j != ep_i`)
  3. Anti-Scene Donor (Learned `W_ij` restricted to bottom 50% `v0` scene similarity)
  4. Strict Cross-Dataset Donor (Pooled only: donors restricted strictly to OTHER datasets!)
  5. Random / Shuffled Donor (5-draw deterministic average of random cross-ep donors)
  6. Null Donor — Zero (`z = 0`)
  7. Null Donor — Mean (`z = mean(z_pool)`)
  8. Reference: Self (`z_i`, never trained in Group B!)

Plus:
  - Retrieved Donor Behavioral Alignment (Action MSE, Direction Cosine, Stage Match vs Shuffled)
  - Counterfactual Anti-Scene Donor Intervention (`v_cf = v0_i + F(v0_i, z_j)` -> re-encode -> win rate!)
  - Routing Authenticity & Hubness (Gini, Effective Donors, 3x3 Cross-Dataset Routing Matrix)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_write_json
from e9 import DEFAULT_DENSE_CACHE_DIR
from e16.video_relations import compute_clip_state_change_targets
from e25.phase_a_retrieval import load_shared_segment_context
from e29.eval_representation import encode_clips_from_arrays
from e29.model import E29BehaviorModel
from e34 import (
    E30_COMBO_CACHE_DIR,
    E30_RLBENCH_CACHE_DIR,
    E32_CACHE_DIR,
)
from e34.eval_repr_multidata import (
    _build_rlbench_eval_kinematics,
    _classify_kinematic_stage_and_grip,
    _extract_combo_test_3d_kinematics,
    _gather_clip_rgb_sample,
)

from . import (
    E35_DONOR_DIR,
    E35_GROUPS,
    OP_DIM,
    encoder_ckpt,
    ensure_dirs,
)


def _gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64).clip(min=0.0))
    n = len(x)
    if n == 0 or x.sum() <= 1e-12:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1.0) / n)


@torch.inference_mode()
def _eval_forward_metrics(
    reuse_mod: torch.nn.Module,
    v0: torch.Tensor,
    dv_tgt: torch.Tensor,
    seg_valid: torch.Tensor,
    z_in: torch.Tensor,
    var_dv: float,
    batch_size: int = 256,
) -> Dict[str, float]:
    N = v0.shape[0]
    sq_err = 0.0
    n_elem = 0.0
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        pred, _ = reuse_mod.forward_pred(v0[s:e], z_in[s:e])
        w = seg_valid[s:e, :, None, None]
        sq_err += float(((pred.float() - dv_tgt[s:e]) * w).square().sum().item())
        n_elem += float(w.sum().item()) * 2.0 * 768.0
    mse = sq_err / max(n_elem, 1.0)
    r2 = 1.0 - mse / max(var_dv, 1e-12)
    return {"dv_mse": round(mse, 6), "dv_r2": round(r2, 4)}


@torch.inference_mode()
def _eval_pool_donor_necessity(
    model: torch.nn.Module,
    *,
    z_op: torch.Tensor,      # (N, 1536)
    clip_rgb: torch.Tensor,  # (N, 16, 2, 768)
    clip_pad: torch.Tensor,  # (N, 16)
    ep_ids: torch.Tensor,    # (N,)
    ds_ids: torch.Tensor,    # (N,)
    a7_seq: np.ndarray,      # (N, 16, 7)
    manip_stage: np.ndarray, # (N,)
    device: torch.device,
    is_pooled: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    reuse_mod = model.reuse_module
    assert reuse_mod is not None
    N = z_op.shape[0]
    tg = compute_clip_state_change_targets(clip_rgb, clip_pad, None)
    v0 = tg["v0"].float()
    dv_tgt = tg["delta_v_seg"].float()
    seg_valid = tg["seg_valid"].float()

    w_all = seg_valid[:, :, None, None]
    n_elem_all = float(w_all.sum().item()) * 2.0 * 768.0
    mean_dv = float((dv_tgt * w_all).sum().item()) / max(n_elem_all, 1.0)
    var_dv = max(float((dv_tgt.square() * w_all).sum().item()) / max(n_elem_all, 1.0) - mean_dv * mean_dv, 1e-12)

    valid_diff_ep = ep_ids[:, None] != ep_ids[None, :]

    # Scene similarity for anti-scene control
    v0_n = F.normalize(v0.reshape(N, -1), dim=-1, eps=1e-6)
    s_scene = v0_n @ v0_n.T

    # 1. Normal Donor (Learned W_ij Soft Top-16 & Hard Top-1)
    W_norm, z_norm_soft, _ = reuse_mod.compute_relation_weights(z_op, valid_diff_ep)
    top1_idx = W_norm.argmax(dim=-1)
    z_norm_top1 = z_op[top1_idx]

    res_norm_soft = _eval_forward_metrics(reuse_mod, v0, dv_tgt, seg_valid, z_norm_soft, var_dv)
    res_norm_top1 = _eval_forward_metrics(reuse_mod, v0, dv_tgt, seg_valid, z_norm_top1, var_dv)

    # 2. Anti-Scene Donor (bottom 50% v0 scene similarity, strictly diff ep)
    s_masked = s_scene.masked_fill(~valid_diff_ep, 2.0)
    med_scene = torch.quantile(s_scene[valid_diff_ep], 0.50)
    valid_anti = valid_diff_ep & (s_scene <= med_scene)
    empty_a = ~valid_anti.any(dim=1)
    if empty_a.any():
        valid_anti = torch.where(empty_a[:, None], valid_diff_ep, valid_anti)
    W_anti, z_anti_soft, _ = reuse_mod.compute_relation_weights(z_op, valid_anti)
    res_anti = _eval_forward_metrics(reuse_mod, v0, dv_tgt, seg_valid, z_anti_soft, var_dv)

    # 3. Random / Shuffled Donor (5 deterministic draws, strictly diff ep!)
    g_rng = torch.Generator(device=device)
    g_rng.manual_seed(seed + 3577)
    rand_mses, rand_r2s = [], []
    rand_top1_list: List[np.ndarray] = []
    valid_f = valid_diff_ep.float()
    probs_rnd = valid_f / valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    for _ in range(5):
        r_idx = torch.multinomial(probs_rnd, num_samples=1, generator=g_rng).squeeze(-1)
        rm = _eval_forward_metrics(reuse_mod, v0, dv_tgt, seg_valid, z_op[r_idx], var_dv)
        rand_mses.append(rm["dv_mse"])
        rand_r2s.append(rm["dv_r2"])
        rand_top1_list.append(r_idx.cpu().numpy())
    res_rand = {
        "dv_mse": round(float(np.mean(rand_mses)), 6),
        "dv_mse_std": round(float(np.std(rand_mses)), 6),
        "dv_r2": round(float(np.mean(rand_r2s)), 4),
        "dv_r2_std": round(float(np.std(rand_r2s)), 4),
    }

    # 4. Null Donors: Zero (z=0) & Mean (z=mean(z_op))
    z_zero = torch.zeros_like(z_op)
    z_mean = z_op.mean(dim=0, keepdim=True).expand_as(z_op)
    res_zero = _eval_forward_metrics(reuse_mod, v0, dv_tgt, seg_valid, z_zero, var_dv)
    res_mean = _eval_forward_metrics(reuse_mod, v0, dv_tgt, seg_valid, z_mean, var_dv)

    # 5. Reference: Self z_i
    res_self = _eval_forward_metrics(reuse_mod, v0, dv_tgt, seg_valid, z_op, var_dv)

    # Derived necessity indices
    def _err_red(base_mse: float, target_mse: float) -> float:
        return round(100.0 * (base_mse - target_mse) / max(base_mse, 1e-12), 2)

    span_mean = max(res_self["dv_r2"] - res_mean["dv_r2"], 1e-4)
    span_zero = max(res_self["dv_r2"] - res_zero["dv_r2"], 1e-4)
    necessity = {
        "err_reduction_normal_soft_vs_shuffled_pct": _err_red(res_rand["dv_mse"], res_norm_soft["dv_mse"]),
        "err_reduction_normal_top1_vs_shuffled_pct": _err_red(res_rand["dv_mse"], res_norm_top1["dv_mse"]),
        "err_reduction_normal_soft_vs_null_zero_pct": _err_red(res_zero["dv_mse"], res_norm_soft["dv_mse"]),
        "err_reduction_normal_soft_vs_null_mean_pct": _err_red(res_mean["dv_mse"], res_norm_soft["dv_mse"]),
        "r2_gain_normal_soft_vs_shuffled": round(res_norm_soft["dv_r2"] - res_rand["dv_r2"], 4),
        "r2_gain_normal_soft_vs_null_zero": round(res_norm_soft["dv_r2"] - res_zero["dv_r2"], 4),
        "r2_gain_normal_soft_vs_null_mean": round(res_norm_soft["dv_r2"] - res_mean["dv_r2"], 4),
        "dui_soft_vs_mean_pct": round(100.0 * (res_norm_soft["dv_r2"] - res_mean["dv_r2"]) / span_mean, 2),
        "dui_top1_vs_mean_pct": round(100.0 * (res_norm_top1["dv_r2"] - res_mean["dv_r2"]) / span_mean, 2),
        "dui_soft_vs_zero_pct": round(100.0 * (res_norm_soft["dv_r2"] - res_zero["dv_r2"]) / span_zero, 2),
    }

    # 6. Strict Cross-Dataset Donor & Within-Dataset Donor (only when pooled!)
    cross_ds_block: Dict[str, Any] = {}
    if is_pooled:
        valid_xds = valid_diff_ep & (ds_ids[:, None] != ds_ids[None, :])
        valid_wds = valid_diff_ep & (ds_ids[:, None] == ds_ids[None, :])
        W_xds, z_xds, _ = reuse_mod.compute_relation_weights(z_op, valid_xds)
        W_wds, z_wds, _ = reuse_mod.compute_relation_weights(z_op, valid_wds)
        res_xds = _eval_forward_metrics(reuse_mod, v0, dv_tgt, seg_valid, z_xds, var_dv)
        res_wds = _eval_forward_metrics(reuse_mod, v0, dv_tgt, seg_valid, z_wds, var_dv)
        # Shuffled cross-dataset donor
        px = valid_xds.float() / valid_xds.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        rx_mses, rx_r2s = [], []
        for _ in range(5):
            r_x = torch.multinomial(px, num_samples=1, generator=g_rng).squeeze(-1)
            rmx = _eval_forward_metrics(reuse_mod, v0, dv_tgt, seg_valid, z_op[r_x], var_dv)
            rx_mses.append(rmx["dv_mse"])
            rx_r2s.append(rmx["dv_r2"])
        res_xds_rnd = {"dv_mse": round(float(np.mean(rx_mses)), 6), "dv_r2": round(float(np.mean(rx_r2s)), 4)}

        # 3x3 cross-dataset donor routing matrix
        donor_mat = np.zeros((3, 3), dtype=np.float64)
        for qd in range(3):
            qm = ds_ids == qd
            for dd in range(3):
                dm = ds_ids == dd
                donor_mat[qd, dd] = float(W_norm[qm][:, dm].sum(dim=-1).mean().item())
        cross_ds_block = {
            "strict_cross_dataset_soft": res_xds,
            "strict_cross_dataset_shuffled": res_xds_rnd,
            "within_dataset_soft": res_wds,
            "err_reduction_strict_xds_vs_xds_shuffled_pct": _err_red(res_xds_rnd["dv_mse"], res_xds["dv_mse"]),
            "err_reduction_strict_xds_vs_null_mean_pct": _err_red(res_mean["dv_mse"], res_xds["dv_mse"]),
            "donor_routing_matrix_3x3": [[round(float(x), 4) for x in row] for row in donor_mat.tolist()],
            "cross_dataset_donor_weight_pct": round(100.0 * float(1.0 - np.trace(donor_mat) / 3.0), 2),
        }

    # 7. Behavioral Alignment of Retrieved Donors (vs Shuffled Donor)
    a7_f = a7_seq.reshape(N, -1).astype(np.float32)
    a_std = a7_f.std(axis=0, keepdims=True).clip(min=1e-4)
    a_z = (a7_f - a7_f.mean(axis=0, keepdims=True)) / a_std
    dpos = a7_seq[:, :, :3].sum(axis=1)
    dpos_n = dpos / np.maximum(np.linalg.norm(dpos, axis=-1, keepdims=True), 1e-6)
    dz_s = np.sign(dpos[:, 2])

    t1_np = top1_idx.cpu().numpy()
    W_np = W_norm.cpu().numpy()
    a_soft = W_np @ a_z

    act_mse_top1 = float(np.mean((a_z - a_z[t1_np]) ** 2))
    act_mse_soft = float(np.mean((a_z - a_soft) ** 2))
    act_mse_rnd = float(np.mean([np.mean((a_z - a_z[r]) ** 2) for r in rand_top1_list]))
    dir_cos_top1 = float(np.mean(np.sum(dpos_n * dpos_n[t1_np], axis=-1)))
    dir_cos_rnd = float(np.mean([np.mean(np.sum(dpos_n * dpos_n[r], axis=-1)) for r in rand_top1_list]))
    stage_top1 = float(np.mean(manip_stage == manip_stage[t1_np]))
    stage_rnd = float(np.mean([np.mean(manip_stage == manip_stage[r]) for r in rand_top1_list]))
    dz_top1 = float(np.mean(dz_s == dz_s[t1_np]))
    dz_rnd = float(np.mean([np.mean(dz_s == dz_s[r]) for r in rand_top1_list]))

    behav_align = {
        "top1_std_act_mse": round(act_mse_top1, 4),
        "soft_std_act_mse": round(act_mse_soft, 4),
        "shuffled_std_act_mse": round(act_mse_rnd, 4),
        "act_mse_reduction_top1_vs_shuffled_pct": _err_red(act_mse_rnd, act_mse_top1),
        "top1_dir_cos": round(dir_cos_top1, 4),
        "shuffled_dir_cos": round(dir_cos_rnd, 4),
        "top1_stage_match_pct": round(100.0 * stage_top1, 2),
        "shuffled_stage_match_pct": round(100.0 * stage_rnd, 2),
        "top1_dz_sign_match_pct": round(100.0 * dz_top1, 2),
        "shuffled_dz_sign_match_pct": round(100.0 * dz_rnd, 2),
    }

    # 8. Counterfactual Anti-Scene Donor Intervention
    n_cf = min(256, N)
    p_anti = valid_anti[:n_cf].float()
    p_anti = p_anti / p_anti.sum(dim=-1, keepdim=True).clamp_min(1.0)
    dj = torch.multinomial(p_anti, num_samples=1, generator=g_rng).squeeze(-1)
    v0_cf = v0[:n_cf]
    z_orig = z_op[:n_cf]
    z_don_cf = z_op[dj]
    dv_cf, _ = reuse_mod.forward_pred(v0_cf, z_don_cf)
    v_cf = v0_cf[:, None, :, :] + dv_cf.repeat_interleave(4, dim=1)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        b_cf = model.encode_local_behavior(v_cf.to(dtype=clip_rgb.dtype), None)
    z_cf = b_cf[:, :, :OP_DIM].float().reshape(n_cf, -1)
    cos_to_don = F.cosine_similarity(z_cf, z_don_cf, dim=-1)
    cos_to_orig = F.cosine_similarity(z_cf, z_orig, dim=-1)
    cf_diag = {
        "cos_cf_to_donor": round(float(cos_to_don.mean().item()), 4),
        "cos_cf_to_orig": round(float(cos_to_orig.mean().item()), 4),
        "selectivity_margin": round(float((cos_to_don - cos_to_orig).mean().item()), 4),
        "donor_adoption_win_rate_pct": round(100.0 * float((cos_to_don > cos_to_orig).float().mean().item()), 2),
    }

    # 9. Routing Geometry & Hubness
    col_w = W_norm.mean(dim=0).cpu().numpy()
    p_col = col_w / max(col_w.sum(), 1e-12)
    eff_donors = float(np.exp(-np.sum(p_col * np.log(np.clip(p_col, 1e-12, 1.0)))))
    w_ent = float(-(W_norm * W_norm.clamp_min(1e-8).log()).sum(dim=-1).mean().item())
    w_max = float(W_norm.max(dim=-1).values.mean().item())
    w_scene_cos = float((W_norm * s_scene).sum(dim=-1).mean().item())
    routing_stats = {
        "w_entropy": round(w_ent, 4),
        "w_max_mean": round(w_max, 4),
        "w_scene_cos": round(w_scene_cos, 4),
        "col_hub_gini": round(_gini(col_w), 4),
        "col_effective_donors": round(eff_donors, 1),
        "col_effective_donor_frac_pct": round(100.0 * eff_donors / max(N, 1), 2),
    }

    out = {
        "n_clips": int(N),
        "conditions": {
            "normal_donor_soft": res_norm_soft,
            "normal_donor_top1": res_norm_top1,
            "anti_scene_donor_soft": res_anti,
            "shuffled_donor": res_rand,
            "null_zero_donor": res_zero,
            "null_mean_donor": res_mean,
            "self_reference": res_self,
        },
        "necessity_summary": necessity,
        "behavioral_alignment": behav_align,
        "counterfactual_intervention": cf_diag,
        "routing_stats": routing_stats,
    }
    if cross_ds_block:
        out["cross_dataset_donor"] = cross_ds_block
    return out


def _load_e35_full_model(ckpt_path: Path, device: torch.device):
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    model = E29BehaviorModel(
        use_reuse=bool(cfg.get("use_reuse", True)),
        use_compat=bool(cfg.get("use_compat", False)),
        init_seed=int(cfg.get("seed", 42)),
        max_skew_alpha=float(cfg.get("max_skew_alpha", 0.06)),
        dropout=0.0,
    )
    model.load_state_dict(pl["model"], strict=True)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, pl


def evaluate_donor_necessity_for_model(
    tag: str,
    ckpt_path: Path,
    datasets_raw: Dict[str, Dict[str, Any]],
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    print(f"\n[E35 DonorNecessity] === Evaluating {tag} ({ckpt_path}) ===", flush=True)
    model, _ = _load_e35_full_model(ckpt_path, device)
    enc = model.local_encoder
    model.eval()

    encoded: Dict[str, Dict[str, Any]] = {}
    results: Dict[str, Any] = {"tag": tag, "ckpt_path": str(ckpt_path), "per_dataset": {}}

    for ds_idx, ds_name in enumerate(("chain", "combination", "rlbench")):
        raw = datasets_raw[ds_name]
        rgb_t = torch.from_numpy(raw["clip_rgb"]).to(device=device, dtype=torch.float32)
        pad_t = torch.from_numpy(raw["clip_pad"]).to(device=device, dtype=torch.bool)
        ep_t = torch.from_numpy(raw["ep_id"]).to(device=device, dtype=torch.long)
        ds_t = torch.full((len(rgb_t),), ds_idx, device=device, dtype=torch.long)

        z_l = []
        with torch.inference_mode():
            for s in range(0, len(rgb_t), 256):
                e = min(s + 256, len(rgb_t))
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    b = enc(rgb_t[s:e], clip_pad_mask=pad_t[s:e])
                z_l.append(b[:, :, :OP_DIM].float().reshape(e - s, -1))
        z_op = torch.cat(z_l, dim=0)

        encoded[ds_name] = {
            "z_op": z_op,
            "clip_rgb": rgb_t,
            "clip_pad": pad_t,
            "ep_ids": ep_t + ds_idx * 100_000,
            "ds_ids": ds_t,
            "a7_seq": raw["a7_seq"],
            "manip_stage": raw["manip_stage"],
        }

        ds_res = _eval_pool_donor_necessity(
            model,
            z_op=z_op,
            clip_rgb=rgb_t,
            clip_pad=pad_t,
            ep_ids=ep_t,
            ds_ids=ds_t,
            a7_seq=raw["a7_seq"],
            manip_stage=raw["manip_stage"],
            device=device,
            is_pooled=False,
            seed=seed + ds_idx,
        )
        results["per_dataset"][ds_name] = ds_res
        c = ds_res["conditions"]
        ns = ds_res["necessity_summary"]
        cf = ds_res["counterfactual_intervention"]
        print(
            f"  [{ds_name:11s}] NormSoft R2={c['normal_donor_soft']['dv_r2']:.4f} "
            f"Top1={c['normal_donor_top1']['dv_r2']:.4f} | "
            f"Shuf={c['shuffled_donor']['dv_r2']:.4f} NullZero={c['null_zero_donor']['dv_r2']:.4f} "
            f"NullMean={c['null_mean_donor']['dv_r2']:.4f} | Self={c['self_reference']['dv_r2']:.4f} | "
            f"DUI={ns['dui_soft_vs_mean_pct']:.1f}% ErrRed(vsShuf)={ns['err_reduction_normal_soft_vs_shuffled_pct']:+.1f}% "
            f"CFWin={cf['donor_adoption_win_rate_pct']:.1f}%",
            flush=True,
        )

    # Pooled 3-dataset evaluation (256 clips per dataset = 768 total)
    m_p = 256
    z_pool = torch.cat([encoded[n]["z_op"][:m_p] for n in ("chain", "combination", "rlbench")], dim=0)
    rgb_pool = torch.cat([encoded[n]["clip_rgb"][:m_p] for n in ("chain", "combination", "rlbench")], dim=0)
    pad_pool = torch.cat([encoded[n]["clip_pad"][:m_p] for n in ("chain", "combination", "rlbench")], dim=0)
    ep_pool = torch.cat([encoded[n]["ep_ids"][:m_p] for n in ("chain", "combination", "rlbench")], dim=0)
    ds_pool = torch.cat([encoded[n]["ds_ids"][:m_p] for n in ("chain", "combination", "rlbench")], dim=0)
    a7_pool = np.concatenate([encoded[n]["a7_seq"][:m_p] for n in ("chain", "combination", "rlbench")], axis=0)
    st_pool = np.concatenate([encoded[n]["manip_stage"][:m_p] for n in ("chain", "combination", "rlbench")], axis=0)

    pooled_res = _eval_pool_donor_necessity(
        model,
        z_op=z_pool,
        clip_rgb=rgb_pool,
        clip_pad=pad_pool,
        ep_ids=ep_pool,
        ds_ids=ds_pool,
        a7_seq=a7_pool,
        manip_stage=st_pool,
        device=device,
        is_pooled=True,
        seed=seed + 99,
    )
    results["pooled_3dataset"] = pooled_res
    results["elapsed_sec"] = round(time.monotonic() - t0, 1)

    cp = pooled_res["conditions"]
    xd = pooled_res["cross_dataset_donor"]
    print(
        f"  [POOLED 3-DS] NormSoft R2={cp['normal_donor_soft']['dv_r2']:.4f} "
        f"Shuf={cp['shuffled_donor']['dv_r2']:.4f} NullZero={cp['null_zero_donor']['dv_r2']:.4f} "
        f"NullMean={cp['null_mean_donor']['dv_r2']:.4f} | "
        f"StrictXDS R2={xd['strict_cross_dataset_soft']['dv_r2']:.4f} "
        f"(vs xds-shuf {xd['err_reduction_strict_xds_vs_xds_shuffled_pct']:+.1f}%) "
        f"xDS-W={xd['cross_dataset_donor_weight_pct']:.1f}%",
        flush=True,
    )
    atomic_write_json(results, E35_DONOR_DIR / f"donor_necessity_{tag}.json")
    return results


def load_heldout_clips_for_donor_audit(n_per_ds: int = 512, seed: int = 35042) -> Dict[str, Dict[str, Any]]:
    rng = np.random.default_rng(seed)

    # 1. Chain val_v100
    ctx = load_shared_segment_context()
    v100_ff = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    v100_fo = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    v100_kin = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
    ch_ep = ctx["seg_ep_ids"][ctx["val_global_seg_idx"]].astype(np.int64)
    ch_fr = ctx["anchor_steps"][ctx["val_global_seg_idx"]].astype(np.int64)
    ch_a7 = np.asarray(v100_kin["a7"], dtype=np.float32)
    _, _, ch_mst = _classify_kinematic_stage_and_grip(ch_a7[:, :, :3], ch_a7[:, :, 6])
    ch_i = rng.choice(len(ch_ep), size=min(n_per_ds, len(ch_ep)), replace=False)
    ch_rgb, ch_pad = _gather_clip_rgb_sample(v100_ff, v100_fo, ctx["ep_lengths"], ch_ep[ch_i], ch_fr[ch_i])

    # 2. Combination Unseen-10
    combo_kin = _extract_combo_test_3d_kinematics()
    c_ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    c_fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    c_el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    co_i = rng.choice(len(combo_kin["ep_arr"]), size=min(n_per_ds, len(combo_kin["ep_arr"])), replace=False)
    co_rgb, co_pad = _gather_clip_rgb_sample(c_ff, c_fo, c_el, combo_kin["ep_arr"][co_i], combo_kin["fr_arr"][co_i])

    # 3. RLBench-18 Val+Test
    rlb_kin = _build_rlbench_eval_kinematics()
    r_ff = np.load(E30_RLBENCH_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    r_fo = np.load(E30_RLBENCH_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    r_el = np.load(E30_RLBENCH_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    rl_i = rng.choice(len(rlb_kin["ep_arr"]), size=min(n_per_ds, len(rlb_kin["ep_arr"])), replace=False)
    rl_rgb, rl_pad = _gather_clip_rgb_sample(r_ff, r_fo, r_el, rlb_kin["ep_arr"][rl_i], rlb_kin["fr_arr"][rl_i])

    return {
        "chain": {
            "clip_rgb": ch_rgb,
            "clip_pad": ch_pad,
            "ep_id": ch_ep[ch_i],
            "a7_seq": ch_a7[ch_i],
            "manip_stage": ch_mst[ch_i],
        },
        "combination": {
            "clip_rgb": co_rgb,
            "clip_pad": co_pad,
            "ep_id": combo_kin["ep_arr"][co_i],
            "a7_seq": combo_kin["a7_seq"][co_i],
            "manip_stage": combo_kin["manip_stage"][co_i],
        },
        "rlbench": {
            "clip_rgb": rl_rgb,
            "clip_pad": rl_pad,
            "ep_id": rlb_kin["ep_arr"][rl_i],
            "a7_seq": rlb_kin["a7_seq"][rl_i],
            "manip_stage": rlb_kin["manip_stage"][rl_i],
        },
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", nargs="+", default=list(E35_GROUPS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-per-ds", type=int, default=512)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_ds = load_heldout_clips_for_donor_audit(n_per_ds=args.n_per_ds, seed=35042)

    summary: Dict[str, Any] = {}
    for g in args.groups:
        tag = f"{g}_s{args.seed}"
        out_p = E35_DONOR_DIR / f"donor_necessity_{tag}.json"
        if (not args.force) and out_p.is_file():
            print(f"[E35 DonorNecessity] Reusing cached {out_p}", flush=True)
            summary[tag] = json.loads(out_p.read_text())
            continue
        ckpt = encoder_ckpt(g, args.seed)
        assert ckpt.is_file(), f"Missing E35 encoder checkpoint: {ckpt}"
        summary[tag] = evaluate_donor_necessity_for_model(tag, ckpt, raw_ds, device, seed=args.seed)

    atomic_write_json(summary, E35_DONOR_DIR / f"donor_necessity_summary_s{args.seed}.json")
    print(f"\n[E35 DonorNecessity DONE] -> {E35_DONOR_DIR / f'donor_necessity_summary_s{args.seed}.json'}", flush=True)


if __name__ == "__main__":
    main()
