"""E19 Pillar 2: Deep Reuse Mechanism Diagnostics (Explaining A1 3.6% vs G2 98.6% Counterfactual Adoption).

Disentangles Representation Reusability (Encoder E) vs Predictor Execution Capability (F_psi)
vs Decoder Subspace Reliance (D_phi) vs Piecewise-Constant V_cf OOD Mismatch:

  1. Direct Latent Donor Intervention (Bypassing F_psi completely!):
       Swap z_op directly: b_swap = [z_op_donor, z_res_query] -> D_phi -> a_swap.
       Measures whether E's z_op is ALREADY directly reusable & scene-invariant!
  2. Subspace Ablation on Counterfactual Re-Encoding b_cf = E(v0_i + F_psi(v0_i, z_j)):
       Decodes ALL 5 combinations:
         (a) [z_op_cf, z_res_cf]   (standard CF adoption)
         (b) [z_op_cf, z_res_i]    (donor CF op + query res)
         (c) [z_op_cf, z_res_j]    (donor CF op + donor res)
         (d) [z_op_i,  z_res_cf]   (query op + CF res -> tests res leakage!)
         (e) [z_op_cf, z_res_mean] (donor CF op + mean res)
  3. Predictor Execution & Piecewise-Constant V_cf OOD Audit:
       - ||dv_cf|| / ||dv_gt||
       - cos(dv_cf, dv_i) vs cos(dv_cf, dv_j) (does F_psi output original scene's dv_i?)
       - Self piecewise-constant clip V_self_4seg = v0_i + repeat_4(dv_gt_i) -> E -> D_phi
         (does E break on 4-segment piecewise-constant clips when L_cycle was off?)
       - Sensitivity of E to v0 vs dv: E(v0_i + dv_gt_j) vs E(v0_j + dv_gt_j) (Oracle GT dv injection!)
  4. Causal Frozen-Encoder Post-Hoc Predictor Swap (4 Encoders x 3 Predictors):
       Freeze E in {A0_CompactLAM, A1_PureReuseMin, A2_URBE, G2_CVGeo} (ZERO updates to E!)
       Train fresh post-hoc F_probe(v0, z_op) for 3,000 steps under:
         (a) Probe-Base:      self + reuse (no cycle, like A1)
         (b) Probe-V0Drop:    v0 dropout p=0.5 (no cycle)
         (c) Probe-PredCycle: predictor-only L_cycle (E strictly frozen!)
       Measures CF action adoption, latent selectivity, z/v0 sensitivity, and W_top1 dv_R2!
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

from e5.actions import action_10d_to_7d
from e5.train import atomic_write_json, seed_everything
from e9 import DEFAULT_DENSE_CACHE_DIR, E5_CACHE_DIR
from e9.stage1_local_model import LocalBehaviorEncoder, load_frozen_e9_stage1_teacher
from e12.action_attributes import pairwise_cosine_sim
from e12.eval_suite import ValClipCache
from e14.common import ddim_decode_fixed_noise
from e16.video_relations import (
    ConditionalStateChangePredictor,
    RichPairedBatchSampler,
    VideoMotionLocalBank,
    compute_clip_state_change_targets,
)
from e17.exp1_relation_authenticity import _encode_any_ckpt, _load_reuse_module

from . import E18_OUTPUT_ROOT, OUTPUT_ROOT


def _adoption_stats(
    p_orig: np.ndarray, p_donor: np.ndarray, p_test: np.ndarray, a_orig: np.ndarray, a_donor: np.ndarray
) -> Dict[str, float]:
    mse_td = float(np.mean((p_test - a_donor) ** 2))
    mse_to = float(np.mean((p_test - a_orig) ** 2))
    mse_od = float(np.mean((p_orig - a_donor) ** 2))
    mse_do = float(np.mean((p_donor - a_donor) ** 2))
    adopt = (mse_od - mse_td) / max(mse_od - mse_do, 1e-8)
    per_td = np.mean((p_test - a_donor) ** 2, axis=(1, 2))
    per_to = np.mean((p_test - a_orig) ** 2, axis=(1, 2))
    win = float(np.mean(per_td < per_to))
    g_o = np.sign(a_orig[:, :, 9].mean(axis=1))
    g_d = np.sign(a_donor[:, :, 9].mean(axis=1))
    g_t = np.sign(p_test[:, :, 9].mean(axis=1))
    opp = (g_o * g_d) < 0
    grip_flip = float(np.mean(g_t[opp] == g_d[opp])) if opp.any() else float("nan")
    return {
        "mse10_vs_donor": mse_td,
        "mse10_vs_orig": mse_to,
        "adoption_ratio": float(adopt),
        "donor_win_rate": win,
        "grip_flip_acc": grip_flip,
    }


@torch.inference_mode()
def run_zero_training_mechanism_audit(
    models_spec: Dict[str, Dict[str, Any]],
    cache: ValClipCache,
    device: torch.device,
    *,
    n_eval: int = 1024,
    n_cf: int = 512,
) -> Dict[str, Any]:
    """Parts 1, 2, 3: Direct latent intervention, subspace ablation, predictor & piecewise-V_cf OOD audit."""
    N_all = len(cache.val_episodes)
    is_tail = np.array(
        [(int(cache.val_frames[i]) + 16) > int(cache.ep_lengths_np[int(cache.val_episodes[i])]) for i in range(N_all)],
        dtype=bool,
    )
    non_tail = np.flatnonzero(~is_tail)
    unique_t = np.unique(cache.val_task_ids[non_tail])
    rng = np.random.default_rng(1701)
    perm_t = rng.permutation(unique_t)
    tr_tasks = set(perm_t[: int(0.65 * len(perm_t))].tolist())
    vo_te_all = non_tail[np.array([int(cache.val_task_ids[i]) not in tr_tasks for i in non_tail])]
    sel = np.sort(rng.choice(vo_te_all, size=min(n_eval, len(vo_te_all)), replace=False))
    Ns = len(sel)

    cr_sel, cm_sel, a10_sel, _ = cache.gather(cache.val_episodes[sel], cache.val_frames[sel])
    cr_g = cr_sel.to(device=device, dtype=torch.float32)
    cm_g = cm_sel.to(device=device)
    a10_g = a10_sel.to(device=device, dtype=torch.float32)
    a10_f = a10_g.reshape(Ns, -1)
    tk_g = torch.from_numpy(cache.val_task_ids[sel]).to(device=device)

    tgts = compute_clip_state_change_targets(cr_g, cm_g, None)
    v0_g = tgts["v0"]
    dv_g = tgts["delta_v_seg"]
    S_scene = pairwise_cosine_sim(v0_g.reshape(Ns, -1))
    a10_sq = (a10_f ** 2).sum(dim=-1, keepdim=True)
    D_act_mse = (a10_sq + a10_sq.T - 2.0 * (a10_f @ a10_f.T)).clamp_min(0.0) / float(a10_f.shape[1])

    cross_task = tk_g[:, None] != tk_g[None, :]
    med_scene = torch.quantile(S_scene[cross_task], 0.50)
    anti_scene_ct = cross_task & (S_scene <= med_scene)

    # Opposite-action anti-scene donor index (exact same selection as E17 Exp 1!)
    dj = torch.argmax(D_act_mse[:n_cf].masked_fill(~anti_scene_ct[:n_cf], -1e9), dim=-1)
    dj_np = dj.cpu().numpy()
    a_orig_gt = a10_sel[:n_cf].numpy()
    a_donor_gt = a10_sel[dj_np].numpy()

    # Exact piecewise-constant 4-segment self clip & Oracle GT cross-scene dv injection clip
    v_self_4seg = v0_g[:n_cf, None, :, :] + dv_g[:n_cf].repeat_interleave(4, dim=1)
    v_gt_dv_inject = v0_g[:n_cf, None, :, :] + dv_g[dj].repeat_interleave(4, dim=1)
    # Full 16-frame GT delta injection (no piecewise-constant discretization!)
    dv16_j = cr_g[dj] - v0_g[dj, None, :, :]
    v_gt_16f_inject = v0_g[:n_cf, None, :, :] + dv16_j

    results: Dict[str, Any] = {}
    for key, info in models_spec.items():
        t0 = time.monotonic()
        enc_ckpt = Path(info["enc_ckpt"])
        dec_ckpt = Path(info["dec_ckpt"])
        op_dim = int(info.get("op_dim", 384))
        eval_op = min(op_dim, 384)
        if not enc_ckpt.is_file() or not dec_ckpt.is_file():
            print(f"[P2 Diag] Skip missing {key}", flush=True)
            continue

        lat4, payload = _encode_any_ckpt(enc_ckpt, cache, device)
        policy = load_frozen_e9_stage1_teacher(dec_ckpt, device=device)
        enc = policy.local_encoder
        rm, z_route_d, z_in_d, _ = _load_reuse_module(payload, device)

        b_all = lat4[sel]  # (Ns, 4, 768)
        b_i = b_all[:n_cf]
        b_j = b_all[dj_np]
        z_res_mean = b_all[:, :, eval_op:].mean(axis=0, keepdims=True)

        # --- PART 1: Direct Latent Donor Intervention (BYPASSING F_psi!) ---
        b_direct_op_swap = b_i.copy()
        b_direct_op_swap[:, :, :eval_op] = b_j[:, :, :eval_op]

        b_direct_op_meanres = b_i.copy()
        b_direct_op_meanres[:, :, :eval_op] = b_j[:, :, :eval_op]
        b_direct_op_meanres[:, :, eval_op:] = z_res_mean

        b_direct_res_swap = b_i.copy()
        b_direct_res_swap[:, :, eval_op:] = b_j[:, :, eval_op:]

        # --- PART 3a: Encoder sensitivity to piecewise-constant V_self_4seg & Oracle GT dv injection ---
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            b_self_4s = enc(v_self_4seg, None).float().cpu().numpy()
            b_gt_4s_inj = enc(v_gt_dv_inject, None).float().cpu().numpy()
            b_gt_16f_inj = enc(v_gt_16f_inject, None).float().cpu().numpy()

        def _cos_op(x: np.ndarray, y: np.ndarray) -> float:
            xf = x[:, :, :eval_op].reshape(len(x), -1)
            yf = y[:, :, :eval_op].reshape(len(y), -1)
            return float(np.mean(np.sum(xf * yf, axis=-1) / (np.linalg.norm(xf, axis=-1).clip(1e-6) * np.linalg.norm(yf, axis=-1).clip(1e-6))))

        to_decode = [
            b_i.reshape(n_cf, -1),
            b_j.reshape(n_cf, -1),
            b_direct_op_swap.reshape(n_cf, -1),
            b_direct_op_meanres.reshape(n_cf, -1),
            b_direct_res_swap.reshape(n_cf, -1),
            b_self_4s.reshape(n_cf, -1),
            b_gt_4s_inj.reshape(n_cf, -1),
            b_gt_16f_inj.reshape(n_cf, -1),
        ]

        pred_audit: Dict[str, Any] = {}
        cf_subspace_indices: Dict[str, int] = {}
        if rm is not None:
            if z_in_d == 4 * op_dim:
                z_in_all = torch.from_numpy(b_all[:, :, :op_dim]).to(device=device, dtype=torch.float32).reshape(Ns, -1)
            elif z_in_d == 4 * 768:
                z_in_all = torch.from_numpy(b_all).to(device=device, dtype=torch.float32).reshape(Ns, -1)
            else:
                d_tok = z_in_d // 4
                z_in_all = torch.from_numpy(b_all[:, :, :d_tok]).to(device=device, dtype=torch.float32).reshape(Ns, -1)

            dv_cf, _ = rm.forward_pred(v0_g[:n_cf], z_in_all[dj])
            dv_self_pred, _ = rm.forward_pred(v0_g[:n_cf], z_in_all[:n_cf])
            v_cf = v0_g[:n_cf, None, :, :] + dv_cf.repeat_interleave(4, dim=1)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                b_cf = enc(v_cf, None).float().cpu().numpy()

            # Predictor execution telemetry: does dv_cf follow dv_i (scene shortcut) or dv_j (donor motion)?
            dv_cf_f = dv_cf.reshape(n_cf, -1)
            dv_i_f = dv_g[:n_cf].reshape(n_cf, -1)
            dv_j_f = dv_g[dj].reshape(n_cf, -1)
            dv_sp_f = dv_self_pred.reshape(n_cf, -1)
            pred_audit = {
                "dv_cf_norm_ratio_vs_gt": float(dv_cf_f.norm(dim=-1).mean().item() / dv_i_f.norm(dim=-1).mean().clamp_min(1e-6).item()),
                "cos_dv_cf_to_orig_gt": float(F.cosine_similarity(dv_cf_f, dv_i_f, dim=-1).mean().item()),
                "cos_dv_cf_to_donor_gt": float(F.cosine_similarity(dv_cf_f, dv_j_f, dim=-1).mean().item()),
                "cos_dv_cf_to_self_pred": float(F.cosine_similarity(dv_cf_f, dv_sp_f, dim=-1).mean().item()),
                "l2_dv_cf_minus_self_pred_rel": float((dv_cf_f - dv_sp_f).norm(dim=-1).mean().item() / dv_sp_f.norm(dim=-1).mean().clamp_min(1e-6).item()),
                "cos_b_cf_op_to_donor": _cos_op(b_cf, b_j),
                "cos_b_cf_op_to_orig": _cos_op(b_cf, b_i),
            }

            # --- PART 2: Subspace Ablation on b_cf ---
            b_cf_op_ires = b_i.copy()
            b_cf_op_ires[:, :, :eval_op] = b_cf[:, :, :eval_op]

            b_cf_op_jres = b_j.copy()
            b_cf_op_jres[:, :, :eval_op] = b_cf[:, :, :eval_op]

            b_iop_cfres = b_i.copy()
            b_iop_cfres[:, :, eval_op:] = b_cf[:, :, eval_op:]

            b_cf_op_meanres = b_cf.copy()
            b_cf_op_meanres[:, :, eval_op:] = z_res_mean

            for tag, arr in [
                ("cf_full", b_cf),
                ("cf_op_plus_orig_res", b_cf_op_ires),
                ("cf_op_plus_donor_res", b_cf_op_jres),
                ("orig_op_plus_cf_res", b_iop_cfres),
                ("cf_op_plus_mean_res", b_cf_op_meanres),
            ]:
                cf_subspace_indices[tag] = len(to_decode)
                to_decode.append(arr.reshape(n_cf, -1))

        decoded = ddim_decode_fixed_noise(policy, to_decode, device, seed=12345, batch_size=512)
        p_orig, p_donor = decoded[0], decoded[1]

        rec: Dict[str, Any] = {
            "op_dim": eval_op,
            "direct_latent_intervention": {
                "swap_op_only": _adoption_stats(p_orig, p_donor, decoded[2], a_orig_gt, a_donor_gt),
                "swap_op_mean_res": _adoption_stats(p_orig, p_donor, decoded[3], a_orig_gt, a_donor_gt),
                "swap_res_only": _adoption_stats(p_orig, p_donor, decoded[4], a_orig_gt, a_donor_gt),
            },
            "encoder_piecewise_and_gt_dv_audit": {
                "self_4seg_cos_op_to_real": _cos_op(b_self_4s, b_i),
                "self_4seg_mse10_vs_orig": float(np.mean((decoded[5] - a_orig_gt) ** 2)),
                "self_real_mse10_vs_orig": float(np.mean((p_orig - a_orig_gt) ** 2)),
                "gt_4seg_dv_inject_cos_op_to_donor": _cos_op(b_gt_4s_inj, b_j),
                "gt_4seg_dv_inject_cos_op_to_orig": _cos_op(b_gt_4s_inj, b_i),
                "gt_4seg_dv_inject_action": _adoption_stats(p_orig, p_donor, decoded[6], a_orig_gt, a_donor_gt),
                "gt_16f_dv_inject_cos_op_to_donor": _cos_op(b_gt_16f_inj, b_j),
                "gt_16f_dv_inject_cos_op_to_orig": _cos_op(b_gt_16f_inj, b_i),
                "gt_16f_dv_inject_action": _adoption_stats(p_orig, p_donor, decoded[7], a_orig_gt, a_donor_gt),
            },
            "predictor_execution_audit": pred_audit,
            "cf_subspace_ablation": {
                tag: _adoption_stats(p_orig, p_donor, decoded[idx], a_orig_gt, a_donor_gt)
                for tag, idx in cf_subspace_indices.items()
            },
        }
        results[key] = rec
        d_op = rec["direct_latent_intervention"]["swap_op_only"]["adoption_ratio"] * 100
        d_rs = rec["direct_latent_intervention"]["swap_res_only"]["adoption_ratio"] * 100
        gt4 = rec["encoder_piecewise_and_gt_dv_audit"]["gt_4seg_dv_inject_action"]["adoption_ratio"] * 100
        gt16 = rec["encoder_piecewise_and_gt_dv_audit"]["gt_16f_dv_inject_action"]["adoption_ratio"] * 100
        cf_f = rec["cf_subspace_ablation"].get("cf_full", {}).get("adoption_ratio", float("nan")) * 100
        cf_oi = rec["cf_subspace_ablation"].get("cf_op_plus_orig_res", {}).get("adoption_ratio", float("nan")) * 100
        print(
            f"[P2 ZeroTrain:{key:26s}] DirectOpSwap={d_op:5.1f}% DirectResSwap={d_rs:5.1f}% | "
            f"GT_4seg_dv={gt4:5.1f}% GT_16f_dv={gt16:5.1f}% | CF_Full={cf_f:5.1f}% CF_Op+OrigRes={cf_oi:5.1f}% "
            f"({time.monotonic()-t0:.1f}s)",
            flush=True,
        )
    return results


def run_frozen_encoder_predictor_swap(
    encoder_specs: Dict[str, Dict[str, Any]],
    cache: ValClipCache,
    device: torch.device,
    *,
    steps: int = 3000,
    batch_size: int = 256,
    seed: int = 42,
) -> Dict[str, Any]:
    """Part 4: Causal 4x3 Matrix — Freeze Encoder E completely and train fresh F_probe(v0, z_op)
    under 3 regimes:
      - probe_base:      self + top16/top1 reuse (NO cycle, identical to A1)
      - probe_v0drop:    self + reuse + v0 dropout p=0.5 (NO cycle)
      - probe_predcycle: self + reuse + predictor-only L_cycle (E strictly frozen!)
    """
    bank = VideoMotionLocalBank(
        e5_cache_dir=E5_CACHE_DIR,
        dense_cache_dir=DEFAULT_DENSE_CACHE_DIR,
        motion_cache_dir=None,
        device=device,
        resident_on_device=True,
        seed=seed,
    )
    sampler = RichPairedBatchSampler(bank, within_ep_frac=0.5, seed=seed, include_actions=False)

    # Validation pool (exact same 1024 / 512 anti-scene opposite-action protocol!)
    N_all = len(cache.val_episodes)
    is_tail = np.array(
        [(int(cache.val_frames[i]) + 16) > int(cache.ep_lengths_np[int(cache.val_episodes[i])]) for i in range(N_all)],
        dtype=bool,
    )
    non_tail = np.flatnonzero(~is_tail)
    unique_t = np.unique(cache.val_task_ids[non_tail])
    rng = np.random.default_rng(1701)
    perm_t = rng.permutation(unique_t)
    tr_tasks = set(perm_t[: int(0.65 * len(perm_t))].tolist())
    vo_te_all = non_tail[np.array([int(cache.val_task_ids[i]) not in tr_tasks for i in non_tail])]
    sel = np.sort(rng.choice(vo_te_all, size=min(1024, len(vo_te_all)), replace=False))
    Ns = len(sel)
    n_cf = 512

    cr_sel, cm_sel, a10_sel, _ = cache.gather(cache.val_episodes[sel], cache.val_frames[sel])
    cr_g = cr_sel.to(device=device, dtype=torch.float32)
    cm_g = cm_sel.to(device=device)
    a10_f = a10_sel.to(device=device, dtype=torch.float32).reshape(Ns, -1)
    tk_g = torch.from_numpy(cache.val_task_ids[sel]).to(device=device)
    tgts_val = compute_clip_state_change_targets(cr_g, cm_g, None)
    v0_g, dv_g = tgts_val["v0"], tgts_val["delta_v_seg"]
    S_scene = pairwise_cosine_sim(v0_g.reshape(Ns, -1))
    a10_sq = (a10_f ** 2).sum(dim=-1, keepdim=True)
    D_act_mse = (a10_sq + a10_sq.T - 2.0 * (a10_f @ a10_f.T)).clamp_min(0.0) / float(a10_f.shape[1])
    cross_task = tk_g[:, None] != tk_g[None, :]
    med_scene = torch.quantile(S_scene[cross_task], 0.50)
    anti_scene_ct = cross_task & (S_scene <= med_scene)
    dj = torch.argmax(D_act_mse[:n_cf].masked_fill(~anti_scene_ct[:n_cf], -1e9), dim=-1)
    dj_np = dj.cpu().numpy()
    a_orig_gt = a10_sel[:n_cf].numpy()
    a_donor_gt = a10_sel[dj_np].numpy()

    from .models_e19 import ControlledReuseModule

    out: Dict[str, Any] = {}
    for enc_key, info in encoder_specs.items():
        enc_ckpt = Path(info["enc_ckpt"])
        dec_ckpt = Path(info["dec_ckpt"])
        if not enc_ckpt.is_file() or not dec_ckpt.is_file():
            continue
        policy = load_frozen_e9_stage1_teacher(dec_ckpt, device=device)
        enc = policy.local_encoder.eval()
        for p in enc.parameters():
            p.requires_grad_(False)

        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            b_val = enc(cr_g, clip_pad_mask=cm_g).float()
        z_val_op = b_val[:, :, :384].reshape(Ns, -1)
        b_val_np = b_val.cpu().numpy()
        p_orig, p_donor = ddim_decode_fixed_noise(
            policy, [b_val_np[:n_cf].reshape(n_cf, -1), b_val_np[dj_np].reshape(n_cf, -1)], device, seed=12345, batch_size=512
        )

        out[enc_key] = {}
        for probe_name, v0_drop, use_cyc in [
            ("probe_base", 0.0, False),
            ("probe_v0drop", 0.50, False),
            ("probe_predcycle", 0.0, True),
        ]:
            t0 = time.monotonic()
            seed_everything(seed)
            rm = ControlledReuseModule(
                z_route_dim=4 * 384,
                z_pred_dim=4 * 384,
                proj_dim=256,
                hidden_dim=1024,
                top_k_donors=16,
                top1_reuse_weight=0.40,
                pred_v0_dropout=v0_drop,
                cycle_stop_grad_encoder=True,
                cycle_weight=0.20,
            ).to(device)
            opt = torch.optim.AdamW(rm.parameters(), lr=5e-4, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

            def _batches():
                ep = 1
                while True:
                    yield from sampler.iter_batches(ep, batch_size)
                    ep += 1

            biter = _batches()
            rm.train()
            for st in range(1, steps + 1):
                batch = next(biter)
                assert batch["actions_10d"] is None
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    bt = enc(batch["clip_rgb"], clip_pad_mask=batch["clip_pad_mask"])
                z_op = bt[:, :, :384].detach()
                opt.zero_grad(set_to_none=True)
                loss, _ = rm.forward_loss(
                    z_op, z_op, batch["clip_rgb"], batch["clip_pad_mask"], batch["ep_ids"],
                    encoder_module=enc if use_cyc else None,
                    extract_pred_fn=(lambda b: b[:, :, :384]),
                    use_cycle=use_cyc and (st > 200),
                    use_equiv=False,
                    vic_weight=0.0,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
                opt.step()
                sched.step()

            # Evaluate trained F_probe on strictly frozen E!
            rm.eval()
            with torch.inference_mode():
                W, _, _ = rm.compute_relation_weights(z_val_op, cross_task)
                t1_idx = torch.argmax(W, dim=-1)
                dv_self, _ = rm.forward_pred(v0_g, z_val_op)
                dv_w1, _ = rm.forward_pred(v0_g, z_val_op[t1_idx])
                dv_var = dv_g.square().mean().clamp_min(1e-8)
                self_r2 = float(1.0 - (dv_self - dv_g).square().mean().item() / float(dv_var.item()))
                w1_r2 = float(1.0 - (dv_w1 - dv_g).square().mean().item() / float(dv_var.item()))

                # z/v0 sensitivity
                perm1 = torch.roll(torch.arange(Ns, device=device), shifts=1)
                p00, _ = rm.forward_pred(v0_g, z_val_op)
                p01, _ = rm.forward_pred(v0_g, z_val_op[perm1])
                p10, _ = rm.forward_pred(v0_g[perm1], z_val_op)
                zv0 = float((p00 - p01).reshape(Ns, -1).norm(dim=-1).mean().item() / max((p00 - p10).reshape(Ns, -1).norm(dim=-1).mean().item(), 1e-6))

                # Counterfactual action adoption
                dv_cf, _ = rm.forward_pred(v0_g[:n_cf], z_val_op[dj])
                v_cf = v0_g[:n_cf, None, :, :] + dv_cf.repeat_interleave(4, dim=1)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    b_cf = enc(v_cf, None).float()
                z_cf = b_cf[:, :, :384].reshape(n_cf, -1)
                cos_d = float(F.cosine_similarity(z_cf, z_val_op[dj], dim=-1).mean().item())
                cos_o = float(F.cosine_similarity(z_cf, z_val_op[:n_cf], dim=-1).mean().item())
                p_cf = ddim_decode_fixed_noise(policy, [b_cf.cpu().numpy().reshape(n_cf, -1)], device, seed=12345, batch_size=512)[0]
                act_st = _adoption_stats(p_orig, p_donor, p_cf, a_orig_gt, a_donor_gt)

            out[enc_key][probe_name] = {
                "self_dv_r2": self_r2,
                "w_top1_dv_r2": w1_r2,
                "z_to_v0_sens": zv0,
                "cf_cos_donor": cos_d,
                "cf_cos_orig": cos_o,
                "cf_margin": cos_d - cos_o,
                "cf_action": act_st,
                "elapsed_sec": round(time.monotonic() - t0, 1),
            }
            print(
                f"[P2 Swap:{enc_key:22s} x {probe_name:15s}] selfR2={self_r2:.3f} W1R2={w1_r2:.3f} "
                f"z/v0={zv0:.2f} | cosD={cos_d:.3f} cosO={cos_o:.3f} | CF_Adopt={act_st['adoption_ratio']*100:5.1f}% "
                f"gripF={act_st['grip_flip_acc']*100:5.1f}% ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT / "pillar2_mechanism")
    p.add_argument("--skip-swap", action="store_true")
    p.add_argument("--swap-steps", type=int, default=3000)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache = ValClipCache(seed=42)

    e18 = E18_OUTPUT_ROOT
    models_spec = {
        "a0_compact_lam_s42": {"enc_ckpt": e18 / "p1_a0_compact_lam_s42/last_ema.pt", "dec_ckpt": e18 / "p1_a0_compact_lam_s42_dec100/last_ema.pt", "op_dim": 384},
        "a1_pure_reuse_min_s42": {"enc_ckpt": e18 / "p1_a1_pure_reuse_min/last_ema.pt", "dec_ckpt": e18 / "p1_a1_pure_reuse_min_dec100/last_ema.pt", "op_dim": 384},
        "a1b_reuse_cycle": {"enc_ckpt": e18 / "p1_a1b_reuse_cycle/last_ema.pt", "dec_ckpt": e18 / "p1_a1b_reuse_cycle_dec100/last_ema.pt", "op_dim": 384},
        "a2_urbe_s42": {"enc_ckpt": e18 / "p1_a2_urbe_s42/last_ema.pt", "dec_ckpt": e18 / "p1_a2_urbe_s42_dec100/last_ema.pt", "op_dim": 384},
        "a3_no_opres_split": {"enc_ckpt": e18 / "p1_a3_no_opres_split/last_ema.pt", "dec_ckpt": e18 / "p1_a3_no_opres_split_dec100/last_ema.pt", "op_dim": 768},
        "a4_soft_reuse_only": {"enc_ckpt": e18 / "p1_a4_soft_reuse_only/last_ema.pt", "dec_ckpt": e18 / "p1_a4_soft_reuse_only_dec100/last_ema.pt", "op_dim": 384},
        "a5_nocompact_sharp": {"enc_ckpt": e18 / "p1_a5_nocompact_sharp/last_ema.pt", "dec_ckpt": e18 / "p1_a5_nocompact_sharp_dec100/last_ema.pt", "op_dim": 384},
        "g2_cvgeo_urbe_s42": {"enc_ckpt": e18 / "p2_g2_crossview_geo/last_ema.pt", "dec_ckpt": e18 / "p2_g2_crossview_geo_dec100/last_ema.pt", "op_dim": 384},
        "g3_indep_mot": {"enc_ckpt": e18 / "p2_g3_indep_mot_subspace/last_ema.pt", "dec_ckpt": e18 / "p2_g3_indep_mot_subspace_dec100/last_ema.pt", "op_dim": 256},
    }
    # Also include any completed E19 Pillar 2 fix checkpoints if present
    for name in ("p2_g2_min_nocycle", "p2_a1_sg_cycle", "p2_a1_v0drop", "p2_a1_light_nce_cycle"):
        ep = OUTPUT_ROOT / name / "last_ema.pt"
        dp = OUTPUT_ROOT / f"{name}_dec100" / "last_ema.pt"
        if ep.is_file() and dp.is_file():
            models_spec[name] = {"enc_ckpt": ep, "dec_ckpt": dp, "op_dim": 384}

    zero_train = run_zero_training_mechanism_audit(models_spec, cache, device)
    atomic_write_json(zero_train, args.out_dir / "zero_train_mechanism_audit.json")

    if not args.skip_swap:
        swap_specs = {
            k: models_spec[k]
            for k in ("a0_compact_lam_s42", "a1_pure_reuse_min_s42", "a2_urbe_s42", "g2_cvgeo_urbe_s42")
            if k in models_spec
        }
        swap_res = run_frozen_encoder_predictor_swap(swap_specs, cache, device, steps=args.swap_steps)
        atomic_write_json(swap_res, args.out_dir / "frozen_encoder_predictor_swap.json")


if __name__ == "__main__":
    main()
