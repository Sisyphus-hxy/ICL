"""E28 Comprehensive Readout Diagnostics & Core Inequality Verification.

Evaluates any `ExperienceConditionedPolicy` on `n=4,096` Val queries (plus `n=1,024`
E24-aligned slice) with exact deterministic DDIM noise (`val_seed=12345`), measuring:
  1. Action Cross-MSE10 (4k & 1k) and Gripper Sign Accuracy.
  2. Per-Phase Errors (`open_hold`, `grasp_transition`, `closed_hold`, `release_transition`).
  3. Core Inequality on the SAME model:
       L(Demo + Correct Memory) < L(Demo Only) < L(Demo + Wrong Memory)
     testing three Wrong-Memory types: Random V100, Hard-Negative Top-128, and Wrong-Demo Memory.
  4. Memory Attention Weight (`1 - attn_null`), State Gate (`gate_val`), Effective Gate,
     and State-Selectivity (Grasp/Release vs Hold, Wrong-Memory suppression).
  5. Independent Demo vs Memory Contribution (`Demo Only`, `Memory Only`, `Neither`, `Demo+Memory`)
     and Action Prediction Difference before/after masking Memory (`||a(D+M) - a(D)||`,
     `||Δc_exp|| / ||c_demo||`, Win Rate).
  6. Multi-Experience Usage (`eff_num_exp`, `rank_attn_dist`).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from e5.actions import action_10d_to_7d
from e21 import ACTION_DIM_10D, ACTION_HORIZON
from e24_c.audit_and_diagnostics import GRIP_PHASES, classify_gripper_phase
from e25.phase_b_eval import _paired_bootstrap_diff

from .data import E28ExperienceBank
from .policy import ExperienceConditionedPolicy


@torch.inference_mode()
def evaluate_e28_readout(
    *,
    policy: ExperienceConditionedPolicy,
    exp_bank: E28ExperienceBank,
    table_key: str,
    top_r: int = 4,
    n_samples: int = 4096,
    batch_size: int = 256,
    val_seed: int = 12345,
    run_full_counterfactuals: bool = True,
    custom_exp_gatherer: Optional[
        Callable[[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor], Dict[str, Optional[torch.Tensor]]]
    ] = None,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Evaluate `ExperienceConditionedPolicy` with full Readout & Counterfactual diagnostics.

    `custom_exp_gatherer`, if provided, overrides `table_key` for the primary (Correct Memory)
    branch — used by Scheme C (Query-Conditioned Retrieval). Signature:
      (q_eps, q_frs, d_eps, h_q, pad_mask) -> dict with keys b_exp, v0_exp, exp_scores, a10_exp, inter_exp
    """
    policy.eval()
    bank = exp_bank.bank
    device = exp_bank.device
    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16)

    need_b = policy.token_module is not None
    need_ap = policy.action_prior_module is not None

    valid_idx = np.flatnonzero(bank.val_valid_cross_mask)
    n_val = min(int(n_samples), len(valid_idx))
    valid_idx = valid_idx[:n_val]
    q_eps = bank.val_episodes[valid_idx]
    q_frs = bank.val_frames[valid_idx]
    d_cross = bank.val_cross_a[valid_idx]
    d_wrong = bank.val_wrong_demos[valid_idx]

    gen = torch.Generator(device="cpu").manual_seed(val_seed)
    all_init_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)

    # Storage buffers
    pred_correct: List[np.ndarray] = []
    pred_demo_only: List[np.ndarray] = []
    pred_wrong_rand: List[np.ndarray] = []
    pred_wrong_hn: List[np.ndarray] = []
    pred_wrong_demomem: List[np.ndarray] = []
    pred_mem_only: List[np.ndarray] = []
    pred_neither: List[np.ndarray] = []
    pred_wrong_demo: List[np.ndarray] = []
    gts: List[np.ndarray] = []

    mem_w_correct: List[np.ndarray] = []
    gate_correct: List[np.ndarray] = []
    eff_exp_correct: List[np.ndarray] = []
    rank_dist_correct: List[np.ndarray] = []
    rel_cond_correct: List[np.ndarray] = []

    mem_w_rand: List[np.ndarray] = []
    gate_rand: List[np.ndarray] = []
    mem_w_hn: List[np.ndarray] = []
    gate_hn: List[np.ndarray] = []
    mem_w_wdm: List[np.ndarray] = []
    gate_wdm: List[np.ndarray] = []

    for s in range(0, n_val, batch_size):
        e = min(s + batch_size, n_val)
        qe, qf, dc, dw = q_eps[s:e], q_frs[s:e], d_cross[s:e], d_wrong[s:e]
        z0 = all_init_noise[s:e].to(device, non_blocking=True)

        bc = bank._gather_batch(qe, qf, dc, include_query_clip=False)
        M_max = bc["h_mem"].shape[1]
        pad_c = bc["mem_pad_mask"]

        if custom_exp_gatherer is not None:
            exp_c = custom_exp_gatherer(qe, qf, dc, bc["h_q"], pad_c)
        else:
            exp_c = exp_bank.gather_experience(
                dc, M_max, pad_c, table_key, top_r,
                need_b=need_b, need_v0=True, need_action_prior=need_ap,
            )

        with amp_ctx:
            # Precompute intact Demo once per batch for fast counterfactual sweeps!
            pre_demo = policy.base.precompute_demo(bc["h_mem"], bc["b_mem"], mem_pad_mask=pad_c)

            # 1. Demo + Correct Memory
            out_c = policy.predict_action(
                h_q=bc["h_q"], h_mem=bc["h_mem"], b_mem=bc["b_mem"], mem_pad_mask=pad_c,
                precomputed_demo=pre_demo, init_noise=z0, no_demo=False, no_memory=False,
                **exp_c,
            )
            # 2. Demo Only (Masking Memory cleanly!)
            out_d = policy.predict_action(
                h_q=bc["h_q"], h_mem=bc["h_mem"], b_mem=bc["b_mem"], mem_pad_mask=pad_c,
                precomputed_demo=pre_demo, init_noise=z0, no_demo=False, no_memory=True,
            )

            pred_correct.append(out_c["actions_10d"].float().cpu().numpy())
            pred_demo_only.append(out_d["actions_10d"].float().cpu().numpy())
            gts.append(bc["actions_10d"].float().cpu().numpy())

            mem_w_correct.append(out_c["mem_attn_weight"].float().cpu().numpy())
            gate_correct.append(out_c["gate_val"].float().cpu().numpy())
            eff_exp_correct.append(out_c["eff_num_exp"].float().cpu().numpy())
            rel_cond_correct.append(out_c["rel_cond_delta"].float().cpu().numpy())
            if out_c["rank_attn_dist"] is not None:
                rank_dist_correct.append(out_c["rank_attn_dist"].float().cpu().numpy())

            if run_full_counterfactuals:
                # 3a. Demo + Wrong Memory (Random V100)
                exp_rand = exp_bank.gather_experience(
                    dc, M_max, pad_c, "random_v100", top_r,
                    need_b=need_b, need_v0=True, need_action_prior=need_ap,
                )
                out_wr = policy.predict_action(
                    h_q=bc["h_q"], h_mem=bc["h_mem"], b_mem=bc["b_mem"], mem_pad_mask=pad_c,
                    precomputed_demo=pre_demo, init_noise=z0, no_demo=False, no_memory=False,
                    **exp_rand,
                )
                pred_wrong_rand.append(out_wr["actions_10d"].float().cpu().numpy())
                mem_w_rand.append(out_wr["mem_attn_weight"].float().cpu().numpy())
                gate_rand.append(out_wr["gate_val"].float().cpu().numpy())

                # 3b. Demo + Wrong Memory (Adversarial Hard-Negative Top-128)
                exp_hn = exp_bank.gather_experience(
                    dc, M_max, pad_c, "hard_neg_top128", top_r,
                    need_b=need_b, need_v0=True, need_action_prior=need_ap,
                )
                out_whn = policy.predict_action(
                    h_q=bc["h_q"], h_mem=bc["h_mem"], b_mem=bc["b_mem"], mem_pad_mask=pad_c,
                    precomputed_demo=pre_demo, init_noise=z0, no_demo=False, no_memory=False,
                    **exp_hn,
                )
                pred_wrong_hn.append(out_whn["actions_10d"].float().cpu().numpy())
                mem_w_hn.append(out_whn["mem_attn_weight"].float().cpu().numpy())
                gate_hn.append(out_whn["gate_val"].float().cpu().numpy())

                # 3c. Demo + Wrong-Task Demo's Memory (intact Demo is CORRECT, only Memory is from wrong task!)
                exp_wdm = exp_bank.gather_experience(
                    dw, M_max, pad_c, table_key if table_key in exp_bank.tables else "e27_full", top_r,
                    need_b=need_b, need_v0=True, need_action_prior=need_ap,
                )
                out_wdm = policy.predict_action(
                    h_q=bc["h_q"], h_mem=bc["h_mem"], b_mem=bc["b_mem"], mem_pad_mask=pad_c,
                    precomputed_demo=pre_demo, init_noise=z0, no_demo=False, no_memory=False,
                    **exp_wdm,
                )
                pred_wrong_demomem.append(out_wdm["actions_10d"].float().cpu().numpy())
                mem_w_wdm.append(out_wdm["mem_attn_weight"].float().cpu().numpy())
                gate_wdm.append(out_wdm["gate_val"].float().cpu().numpy())

                # 4. Independent Contribution: Memory-Only (no_demo=True, Memory ON) vs Neither (no_demo=True, no_memory=True)
                out_mo = policy.predict_action(
                    h_q=bc["h_q"], h_mem=bc["h_mem"], b_mem=bc["b_mem"], mem_pad_mask=pad_c,
                    init_noise=z0, no_demo=True, no_memory=False,
                    **exp_c,
                )
                out_ni = policy.predict_action(
                    h_q=bc["h_q"], h_mem=bc["h_mem"], b_mem=bc["b_mem"], mem_pad_mask=pad_c,
                    init_noise=z0, no_demo=True, no_memory=True,
                )
                pred_mem_only.append(out_mo["actions_10d"].float().cpu().numpy())
                pred_neither.append(out_ni["actions_10d"].float().cpu().numpy())

                # 5. Wrong Demo + Wrong Demo's Memory (standard E24 wrong_demo_ratio)
                bw = bank._gather_batch(qe, qf, dw, include_query_clip=False)
                exp_w = exp_bank.gather_experience(
                    dw, bw["h_mem"].shape[1], bw["mem_pad_mask"],
                    table_key if table_key in exp_bank.tables else "e27_full", top_r,
                    need_b=need_b, need_v0=True, need_action_prior=need_ap,
                )
                out_wd = policy.predict_action(
                    h_q=bw["h_q"], h_mem=bw["h_mem"], b_mem=bw["b_mem"], mem_pad_mask=bw["mem_pad_mask"],
                    init_noise=z0, no_demo=False, no_memory=False,
                    **exp_w,
                )
                pred_wrong_demo.append(out_wd["actions_10d"].float().cpu().numpy())

    gt_arr = np.concatenate(gts, axis=0)
    pc_arr = np.concatenate(pred_correct, axis=0)
    pd_arr = np.concatenate(pred_demo_only, axis=0)

    mse_c = np.mean((pc_arr - gt_arr) ** 2, axis=(1, 2)).astype(np.float64)
    mse_d = np.mean((pd_arr - gt_arr) ** 2, axis=(1, 2)).astype(np.float64)
    grip_c = np.mean((pc_arr[..., -1] > 0.0) == (gt_arr[..., -1] > 0.0), axis=1).astype(np.float64)
    grip_d = np.mean((pd_arr[..., -1] > 0.0) == (gt_arr[..., -1] > 0.0), axis=1).astype(np.float64)

    # Action prediction difference before vs after masking Memory
    diff_mask = pc_arr - pd_arr
    mask_l2 = np.sqrt(np.mean(diff_mask ** 2, axis=(1, 2))).astype(np.float64)  # RMS per-dim diff
    mask_mae = np.mean(np.abs(diff_mask), axis=(1, 2)).astype(np.float64)
    mask_pos_mae = np.mean(np.abs(diff_mask[..., :3]), axis=(1, 2)).astype(np.float64)
    mask_grip_mae = np.mean(np.abs(diff_mask[..., -1]), axis=1).astype(np.float64)
    help_win_rate = float(np.mean(mse_c < mse_d))

    mw_c = np.concatenate(mem_w_correct, axis=0)
    gv_c = np.concatenate(gate_correct, axis=0)
    eff_c = np.concatenate(eff_exp_correct, axis=0)
    rc_c = np.concatenate(rel_cond_correct, axis=0)
    eg_c = mw_c * gv_c

    # Per-phase breakdown (open_hold, grasp_transition, closed_hold, release_transition)
    gt_a7 = action_10d_to_7d(torch.from_numpy(gt_arr)).numpy()
    phases = classify_gripper_phase(gt_a7[:, :, 6])
    phase_breakdown: Dict[str, Any] = {}
    for pid, pname in enumerate(GRIP_PHASES[:4]):
        m = phases == pid
        if m.any():
            phase_breakdown[pname] = {
                "count": int(m.sum()),
                "cross_mse10": round(float(mse_c[m].mean()), 6),
                "demo_only_mse10": round(float(mse_d[m].mean()), 6),
                "delta_vs_demo_only": round(float((mse_c[m] - mse_d[m]).mean()), 6),
                "grip_acc_pct": round(100.0 * float(grip_c[m].mean()), 2),
                "mem_attn_weight_pct": round(100.0 * float(mw_c[m].mean()), 2),
                "gate_val": round(float(gv_c[m].mean()), 4),
                "eff_gate": round(float(eg_c[m].mean()), 4),
                "mask_action_mae": round(float(mask_mae[m].mean()), 5),
                "eff_num_exp": round(float(eff_c[m].mean()), 2),
            }

    # Transition (Grasp + Release) vs Hold state-selectivity gap
    is_trans = (phases == 1) | (phases == 3)
    is_hold = (phases == 0) | (phases == 2)
    trans_selectivity = {
        "trans_mem_attn_pct": round(100.0 * float(mw_c[is_trans].mean()), 2) if is_trans.any() else 0.0,
        "hold_mem_attn_pct": round(100.0 * float(mw_c[is_hold].mean()), 2) if is_hold.any() else 0.0,
        "trans_eff_gate": round(float(eg_c[is_trans].mean()), 4) if is_trans.any() else 0.0,
        "hold_eff_gate": round(float(eg_c[is_hold].mean()), 4) if is_hold.any() else 0.0,
        "trans_delta_mse10": round(float((mse_c[is_trans] - mse_d[is_trans]).mean()), 6) if is_trans.any() else 0.0,
        "hold_delta_mse10": round(float((mse_c[is_hold] - mse_d[is_hold]).mean()), 6) if is_hold.any() else 0.0,
    }

    boot_correct_vs_demo = _paired_bootstrap_diff(mse_d, mse_c, n_boot=2000, seed=28042)

    out: Dict[str, Any] = {
        "n_samples": int(n_val),
        "table_key": str(table_key),
        "top_r": int(top_r),
        "cross_mse10": round(float(mse_c.mean()), 6),
        "cross_mse10_1024": round(float(mse_c[:1024].mean()), 6),
        "demo_only_mse10": round(float(mse_d.mean()), 6),
        "demo_only_mse10_1024": round(float(mse_d[:1024].mean()), 6),
        "delta_correct_vs_demo_only": boot_correct_vs_demo,
        "cross_grip_acc_pct": round(100.0 * float(grip_c.mean()), 2),
        "demo_only_grip_acc_pct": round(100.0 * float(grip_d.mean()), 2),
        "mem_attn_weight_pct": round(100.0 * float(mw_c.mean()), 2),
        "gate_val": round(float(gv_c.mean()), 4),
        "eff_gate": round(float(eg_c.mean()), 4),
        "eff_num_exp": round(float(eff_c.mean()), 2),
        "rank_attn_dist": [round(float(x), 4) for x in np.concatenate(rank_dist_correct, axis=0).mean(axis=0).tolist()]
        if rank_dist_correct
        else [],
        "rel_cond_delta_pct": round(100.0 * float(rc_c.mean()), 2),
        "mask_action_rms": round(float(mask_l2.mean()), 5),
        "mask_action_mae": round(float(mask_mae.mean()), 5),
        "mask_pos_mae": round(float(mask_pos_mae.mean()), 5),
        "mask_grip_mae": round(float(mask_grip_mae.mean()), 5),
        "help_win_rate_pct": round(100.0 * help_win_rate, 2),
        "phase_breakdown": phase_breakdown,
        "state_selectivity": trans_selectivity,
    }

    per_sample: Dict[str, np.ndarray] = {
        "per_sample_mse10": mse_c,
        "per_sample_demo_only_mse10": mse_d,
        "per_sample_grip": grip_c,
        "per_sample_mem_w": mw_c,
        "per_sample_gate": gv_c,
        "per_sample_eff_exp": eff_c,
        "per_sample_mask_mae": mask_mae,
        "phases": phases,
    }

    if run_full_counterfactuals:
        pwr_arr = np.concatenate(pred_wrong_rand, axis=0)
        pwh_arr = np.concatenate(pred_wrong_hn, axis=0)
        pwdm_arr = np.concatenate(pred_wrong_demomem, axis=0)
        pmo_arr = np.concatenate(pred_mem_only, axis=0)
        pni_arr = np.concatenate(pred_neither, axis=0)
        pwd_arr = np.concatenate(pred_wrong_demo, axis=0)

        mse_wr = np.mean((pwr_arr - gt_arr) ** 2, axis=(1, 2)).astype(np.float64)
        mse_wh = np.mean((pwh_arr - gt_arr) ** 2, axis=(1, 2)).astype(np.float64)
        mse_wdm = np.mean((pwdm_arr - gt_arr) ** 2, axis=(1, 2)).astype(np.float64)
        mse_mo = np.mean((pmo_arr - gt_arr) ** 2, axis=(1, 2)).astype(np.float64)
        mse_ni = np.mean((pni_arr - gt_arr) ** 2, axis=(1, 2)).astype(np.float64)
        mse_wd = np.mean((pwd_arr - gt_arr) ** 2, axis=(1, 2)).astype(np.float64)

        b_wr_vs_d = _paired_bootstrap_diff(mse_d, mse_wr, n_boot=2000, seed=28042)
        b_wh_vs_d = _paired_bootstrap_diff(mse_d, mse_wh, n_boot=2000, seed=28042)
        b_wdm_vs_d = _paired_bootstrap_diff(mse_d, mse_wdm, n_boot=2000, seed=28042)
        b_wr_vs_c = _paired_bootstrap_diff(mse_c, mse_wr, n_boot=2000, seed=28042)
        b_wh_vs_c = _paired_bootstrap_diff(mse_c, mse_wh, n_boot=2000, seed=28042)
        b_wdm_vs_c = _paired_bootstrap_diff(mse_c, mse_wdm, n_boot=2000, seed=28042)
        b_mo_vs_ni = _paired_bootstrap_diff(mse_ni, mse_mo, n_boot=2000, seed=28042)

        mw_r = np.concatenate(mem_w_rand, axis=0)
        gv_r = np.concatenate(gate_rand, axis=0)
        mw_h = np.concatenate(mem_w_hn, axis=0)
        gv_h = np.concatenate(gate_hn, axis=0)
        mw_dm = np.concatenate(mem_w_wdm, axis=0)
        gv_dm = np.concatenate(gate_wdm, axis=0)

        ineq_rand = (float(mse_c.mean()) < float(mse_d.mean())) and (float(mse_d.mean()) < float(mse_wr.mean()))
        ineq_hn = (float(mse_c.mean()) < float(mse_d.mean())) and (float(mse_d.mean()) < float(mse_wh.mean()))
        ineq_wdm = (float(mse_c.mean()) < float(mse_d.mean())) and (float(mse_d.mean()) < float(mse_wdm.mean()))

        out["counterfactuals"] = {
            "wrong_mem_random_mse10": round(float(mse_wr.mean()), 6),
            "wrong_mem_hardneg_mse10": round(float(mse_wh.mean()), 6),
            "wrong_mem_wrongdemo_mse10": round(float(mse_wdm.mean()), 6),
            "mem_only_mse10": round(float(mse_mo.mean()), 6),
            "neither_mse10": round(float(mse_ni.mean()), 6),
            "wrong_demo_full_mse10": round(float(mse_wd.mean()), 6),
            "wrong_demo_ratio": round(float(mse_wd.mean()) / max(float(mse_c.mean()), 1e-8), 4),
            "no_demo_ratio": round(float(mse_ni.mean()) / max(float(mse_c.mean()), 1e-8), 4),
            "delta_wrong_rand_vs_demo_only": b_wr_vs_d,
            "delta_wrong_hn_vs_demo_only": b_wh_vs_d,
            "delta_wrong_demomem_vs_demo_only": b_wdm_vs_d,
            "delta_wrong_rand_vs_correct": b_wr_vs_c,
            "delta_wrong_hn_vs_correct": b_wh_vs_c,
            "delta_wrong_demomem_vs_correct": b_wdm_vs_c,
            "delta_mem_only_vs_neither": b_mo_vs_ni,
            "inequality_holds_random": bool(ineq_rand),
            "inequality_holds_hardneg": bool(ineq_hn),
            "inequality_holds_wrongdemomem": bool(ineq_wdm),
            "wrong_rand_mem_attn_pct": round(100.0 * float(mw_r.mean()), 2),
            "wrong_rand_gate_val": round(float(gv_r.mean()), 4),
            "wrong_hn_mem_attn_pct": round(100.0 * float(mw_h.mean()), 2),
            "wrong_hn_gate_val": round(float(gv_h.mean()), 4),
            "wrong_demomem_mem_attn_pct": round(100.0 * float(mw_dm.mean()), 2),
            "wrong_demomem_gate_val": round(float(gv_dm.mean()), 4),
        }
        per_sample["per_sample_wrong_rand_mse10"] = mse_wr
        per_sample["per_sample_wrong_hn_mse10"] = mse_wh
        per_sample["per_sample_wrong_demomem_mse10"] = mse_wdm
        per_sample["per_sample_mem_only_mse10"] = mse_mo

    return out, per_sample
