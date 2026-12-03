"""E28 Deep Mechanistic Diagnostics Directly Answering Research Questions Q1-Q5.

Runs focused, strictly deterministic (`val_seed=12345`, `n=4096`) post-hoc & counterfactual
diagnostics on the trained Stage 1B / Scheme C checkpoints:
  1. Cross-Table Inference Swap (on the SAME trained `s1b_e28_b_e27_tokens` model):
     G2 vs E27 vs Oracle-128-Compat vs Query-Conditioned E27 vs HardNeg vs Random vs Wrong-Task
     under THREE Demo regimes:
       (a) Intact Original Demo
       (b) Missing-Local-Step Demo (top-attended Demo slot `m* = argmax(w_demo)` masked out! -> Q4)
       (c) Zero Demo (`no_demo=True`, Memory-Only -> Q4)
  2. Multi-Experience Scaling (`R = 1, 2, 4` on `s1b_e28_b_e27_tokens` -> Q5).
  3. State-Selectivity by Query-to-Demo Discrepancy Quartiles & Grasp/Release Phases (-> Q2).
  4. Forced-Gate Action Prior Diagnostic (`s1b_e28_c_e27_actprior` Memory-Only with `gate=0.5`
     vs collapsed `gate=0.0` -> explains why raw cross-layout Action Prior collapsed!).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.actions import action_10d_to_7d
from e5.train import atomic_write_json
from e21 import ACTION_DIM_10D, ACTION_HORIZON
from e21.policy_server import load_e21_policy_from_ckpt
from e24_c.audit_and_diagnostics import GRIP_PHASES, classify_gripper_phase
from e25.phase_a_retrieval import load_action_stats_and_all_actions, load_shared_segment_context
from e25.phase_b_eval import _paired_bootstrap_diff

from . import E24_B0_CKPT, E28_MODELS_DIR, E28_READOUT_DIR
from .data import E28ExperienceBank
from .policy import ExperienceConditionedPolicy
from .query_retrieval import QueryConditionedRetriever, build_or_load_e27_top32_pool


def load_e28_from_ckpt(run_key: str, base_b0: Any, device: torch.device) -> ExperienceConditionedPolicy:
    ck = torch.load(E28_MODELS_DIR / run_key / "ema_final.pt", map_location="cpu", weights_only=False)
    spec = ck.get("spec", {})
    exp_mode = ck.get("exp_mode", spec.get("exp_mode", "indep_tokens"))
    pol = ExperienceConditionedPolicy(
        base_policy=base_b0,
        exp_mode=exp_mode,
        use_compat_prior=bool(spec.get("use_compat_prior", True)),
        use_v0_key=bool(spec.get("use_v0_key", True)),
        use_temporal_up=bool(spec.get("use_temporal_up", True)),
    ).to(device)
    if ck.get("token_module") is not None and pol.token_module is not None:
        pol.token_module.load_state_dict(ck["token_module"], strict=True)
    if ck.get("action_prior_module") is not None and pol.action_prior_module is not None:
        pol.action_prior_module.load_state_dict(ck["action_prior_module"], strict=True)
    pol.eval()
    return pol


@torch.inference_mode()
def run_deep_diagnostics(
    device: torch.device = torch.device("cuda"),
    n_samples: int = 4096,
    batch_size: int = 256,
    val_seed: int = 12345,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    base_b0, encoder, _ = load_e21_policy_from_ckpt(E24_B0_CKPT, device=device)
    base_b0.eval()
    exp_bank = E28ExperienceBank(encoder=encoder, device=device, use_bf16=True)
    bank = exp_bank.bank

    pool_pl = build_or_load_e27_top32_pool(device=device, pool_k=32)
    qc_ret = QueryConditionedRetriever(exp_bank=exp_bank, pool_payload=pool_pl, device=device, use_fp_exec=True)

    pol_b = load_e28_from_ckpt("s1b_e28_b_e27_tokens", base_b0, device)

    valid_idx = np.flatnonzero(bank.val_valid_cross_mask)[:n_samples]
    n_val = len(valid_idx)
    q_eps = bank.val_episodes[valid_idx]
    q_frs = bank.val_frames[valid_idx]
    d_cross = bank.val_cross_a[valid_idx]
    d_wrong = bank.val_wrong_demos[valid_idx]

    gen = torch.Generator(device="cpu").manual_seed(val_seed)
    all_init_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)

    # Load segment GT actions strictly for Query-to-Demo discrepancy stratification (read-only eval!)
    ctx = load_shared_segment_context()
    _, a10_seg, _, _ = load_action_stats_and_all_actions(ctx)
    a10_gpu = torch.from_numpy(a10_seg).to(device, dtype=torch.float32)

    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16)

    # =========================================================================
    # 1. Cross-Table Swap across 3 Demo Regimes (Intact, Masked-Top-Slot, Memory-Only)
    # =========================================================================
    swap_sources = [
        ("no_memory", None, 0),
        ("g2_top4", "g2_zop_cos", 4),
        ("e27_top4", "e27_full", 4),
        ("e27_top1", "e27_full", 1),
        ("e27_top2", "e27_full", 2),
        ("qc_e27_top4", "qc_e27", 4),
        ("oracle_compat_top4", "oracle_top128_compat", 4),
        ("hardneg_top4", "hard_neg_top128", 4),
        ("random_top4", "random_v100", 4),
        ("wrong_task_top4", "wrong_task", 4),
    ]

    regimes = ("intact_demo", "masked_top_slot", "memory_only")
    preds_by: Dict[str, Dict[str, List[np.ndarray]]] = {
        rg: {sk: [] for sk, _, _ in swap_sources} for rg in regimes
    }
    gts: List[np.ndarray] = []
    q2d_mae_list: List[np.ndarray] = []
    h_mismatch_list: List[np.ndarray] = []
    e27_gate_list: List[np.ndarray] = []
    e27_mask_mae_list: List[np.ndarray] = []

    print(f"\n=== [E28 Deep Diag] Running 3-Regime Cross-Table Swap & Multi-Exp Scaling (n={n_val}) ===", flush=True)
    for s in range(0, n_val, batch_size):
        e = min(s + batch_size, n_val)
        qe, qf, dc, dw = q_eps[s:e], q_frs[s:e], d_cross[s:e], d_wrong[s:e]
        B = e - s
        z0 = all_init_noise[s:e].to(device, non_blocking=True)
        bc = bank._gather_batch(qe, qf, dc, include_query_clip=False)
        M_max = bc["h_mem"].shape[1]
        pad_c = bc["mem_pad_mask"]
        gts.append(bc["actions_10d"].float().cpu().numpy())

        with amp_ctx:
            # Intact Demo precompute & attended slot
            pre_intact = base_b0.precompute_demo(bc["h_mem"], bc["b_mem"], mem_pad_mask=pad_c)
            lat_intact = base_b0.predict_latent(
                bc["h_q"], bc["h_mem"], bc["b_mem"], mem_pad_mask=pad_c, precomputed_demo=pre_intact
            )
            w_demo = lat_intact["weights"]  # (B, M)
            top_m = w_demo.argmax(dim=1)    # (B,)

            # Compute Query-to-Demo action discrepancy & visual mismatch at top_m
            d_ep_t = torch.from_numpy(dc.astype(np.int64)).to(device)
            d_offs = bank.mem_offsets[d_ep_t]
            d_lens = bank.mem_lengths[d_ep_t]
            pos = torch.arange(M_max, device=device, dtype=torch.long)[None, :]
            mem_idx = d_offs[:, None] + torch.minimum(pos, (d_lens - 1)[:, None])
            att_seg = mem_idx[torch.arange(B, device=device), top_m]
            att_a10 = a10_gpu[att_seg]
            q2d = (bc["actions_10d"].float() - att_a10).abs().mean(dim=(1, 2))
            q2d_mae_list.append(q2d.cpu().numpy())

            att_hm = bc["h_mem"][torch.arange(B, device=device), top_m].float().reshape(B, -1)
            hq_f = bc["h_q"].float().reshape(B, -1)
            hmis = 1.0 - F.cosine_similarity(hq_f, att_hm, dim=-1)
            h_mismatch_list.append(hmis.cpu().numpy())

            # Masked-Top-Slot Demo: mask ONLY the top-attended slot m* (plus +/- 1 neighbor if M>3 so local step is truly missing!)
            pad_masked = pad_c.clone()
            b_mem_masked = bc["b_mem"].clone()
            valid_counts = (~pad_c).sum(dim=1)
            for bi in range(B):
                tm = int(top_m[bi].item())
                b_mem_masked[bi, tm] = 0.0
                if valid_counts[bi] > 2:
                    pad_masked[bi, tm] = True
            pre_masked = base_b0.precompute_demo(bc["h_mem"], b_mem_masked, mem_pad_mask=pad_masked)

            # Gather all experience sources once per batch
            exp_cache: Dict[str, Optional[Dict[str, Optional[torch.Tensor]]]] = {}
            for sk, tkey, tr in swap_sources:
                if tkey is None:
                    exp_cache[sk] = None
                elif tkey == "qc_e27":
                    tseg, tsc = qc_ret.rerank_for_batch(
                        h_q=bc["h_q"], demo_eps=dc, M_max=M_max, top_r=tr, lambda_v=1.5, lambda_e=0.50
                    )
                    exp_cache[sk] = exp_bank.gather_experience_tensors_from_indices(
                        tseg, tsc, pad_c, need_b=True, need_v0=True, need_action_prior=False
                    )
                elif tkey == "wrong_task":
                    exp_cache[sk] = exp_bank.gather_experience(
                        dw, M_max, pad_c, "e27_full", tr, need_b=True, need_v0=True, need_action_prior=False
                    )
                else:
                    exp_cache[sk] = exp_bank.gather_experience(
                        dc, M_max, pad_c, tkey, tr, need_b=True, need_v0=True, need_action_prior=False
                    )

            # Evaluate all sources across all 3 Demo regimes
            for sk, tkey, tr in swap_sources:
                no_mem = tkey is None
                ekw = {} if no_mem else exp_cache[sk]
                assert ekw is not None

                # Regime A: Intact Demo
                out_a = pol_b.predict_action(
                    h_q=bc["h_q"], h_mem=bc["h_mem"], b_mem=bc["b_mem"], mem_pad_mask=pad_c,
                    precomputed_demo=pre_intact, init_noise=z0, no_demo=False, no_memory=no_mem,
                    **ekw,
                )
                preds_by["intact_demo"][sk].append(out_a["actions_10d"].float().cpu().numpy())
                if sk == "e27_top4":
                    e27_gate_list.append(out_a["gate_val"].float().cpu().numpy())

                # Regime B: Masked-Top-Slot Demo (Original Demo missing the current local step!)
                # Note: Experience Memory still uses original pad_c so V100 experience can cover the missing slot!
                out_b = pol_b.predict_action(
                    h_q=bc["h_q"], h_mem=bc["h_mem"], b_mem=b_mem_masked, mem_pad_mask=pad_masked,
                    precomputed_demo=pre_masked, init_noise=z0, no_demo=False, no_memory=no_mem,
                    **ekw,
                )
                preds_by["masked_top_slot"][sk].append(out_b["actions_10d"].float().cpu().numpy())

                # Regime C: Memory-Only (no_demo=True)
                out_c = pol_b.predict_action(
                    h_q=bc["h_q"], h_mem=bc["h_mem"], b_mem=bc["b_mem"], mem_pad_mask=pad_c,
                    init_noise=z0, no_demo=True, no_memory=no_mem,
                    **ekw,
                )
                preds_by["memory_only"][sk].append(out_c["actions_10d"].float().cpu().numpy())

    gt_arr = np.concatenate(gts, axis=0)
    q2d_arr = np.concatenate(q2d_mae_list, axis=0)
    hmis_arr = np.concatenate(h_mismatch_list, axis=0)
    gate_arr = np.concatenate(e27_gate_list, axis=0)

    # Compute per-sample MSE10 for every (regime, source)
    mse_map: Dict[str, Dict[str, np.ndarray]] = {}
    regime_summary: Dict[str, Dict[str, Any]] = {}
    for rg in regimes:
        mse_map[rg] = {}
        regime_summary[rg] = {}
        print(f"\n--- Regime: {rg} (model = s1b_e28_b_e27_tokens) ---", flush=True)
        for sk, _, _ in swap_sources:
            p_arr = np.concatenate(preds_by[rg][sk], axis=0)
            m = np.mean((p_arr - gt_arr) ** 2, axis=(1, 2)).astype(np.float64)
            mse_map[rg][sk] = m
        base_nomem = mse_map[rg]["no_memory"]
        base_g2 = mse_map[rg]["g2_top4"]
        for sk, _, _ in swap_sources:
            m = mse_map[rg][sk]
            b_vs_nomem = _paired_bootstrap_diff(base_nomem, m, n_boot=2000, seed=28042)
            b_vs_g2 = _paired_bootstrap_diff(base_g2, m, n_boot=2000, seed=28042)
            regime_summary[rg][sk] = {
                "mse10": round(float(m.mean()), 6),
                "delta_vs_no_memory": b_vs_nomem,
                "delta_vs_g2_top4": b_vs_g2,
            }
            s1 = "*" if b_vs_nomem["significant_95"] else " "
            s2 = "*" if b_vs_g2["significant_95"] else " "
            print(
                f"  {sk:<20s} | MSE10={m.mean():.6f} | vs NoMem={b_vs_nomem['delta']:+.6f}({s1}) "
                f"| vs G2={b_vs_g2['delta']:+.6f}({s2})",
                flush=True,
            )

    # =========================================================================
    # 2. State-Selectivity by Query-to-Demo Discrepancy Quartiles (Q2)
    # =========================================================================
    p_intact_e27 = np.concatenate(preds_by["intact_demo"]["e27_top4"], axis=0)
    p_intact_nomem = np.concatenate(preds_by["intact_demo"]["no_memory"], axis=0)
    mask_mae = np.mean(np.abs(p_intact_e27 - p_intact_nomem), axis=(1, 2))
    delta_intact = mse_map["intact_demo"]["e27_top4"] - mse_map["intact_demo"]["no_memory"]
    delta_masked = mse_map["masked_top_slot"]["e27_top4"] - mse_map["masked_top_slot"]["no_memory"]

    qs = np.quantile(q2d_arr, [0.0, 0.25, 0.50, 0.75, 1.0])
    quartile_stats: List[Dict[str, Any]] = []
    print("\n--- Q2 State-Selectivity by Query-to-Demo Discrepancy Quartiles ---", flush=True)
    for qi in range(4):
        lo, hi = qs[qi], qs[qi + 1]
        mask = (q2d_arr >= lo) & (q2d_arr <= hi if qi == 3 else q2d_arr < hi)
        row = {
            "quartile": f"Q{qi+1}",
            "q2d_mae10_mean": round(float(q2d_arr[mask].mean()), 5),
            "h_mismatch_mean": round(float(hmis_arr[mask].mean()), 4),
            "gate_val_mean": round(float(gate_arr[mask].mean()), 4),
            "mask_action_mae": round(float(mask_mae[mask].mean()), 5),
            "intact_delta_mse10": round(float(delta_intact[mask].mean()), 6),
            "masked_slot_delta_mse10": round(float(delta_masked[mask].mean()), 6),
        }
        quartile_stats.append(row)
        print(
            f"  {row['quartile']} (q2d={row['q2d_mae10_mean']:.4f}, hmis={row['h_mismatch_mean']:.3f}) "
            f"| gate={row['gate_val_mean']:.4f} | dAct={row['mask_action_mae']:.5f} "
            f"| Intact dMSE={row['intact_delta_mse10']:+.6f} | MaskedSlot dMSE={row['masked_slot_delta_mse10']:+.6f}",
            flush=True,
        )

    # =========================================================================
    # 3. Forced-Gate Action Prior Diagnostic (why s1b_e28_c collapsed gate -> 0)
    # =========================================================================
    pol_c = load_e28_from_ckpt("s1b_e28_c_e27_actprior", base_b0, device)
    # Inspect gate_mlp bias & evaluate with gate temporarily forced to 0.5 (bias=0, weight=0)
    ap_diag: Dict[str, Any] = {}
    assert pol_c.action_prior_module is not None
    orig_b = pol_c.action_prior_module.gate_mlp[-1].bias.detach().float().cpu().tolist()
    pol_c.action_prior_module.gate_mlp[-1].weight.data.zero_()
    pol_c.action_prior_module.gate_mlp[-1].bias.data.zero_()  # forces sigmoid(0) = 0.5!
    ap_intact_preds, ap_mo_preds = [], []
    for s in range(0, n_val, batch_size):
        e = min(s + batch_size, n_val)
        z0 = all_init_noise[s:e].to(device, non_blocking=True)
        bc = bank._gather_batch(q_eps[s:e], q_frs[s:e], d_cross[s:e], include_query_clip=False)
        exp_c = exp_bank.gather_experience(
            d_cross[s:e], bc["h_mem"].shape[1], bc["mem_pad_mask"], "e27_full", 4,
            need_b=False, need_v0=True, need_action_prior=True,
        )
        with amp_ctx:
            oa = pol_c.predict_action(
                h_q=bc["h_q"], h_mem=bc["h_mem"], b_mem=bc["b_mem"], mem_pad_mask=bc["mem_pad_mask"],
                init_noise=z0, no_demo=False, no_memory=False, **exp_c,
            )
            om = pol_c.predict_action(
                h_q=bc["h_q"], h_mem=bc["h_mem"], b_mem=bc["b_mem"], mem_pad_mask=bc["mem_pad_mask"],
                init_noise=z0, no_demo=True, no_memory=False, **exp_c,
            )
        ap_intact_preds.append(oa["actions_10d"].float().cpu().numpy())
        ap_mo_preds.append(om["actions_10d"].float().cpu().numpy())
    ap_intact_mse = float(np.mean((np.concatenate(ap_intact_preds) - gt_arr) ** 2))
    ap_mo_mse = float(np.mean((np.concatenate(ap_mo_preds) - gt_arr) ** 2))
    ap_diag = {
        "learned_gate_final_bias": [round(x, 3) for x in orig_b],
        "forced_gate05_intact_mse10": round(ap_intact_mse, 6),
        "forced_gate05_mem_only_mse10": round(ap_mo_mse, 6),
        "demo_only_mse10": round(float(mse_map["intact_demo"]["no_memory"].mean()), 6),
        "neither_mse10": round(float(mse_map["memory_only"]["no_memory"].mean()), 6),
    }
    print(
        f"\n--- Action Prior Forced-Gate=0.5 Diagnostic ---\n"
        f"  Learned gate bias={ap_diag['learned_gate_final_bias']} | Forced g=0.5: "
        f"Intact MSE10={ap_intact_mse:.6f} (vs DemoOnly {ap_diag['demo_only_mse10']:.6f}), "
        f"MemOnly MSE10={ap_mo_mse:.6f} (vs Neither {ap_diag['neither_mse10']:.6f})",
        flush=True,
    )

    out = {
        "experiment": "e28_deep_mechanistic_diagnostics",
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "n_samples": int(n_val),
        "three_regime_swap": regime_summary,
        "state_selectivity_quartiles": quartile_stats,
        "action_prior_forced_gate_diag": ap_diag,
    }
    atomic_write_json(out, E28_READOUT_DIR / "deep_diagnostics.json")
    print(f"[E28 Deep Diag] Saved -> {E28_READOUT_DIR / 'deep_diagnostics.json'} in {out['elapsed_sec']}s", flush=True)
    return out


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_deep_diagnostics(device=dev, n_samples=4096)
