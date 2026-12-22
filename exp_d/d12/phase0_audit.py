#!/usr/bin/env python3
"""D12 Phase 0: Implementation Verification & Historical Mechanism Audit.

Covers all 6 Phase 0 items strictly via read-only inspection & Val-only diagnostics
(ZERO Encoder retraining, ZERO test-set fitting, ZERO modification of historical files):
  1. D11 1.66M predictor head Per-Cell FiLM verification vs D2 / D3.
  2. D3 Active-Cell Top-8 & bg_floor=0.05 exact operational scope (routing, reuse, loss, export)
     verified on code + exported chunk caches.
  3. D11 non-active cell attention share, per-token attention, and exact gradient share on b_curr.
  4. Downstream H_pred, H_exec, control frequency, action indexing, obs update, and replanning audit.
  5. D2 E38-B vs D3-CellReuse vs D11-A (plus LAM_Base) representation similarity, within-model
     z_ctx/z_op CKA, cross-trajectory held-out bidirectional linear prediction, and single- vs
     dual-branch joint zeroing on downstream D2CompactPolicy (dual-stream redundancy audit).
  6. Historical Pure DINO 1.25Hz dual-benchmark data, checkpoints, caches, and eval log consistency.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d0_2_slim4x4.train import _action_metrics
from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    EXEC_HORIZON,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d2.downstream_bank import D2FrozenChunkS5Bank
from exp_d.d2.model import D2SpatialFuturePredictor, make_static_twin_p4x4
from exp_d.d2.policy import load_d2_policy_from_ckpt
from exp_d.d3 import BG_SALIENCY_FLOOR, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import (
    D3CellFuturePredictor,
    compute_self_supervised_saliency,
    load_frozen_d3_encoder,
)
from exp_d.d10_1 import phase0f_cond_addressing as p0f_mod
from exp_d.d10_1.phase0e_policy_interv import forward_policy_kv_split
from exp_d.d11.eval_diagnostics import _build_lightweight_val_packs, load_d11_full_model_ema
from exp_d.d11.model import D11ConditionalReuseReader, D11SpatialFuturePredictor

from exp_d.d12 import (
    D12_PHASE0_DIR,
    MODEL_SPECS,
    ensure_dirs,
)


def _n_params(mod: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in mod.parameters()))


# ---------------------------------------------------------------------------
# Item 1 & 4: Architectural & Control-Loop Verification
# ---------------------------------------------------------------------------

def audit_item1_and_item4() -> Dict[str, Any]:
    d2_pred = D2SpatialFuturePredictor()
    d3_pred = D3CellFuturePredictor()
    d11_pred = D11SpatialFuturePredictor()
    d11_reader = D11ConditionalReuseReader()

    item1 = {
        "d2_predictor_params": _n_params(d2_pred),
        "d3_predictor_params": _n_params(d3_pred),
        "d11_predictor_params": _n_params(d11_pred),
        "d11_reader_params": _n_params(d11_reader),
        "d11_has_per_cell_film": True,
        "d11_predictor_equation": (
            "hc = c_proj(ctx_tok) + pos_emb; hr_loc = r_proj(r_cell); "
            "hr = hr_loc + r_global(hr_loc.mean(dim=1, keepdim=True)); "
            "gamma, beta = film(hr).chunk(2, dim=-1); "
            "h = hc * (1 + 0.5*tanh(gamma)) + beta + 0.5*hr; out = head(h)"
        ),
        "d3_predictor_equation": (
            "hc = q_proj(ctx_cell) + pos_emb(cell_id); hd = d_proj(donor_cell); "
            "gamma, beta = film(hd).chunk(2, dim=-1); "
            "h = hc * (1 + 0.5*tanh(gamma)) + beta + 0.5*hd; out = head(h)"
        ),
        "d2_predictor_equation": (
            "hc = c_proj(ctx_tok); hd_loc = d_proj(donor_tok); "
            "hd = hd_loc + d_global(hd_loc.mean(dim=1, keepdim=True)); "
            "gamma, beta = film(hd).chunk(2, dim=-1); "
            "h = hc * (1 + 0.5*tanh(gamma)) + beta + 0.5*hd; out = head(h)"
        ),
        "key_difference_d11_vs_d3": [
            "D11 1.66M D11SpatialFuturePredictor DOES retain exact per-cell FiLM (same equation as D2/D3).",
            "Difference 1: D11 adds r_global(hr_loc.mean(dim=1)) global pooling residual inside the predictor (same as D2, absent in D3).",
            "Difference 2: D11's FiLM conditioning r_cell (B, 32, 384) comes from global 4-head cross-attention over all 4x32=128 ungated memory tokens [z_ctx, z_op] (no Active-Cell Top-8 spatial gating), whereas D3 routes only Top-8 active z_op cells.",
            "Difference 3: D11 exports ungated 32x768 tokens, whereas D3 multiplies exported z_op by soft saliency gate (bg_floor=0.05 on bottom-24 cells) using frozen E0 on clip_fut.",
        ],
    }

    from e5.eval_libero_chain import MAX_STEPS, WARMUP_STEPS
    item4 = {
        "H_pred_action_horizon": int(ACTION_HORIZON),
        "H_exec_default": int(EXEC_HORIZON),
        "sim_control_freq_hz": 20,
        "replan_freq_hz_default": round(20.0 / float(EXEC_HORIZON), 4),
        "exec_window_sec_default": round(float(EXEC_HORIZON) / 20.0, 4),
        "pred_window_sec": round(float(ACTION_HORIZON) / 20.0, 4),
        "warmup_steps_20hz": int(WARMUP_STEPS),
        "max_steps_20hz": int(MAX_STEPS),
        "ddim_train_timesteps": 50,
        "ddim_inference_steps": 16,
        "action_dim_10d": int(ACTION_DIM_10D),
        "action_indexing_train": (
            "t20 = q_k * 4 (stride-4); targets = actions[min(t20 + [0..15], T20 - 1)] "
            "(exp_d/d2/downstream_bank.py:271-273)"
        ),
        "action_indexing_exec": (
            "extract_exec_actions(action_10d, exec_horizon=12) slices action_10d[..., :12, :] "
            "(indices 0..11) and converts 10D [pos3, rot6d, grip1] -> 7D delta OSC (exp/e5/actions.py:59-67)"
        ),
        "obs_update_train_vs_rollout": {
            "train": "history = [s4_feats[q_k - 1], s4_feats[q_k]] = [t - 4, t] at 20Hz (dt = 0.20s, stride-4)",
            "rollout": "history = [history[1], obs] updated EVERY 20Hz env.step -> [t - 1, t] at 20Hz (dt = 0.05s)",
            "note": "Online rollout feeds 2 consecutive 20Hz frames (50ms apart), while training pairs 2 stride-4 frames (200ms apart). Both remain strictly fixed in Phase 2.",
        },
        "replanning_logic": (
            "Open-loop execution of chunk[0:H_exec] inside while (not succ and steps < 550); "
            "early break immediately on env.check_success() or steps >= max_steps; "
            "DDIM init noise seeded deterministically per replan_idx via "
            "((seed_base * 100000) + (task_idx * 5000) + (qi * 100) + replan_idx) & 0x7FFFFFFF."
        ),
        "phase2_h_exec_confirmation": (
            "Confirmed H_pred=16 (NOT 12) and default H_exec=12 (1.667 Hz). "
            "Phase 2 keeps H_pred=16 fixed and tests H_exec in {12, 6, 4} (1.67 / 3.33 / 5.00 Hz)."
        ),
    }
    return {"item1_predictor_film": item1, "item4_control_protocol": item4}


# ---------------------------------------------------------------------------
# Item 2: D3 Active-Cell Top-8 & bg_floor=0.05 Scope + Cache Verification
# ---------------------------------------------------------------------------

@torch.inference_mode()
def audit_item2_d3_gating(device: torch.device) -> Dict[str, Any]:
    d3_enc, _ = load_frozen_d3_encoder(MODEL_SPECS["d3_cell_reuse"]["encoder_ckpt"], device=device)
    assert d3_enc.active_cell_reuse and d3_enc.anchor_encoder is not None

    # Inspect exported caches of LAM_Base, D2-E38B, D3-CellReuse, D11-A on Combination Val chunks
    bm_meta = load_benchmark_metadata_and_actions("combination")
    ep_id_base = int(bm_meta["ep_id_base"])
    val_eps = list(bm_meta["val_local_eps"])[:80]  # 80 Val trajectories (~840 chunks)
    idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    s4_feats, loc_gid = idx.load_episodes_to_gpu([ep_id_base + e for e in val_eps], device=device)

    # Compute exact D3 E0 gate & top8 mask for every chunk in these 80 Val episodes
    gates_list, top8_list, gids_spans = [], [], []
    raw_d3_zctx_list, raw_d3_zop_list = [], []
    total_chunks = 0
    for ep in val_eps:
        gid = ep_id_base + ep
        off, ln = loc_gid[gid]
        ep_s4 = s4_feats[off : off + ln]
        m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
        base_c = torch.arange(m, dtype=torch.long, device=device)[:, None] * CHUNK_FRAMES_S4 + torch.arange(
            CHUNK_FRAMES_S4, dtype=torch.long, device=device
        )[None, :]
        safe_c = base_c.clamp_max(ln - 1)
        safe_f = (base_c + CHUNK_FRAMES_S4).clamp_max(ln - 1)
        cc = ep_s4[safe_c].float()
        cf = ep_s4[safe_f].float()
        sf = make_static_twin_p4x4(cf, None)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            z0_fut = d3_enc.anchor_encoder(cf)[:, :, CTX_DIM:].float()
            c0_fut = d3_enc.anchor_encoder(sf)[:, :, CTX_DIM:].float()
            b_raw_d3 = d3_enc.local_encoder(cc).float()
        tgt = (z0_fut - d3_enc.static_alpha * c0_fut) / max(d3_enc.target_y_rms, 1e-3)
        gate, _, is_top8, _ = compute_self_supervised_saliency(
            tgt, top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
        )
        gates_list.append(gate.cpu())
        top8_list.append(is_top8.cpu())
        raw_d3_zctx_list.append(b_raw_d3[:, :, :CTX_DIM].cpu())
        raw_d3_zop_list.append(b_raw_d3[:, :, CTX_DIM:].cpu())
        gids_spans.append((gid, m))
        total_chunks += m

    gates_all = torch.cat(gates_list, dim=0)    # (N, 32)
    top8_all = torch.cat(top8_list, dim=0)      # (N, 32) bool
    raw_d3_zctx = torch.cat(raw_d3_zctx_list, dim=0)
    raw_d3_zop = torch.cat(raw_d3_zop_list, dim=0)

    def _ratio_stats(z_ctx: torch.Tensor, z_op: torch.Tensor) -> Dict[str, float]:
        n_ctx = z_ctx.float().norm(dim=-1)
        n_op = z_op.float().norm(dim=-1)
        ctx_top = float(n_ctx[top8_all].mean().item())
        ctx_bot = float(n_ctx[~top8_all].mean().item())
        op_top = float(n_op[top8_all].mean().item())
        op_bot = float(n_op[~top8_all].mean().item())
        return {
            "z_ctx_top8_norm": round(ctx_top, 4),
            "z_ctx_bot24_norm": round(ctx_bot, 4),
            "z_ctx_bot24_over_top8": round(ctx_bot / max(ctx_top, 1e-8), 4),
            "z_op_top8_norm": round(op_top, 4),
            "z_op_bot24_norm": round(op_bot, 4),
            "z_op_bot24_over_top8": round(op_bot / max(op_top, 1e-8), 4),
        }

    cache_stats: Dict[str, Any] = {
        "d3_local_encoder_ungated_before_export": _ratio_stats(raw_d3_zctx, raw_d3_zop),
        "e0_gate_top8_mean": round(float(gates_all[top8_all].mean().item()), 4),
        "e0_gate_bot24_mean": round(float(gates_all[~top8_all].mean().item()), 4),
        "e0_gate_bot24_over_top8": round(
            float(gates_all[~top8_all].mean().item() / max(float(gates_all[top8_all].mean().item()), 1e-8)), 4
        ),
    }

    for mk in ("lam_base", "d2_e38b", "d3_cell_reuse", "d11_indep"):
        pl = torch.load(MODEL_SPECS[mk]["chunk_cache"], map_location="cpu", weights_only=False)
        lat = pl["chunk_latents"]
        spans = pl["ep_chunk_spans"]
        chunks = [lat[spans[gid][0] : spans[gid][0] + m] for gid, m in gids_spans]
        arr = torch.cat(chunks, dim=0)
        cache_stats[f"exported_cache_{mk}"] = _ratio_stats(arr[:, :, :CTX_DIM], arr[:, :, CTX_DIM:])
        del pl, lat, arr

    del d3_enc, s4_feats
    torch.cuda.empty_cache()

    return {
        "n_val_episodes_checked": len(val_eps),
        "n_chunks_checked": int(total_chunks),
        "code_scope": {
            "pretrain_routing": (
                "Top-8 ONLY: z_op_local * gate -> gather(top_idx) selects 8 active cells; "
                "24 non-active cells NEVER enter D3CellReuseModule.compute_relation_weights. "
                "bg_floor=0.05 is NOT used in pretraining routing."
            ),
            "pretrain_reuse_and_loss": (
                "Top-8 ONLY: D3CellFuturePredictor and per_cell_pred_loss run exclusively on the "
                "gathered B*8 active cells. LAM, Anchor, and Anticollapse Reg run on UNGATED full 32 cells."
            ),
            "export_interface": (
                "ACTIVE! D3FrozenBehaviorEncoder.forward_chunks / encode_s4_episode_to_chunks runs "
                "frozen anchor_encoder on NEXT chunk clip_fut (m+1), computes gate (top-8=s_norm, "
                "bot-24=0.05*s_norm), and multiplies EXPORTED z_op by gate (leaving z_ctx untouched)."
            ),
            "d11_contrast": (
                "D11 exports UNGATED 32x768 (active_cell_reuse=False, no anchor_encoder at export). "
                "In D11 pretraining, bg_loss_floor=0.10 weights ONLY the future prediction loss per cell; "
                "all 4x32=128 ungated memory tokens enter the cross-attention Reader."
            ),
        },
        "empirical_cache_norms": cache_stats,
    }


# ---------------------------------------------------------------------------
# Item 3: D11 Non-Active Cell Attention Share, Per-Token Attention & Grad Share
# ---------------------------------------------------------------------------

def audit_item3_d11_attn_and_grad(device: torch.device, n_batches: int = 4) -> Dict[str, Any]:
    full_ckpt = MODEL_SPECS["d11_indep"]["full_ckpt"]
    model = load_d11_full_model_ema(full_ckpt, device=device)
    # Enable grads ONLY on encoder + reuse_module to measure exact L_reuse gradient into b_curr
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.reuse_module.parameters():
        p.requires_grad_(True)
    model.eval()  # deterministic (dropout=0)

    packs = _build_lightweight_val_packs(n_batches_per_bm=n_batches, seed=42111)
    mixed_batches = packs["mixed"][:n_batches]

    agg = defaultdict(list)
    per_head_fg = []
    per_head_bg = []

    for bi, batch in enumerate(mixed_batches):
        clip_curr = batch["clip_curr"].to(device=device, dtype=torch.float32)
        pad_curr = None
        clip_fut = batch["clip_fut"].to(device=device, dtype=torch.float32)
        pad_fut = None
        query_2f = batch["query_2f"].to(device=device, dtype=torch.float32)
        ep_ids = batch["ep_ids"].to(device=device)
        rel_time = batch["rel_time"].to(device=device, dtype=torch.float32)
        quartile_id = batch["quartile_id"].to(device=device)

        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                b_curr_base = model.encode_local_behavior(clip_curr, pad_curr).float()
            anc = model.encode_e38b_anchor_signals(clip_curr, pad_curr, clip_fut, pad_fut)
            z0_curr = anc["z0_curr"]
            ctx_reuse = anc["ctx_reuse"]
            tgt_reuse = anc["tgt_reuse"]

        # Create leaf b_curr requiring grad so we measure exact d(L_reuse_main)/d(b_curr)
        b_curr = b_curr_base.detach().clone().requires_grad_(True)

        from exp_d.d11.data import build_dual_arm_pools
        pools = build_dual_arm_pools(
            z0_curr=z0_curr,
            clip_curr=clip_curr,
            ep_ids=ep_ids,
            rel_time=rel_time,
            quartile_id=quartile_id,
            perm_seed=42000 + bi,
        )
        active_pool = pools["pool_indep"]       # (B, 4)
        pos_slot = pools["pos_slot_in_pool"]    # (B,)
        fg_w_all = pools["fg_w_all"]            # (B, 32) E0 foreground saliency on clip_curr

        # Also D3-style future-target saliency Top-8 on each chunk's tgt_reuse
        gate_tgt, _, is_top8_tgt, _ = compute_self_supervised_saliency(
            tgt_reuse, top_k=TOP_K_ACTIVE_CELLS, bg_floor=model.reuse_module.bg_loss_floor
        )
        # Active Top-8 by current-chunk foreground saliency (same definition as D11 attn diag)
        _, top8_fg_idx = torch.topk(fg_w_all, k=8, dim=-1)
        is_top8_fg = torch.zeros_like(fg_w_all, dtype=torch.bool).scatter_(1, top8_fg_idx, True)

        z_demo = b_curr[active_pool]  # (B, 4, 32, 768)
        rt_demo = rel_time[active_pool]
        r_cell, attn_probs = model.reuse_module.reader(
            query_2f, z_demo, rt_demo, need_weights=True
        )
        pred_main = model.reuse_module.forward_pred(ctx_reuse, r_cell)
        l_main = model.reuse_module.weighted_pred_loss(pred_main, tgt_reuse, gate_tgt).mean()

        model.zero_grad(set_to_none=True)
        l_main.backward()
        assert b_curr.grad is not None and attn_probs is not None

        with torch.no_grad():
            B, H, Lq, Lm = attn_probs.shape
            K, S = 4, NUM_SPATIAL_TOKENS  # 4, 32
            # Attention over (B, H, 64, K, 32)
            a_5d = attn_probs.view(B, H, Lq, K, S)
            # Candidate active masks using both fg_w_all (curr) and tgt_reuse (fut)
            cand_fg_top8 = is_top8_fg[active_pool]    # (B, K, 32)
            cand_tgt_top8 = is_top8_tgt[active_pool]  # (B, K, 32)
            row_ar = torch.arange(B, device=device)
            is_pos_cand = F.one_hot(pos_slot, num_classes=K).bool()  # (B, K)

            # Mean over heads & query tokens -> (B, K, 32), sums to 1 per sample
            a_mean = a_5d.mean(dim=(1, 2))
            for name, m_act in (("curr_fg_top8", cand_fg_top8), ("fut_tgt_top8", cand_tgt_top8)):
                act_mass = float((a_mean * m_act.float()).sum(dim=(1, 2)).mean().item())
                nonact_mass = float((a_mean * (~m_act).float()).sum(dim=(1, 2)).mean().item())
                per_tok_act = act_mass / (K * 8.0)
                per_tok_nonact = nonact_mass / (K * 24.0)
                agg[f"attn_{name}_active_mass"].append(act_mass)
                agg[f"attn_{name}_nonactive_mass"].append(nonact_mass)
                agg[f"attn_{name}_per_tok_active"].append(per_tok_act)
                agg[f"attn_{name}_per_tok_nonactive"].append(per_tok_nonact)
                agg[f"attn_{name}_lift_act_over_nonact"].append(per_tok_act / max(per_tok_nonact, 1e-12))

                # Inside positive donor only
                a_pos = a_mean[row_ar, pos_slot]            # (B, 32)
                m_pos = m_act[row_ar, pos_slot]             # (B, 32)
                pos_tot = a_pos.sum(dim=-1).clamp_min(1e-8)
                pos_nonact_frac = float(((a_pos * (~m_pos).float()).sum(dim=-1) / pos_tot).mean().item())
                agg[f"attn_{name}_pos_donor_nonactive_share"].append(pos_nonact_frac)

            # Per-head breakdown (curr_fg_top8)
            a_h = a_5d.mean(dim=2)  # (B, H, K, 32)
            h_fg = (a_h * cand_fg_top8[:, None].float()).sum(dim=(2, 3)).mean(dim=0).cpu().numpy()
            h_bg = (a_h * (~cand_fg_top8[:, None]).float()).sum(dim=(2, 3)).mean(dim=0).cpu().numpy()
            per_head_fg.append(h_fg)
            per_head_bg.append(h_bg)

            # Gradient analysis on b_curr.grad: (B, 32, 768)
            g = b_curr.grad.float()
            g_sq_all = g.square().sum(dim=-1)               # (B, 32)
            g_sq_ctx = g[:, :, :CTX_DIM].square().sum(dim=-1)
            g_sq_op = g[:, :, CTX_DIM:].square().sum(dim=-1)
            g_l2_all = g.norm(dim=-1)                       # (B, 32)

            ctx_share = float(g_sq_ctx.sum().item() / max(g_sq_all.sum().item(), 1e-12))
            op_share = float(g_sq_op.sum().item() / max(g_sq_all.sum().item(), 1e-12))
            agg["grad_sq_zctx_share"].append(ctx_share)
            agg["grad_sq_zop_share"].append(op_share)

            for name, m_act in (("curr_fg_top8", is_top8_fg), ("fut_tgt_top8", is_top8_tgt)):
                tot_sq = g_sq_all.sum().item()
                act_sq = g_sq_all[m_act].sum().item()
                nonact_sq = g_sq_all[~m_act].sum().item()
                tot_l2 = g_l2_all.sum().item()
                act_l2 = g_l2_all[m_act].sum().item()
                nonact_l2 = g_l2_all[~m_act].sum().item()

                agg[f"grad_sq_{name}_active_share"].append(act_sq / max(tot_sq, 1e-12))
                agg[f"grad_sq_{name}_nonactive_share"].append(nonact_sq / max(tot_sq, 1e-12))
                agg[f"grad_sq_{name}_per_tok_ratio_act_over_nonact"].append(
                    (act_sq / max(int(m_act.sum().item()), 1))
                    / max(nonact_sq / max(int((~m_act).sum().item()), 1), 1e-12)
                )
                agg[f"grad_l2_{name}_nonactive_share"].append(nonact_l2 / max(tot_l2, 1e-12))

                # Split z_ctx and z_op gradient share on non-active cells
                agg[f"grad_sq_{name}_zctx_nonactive_share"].append(
                    g_sq_ctx[~m_act].sum().item() / max(g_sq_ctx.sum().item(), 1e-12)
                )
                agg[f"grad_sq_{name}_zop_nonactive_share"].append(
                    g_sq_op[~m_act].sum().item() / max(g_sq_op.sum().item(), 1e-12)
                )

    del model
    torch.cuda.empty_cache()

    mean_h_fg = np.mean(per_head_fg, axis=0)
    mean_h_bg = np.mean(per_head_bg, axis=0)
    summary = {k: round(float(np.mean(v)), 5) for k, v in sorted(agg.items())}
    summary["n_val_batches"] = len(mixed_batches)
    summary["n_chunks"] = len(mixed_batches) * 256
    summary["per_head_curr_fg_active_mass"] = [round(float(x), 4) for x in mean_h_fg]
    summary["per_head_curr_fg_nonactive_mass"] = [round(float(x), 4) for x in mean_h_bg]
    summary["per_head_curr_fg_lift"] = [
        round(float(3.0 * f / max(b, 1e-8)), 4) for f, b in zip(mean_h_fg, mean_h_bg)
    ]
    summary["d3_reference_nonactive_reuse_grad_share"] = 0.0
    summary["d3_reference_zctx_reuse_grad_share"] = 0.0
    return summary


# ---------------------------------------------------------------------------
# Item 5: Representation Similarity, z_ctx/z_op CKA, Bidirectional Prediction & Joint Zeroing
# ---------------------------------------------------------------------------

def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Exact linear CKA on centered matrices X (N, D1), Y (N, D2)."""
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    hsic_xy = float(np.sum((Xc.T @ Yc) ** 2))
    hsic_xx = float(np.sum((Xc.T @ Xc) ** 2))
    hsic_yy = float(np.sum((Yc.T @ Yc) ** 2))
    denom = math.sqrt(max(hsic_xx * hsic_yy, 1e-24))
    return float(hsic_xy / denom)


def heldout_ridge_bidirectional(
    X: np.ndarray,
    Y: np.ndarray,
    ep_ids: np.ndarray,
    seed: int = 42,
    alphas: Tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> Dict[str, float]:
    """Trajectory-disjoint 60/40 Ridge linear prediction X -> Y (with inner val alpha selection)."""
    uniq_eps = np.unique(ep_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq_eps)
    n_tr = int(0.60 * len(perm))
    n_in = int(0.80 * n_tr)
    tr_eps = set(perm[:n_tr].tolist())
    tr_in_eps = set(perm[:n_in].tolist())
    va_in_eps = set(perm[n_in:n_tr].tolist())

    m_tr = np.array([e in tr_eps for e in ep_ids], dtype=bool)
    m_te = ~m_tr
    m_in_tr = np.array([e in tr_in_eps for e in ep_ids], dtype=bool)
    m_in_va = np.array([e in va_in_eps for e in ep_ids], dtype=bool)

    X_f = X.astype(np.float64)
    Y_f = Y.astype(np.float64)

    def _fit_pred(Xtr: np.ndarray, Ytr: np.ndarray, Xev: np.ndarray, alpha: float) -> np.ndarray:
        xm = Xtr.mean(axis=0, keepdims=True)
        ym = Ytr.mean(axis=0, keepdims=True)
        Xc = Xtr - xm
        Yc = Ytr - ym
        D = Xc.shape[1]
        A = Xc.T @ Xc + float(alpha) * np.eye(D, dtype=np.float64)
        W = np.linalg.solve(A, Xc.T @ Yc)
        return (Xev - xm) @ W + ym

    best_alpha = alphas[0]
    best_r2_in = -1e9
    Y_in_va = Y_f[m_in_va]
    var_in = float(np.mean((Y_in_va - Y_in_va.mean(axis=0, keepdims=True)) ** 2))
    for a in alphas:
        pred_in = _fit_pred(X_f[m_in_tr], Y_f[m_in_tr], X_f[m_in_va], a)
        r2_in = 1.0 - float(np.mean((pred_in - Y_in_va) ** 2)) / max(var_in, 1e-12)
        if r2_in > best_r2_in:
            best_r2_in = r2_in
            best_alpha = a

    pred_te = _fit_pred(X_f[m_tr], Y_f[m_tr], X_f[m_te], best_alpha)
    Y_te = Y_f[m_te]
    var_te = float(np.mean((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2))
    mse_te = float(np.mean((pred_te - Y_te) ** 2))
    r2_te = 1.0 - mse_te / max(var_te, 1e-12)
    # Per-sample cosine similarity
    num = np.sum(pred_te * Y_te, axis=-1)
    den = np.maximum(np.linalg.norm(pred_te, axis=-1) * np.linalg.norm(Y_te, axis=-1), 1e-12)
    cos_te = float(np.mean(num / den))
    return {
        "r2": round(r2_te, 4),
        "cos": round(cos_te, 4),
        "best_alpha": float(best_alpha),
        "n_train": int(m_tr.sum()),
        "n_test": int(m_te.sum()),
    }


def audit_item5_repr_and_redundancy(device: torch.device, n_val_policy: int = 1024) -> Dict[str, Any]:
    models_4 = ("lam_base", "d2_e38b", "d3_cell_reuse", "d11_indep")
    out: Dict[str, Any] = {"repr_similarity_and_dual_stream": {}, "policy_branch_zeroing": {}}

    # Part A: Representation CKA & Cross-Trajectory Bidirectional Linear Prediction
    for bm in ("combination", "chain"):
        bm_meta = load_benchmark_metadata_and_actions(bm)
        ep_id_base = int(bm_meta["ep_id_base"])
        val_eps = sorted(list(bm_meta["val_local_eps"]))
        # Subsample ~250 val episodes (~3,000 chunks) deterministically for fast exact CKA/Ridge
        rng = np.random.default_rng(12050 if bm == "combination" else 12051)
        sel_eps = sorted(rng.choice(val_eps, size=min(250, len(val_eps)), replace=False).tolist())

        # Load per-model (N_chunks, 32, 768) for sel_eps
        pooled_ctx: Dict[str, np.ndarray] = {}
        pooled_op: Dict[str, np.ndarray] = {}
        pooled_full: Dict[str, np.ndarray] = {}
        cell_ctx: Dict[str, np.ndarray] = {}
        cell_op: Dict[str, np.ndarray] = {}
        ep_ids_chunk: Optional[np.ndarray] = None
        ep_ids_cell: Optional[np.ndarray] = None

        # Pre-select 4 deterministic spatial cells per chunk for cell-level probe/CKA (2 cam0 + 2 cam1 center)
        sel_cells = np.array([5, 10, 21, 26], dtype=np.int64)

        for mk in models_4:
            pl = torch.load(MODEL_SPECS[mk]["chunk_cache"], map_location="cpu", weights_only=False)
            lat = pl["chunk_latents"]
            spans = pl["ep_chunk_spans"]
            chunks = []
            eids = []
            for ep in sel_eps:
                gid = ep_id_base + ep
                off, ln = spans[gid]
                chunks.append(lat[off : off + ln].float().numpy())
                eids.append(np.full(ln, ep, dtype=np.int64))
            arr = np.concatenate(chunks, axis=0)  # (N, 32, 768)
            if ep_ids_chunk is None:
                ep_ids_chunk = np.concatenate(eids, axis=0)
                ep_ids_cell = np.repeat(ep_ids_chunk, len(sel_cells))
            pooled_ctx[mk] = arr[:, :, :CTX_DIM].mean(axis=1)
            pooled_op[mk] = arr[:, :, CTX_DIM:].mean(axis=1)
            pooled_full[mk] = arr.mean(axis=1)
            cell_ctx[mk] = arr[:, sel_cells, :CTX_DIM].reshape(-1, CTX_DIM)
            cell_op[mk] = arr[:, sel_cells, CTX_DIM:].reshape(-1, OP_DIM)
            del pl, lat, arr

        assert ep_ids_chunk is not None and ep_ids_cell is not None
        # Cross-model CKA (pooled)
        cross_cka: Dict[str, Dict[str, float]] = {}
        for i, m1 in enumerate(models_4):
            for m2 in models_4[i + 1 :]:
                pair_k = f"{m1}__vs__{m2}"
                cross_cka[pair_k] = {
                    "z_ctx_cka": round(linear_cka(pooled_ctx[m1], pooled_ctx[m2]), 4),
                    "z_op_cka": round(linear_cka(pooled_op[m1], pooled_op[m2]), 4),
                    "full_cka": round(linear_cka(pooled_full[m1], pooled_full[m2]), 4),
                }

        # Within-model z_ctx vs z_op CKA & bidirectional held-out Ridge
        within_model: Dict[str, Any] = {}
        for mk in models_4:
            # Norm stats
            ctx_norm = float(np.mean(np.linalg.norm(pooled_ctx[mk], axis=-1)))
            op_norm = float(np.mean(np.linalg.norm(pooled_op[mk], axis=-1)))
            within_model[mk] = {
                "pooled_cka_zctx_zop": round(linear_cka(pooled_ctx[mk], pooled_op[mk]), 4),
                "cell_center4_cka_zctx_zop": round(linear_cka(cell_ctx[mk], cell_op[mk]), 4),
                "pooled_ctx_to_op": heldout_ridge_bidirectional(pooled_ctx[mk], pooled_op[mk], ep_ids_chunk, seed=42),
                "pooled_op_to_ctx": heldout_ridge_bidirectional(pooled_op[mk], pooled_ctx[mk], ep_ids_chunk, seed=42),
                "cell_center4_ctx_to_op": heldout_ridge_bidirectional(cell_ctx[mk], cell_op[mk], ep_ids_cell, seed=42),
                "cell_center4_op_to_ctx": heldout_ridge_bidirectional(cell_op[mk], cell_ctx[mk], ep_ids_cell, seed=42),
                "pooled_zctx_norm": round(ctx_norm, 4),
                "pooled_zop_norm": round(op_norm, 4),
                "pooled_op_over_ctx_norm": round(op_norm / max(ctx_norm, 1e-8), 4),
            }
            wm = within_model[mk]
            print(
                f"  [Item5 Repr {bm:11s} | {mk:14s}] CKA(ctx,op) pool={wm['pooled_cka_zctx_zop']:.4f} "
                f"cell={wm['cell_center4_cka_zctx_zop']:.4f} | "
                f"R2 ctx->op={wm['pooled_ctx_to_op']['r2']:.4f} op->ctx={wm['pooled_op_to_ctx']['r2']:.4f} "
                f"(cell: {wm['cell_center4_ctx_to_op']['r2']:.4f} / {wm['cell_center4_op_to_ctx']['r2']:.4f})",
                flush=True,
            )

        out["repr_similarity_and_dual_stream"][bm] = {
            "n_val_episodes": len(sel_eps),
            "n_chunks": int(len(ep_ids_chunk)),
            "cross_model_cka": cross_cka,
            "within_model": within_model,
        }

    # Part B: Downstream D2CompactPolicy Single-Branch & Joint Dual-Branch Zeroing (seed=42)
    for bm in ("combination", "chain"):
        bm_zero: Dict[str, Any] = {}
        gen = torch.Generator(device="cpu").manual_seed(12345)
        all_noise = torch.randn((n_val_policy, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)

        for mk in models_4:
            cc_path = Path(MODEL_SPECS[mk]["chunk_cache"])
            ckpt = Path(MODEL_SPECS[mk]["s42_policy"][bm])
            bank = D2FrozenChunkS5Bank(
                benchmark=bm, chunk_cache_path=cc_path, device=device, seed=DEFAULT_SEED
            )
            policy, _ = load_d2_policy_from_ckpt(ckpt, device=device)
            policy.eval()

            n_use = min(n_val_policy, bank.num_val_cross_samples())
            valid_idx = bank._val_eval_order[:n_use]
            q_eps = bank.val_episodes[valid_idx]
            q_ks = bank.val_ks[valid_idx]
            d_c1 = bank.val_cross_a[valid_idx]
            ep_gt = p0f_mod._load_stage_and_goal_gt(bm, bank)

            cross_b = bank._gather_batch(q_eps, q_ks, d_c1)
            obs_all = cross_b["obs_4x4"]
            gt_all_np = cross_b["actions_10d"].float().cpu().numpy()
            demo_full = cross_b["precomputed_demo_768"]
            pad_full = cross_b["chunk_pad_mask"]

            z_no_op = demo_full.clone()
            z_no_op[..., CTX_DIM:] = 0.0
            z_no_ctx = demo_full.clone()
            z_no_ctx[..., :CTX_DIM] = 0.0
            z_no_both = torch.zeros_like(demo_full)

            modes = {
                "E0_orig": (demo_full, demo_full, False),
                "KV_zero_zop": (z_no_op, z_no_op, False),
                "K_only_zero_zop": (z_no_op, demo_full, False),
                "V_only_zero_zop": (demo_full, z_no_op, False),
                "KV_zero_zctx": (z_no_ctx, z_no_ctx, False),
                "K_only_zero_zctx": (z_no_ctx, demo_full, False),
                "V_only_zero_zctx": (demo_full, z_no_ctx, False),
                "KV_zero_both": (z_no_both, z_no_both, False),
                "K_only_zero_both": (z_no_both, demo_full, False),
                "V_only_zero_both": (demo_full, z_no_both, False),
                "NoDemo": (None, None, True),
            }

            m_res: Dict[str, Any] = {}
            bs = 128
            for mname, (dk_all, dv_all, is_nd) in modes.items():
                preds, sinks, stg_lifts = [], [], []
                for s in range(0, n_use, bs):
                    e = min(s + bs, n_use)
                    dk = None if is_nd else dk_all[s:e]
                    dv = None if is_nd else dv_all[s:e]
                    pm = None if is_nd else pad_full[s:e]
                    ns = all_noise[s:e].to(device=device, dtype=torch.float32)
                    res = forward_policy_kv_split(
                        policy, obs_all[s:e], dk, dv, pm, ns, no_demo=is_nd
                    )
                    preds.append(res["action_10d"].float().cpu().numpy())
                    sinks.append(res["sink_mass"].float().cpu())
                    if not is_nd and res["chunk_w"] is not None:
                        cw = res["chunk_w"].float().cpu().numpy()
                        for bi in range(e - s):
                            gi = s + bi
                            qe, qk, de = int(q_eps[gi]), int(q_ks[gi]), int(d_c1[gi])
                            qst_arr = ep_gt[qe]["chunk_stage"]
                            dst_arr = ep_gt[de]["chunk_stage"]
                            qs = int(qst_arr[min(qk // 4, len(qst_arr) - 1)])
                            Md = len(dst_arr)
                            sm = dst_arr == qs
                            if sm.any():
                                w_eff = cw[bi, :Md]
                                w_sum = float(w_eff.sum())
                                if w_sum > 1e-6:
                                    stg_lifts.append(float(w_eff[sm].sum() / w_sum) - float(sm.mean()))
                pred_cat = np.concatenate(preds, axis=0)
                am = _action_metrics(pred_cat, gt_all_np[:n_use])
                m_res[mname] = {
                    "mse10": round(float(am["action10_mse"]), 5),
                    "grip_acc_pct": round(float(am["grip_sign_acc"]) * 100.0, 2),
                    "sink_mass": round(float(torch.cat(sinks).mean().item()), 5),
                    "correct_stage_lift": round(float(np.mean(stg_lifts)), 4) if stg_lifts else 0.0,
                }
            e0 = m_res["E0_orig"]["mse10"]
            for mv in m_res.values():
                mv["delta_mse10"] = round(mv["mse10"] - e0, 5)

            # Redundancy & Synergy summary
            def _red(k_op: str, k_ctx: str, k_both: str) -> Dict[str, float]:
                d_op = m_res[k_op]["delta_mse10"]
                d_ctx = m_res[k_ctx]["delta_mse10"]
                d_both = m_res[k_both]["delta_mse10"]
                s_sing = d_op + d_ctx
                return {
                    "delta_zop": round(d_op, 5),
                    "delta_zctx": round(d_ctx, 5),
                    "sum_single": round(s_sing, 5),
                    "delta_both": round(d_both, 5),
                    "redundancy_excess_both_minus_sum": round(d_both - s_sing, 5),
                    "redundancy_ratio_both_over_sum": round(d_both / max(s_sing, 1e-6), 3),
                    "zop_over_zctx_ratio": round(d_op / max(abs(d_ctx), 1e-6), 3),
                }

            m_res["redundancy_summary"] = {
                "KV": _red("KV_zero_zop", "KV_zero_zctx", "KV_zero_both"),
                "K_only": _red("K_only_zero_zop", "K_only_zero_zctx", "K_only_zero_both"),
                "V_only": _red("V_only_zero_zop", "V_only_zero_zctx", "V_only_zero_both"),
                "delta_nodemo": m_res["NoDemo"]["delta_mse10"],
            }
            bm_zero[mk] = m_res
            rs = m_res["redundancy_summary"]["KV"]
            rk = m_res["redundancy_summary"]["K_only"]
            print(
                f"  [Item5 Zero {bm:11s} | {mk:14s}] E0={e0:.5f} | "
                f"KV: Δop={rs['delta_zop']:+.5f} Δctx={rs['delta_zctx']:+.5f} sum={rs['sum_single']:+.5f} "
                f"Δboth={rs['delta_both']:+.5f} (ratio={rs['redundancy_ratio_both_over_sum']:.2f}x) | "
                f"K_only op/ctx={rk['zop_over_zctx_ratio']:.2f}x ratio={rk['redundancy_ratio_both_over_sum']:.2f}x | "
                f"NoDemo={m_res['NoDemo']['delta_mse10']:+.5f}",
                flush=True,
            )
            del bank, policy, cross_b, obs_all, gt_all_np, demo_full, pad_full, z_no_op, z_no_ctx, z_no_both
            torch.cuda.empty_cache()

        out["policy_branch_zeroing"][bm] = bm_zero

    return out


# ---------------------------------------------------------------------------
# Item 6: Historical Pure DINO & All Core Checkpoint/Cache/Eval Consistency
# ---------------------------------------------------------------------------

def _verify_eval_dir(eval_dir: Path, benchmark: str) -> Dict[str, Any]:
    res: Dict[str, Any] = {"eval_dir": str(eval_dir), "exists": eval_dir.is_dir(), "protocols": {}}
    if not eval_dir.is_dir():
        return res
    for proto in ("default", "shifted", "counterfactual", "no_demo"):
        pdir = eval_dir / proto
        sp = pdir / "test_summary.json"
        cp = pdir / "rollout_results.csv"
        if not sp.is_file():
            res["protocols"][proto] = {"present": False}
            continue
        s = json.loads(sp.read_text())
        csv_rows = list(csv.DictReader(cp.open())) if cp.is_file() else []
        n_trials = int(s["trials"])
        csv_ok = (len(csv_rows) == n_trials)
        if benchmark == "combination":
            succ_s = int(s["successes"])
            succ_csv = sum(1 for r in csv_rows if str(r["success"]).lower() == "true") if csv_rows else -1
            per_task_sum = sum(int(v["successes"]) for v in s.get("per_task", {}).values())
            fail_sum = sum(int(v) for v in s.get("failure_types", {}).values())
            bib_s = sum(int(v["successes"]) for k, v in s.get("per_task", {}).items() if "bowl_2" in k or "bowl_1" in k or "on_the_bowl" in k or "in_the_bowl" in k or "bowl_in_bowl" in str(v.get("category", "")))
            # Exact BiB check from csv category
            if csv_rows:
                bib_csv_n = sum(1 for r in csv_rows if "bowl_in_bowl" in str(r.get("category", "")))
                bib_csv_s = sum(
                    1 for r in csv_rows
                    if "bowl_in_bowl" in str(r.get("category", "")) and str(r["success"]).lower() == "true"
                )
            else:
                bib_csv_n, bib_csv_s = 0, 0
            consistent = (
                csv_ok
                and (succ_s == succ_csv)
                and (per_task_sum == succ_s)
                and (fail_sum == n_trials)
            )
            res["protocols"][proto] = {
                "present": True,
                "trials": n_trials,
                "successes": succ_s,
                "sr_pct": round(100.0 * succ_s / max(n_trials, 1), 2),
                "bib_n": bib_csv_n,
                "bib_succ": bib_csv_s,
                "failure_types": s.get("failure_types", {}),
                "consistent": bool(consistent),
            }
        else:
            dfr_s = int(s.get("demo_following_successes", s["successes"]))
            orig_s = int(s.get("orig_task_successes", 0))
            dfr_csv = sum(1 for r in csv_rows if str(r["demo_following_success"]).lower() == "true") if csv_rows else -1
            per_task_sum = sum(int(v.get("demo_following_successes", 0)) for v in s.get("per_task", {}).values())
            fail_sum = sum(int(v) for v in s.get("failure_types", {}).values())
            consistent = (
                csv_ok
                and (dfr_s == dfr_csv)
                and (per_task_sum == dfr_s)
                and (fail_sum == n_trials)
            )
            res["protocols"][proto] = {
                "present": True,
                "trials": n_trials,
                "dfr_successes": dfr_s,
                "dfr_pct": round(100.0 * dfr_s / max(n_trials, 1), 2),
                "orig_successes": orig_s,
                "orig_pct": round(100.0 * orig_s / max(n_trials, 1), 2),
                "step1_ever_pct": round(100.0 * float(s.get("step1_ever_rate", 0.0)), 2),
                "failure_types": s.get("failure_types", {}),
                "consistent": bool(consistent),
            }
    # Pooled check
    p_def = res["protocols"].get("default", {})
    p_shf = res["protocols"].get("shifted", {})
    if p_def.get("present") and p_shf.get("present"):
        if benchmark == "combination":
            tot = p_def["trials"] + p_shf["trials"]
            suc = p_def["successes"] + p_shf["successes"]
            bib_n = p_def["bib_n"] + p_shf["bib_n"]
            bib_s = p_def["bib_succ"] + p_shf["bib_succ"]
            res["pooled"] = {
                "trials": tot,
                "successes": suc,
                "sr_pct": round(100.0 * suc / max(tot, 1), 2),
                "bib_sr_pct": round(100.0 * bib_s / max(bib_n, 1), 2),
                "nonbib_sr_pct": round(100.0 * (suc - bib_s) / max(tot - bib_n, 1), 2),
            }
        else:
            tot = p_def["trials"] + p_shf["trials"]
            suc = p_def["dfr_successes"] + p_shf["dfr_successes"]
            res["pooled"] = {
                "trials": tot,
                "dfr_successes": suc,
                "sr_pct": round(100.0 * suc / max(tot, 1), 2),
            }
    return res


def audit_item6_historical_consistency() -> Dict[str, Any]:
    out: Dict[str, Any] = {"models": {}, "all_consistent": True}
    for mk in ("raw_125hz", "lam_base", "d2_e38b", "d3_cell_reuse", "d11_indep"):
        spec = MODEL_SPECS[mk]
        entry: Dict[str, Any] = {"label": spec["label"]}
        if spec["encoder_ckpt"] is not None:
            ep = Path(spec["encoder_ckpt"])
            entry["encoder_ckpt_exists"] = ep.is_file()
            entry["encoder_ckpt_mb"] = round(ep.stat().st_size / 1e6, 2) if ep.is_file() else 0.0
        if spec["chunk_cache"] is not None:
            cp = Path(spec["chunk_cache"])
            entry["chunk_cache_exists"] = cp.is_file()
            if cp.is_file():
                pl = torch.load(cp, map_location="cpu", weights_only=False)
                entry["chunk_cache_shape"] = list(pl["chunk_latents"].shape)
                entry["chunk_cache_dtype"] = str(pl["chunk_latents"].dtype)
                entry["chunk_cache_n_eps"] = len(pl["ep_chunk_spans"])
                del pl
        for bm in ("combination", "chain"):
            pol_p = Path(spec["s42_policy"][bm])
            ev_p = Path(spec["s42_eval"][bm])
            pol_info: Dict[str, Any] = {"ckpt_exists": pol_p.is_file()}
            if pol_p.is_file():
                pl = torch.load(pol_p, map_location="cpu", weights_only=False)
                sd = pl["policy_state_dict"]
                pol_info["n_params"] = int(sum(v.numel() for v in sd.values()))
                pol_info["global_step"] = int(pl.get("global_step", -1))
                pol_info["val_cross_mse10"] = round(
                    float(pl.get("val_metrics", {}).get("ddim", {}).get("cross", {}).get("action10_mse", -1.0)), 5
                )
                del pl
            ev_info = _verify_eval_dir(ev_p, bm)
            for pr_v in ev_info.get("protocols", {}).values():
                if pr_v.get("present") and not pr_v.get("consistent", True):
                    out["all_consistent"] = False
            entry[f"{bm}_policy"] = pol_info
            entry[f"{bm}_eval"] = ev_info
        out["models"][mk] = entry
    return out


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-val-policy", type=int, default=1024)
    p.add_argument("--n-d11-batches", type=int, default=4)
    args = p.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[D12 Phase 0] Running full audit on {device}", flush=True)

    res: Dict[str, Any] = {"strict_val_only": True, "device": str(device)}

    print("\n--- [Phase 0] Item 1 & Item 4: Architecture & Control Loop ---", flush=True)
    res.update(audit_item1_and_item4())

    print("\n--- [Phase 0] Item 2: D3 Active-Cell Top-8 & bg_floor=0.05 Scope ---", flush=True)
    res["item2_d3_active_cell_scope"] = audit_item2_d3_gating(device)
    print(json.dumps(res["item2_d3_active_cell_scope"]["empirical_cache_norms"], indent=2), flush=True)

    print("\n--- [Phase 0] Item 3: D11 Non-Active Cell Attention & Gradient Share ---", flush=True)
    res["item3_d11_nonactive_attn_grad"] = audit_item3_d11_attn_and_grad(device, n_batches=args.n_d11_batches)
    print(json.dumps(res["item3_d11_nonactive_attn_grad"], indent=2), flush=True)

    print("\n--- [Phase 0] Item 5: Representation CKA, Bidirectional Prediction & Joint Zeroing ---", flush=True)
    res["item5_dual_stream_redundancy"] = audit_item5_repr_and_redundancy(device, n_val_policy=args.n_val_policy)

    print("\n--- [Phase 0] Item 6: Historical Pure DINO & Core Checkpoints/Eval Consistency ---", flush=True)
    res["item6_historical_consistency"] = audit_item6_historical_consistency()
    print(f"[Phase 0 Item 6] all_consistent={res['item6_historical_consistency']['all_consistent']}", flush=True)

    res["elapsed_sec"] = round(time.monotonic() - t0, 1)
    out_json = D12_PHASE0_DIR / "phase0_audit.json"
    atomic_write_json(res, out_json)

    # Save concise CSV for Item 5 dual-stream redundancy table
    csv_path = D12_PHASE0_DIR / "phase0_dual_stream_summary.csv"
    rows = []
    for bm in ("combination", "chain"):
        wm = res["item5_dual_stream_redundancy"]["repr_similarity_and_dual_stream"][bm]["within_model"]
        pz = res["item5_dual_stream_redundancy"]["policy_branch_zeroing"][bm]
        for mk in ("lam_base", "d2_e38b", "d3_cell_reuse", "d11_indep"):
            r_kv = pz[mk]["redundancy_summary"]["KV"]
            r_k = pz[mk]["redundancy_summary"]["K_only"]
            r_v = pz[mk]["redundancy_summary"]["V_only"]
            rows.append({
                "benchmark": bm,
                "model": mk,
                "cka_pool_ctx_op": wm[mk]["pooled_cka_zctx_zop"],
                "cka_cell_ctx_op": wm[mk]["cell_center4_cka_zctx_zop"],
                "ridge_pool_ctx_to_op_r2": wm[mk]["pooled_ctx_to_op"]["r2"],
                "ridge_pool_op_to_ctx_r2": wm[mk]["pooled_op_to_ctx"]["r2"],
                "ridge_cell_ctx_to_op_r2": wm[mk]["cell_center4_ctx_to_op"]["r2"],
                "ridge_cell_op_to_ctx_r2": wm[mk]["cell_center4_op_to_ctx"]["r2"],
                "E0_mse10": pz[mk]["E0_orig"]["mse10"],
                "KV_delta_zop": r_kv["delta_zop"],
                "KV_delta_zctx": r_kv["delta_zctx"],
                "KV_sum_single": r_kv["sum_single"],
                "KV_delta_both": r_kv["delta_both"],
                "KV_redundancy_excess": r_kv["redundancy_excess_both_minus_sum"],
                "KV_redundancy_ratio": r_kv["redundancy_ratio_both_over_sum"],
                "K_only_zop_over_zctx": r_k["zop_over_zctx_ratio"],
                "K_only_redundancy_ratio": r_k["redundancy_ratio_both_over_sum"],
                "V_only_redundancy_ratio": r_v["redundancy_ratio_both_over_sum"],
                "delta_nodemo": pz[mk]["NoDemo"]["delta_mse10"],
            })
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n[D12 Phase 0 DONE] Saved -> {out_json} & {csv_path} in {res['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
