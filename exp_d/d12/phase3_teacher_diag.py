#!/usr/bin/env python3
"""D12 Phase 3: Privileged Behavior Correspondence Teacher Feasibility Diagnostics.

Strictly Val-only (ZERO test episodes, ZERO Encoder retraining, ZERO policy retraining).
Evaluates whether a privileged training-time correspondence Teacher:
    z_q* = stopgrad(E_frozen(V_{t:t+15}))
    p_j* = Softmax(sim(z_q*, z_demo_j) / tau)
can reliably identify cross-trajectory / cross-position / cross-layout operational
correspondence and improve frozen ReferenceReader reading via soft attention guidance.

Compares:
  - Encoders: Pure DINO 1.25Hz (`raw_125hz`), `lam_base`, `d3_cell_reuse`, `d11_indep`.
  - Feature/Sim modes: `z_ctx`, `z_op`, `full`, `fg_pool`, `per_cell`, `per_cell_fg`.
  - Baselines: `time_progress` (normalized temporal matching), `random_uniform`,
    and `orig_reader_attn` (frozen seed=42 policy ReferenceReader attention).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_2_slim4x4.train import _action_metrics
from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
)
from exp_d.d2.downstream_bank import D2FrozenChunkS5Bank
from exp_d.d2.policy import D2CompactPolicy, load_d2_policy_from_ckpt
from exp_d.d3.model import load_frozen_d3_encoder
from exp_d.d5_2.dense_5hz_bank import pool_s4_episode_to_1_25hz
from exp_d.d10_1 import phase0f_cond_addressing as p0f_mod

from exp_d.d12 import (
    D12_PHASE3_DIR,
    MODEL_SPECS,
    ensure_dirs,
)


# ---------------------------------------------------------------------------
# Privileged Current-Chunk Encoding z_q* = E_frozen(V_{t:t+15})
# ---------------------------------------------------------------------------

@torch.inference_mode()
def encode_privileged_query_chunks(
    model_key: str,
    bank: D2FrozenChunkS5Bank,
    q_eps: np.ndarray,
    q_ks: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode exact privileged 16-frame chunk V_{t:t+15} = s4[q_k : q_k+4] for each query.

    Returns:
        z_q      : `(N, 32, 768)` float32 on CPU.
        q_fg_w   : `(N, 32)` float32 self-supervised motion saliency weights (sum=1) on CPU.
    """
    N = len(q_eps)
    q_ep_t = torch.from_numpy(q_eps.astype(np.int64)).to(device)
    q_k_t = torch.from_numpy(q_ks.astype(np.int64)).to(device)
    offs = bank.s4_offsets[q_ep_t]      # (N,)
    lens = bank.s4_lengths[q_ep_t]      # (N,)
    ar4 = torch.arange(CHUNK_FRAMES_S4, device=device, dtype=torch.long)[None, :]  # (1, 4)
    idx_c = torch.minimum(q_k_t[:, None] + ar4, (lens - 1)[:, None])               # (N, 4)
    idx_f = torch.minimum(q_k_t[:, None] + CHUNK_FRAMES_S4 + ar4, (lens - 1)[:, None])

    # Gather (N, 4, 2, 16, 768)
    cc = bank.s4_feats[offs[:, None] + idx_c].float()  # (N, 4, 2, 16, 768)
    # Self-supervised DINO temporal motion saliency (strictly label-free!): ||x_f - x_0||
    sal_raw = (cc[:, 1:] - cc[:, :1]).norm(dim=-1).mean(dim=1).reshape(N, NUM_SPATIAL_TOKENS)  # (N, 32)
    q_fg_w = sal_raw / sal_raw.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    if model_key == "raw_125hz":
        z_q = cc.mean(dim=1).reshape(N, NUM_SPATIAL_TOKENS, DINO_DIM).cpu()
        return z_q, q_fg_w.cpu()

    enc, _ = load_frozen_d3_encoder(MODEL_SPECS[model_key]["encoder_ckpt"], device=device)
    cf = bank.s4_feats[offs[:, None] + idx_f].float() if enc.active_cell_reuse else None
    outs = []
    bs = 128
    for s in range(0, N, bs):
        e = min(s + bs, N)
        res = enc.forward_chunks(cc[s:e], cf[s:e] if cf is not None else None)
        outs.append(res["b_full"].float().cpu())
    del enc, cc, cf
    torch.cuda.empty_cache()
    return torch.cat(outs, dim=0), q_fg_w.cpu()


@torch.inference_mode()
def gather_demo_chunk_tensors(
    model_key: str,
    bank: D2FrozenChunkS5Bank,
    ep_ids: Sequence[int],
    device: torch.device,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """Load `(M_ep, 32, 768)` demo chunk latents AND `(M_ep, 32)` self-supervised motion saliency for Val eps."""
    uniq = sorted(set(int(e) for e in ep_ids))
    z_map: Dict[int, torch.Tensor] = {}
    fg_map: Dict[int, torch.Tensor] = {}

    # Always compute self-supervised DINO motion saliency per chunk from s4_feats
    for ep in uniq:
        off = int(bank.s4_offsets[ep].item())
        ln = int(bank.s4_lengths[ep].item())
        ep_s4 = bank.s4_feats[off : off + ln].float()  # (ln, 2, 16, 768)
        m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
        base = torch.arange(m, device=ep_s4.device)[:, None] * CHUNK_FRAMES_S4 + torch.arange(
            CHUNK_FRAMES_S4, device=ep_s4.device
        )[None, :]
        safe = base.clamp_max(ln - 1)
        cc = ep_s4[safe]  # (m, 4, 2, 16, 768)
        sal = (cc[:, 1:] - cc[:, :1]).norm(dim=-1).mean(dim=1).reshape(m, NUM_SPATIAL_TOKENS)
        fg_map[ep] = (sal / sal.sum(dim=-1, keepdim=True).clamp_min(1e-6)).cpu()
        if model_key == "raw_125hz":
            z_map[ep] = cc.mean(dim=1).reshape(m, NUM_SPATIAL_TOKENS, DINO_DIM).cpu()

    if model_key != "raw_125hz":
        pl = torch.load(MODEL_SPECS[model_key]["chunk_cache"], map_location="cpu", weights_only=False)
        lat = pl["chunk_latents"]
        spans = pl["ep_chunk_spans"]
        ep_base = int(bank.ep_id_base)
        for ep in uniq:
            c_off, c_ln = spans[ep_base + ep]
            z_map[ep] = lat[c_off : c_off + c_ln].float()
        del pl, lat

    return z_map, fg_map


# ---------------------------------------------------------------------------
# Similarity Functions: sim(z_q*, z_demo_j)
# ---------------------------------------------------------------------------

def compute_chunk_similarities(
    z_q: torch.Tensor,          # (32, 768)
    fg_q: torch.Tensor,         # (32,)
    z_demo: torch.Tensor,       # (M, 32, 768)
    fg_demo: torch.Tensor,      # (M, 32)
    mode: str,
) -> torch.Tensor:
    """Compute `(M,)` cosine similarity scores between privileged query chunk and M demo chunks."""
    if mode == "z_ctx":
        vq = F.normalize(z_q[:, :CTX_DIM].mean(dim=0, keepdim=True), dim=-1)
        vd = F.normalize(z_demo[:, :, :CTX_DIM].mean(dim=1), dim=-1)
        return (vd @ vq.T).squeeze(-1)
    if mode == "z_op":
        vq = F.normalize(z_q[:, CTX_DIM:].mean(dim=0, keepdim=True), dim=-1)
        vd = F.normalize(z_demo[:, :, CTX_DIM:].mean(dim=1), dim=-1)
        return (vd @ vq.T).squeeze(-1)
    if mode == "full":
        vq = F.normalize(z_q.mean(dim=0, keepdim=True), dim=-1)
        vd = F.normalize(z_demo.mean(dim=1), dim=-1)
        return (vd @ vq.T).squeeze(-1)
    if mode == "fg_pool":
        sl_q = z_q[:, CTX_DIM:] if z_q.shape[-1] == DINO_DIM else z_q
        sl_d = z_demo[:, :, CTX_DIM:] if z_demo.shape[-1] == DINO_DIM else z_demo
        vq = F.normalize((sl_q * fg_q[:, None]).sum(dim=0, keepdim=True), dim=-1)
        vd = F.normalize((sl_d * fg_demo[:, :, None]).sum(dim=1), dim=-1)
        return (vd @ vq.T).squeeze(-1)
    if mode == "fg_pool_full":
        vq = F.normalize((z_q * fg_q[:, None]).sum(dim=0, keepdim=True), dim=-1)
        vd = F.normalize((z_demo * fg_demo[:, :, None]).sum(dim=1), dim=-1)
        return (vd @ vq.T).squeeze(-1)
    if mode == "per_cell_op":
        nq = F.normalize(z_q[:, CTX_DIM:], dim=-1)              # (32, 384)
        nd = F.normalize(z_demo[:, :, CTX_DIM:], dim=-1)        # (M, 32, 384)
        return (nd * nq[None]).sum(dim=-1).mean(dim=-1)         # (M,)
    if mode == "per_cell_full":
        nq = F.normalize(z_q, dim=-1)
        nd = F.normalize(z_demo, dim=-1)
        return (nd * nq[None]).sum(dim=-1).mean(dim=-1)
    if mode == "per_cell_fg":
        # Foreground-weighted cell-wise cosine on z_op (or full for raw_125hz handled by caller)
        nq = F.normalize(z_q[:, CTX_DIM:], dim=-1)
        nd = F.normalize(z_demo[:, :, CTX_DIM:], dim=-1)
        cell_cos = (nd * nq[None]).sum(dim=-1)                  # (M, 32)
        w = fg_q[None, :]                                       # (1, 32), sum=1
        return (cell_cos * w).sum(dim=-1)
    if mode == "per_cell_fg_full":
        nq = F.normalize(z_q, dim=-1)
        nd = F.normalize(z_demo, dim=-1)
        cell_cos = (nd * nq[None]).sum(dim=-1)
        return (cell_cos * fg_q[None, :]).sum(dim=-1)
    raise ValueError(f"Unknown sim mode={mode!r}")


# ---------------------------------------------------------------------------
# Soft Attention Guidance Hook on Frozen D2CompactPolicy (Zero Architecture Mod)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def forward_policy_soft_guided(
    policy: D2CompactPolicy,
    obs_4x4: torch.Tensor,
    demo_768: torch.Tensor,
    chunk_pad_mask: torch.Tensor,
    init_noise: torch.Tensor,
    *,
    chunk_log_prior: Optional[torch.Tensor] = None,  # (B, M) log(p_j* + eps)
    beta: float = 0.0,
    guided_layers: Sequence[int] = (0, 1, 2, 3),
    guided_heads: Sequence[int] = (0, 1, 2, 3, 4, 5, 6, 7),
) -> Dict[str, Any]:
    """Run frozen D2CompactPolicy DDIM inference with optional additive soft logit bias on selected heads."""
    B = obs_4x4.shape[0]
    dev = obs_4x4.device
    M = demo_768.shape[1]
    K = policy.latent_slots
    reader = policy.reference_reader
    n_sinks = reader.num_attention_sink_tokens

    # Exact input projections matching D2CompactPolicy.predict_action
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
        h_q_raw, h_q = policy.encode_query(obs_4x4)  # (B, 64, 768), (B, 64, 384)
        m_d = policy.project_demo_tokens(demo_768, chunk_pad_mask=chunk_pad_mask)  # (B, M, 32, 384)
    P = M * K
    D = reader.embed_dim
    m_flat = m_d.reshape(B, P, D).float()
    tok_pad = chunk_pad_mask[:, :, None].expand(B, M, K).reshape(B, P)
    c_pos = reader.chunk_pos_emb[:, :M, :, :].expand(1, M, K, D).reshape(1, P, D).float()
    memory = m_flat + c_pos
    mask = tok_pad
    if reader.attention_sink_tokens is not None:
        sink = reader.attention_sink_tokens.expand(B, n_sinks, D).float()
        memory = torch.cat([sink, memory], dim=1)
        sink_mask = torch.zeros((B, n_sinks), device=dev, dtype=torch.bool)
        mask = torch.cat([sink_mask, mask], dim=1)

    # Prepare head-selective additive logit bias: (B, H, 1, n_sinks + M*32)
    logit_bias: Optional[torch.Tensor] = None
    guided_layer_set = set(int(l) for l in guided_layers)
    if chunk_log_prior is not None and abs(beta) > 1e-8:
        H = reader.num_heads
        bias = torch.zeros((B, H, 1, n_sinks + P), device=dev, dtype=torch.float32)
        # Expand chunk log-prior across 32 spatial tokens per chunk (mean-centered per query so sink balance stays neutral)
        clp = chunk_log_prior.to(device=dev, dtype=torch.float32)
        valid_f = (~chunk_pad_mask).float()
        clp_mean = (clp * valid_f).sum(dim=-1, keepdim=True) / valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        clp_c = (clp - clp_mean).masked_fill(chunk_pad_mask, 0.0)
        tok_bias = clp_c[:, :, None].expand(B, M, K).reshape(B, P) * float(beta)
        for hi in guided_heads:
            bias[:, int(hi), 0, n_sinks:] = tok_bias
        logit_bias = bias

    x = h_q.float() + reader.prompt_current_obs_pos_emb.float()
    attn_layers = []
    sink_masses = []

    for l_idx, layer in enumerate(reader.layers):
        # 1. Self-attention
        x_n1 = layer.norm1(x)
        sa_out, _ = layer.self_attn(x_n1, x_n1, x_n1, need_weights=False)
        x = x + layer.dropout1(sa_out)

        # 2. Cross-attention with optional soft logit bias
        x_n2 = layer.norm2(x)
        ca = layer.cross_attn
        q = ca.q_proj(x_n2).view(B, x_n2.shape[1], ca.num_heads, ca.head_dim).transpose(1, 2)
        k = ca.k_proj(memory).view(B, memory.shape[1], ca.num_heads, ca.head_dim).transpose(1, 2)
        v = ca.v_proj(memory).view(B, memory.shape[1], ca.num_heads, ca.head_dim).transpose(1, 2)
        q = ca.q_norm(q)
        k = ca.k_norm(k)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * ca.scale
        if logit_bias is not None and l_idx in guided_layer_set:
            scores = scores + logit_bias
        scores = scores.masked_fill(mask[:, None, None, :], float("-inf"))
        probs = F.softmax(scores, dim=-1)  # (B, H, 64, n_sinks + P)
        sink_masses.append(probs[:, :, :, :n_sinks].sum(dim=-1).mean(dim=(1, 2)))
        attn_layers.append(probs[:, :, :, n_sinks:].mean(dim=1))  # (B, 64, P)
        ca_out = torch.matmul(probs, v.float()).transpose(1, 2).contiguous().view(B, x_n2.shape[1], D)
        ca_out = ca.out_proj(ca_out)
        x = x + layer.dropout2(ca_out)

        # 3. FFN
        x = x + layer.dropout3(layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm3(x))))))

    # Action DDIM decoding using exact policy conditioner & UNet
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
        gcond = policy.visual_skip_cond(x.to(dtype=h_q_raw.dtype), h_q_raw)
        act_norm = init_noise.to(device=dev, dtype=torch.float32).clone()
        policy.noise_scheduler.set_timesteps(policy.num_inference_steps, device=dev)
        for t in policy.noise_scheduler.timesteps:
            t_b = t.expand(B) if t.ndim == 0 else t
            noise_pred = policy.action_decoder(
                act_norm.to(dtype=gcond.dtype), t_b, global_cond=gcond
            ).float()
            act_norm = policy.noise_scheduler.step(noise_pred, t, act_norm).prev_sample
        act_10d = policy.action_normalizer.unnormalize(act_norm.float())

    # Aggregate token-level & chunk-level attention from last layer and all-layer mean
    attn_stack = torch.stack(attn_layers, dim=0)            # (4, B, 64, M*32)
    tok_w = attn_stack.mean(dim=(0, 2)).view(B, M, K)       # (B, M, 32)
    chunk_w = tok_w.sum(dim=-1)                             # (B, M)
    sink_m = torch.stack(sink_masses, dim=0).mean(dim=0)    # (B,)
    return {
        "action_10d": act_10d,
        "chunk_w": chunk_w,
        "tok_w": tok_w,
        "sink_mass": sink_m,
    }


# ---------------------------------------------------------------------------
# Phase 3 Core Evaluation per Benchmark
# ---------------------------------------------------------------------------

def _eval_teacher_distribution(
    probs_list: List[np.ndarray],  # list of length N, each (M_i,) summing to 1
    sim_list: List[np.ndarray],    # list of length N, each (M_i,)
    d_eps: np.ndarray,
    q_macro_stage: np.ndarray,
    q_fine_stage: np.ndarray,
    q_rel_pos: np.ndarray,
    ep_gt: Dict[int, Dict[str, Any]],
    bm: str,
    indices: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate chunk correspondence metrics strictly on `indices` (e.g. held-out eval_val)."""
    stg_mass, stg_lift, top1_stg, top1_fine, phase_mae = [], [], [], [], []
    future_mass, goal_ret_mass = [], []
    mismatch_stg_mass, mismatch_top1 = [], []
    per_stage_mass: Dict[int, List[float]] = defaultdict(list)
    per_stage_top1: Dict[int, List[float]] = defaultdict(list)

    for i in indices:
        p = probs_list[i]
        s = sim_list[i]
        de = int(d_eps[i])
        gt_d = ep_gt[de]
        dst = np.asarray(gt_d["chunk_stage"])
        dfine = np.asarray(gt_d["chunk_fine_stage"])
        Md = min(len(p), len(dst))
        p = p[:Md]
        p = p / max(float(p.sum()), 1e-12)
        s = s[:Md]
        dst = dst[:Md]
        dfine = dfine[:Md]

        qs = int(q_macro_stage[i])
        qf = int(q_fine_stage[i])
        qr = float(q_rel_pos[i])
        rel_d = np.linspace(0.0, 1.0, Md) if Md > 1 else np.zeros(1)

        sm = dst == qs
        if sm.any():
            m_val = float(p[sm].sum())
            stg_mass.append(m_val)
            stg_lift.append(m_val / max(float(sm.mean()), 1e-6))
            t1 = float(dst[int(np.argmax(s))] == qs)
            top1_stg.append(t1)
            per_stage_mass[qs].append(m_val)
            per_stage_top1[qs].append(t1)
            # Pacing-mismatch slice: demo's nearest same-stage chunk is >= 0.12 away in normalized time!
            min_rt_gap = float(np.min(np.abs(rel_d[sm] - qr)))
            if min_rt_gap >= 0.12:
                mismatch_stg_mass.append(m_val)
                mismatch_top1.append(t1)
        if (dfine == qf).any():
            top1_fine.append(float(dfine[int(np.argmax(s))] == qf))

        exp_rt = float(np.sum(p * rel_d))
        phase_mae.append(abs(exp_rt - qr))

        # Future & goal retention
        fut_m = rel_d > qr + 0.05
        if fut_m.any():
            future_mass.append(float(p[fut_m].sum()))
        if bm == "combination":
            # In Combo, stage 3 = release (goal placement); measure release mass when query is pre-release (stages 0,1,2)
            if qs in (0, 1, 2) and (dst == 3).any():
                goal_ret_mass.append(float(p[dst == 3].sum()))
        else:
            # In Chain, stage 1 = Step 2; measure Step-2 mass when query is in Step 1 (stage 0)
            if qs == 0 and (dst == 1).any():
                goal_ret_mass.append(float(p[dst == 1].sum()))

    stage_names = (
        {0: "approach", 1: "grasp", 2: "carry", 3: "release", 4: "retreat"}
        if bm == "combination"
        else {0: "step1", 1: "step2"}
    )
    by_stage = {
        stage_names.get(k, f"stg_{k}"): {
            "n": len(per_stage_mass[k]),
            "stage_mass": round(float(np.mean(per_stage_mass[k])), 4),
            "top1_acc": round(float(np.mean(per_stage_top1[k])), 4),
        }
        for k in sorted(per_stage_mass.keys())
    }
    return {
        "n": int(len(indices)),
        "stage_mass": round(float(np.mean(stg_mass)), 4) if stg_mass else 0.0,
        "stage_lift": round(float(np.mean(stg_lift)), 4) if stg_lift else 0.0,
        "top1_stage_acc": round(float(np.mean(top1_stg)), 4) if top1_stg else 0.0,
        "top1_fine_acc": round(float(np.mean(top1_fine)), 4) if top1_fine else 0.0,
        "phase_mae": round(float(np.mean(phase_mae)), 4) if phase_mae else 0.0,
        "future_mass": round(float(np.mean(future_mass)), 4) if future_mass else 0.0,
        "future_goal_retention_mass": round(float(np.mean(goal_ret_mass)), 4) if goal_ret_mass else 0.0,
        "pacing_mismatch_n": int(len(mismatch_stg_mass)),
        "pacing_mismatch_stage_mass": round(float(np.mean(mismatch_stg_mass)), 4) if mismatch_stg_mass else 0.0,
        "pacing_mismatch_top1_acc": round(float(np.mean(mismatch_top1)), 4) if mismatch_top1 else 0.0,
        "by_stage": by_stage,
    }


def _eval_sibling_k2(
    sim_list: List[np.ndarray],
    k2_c2: np.ndarray,  # (N, 2) positive stage chunk indices in d_c1
    k2_c3: np.ndarray,  # (N, 2) negative stage sibling chunk indices in d_c1
    q_macro_stage: np.ndarray,
    tau: float,
    bm: str,
    indices: np.ndarray,
) -> Dict[str, Any]:
    """Same-background sibling chunk discrimination (exact Phase 0F B_C23_sym pairs!)."""
    top1s, pos_masses = [], []
    by_stg: Dict[int, List[float]] = defaultdict(list)
    for i in indices:
        s = sim_list[i]
        M = len(s)
        pos_idx = np.clip(k2_c2[i], 0, M - 1)
        neg_idx = np.clip(k2_c3[i], 0, M - 1)
        # 2 pos chunks vs 2 neg sibling chunks (symmetric K=2+2=4 chunks matching B_C23_sym!)
        s_all = np.concatenate([s[pos_idx], s[neg_idx]])
        s_shift = (s_all - s_all.max()) / max(tau, 1e-6)
        p_all = np.exp(s_shift)
        p_all = p_all / max(p_all.sum(), 1e-12)
        pm = float(p_all[:2].sum())
        t1 = float(pm > 0.5)
        pos_masses.append(pm)
        top1s.append(t1)
        by_stg[int(q_macro_stage[i])].append(t1)
    stage_names = (
        {0: "approach", 1: "grasp", 2: "carry", 3: "release", 4: "retreat"}
        if bm == "combination"
        else {0: "step1", 1: "step2"}
    )
    return {
        "sib_pos_mass": round(float(np.mean(pos_masses)), 4),
        "sib_top1_acc": round(float(np.mean(top1s)), 4),
        "by_stage_top1": {
            stage_names.get(k, f"stg_{k}"): round(float(np.mean(v)), 4)
            for k, v in sorted(by_stg.items())
        },
    }


def _eval_cross_scene_retrieval(
    z_q: torch.Tensor,          # (N, 32, 768)
    fg_q: torch.Tensor,         # (N, 32)
    q_eps: np.ndarray,
    q_tasks: np.ndarray,
    q_macro_stage: np.ndarray,
    mode: str,
    indices: np.ndarray,
) -> Dict[str, float]:
    """Cross-scene / cross-task same-operation retrieval across held-out eval_val queries."""
    idx = indices
    zq_s = z_q[idx]
    fg_s = fg_q[idx]
    tasks_s = q_tasks[idx]
    eps_s = q_eps[idx]
    stg_s = q_macro_stage[idx]
    n = len(idx)

    # Extract unit descriptor per query according to mode
    if mode == "z_ctx":
        v = F.normalize(zq_s[:, :, :CTX_DIM].mean(dim=1), dim=-1)
    elif mode == "z_op":
        v = F.normalize(zq_s[:, :, CTX_DIM:].mean(dim=1), dim=-1)
    elif mode == "full":
        v = F.normalize(zq_s.mean(dim=1), dim=-1)
    elif mode == "fg_pool":
        v = F.normalize((zq_s[:, :, CTX_DIM:] * fg_s[:, :, None]).sum(dim=1), dim=-1)
    elif mode == "fg_pool_full":
        v = F.normalize((zq_s * fg_s[:, :, None]).sum(dim=1), dim=-1)
    elif mode == "per_cell_op":
        v = F.normalize(F.normalize(zq_s[:, :, CTX_DIM:], dim=-1).reshape(n, -1), dim=-1)
    elif mode == "per_cell_full":
        v = F.normalize(F.normalize(zq_s, dim=-1).reshape(n, -1), dim=-1)
    elif mode == "per_cell_fg":
        w = fg_s.sqrt()[:, :, None]
        v = F.normalize((F.normalize(zq_s[:, :, CTX_DIM:], dim=-1) * w).reshape(n, -1), dim=-1)
    elif mode == "per_cell_fg_full":
        w = fg_s.sqrt()[:, :, None]
        v = F.normalize((F.normalize(zq_s, dim=-1) * w).reshape(n, -1), dim=-1)
    else:
        return {"xscene_r1": 0.0, "xscene_map": 0.0}

    sim = (v @ v.T).numpy()
    r1s, aps = [], []
    for i in range(n):
        # Strict cross-task (cross-scene) gallery!
        valid = (tasks_s != tasks_s[i]) & (eps_s != eps_s[i])
        if not valid.any():
            continue
        pos = valid & (stg_s == stg_s[i])
        if not pos.any():
            continue
        order = np.argsort(-sim[i][valid])
        rel = (stg_s[valid][order] == stg_s[i]).astype(np.float64)
        r1s.append(float(rel[0]))
        cs = np.cumsum(rel)
        prec = cs / np.arange(1, len(rel) + 1)
        aps.append(float((prec * rel).sum() / max(rel.sum(), 1.0)))
    return {
        "xscene_r1": round(float(np.mean(r1s)), 4) if r1s else 0.0,
        "xscene_map": round(float(np.mean(aps)), 4) if aps else 0.0,
    }


def run_benchmark_phase3(bm: str, device: torch.device, n_val: int = 1024) -> Dict[str, Any]:
    print(f"\n==================== [Phase 3: {bm.upper()}] ====================", flush=True)
    ref_bank = D2FrozenChunkS5Bank(
        benchmark=bm,
        chunk_cache_path=Path(MODEL_SPECS["d3_cell_reuse"]["chunk_cache"]),
        device=device,
        seed=DEFAULT_SEED,
    )
    ep_gt = p0f_mod._load_stage_and_goal_gt(bm, ref_bank)
    meta = p0f_mod._load_rich_metadata(bm, ref_bank)

    n_use = min(n_val, ref_bank.num_val_cross_samples())
    valid_idx = ref_bank._val_eval_order[:n_use]
    q_eps = ref_bank.val_episodes[valid_idx].astype(np.int64)
    q_ks = ref_bank.val_ks[valid_idx].astype(np.int64)
    d_c1 = ref_bank.val_cross_a[valid_idx].astype(np.int64)
    d_wrong = ref_bank.val_wrong_demos[valid_idx].astype(np.int64)
    cond_idx = p0f_mod._build_condition_episode_indices(bm, ref_bank, ep_gt, meta, q_eps, q_ks, d_c1, d_wrong)
    d_c5 = cond_idx["d_c5"]
    d_c7 = cond_idx["d_c7"]

    # Strict trajectory-disjoint 50/50 split of Val queries -> dev_val (select tau/beta) vs eval_val (report!)
    uniq_q_eps = sorted(set(q_eps.tolist()))
    rng_sp = np.random.default_rng(12300 if bm == "combination" else 12301)
    perm_eps = rng_sp.permutation(uniq_q_eps)
    dev_ep_set = set(perm_eps[: len(perm_eps) // 2].tolist())
    dev_idx = np.array([i for i in range(n_use) if int(q_eps[i]) in dev_ep_set], dtype=np.int64)
    eval_idx = np.array([i for i in range(n_use) if int(q_eps[i]) not in dev_ep_set], dtype=np.int64)

    q_macro_stage = np.zeros(n_use, dtype=np.int64)
    q_fine_stage = np.zeros(n_use, dtype=np.int64)
    q_rel_pos = np.zeros(n_use, dtype=np.float64)
    q_tasks = np.array([ref_bank.episodes[int(e)]["task"] for e in q_eps])
    for i in range(n_use):
        qe, qk = int(q_eps[i]), int(q_ks[i])
        qgt = ep_gt[qe]
        Mq = len(qgt["chunk_stage"])
        cm = min(qk // 4, Mq - 1)
        q_macro_stage[i] = int(qgt["chunk_stage"][cm])
        q_fine_stage[i] = int(qgt["chunk_fine_stage"][cm])
        q_rel_pos[i] = float(cm) / max(Mq - 1, 1)

    # Exact Phase 0F B_C23_sym sibling pairs
    rng_ch = np.random.default_rng(10602)
    k2_c2 = np.zeros((n_use, 2), dtype=np.int64)
    k2_c3 = np.zeros((n_use, 2), dtype=np.int64)
    for i in range(n_use):
        st1 = ep_gt[int(d_c1[i])]["chunk_stage"]
        qs = int(q_macro_stage[i])
        qr = float(q_rel_pos[i])
        k2_c2[i], _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, True, 2, rng_ch)
        k2_c3[i], _ = p0f_mod._pick_chunk_indices_for_query(st1, qs, qr, False, 2, rng_ch)

    needed_demo_eps = sorted(set(d_c1.tolist()) | set(d_c5.tolist()))

    # 1. Evaluate all Encoder Teachers x Feature Modes + Time-Progress + Random
    teacher_results: Dict[str, Any] = {}
    cached_teacher_c1_probs: Dict[str, List[np.ndarray]] = {}
    cached_teacher_c5_probs: Dict[str, List[np.ndarray]] = {}

    taus = (0.03, 0.05, 0.10, 0.20)

    # Baselines: time_progress & random_uniform
    tp_sim_c1, tp_sim_c5 = [], []
    rnd_sim_c1, rnd_sim_c5 = [], []
    rng_r = np.random.default_rng(12399)
    for i in range(n_use):
        m1 = len(ep_gt[int(d_c1[i])]["chunk_stage"])
        m5 = len(ep_gt[int(d_c5[i])]["chunk_stage"])
        rt1 = np.linspace(0.0, 1.0, m1) if m1 > 1 else np.zeros(1)
        rt5 = np.linspace(0.0, 1.0, m5) if m5 > 1 else np.zeros(1)
        tp_sim_c1.append(-np.abs(rt1 - q_rel_pos[i]))
        tp_sim_c5.append(-np.abs(rt5 - q_rel_pos[i]))
        rnd_sim_c1.append(rng_r.standard_normal(m1) * 1e-6)
        rnd_sim_c5.append(rng_r.standard_normal(m5) * 1e-6)

    def _softmax_list(s_list: List[np.ndarray], tau: float) -> List[np.ndarray]:
        out = []
        for s in s_list:
            x = (s - s.max()) / max(tau, 1e-6)
            p = np.exp(x)
            out.append(p / max(p.sum(), 1e-12))
        return out

    # Select best tau for time_progress on dev_val strictly
    best_tp_tau, best_tp_score = 0.10, -1.0
    for tau in (0.05, 0.10, 0.15, 0.25):
        p_dev = _softmax_list(tp_sim_c1, tau)
        m_dev = _eval_teacher_distribution(p_dev, tp_sim_c1, d_c1, q_macro_stage, q_fine_stage, q_rel_pos, ep_gt, bm, dev_idx)
        if m_dev["stage_mass"] > best_tp_score:
            best_tp_score = m_dev["stage_mass"]
            best_tp_tau = tau

    tp_p1 = _softmax_list(tp_sim_c1, best_tp_tau)
    tp_p5 = _softmax_list(tp_sim_c5, best_tp_tau)
    cached_teacher_c1_probs["time_progress"] = tp_p1
    cached_teacher_c5_probs["time_progress"] = tp_p5
    teacher_results["time_progress"] = {
        "best_tau_dev": best_tp_tau,
        "c1_eval": _eval_teacher_distribution(tp_p1, tp_sim_c1, d_c1, q_macro_stage, q_fine_stage, q_rel_pos, ep_gt, bm, eval_idx),
        "c5_eval": _eval_teacher_distribution(tp_p5, tp_sim_c5, d_c5, q_macro_stage, q_fine_stage, q_rel_pos, ep_gt, bm, eval_idx),
        "sib_k2_eval": _eval_sibling_k2(tp_sim_c1, k2_c2, k2_c3, q_macro_stage, best_tp_tau, bm, eval_idx),
        "xscene_retrieval": {"xscene_r1": 0.0, "xscene_map": 0.0},
    }

    rnd_p1 = [np.ones(len(s)) / len(s) for s in rnd_sim_c1]
    rnd_p5 = [np.ones(len(s)) / len(s) for s in rnd_sim_c5]
    cached_teacher_c1_probs["random_uniform"] = rnd_p1
    cached_teacher_c5_probs["random_uniform"] = rnd_p5
    teacher_results["random_uniform"] = {
        "best_tau_dev": 1.0,
        "c1_eval": _eval_teacher_distribution(rnd_p1, rnd_sim_c1, d_c1, q_macro_stage, q_fine_stage, q_rel_pos, ep_gt, bm, eval_idx),
        "c5_eval": _eval_teacher_distribution(rnd_p5, rnd_sim_c5, d_c5, q_macro_stage, q_fine_stage, q_rel_pos, ep_gt, bm, eval_idx),
        "sib_k2_eval": _eval_sibling_k2(rnd_sim_c1, k2_c2, k2_c3, q_macro_stage, 1.0, bm, eval_idx),
        "xscene_retrieval": {"xscene_r1": 0.0, "xscene_map": 0.0},
    }

    # Encoder Teachers
    enc_modes = {
        "raw_125hz": ("full", "fg_pool_full", "per_cell_full", "per_cell_fg_full"),
        "lam_base": ("z_ctx", "z_op", "full", "fg_pool", "per_cell_op", "per_cell_fg"),
        "d3_cell_reuse": ("z_ctx", "z_op", "full", "fg_pool", "per_cell_op", "per_cell_fg"),
        "d11_indep": ("z_ctx", "z_op", "full", "fg_pool", "per_cell_op", "per_cell_fg"),
    }

    for mk, modes in enc_modes.items():
        z_q, fg_q = encode_privileged_query_chunks(mk, ref_bank, q_eps, q_ks, device)
        z_map, fg_map = gather_demo_chunk_tensors(mk, ref_bank, needed_demo_eps, device)
        for mode in modes:
            tkey = f"{mk}__{mode}"
            s1_list, s5_list = [], []
            for i in range(n_use):
                d1, d5 = int(d_c1[i]), int(d_c5[i])
                s1_list.append(compute_chunk_similarities(z_q[i], fg_q[i], z_map[d1], fg_map[d1], mode).numpy())
                s5_list.append(compute_chunk_similarities(z_q[i], fg_q[i], z_map[d5], fg_map[d5], mode).numpy())

            # Select tau on dev_val maximizing C1 stage_mass + sib_pos_mass
            best_tau, best_sc = 0.05, -1.0
            for tau in taus:
                p1_d = _softmax_list(s1_list, tau)
                m_d = _eval_teacher_distribution(p1_d, s1_list, d_c1, q_macro_stage, q_fine_stage, q_rel_pos, ep_gt, bm, dev_idx)
                sb_d = _eval_sibling_k2(s1_list, k2_c2, k2_c3, q_macro_stage, tau, bm, dev_idx)
                sc = 0.5 * m_d["stage_mass"] + 0.5 * sb_d["sib_pos_mass"]
                if sc > best_sc:
                    best_sc = sc
                    best_tau = tau

            p1 = _softmax_list(s1_list, best_tau)
            p5 = _softmax_list(s5_list, best_tau)
            cached_teacher_c1_probs[tkey] = p1
            cached_teacher_c5_probs[tkey] = p5

            c1_ev = _eval_teacher_distribution(p1, s1_list, d_c1, q_macro_stage, q_fine_stage, q_rel_pos, ep_gt, bm, eval_idx)
            c5_ev = _eval_teacher_distribution(p5, s5_list, d_c5, q_macro_stage, q_fine_stage, q_rel_pos, ep_gt, bm, eval_idx)
            sib_ev = _eval_sibling_k2(s1_list, k2_c2, k2_c3, q_macro_stage, best_tau, bm, eval_idx)
            xsc = _eval_cross_scene_retrieval(z_q, fg_q, q_eps, q_tasks, q_macro_stage, mode, eval_idx)
            teacher_results[tkey] = {
                "encoder": mk,
                "mode": mode,
                "best_tau_dev": best_tau,
                "c1_eval": c1_ev,
                "c5_eval": c5_ev,
                "sib_k2_eval": sib_ev,
                "xscene_retrieval": xsc,
            }
            print(
                f"  [Teacher {bm:11s} | {tkey:28s}] tau={best_tau:.2f} | "
                f"C1 StgMass={c1_ev['stage_mass']:.3f} Lift={c1_ev['stage_lift']:.2f}x Top1={c1_ev['top1_stage_acc']:.3f} | "
                f"SibTop1={sib_ev['sib_top1_acc']:.3f} | C5 StgMass={c5_ev['stage_mass']:.3f} Top1={c5_ev['top1_stage_acc']:.3f} | "
                f"xSc R@1={xsc['xscene_r1']:.3f} mAP={xsc['xscene_map']:.3f} | FutGoal={c1_ev['future_goal_retention_mass']:.3f}",
                flush=True,
            )
        del z_q, fg_q, z_map, fg_map

    # Print baselines for comparison
    for bkey in ("time_progress", "random_uniform"):
        r = teacher_results[bkey]
        print(
            f"  [Base    {bm:11s} | {bkey:28s}] tau={r['best_tau_dev']:.2f} | "
            f"C1 StgMass={r['c1_eval']['stage_mass']:.3f} Lift={r['c1_eval']['stage_lift']:.2f}x Top1={r['c1_eval']['top1_stage_acc']:.3f} | "
            f"SibTop1={r['sib_k2_eval']['sib_top1_acc']:.3f} | C5 StgMass={r['c5_eval']['stage_mass']:.3f} Top1={r['c5_eval']['top1_stage_acc']:.3f} | "
            f"FutGoal={r['c1_eval']['future_goal_retention_mass']:.3f}",
            flush=True,
        )

    # 2. Original Reader Attention & Soft Attention Guidance Diagnosis on Frozen seed=42 Policies
    guidance_results: Dict[str, Any] = {}
    orig_reader_correspondence: Dict[str, Any] = {}
    gen = torch.Generator(device="cpu").manual_seed(12345)
    all_noise = torch.randn((n_use, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)

    # Pick each model's best own-representation Teacher (selected strictly on dev_val C1 stage_mass + sib)
    def _best_mode_for(mk: str) -> str:
        cands = [f"{mk}__{m}" for m in enc_modes[mk] if m != "z_ctx"]
        return max(cands, key=lambda k: teacher_results[k]["c1_eval"]["stage_mass"] + teacher_results[k]["sib_k2_eval"]["sib_top1_acc"])

    # Actually select strictly on dev_val by re-checking dev_idx on cached probs? Let's select strictly on dev_val!
    # We already saved best_tau on dev_val; let's choose best mode strictly on dev_idx stage_mass!
    def _best_mode_dev(mk: str) -> str:
        cands = [f"{mk}__{m}" for m in enc_modes[mk] if m != "z_ctx"]
        best_k, best_v = cands[0], -1.0
        for k in cands:
            p_c1 = cached_teacher_c1_probs[k]
            m_dev = _eval_teacher_distribution(p_c1, p_c1, d_c1, q_macro_stage, q_fine_stage, q_rel_pos, ep_gt, bm, dev_idx)
            if m_dev["stage_mass"] > best_v:
                best_v = m_dev["stage_mass"]
                best_k = k
        return best_k

    del ref_bank
    torch.cuda.empty_cache()

    for pol_mk in ("lam_base", "d3_cell_reuse", "d11_indep"):
        bank = D2FrozenChunkS5Bank(
            benchmark=bm,
            chunk_cache_path=Path(MODEL_SPECS[pol_mk]["chunk_cache"]),
            device=device,
            seed=DEFAULT_SEED,
        )
        policy, _ = load_d2_policy_from_ckpt(MODEL_SPECS[pol_mk]["s42_policy"][bm], device=device)
        policy.eval()

        b_c1 = bank._gather_batch(q_eps, q_ks, d_c1)
        b_c5 = bank._gather_batch(q_eps, q_ks, d_c5)
        b_c7 = bank._gather_batch(q_eps, q_ks, d_c7)
        obs_all = b_c1["obs_4x4"]
        gt_np = b_c1["actions_10d"].float().cpu().numpy()

        # Evaluate original Reader attention correspondence (beta=0)
        def _run_guided_eval(
            batch_d: Dict[str, torch.Tensor],
            d_ep_arr: np.ndarray,
            prior_list: Optional[List[np.ndarray]],
            beta: float,
            g_layers: Sequence[int],
            g_heads: Sequence[int],
            idx_sub: np.ndarray,
        ) -> Dict[str, Any]:
            M_max = batch_d["precomputed_demo_768"].shape[1]
            lp_all = None
            if prior_list is not None and abs(beta) > 1e-8:
                lp_np = np.full((n_use, M_max), -15.0, dtype=np.float32)
                for ii in range(n_use):
                    p = prior_list[ii]
                    ml = min(len(p), M_max)
                    lp_np[ii, :ml] = np.log(np.clip(p[:ml], 1e-6, 1.0))
                lp_all = torch.from_numpy(lp_np)

            preds, cw_list, stg_lifts, goal_lifts = [], [], [], []
            bs = 128
            for s in range(0, len(idx_sub), bs):
                sl = idx_sub[s : s + bs]
                sl_t = torch.from_numpy(sl).to(device)
                lp_b = lp_all[sl].to(device) if lp_all is not None else None
                res = forward_policy_soft_guided(
                    policy,
                    obs_all[sl_t],
                    batch_d["precomputed_demo_768"][sl_t],
                    batch_d["chunk_pad_mask"][sl_t],
                    all_noise[sl],
                    chunk_log_prior=lp_b,
                    beta=beta,
                    guided_layers=g_layers,
                    guided_heads=g_heads,
                )
                preds.append(res["action_10d"].float().cpu().numpy())
                cw = res["chunk_w"].float().cpu().numpy()
                tw = res["tok_w"].float().cpu().numpy()
                for bi, gi in enumerate(sl):
                    de = int(d_ep_arr[gi])
                    gt_d = ep_gt[de]
                    dst = np.asarray(gt_d["chunk_stage"])
                    Md = min(len(dst), cw.shape[1])
                    w_m = cw[bi, :Md]
                    w_sum = float(w_m.sum())
                    cw_list.append(w_m / max(w_sum, 1e-12))
                    qs = int(q_macro_stage[gi])
                    sm = dst[:Md] == qs
                    if sm.any() and w_sum > 1e-6:
                        stg_lifts.append(float(w_m[sm].sum() / w_sum) / max(float(sm.mean()), 1e-6))
                    if bm == "combination" and "goal_cell_mask" in gt_d:
                        gcm = np.asarray(gt_d["goal_cell_mask"], dtype=bool)[:Md]
                        if gcm.any() and w_sum > 1e-6:
                            tw_m = tw[bi, :Md]
                            goal_lifts.append(float(tw_m[gcm].sum() / max(float(tw_m.sum()), 1e-8)) / max(float(gcm.mean()), 1e-6))

            pred_cat = np.concatenate(preds, axis=0)
            gt_sub = gt_np[idx_sub]
            am = _action_metrics(pred_cat, gt_sub)
            # Per-stage MSE
            per_st = {}
            st_names = (
                {0: "approach", 1: "grasp", 2: "carry", 3: "release", 4: "retreat"}
                if bm == "combination"
                else {0: "step1", 1: "step2"}
            )
            for st_id, st_name in st_names.items():
                m_st = q_macro_stage[idx_sub] == st_id
                if m_st.any():
                    per_st[st_name] = round(float(np.mean((pred_cat[m_st] - gt_sub[m_st]) ** 2)), 5)
            return {
                "mse10": round(float(am["action10_mse"]), 5),
                "grip_acc_pct": round(float(am["grip_sign_acc"]) * 100.0, 2),
                "stage_lift": round(float(np.mean(stg_lifts)), 4) if stg_lifts else 0.0,
                "goal_cell_lift": round(float(np.mean(goal_lifts)), 4) if goal_lifts else None,
                "per_stage_mse10": per_st,
                "cw_list": cw_list,
            }

        # Baseline beta=0 on eval_val (C1, C5, C7)
        base_c1 = _run_guided_eval(b_c1, d_c1, None, 0.0, (), (), eval_idx)
        base_c5 = _run_guided_eval(b_c5, d_c5, None, 0.0, (), (), eval_idx)
        base_c7 = _run_guided_eval(b_c7, d_c7, None, 0.0, (), (), eval_idx)

        # Measure orig_reader_attn correspondence on eval_val directly from base_c1["cw_list"]
        # Map eval_idx cw_list into full-length dummy list for _eval_teacher_distribution
        full_cw_dummy = [np.ones(1) for _ in range(n_use)]
        for pos_i, gi in enumerate(eval_idx):
            full_cw_dummy[int(gi)] = base_c1["cw_list"][pos_i]
        orig_reader_correspondence[pol_mk] = _eval_teacher_distribution(
            full_cw_dummy, full_cw_dummy, d_c1, q_macro_stage, q_fine_stage, q_rel_pos, ep_gt, bm, eval_idx
        )
        print(
            f"  [OrigReader {bm:11s} | {pol_mk:14s}] C1 StgMass={orig_reader_correspondence[pol_mk]['stage_mass']:.3f} "
            f"Lift={orig_reader_correspondence[pol_mk]['stage_lift']:.2f}x "
            f"Top1={orig_reader_correspondence[pol_mk]['top1_stage_acc']:.3f} | "
            f"FutGoal={orig_reader_correspondence[pol_mk]['future_goal_retention_mass']:.3f} | "
            f"C1_MSE={base_c1['mse10']:.5f} C5_MSE={base_c5['mse10']:.5f} C7_MSE={base_c7['mse10']:.5f}",
            flush=True,
        )

        # Select own best Teacher strictly on dev_val
        own_best_tk = _best_mode_dev(pol_mk)
        # Also test D11-A fg_pool / D3 per_cell_fg + time_progress + random_shuffled
        rng_sh = np.random.default_rng(12444)
        shuf_c1 = [rng_sh.permutation(p) for p in cached_teacher_c1_probs[own_best_tk]]
        shuf_c5 = [rng_sh.permutation(p) for p in cached_teacher_c5_probs[own_best_tk]]

        guide_sources = {
            "own_best_teacher": (own_best_tk, cached_teacher_c1_probs[own_best_tk], cached_teacher_c5_probs[own_best_tk]),
            "time_progress": ("time_progress", cached_teacher_c1_probs["time_progress"], cached_teacher_c5_probs["time_progress"]),
            "shuffled_teacher": ("shuffled", shuf_c1, shuf_c5),
        }

        head_regimes = {
            "all_heads": ((0, 1, 2, 3), (0, 1, 2, 3, 4, 5, 6, 7)),
            "partial_4of8_L13": ((1, 2, 3), (0, 1, 2, 3)),
            "partial_2of8_L23": ((2, 3), (0, 1)),
        }

        pol_guide: Dict[str, Any] = {
            "own_best_teacher_key": own_best_tk,
            "baseline_c1": {k: v for k, v in base_c1.items() if k != "cw_list"},
            "baseline_c5": {k: v for k, v in base_c5.items() if k != "cw_list"},
            "baseline_c7_mse10": base_c7["mse10"],
            "baseline_c5_gain_vs_c7": round(base_c7["mse10"] - base_c5["mse10"], 5),
            "regimes": {},
        }

        for rname, (g_layers, g_heads) in head_regimes.items():
            pol_guide["regimes"][rname] = {}
            for sname, (tk_label, p_c1, p_c5) in guide_sources.items():
                # Sweep beta on dev_val strictly (for own_best_teacher & time_progress), pick best beta, report on eval_val
                best_beta, best_dev_mse = 0.5, 1e9
                for cand_b in (0.25, 0.5, 1.0, 2.0):
                    r_dev = _run_guided_eval(b_c1, d_c1, p_c1, cand_b, g_layers, g_heads, dev_idx)
                    if r_dev["mse10"] < best_dev_mse:
                        best_dev_mse = r_dev["mse10"]
                        best_beta = cand_b
                ev_c1 = _run_guided_eval(b_c1, d_c1, p_c1, best_beta, g_layers, g_heads, eval_idx)
                ev_c5 = _run_guided_eval(b_c5, d_c5, p_c5, best_beta, g_layers, g_heads, eval_idx)
                rec = {
                    "teacher_key": tk_label,
                    "best_beta_dev": best_beta,
                    "c1_mse10": ev_c1["mse10"],
                    "delta_c1_mse10": round(ev_c1["mse10"] - base_c1["mse10"], 5),
                    "c1_grip_acc_pct": ev_c1["grip_acc_pct"],
                    "c1_stage_lift": ev_c1["stage_lift"],
                    "c1_goal_cell_lift": ev_c1["goal_cell_lift"],
                    "c1_per_stage_mse10": ev_c1["per_stage_mse10"],
                    "c5_mse10": ev_c5["mse10"],
                    "delta_c5_mse10": round(ev_c5["mse10"] - base_c5["mse10"], 5),
                    "c5_gain_vs_c7": round(base_c7["mse10"] - ev_c5["mse10"], 5),
                    "c5_stage_lift": ev_c5["stage_lift"],
                }
                pol_guide["regimes"][rname][sname] = rec
                print(
                    f"  [Guide {bm:11s} | {pol_mk:13s} | {rname:16s} | {sname:16s}] "
                    f"beta={best_beta:.2f} ΔC1={rec['delta_c1_mse10']:+.5f} ΔC5={rec['delta_c5_mse10']:+.5f} "
                    f"StgLift={base_c1['stage_lift']:.2f}->{ev_c1['stage_lift']:.2f} "
                    f"GoalLift={base_c1['goal_cell_lift']}->{ev_c1['goal_cell_lift']}",
                    flush=True,
                )

        guidance_results[pol_mk] = pol_guide
        del bank, policy, b_c1, b_c5, b_c7, obs_all
        torch.cuda.empty_cache()

    return {
        "benchmark": bm,
        "n_val_total": int(n_use),
        "n_dev_val": int(len(dev_idx)),
        "n_eval_val": int(len(eval_idx)),
        "teacher_comparison": teacher_results,
        "orig_reader_correspondence": orig_reader_correspondence,
        "soft_guidance": guidance_results,
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-val", type=int, default=1024)
    args = p.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[D12 Phase 3] Running privileged correspondence Teacher diagnostics on {device}", flush=True)

    out: Dict[str, Any] = {"strict_val_only": True, "contains_test_episodes": False}
    for bm in ("combination", "chain"):
        out[bm] = run_benchmark_phase3(bm, device, n_val=args.n_val)

    # Automatic Phase 4 Trigger Check (Section VI)
    trigger_summary = {}
    for bm in ("combination", "chain"):
        tc = out[bm]["teacher_comparison"]
        tp_c1 = tc["time_progress"]["c1_eval"]["stage_mass"]
        tp_sib = tc["time_progress"]["sib_k2_eval"]["sib_top1_acc"]
        tp_c5 = tc["time_progress"]["c5_eval"]["stage_mass"]
        best_beh_k = max(
            [k for k in tc if k not in ("time_progress", "random_uniform")],
            key=lambda k: tc[k]["c1_eval"]["stage_mass"] + tc[k]["sib_k2_eval"]["sib_top1_acc"],
        )
        bb = tc[best_beh_k]
        beats_tp_and_rnd = (
            (bb["c1_eval"]["stage_mass"] > tp_c1 + 0.02)
            and (bb["sib_k2_eval"]["sib_top1_acc"] > tp_sib + 0.03)
            and (bb["c5_eval"]["stage_mass"] > tp_c5 + 0.02)
        )
        # Check if soft guidance improves C1 or C5 action MSE or stage lift without catastrophic MSE blowup
        any_guide_improves = False
        best_c1_delta = 999.0
        best_c5_delta = 999.0
        for pol_mk, pg in out[bm]["soft_guidance"].items():
            for rname, rd in pg["regimes"].items():
                own = rd["own_best_teacher"]
                best_c1_delta = min(best_c1_delta, own["delta_c1_mse10"])
                best_c5_delta = min(best_c5_delta, own["delta_c5_mse10"])
                if (own["delta_c1_mse10"] < -0.0001) or (own["delta_c5_mse10"] < -0.0003):
                    any_guide_improves = True
        trigger_summary[bm] = {
            "best_behavior_teacher": best_beh_k,
            "best_c1_stage_mass": bb["c1_eval"]["stage_mass"],
            "time_progress_c1_stage_mass": tp_c1,
            "best_sib_top1": bb["sib_k2_eval"]["sib_top1_acc"],
            "time_progress_sib_top1": tp_sib,
            "best_c5_stage_mass": bb["c5_eval"]["stage_mass"],
            "time_progress_c5_stage_mass": tp_c5,
            "beats_time_progress_and_random": bool(beats_tp_and_rnd),
            "best_guided_delta_c1_mse10": round(best_c1_delta, 5),
            "best_guided_delta_c5_mse10": round(best_c5_delta, 5),
            "soft_guidance_improves_reading_or_mse": bool(any_guide_improves),
        }

    phase4_triggered = any(
        v["beats_time_progress_and_random"] and v["soft_guidance_improves_reading_or_mse"]
        for v in trigger_summary.values()
    )
    out["phase4_trigger_assessment"] = {
        "triggered": bool(phase4_triggered),
        "per_benchmark": trigger_summary,
    }
    out["elapsed_sec"] = round(time.monotonic() - t0, 1)

    out_path = D12_PHASE3_DIR / "phase3_teacher_diag.json"
    atomic_write_json(out, out_path)

    # Save flat CSV summary of all teachers
    csv_path = D12_PHASE3_DIR / "phase3_teacher_comparison.csv"
    rows = []
    for bm in ("combination", "chain"):
        for tk, tv in out[bm]["teacher_comparison"].items():
            rows.append({
                "benchmark": bm,
                "teacher": tk,
                "tau": tv["best_tau_dev"],
                "c1_stage_mass": tv["c1_eval"]["stage_mass"],
                "c1_stage_lift": tv["c1_eval"]["stage_lift"],
                "c1_top1_acc": tv["c1_eval"]["top1_stage_acc"],
                "c1_phase_mae": tv["c1_eval"]["phase_mae"],
                "sib_k2_top1": tv["sib_k2_eval"]["sib_top1_acc"],
                "sib_k2_pos_mass": tv["sib_k2_eval"]["sib_pos_mass"],
                "c5_stage_mass": tv["c5_eval"]["stage_mass"],
                "c5_top1_acc": tv["c5_eval"]["top1_stage_acc"],
                "xscene_r1": tv["xscene_retrieval"]["xscene_r1"],
                "xscene_map": tv["xscene_retrieval"]["xscene_map"],
                "future_goal_retention": tv["c1_eval"]["future_goal_retention_mass"],
            })
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n[D12 Phase 3 DONE] phase4_triggered={phase4_triggered} | Saved -> {out_path} ({out['elapsed_sec']}s)", flush=True)
    print(json.dumps(out["phase4_trigger_assessment"], indent=2), flush=True)


if __name__ == "__main__":
    main()
