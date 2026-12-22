#!/usr/bin/env python3
"""D12 Phase 4: Conditional Downstream Correspondence Distillation.

Preserves the exact unmodified 37.54M `D2CompactPolicy` architecture (ZERO new params,
ZERO Teacher inputs at inference). During training ONLY, adds a gentle confidence-weighted
soft KL correspondence loss on a subset of ReferenceReader cross-attention heads:
    L_policy = L_diffusion + lambda_corr * L_correspondence

Key design invariants:
  - Privileged Teacher: z_q* = stopgrad(E_frozen(V_{t:t+15})), sim_j = per_cell_op cosine(z_q*, z_demo_j),
    p_j* = Softmax(sim_j / tau) (same rule for D3, D11-A, LAM_Base using each model's own frozen cache).
  - Partial-head supervision ONLY: constrains heads 0..3 in layers 1..3 (leaving Layer 0 all 8 heads
    and Layers 1..3 heads 4..7 completely unconstrained to read future goals & global intent).
  - Confidence weighting: w_conf = 1 - H(p*)/log(M_valid) on cross-trajectory pairs only (is_cross).
  - Demo-normalized attention: renormalizes q_h over non-sink demo chunks so sink mass & counterfactual
    following are never distorted.
  - Supports `--mode test_equiv` (lambda=0 forward/loss/grad equivalence), `--mode grad_audit`
    (real-batch gradient ratio calibration), and `--mode train` (exact seed=42 protocol + Gate 2).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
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

from torch.nn.attention import SDPBackend, sdpa_kernel

_CUDNN_SDPA_PRIORITY = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]

from e5.diffusion import EMAModel
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.train import get_cosine_schedule_with_min_ratio

from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    CHUNK_FRAMES_S4,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    COND_PROJ_DIM,
    CTX_DIM,
    DEFAULT_ALPHA_M_INIT,
    DEFAULT_BATCH_SIZE,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_DROPOUT,
    DEFAULT_EMA_DECAY,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR,
    DEFAULT_MIN_LR,
    DEFAULT_SEED,
    DEFAULT_SELF_RATIO,
    DEFAULT_VAL_DDIM_SAMPLES,
    DEFAULT_VAL_SEED,
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
    DINOV2_P4X4_CACHE_DIR,
    GATE_DOWNSTREAM_VAL_SINK_MAX,
    GATE_DOWNSTREAM_WRONG_CROSS_MIN,
    MAX_PARAMS_LIMIT,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    UNET_DOWN_DIMS,
)
from exp_d.d2.downstream_bank import D2FrozenChunkS5Bank
from exp_d.d2.policy import D2CompactPolicy
from exp_d.d2.train_policy import _save_ckpt, evaluate_validation_frozen
from exp_d.d3.model import load_frozen_d3_encoder

from exp_d.d12 import (
    CORE_MODELS,
    D12_PHASE4_DIR,
    MODEL_SPECS,
    ensure_dirs,
)


# ---------------------------------------------------------------------------
# Pre-Extract Exact Privileged Query Features z_q* = stopgrad(E_frozen(V_{t:t+15}))
# ---------------------------------------------------------------------------

@torch.inference_mode()
def build_or_load_privileged_query_op_unit(
    model_key: str,
    benchmark: str,
    bank: D2FrozenChunkS5Bank,
    device: torch.device,
) -> torch.Tensor:
    """Return unit-normalized per-cell `z_op` of `E_frozen(V_{t:t+15})` for all S5 train starts.

    Shape: `(N_train_starts, 32, 384)` float16 on `device` (~0.41 GB Combo / ~1.00 GB Chain).
    Cached on disk under `outputs/phase4/teacher_cache/` so repeated runs load in <0.5s.
    """
    cache_dir = D12_PHASE4_DIR / "teacher_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpath = cache_dir / f"priv_zop_unit_{model_key}_{benchmark}.pt"
    n_starts = len(bank.train_episodes)
    if cpath.is_file():
        t = torch.load(cpath, map_location="cpu", weights_only=False)
        if tuple(t.shape) == (n_starts, NUM_SPATIAL_TOKENS, OP_DIM):
            return t.to(device)

    t0 = time.monotonic()
    enc, _ = load_frozen_d3_encoder(MODEL_SPECS[model_key]["encoder_ckpt"], device=device)
    out = torch.empty((n_starts, NUM_SPATIAL_TOKENS, OP_DIM), dtype=torch.float16, device="cpu")

    q_ep_all = torch.from_numpy(bank.train_episodes.astype(np.int64)).to(device)
    q_k_all = torch.from_numpy(bank.train_ks.astype(np.int64)).to(device)
    ar4 = torch.arange(CHUNK_FRAMES_S4, device=device, dtype=torch.long)[None, :]

    bs = 256
    for s in range(0, n_starts, bs):
        e = min(s + bs, n_starts)
        eps_b = q_ep_all[s:e]
        ks_b = q_k_all[s:e]
        offs = bank.s4_offsets[eps_b]
        lens = bank.s4_lengths[eps_b]
        idx_c = torch.minimum(ks_b[:, None] + ar4, (lens - 1)[:, None])
        cc = bank.s4_feats[offs[:, None] + idx_c].float()
        cf = None
        if enc.active_cell_reuse:
            idx_f = torch.minimum(ks_b[:, None] + CHUNK_FRAMES_S4 + ar4, (lens - 1)[:, None])
            cf = bank.s4_feats[offs[:, None] + idx_f].float()
        res = enc.forward_chunks(cc, cf)
        z_op = F.normalize(res["z_op"].float(), dim=-1, eps=1e-6).half().cpu()
        out[s:e] = z_op

    del enc
    torch.cuda.empty_cache()
    atomic_torch_save(out, cpath)
    print(
        f"[Phase4 TeacherCache] Built {cpath.name}: {tuple(out.shape)} fp16 "
        f"({out.nbytes/1e9:.2f} GB) in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return out.to(device)


@torch.no_grad()
def compute_teacher_distribution(
    *,
    teacher_mode: str,
    z_q_op_unit: Optional[torch.Tensor],    # (B, 32, 384) fp16/fp32 unit-normed
    demo_768: torch.Tensor,                 # (B, M, 32, 768)
    chunk_pad_mask: torch.Tensor,           # (B, M) bool, True = pad
    q_rel_time: torch.Tensor,               # (B,) float in [0, 1]
    demo_lengths: torch.Tensor,             # (B,) int M_valid
    is_cross: torch.Tensor,                 # (B,) bool
    tau: float = 0.05,
    rng_seed: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute stop-grad Teacher soft distribution `p_star (B, M)` and confidence `w_conf (B,)`."""
    B, M = chunk_pad_mask.shape
    dev = chunk_pad_mask.device

    if teacher_mode == "own_per_cell_op":
        assert z_q_op_unit is not None
        nq = z_q_op_unit.bfloat16()                                               # (B, 32, 384)
        nd = F.normalize(demo_768[:, :, :, CTX_DIM:].bfloat16(), dim=-1, eps=1e-5)  # (B, M, 32, 384)
        # Fast batched Tensor-Core dot product per spatial cell: (B*32, M, 384) @ (B*32, 384, 1)
        sim = (
            torch.bmm(
                nd.permute(0, 2, 1, 3).reshape(B * NUM_SPATIAL_TOKENS, M, OP_DIM),
                nq.reshape(B * NUM_SPATIAL_TOKENS, OP_DIM, 1),
            )
            .view(B, NUM_SPATIAL_TOKENS, M)
            .float()
            .mean(dim=1)
        )
        tau_eff = float(tau)
    elif teacher_mode == "time_progress":
        m_pos = torch.arange(M, device=dev, dtype=torch.float32)[None, :]
        denom = (demo_lengths.float() - 1.0).clamp_min(1.0)[:, None]
        d_rt = (m_pos / denom).clamp(0.0, 1.0)
        sim = -torch.abs(d_rt - q_rel_time[:, None])
        tau_eff = float(tau)
    elif teacher_mode == "shuffled":
        assert z_q_op_unit is not None
        nq = z_q_op_unit.bfloat16()
        nd = F.normalize(demo_768[:, :, :, CTX_DIM:].bfloat16(), dim=-1, eps=1e-5)
        sim = (
            torch.bmm(
                nd.permute(0, 2, 1, 3).reshape(B * NUM_SPATIAL_TOKENS, M, OP_DIM),
                nq.reshape(B * NUM_SPATIAL_TOKENS, OP_DIM, 1),
            )
            .view(B, NUM_SPATIAL_TOKENS, M)
            .float()
            .mean(dim=1)
        )
        # Randomly permute valid chunk similarities per sample (preserves sharpness/entropy, breaks alignment!)
        gen = torch.Generator(device=dev)
        if rng_seed is not None:
            gen.manual_seed(int(rng_seed))
        sim_shuf = sim.clone()
        for b in range(B):
            ml = int(demo_lengths[b].item())
            if ml > 1:
                perm = torch.randperm(ml, generator=gen, device=dev)
                sim_shuf[b, :ml] = sim[b, perm]
        sim = sim_shuf
        tau_eff = float(tau)
    else:
        raise ValueError(f"Unsupported teacher_mode={teacher_mode!r}")

    sim_masked = sim.masked_fill(chunk_pad_mask, -1e9)
    p_star = F.softmax(sim_masked / max(tau_eff, 1e-6), dim=-1)
    p_star = p_star.masked_fill(chunk_pad_mask, 0.0)
    p_star = p_star / p_star.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    # Smooth entropy-based confidence weight in [0, 1], gated on cross-trajectory samples only
    ent = -(p_star * p_star.clamp_min(1e-12).log()).sum(dim=-1)
    h_max = torch.log(demo_lengths.float().clamp_min(2.0))
    w_conf = (1.0 - ent / h_max).clamp(0.0, 1.0)
    w_conf = w_conf * is_cross.float() * (demo_lengths >= 2).float()
    return p_star.detach(), w_conf.detach()


# ---------------------------------------------------------------------------
# Forward & Loss with Partial-Head Correspondence Distillation
# ---------------------------------------------------------------------------

def forward_policy_with_distill(
    policy: D2CompactPolicy,
    *,
    obs_4x4: torch.Tensor,
    precomputed_demo_768: torch.Tensor,
    chunk_pad_mask: torch.Tensor,
    actions_10d: torch.Tensor,
    lambda_corr: float,
    p_star: Optional[torch.Tensor] = None,     # (B, M)
    w_conf: Optional[torch.Tensor] = None,     # (B,)
    sup_layers: Sequence[int] = (1, 2, 3),
    sup_heads: Sequence[int] = (0, 1, 2, 3),
    noise: Optional[torch.Tensor] = None,
    pertub: Optional[torch.Tensor] = None,
    timesteps: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute `L_diffusion + lambda_corr * L_correspondence`.

    When `lambda_corr == 0.0`, delegates directly to `policy.compute_loss(...)` so
    forward pass, loss, and gradients are 100% bit-for-bit identical to unmodified D2CompactPolicy!
    """
    if float(lambda_corr) == 0.0:
        out = policy.compute_loss(
            obs_4x4=obs_4x4,
            precomputed_demo_768=precomputed_demo_768,
            chunk_pad_mask=chunk_pad_mask,
            actions_10d=actions_10d,
            noise=noise,
            pertub=pertub,
            timesteps=timesteps,
            need_weights=False,
        )
        zero = out["loss"].new_zeros(())
        out["corr_loss"] = zero
        out["total_loss"] = out["loss"]
        return out

    assert p_star is not None and w_conf is not None
    B, M, K, _ = precomputed_demo_768.shape
    h_q_raw, h_q_reader = policy.encode_query(obs_4x4)
    m_d = policy.project_demo_tokens(precomputed_demo_768, chunk_pad_mask=chunk_pad_mask)

    reader = policy.reference_reader
    P = M * K
    D = reader.embed_dim
    m_flat = m_d.reshape(B, P, D)
    pad_flat = chunk_pad_mask[:, :, None].expand(B, M, K).reshape(B, P)

    c_pos = reader.chunk_pos_emb[:, :M, :, :].expand(1, M, K, D).reshape(1, P, D)
    memory = m_flat + c_pos
    mask = pad_flat
    n_sinks = reader.num_attention_sink_tokens
    if reader.attention_sink_tokens is not None:
        sink = reader.attention_sink_tokens.expand(B, n_sinks, D)
        memory = torch.cat([sink, memory], dim=1)
        sink_mask = torch.zeros((B, n_sinks), device=mask.device, dtype=torch.bool)
        mask = torch.cat([sink_mask, mask], dim=1)

    sup_layer_set = set(int(l) for l in sup_layers)
    sup_head_idx = torch.tensor(list(sup_heads), device=obs_4x4.device, dtype=torch.long)
    free_heads = [h for h in range(reader.num_heads) if h not in set(int(x) for x in sup_heads)]
    free_head_idx = torch.tensor(free_heads, device=obs_4x4.device, dtype=torch.long)
    sdpa_mask = (~mask)[:, None, None, :]

    x = h_q_reader + reader.prompt_current_obs_pos_emb
    kl_terms: List[torch.Tensor] = []

    for l_idx, layer in enumerate(reader.layers):
        if l_idx not in sup_layer_set:
            x, _, _ = layer(
                x,
                memory,
                memory_key_padding_mask=mask,
                need_weights=False,
                average_attn_weights=False,
                return_diagnostics=False,
                num_sink_tokens=n_sinks,
            )
            continue

        # Fast split-head layer: free heads run via PyTorch 2.8 cuDNN FlashAttention,
        # while only supervised heads materialize bf16->fp32 softmax for exact KL!
        x_n1 = layer.norm1(x)
        sa_out, _ = layer.self_attn(x_n1, x_n1, x_n1, need_weights=False)
        x = x + layer.dropout1(sa_out)

        x_n2 = layer.norm2(x)
        ca = layer.cross_attn
        L_q = x_n2.shape[1]
        L_m = memory.shape[1]
        q = ca.q_norm(ca.q_proj(x_n2).view(B, L_q, ca.num_heads, ca.head_dim).transpose(1, 2))
        k = ca.k_norm(ca.k_proj(memory).view(B, L_m, ca.num_heads, ca.head_dim).transpose(1, 2))
        v = ca.v_proj(memory).view(B, L_m, ca.num_heads, ca.head_dim).transpose(1, 2)

        q_sup = q[:, sup_head_idx]
        k_sup = k[:, sup_head_idx]
        v_sup = v[:, sup_head_idx]
        scores_sup = torch.matmul(q_sup, k_sup.transpose(-2, -1)).float() * ca.scale
        scores_sup = scores_sup.masked_fill(mask[:, None, None, :], float("-inf"))
        probs_sup = F.softmax(scores_sup, dim=-1)  # (B, H_sup, 64, n_sinks + M*32) fp32

        # Compute confidence-weighted soft KL on supervised heads (demo-normalized)
        demo_attn = probs_sup[:, :, :, n_sinks:]
        q_chunk = demo_attn.view(B, len(sup_heads), L_q, M, K).sum(dim=-1).mean(dim=2)
        q_chunk = q_chunk.masked_fill(chunk_pad_mask[:, None, :], 0.0)
        q_norm = q_chunk / q_chunk.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        p_b = p_star[:, None, :].clamp_min(1e-8)
        q_b = q_norm.clamp_min(1e-8)
        kl_bh = (p_star[:, None, :] * (p_b.log() - q_b.log())).sum(dim=-1)
        kl_l = (w_conf[:, None] * kl_bh).sum() / (w_conf.sum().clamp_min(1.0) * float(len(sup_heads)))
        kl_terms.append(kl_l)

        p_drop = F.dropout(probs_sup, p=ca.attn_dropout, training=ca.training)
        out_sup = torch.matmul(p_drop.to(dtype=v_sup.dtype), v_sup)

        if len(free_heads) > 0:
            q_free = q[:, free_head_idx]
            k_free = k[:, free_head_idx]
            v_free = v[:, free_head_idx]
            if q_free.is_cuda and q_free.dtype in (torch.bfloat16, torch.float16):
                with sdpa_kernel(_CUDNN_SDPA_PRIORITY, set_priority=True):
                    out_free = F.scaled_dot_product_attention(
                        q_free, k_free, v_free, attn_mask=sdpa_mask,
                        dropout_p=ca.attn_dropout if ca.training else 0.0,
                    )
            else:
                out_free = F.scaled_dot_product_attention(
                    q_free, k_free, v_free, attn_mask=sdpa_mask,
                    dropout_p=ca.attn_dropout if ca.training else 0.0,
                )
            out_h = torch.empty_like(q)
            out_h[:, sup_head_idx] = out_sup
            out_h[:, free_head_idx] = out_free
        else:
            out_h = out_sup

        ca_out = ca.out_proj(out_h.transpose(1, 2).contiguous().view(B, L_q, D))
        x = x + layer.dropout2(ca_out)
        x = x + layer.dropout3(layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm3(x))))))

    diff_loss = policy.diffusion_loss(
        x, h_q_raw, actions_10d, noise=noise, pertub=pertub, timesteps=timesteps
    ).mean()
    corr_loss = torch.stack(kl_terms).mean()
    total_loss = diff_loss + float(lambda_corr) * corr_loss
    return {
        "loss": total_loss,
        "total_loss": total_loss,
        "action_loss": diff_loss,
        "corr_loss": corr_loss,
    }


# ---------------------------------------------------------------------------
# Pre-Flight Verification: (1) lambda=0 Equivalence & (2) Real-Batch Grad Audit
# ---------------------------------------------------------------------------

def run_test_equiv(device: torch.device) -> Dict[str, Any]:
    print("\n=== [Phase 4 Test 1] lambda=0 Forward / Loss / Gradient Equivalence Test ===", flush=True)
    bank = D2FrozenChunkS5Bank(
        benchmark="combination",
        chunk_cache_path=Path(MODEL_SPECS["d3_cell_reuse"]["chunk_cache"]),
        device=device,
        seed=42,
    )
    seed_everything(142)
    pol_a = D2CompactPolicy(
        action_normalizer=bank.action_normalizer,
        latent_slots=NUM_SPATIAL_TOKENS,
        reader_dim=READER_DIM,
        reader_heads=READER_HEADS,
        reader_layers=READER_LAYERS,
        cond_proj_dim=COND_PROJ_DIM,
        unet_down_dims=UNET_DOWN_DIMS,
        dropout=0.0,  # deterministic dropout for exact bit equality
        use_query_in_norm=True,
        use_demo_in_norm=True,
        demo_alpha_init=DEFAULT_ALPHA_M_INIT,
        use_qk_rmsnorm=True,
        max_params_limit=MAX_PARAMS_LIMIT,
    ).to(device)
    pol_b = D2CompactPolicy(
        action_normalizer=bank.action_normalizer,
        latent_slots=NUM_SPATIAL_TOKENS,
        reader_dim=READER_DIM,
        reader_heads=READER_HEADS,
        reader_layers=READER_LAYERS,
        cond_proj_dim=COND_PROJ_DIM,
        unet_down_dims=UNET_DOWN_DIMS,
        dropout=0.0,
        use_query_in_norm=True,
        use_demo_in_norm=True,
        demo_alpha_init=DEFAULT_ALPHA_M_INIT,
        use_qk_rmsnorm=True,
        max_params_limit=MAX_PARAMS_LIMIT,
    ).to(device)
    pol_b.load_state_dict(pol_a.state_dict(), strict=True)

    _, _, batch = next(bank.iter_fixed_step_batches(1, 32))
    B = batch["obs_4x4"].shape[0]
    g = torch.Generator(device="cpu").manual_seed(777)
    noise = torch.randn((B, ACTION_HORIZON, ACTION_DIM_10D), generator=g).to(device)
    pertub = torch.randn((B, ACTION_HORIZON, ACTION_DIM_10D), generator=g).to(device)
    ts = torch.randint(0, pol_a.num_train_timesteps, (B,), generator=g).to(device)

    out_a = pol_a.compute_loss(
        obs_4x4=batch["obs_4x4"],
        precomputed_demo_768=batch["precomputed_demo_768"],
        chunk_pad_mask=batch["chunk_pad_mask"],
        actions_10d=batch["actions_10d"],
        noise=noise,
        pertub=pertub,
        timesteps=ts,
    )
    out_a["loss"].backward()

    out_b = forward_policy_with_distill(
        pol_b,
        obs_4x4=batch["obs_4x4"],
        precomputed_demo_768=batch["precomputed_demo_768"],
        chunk_pad_mask=batch["chunk_pad_mask"],
        actions_10d=batch["actions_10d"],
        lambda_corr=0.0,
        noise=noise,
        pertub=pertub,
        timesteps=ts,
    )
    out_b["loss"].backward()

    loss_diff = float((out_a["loss"] - out_b["loss"]).abs().item())
    max_grad_diff = 0.0
    for (na, pa), (nb, pb) in zip(pol_a.named_parameters(), pol_b.named_parameters()):
        assert na == nb
        if pa.grad is not None and pb.grad is not None:
            d = float((pa.grad - pb.grad).abs().max().item())
            max_grad_diff = max(max_grad_diff, d)

    # Also verify non-zero lambda_corr leaves inference params count untouched & heads 4..7 zero direct corr grad
    pol_b.zero_grad(set_to_none=True)
    M = batch["chunk_pad_mask"].shape[1]
    p_s = torch.full((B, M), 1.0 / M, device=device)
    p_s = p_s.masked_fill(batch["chunk_pad_mask"], 0.0)
    p_s = p_s / p_s.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    w_c = torch.ones((B,), device=device)
    out_c = forward_policy_with_distill(
        pol_b,
        obs_4x4=batch["obs_4x4"],
        precomputed_demo_768=batch["precomputed_demo_768"],
        chunk_pad_mask=batch["chunk_pad_mask"],
        actions_10d=batch["actions_10d"],
        lambda_corr=0.02,
        p_star=p_s,
        w_conf=w_c,
        noise=noise,
        pertub=pertub,
        timesteps=ts,
    )
    out_c["corr_loss"].backward()
    # Check layer 3 Q/K grad on supervised heads (0..3) vs unsupervised heads (4..7)
    ca3 = pol_b.reference_reader.layers[3].cross_attn
    dh = ca3.head_dim
    q_grad = ca3.q_proj.weight.grad.view(ca3.num_heads, dh, -1)
    g_sup_heads = float(q_grad[:4].norm().item())
    g_free_heads = float(q_grad[4:].norm().item())
    # Check action_decoder gets ZERO gradient from corr_loss!
    unet_corr_grad = float(sum(p.grad.norm().item() for p in pol_b.action_decoder.parameters() if p.grad is not None))

    res = {
        "loss_abs_diff": loss_diff,
        "max_grad_abs_diff": max_grad_diff,
        "trainable_params": pol_b.parameter_summary()["total_trainable"],
        "layer3_q_corr_grad_sup_heads_0_3": round(g_sup_heads, 6),
        "layer3_q_corr_grad_free_heads_4_7": round(g_free_heads, 6),
        "action_decoder_corr_grad": round(unet_corr_grad, 6),
        "passed": (loss_diff < 1e-6) and (max_grad_diff < 1e-6) and (g_sup_heads > 0.0) and (g_free_heads == 0.0) and (unet_corr_grad == 0.0),
    }
    print(json.dumps(res, indent=2), flush=True)
    assert res["passed"], f"Equivalence test FAILED: {res}"
    del bank, pol_a, pol_b
    torch.cuda.empty_cache()
    return res


def run_grad_audit(device: torch.device, tau: float = 0.05) -> Dict[str, Any]:
    print("\n=== [Phase 4 Test 2] Real-Batch Gradient Audit across Models & Benchmarks ===", flush=True)
    out: Dict[str, Any] = {"tau": tau, "entries": {}}

    for bm in ("combination", "chain"):
        for mk in CORE_MODELS:
            bank = D2FrozenChunkS5Bank(
                benchmark=bm,
                chunk_cache_path=Path(MODEL_SPECS[mk]["chunk_cache"]),
                device=device,
                seed=42,
            )
            priv_zop = build_or_load_privileged_query_op_unit(mk, bm, bank, device)

            # Audit at BOTH fresh init AND trained seed=42 policy (so we see realistic mid/late training grad scale!)
            seed_everything(142)
            pol_init = D2CompactPolicy(
                action_normalizer=bank.action_normalizer,
                latent_slots=NUM_SPATIAL_TOKENS,
                reader_dim=READER_DIM,
                reader_heads=READER_HEADS,
                reader_layers=READER_LAYERS,
                cond_proj_dim=COND_PROJ_DIM,
                unet_down_dims=UNET_DOWN_DIMS,
                dropout=DEFAULT_DROPOUT,
                use_query_in_norm=True,
                use_demo_in_norm=True,
                demo_alpha_init=DEFAULT_ALPHA_M_INIT,
                use_qk_rmsnorm=True,
                max_params_limit=MAX_PARAMS_LIMIT,
            ).to(device)
            pol_mid = D2CompactPolicy(
                action_normalizer=bank.action_normalizer,
                latent_slots=NUM_SPATIAL_TOKENS,
                reader_dim=READER_DIM,
                reader_heads=READER_HEADS,
                reader_layers=READER_LAYERS,
                cond_proj_dim=COND_PROJ_DIM,
                unet_down_dims=UNET_DOWN_DIMS,
                dropout=DEFAULT_DROPOUT,
                use_query_in_norm=True,
                use_demo_in_norm=True,
                demo_alpha_init=DEFAULT_ALPHA_M_INIT,
                use_qk_rmsnorm=True,
                max_params_limit=MAX_PARAMS_LIMIT,
            ).to(device)
            pl = torch.load(MODEL_SPECS[mk]["s42_policy"][bm], map_location="cpu", weights_only=False)
            pol_mid.load_state_dict(pl["policy_state_dict"], strict=True)

            # Build 4 real S5 training batches
            order, demos, _ = bank.sample_epoch_schedule(0)
            bs = 128
            for stage_tag, pol in (("init", pol_init), ("trained_s42", pol_mid)):
                pol.train()
                reader_params = [p for p in pol.reference_reader.parameters() if p.requires_grad]
                g_diff_norms, g_corr_norms, corr_vals, diff_vals, w_confs = [], [], [], [], []
                for bi in range(3):
                    lo = bi * bs
                    hi = lo + bs
                    idx = order[lo:hi]
                    q_eps = bank.train_episodes[idx]
                    q_ks = bank.train_ks[idx]
                    d_eps = demos[lo:hi]
                    batch = bank._gather_batch(q_eps, q_ks, d_eps)
                    idx_t = torch.from_numpy(idx.astype(np.int64)).to(device)
                    q_ep_t = torch.from_numpy(q_eps.astype(np.int64)).to(device)
                    d_ep_t = torch.from_numpy(d_eps.astype(np.int64)).to(device)
                    q_k_t = torch.from_numpy(q_ks.astype(np.int64)).to(device)
                    q_rt = (q_k_t.float() / (bank.s4_lengths[q_ep_t].float() - 1.0).clamp_min(1.0)).clamp(0.0, 1.0)
                    d_lens = bank.chunk_lengths[d_ep_t]
                    is_cross = q_ep_t != d_ep_t

                    p_star, w_conf = compute_teacher_distribution(
                        teacher_mode="own_per_cell_op",
                        z_q_op_unit=priv_zop[idx_t],
                        demo_768=batch["precomputed_demo_768"],
                        chunk_pad_mask=batch["chunk_pad_mask"],
                        q_rel_time=q_rt,
                        demo_lengths=d_lens,
                        is_cross=is_cross,
                        tau=tau,
                    )
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        res = forward_policy_with_distill(
                            pol,
                            obs_4x4=batch["obs_4x4"],
                            precomputed_demo_768=batch["precomputed_demo_768"],
                            chunk_pad_mask=batch["chunk_pad_mask"],
                            actions_10d=batch["actions_10d"],
                            lambda_corr=1.0,
                            p_star=p_star,
                            w_conf=w_conf,
                        )
                    gd = torch.autograd.grad(res["action_loss"], reader_params, retain_graph=True, allow_unused=True)
                    gc = torch.autograd.grad(res["corr_loss"], reader_params, retain_graph=False, allow_unused=True)
                    gd_n = math.sqrt(sum(float(x.float().square().sum().item()) for x in gd if x is not None))
                    gc_n = math.sqrt(sum(float(x.float().square().sum().item()) for x in gc if x is not None))
                    g_diff_norms.append(gd_n)
                    g_corr_norms.append(gc_n)
                    diff_vals.append(float(res["action_loss"].item()))
                    corr_vals.append(float(res["corr_loss"].item()))
                    w_confs.append(float(w_conf.mean().item()))

                md = float(np.mean(g_diff_norms))
                mc = float(np.mean(g_corr_norms))
                lam_for_15pct = 0.15 * md / max(mc, 1e-8)
                key = f"{bm}_{mk}_{stage_tag}"
                out["entries"][key] = {
                    "diff_loss": round(float(np.mean(diff_vals)), 5),
                    "corr_kl": round(float(np.mean(corr_vals)), 5),
                    "mean_w_conf": round(float(np.mean(w_confs)), 4),
                    "reader_grad_diff": round(md, 5),
                    "reader_grad_corr_at_lam1": round(mc, 5),
                    "ratio_corr_over_diff_at_lam1": round(mc / max(md, 1e-8), 3),
                    "suggested_lambda_for_15pct_grad": round(lam_for_15pct, 5),
                }
                print(
                    f"  [GradAudit {key:32s}] L_diff={np.mean(diff_vals):.4f} L_kl={np.mean(corr_vals):.4f} "
                    f"w_conf={np.mean(w_confs):.3f} | ||g_diff||={md:.4f} ||g_corr||={mc:.4f} "
                    f"-> lam@15%={lam_for_15pct:.5f}",
                    flush=True,
                )
            del bank, priv_zop, pol_init, pol_mid
            torch.cuda.empty_cache()

    # Recommend one single uniform gentle lambda across models (geometric mean of trained_s42 15%-target lambdas)
    mid_lams = [v["suggested_lambda_for_15pct_grad"] for k, v in out["entries"].items() if k.endswith("trained_s42")]
    rec_lam = round(float(np.exp(np.mean(np.log(np.clip(mid_lams, 1e-5, 1.0))))), 4)
    out["recommended_uniform_lambda"] = rec_lam
    atomic_write_json(out, D12_PHASE4_DIR / "phase4_grad_audit.json")
    print(f"[Phase 4 Grad Audit DONE] recommended_uniform_lambda = {rec_lam}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Phase 4 Downstream Policy Training with Correspondence Distillation
# ---------------------------------------------------------------------------

def run_train_distill(args: argparse.Namespace) -> Path:
    total_steps = (
        int(args.total_steps)
        if args.total_steps is not None
        else (COMBO_TOTAL_STEPS if args.benchmark == "combination" else CHAIN_TOTAL_STEPS)
    )
    val_every = (
        int(args.val_every)
        if args.val_every is not None
        else (COMBO_VAL_EVERY if args.benchmark == "combination" else CHAIN_VAL_EVERY)
    )
    tag = args.run_tag or f"{args.teacher_mode}_lam{args.lambda_corr:g}"
    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else D12_PHASE4_DIR / "policies" / tag / args.model / args.benchmark / f"seed{args.seed}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "best.pt").is_file() and (out_dir / "val_gate.json").is_file() and not args.overwrite:
        print(f"[Phase4 Train] Skipping completed {tag}/{args.model}/{args.benchmark}/s{args.seed}", flush=True)
        return out_dir / "best.pt"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    spec = MODEL_SPECS[args.model]
    chunk_cache_path = Path(spec["chunk_cache"])
    encoder_ckpt_path = Path(spec["encoder_ckpt"])

    t_start = time.monotonic()
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    seed_everything(args.seed)
    bank = D2FrozenChunkS5Bank(
        benchmark=args.benchmark,
        chunk_cache_path=chunk_cache_path,
        device=device,
        p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
        self_ratio=DEFAULT_SELF_RATIO,
        seed=args.seed,
    )
    priv_zop = (
        build_or_load_privileged_query_op_unit(args.model, args.benchmark, bank, device)
        if args.teacher_mode in ("own_per_cell_op", "shuffled")
        else None
    )

    seed_everything(args.seed + 100)
    policy = D2CompactPolicy(
        action_normalizer=bank.action_normalizer,
        latent_slots=NUM_SPATIAL_TOKENS,
        reader_dim=READER_DIM,
        reader_heads=READER_HEADS,
        reader_layers=READER_LAYERS,
        cond_proj_dim=COND_PROJ_DIM,
        unet_down_dims=UNET_DOWN_DIMS,
        dropout=DEFAULT_DROPOUT,
        use_query_in_norm=True,
        use_demo_in_norm=True,
        demo_alpha_init=DEFAULT_ALPHA_M_INIT,
        use_qk_rmsnorm=True,
        max_params_limit=MAX_PARAMS_LIMIT,
    ).to(device)
    param_summary = policy.parameter_summary()

    seed_everything(args.seed + 1000)
    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    warmup_steps = min(int(DEFAULT_WARMUP_STEPS), max(1, total_steps // 10))
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=DEFAULT_LR,
        betas=(DEFAULT_BETA1, DEFAULT_BETA2),
        weight_decay=DEFAULT_WEIGHT_DECAY,
    )
    scheduler = get_cosine_schedule_with_min_ratio(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
        min_lr_ratio=DEFAULT_MIN_LR / DEFAULT_LR,
    )
    ema = EMAModel(
        trainable_params,
        decay=DEFAULT_EMA_DECAY,
        min_decay=0.0,
        update_after_step=0,
        foreach=True,
    ).to(device)

    sup_layers = tuple(int(x) for x in args.sup_layers)
    sup_heads = tuple(int(x) for x in args.sup_heads)

    config: Dict[str, Any] = {
        "experiment": f"d12_phase4_{tag}",
        "variant": str(args.model),
        "benchmark": str(args.benchmark),
        "chunk_cache_path": str(chunk_cache_path.resolve()),
        "encoder_ckpt_path": str(encoder_ckpt_path.resolve()),
        "arch_key": f"D2_Compact32_{args.model}",
        "latent_slots": NUM_SPATIAL_TOKENS,
        "reader_dim": READER_DIM,
        "reader_heads": READER_HEADS,
        "reader_layers": READER_LAYERS,
        "cond_proj_dim": COND_PROJ_DIM,
        "global_cond_dim": int(policy.global_cond_dim),
        "use_query_in_norm": True,
        "use_demo_in_norm": True,
        "demo_alpha_init": DEFAULT_ALPHA_M_INIT,
        "use_qk_rmsnorm": True,
        "frozen_demo_encoder": True,
        "unet_down_dims": list(UNET_DOWN_DIMS),
        "policy_seed": int(args.seed),
        "total_steps": total_steps,
        "val_every_steps": val_every,
        "batch_size": DEFAULT_BATCH_SIZE,
        "teacher_mode": str(args.teacher_mode),
        "lambda_corr": float(args.lambda_corr),
        "tau": float(args.tau),
        "sup_layers": list(sup_layers),
        "sup_heads": list(sup_heads),
        "trainable_params": int(param_summary["total_trainable"]),
        "device_name": dev_name,
    }
    atomic_write_json(config, out_dir / "config.json")
    print(
        f"[Phase4 Policy:{tag}/{args.model}/{args.benchmark}/s{args.seed}] "
        f"trainable={param_summary['total_trainable']/1e6:.2f}M steps={total_steps} "
        f"lam={args.lambda_corr} tau={args.tau} layers={sup_layers} heads={sup_heads} dev={dev_name}",
        flush=True,
    )

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )

    history: List[Dict[str, Any]] = []
    best_val_mse = float("inf")
    best_step = 0
    best_eval_idx = 0
    best_val_snapshot: Dict[str, Any] = {}
    eval_idx = 0
    acc_diff = 0.0
    acc_corr = 0.0
    acc_wconf = 0.0
    acc_n = 0
    t_win = time.monotonic()

    policy.train()
    global_step = 0
    pass_idx = 0
    bs = DEFAULT_BATCH_SIZE

    while global_step < total_steps:
        order, demos, _ = bank.sample_epoch_schedule(pass_idx)
        n_full = len(order) // bs
        for b in range(n_full):
            if global_step >= total_steps:
                break
            lo = b * bs
            hi = lo + bs
            idx = order[lo:hi]
            q_eps = bank.train_episodes[idx]
            q_ks = bank.train_ks[idx]
            d_eps = demos[lo:hi]
            batch = bank._gather_batch(q_eps, q_ks, d_eps)
            global_step += 1

            p_star, w_conf = None, None
            if float(args.lambda_corr) > 0.0:
                q_ep_t = torch.from_numpy(q_eps.astype(np.int64)).to(device, non_blocking=True)
                d_ep_t = torch.from_numpy(d_eps.astype(np.int64)).to(device, non_blocking=True)
                q_k_t = torch.from_numpy(q_ks.astype(np.int64)).to(device, non_blocking=True)
                q_rt = (q_k_t.float() / (bank.s4_lengths[q_ep_t].float() - 1.0).clamp_min(1.0)).clamp(0.0, 1.0)
                d_lens = bank.chunk_lengths[d_ep_t]
                is_cross = q_ep_t != d_ep_t
                zq_b = priv_zop[torch.from_numpy(idx.astype(np.int64)).to(device, non_blocking=True)] if priv_zop is not None else None
                p_star, w_conf = compute_teacher_distribution(
                    teacher_mode=args.teacher_mode,
                    z_q_op_unit=zq_b,
                    demo_768=batch["precomputed_demo_768"],
                    chunk_pad_mask=batch["chunk_pad_mask"],
                    q_rel_time=q_rt,
                    demo_lengths=d_lens,
                    is_cross=is_cross,
                    tau=args.tau,
                    rng_seed=args.seed * 100000 + global_step,
                )

            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                out = forward_policy_with_distill(
                    policy,
                    obs_4x4=batch["obs_4x4"],
                    precomputed_demo_768=batch["precomputed_demo_768"],
                    chunk_pad_mask=batch["chunk_pad_mask"],
                    actions_10d=batch["actions_10d"],
                    lambda_corr=args.lambda_corr,
                    p_star=p_star,
                    w_conf=w_conf,
                    sup_layers=sup_layers,
                    sup_heads=sup_heads,
                )
                loss = out["loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, DEFAULT_GRAD_CLIP)
            optimizer.step()
            scheduler.step()
            ema.step(trainable_params)

            acc_diff += float(out["action_loss"].item())
            acc_corr += float(out["corr_loss"].item())
            acc_wconf += float(w_conf.mean().item()) if w_conf is not None else 0.0
            acc_n += 1

            if (global_step % args.log_every == 0) and (global_step % val_every != 0) and (global_step != total_steps):
                dt = max(time.monotonic() - t_win, 1e-6)
                print(
                    f"[P4:{tag}/{args.model}/{args.benchmark}] step={global_step}/{total_steps} (pass {pass_idx}) "
                    f"diff={acc_diff/acc_n:.5f} kl={acc_corr/acc_n:.4f} w={acc_wconf/acc_n:.3f} "
                    f"lr={scheduler.get_last_lr()[0]:.2e} ({acc_n/dt:.2f} it/s, {time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

            if (global_step % val_every == 0) or (global_step == total_steps):
                eval_idx += 1
                train_sec = time.monotonic() - t_win
                it_per_sec = acc_n / max(train_sec, 1e-6)
                t_val = time.monotonic()
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)
                val_metrics = evaluate_validation_frozen(
                    policy,
                    bank,
                    batch_size=min(128, bs),
                    ddim_max_samples=DEFAULT_VAL_DDIM_SAMPLES,
                    val_seed=DEFAULT_VAL_SEED,
                    use_bf16=True,
                )
                val_sec = time.monotonic() - t_val
                cur_mse = float(val_metrics["ddim"]["cross"]["action10_mse"])
                is_best = cur_mse < best_val_mse
                if is_best:
                    best_val_mse = cur_mse
                    best_step = global_step
                    best_eval_idx = eval_idx
                    best_val_snapshot = val_metrics
                    _save_ckpt(
                        out_dir / "best.pt",
                        policy=policy,
                        variant=args.model,
                        eval_idx=eval_idx,
                        global_step=global_step,
                        pass_idx=pass_idx,
                        config=config,
                        val_metrics=val_metrics,
                    )
                if global_step == total_steps:
                    _save_ckpt(
                        out_dir / "last_ema.pt",
                        policy=policy,
                        variant=args.model,
                        eval_idx=eval_idx,
                        global_step=global_step,
                        pass_idx=pass_idx,
                        config=config,
                        val_metrics=val_metrics,
                    )
                for p_param, b_param in zip(trainable_params, backup):
                    p_param.data.copy_(b_param)
                policy.train()

                peak_vram_gib = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    if device.type == "cuda"
                    else 0.0
                )
                tr_diff = acc_diff / max(acc_n, 1)
                tr_kl = acc_corr / max(acc_n, 1)
                history.append(
                    {
                        "eval_idx": eval_idx,
                        "global_step": global_step,
                        "pass_idx": pass_idx,
                        "elapsed_sec": round(time.monotonic() - t_start, 1),
                        "it_per_sec": round(it_per_sec, 2),
                        "peak_vram_gib": round(peak_vram_gib, 2),
                        "train_diff_loss": tr_diff,
                        "train_corr_kl": tr_kl,
                        "is_best": is_best,
                        "val": val_metrics,
                    }
                )
                atomic_write_json(
                    {
                        "config": config,
                        "best_step": best_step,
                        "best_eval_idx": best_eval_idx,
                        "best_val_cross_mse10": best_val_mse,
                        "best_val": best_val_snapshot,
                        "peak_vram_gib": round(peak_vram_gib, 2),
                        "elapsed_sec": round(time.monotonic() - t_start, 1),
                        "history": history,
                    },
                    out_dir / "metrics.json",
                )
                print(
                    f"[P4 Val:{tag}/{args.model}/{args.benchmark}] step={global_step}/{total_steps} ({it_per_sec:.2f} it/s) "
                    f"diff={tr_diff:.5f} kl={tr_kl:.4f} val_mse10={cur_mse:.5f} "
                    f"wrong_r={val_metrics['wrong_demo_ratio']:.3f}x nodemo_r={val_metrics['no_demo_ratio']:.3f}x "
                    f"grip={100*val_metrics['ddim']['cross']['grip_sign_acc']:.2f}% "
                    f"sink={val_metrics['losses']['sink_mass']:.4f} {'*BEST*' if is_best else ''} "
                    f"({time.monotonic()-t_start:.0f}s, {peak_vram_gib:.1f} GiB)",
                    flush=True,
                )
                acc_diff = 0.0
                acc_corr = 0.0
                acc_wconf = 0.0
                acc_n = 0
                t_win = time.monotonic()
        pass_idx += 1

    best_sink = float(best_val_snapshot["losses"]["sink_mass"])
    best_wr = float(best_val_snapshot["wrong_demo_ratio"])
    gate2 = {
        "tag": tag,
        "model": args.model,
        "benchmark": args.benchmark,
        "seed": int(args.seed),
        "best_step": best_step,
        "best_val_cross_mse10": round(best_val_mse, 5),
        "val_sink_mass": round(best_sink, 4),
        "wrong_demo_ratio": round(best_wr, 4),
        "passed": (best_sink <= GATE_DOWNSTREAM_VAL_SINK_MAX) and (best_wr >= GATE_DOWNSTREAM_WRONG_CROSS_MIN),
    }
    atomic_write_json(gate2, out_dir / "val_gate.json")
    print(f"[P4 Gate 2 | {tag}/{args.model}/{args.benchmark}/s{args.seed}] {gate2}", flush=True)
    return out_dir / "best.pt"


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", type=str, required=True, choices=("test_equiv", "grad_audit", "train"))
    p.add_argument("--model", type=str, default="d3_cell_reuse", choices=list(CORE_MODELS))
    p.add_argument("--benchmark", type=str, default="combination", choices=("combination", "chain"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--teacher-mode", type=str, default="own_per_cell_op", choices=("own_per_cell_op", "time_progress", "shuffled"))
    p.add_argument("--lambda-corr", type=float, default=0.01)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--sup-layers", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--sup-heads", nargs="+", type=int, default=[0, 1, 2, 3])
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--val-every", type=int, default=None)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--run-tag", type=str, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.mode == "test_equiv":
        run_test_equiv(device)
    elif args.mode == "grad_audit":
        run_grad_audit(device, tau=args.tau)
    elif args.mode == "train":
        run_train_distill(args)


if __name__ == "__main__":
    main()
