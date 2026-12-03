"""E28 — Experience-Conditioned Robot Policy Architectures.

Implements independent Experience Memory pathways attached directly to the Diffusion
Action Decoder while preserving the intact Original Demo pathway 100% untouched:

  1. Intact Original Demo Pathway (FROZEN in Stage 1):
       (h_q, h_mem, b_mem) -> Frozen Reader -> z_c_demo, w_demo
                           -> Frozen SpatialAdapter -> z_hat_demo
                           -> Frozen VisualSkipCond(z_hat_demo, h_q) -> c_demo (B, 3072)

  2. Independent Experience Memory Pathway (bypassing Demo Reader & SpatialAdapter!):
     - Scheme A (`indep_tokens`): Independent G2 Behavior Tokens `(B, M, R, 4, 768)` +
       clip initial visual state `v0_exp (B, M, R, 2, 768)` + E27 Compatibility Score
       Attention Prior + Learned Null/Skip Sink Token -> 2-layer Zero-Shortcut Cross-Attention
       Reader -> State-Dependent Scalar-Gated Memory Adapter injecting directly into
       `ConditionalUnet1D` (`global_cond` + optional horizon-aligned `up_modules[-1]`).
     - Scheme B (`action_prior`): Strictly S5-only 5-fold OOF Action Proxy predictions
       `a10_hat (B, M, R, 16, 10)` + interaction metadata `(gp, ct, geo, std)` ->
       Independent Cross-Attention Reader with E27 Compatibility Prior & Null Sink ->
       State-Dependent Scalar-Gated global + 16-step horizon-aligned conditioning into
       `ConditionalUnet1D` (NEVER replacing the final action; preserving Demo & visual cond).
     - Hybrid (`hybrid_ab`): Independent Memory Tokens + Action Prior jointly feeding the
       Diffusion Action Decoder.

Strict Zero-Shortcut & Anti-Leakage Mathematical Invariants:
  - Value stream & Decoder Adapter projections are 100% bias-free (`RMSNorm` + `Linear(bias=False)`)
    with fixed-zero Null/Skip value `v_null = 0`.
  - When `no_memory=True` (Memory masked), `e_mem == 0`, `delta_c == 0`, `local_down == 0`,
    and `local_up == 0` IDENTICALLY (bit-for-bit identical to untouched Demo-Only Policy!).
  - State gate is strictly low-dimensional (1 scalar per token / sample, NOT 3072D), making
    it mathematically impossible to learn an `(h_q, z_demo)` shortcut under Random Memory.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F

from e21 import ACTION_DIM_10D, ACTION_HORIZON, EMBED_DIM, NUM_BEHAVIOR_TOKENS
from e21.policy import E21Policy


class _RMSNormNoBias(nn.Module):
    """Bias-free RMSNorm preserving exact zero fixed point: RMSNorm(0) == 0."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(dtype=x.dtype) * self.weight


class _BiasFreeFFN(nn.Module):
    """Bias-free FFN preserving exact zero fixed point: FFN(0) == 0."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm = _RMSNormNoBias(dim)
        self.fc1 = nn.Linear(dim, hidden_dim, bias=False)
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=False)
        self.drop2 = nn.Dropout(dropout)
        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(F.gelu(self.fc1(self.norm(x))))))


class _ZeroShortcutExpCrossAttnLayer(nn.Module):
    """Cross-attention layer reading strictly from Experience Memory with Null/Skip Sink.

    Strict Zero-Shortcut Invariants:
      - `v_proj`, `out_proj`, and optional self-attn `v/out` are `bias=False`.
      - Appends a learnable Null/Skip key `k_null` paired with fixed ZERO value `v_null = 0`.
      - When all experience tokens are masked (`no_memory=True`), `attn_null == 1.0` and
        output is identically `0.0` (exact zero fixed point across all layers!).
    """

    def __init__(
        self,
        dim: int = 512,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
        *,
        is_first_layer: bool = False,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.is_first_layer = bool(is_first_layer)

        if not self.is_first_layer:
            self.sa_norm = _RMSNormNoBias(self.dim)
            self.sa_q = nn.Linear(self.dim, self.dim, bias=False)
            self.sa_k = nn.Linear(self.dim, self.dim, bias=False)
            self.sa_v = nn.Linear(self.dim, self.dim, bias=False)
            self.sa_out = nn.Linear(self.dim, self.dim, bias=False)
            self.ca_u_norm = _RMSNormNoBias(self.dim)
            self.q_u_proj = nn.Linear(self.dim, self.dim, bias=False)

        self.q_proj = nn.Linear(self.dim, self.dim)
        self.k_proj = nn.Linear(self.dim, self.dim)
        self.v_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.out_proj = nn.Linear(self.dim, self.dim, bias=False)

        # Learnable Null/Skip sink key (paired with exact ZERO value!)
        self.k_null = nn.Parameter(torch.zeros(1, 1, self.dim))
        self.null_logit_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
        self.ffn = _BiasFreeFFN(self.dim, ffn_dim, dropout=dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.k_null, mean=0.0, std=0.02)
        if not self.is_first_layer:
            for m in (self.sa_q, self.sa_k, self.sa_v, self.sa_out, self.q_u_proj):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _self_attend_zero_fixed(self, u: torch.Tensor) -> torch.Tensor:
        B, L, D = u.shape
        H, Dh = self.num_heads, self.head_dim
        h = self.sa_norm(u)
        q = self.sa_q(h).view(B, L, H, Dh).transpose(1, 2)
        k = self.sa_k(h).view(B, L, H, Dh).transpose(1, 2)
        v = self.sa_v(h).view(B, L, H, Dh).transpose(1, 2)
        logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        attn = self.attn_drop(torch.softmax(logits, dim=-1))
        out = torch.matmul(attn.to(dtype=v.dtype), v).transpose(1, 2).contiguous().view(B, L, D)
        return self.proj_drop(self.sa_out(out))

    def _cross_attend_with_null(
        self,
        q_in: torch.Tensor,
        k_exp: torch.Tensor,
        v_exp: torch.Tensor,
        exp_pad_mask: Optional[torch.Tensor],
        logit_bias: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(out, mem_attn_weight, exp_attn_probs)`."""
        B, Lq, D = q_in.shape
        Lk = k_exp.shape[1]
        H, Dh = self.num_heads, self.head_dim

        q = self.q_proj(q_in).view(B, Lq, H, Dh).transpose(1, 2)  # (B, H, Lq, Dh)

        # Append Null/Skip sink key
        k_null_b = self.k_null.expand(B, 1, D).to(dtype=k_exp.dtype)
        k_all = torch.cat([k_exp, k_null_b], dim=1)  # (B, Lk+1, D)
        k = self.k_proj(k_all).view(B, Lk + 1, H, Dh).transpose(1, 2)
        v = self.v_proj(v_exp).view(B, Lk, H, Dh).transpose(1, 2)  # (B, H, Lk, Dh)

        logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale  # (B, H, Lq, Lk+1)
        if logit_bias is not None:
            logits[:, :, :, :Lk] = logits[:, :, :, :Lk] + logit_bias[:, None, None, :]
        logits[:, :, :, Lk] = logits[:, :, :, Lk] + self.null_logit_bias

        if exp_pad_mask is not None:
            mask_b = exp_pad_mask.to(device=logits.device, dtype=torch.bool)
            logits[:, :, :, :Lk] = logits[:, :, :, :Lk].masked_fill(mask_b[:, None, None, :], float("-inf"))

        attn = torch.softmax(logits, dim=-1)  # (B, H, Lq, Lk+1), float32
        attn_exp = attn[:, :, :, :Lk]         # (B, H, Lq, Lk)
        attn_null = attn[:, :, :, Lk]         # (B, H, Lq)

        # Because v_null == 0 identically, output uses ONLY attn_exp @ v!
        attn_exp_drop = self.attn_drop(attn_exp)
        out = torch.matmul(attn_exp_drop.to(dtype=v.dtype), v)  # (B, H, Lq, Dh)
        out = out.transpose(1, 2).contiguous().view(B, Lq, D)
        out = self.proj_drop(self.out_proj(out))

        mem_attn_w = (1.0 - attn_null).mean(dim=(1, 2))  # (B,) fraction attending to real experiences
        exp_attn_mean = attn_exp.mean(dim=(1, 2))        # (B, Lk)
        return out, mem_attn_w, exp_attn_mean

    def forward(
        self,
        u: Optional[torch.Tensor],
        q_cond: torch.Tensor,
        k_exp: torch.Tensor,
        v_exp: torch.Tensor,
        exp_pad_mask: Optional[torch.Tensor] = None,
        logit_bias: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.is_first_layer:
            ca_out, mem_w, exp_attn = self._cross_attend_with_null(
                q_cond, k_exp, v_exp, exp_pad_mask, logit_bias
            )
            u_out = ca_out + self.ffn(ca_out)
            return u_out, mem_w, exp_attn

        assert u is not None
        x = u + self._self_attend_zero_fixed(u)
        q_in = q_cond + self.q_u_proj(self.ca_u_norm(x))
        ca_out, mem_w, exp_attn = self._cross_attend_with_null(
            q_in, k_exp, v_exp, exp_pad_mask, logit_bias
        )
        x = x + ca_out
        x = x + self.ffn(x)
        return x, mem_w, exp_attn


def _compute_compat_and_slot_prior(
    *,
    exp_scores: Optional[torch.Tensor],  # (B, M, R)
    w_demo: torch.Tensor,                # (B, M)
    mem_pad_mask: Optional[torch.Tensor],
    prior_beta: torch.Tensor,
    slot_gamma: torch.Tensor,
    use_compat_prior: bool,
    B: int,
    M: int,
    R: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute per-clip attention prior `(B, M, R)` combining E27 Compatibility Score
    (within-slot z-scored across R ranks) and intact Demo slot attention alignment."""
    prior = torch.zeros((B, M, R), device=device, dtype=torch.float32)

    if use_compat_prior and (exp_scores is not None):
        sc = exp_scores.float()
        if R > 1:
            mu = sc.mean(dim=-1, keepdim=True)
            sd = sc.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-3)
            sc_z = ((sc - mu) / sd).clamp(-3.0, 3.0)
        else:
            # With R=1, standardize across valid slots M
            if mem_pad_mask is not None:
                valid = (~mem_pad_mask).float().unsqueeze(-1)
                cnt = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
                mu = (sc * valid).sum(dim=1, keepdim=True) / cnt
                var = (((sc - mu) ** 2) * valid).sum(dim=1, keepdim=True) / cnt
                sd = var.sqrt().clamp_min(1e-3)
                sc_z = ((sc - mu) / sd).clamp(-3.0, 3.0) * valid
            else:
                mu = sc.mean(dim=1, keepdim=True)
                sd = sc.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-3)
                sc_z = ((sc - mu) / sd).clamp(-3.0, 3.0)
        prior = prior + prior_beta * sc_z

    # Soft temporal alignment to the intact Demo's attended slot distribution
    w_safe = w_demo.detach().float().clamp_min(1e-4)
    log_w = torch.log(w_safe)  # (B, M)
    # Center log_w across valid slots so slot_gamma doesn't shift the Null-token balance
    if mem_pad_mask is not None:
        valid_m = (~mem_pad_mask).float()
        mean_lw = (log_w * valid_m).sum(dim=1, keepdim=True) / valid_m.sum(dim=1, keepdim=True).clamp_min(1.0)
    else:
        mean_lw = log_w.mean(dim=1, keepdim=True)
    log_w_c = (log_w - mean_lw).clamp(-6.0, 6.0)
    prior = prior + slot_gamma * log_w_c.unsqueeze(-1)
    return prior


class IndependentMemoryModule(nn.Module):
    """Scheme A: Independent Experience Memory Tokens Reader + Gated Memory Adapter.

    Each retrieved clip retains 4 independent G2 Behavior Tokens (NEVER averaged with
    original Demo or across retrieved clips). Reads via 2-layer Zero-Shortcut Cross-Attention
    using E27 Compatibility Score + Demo Slot Prior + clip initial frame `v0_exp` (t=0) +
    Null/Skip Sink, and injects directly into the Diffusion Decoder via a zero-initialized,
    bias-free, state-dependent scalar-gated residual adapter.
    """

    def __init__(
        self,
        *,
        dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
        max_top_r: int = 8,
        use_compat_prior: bool = True,
        use_v0_key: bool = True,
        use_temporal_up: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim = int(dim)
        self.use_compat_prior = bool(use_compat_prior)
        self.use_v0_key = bool(use_v0_key)
        self.use_temporal_up = bool(use_temporal_up)

        # Query encoder: current Query observation h_q + intact Demo latent z_hat_demo
        self.hq_norm = nn.LayerNorm(EMBED_DIM)
        self.hq_proj = nn.Linear(EMBED_DIM, self.dim)
        self.zd_norm = nn.LayerNorm(EMBED_DIM)
        self.zd_proj = nn.Linear(EMBED_DIM, self.dim)
        self.q_pos_emb = nn.Parameter(torch.randn(1, NUM_BEHAVIOR_TOKENS, self.dim) * 0.02)
        self.q_in_norm = nn.LayerNorm(self.dim)

        # Experience Key & Value encoders (Value is STRICTLY bias-free G2 behavior tokens!)
        self.b_key_norm = nn.LayerNorm(EMBED_DIM)
        self.b_key_proj = nn.Linear(EMBED_DIM, self.dim)
        if self.use_v0_key:
            self.v0_key_norm = nn.LayerNorm(2 * EMBED_DIM)
            self.v0_key_proj = nn.Linear(2 * EMBED_DIM, self.dim)
        self.tok_emb = nn.Parameter(torch.randn(1, 1, 1, NUM_BEHAVIOR_TOKENS, self.dim) * 0.02)
        self.rank_emb = nn.Parameter(torch.zeros(1, 1, int(max_top_r), 1, self.dim))
        self.k_exp_norm = nn.LayerNorm(self.dim)

        # Strictly bias-free value projection from normalized G2 tokens
        self.b_val_proj = nn.Linear(EMBED_DIM, self.dim, bias=False)

        # Learnable Attention Priors
        if self.use_compat_prior:
            self.prior_beta = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        else:
            self.register_buffer("prior_beta", torch.tensor(0.0, dtype=torch.float32))
        self.slot_gamma = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        self.layers = nn.ModuleList(
            [
                _ZeroShortcutExpCrossAttnLayer(
                    dim=self.dim,
                    num_heads=num_heads,
                    ffn_dim=2 * self.dim,
                    dropout=dropout,
                    is_first_layer=(i == 0),
                )
                for i in range(int(num_layers))
            ]
        )

        # State-dependent LOW-DIM gate (4 token scalars, NOT 3072D -> impossible to cheat!)
        self.gate_mlp = nn.Sequential(
            nn.LayerNorm(EMBED_DIM * 2 + self.dim),
            nn.Linear(EMBED_DIM * 2 + self.dim, 256),
            nn.GELU(),
            nn.Linear(256, NUM_BEHAVIOR_TOKENS),
        )
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.zeros_(self.gate_mlp[-1].bias)  # sigmoid(0) = 0.5 at init

        # Bias-free, zero-initialized Global Condition Adapter -> (B, 3072)
        self.out_norm = _RMSNormNoBias(self.dim)
        self.out_global_hid = nn.Linear(NUM_BEHAVIOR_TOKENS * self.dim, 1024, bias=False)
        self.out_global_proj = nn.Linear(1024, NUM_BEHAVIOR_TOKENS * EMBED_DIM, bias=False)
        nn.init.normal_(self.out_global_hid.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_global_proj.weight)  # EXACT Demo-Only at step 0!

        # Optional horizon-aligned UNet up_modules[-1] adapter -> (B, 256, 16)
        if self.use_temporal_up:
            self.temp_q = nn.Parameter(torch.randn(1, ACTION_HORIZON, self.dim) * 0.02)
            self.temp_k = nn.Linear(self.dim, self.dim, bias=False)
            self.temp_v = nn.Linear(self.dim, 256, bias=False)
            self.temp_out = nn.Linear(256, 256, bias=False)
            nn.init.normal_(self.temp_k.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.temp_v.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.temp_out.weight)  # EXACT zero at step 0!

        for m in (self.hq_proj, self.zd_proj, self.b_key_proj, self.b_val_proj):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        if self.use_v0_key:
            nn.init.normal_(self.v0_key_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.v0_key_proj.bias)

    def forward(
        self,
        *,
        h_q: torch.Tensor,                       # (B, 4, 768)
        z_hat_demo: torch.Tensor,                # (B, 4, 768)
        w_demo: torch.Tensor,                    # (B, M)
        b_exp_norm: Optional[torch.Tensor],      # (B, M, R, 4, 768)
        v0_exp: Optional[torch.Tensor],          # (B, M, R, 2, 768)
        exp_scores: Optional[torch.Tensor],      # (B, M, R)
        mem_pad_mask: Optional[torch.Tensor],    # (B, M)
        no_memory: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B = h_q.shape[0]
        device = h_q.device
        dtype = h_q.dtype

        if no_memory or b_exp_norm is None:
            return {
                "global_delta": torch.zeros((B, NUM_BEHAVIOR_TOKENS * EMBED_DIM), device=device, dtype=dtype),
                "local_down_delta": None,
                "local_up_delta": None,
                "mem_attn_weight": torch.zeros((B,), device=device, dtype=torch.float32),
                "gate_val": torch.zeros((B,), device=device, dtype=torch.float32),
                "rank_attn_dist": None,
                "eff_num_exp": torch.zeros((B,), device=device, dtype=torch.float32),
                "e_mem": torch.zeros((B, NUM_BEHAVIOR_TOKENS, self.dim), device=device, dtype=dtype),
            }

        _, M, R, K, _ = b_exp_norm.shape
        q_cond = self.q_in_norm(
            self.hq_proj(self.hq_norm(h_q)) + self.zd_proj(self.zd_norm(z_hat_demo)) + self.q_pos_emb
        )

        # Build independent Experience Keys (B, M*R*K, D) & Values (B, M*R*K, D)
        k_raw = self.b_key_proj(self.b_key_norm(b_exp_norm)) + self.tok_emb + self.rank_emb[:, :, :R, :, :]
        if self.use_v0_key and v0_exp is not None:
            v0_k = self.v0_key_proj(self.v0_key_norm(v0_exp.reshape(B, M, R, -1)))  # (B, M, R, D)
            k_raw = k_raw + v0_k.unsqueeze(3)
        k_exp = self.k_exp_norm(k_raw).reshape(B, M * R * K, self.dim)
        v_exp = self.b_val_proj(b_exp_norm).reshape(B, M * R * K, self.dim)

        if mem_pad_mask is not None:
            exp_pad_mask = (
                mem_pad_mask.to(device=device, dtype=torch.bool)[:, :, None, None]
                .expand(B, M, R, K)
                .reshape(B, M * R * K)
            )
        else:
            exp_pad_mask = None

        slot_prior = _compute_compat_and_slot_prior(
            exp_scores=exp_scores,
            w_demo=w_demo,
            mem_pad_mask=mem_pad_mask,
            prior_beta=self.prior_beta,
            slot_gamma=self.slot_gamma,
            use_compat_prior=self.use_compat_prior,
            B=B,
            M=M,
            R=R,
            device=device,
        )
        logit_bias = slot_prior.unsqueeze(-1).expand(B, M, R, K).reshape(B, M * R * K)

        u: Optional[torch.Tensor] = None
        mem_w = torch.zeros((B,), device=device, dtype=torch.float32)
        exp_attn = torch.zeros((B, M * R * K), device=device, dtype=torch.float32)
        for layer in self.layers:
            u, mem_w, exp_attn = layer(u, q_cond, k_exp, v_exp, exp_pad_mask=exp_pad_mask, logit_bias=logit_bias)
        assert u is not None

        # Multi-experience diagnostics: per-rank mass and effective number of distinct clips attended
        clip_attn = exp_attn.reshape(B, M, R, K).sum(dim=-1)  # (B, M, R)
        clip_mass = clip_attn.sum(dim=(1, 2)).clamp_min(1e-6)
        clip_p = (clip_attn / clip_mass[:, None, None]).reshape(B, M * R)  # normalized over real clips
        ent = -(clip_p.clamp_min(1e-8) * clip_p.clamp_min(1e-8).log()).sum(dim=-1)
        eff_num_exp = torch.exp(ent)  # (B,) effective number of distinct experiences jointly used!
        rank_attn = clip_attn.sum(dim=1) / clip_mass[:, None]  # (B, R)

        # State-dependent low-dim gate (4 scalars per sample)
        gate_in = torch.cat([h_q.mean(dim=1), z_hat_demo.mean(dim=1), u.mean(dim=1)], dim=-1)
        g_tok = torch.sigmoid(self.gate_mlp(gate_in))  # (B, 4) in (0, 1)
        g_scalar = g_tok.mean(dim=-1)                  # (B,)

        # Scale by BOTH state gate AND real-memory attention mass (1 - attn_null) so
        # RMSNorm cannot undo Null/Skip attenuation when the policy ignores Memory!
        u_gated = self.out_norm(u) * (g_tok * mem_w[:, None]).unsqueeze(-1).to(dtype=u.dtype)  # (B, 4, D)
        global_delta = self.out_global_proj(F.gelu(self.out_global_hid(u_gated.reshape(B, -1))))

        local_up_delta: Optional[torch.Tensor] = None
        if self.use_temporal_up:
            # Horizon-aligned 16-step temporal readout from 4 gated experience tokens (bias-free!)
            tq = self.temp_q.expand(B, -1, -1).to(dtype=u_gated.dtype)
            tk = self.temp_k(u_gated)
            tv = self.temp_v(u_gated)
            t_attn = torch.softmax(
                torch.matmul(tq.float(), tk.float().transpose(-2, -1)) / math.sqrt(float(self.dim)),
                dim=-1,
            )
            h_16 = torch.matmul(t_attn.to(dtype=tv.dtype), tv)  # (B, 16, 256)
            h_16 = self.temp_out(F.gelu(h_16))                  # (B, 16, 256), zero at init!
            local_up_delta = h_16.transpose(1, 2).contiguous()  # (B, 256, 16)

        return {
            "global_delta": global_delta.to(dtype=dtype),
            "local_down_delta": None,
            "local_up_delta": local_up_delta.to(dtype=dtype) if local_up_delta is not None else None,
            "mem_attn_weight": mem_w.float(),
            "gate_val": g_scalar.float(),
            "rank_attn_dist": rank_attn.float(),
            "eff_num_exp": eff_num_exp.float(),
            "e_mem": u_gated,
        }


class ActionPriorModule(nn.Module):
    """Scheme B: Independent OOF Action Prior Conditioning Module.

    Uses strictly S5-only 5-fold Out-Of-Fold Action Proxy predictions `a10_hat (16, 10)`
    (normalized to the exact Diffusion Decoder action space) + predicted interaction
    semantics `(gp_prob, ct_prob, geo_hat, log_std)` for each retrieved V100 clip.

    Injects the retrieved Action Prior as an INDEPENDENT condition into the Diffusion
    Decoder (both global FiLM conditioning and horizon-aligned 16-step temporal features)
    — NEVER directly replacing the final action and preserving intact Demo & visual cond!
    """

    def __init__(
        self,
        *,
        dim: int = 512,
        seq_dim: int = 128,
        inter_dim: int = 21,
        num_heads: int = 8,
        max_top_r: int = 8,
        use_compat_prior: bool = True,
        use_v0_key: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim = int(dim)
        self.seq_dim = int(seq_dim)
        self.inter_dim = int(inter_dim)
        self.use_compat_prior = bool(use_compat_prior)
        self.use_v0_key = bool(use_v0_key)

        # Query encoder: current Query observation h_q + intact Demo latent z_hat_demo
        self.hq_norm = nn.LayerNorm(EMBED_DIM)
        self.hq_proj = nn.Linear(EMBED_DIM, self.dim)
        self.zd_norm = nn.LayerNorm(EMBED_DIM)
        self.zd_proj = nn.Linear(EMBED_DIM, self.dim)
        self.q_pos_emb = nn.Parameter(torch.randn(1, NUM_BEHAVIOR_TOKENS, self.dim) * 0.02)
        self.q_in_norm = nn.LayerNorm(self.dim)

        # Action Prior Key encoder (clip 16x10 normalized action + inter + v0_exp + rank)
        self.act_key_norm = nn.LayerNorm(ACTION_HORIZON * ACTION_DIM_10D + self.inter_dim)
        self.act_key_proj = nn.Linear(ACTION_HORIZON * ACTION_DIM_10D + self.inter_dim, self.dim)
        if self.use_v0_key:
            self.v0_key_norm = nn.LayerNorm(2 * EMBED_DIM)
            self.v0_key_proj = nn.Linear(2 * EMBED_DIM, self.dim)
        self.rank_emb = nn.Parameter(torch.zeros(1, 1, int(max_top_r), self.dim))
        self.k_exp_norm = nn.LayerNorm(self.dim)

        # Strictly bias-free Value encoders from predicted OOF Action Prior!
        self.act_val_proj = nn.Linear(ACTION_HORIZON * ACTION_DIM_10D + self.inter_dim, self.dim, bias=False)
        # Per-timestep bias-free temporal encoder: (10 + inter_dim) -> seq_dim
        self.step_val_proj = nn.Linear(ACTION_DIM_10D + self.inter_dim, self.seq_dim, bias=False)

        if self.use_compat_prior:
            self.prior_beta = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        else:
            self.register_buffer("prior_beta", torch.tensor(0.0, dtype=torch.float32))
        self.slot_gamma = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        self.cross_layer1 = _ZeroShortcutExpCrossAttnLayer(
            dim=self.dim, num_heads=num_heads, ffn_dim=2 * self.dim, dropout=dropout, is_first_layer=True
        )
        self.cross_layer2 = _ZeroShortcutExpCrossAttnLayer(
            dim=self.dim, num_heads=num_heads, ffn_dim=2 * self.dim, dropout=dropout, is_first_layer=False
        )

        # State-dependent LOW-DIM scalar gate (4 token scalars + 1 temporal scalar)
        self.gate_mlp = nn.Sequential(
            nn.LayerNorm(EMBED_DIM * 2 + self.dim),
            nn.Linear(EMBED_DIM * 2 + self.dim, 256),
            nn.GELU(),
            nn.Linear(256, NUM_BEHAVIOR_TOKENS + 1),
        )
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.zeros_(self.gate_mlp[-1].bias)

        # Bias-free, zero-init Global Condition Adapter -> (B, 3072)
        self.out_norm = _RMSNormNoBias(self.dim)
        self.out_global_hid = nn.Linear(NUM_BEHAVIOR_TOKENS * self.dim, 1024, bias=False)
        self.out_global_proj = nn.Linear(1024, NUM_BEHAVIOR_TOKENS * EMBED_DIM, bias=False)
        nn.init.normal_(self.out_global_hid.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_global_proj.weight)

        # Bias-free, zero-init Horizon-Aligned 16-step Temporal Conditioning into UNet down[0] & up[-1]!
        self.seq_norm = _RMSNormNoBias(self.seq_dim)
        self.seq_conv = nn.Conv1d(self.seq_dim, 256, kernel_size=3, padding=1, bias=False)
        self.down_proj = nn.Conv1d(256, 256, kernel_size=1, bias=False)
        self.up_proj = nn.Conv1d(256, 256, kernel_size=1, bias=False)
        nn.init.normal_(self.seq_conv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.down_proj.weight)
        nn.init.zeros_(self.up_proj.weight)

        for m in (self.hq_proj, self.zd_proj, self.act_key_proj, self.act_val_proj, self.step_val_proj):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        if self.use_v0_key:
            nn.init.normal_(self.v0_key_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.v0_key_proj.bias)

    def forward(
        self,
        *,
        h_q: torch.Tensor,                       # (B, 4, 768)
        z_hat_demo: torch.Tensor,                # (B, 4, 768)
        w_demo: torch.Tensor,                    # (B, M)
        a10_exp_norm: Optional[torch.Tensor],    # (B, M, R, 16, 10)
        inter_exp: Optional[torch.Tensor],       # (B, M, R, 21)
        v0_exp: Optional[torch.Tensor],          # (B, M, R, 2, 768)
        exp_scores: Optional[torch.Tensor],      # (B, M, R)
        mem_pad_mask: Optional[torch.Tensor],    # (B, M)
        no_memory: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B = h_q.shape[0]
        device = h_q.device
        dtype = h_q.dtype

        if no_memory or a10_exp_norm is None:
            return {
                "global_delta": torch.zeros((B, NUM_BEHAVIOR_TOKENS * EMBED_DIM), device=device, dtype=dtype),
                "local_down_delta": None,
                "local_up_delta": None,
                "mem_attn_weight": torch.zeros((B,), device=device, dtype=torch.float32),
                "gate_val": torch.zeros((B,), device=device, dtype=torch.float32),
                "rank_attn_dist": None,
                "eff_num_exp": torch.zeros((B,), device=device, dtype=torch.float32),
                "e_mem": torch.zeros((B, NUM_BEHAVIOR_TOKENS, self.dim), device=device, dtype=dtype),
                "attended_a10_norm": None,
            }

        _, M, R, T_h, D_a = a10_exp_norm.shape
        if inter_exp is None:
            inter_f = torch.zeros((B, M, R, self.inter_dim), device=device, dtype=a10_exp_norm.dtype)
        else:
            inter_f = inter_exp.to(dtype=a10_exp_norm.dtype)

        act_flat = torch.cat([a10_exp_norm.reshape(B, M, R, T_h * D_a), inter_f], dim=-1)  # (B, M, R, 181)

        q_cond = self.q_in_norm(
            self.hq_proj(self.hq_norm(h_q)) + self.zd_proj(self.zd_norm(z_hat_demo)) + self.q_pos_emb
        )

        k_raw = self.act_key_proj(self.act_key_norm(act_flat)) + self.rank_emb[:, :, :R, :]
        if self.use_v0_key and v0_exp is not None:
            k_raw = k_raw + self.v0_key_proj(self.v0_key_norm(v0_exp.reshape(B, M, R, -1)))
        k_exp = self.k_exp_norm(k_raw).reshape(B, M * R, self.dim)
        v_exp = self.act_val_proj(act_flat).reshape(B, M * R, self.dim)

        if mem_pad_mask is not None:
            exp_pad_mask = mem_pad_mask.to(device=device, dtype=torch.bool)[:, :, None].expand(B, M, R).reshape(B, M * R)
        else:
            exp_pad_mask = None

        slot_prior = _compute_compat_and_slot_prior(
            exp_scores=exp_scores,
            w_demo=w_demo,
            mem_pad_mask=mem_pad_mask,
            prior_beta=self.prior_beta,
            slot_gamma=self.slot_gamma,
            use_compat_prior=self.use_compat_prior,
            B=B,
            M=M,
            R=R,
            device=device,
        )
        logit_bias = slot_prior.reshape(B, M * R)

        u1, _, _ = self.cross_layer1(None, q_cond, k_exp, v_exp, exp_pad_mask=exp_pad_mask, logit_bias=logit_bias)
        u2, mem_w, clip_attn_flat = self.cross_layer2(
            u1, q_cond, k_exp, v_exp, exp_pad_mask=exp_pad_mask, logit_bias=logit_bias
        )

        # Multi-experience stats
        clip_attn = clip_attn_flat.reshape(B, M, R)
        clip_mass = clip_attn.sum(dim=(1, 2)).clamp_min(1e-6)
        clip_p = (clip_attn / clip_mass[:, None, None]).reshape(B, M * R)
        ent = -(clip_p.clamp_min(1e-8) * clip_p.clamp_min(1e-8).log()).sum(dim=-1)
        eff_num_exp = torch.exp(ent)
        rank_attn = clip_attn.sum(dim=1) / clip_mass[:, None]

        # Attention-weighted 16-step OOF action trajectory (weighted by clip_attn_flat, which includes 1-null!)
        # Note: if all clips are masked, clip_attn_flat == 0 -> attended_a10_norm == 0 identically!
        a10_mr = a10_exp_norm.reshape(B, M * R, T_h, D_a)
        inter_mr = inter_f.reshape(B, M * R, self.inter_dim)
        w_mr = clip_attn_flat.to(dtype=a10_mr.dtype)  # (B, M*R), sums to mem_w <= 1
        attended_a10 = torch.einsum("bn,bntd->btd", w_mr, a10_mr)      # (B, 16, 10)
        attended_inter = torch.einsum("bn,bnd->bd", w_mr, inter_mr)   # (B, 21)

        step_in = torch.cat([attended_a10, attended_inter.unsqueeze(1).expand(B, T_h, -1)], dim=-1)  # (B, 16, 31)
        step_feat = self.seq_norm(self.step_val_proj(step_in))        # (B, 16, seq_dim)

        # State-dependent low-dim gates
        gate_in = torch.cat([h_q.mean(dim=1), z_hat_demo.mean(dim=1), u2.mean(dim=1)], dim=-1)
        gates = torch.sigmoid(self.gate_mlp(gate_in))  # (B, 5)
        g_tok = gates[:, :NUM_BEHAVIOR_TOKENS]         # (B, 4)
        g_temp = gates[:, NUM_BEHAVIOR_TOKENS]         # (B,)
        g_scalar = gates.mean(dim=-1)

        u_gated = self.out_norm(u2) * (g_tok * mem_w[:, None]).unsqueeze(-1).to(dtype=u2.dtype)
        global_delta = self.out_global_proj(F.gelu(self.out_global_hid(u_gated.reshape(B, -1))))

        # Horizon-aligned 16-step temporal conditioning into UNet
        seq_h = F.gelu(self.seq_conv(step_feat.transpose(1, 2)))  # (B, 256, 16)
        seq_h = seq_h * (g_temp * mem_w)[:, None, None].to(dtype=seq_h.dtype)
        local_down_delta = self.down_proj(seq_h)                  # (B, 256, 16), zero at init!
        local_up_delta = self.up_proj(seq_h)                      # (B, 256, 16), zero at init!

        return {
            "global_delta": global_delta.to(dtype=dtype),
            "local_down_delta": local_down_delta.to(dtype=dtype),
            "local_up_delta": local_up_delta.to(dtype=dtype),
            "mem_attn_weight": mem_w.float(),
            "gate_val": g_scalar.float(),
            "rank_attn_dist": rank_attn.float(),
            "eff_num_exp": eff_num_exp.float(),
            "e_mem": u_gated,
            "attended_a10_norm": attended_a10.detach().float(),
        }


class ExperienceConditionedPolicy(nn.Module):
    """E28 Experience-Conditioned Robot Policy wrapping a strictly intact E21 (`X_Res_Vis`) base.

    Preserves 100% of the Original Demo pathway (`reader -> spatial_adapter -> visual_skip_cond`)
    and injects retrieved Experience Memory as an independent input directly into the
    Diffusion Action Decoder (`ConditionalUnet1D`).
    """

    def __init__(
        self,
        *,
        base_policy: E21Policy,
        exp_mode: str,  # "indep_tokens" | "action_prior" | "hybrid_ab"
        dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
        max_top_r: int = 8,
        use_compat_prior: bool = True,
        use_v0_key: bool = True,
        use_temporal_up: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        if exp_mode not in ("indep_tokens", "action_prior", "hybrid_ab"):
            raise ValueError(f"Unsupported exp_mode={exp_mode!r}")
        self.base = base_policy
        self.exp_mode = str(exp_mode)

        self.token_module: Optional[IndependentMemoryModule] = None
        self.action_prior_module: Optional[ActionPriorModule] = None

        if self.exp_mode in ("indep_tokens", "hybrid_ab"):
            self.token_module = IndependentMemoryModule(
                dim=dim,
                num_heads=num_heads,
                num_layers=num_layers,
                max_top_r=max_top_r,
                use_compat_prior=use_compat_prior,
                use_v0_key=use_v0_key,
                use_temporal_up=use_temporal_up,
                dropout=dropout,
            )
        if self.exp_mode in ("action_prior", "hybrid_ab"):
            self.action_prior_module = ActionPriorModule(
                dim=dim,
                num_heads=num_heads,
                max_top_r=max_top_r,
                use_compat_prior=use_compat_prior,
                use_v0_key=use_v0_key,
                dropout=dropout,
            )

    def freeze_base_policy(self, unfreeze_decoder_last_layers: int = 0) -> Dict[str, int]:
        """Freeze 100% of original Policy backbone (Stage 1), or optionally unfreeze ONLY
        the last 1-2 layers of `action_decoder` (`final_conv` and `up_modules[-1]`) in Stage 1.5."""
        for p in self.base.parameters():
            p.requires_grad_(False)
        if self.token_module is not None:
            for p in self.token_module.parameters():
                p.requires_grad_(True)
        if self.action_prior_module is not None:
            for p in self.action_prior_module.parameters():
                p.requires_grad_(True)

        k_unfreeze = int(unfreeze_decoder_last_layers)
        if k_unfreeze >= 1:
            for p in self.base.action_decoder.final_conv.parameters():
                p.requires_grad_(True)
        if k_unfreeze >= 2:
            for p in self.base.action_decoder.up_modules[-1].parameters():
                p.requires_grad_(True)
        if k_unfreeze > 2:
            raise ValueError("E28 constraint allows unfreezing at most the last 1-2 decoder layers")

        base_trainable = sum(p.numel() for p in self.base.parameters() if p.requires_grad)
        exp_trainable = sum(
            p.numel()
            for mod in (self.token_module, self.action_prior_module)
            if mod is not None
            for p in mod.parameters()
            if p.requires_grad
        )
        return {
            "base_total": sum(p.numel() for p in self.base.parameters()),
            "base_trainable": base_trainable,
            "exp_trainable": exp_trainable,
            "total_trainable": base_trainable + exp_trainable,
        }

    def frozen_backbone_checksum(self) -> float:
        """Exact L1 checksum over all `requires_grad=False` parameters of `self.base`."""
        s = 0.0
        for p in self.base.parameters():
            if not p.requires_grad:
                s += float(p.detach().float().abs().sum().item())
        return s

    def forward_unet_with_exp_cond(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        *,
        global_cond: torch.Tensor,
        local_down_delta: Optional[torch.Tensor] = None,
        local_up_delta: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact `ConditionalUnet1D.forward` extended with zero-init temporal experience
        residuals at `down_modules[0]` and `up_modules[-1]` (100% bit-identical to
        `self.base.action_decoder` when `local_down_delta=None, local_up_delta=None`)."""
        unet = self.base.action_decoder
        x = einops.rearrange(sample, "b h t -> b t h")

        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=x.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(x.device)
        timesteps = timesteps.expand(x.shape[0])

        global_feature = unet.diffusion_step_encoder(timesteps)
        if global_cond is not None:
            global_feature = torch.cat([global_feature, global_cond], dim=-1)

        h: List[torch.Tensor] = []
        for idx, (resnet, resnet2, downsample) in enumerate(unet.down_modules):
            x = resnet(x, global_feature)
            if idx == 0 and local_down_delta is not None:
                x = x + local_down_delta.to(dtype=x.dtype)
            x = resnet2(x, global_feature)
            h.append(x)
            x = downsample(x)

        for mid_module in unet.mid_modules:
            x = mid_module(x, global_feature)

        n_up = len(unet.up_modules)
        for idx, (resnet, resnet2, upsample) in enumerate(unet.up_modules):
            x = torch.cat((x, h.pop()), dim=1)
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            x = upsample(x)
            if idx == (n_up - 1) and local_up_delta is not None:
                x = x + local_up_delta.to(dtype=x.dtype)

        x = unet.final_conv(x)
        return einops.rearrange(x, "b t h -> b h t")

    def compute_conditioning(
        self,
        *,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
        b_exp: Optional[torch.Tensor] = None,
        v0_exp: Optional[torch.Tensor] = None,
        exp_scores: Optional[torch.Tensor] = None,
        a10_exp: Optional[torch.Tensor] = None,
        inter_exp: Optional[torch.Tensor] = None,
        precomputed_demo: Any = None,
        no_demo: bool = False,
        no_memory: bool = False,
    ) -> Dict[str, Any]:
        """Compute intact Demo conditioning `c_demo` AND independent Experience deltas."""
        # 1. Original Demo pathway (100% intact; never touches b_exp!)
        # If base reader/adapter are frozen, run under no_grad for speed & zero graph overhead
        base_grad = any(p.requires_grad for p in self.base.reader.parameters()) or (
            self.base.spatial_adapter is not None
            and any(p.requires_grad for p in self.base.spatial_adapter.parameters())
        ) or (
            self.base.visual_skip_cond is not None
            and any(p.requires_grad for p in self.base.visual_skip_cond.parameters())
        )
        with torch.set_grad_enabled(base_grad and torch.is_grad_enabled()):
            lat_demo = self.base.predict_latent(
                h_q=h_q,
                h_mem=h_mem,
                b_mem=b_mem,
                mem_pad_mask=mem_pad_mask,
                no_demo=no_demo,
                apply_adapter=True,
                precomputed_demo=precomputed_demo,
            )
            z_hat_demo = lat_demo["z_hat_norm"]
            w_demo = lat_demo["weights"]
            c_demo = self.base._build_decoder_cond(z_hat_demo, h_q)

        # In no_demo mode, give uniform valid w_demo so Memory-Only contribution can be evaluated cleanly!
        if no_demo:
            if mem_pad_mask is not None:
                valid_m = (~mem_pad_mask).float()
                w_demo_for_exp = valid_m / valid_m.sum(dim=-1, keepdim=True).clamp_min(1.0)
            else:
                w_demo_for_exp = torch.full((h_q.shape[0], h_mem.shape[1]), 1.0 / max(h_mem.shape[1], 1), device=h_q.device)
        else:
            w_demo_for_exp = w_demo

        # 2. Independent Experience Memory pathway
        tok_out: Optional[Dict[str, Any]] = None
        act_out: Optional[Dict[str, Any]] = None

        if self.token_module is not None:
            b_exp_norm = None
            if (not no_memory) and (b_exp is not None):
                b_exp_norm = self.base.normalize_z(b_exp).to(dtype=h_q.dtype)
            tok_out = self.token_module(
                h_q=h_q,
                z_hat_demo=z_hat_demo,
                w_demo=w_demo_for_exp,
                b_exp_norm=b_exp_norm,
                v0_exp=v0_exp.to(dtype=h_q.dtype) if v0_exp is not None else None,
                exp_scores=exp_scores,
                mem_pad_mask=mem_pad_mask,
                no_memory=no_memory,
            )

        if self.action_prior_module is not None:
            a10_exp_norm = None
            if (not no_memory) and (a10_exp is not None):
                a10_exp_norm = self.base.action_normalizer.normalize(a10_exp.float()).to(dtype=h_q.dtype)
            act_out = self.action_prior_module(
                h_q=h_q,
                z_hat_demo=z_hat_demo,
                w_demo=w_demo_for_exp,
                a10_exp_norm=a10_exp_norm,
                inter_exp=inter_exp,
                v0_exp=v0_exp.to(dtype=h_q.dtype) if v0_exp is not None else None,
                exp_scores=exp_scores,
                mem_pad_mask=mem_pad_mask,
                no_memory=no_memory,
            )

        # Combine outputs cleanly
        global_delta = torch.zeros_like(c_demo)
        local_down_delta: Optional[torch.Tensor] = None
        local_up_delta: Optional[torch.Tensor] = None

        if tok_out is not None:
            global_delta = global_delta + tok_out["global_delta"]
            if tok_out["local_up_delta"] is not None:
                local_up_delta = tok_out["local_up_delta"]
        if act_out is not None:
            global_delta = global_delta + act_out["global_delta"]
            if act_out["local_down_delta"] is not None:
                local_down_delta = act_out["local_down_delta"]
            if act_out["local_up_delta"] is not None:
                local_up_delta = act_out["local_up_delta"] if local_up_delta is None else (local_up_delta + act_out["local_up_delta"])

        c_total = c_demo + global_delta

        # Summary diagnostics
        if tok_out is not None and act_out is not None:
            mem_w = 0.5 * (tok_out["mem_attn_weight"] + act_out["mem_attn_weight"])
            gate_v = 0.5 * (tok_out["gate_val"] + act_out["gate_val"])
            eff_n = 0.5 * (tok_out["eff_num_exp"] + act_out["eff_num_exp"])
            rank_d = (
                0.5 * (tok_out["rank_attn_dist"] + act_out["rank_attn_dist"])
                if (tok_out["rank_attn_dist"] is not None and act_out["rank_attn_dist"] is not None)
                else None
            )
        elif tok_out is not None:
            mem_w = tok_out["mem_attn_weight"]
            gate_v = tok_out["gate_val"]
            eff_n = tok_out["eff_num_exp"]
            rank_d = tok_out["rank_attn_dist"]
        else:
            assert act_out is not None
            mem_w = act_out["mem_attn_weight"]
            gate_v = act_out["gate_val"]
            eff_n = act_out["eff_num_exp"]
            rank_d = act_out["rank_attn_dist"]

        rel_cond_delta = (
            global_delta.detach().float().norm(dim=-1)
            / c_demo.detach().float().norm(dim=-1).clamp_min(1e-6)
        )

        return {
            "c_demo": c_demo,
            "c_total": c_total,
            "global_delta": global_delta,
            "local_down_delta": local_down_delta,
            "local_up_delta": local_up_delta,
            "z_c_demo": lat_demo["z_c_norm"],
            "z_hat_demo": z_hat_demo,
            "w_demo": w_demo,
            "mem_attn_weight": mem_w,
            "gate_val": gate_v,
            "eff_num_exp": eff_n,
            "rank_attn_dist": rank_d,
            "rel_cond_delta": rel_cond_delta,
        }

    def compute_loss(
        self,
        *,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor],
        actions_10d: torch.Tensor,
        b_exp: Optional[torch.Tensor] = None,
        v0_exp: Optional[torch.Tensor] = None,
        exp_scores: Optional[torch.Tensor] = None,
        a10_exp: Optional[torch.Tensor] = None,
        inter_exp: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        pertub: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        no_demo: bool = False,
        no_memory: bool = False,
    ) -> Dict[str, torch.Tensor]:
        cond = self.compute_conditioning(
            h_q=h_q,
            h_mem=h_mem,
            b_mem=b_mem,
            mem_pad_mask=mem_pad_mask,
            b_exp=b_exp,
            v0_exp=v0_exp,
            exp_scores=exp_scores,
            a10_exp=a10_exp,
            inter_exp=inter_exp,
            no_demo=no_demo,
            no_memory=no_memory,
        )
        B = actions_10d.shape[0]
        device = actions_10d.device
        a_norm = self.base.action_normalizer.normalize(actions_10d.float())
        if noise is None:
            noise = torch.randn_like(a_norm)
        if pertub is None:
            pertub = torch.randn_like(a_norm)
        if timesteps is None:
            timesteps = torch.randint(0, self.base.num_train_timesteps, (B,), device=device, dtype=torch.long)

        noisy = self.base.noise_scheduler.add_noise(a_norm, noise + self.base.input_pertub * pertub, timesteps)
        pred = self.forward_unet_with_exp_cond(
            noisy.to(dtype=cond["c_total"].dtype),
            timesteps,
            global_cond=cond["c_total"],
            local_down_delta=cond["local_down_delta"],
            local_up_delta=cond["local_up_delta"],
        )
        act_loss = F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=(1, 2)).mean()
        return {
            "loss": act_loss,
            "action_loss": act_loss,
            "mem_attn_weight": cond["mem_attn_weight"].mean(),
            "gate_val": cond["gate_val"].mean(),
            "rel_cond_delta": cond["rel_cond_delta"].mean(),
            "eff_num_exp": cond["eff_num_exp"].mean(),
        }

    @torch.inference_mode()
    def predict_action(
        self,
        *,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
        b_exp: Optional[torch.Tensor] = None,
        v0_exp: Optional[torch.Tensor] = None,
        exp_scores: Optional[torch.Tensor] = None,
        a10_exp: Optional[torch.Tensor] = None,
        inter_exp: Optional[torch.Tensor] = None,
        precomputed_demo: Any = None,
        init_noise: Optional[torch.Tensor] = None,
        no_demo: bool = False,
        no_memory: bool = False,
    ) -> Dict[str, Any]:
        cond = self.compute_conditioning(
            h_q=h_q,
            h_mem=h_mem,
            b_mem=b_mem,
            mem_pad_mask=mem_pad_mask,
            b_exp=b_exp,
            v0_exp=v0_exp,
            exp_scores=exp_scores,
            a10_exp=a10_exp,
            inter_exp=inter_exp,
            precomputed_demo=precomputed_demo,
            no_demo=no_demo,
            no_memory=no_memory,
        )
        B = h_q.shape[0]
        device = h_q.device
        x = (
            init_noise.to(device=device, dtype=torch.float32).clone()
            if init_noise is not None
            else torch.randn((B, ACTION_HORIZON, ACTION_DIM_10D), device=device, dtype=torch.float32)
        )
        self.base.noise_scheduler.set_timesteps(self.base.num_inference_steps, device=device)
        for t in self.base.noise_scheduler.timesteps:
            eps = self.forward_unet_with_exp_cond(
                x.to(dtype=cond["c_total"].dtype),
                t,
                global_cond=cond["c_total"],
                local_down_delta=cond["local_down_delta"],
                local_up_delta=cond["local_up_delta"],
            ).float()
            x = self.base.noise_scheduler.step(eps, t, x).prev_sample

        actions_10d = self.base.action_normalizer.unnormalize(x)
        return {
            "actions_10d": actions_10d,
            "weights": cond["w_demo"],
            "mem_attn_weight": cond["mem_attn_weight"],
            "gate_val": cond["gate_val"],
            "eff_num_exp": cond["eff_num_exp"],
            "rank_attn_dist": cond["rank_attn_dist"],
            "rel_cond_delta": cond["rel_cond_delta"],
            "c_demo": cond["c_demo"],
            "c_total": cond["c_total"],
            "global_delta": cond["global_delta"],
        }
