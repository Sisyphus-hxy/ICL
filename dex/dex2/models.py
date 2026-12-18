"""Demo-Conditioned Dexterous Action-Chunk Policy (Cross-Attention Reader + Flow Matching Decoder).

Architecture:
  1. `QueryObservationEncoder`:
       - Encodes current 3-view DINOv3 tokens `o_t` (`3 views x [CLS, 16 spatial patches]` = 51 tokens)
         with learnable view & spatial embeddings + 2-layer Cross-View Self-Attention.
       - Encodes current SO(3)-continuous 58D proprioception `p_t` into `prop_token`.
  2. `DualRankDemoReader`:
       - Separately projects Demo's frozen temporal Dual-Rank latents `(z_op, z_res)`
         from `M` 16-frame windows `(B, M, 4, 512)` with temporal progress & rank-type embeddings.
       - Uses Query context `(prop_token, obs_pooled)` to cross-attend into the full Demo timeline,
         extracting `demo_ctx` `(B, K_read, d_model)` (disabled cleanly in `no_demo` mode).
  3. `FlowActionChunkDecoder`:
       - Conditional Flow Matching DiT/Transformer over `H=15` action-chunk tokens in 58D
         SO(3)-continuous relative space, conditioned via:
           (a) AdaLN-Zero timestep + global `(prop + demo_ctx_pool)` modulation, and
           (b) Cross-Attention over `[obs_tokens, demo_ctx, demo_memory]` (or `[obs_tokens]` in `no_demo`).
       - Generates sharp, multimodal 30 Hz action chunks decoded back to physical 52D EEF52 commands.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ACTION_HORIZON, CONT_DIM, DINO_DIM, ENC_OP_DIM, ENC_RES_DIM, NUM_VIEWS
from .transforms import decode_delta_action58_to_52, encode_delta_action58, state52_to_cont58


class SinusoidalTimestepEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class PreNormSelfAttn(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_mult, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        xn = self.norm1(x)
        out, _ = self.attn(xn, xn, xn, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop(out)
        x = x + self.ffn(self.norm2(x))
        return x


class PreNormCrossAttn(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_mult, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        out, _ = self.attn(qn, kvn, kvn, key_padding_mask=key_padding_mask, need_weights=False)
        x = q + self.drop(out)
        x = x + self.ffn(self.norm2(x))
        return x


class DiTBlock(nn.Module):
    """Flow-Matching Transformer block with AdaLN-Zero global conditioning + Cross-Attention."""

    def __init__(self, dim: int, num_heads: int, ffn_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.sattn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.xattn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_mult, dim),
        )
        self.drop = nn.Dropout(dropout)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond_vec: torch.Tensor,
        mem: torch.Tensor,
        mem_pad: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada(cond_vec).chunk(6, dim=-1)
        h1 = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        sa_out, _ = self.sattn(h1, h1, h1, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * self.drop(sa_out)

        xa_out, _ = self.xattn(
            self.norm_q(x), self.norm_kv(mem), self.norm_kv(mem),
            key_padding_mask=mem_pad, need_weights=False,
        )
        x = x + self.drop(xa_out)

        h2 = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.drop(self.ffn(h2))
        return x


class DemoConditionedPolicy(nn.Module):
    """Cross-Attention Demo Reader + Conditional Flow-Matching Action-Chunk Policy."""

    def __init__(
        self,
        *,
        norm_stats: Dict[str, object],
        d_model: int = 384,
        num_heads: int = 8,
        action_horizon: int = ACTION_HORIZON,
        num_read_queries: int = 8,
        num_decoder_layers: int = 4,
        dropout: float = 0.1,
        use_demo: bool = True,
        obs_dropout: float = 0.15,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.action_horizon = int(action_horizon)
        self.num_read_queries = int(num_read_queries)
        self.use_demo = bool(use_demo)
        self.obs_dropout = float(obs_dropout)

        # Register train-only normalization statistics as buffers
        self.register_buffer("st_mean", torch.tensor(norm_stats["state58_mean"], dtype=torch.float32))
        self.register_buffer("st_std", torch.tensor(norm_stats["state58_std"], dtype=torch.float32))
        self.register_buffer("da_mean", torch.tensor(norm_stats["delta_action58_mean"], dtype=torch.float32))
        self.register_buffer("da_std", torch.tensor(norm_stats["delta_action58_std"], dtype=torch.float32))

        # 1. Current 3-view visual observation o_t encoder (NO future frames)
        self.obs_proj = nn.Sequential(nn.LayerNorm(DINO_DIM), nn.Linear(DINO_DIM, d_model))
        self.obs_view_emb = nn.Parameter(torch.zeros(1, NUM_VIEWS, 1, d_model))
        self.obs_slot_emb = nn.Parameter(torch.zeros(1, 1, 17, d_model))
        self.obs_fusion = nn.ModuleList(
            [PreNormSelfAttn(d_model, num_heads, ffn_mult=4, dropout=dropout) for _ in range(2)]
        )

        # 2. Current proprioceptive state p_t encoder
        self.prop_enc = nn.Sequential(
            nn.Linear(CONT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # 3. Dual-Rank Demo Reader (reads temporal z_op + z_res separately)
        if self.use_demo:
            self.demo_op_proj = nn.Sequential(nn.LayerNorm(ENC_OP_DIM), nn.Linear(ENC_OP_DIM, d_model))
            self.demo_res_proj = nn.Sequential(nn.LayerNorm(ENC_RES_DIM), nn.Linear(ENC_RES_DIM, d_model))
            self.demo_rank_emb = nn.Parameter(torch.zeros(1, 1, 2, d_model))  # 0=z_op, 1=z_res
            self.demo_beh_emb = nn.Parameter(torch.zeros(1, 1, 4, d_model))   # 4 behavior queries
            self.demo_time_mlp = nn.Sequential(
                nn.Linear(1, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, d_model),
            )
            self.read_queries = nn.Parameter(torch.zeros(1, num_read_queries, d_model))
            self.reader_xattn_obs = PreNormCrossAttn(d_model, num_heads, ffn_mult=4, dropout=dropout)
            self.reader_xattn_demo = nn.ModuleList(
                [PreNormCrossAttn(d_model, num_heads, ffn_mult=4, dropout=dropout) for _ in range(2)]
            )
            self.reader_sattn = PreNormSelfAttn(d_model, num_heads, ffn_mult=4, dropout=dropout)
            self.demo_global_proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))
            nn.init.normal_(self.demo_rank_emb, std=0.02)
            nn.init.normal_(self.demo_beh_emb, std=0.02)
            nn.init.normal_(self.read_queries, std=0.02)
        else:
            self.demo_op_proj = None
            self.demo_res_proj = None

        # 4. Flow-Matching Action Chunk Decoder
        self.tau_emb = nn.Sequential(
            SinusoidalTimestepEmb(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.act_in_proj = nn.Linear(CONT_DIM, d_model)
        self.act_pos_emb = nn.Parameter(torch.zeros(1, action_horizon, d_model))
        self.cond_fuse = nn.Sequential(
            nn.Linear(2 * d_model if self.use_demo else d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.decoder_blocks = nn.ModuleList(
            [DiTBlock(d_model, num_heads, ffn_mult=4, dropout=dropout) for _ in range(num_decoder_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, CONT_DIM)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        nn.init.normal_(self.obs_view_emb, std=0.02)
        nn.init.normal_(self.obs_slot_emb, std=0.02)
        nn.init.normal_(self.act_pos_emb, std=0.02)

    def encode_query_context(
        self,
        obs_cls: torch.Tensor,
        obs_spatial: torch.Tensor,
        state52: torch.Tensor,
        demo_z: Optional[torch.Tensor] = None,
        demo_pad: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Encode `(o_t, p_t, z_D)` into global conditioning + cross-attention memory."""
        B = obs_cls.shape[0]
        # 1. Visual obs tokens: (B, 3, 17, 768) -> (B, 51, d_model)
        vis = torch.cat([obs_cls.unsqueeze(2), obs_spatial], dim=2)  # (B, 3, 17, 768)
        obs_tok = self.obs_proj(vis) + self.obs_view_emb + self.obs_slot_emb
        obs_tok = obs_tok.reshape(B, NUM_VIEWS * 17, self.d_model)

        # Mild token-level visual dropout during training encourages Demo reliance over scene memorization
        if self.training and self.obs_dropout > 0.0 and self.use_demo:
            keep = (torch.rand((B, obs_tok.shape[1], 1), device=obs_tok.device) >= self.obs_dropout).to(obs_tok.dtype)
            obs_tok = obs_tok * keep / max(1.0 - self.obs_dropout, 1e-3)

        for blk in self.obs_fusion:
            obs_tok = blk(obs_tok)

        # 2. Proprioception token
        st58 = state52_to_cont58(state52)
        st58_n = (st58 - self.st_mean) / self.st_std
        prop_tok = self.prop_enc(st58_n).unsqueeze(1)  # (B, 1, d_model)

        if not self.use_demo:
            mem = torch.cat([prop_tok, obs_tok], dim=1)
            g_cond = self.cond_fuse(prop_tok.squeeze(1))
            return g_cond, mem, None

        assert demo_z is not None and demo_pad is not None
        # 3. Dual-Rank Demo tokens: (B, M, 4, 512) -> separate z_op and z_res tokens!
        _, M, K_beh, _ = demo_z.shape
        z_op = demo_z[:, :, :, :ENC_OP_DIM]
        z_res = demo_z[:, :, :, ENC_OP_DIM:]

        # Normalized relative timeline position [0..1] over valid demo windows
        valid_cnt = (~demo_pad).sum(dim=1).clamp_min(1).float()  # (B,)
        m_idx = torch.arange(M, device=demo_z.device, dtype=torch.float32).unsqueeze(0)  # (1, M)
        rel_t = (m_idx / (valid_cnt.unsqueeze(1) - 1.0).clamp_min(1.0)).clamp(0.0, 1.0)
        t_emb = self.demo_time_mlp(rel_t.unsqueeze(-1)).unsqueeze(2)  # (B, M, 1, d_model)

        tok_op = (
            self.demo_op_proj(z_op)
            + t_emb
            + self.demo_beh_emb
            + self.demo_rank_emb[:, :, 0:1, :]
        )  # (B, M, 4, d)
        tok_res = (
            self.demo_res_proj(z_res)
            + t_emb
            + self.demo_beh_emb
            + self.demo_rank_emb[:, :, 1:2, :]
        )  # (B, M, 4, d)

        demo_mem = torch.cat([tok_op, tok_res], dim=2).reshape(B, M * 2 * K_beh, self.d_model)
        demo_mem_pad = demo_pad[:, :, None].expand(B, M, 2 * K_beh).reshape(B, M * 2 * K_beh)

        # Safe fallback if all demo windows are masked (e.g. `none` mode during Demo-Swap test)
        all_masked = demo_pad.all(dim=1)
        if all_masked.any():
            demo_mem_pad = demo_mem_pad.clone()
            demo_mem_pad[all_masked, 0] = False
            demo_mem = demo_mem.clone()
            demo_mem[all_masked] = 0.0

        # Cross-Attention Reader: Query `(prop_tok, obs_tok)` reads Demo `(z_op, z_res)`
        q_init = torch.cat([prop_tok, obs_tok], dim=1)
        rq = self.read_queries.expand(B, -1, -1)
        rq = self.reader_xattn_obs(rq, q_init)
        for xa in self.reader_xattn_demo:
            rq = xa(rq, demo_mem, key_padding_mask=demo_mem_pad)
        rq = self.reader_sattn(rq)
        if all_masked.any():
            rq = rq.masked_fill(all_masked[:, None, None], 0.0)

        demo_global = self.demo_global_proj(rq.mean(dim=1))
        g_cond = self.cond_fuse(torch.cat([prop_tok.squeeze(1), demo_global], dim=-1))

        # Decoder cross-attends to [prop_tok, obs_tok, demo_read_tokens, demo_mem]
        mem = torch.cat([prop_tok, obs_tok, rq, demo_mem], dim=1)
        prefix_pad = torch.zeros((B, 1 + obs_tok.shape[1] + rq.shape[1]), device=mem.device, dtype=torch.bool)
        mem_pad = torch.cat([prefix_pad, demo_mem_pad], dim=1)
        return g_cond, mem, mem_pad

    def forward_velocity(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        g_cond: torch.Tensor,
        mem: torch.Tensor,
        mem_pad: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Predict flow-matching velocity field v(x_tau, tau | o_t, p_t, z_D)."""
        cond_vec = g_cond + self.tau_emb(tau)
        h = self.act_in_proj(x_tau) + self.act_pos_emb
        for blk in self.decoder_blocks:
            h = blk(h, cond_vec, mem, mem_pad)
        return self.out_proj(self.out_norm(h))

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Conditional Flow Matching loss over normalized 58D SO(3)-continuous action chunks."""
        g_cond, mem, mem_pad = self.encode_query_context(
            batch["obs_cls"],
            batch["obs_spatial"],
            batch["state52"],
            batch.get("demo_z"),
            batch.get("demo_pad"),
        )
        da58 = encode_delta_action58(batch["state52"], batch["actions52"])
        x1 = (da58 - self.da_mean) / self.da_std
        B = x1.shape[0]
        x0 = torch.randn_like(x1)
        # Logit-normal / uniform timestep sampling (uniform in [0,1] + small boundary coverage)
        tau = torch.rand((B,), device=x1.device, dtype=torch.float32)
        t_view = tau[:, None, None]
        x_tau = (1.0 - t_view) * x0 + t_view * x1
        v_tgt = x1 - x0

        v_pred = self.forward_velocity(x_tau, tau, g_cond, mem, mem_pad)
        loss = F.mse_loss(v_pred, v_tgt)
        with torch.no_grad():
            pred_x1 = x_tau + (1.0 - t_view) * v_pred
            pred_da58 = pred_x1 * self.da_std + self.da_mean
            raw_mae = (pred_da58 - da58).abs().mean()
        return loss, {"fm_loss": loss.detach(), "raw_mae": raw_mae.detach()}

    @torch.inference_mode()
    def sample_actions(
        self,
        obs_cls: torch.Tensor,
        obs_spatial: torch.Tensor,
        state52: torch.Tensor,
        demo_z: Optional[torch.Tensor] = None,
        demo_pad: Optional[torch.Tensor] = None,
        *,
        num_steps: int = 10,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Sample physical `(B, H, 52)` EEF52 action chunks via Midpoint/Euler Flow ODE."""
        B = state52.shape[0]
        g_cond, mem, mem_pad = self.encode_query_context(
            obs_cls, obs_spatial, state52, demo_z, demo_pad
        )
        x = torch.randn(
            (B, self.action_horizon, CONT_DIM),
            device=state52.device,
            dtype=torch.float32,
            generator=generator,
        )
        dt = 1.0 / float(num_steps)
        for k in range(num_steps):
            t_cur = torch.full((B,), float(k) * dt, device=state52.device, dtype=torch.float32)
            v1 = self.forward_velocity(x, t_cur, g_cond, mem, mem_pad)
            if num_steps >= 4:
                t_mid = torch.full((B,), (float(k) + 0.5) * dt, device=state52.device, dtype=torch.float32)
                x_mid = x + 0.5 * dt * v1
                v_mid = self.forward_velocity(x_mid, t_mid, g_cond, mem, mem_pad)
                x = x + dt * v_mid
            else:
                x = x + dt * v1

        da58 = x * self.da_std + self.da_mean
        return decode_delta_action58_to_52(state52, da58)
