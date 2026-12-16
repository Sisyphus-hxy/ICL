#!/usr/bin/env python3
"""Structural Time-Reversal Parity Encoder, Auxiliary Dynamics/Reuse Heads, and FP32 Losses for D1.

Architecture (`ParityAnchorPromptPooler4x4`):
  - Input : 4-frame stride-4 chunk `V = (I_0, I_1, I_2, I_3)` of shape `(N, 4, 2, 16, 768)`
            and time-reversed chunk `V_rev = (I_3, I_2, I_1, I_0)` paired with identical frame
            positional embeddings `[0, 1, 2, 3]` so static 4x4 cells satisfy `Tok(V) == Tok(V_rev)`.
  - Backbone `F_theta`: `AttentionPoolLatent(in_features=768, num_heads=8, mlp_ratio=4.0,
            latent_len=4, pool_type="", drop=0.0)` + terminal linear `Linear(768, 384)`.
  - Forced `dropout = 0.0` during pretraining (exact algebraic parity even in `.train()`).
  - Exact even/odd decomposition:
      `z_ctx = 0.5 * (F_theta(V) + F_theta(V_rev))`  -> `(N, 4, 384)` (scene state)
      `z_op  = 0.5 * (F_theta(V) - F_theta(V_rev))`  -> `(N, 4, 384)` (dynamic operator; 0 on static grids)
      `p_m   = concat([z_ctx, z_op], dim=-1)`        -> `(N, 4, 768)` (strictly compatible export)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers.attention_pool import AttentionPoolLatent

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d1_4x4_parity import (
    CHUNK_FRAMES_S4,
    DEMO_LATENT_SLOTS,
    DINO_DIM,
    DYN_HIDDEN_DIM,
    LAMBDA_COV,
    LAMBDA_NEG_MARGIN,
    LAMBDA_VAR,
    NEG_MARGIN,
    NEG_MAX_COS_Q,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    PARITY_HALF_DIM,
    POOLER_HEADS,
    PROJ_HIDDEN_DIM,
    PROJ_OUT_DIM,
    QUEUE_SIZE,
    RETR_TEMP,
    TOP_K_BORROW,
    Z_FLAT_DIM,
)


class ParityAnchorPromptPooler4x4(nn.Module):
    """Exact time-reversal parity decomposition on `AnchorPromptPooler4x4` outputting `(4, 768)`."""

    def __init__(
        self,
        embed_dim: int = DINO_DIM,
        half_dim: int = PARITY_HALF_DIM,
        num_heads: int = POOLER_HEADS,
        mlp_ratio: float = 4.0,
        latent_len: int = DEMO_LATENT_SLOTS,
    ):
        super().__init__()
        assert half_dim * 2 == embed_dim, f"Expected 2*half_dim == embed_dim, got {half_dim}, {embed_dim}"
        self.embed_dim = int(embed_dim)
        self.half_dim = int(half_dim)
        self.latent_len = int(latent_len)

        # Demo-only factorized positional embeddings (completely decoupled from query branch)
        # Scale matched to DINOv2 4x4 patch magnitude (~1.5 std) so temporal ordering yields crisp
        # non-vanishing odd parity signal `F(V) - F(V_rev)` from step 0 while keeping Tok(V)==Tok(V_rev)
        # bit-for-bit identical on static cells.
        self.demo_frame_pos_emb = nn.Parameter(torch.empty(1, CHUNK_FRAMES_S4, 1, 1, self.embed_dim))
        self.demo_cam_pos_emb = nn.Parameter(torch.empty(1, 1, NUM_CAMERAS, 1, self.embed_dim))
        self.demo_spatial_pos_emb = nn.Parameter(torch.empty(1, 1, 1, NUM_PATCHES_4X4, self.embed_dim))
        nn.init.normal_(self.demo_frame_pos_emb, mean=0.0, std=0.5)
        nn.init.normal_(self.demo_cam_pos_emb, mean=0.0, std=0.2)
        nn.init.normal_(self.demo_spatial_pos_emb, mean=0.0, std=0.2)

        # Shared AnchorPromptPooler4x4 backbone (strictly drop=0.0 everywhere)
        self.prompt_attention_pool = AttentionPoolLatent(
            in_features=self.embed_dim,
            num_heads=int(num_heads),
            mlp_ratio=float(mlp_ratio),
            latent_len=self.latent_len,
            pool_type="",
            drop=0.0,
        )
        # Unit-scale latent query init avoids uniform-softmax symmetry saddle on odd component `F(V)-F(V_rev)`
        nn.init.normal_(self.prompt_attention_pool.latent, mean=0.0, std=1.0)
        # Terminal linear layer mapping (4, 768) -> (4, 384)
        self.out_proj = nn.Linear(self.embed_dim, self.half_dim)
        nn.init.orthogonal_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Enforce strict dropout = 0.0
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                assert m.p == 0.0, f"Dropout must be 0.0 in ParityAnchorPromptPooler4x4, got {m.p}"

    def tokenize(self, chunks: torch.Tensor) -> torch.Tensor:
        """Add `[0, 1, 2, 3]` frame + camera + 4x4 spatial positional embeddings -> `(N, 128, 768)`."""
        N, Tf, C, P, D = chunks.shape
        assert Tf == CHUNK_FRAMES_S4 and C == NUM_CAMERAS and P == NUM_PATCHES_4X4 and D == self.embed_dim
        x = (
            chunks
            + self.demo_frame_pos_emb
            + self.demo_cam_pos_emb
            + self.demo_spatial_pos_emb
        )
        return x.reshape(N, Tf * C * P, D)

    def _forward_f_theta(self, chunks: torch.Tensor) -> torch.Tensor:
        tok = self.tokenize(chunks)  # (N, 128, 768)
        h = self.prompt_attention_pool(tok)  # (N, 4, 768)
        return self.out_proj(h)  # (N, 4, 384)

    def forward(
        self, chunks: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            chunks: `(N, 4, 2, 16, 768)` 4-frame chunks (stride-4).
        Returns:
            z_ctx: `(N, 4, 384)` even (scene state) component.
            z_op : `(N, 4, 384)` odd (dynamic operator) component; exact 0 on static grids.
            p_m  : `(N, 4, 768)` channel-concatenated export feature `concat([z_ctx, z_op], dim=-1)`.
        """
        chunks_rev = torch.flip(chunks, dims=[1])
        # Separate identical-batch calls guarantee bit-exact F(V) swapping under V <-> V_rev
        # Subtract in FP32 to prevent BF16 catastrophic cancellation on `f_fwd - f_rev`.
        f_fwd = self._forward_f_theta(chunks).float()
        f_rev = self._forward_f_theta(chunks_rev).float()
        z_ctx = 0.5 * (f_fwd + f_rev)
        z_op = 0.5 * (f_fwd - f_rev)
        p_m = torch.cat([z_ctx, z_op], dim=-1)
        return z_ctx, z_op, p_m

    @torch.inference_mode()
    def encode_s4_episode_to_chunks(
        self,
        s4_feats: torch.Tensor,
        *,
        batch_chunks: int = 256,
        use_bf16: bool = False,
    ) -> torch.Tensor:
        """Encode one episode's `(L_s4, 2, 16, 768)` s4 frames -> `(M, 4, 768)` exported `p_m`."""
        ln = int(s4_feats.shape[0])
        m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
        base = torch.arange(m, dtype=torch.long)[:, None] * CHUNK_FRAMES_S4 + torch.arange(
            CHUNK_FRAMES_S4, dtype=torch.long
        )[None, :]
        safe = base.clamp_max(ln - 1)
        dev = next(self.parameters()).device
        chunks_all = s4_feats[safe].to(device=dev, dtype=torch.float32)  # (M, 4, 2, 16, 768)
        amp_ctx = (
            torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
            if (use_bf16 and dev.type == "cuda")
            else torch.autocast(device_type="cpu", enabled=False)
        )
        outs = []
        for s in range(0, m, batch_chunks):
            e = min(s + batch_chunks, m)
            with amp_ctx:
                _, _, p_m = self.forward(chunks_all[s:e])
            outs.append(p_m.float())
        return torch.cat(outs, dim=0).contiguous()


class ZeroGatedForwardHead(nn.Module):
    """Zero-gated residual forward dynamics head `G_psi(sg(z_ctx_m), z_op_m) -> delta_z_ctx`.

    Algebraically guarantees `G_psi(s, 0) == 0` identically for EVERY `s` by using strictly
    zero-bias linear layers and zero-preserving GELU (`GELU(0) == 0`) on the `op` path while
    conditioning multiplicatively on `s` via `(1 + tanh(s_gate(s_net(s))))`.
    """

    def __init__(self, flat_dim: int = Z_FLAT_DIM, hidden_dim: int = DYN_HIDDEN_DIM):
        super().__init__()
        self.flat_dim = int(flat_dim)
        self.hidden_dim = int(hidden_dim)

        self.s_net = nn.Sequential(
            nn.LayerNorm(self.flat_dim),
            nn.Linear(self.flat_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.s_gate = nn.Linear(self.hidden_dim, self.hidden_dim)

        # Operator path: strictly bias=False + GELU(0)==0 -> exact 0 output when op == 0!
        self.op_in = nn.Linear(self.flat_dim, self.hidden_dim, bias=False)
        self.op_mid = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.op_out = nn.Linear(self.hidden_dim, self.flat_dim, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.s_net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.s_gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.s_gate.bias)
        nn.init.kaiming_normal_(self.op_in.weight, nonlinearity="relu")
        nn.init.kaiming_normal_(self.op_mid.weight, nonlinearity="relu")
        nn.init.orthogonal_(self.op_out.weight, gain=0.2)

    def forward(self, s_ctx: torch.Tensor, z_op: torch.Tensor) -> torch.Tensor:
        """
        Args:
            s_ctx: `(B, 4, 384)` or `(B, 1536)` (caller supplies `sg(z_ctx_m)`).
            z_op : `(B, 4, 384)` or `(B, 1536)`.
        Returns:
            delta_z_ctx with exact same shape as `s_ctx`.
        """
        orig_shape = s_ctx.shape
        B = orig_shape[0]
        sf = s_ctx.reshape(B, self.flat_dim)
        opf = z_op.reshape(B, self.flat_dim)

        h_s = self.s_net(sf)
        gate = 1.0 + torch.tanh(self.s_gate(h_s))
        h_op = F.gelu(self.op_in(opf))
        h = F.gelu(self.op_mid(h_op * gate))
        delta = self.op_out(h)
        return delta.reshape(orig_shape)


class InverseDynamicsHead(nn.Module):
    """2-layer MLP inverse dynamics head `H_omega(z_ctx_m, z_ctx_{m+1}) -> z_op_hat`."""

    def __init__(self, flat_dim: int = Z_FLAT_DIM, hidden_dim: int = DYN_HIDDEN_DIM):
        super().__init__()
        self.flat_dim = int(flat_dim)
        self.net = nn.Sequential(
            nn.Linear(2 * self.flat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.flat_dim),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, z_ctx_m: torch.Tensor, z_ctx_next: torch.Tensor) -> torch.Tensor:
        orig_shape = z_ctx_m.shape
        B = orig_shape[0]
        x = torch.cat([z_ctx_m.reshape(B, self.flat_dim), z_ctx_next.reshape(B, self.flat_dim)], dim=-1)
        return self.net(x).reshape(orig_shape)


class DisposableOpProjector(nn.Module):
    """Arm 2 disposable 2-layer MLP projection head `g_phi: R^1536 -> R^256` (+ L2 norm).

    Discarded completely at export; InfoNCE is applied ONLY to its output `q_m`, never to `z_op`.
    """

    def __init__(
        self,
        in_dim: int = Z_FLAT_DIM,
        hidden_dim: int = PROJ_HIDDEN_DIM,
        out_dim: int = PROJ_OUT_DIM,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.out_dim),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, z_op: torch.Tensor) -> torch.Tensor:
        B = z_op.shape[0]
        h = self.net(z_op.reshape(B, self.in_dim).float())
        return F.normalize(h, dim=-1, eps=1e-6)


class CrossDemoFIFOQueue:
    """FIFO queue (`Q = 4096`) storing `(q, sg(z_op), sg(z_ctx_norm), ep_id)` on GPU."""

    def __init__(
        self,
        queue_size: int = QUEUE_SIZE,
        proj_dim: int = PROJ_OUT_DIM,
        flat_dim: int = Z_FLAT_DIM,
        device: torch.device = torch.device("cuda"),
    ):
        self.Q = int(queue_size)
        self.proj_dim = int(proj_dim)
        self.flat_dim = int(flat_dim)
        self.device = device

        self.q = torch.zeros((self.Q, self.proj_dim), dtype=torch.float32, device=device)
        self.z_op = torch.zeros((self.Q, self.flat_dim), dtype=torch.float16, device=device)
        self.z_ctx_n = torch.zeros((self.Q, self.flat_dim), dtype=torch.float16, device=device)
        self.ep_id = torch.full((self.Q,), -1, dtype=torch.long, device=device)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(
        self,
        q_m: torch.Tensor,
        z_op_m: torch.Tensor,
        z_ctx_m: torch.Tensor,
        ep_ids: torch.Tensor,
    ) -> None:
        B = int(q_m.shape[0])
        take = min(B, self.Q)
        q_in = q_m[:take].detach().float()
        zo_in = z_op_m[:take].detach().reshape(take, self.flat_dim).half()
        zc_in = F.normalize(
            z_ctx_m[:take].detach().float().reshape(take, self.flat_dim), dim=-1, eps=1e-6
        ).half()
        ep_in = ep_ids[:take].detach().to(device=self.device, dtype=torch.long)

        end = self.ptr + take
        if end <= self.Q:
            self.q[self.ptr : end] = q_in
            self.z_op[self.ptr : end] = zo_in
            self.z_ctx_n[self.ptr : end] = zc_in
            self.ep_id[self.ptr : end] = ep_in
        else:
            first = self.Q - self.ptr
            rem = take - first
            self.q[self.ptr :] = q_in[:first]
            self.z_op[self.ptr :] = zo_in[:first]
            self.z_ctx_n[self.ptr :] = zc_in[:first]
            self.ep_id[self.ptr :] = ep_in[:first]

            self.q[:rem] = q_in[first:]
            self.z_op[:rem] = zo_in[first:]
            self.z_ctx_n[:rem] = zc_in[first:]
            self.ep_id[:rem] = ep_in[first:]

        self.ptr = (self.ptr + take) % self.Q
        self.filled = min(self.Q, self.filled + take)


def slotwise_vicreg_fp32(
    z_all: torch.Tensor,
    *,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Exact slot-wise FP32 VICReg variance hinge + off-diagonal covariance penalty.

    Args:
        z_all: `(N, S, C)` where `N = 512 > C = 384`, `S = 4` slots.
    Returns:
        l_var, l_cov, stats
    """
    z = z_all.float()
    N, S, C = z.shape
    assert N > 1, f"Need N > 1 for unbiased covariance, got N={N}"

    # Unbiased per-slot channel variance (correction=1)
    z_c = z - z.mean(dim=0, keepdim=True)  # (N, S, C)
    var = z_c.square().sum(dim=0) / float(N - 1)  # (S, C)
    std = torch.sqrt(var + eps)  # (S, C)
    l_var = F.relu(1.0 - std).mean()

    # Exact per-slot covariance `(Z_c.T @ Z_c) / (N - 1)` for all 4 slots in parallel
    z_s = z_c.permute(1, 0, 2)  # (S, N, C)
    cov = torch.bmm(z_s.transpose(1, 2), z_s) / float(N - 1)  # (S, C, C)
    diag_sq = torch.diagonal(cov, dim1=-2, dim2=-1).square().sum(dim=-1)  # (S,)
    off_sq = (cov.square().sum(dim=(-2, -1)) - diag_sq).clamp_min(0.0)  # (S,)
    l_cov = (off_sq / float(C)).mean()

    stats = {
        "std_mean": float(std.mean().item()),
        "std_min": float(std.min().item()),
    }
    return l_var, l_cov, stats


def compute_d1_vicreg_loss(
    z_ctx_m: torch.Tensor,
    z_ctx_next: torch.Tensor,
    z_op_m: torch.Tensor,
    z_op_next: torch.Tensor,
    *,
    lambda_var: float = LAMBDA_VAR,
    lambda_cov: float = LAMBDA_COV,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute slot-wise FP32 `L_vic` over `N = 2B = 512` chunks per step."""
    z_ctx_all = torch.cat([z_ctx_m, z_ctx_next], dim=0)  # (512, 4, 384)
    z_op_all = torch.cat([z_op_m, z_op_next], dim=0)  # (512, 4, 384)
    lv_ctx, lc_ctx, st_ctx = slotwise_vicreg_fp32(z_ctx_all)
    lv_op, lc_op, st_op = slotwise_vicreg_fp32(z_op_all)
    l_vic = float(lambda_var) * (lv_ctx + lv_op) + float(lambda_cov) * (lc_ctx + lc_op)
    return l_vic, {
        "l_vic": float(l_vic.item()),
        "l_var_ctx": float(lv_ctx.item()),
        "l_var_op": float(lv_op.item()),
        "l_cov_ctx": float(lc_ctx.item()),
        "l_cov_op": float(lc_op.item()),
        "std_ctx": st_ctx["std_mean"],
        "std_op": st_op["std_mean"],
    }


def compute_cross_reuse_losses(
    *,
    z_ctx_m: torch.Tensor,
    z_ctx_next: torch.Tensor,
    z_op_m: torch.Tensor,
    q_m: torch.Tensor,
    ep_ids: torch.Tensor,
    fwd_head: ZeroGatedForwardHead,
    queue_q: torch.Tensor,
    queue_z_op: torch.Tensor,
    queue_z_ctx_n: torch.Tensor,
    queue_ep: torch.Tensor,
    top_k: int = TOP_K_BORROW,
    temp: float = RETR_TEMP,
    neg_max_cos_q: float = NEG_MAX_COS_Q,
    neg_margin: float = NEG_MARGIN,
    lambda_neg_margin: float = LAMBDA_NEG_MARGIN,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Arm 2 cross-demo odd-operator reuse + same-scene counterfactual hard negative + proj-only InfoNCE.

    Runs strictly in FP32. Never applies InfoNCE to the export layer `z_op_m`.
    """
    B = int(z_ctx_m.shape[0])
    zc_m = z_ctx_m.float().reshape(B, -1)  # (B, 1536)
    zc_m_sg = zc_m.detach()
    zc_next_sg = z_ctx_next.detach().float().reshape(B, -1)  # (B, 1536)
    q_f = q_m.float()  # (B, 256), L2-normalized, grad -> g_phi -> z_op_m -> F_theta
    qq = queue_q.detach().float()  # (Qf, 256)
    qzo = queue_z_op.detach().float()  # (Qf, 1536)
    qzc_n = queue_z_ctx_n.detach().float()  # (Qf, 1536)

    valid_cross = (ep_ids[:, None] != queue_ep[None, :]) & (queue_ep[None, :] >= 0)  # (B, Qf)
    min_valid = int(valid_cross.sum(dim=-1).min().item())
    k_eff = min(int(top_k), max(1, min_valid))

    # 1. Cross-episode Top-8 retrieval via cos(q_i, q_j) / 0.1
    cos_q = q_f @ qq.T  # (B, Qf)
    logits = (cos_q / float(temp)).masked_fill(~valid_cross, -1e9)
    top_v, top_idx = torch.topk(logits, k=k_eff, dim=-1)  # (B, K)
    w_k = F.softmax(top_v, dim=-1)  # (B, K)

    don_z_op = qzo[top_idx]  # (B, K, 1536), stop-grad
    z_op_borrow = torch.einsum("bk,bkd->bd", w_k, don_z_op)  # (B, 1536), grad via w_k -> q_m!

    # 2. One-way utility gating
    pred_cross = zc_m + fwd_head(zc_m_sg, z_op_borrow)
    err_cross = F.smooth_l1_loss(pred_cross, zc_next_sg, reduction="none").mean(dim=-1)  # (B,)
    err_null = F.smooth_l1_loss(zc_m, zc_next_sg, reduction="none").mean(dim=-1)  # (B,)
    u_i = torch.clamp((err_null - err_cross) / (err_null + 1e-6), 0.0, 1.0).detach()  # (B,)

    # 3. Same-scene counterfactual hard negative: ep_j != ep_i & cos(q_i, q_j) < 0.2 -> max cos(z_ctx_m[i], z_ctx[j])
    with torch.no_grad():
        cos_q_det = cos_q.detach()
        neg_mask = valid_cross & (cos_q_det < float(neg_max_cos_q))
        has_neg = neg_mask.any(dim=-1)  # (B,)
        zc_i_n = F.normalize(zc_m_sg, dim=-1, eps=1e-6)  # (B, 1536)
        cos_ctx = zc_i_n @ qzc_n.T  # (B, Qf)
        neg_idx = cos_ctx.masked_fill(~neg_mask, -1e9).argmax(dim=-1)
        if not bool(has_neg.all()):
            fallback_idx = cos_q_det.masked_fill(~valid_cross, 1e9).argmin(dim=-1)
            neg_idx = torch.where(has_neg, neg_idx, fallback_idx)

    z_op_neg = qzo[neg_idx]  # (B, 1536), stop-grad
    pred_neg = zc_m + fwd_head(zc_m_sg, z_op_neg)
    err_neg = F.smooth_l1_loss(pred_neg, zc_next_sg, reduction="none").mean(dim=-1)  # (B,)

    l_x_reuse = (u_i * err_cross).mean() + float(lambda_neg_margin) * (
        u_i * F.relu(float(neg_margin) + err_cross - err_neg)
    ).mean()

    # 4. Projection-head-only contrastive loss (ONLY on q_m, weighted by u_i)
    # Positive = Top-1 most dynamically compatible cross-episode chunk among Top-K candidates
    with torch.no_grad():
        s_rep = zc_m_sg[:, None, :].expand(B, k_eff, -1).reshape(B * k_eff, -1)
        t_rep = zc_next_sg[:, None, :].expand(B, k_eff, -1).reshape(B * k_eff, -1)
        d_rep = don_z_op.reshape(B * k_eff, -1)
        pred_k = s_rep + fwd_head(s_rep, d_rep)
        err_k = F.smooth_l1_loss(pred_k, t_rep, reduction="none").mean(dim=-1).view(B, k_eff)
        best_k = err_k.argmin(dim=-1)  # (B,)
        pos_col = top_idx.gather(1, best_k[:, None]).squeeze(1)  # (B,)

    nce_i = F.cross_entropy(logits, pos_col, reduction="none")  # (B,)
    l_proj_nce = (u_i * nce_i).mean()

    mean_ec = float(err_cross.detach().mean().item())
    mean_en = float(err_neg.detach().mean().item())
    stats = {
        "l_x_reuse": float(l_x_reuse.item()),
        "l_proj_nce": float(l_proj_nce.item()),
        "err_cross": mean_ec,
        "err_null": float(err_null.detach().mean().item()),
        "err_neg": mean_en,
        "u_mean": float(u_i.mean().item()),
        "u_gt_005": float((u_i > 0.05).float().mean().item()),
        "dd_ratio": mean_en / max(mean_ec, 1e-6),
        "neg_valid_frac": float(has_neg.float().mean().item()),
    }
    return l_x_reuse, l_proj_nce, stats


def compute_erank_cov(Z: torch.Tensor) -> float:
    """Exact E34/E43 covariance-eigenvalue effective rank (strictly <= SVD eRank)."""
    zt = Z.detach().float()
    N = zt.shape[0]
    zc = zt - zt.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc).double() / max(float(N - 1), 1.0)
    ev = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    tot = ev.sum().clamp_min(1e-12)
    p = (ev / tot).clamp_min(1e-12)
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def compute_erank_svd(Z: torch.Tensor) -> float:
    """Singular-value effective rank (exp of Shannon entropy of singular values)."""
    zt = Z.detach().float()
    zc = zt - zt.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(zc)
    s = s[s > 1e-8]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())


__all__ = [
    "CrossDemoFIFOQueue",
    "DisposableOpProjector",
    "InverseDynamicsHead",
    "ParityAnchorPromptPooler4x4",
    "ZeroGatedForwardHead",
    "compute_cross_reuse_losses",
    "compute_d1_vicreg_loss",
    "compute_erank_cov",
    "compute_erank_svd",
    "slotwise_vicreg_fp32",
]
