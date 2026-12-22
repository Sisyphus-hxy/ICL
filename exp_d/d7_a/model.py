"""D7.A Model: Historical-Context Spatial Behavior Encoder on Locked D3-CellReuse Base.

Expands ONLY the temporal receptive field of `local_encoder` (and its EMA twin `local_encoder_ema`)
from `W=0` (4 s4-frames, 0.8s) to:
  - `W=1`: 8 s4-frames  (prev 16 + curr 16 orig frames = 1.6s)
  - `W=2`: 12 s4-frames (prev 32 + curr 16 orig frames = 2.4s)

Strict design invariants:
  1. History frames participate in Stage A (`st_transformer`, 4-layer Pre-LN ST Transformer) with
     strict causal episode-start padding mask (`True` = missing pre-episode history frame).
  2. Stage B (`temporal_pool`) slices ONLY the current 4 timesteps (`st_out[:, -4:]`) and performs
     the exact original per-spatial-cell temporal cross-attention aggregation.
  3. Stage C (`spatial_refine` + `out_norm`) outputs the exact `(B, 32, 768)` `[z_ctx, z_op]` at 1.25Hz.
  4. `temporal_pos_emb` is aligned to the end (`max_frames - L : max_frames`), so the current 4 frames
     always map to the exact Stage-1 pretrained embeddings, and masking all history at step 4,000
     reproduces D2/D3 Stage-1 output identically.
  5. Frozen Anchor `E0` (`anchor_encoder`, `max_frames=4`, SHA=`7da3f4dfc0de06bb`), `forward_pred`
     frame-0 static Query condition `ctx_reuse = E_0(V_{t:t+1}).z_op`, `t+16` dynamic target `tgt_reuse`,
     Active-Cell saliency (`K_act=8, bg_floor=0.05`), Global Cell Router (`K=16`), LAM, and loss weights
     remain 100% identical to `D3-CellReuse`.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from e5.train import seed_everything
from e16.video_relations import compute_vicreg_loss
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    ENC_DROPOUT,
    ENC_FFN_DIM,
    ENC_NUM_HEADS,
    ENC_NUM_ST_LAYERS,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
)
from exp_d.d2.model import (
    D2SpatialBehaviorEncoder,
    make_static_twin_p4x4,
    module_sha256,
)
from exp_d.d3 import (
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    TOP_K_ACTIVE_CELLS,
)
from exp_d.d3.model import (
    D3BehaviorModel,
    compute_self_supervised_saliency,
)


def build_history_window_indices_np(
    starts: np.ndarray,
    lens: np.ndarray,
    history_chunks: int,
    chunk_frames: int = CHUNK_FRAMES_S4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build causal episode-bounded `(safe_idx, pad_mask)` of shape `(B, (W+1)*chunk_frames)`.

    For each chunk starting at s4-frame `k = starts[b]` in an episode of length `ln = lens[b]`:
      - Offsets `[-W*chunk_frames .. -1]` are strictly past history frames inside the same episode;
        any `raw < 0` sets `pad_mask = True` and `safe_idx = 0` (to be zeroed after gather).
      - Offsets `[0 .. chunk_frames-1]` are the current chunk frames (`pad_mask = False`),
        clamped at `ln - 1` on episode tail identically to D2/D3.
    """
    hist_len = int(history_chunks) * int(chunk_frames)
    offsets = np.arange(-hist_len, int(chunk_frames), dtype=np.int64)[None, :]  # (1, L)
    raw_idx = starts.astype(np.int64)[:, None] + offsets  # (B, L)
    pad_mask = raw_idx < 0
    max_valid = np.maximum(lens.astype(np.int64) - 1, 0)[:, None]
    safe_idx = np.clip(raw_idx, 0, max_valid)
    return safe_idx, pad_mask


def build_history_window_indices_torch(
    starts: torch.Tensor,
    lens: torch.Tensor,
    history_chunks: int,
    chunk_frames: int = CHUNK_FRAMES_S4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Torch counterpart of `build_history_window_indices_np`."""
    hist_len = int(history_chunks) * int(chunk_frames)
    offsets = torch.arange(-hist_len, int(chunk_frames), device=starts.device, dtype=torch.long)[None, :]
    raw_idx = starts.to(dtype=torch.long)[:, None] + offsets
    pad_mask = raw_idx < 0
    max_valid = (lens.to(dtype=torch.long) - 1).clamp_min(0)[:, None]
    safe_idx = raw_idx.clamp(min=0)
    safe_idx = torch.minimum(safe_idx, max_valid)
    return safe_idx, pad_mask


def apply_masked_history(
    clip_hist: torch.Tensor,
    pad_hist: Optional[torch.Tensor],
    history_chunks: int,
    chunk_frames: int = CHUNK_FRAMES_S4,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Mask out ALL history frames (keeping only current `chunk_frames` visible) for history-ablation diagnostics."""
    hist_len = int(history_chunks) * int(chunk_frames)
    L = int(clip_hist.shape[1])
    if hist_len <= 0 or L <= int(chunk_frames):
        return clip_hist, pad_hist
    h_cut = L - int(chunk_frames)
    clip_m = clip_hist.clone()
    clip_m[:, :h_cut] = 0.0
    if pad_hist is None:
        pad_m = torch.zeros((clip_hist.shape[0], L), device=clip_hist.device, dtype=torch.bool)
    else:
        pad_m = pad_hist.clone().to(device=clip_hist.device, dtype=torch.bool)
    pad_m[:, :h_cut] = True
    return clip_m, pad_m


class D7ASpatialBehaviorEncoder(D2SpatialBehaviorEncoder):
    """Spatially-anchored 32-token DINO Behavior Encoder with Causal Historical Context (`W in {0, 1, 2}`).

    Architecture is identical to `D2SpatialBehaviorEncoder` except:
      - `temporal_pos_emb` has length `(W + 1) * 4` (`+3,072` params for W=1, `+6,144` for W=2).
      - History frames participate in Stage A (`st_transformer`) with padding mask.
      - Stage B (`temporal_pool`) aggregates ONLY the current 4 frames (`st_out[:, -curr_len:]`).
    """

    def __init__(
        self,
        *,
        history_chunks: int = 1,
        curr_frames: int = CHUNK_FRAMES_S4,
        embed_dim: int = DINO_DIM,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        num_heads: int = ENC_NUM_HEADS,
        ffn_dim: int = ENC_FFN_DIM,
        num_cameras: int = NUM_CAMERAS,
        num_patches: int = NUM_PATCHES_4X4,
        dropout: float = ENC_DROPOUT,
    ):
        self.history_chunks = int(history_chunks)
        self.curr_frames = int(curr_frames)
        assert self.history_chunks >= 0
        total_max_frames = self.curr_frames * (self.history_chunks + 1)
        super().__init__(
            embed_dim=embed_dim,
            num_st_layers=num_st_layers,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            max_frames=total_max_frames,
            num_cameras=num_cameras,
            num_patches=num_patches,
            dropout=dropout,
        )

    def forward(
        self,
        clip_patches: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            clip_patches : `(B, L, 2, 16, 768)` chronological `[history..., curr_0..curr_3]`, `1 <= L <= 4*(W+1)`.
            clip_pad_mask: optional `(B, L)` bool mask (`True` = padded missing history frame).
        Returns:
            b_t: `(B, 32, 768)` where `z_ctx = b_t[:, :, :384]` and `z_op = b_t[:, :, 384:]`.
        """
        if clip_patches.ndim != 5 or clip_patches.shape[2:] != (
            self.num_cameras,
            self.num_patches,
            self.embed_dim,
        ):
            raise ValueError(
                f"Expected clip_patches (B, L, {self.num_cameras}, {self.num_patches}, {self.embed_dim}), "
                f"got {tuple(clip_patches.shape)}"
            )
        B, L, C, P, D = clip_patches.shape
        S = C * P  # 32
        if L < 1 or L > self.max_frames:
            raise ValueError(f"Clip length L={L} out of range [1, {self.max_frames}]")

        curr_len = min(L, self.curr_frames)

        # End-aligned temporal positional embeddings: current chunk ALWAYS uses slots [max_frames-4 : max_frames]
        x = self.in_norm(clip_patches)
        x = (
            x
            + self.temporal_pos_emb[:, self.max_frames - L : self.max_frames, :, :, :]
            + self.camera_emb
            + self.spatial_pos_emb
        )

        st_pad_mask: Optional[torch.Tensor] = None
        tp_pad_mask: Optional[torch.Tensor] = None
        if clip_pad_mask is not None:
            pad_b = clip_pad_mask.to(device=x.device, dtype=torch.bool)
            if pad_b.shape != (B, L):
                raise ValueError(f"Expected clip_pad_mask ({B}, {L}), got {tuple(pad_b.shape)}")
            pad_curr = pad_b[:, -curr_len:]
            if pad_curr.all(dim=-1).any():
                raise ValueError("clip_pad_mask contains a sample with zero valid frames in current chunk")
            if pad_b.any():
                x = x.masked_fill(pad_b[:, :, None, None, None], 0.0)
                st_pad_mask = pad_b[:, :, None].expand(B, L, S).reshape(B, L * S)
                if pad_curr.any():
                    tp_pad_mask = pad_curr[:, None, :].expand(B, S, curr_len).reshape(B * S, curr_len)

        # Stage A: 4-layer Pre-LN Spatio-Temporal Transformer over ALL L*32 tokens (history + current)
        st_seq = x.reshape(B, L * S, D)
        if st_seq.is_cuda and (
            st_seq.dtype in (torch.float16, torch.bfloat16) or torch.is_autocast_enabled("cuda")
        ):
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                st_out = self.st_transformer(st_seq, src_key_padding_mask=st_pad_mask)
        else:
            st_out = self.st_transformer(st_seq, src_key_padding_mask=st_pad_mask)

        # Stage B: Per-spatial-cell Temporal Aggregation STRICTLY over current `curr_len` (=4) timesteps
        st_curr = st_out.reshape(B, L, S, D)[:, -curr_len:, :, :]
        kv = st_curr.permute(0, 2, 1, 3).reshape(B * S, curr_len, D)
        cam_sp = (self.camera_emb + self.spatial_pos_emb).reshape(1, S, D)
        q_anchor = (self.spatial_anchor_query + cam_sp).expand(B, S, D).to(dtype=kv.dtype)
        q_flat = q_anchor.reshape(B * S, 1, D)
        pooled = self.temporal_pool(q_flat, kv, key_padding_mask=tp_pad_mask).reshape(B, S, D)

        # Stage C: 1-layer Spatial Refinement across the 32 anchored tokens + out_norm
        refined = self.spatial_refine(pooled)
        return self.out_norm(refined)


class D7ABehaviorModel(D3BehaviorModel):
    """D7.A Behavior Model: Exact D3-CellReuse with Historical-Context Behavior Encoder (`W in {1, 2}`)."""

    def __init__(
        self,
        *,
        history_chunks: int = 1,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        init_seed: int = 42,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        state_dim: int = STATE_DIM,
        top_k_donors: int = CELL_TOP_K_DONORS,
        top1_reuse_weight: float = 0.40,
        init_temp: float = 0.07,
        static_alpha: float = STATIC_ALPHA,
        dropout: float = ENC_DROPOUT,
    ):
        super().__init__(
            active_cell_reuse=True,
            struct_code=False,
            top_k_active_cells=top_k_active_cells,
            init_seed=init_seed,
            num_st_layers=num_st_layers,
            state_dim=state_dim,
            top_k_donors=top_k_donors,
            top1_reuse_weight=top1_reuse_weight,
            init_temp=init_temp,
            static_alpha=static_alpha,
            dropout=dropout,
        )
        self.history_chunks = int(history_chunks)
        assert self.history_chunks >= 0

        # Replace ONLY local_encoder & local_encoder_ema with historical-context encoder;
        # keep anchor_encoder (E0) strictly as W=0 4-frame D2SpatialBehaviorEncoder!
        seed_everything(int(init_seed))
        self.local_encoder = D7ASpatialBehaviorEncoder(
            history_chunks=self.history_chunks,
            curr_frames=CHUNK_FRAMES_S4,
            embed_dim=DINO_DIM,
            num_st_layers=int(num_st_layers),
            num_heads=ENC_NUM_HEADS,
            ffn_dim=ENC_FFN_DIM,
            num_cameras=NUM_CAMERAS,
            num_patches=NUM_PATCHES_4X4,
            dropout=float(dropout),
        )
        self.local_encoder_ema = copy.deepcopy(self.local_encoder)
        for p in self.local_encoder_ema.parameters():
            p.requires_grad_(False)
        self.local_encoder_ema.eval()

    def compute_lam_loss_with_history(
        self,
        b_curr: torch.Tensor,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        clip_fut: torch.Tensor,
        pad_fut: Optional[torch.Tensor],
        clip_neg: torch.Tensor,
        pad_neg: Optional[torch.Tensor],
        *,
        n_rev: int = 48,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Exact E37/D2/D3 LAM Loss adapted cleanly for history-augmented inputs `(B, 4*(W+1), 2, 16, 768)`.

        - TCN & 4-step transition targets operate on current 4 frames + first frame of `V_{t+16}`.
        - Temporal reversal branch reverses ONLY the current 4 frames (`L=4`, zero future leakage).
        - Future-window latent dynamics EMA targets use consistent history context for curr/fut/neg.
        - All loss weights remain 100% identical to D2/D3.
        """
        clip_curr_4 = clip_curr[:, -CHUNK_FRAMES_S4:]
        clip_fut_4 = clip_fut[:, -CHUNK_FRAMES_S4:]
        clip_neg_4 = clip_neg[:, -CHUNK_FRAMES_S4:]

        B = clip_curr_4.shape[0]
        assert clip_curr_4.shape[1] == CHUNK_FRAMES_S4
        dev = clip_curr.device

        # ---- 1. Internal State Encoder TCN (updates state_encoder ONLY) ----
        frames_5 = torch.cat([clip_curr_4, clip_fut_4[:, :1]], dim=1)  # (B, 5, 2, 16, 768)
        s_online_5 = self.state_encoder(frames_5)
        with torch.no_grad():
            s_ema_5 = self.state_encoder_ema(frames_5)
            s_neg_ema = self.state_encoder_ema(clip_neg_4[:, 1])

        s_neg_n = F.normalize(s_neg_ema, dim=-1, eps=1e-6)
        l_tcn_acc = b_curr.new_zeros(())
        for tau in (0, 1, 2, 3):
            q_s = F.normalize(s_online_5[:, tau], dim=-1, eps=1e-6)
            k_pos = F.normalize(s_ema_5[:, tau + 1], dim=-1, eps=1e-6)
            far_tau = (tau + 3) % 5
            k_far = F.normalize(s_ema_5[:, far_tau], dim=-1, eps=1e-6)
            logits_b = (q_s @ k_pos.T) / 0.10
            logit_far = (q_s * k_far).sum(dim=-1, keepdim=True) / 0.10
            logit_epneg = (q_s * s_neg_n).sum(dim=-1, keepdim=True) / 0.10
            logits_all = torch.cat([logits_b, logit_far, logit_epneg], dim=1)
            l_tcn_acc = l_tcn_acc + F.cross_entropy(logits_all, torch.arange(B, device=dev))
        l_state_tcn = l_tcn_acc / 4.0
        l_state_vic, _, _ = compute_vicreg_loss(
            s_online_5[:, :4].reshape(B * 4, self.state_dim),
            std_target=0.80,
            cov_weight=0.04,
        )
        l_state = 0.50 * l_state_tcn + 0.25 * l_state_vic

        # ---- 2. 4-Step Self-Generated Latent State Transition Targets `[t+4..t+16] - t` ----
        with torch.no_grad():
            s0 = s_ema_5[:, 0]
            s_steps = s_ema_5[:, 1:5]
            ds_raw = s_steps - s0[:, None, :]
            ds_rms = ds_raw.square().mean().sqrt().clamp_min(0.05)
            ds_tgt = ds_raw / ds_rms
            s_end_n = F.normalize(s_steps[:, 3], dim=-1, eps=1e-6)
            s0_n = F.normalize(s0, dim=-1, eps=1e-6)

        def _dyn_pred_loss(pred_ds: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            mse = (pred_ds - ds_tgt).square().mean()
            cos_l = (1.0 - F.cosine_similarity(pred_ds, ds_tgt, dim=-1, eps=1e-6)).mean()
            pred_end_n = F.normalize(s0 + ds_rms * pred_ds[:, 3], dim=-1, eps=1e-6)
            logits_b = (pred_end_n @ s_end_n.T) / 0.12
            logit_s0 = (pred_end_n * s0_n).sum(dim=-1, keepdim=True) / 0.12
            logit_neg = (pred_end_n * s_neg_n).sum(dim=-1, keepdim=True) / 0.12
            logits_end = torch.cat([logits_b, logit_s0, logit_neg], dim=1)
            l_nce = F.cross_entropy(logits_end, torch.arange(B, device=dev))
            return mse + 0.35 * cos_l + 0.25 * l_nce, l_nce.detach()

        z_full_bot = self.lam_full_bot(b_curr.float())
        pred_ds_full = self.lam_full_pred(s0, z_full_bot)
        l_dyn_full, _ = _dyn_pred_loss(pred_ds_full)

        z_ctx = self.extract_z_ctx(b_curr).float()
        z_op = self.extract_z_op(b_curr).float()
        z_op_bot = self.lam_op_bot(z_op)
        pred_ds_op = self.lam_op_pred(s0, z_op_bot)
        l_dyn_op, nce_op = _dyn_pred_loss(pred_ds_op)

        # ---- 3. Forward-Backward Temporal Reversal on CURRENT 4 frames (zero future leakage) ----
        l_rev = b_curr.new_zeros(())
        m_rev = min(int(n_rev), B)
        if m_rev >= 8:
            sub_clip = clip_curr_4[:m_rev].flip(dims=[1])
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if clip_curr.is_cuda
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with amp_ctx:
                b_rev = self.local_encoder(sub_clip, clip_pad_mask=None)
            z_rev_op = self.lam_op_bot(self.extract_z_op(b_rev).float())
            with torch.no_grad():
                s_rev = s_ema_5[:m_rev, :4].flip(dims=[1])
                s0_r = s_rev[:, 0]
                s_rev_tgt_seq = torch.stack([s_rev[:, 1], s_rev[:, 2], s_rev[:, 3], s_rev[:, 3]], dim=1)
                ds_r_tgt = (s_rev_tgt_seq - s0_r[:, None, :]) / ds_rms
                s_end_rn = F.normalize(s_rev[:, 3], dim=-1, eps=1e-6)
                s0_rn = F.normalize(s0_r, dim=-1, eps=1e-6)
            pred_ds_r = self.lam_op_pred(s0_r, z_rev_op)
            mse_r = (pred_ds_r[:, :3] - ds_r_tgt[:, :3]).square().mean()
            cos_r = (1.0 - F.cosine_similarity(pred_ds_r[:, :3], ds_r_tgt[:, :3], dim=-1, eps=1e-6)).mean()
            pred_end_rn = F.normalize(s0_r + ds_rms * pred_ds_r[:, 2], dim=-1, eps=1e-6)
            logits_r = torch.cat(
                [(pred_end_rn @ s_end_rn.T) / 0.12, (pred_end_rn * s0_rn).sum(dim=-1, keepdim=True) / 0.12],
                dim=1,
            )
            nce_r = F.cross_entropy(logits_r, torch.arange(m_rev, device=dev))
            l_rev = mse_r + 0.35 * cos_r + 0.25 * nce_r

        # ---- 4. Future-Window Latent Dynamics (history-consistent EMA targets) ----
        with torch.no_grad():
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if clip_curr.is_cuda
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with amp_ctx:
                z_ema_curr = self.extract_z_op(self.local_encoder_ema(clip_curr, clip_pad_mask=pad_curr)).float()
                z_ema_fut = self.extract_z_op(self.local_encoder_ema(clip_fut, clip_pad_mask=pad_fut)).float()
                z_ema_neg = self.extract_z_op(self.local_encoder_ema(clip_neg, clip_pad_mask=pad_neg)).float()
            dz_ema = z_ema_fut - z_ema_curr
            dz_rms = dz_ema.square().mean().sqrt().clamp_min(0.05)
            dz_ema_tgt = dz_ema / dz_rms
            z_fut_n = F.normalize(z_ema_fut.flatten(1), dim=-1, eps=1e-6)
            z_cur_n = F.normalize(z_ema_curr.flatten(1), dim=-1, eps=1e-6)
            z_neg_n = F.normalize(z_ema_neg.flatten(1), dim=-1, eps=1e-6)

        h_fut = self.lam_future_cond(torch.cat([s0, z_op_bot], dim=-1))[:, None, :].expand(
            B, NUM_SPATIAL_TOKENS, -1
        )
        sp_emb = self.lam_future_spatial_emb.expand(B, -1, -1)
        pred_dz_fut = self.lam_future_head(torch.cat([h_fut, sp_emb], dim=-1))

        l_fut_mse = (pred_dz_fut - dz_ema_tgt).square().mean()
        l_fut_cos = (1.0 - F.cosine_similarity(pred_dz_fut.flatten(1), dz_ema_tgt.flatten(1), dim=-1, eps=1e-6)).mean()
        pred_z_fut_n = F.normalize((z_ema_curr + dz_rms * pred_dz_fut).flatten(1), dim=-1, eps=1e-6)
        logits_fut = torch.cat(
            [
                (pred_z_fut_n @ z_fut_n.T) / 0.12,
                (pred_z_fut_n * z_cur_n).sum(dim=-1, keepdim=True) / 0.12,
                (pred_z_fut_n * z_neg_n).sum(dim=-1, keepdim=True) / 0.12,
            ],
            dim=1,
        )
        l_fut_nce = F.cross_entropy(logits_fut, torch.arange(B, device=dev))
        l_future = 0.50 * l_fut_mse + 0.25 * l_fut_cos + 0.20 * l_fut_nce

        # ---- 5. Compact Manifold Regularization ----
        l_vic_op, _, _ = compute_vicreg_loss(
            z_op.reshape(B * NUM_SPATIAL_TOKENS, self.op_dim), std_target=0.50, cov_weight=0.005
        )
        l_vic_ctx, _, _ = compute_vicreg_loss(
            z_ctx.reshape(B * NUM_SPATIAL_TOKENS, self.ctx_dim), std_target=0.50, cov_weight=0.005
        )
        l_vic = l_vic_op + 0.50 * l_vic_ctx
        l_ctx_l2 = 0.003 * z_ctx.square().mean()
        l_op_l2 = 0.003 * z_op.square().mean()

        total = (
            l_state
            + 0.70 * l_dyn_full
            + 0.70 * l_dyn_op
            + 0.35 * l_rev
            + 0.35 * l_future
            + 0.04 * l_vic
            + l_ctx_l2
            + l_op_l2
        )
        stats = {
            "lam_total": total.detach(),
            "lam_state_tcn": l_state_tcn.detach(),
            "lam_dyn_full": l_dyn_full.detach(),
            "lam_dyn_op": l_dyn_op.detach(),
            "lam_end_nce": nce_op.detach(),
            "lam_rev": l_rev.detach(),
            "lam_future": l_future.detach(),
            "lam_vic": l_vic.detach(),
            "lam_ds_rms": ds_rms.detach(),
            "lam_dz_rms": dz_rms.detach(),
        }
        return total, stats

    def forward(
        self,
        *,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        clip_fut: torch.Tensor,
        pad_fut: Optional[torch.Tensor],
        clip_neg: torch.Tensor,
        pad_neg: Optional[torch.Tensor],
        ep_local: torch.Tensor,
        task_local_diag: Optional[torch.Tensor] = None,
        w_lam: float,
        w_reuse: float,
        reuse_active: bool,
        reuse_self_weight: float,
        w_anchor: float,
        w_reg: float,
        use_ddp_gather: bool = False,
    ) -> Dict[str, Any]:
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            b_curr = self.encode_local_behavior(clip_curr, pad_curr)
        self._last_b_curr = b_curr

        z_op_local = self.extract_z_op(b_curr).float()
        zero = z_op_local.new_zeros(())

        if w_lam > 0.0:
            raw_lam, lam_stats = self.compute_lam_loss_with_history(
                b_curr, clip_curr, pad_curr, clip_fut, pad_fut, clip_neg, pad_neg, n_rev=48
            )
            weighted_lam = float(w_lam) * raw_lam
        else:
            raw_lam = zero
            weighted_lam = zero
            lam_stats = {"lam_state_tcn": zero, "lam_end_nce": zero, "lam_future": zero}

        raw_reu = zero
        weighted_reu = zero
        raw_anc = zero
        weighted_anc = zero
        raw_reg = zero
        weighted_reg = zero
        reu_stats: Dict[str, torch.Tensor] = {
            "reuse_soft": zero,
            "reuse_null": zero,
            "reuse_gain_over_null": zero,
            "reuse_soft_r2": zero,
            "same_task_w_frac": zero,
            "same_task_top1_frac": zero,
        }

        if reuse_active or w_anchor > 0.0:
            assert bool(self.anchor_frozen_ready.item()), "Fixed Anchor E0 must be frozen before Reuse/Anchor!"
            # Frozen Anchor E0 strictly sees CURRENT 4 frames and FUTURE 4 frames (W=0, identical to D3!)
            # => ctx_reuse is strictly current chunk frame-0 static info; tgt_reuse is exact t+16 target!
            clip_curr_4 = clip_curr[:, -CHUNK_FRAMES_S4:]
            clip_fut_4 = clip_fut[:, -CHUNK_FRAMES_S4:]
            anc = self.encode_e38b_anchor_signals(clip_curr_4, None, clip_fut_4, None)
            z0_local = anc["z0_curr"]
            ctx_local = anc["ctx_reuse"]
            tgt_local = anc["tgt_reuse"]

            if reuse_active and w_reuse > 0.0:
                gate, top_idx, _, _ = compute_self_supervised_saliency(
                    tgt_local, top_k=self.top_k_active_cells, bg_floor=BG_SALIENCY_FLOOR
                )
                B, K_act = top_idx.shape
                z_op_g = z_op_local * gate.unsqueeze(-1)
                idx_exp = top_idx[..., None].expand(B, K_act, OP_DIM)
                z_route_cells = z_op_g.gather(1, idx_exp).reshape(B * K_act, OP_DIM)
                ctx_cells = ctx_local.gather(1, idx_exp).reshape(B * K_act, OP_DIM)
                tgt_cells = tgt_local.gather(1, idx_exp).reshape(B * K_act, OP_DIM)
                cell_local = top_idx.reshape(B * K_act)
                ep_cells = ep_local[:, None].expand(B, K_act).reshape(B * K_act)
                task_cells = (
                    task_local_diag[:, None].expand(B, K_act).reshape(B * K_act)
                    if task_local_diag is not None
                    else None
                )

                raw_reu, reu_stats = self.reuse_module.forward_loss(
                    z_route_cells,
                    z_route_cells,
                    cell_local,
                    cell_local,
                    ep_cells,
                    ep_cells,
                    ctx_cells,
                    tgt_cells,
                    geom_local=None,
                    task_local_diag=task_cells,
                    task_global_diag=task_cells,
                    self_weight=reuse_self_weight,
                    null_weight=0.25,
                    bal_weight=0.05,
                )
                weighted_reu = float(w_reuse) * raw_reu

            if w_anchor > 0.0:
                raw_anc = self.compute_anchor_loss(z_op_local, z0_local)
                weighted_anc = float(w_anchor) * raw_anc

        if w_reg > 0.0:
            raw_reg, _ = self.compute_anticollapse_reg(b_curr)
            weighted_reg = float(w_reg) * raw_reg

        total_loss = weighted_lam + weighted_reu + weighted_anc + weighted_reg
        return {
            "total_loss": total_loss,
            "b_curr": b_curr,
            "raw_lam": raw_lam,
            "weighted_lam": weighted_lam,
            "raw_reu": raw_reu,
            "weighted_reu": weighted_reu,
            "raw_anc": raw_anc,
            "weighted_anc": weighted_anc,
            "raw_reg": raw_reg,
            "weighted_reg": weighted_reg,
            "lam_stats": lam_stats,
            "reu_stats": reu_stats,
            "fsq_stats": {},
        }


class D7AFrozenBehaviorEncoder(nn.Module):
    """Inference-only wrapper for D7.A `encoder_ema.pt` with history-consistent episode encoding."""

    def __init__(
        self,
        local_encoder: D7ASpatialBehaviorEncoder,
        *,
        history_chunks: int = 1,
        active_cell_reuse: bool = True,
        anchor_encoder: Optional[D2SpatialBehaviorEncoder] = None,
        target_y_rms: float = 1.0,
        static_alpha: float = STATIC_ALPHA,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        bg_floor: float = BG_SALIENCY_FLOOR,
        default_mask_history: bool = False,
    ):
        super().__init__()
        self.local_encoder = local_encoder
        self.history_chunks = int(history_chunks)
        self.active_cell_reuse = bool(active_cell_reuse)
        self.struct_code = False
        self.anchor_encoder = anchor_encoder
        self.target_y_rms = float(target_y_rms)
        self.static_alpha = float(static_alpha)
        self.top_k_active_cells = int(top_k_active_cells)
        self.bg_floor = float(bg_floor)
        self.default_mask_history = bool(default_mask_history)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def forward_chunks(
        self,
        clip_hist: torch.Tensor,
        pad_hist: Optional[torch.Tensor] = None,
        clip_fut_4: Optional[torch.Tensor] = None,
        *,
        mask_history: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Encode `(B, 4*(W+1), 2, 16, 768)` + `pad_hist (B, 4*(W+1))` -> dict with `b_full`, `z_ctx`, `z_op`, `gate`, `top_idx`."""
        dev = next(self.local_encoder.parameters()).device
        cc = clip_hist.to(device=dev, dtype=torch.float32)
        pm = pad_hist.to(device=dev, dtype=torch.bool) if pad_hist is not None else None
        do_mask = self.default_mask_history if mask_history is None else bool(mask_history)
        if do_mask and self.history_chunks > 0:
            cc, pm = apply_masked_history(cc, pm, self.history_chunks, CHUNK_FRAMES_S4)

        amp_ctx = (
            torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
            if dev.type == "cuda"
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            b_raw = self.local_encoder(cc, clip_pad_mask=pm).float()
        z_ctx = b_raw[:, :, :CTX_DIM]
        z_op = b_raw[:, :, CTX_DIM:]

        gate: Optional[torch.Tensor] = None
        top_idx: Optional[torch.Tensor] = None
        if self.active_cell_reuse and self.anchor_encoder is not None and clip_fut_4 is not None:
            cf = clip_fut_4[:, -CHUNK_FRAMES_S4:].to(device=dev, dtype=torch.float32)
            sf = make_static_twin_p4x4(cf, None)
            with amp_ctx:
                z0_fut = self.anchor_encoder(cf)[:, :, CTX_DIM:].float()
                c0_fut = self.anchor_encoder(sf)[:, :, CTX_DIM:].float()
            tgt = (z0_fut - self.static_alpha * c0_fut) / max(self.target_y_rms, 1e-3)
            gate, top_idx, _, _ = compute_self_supervised_saliency(
                tgt, top_k=self.top_k_active_cells, bg_floor=self.bg_floor
            )
            z_op = z_op * gate.unsqueeze(-1)

        b_full = torch.cat([z_ctx, z_op], dim=-1)
        return {
            "b_full": b_full,
            "z_ctx": z_ctx,
            "z_op": z_op,
            "z_proto": None,
            "z_geom": None,
            "gate": gate,
            "top_idx": top_idx,
            "code_idx": None,
        }

    @torch.inference_mode()
    def encode_s4_episode_to_chunks(
        self,
        s4_feats: torch.Tensor,
        *,
        batch_chunks: int = 128,
        use_bf16: bool = True,
        mask_history: Optional[bool] = None,
    ) -> torch.Tensor:
        """Encode one demo episode `(L_s4, 2, 16, 768)` -> `(M, 32, 768)` non-overlapping 1.25Hz chunks."""
        ln = int(s4_feats.shape[0])
        m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
        starts = torch.arange(m, dtype=torch.long) * CHUNK_FRAMES_S4
        lens = torch.full((m,), ln, dtype=torch.long)
        safe_h, pad_h = build_history_window_indices_torch(starts, lens, self.history_chunks, CHUNK_FRAMES_S4)

        dev = next(self.local_encoder.parameters()).device
        chunks_h = s4_feats[safe_h].to(device=dev, dtype=torch.float32)
        pad_h_dev = pad_h.to(device=dev)
        if pad_h_dev.any():
            chunks_h = chunks_h.masked_fill(pad_h_dev[:, :, None, None, None], 0.0)

        chunks_f = None
        if self.active_cell_reuse:
            step_c = torch.arange(CHUNK_FRAMES_S4, dtype=torch.long)[None, :]
            safe_f = (starts[:, None] + CHUNK_FRAMES_S4 + step_c).clamp_max(ln - 1)
            chunks_f = s4_feats[safe_f].to(device=dev, dtype=torch.float32)

        outs = []
        for s in range(0, m, batch_chunks):
            e = min(s + batch_chunks, m)
            cf_b = chunks_f[s:e] if chunks_f is not None else None
            res = self.forward_chunks(chunks_h[s:e], pad_h_dev[s:e], cf_b, mask_history=mask_history)
            outs.append(res["b_full"].float())
        return torch.cat(outs, dim=0).contiguous()


def load_frozen_d7a_encoder(
    ckpt_path: Any,
    device: torch.device | str = "cuda",
    *,
    mask_history: bool = False,
) -> Tuple[D7AFrozenBehaviorEncoder, Dict[str, Any]]:
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    history_chunks = int(cfg.get("history_chunks", 0))
    local_enc = D7ASpatialBehaviorEncoder(
        history_chunks=history_chunks,
        curr_frames=CHUNK_FRAMES_S4,
        embed_dim=DINO_DIM,
        num_st_layers=int(cfg.get("num_st_layers", ENC_NUM_ST_LAYERS)),
        num_heads=ENC_NUM_HEADS,
        ffn_dim=ENC_FFN_DIM,
        num_cameras=NUM_CAMERAS,
        num_patches=NUM_PATCHES_4X4,
        dropout=0.0,
    )
    local_enc.load_state_dict(pl["encoder_state_dict"], strict=True)

    active_cell_reuse = bool(cfg.get("active_cell_reuse", True))
    anchor_enc = None
    if active_cell_reuse and "anchor_encoder_state_dict" in pl:
        anchor_enc = D2SpatialBehaviorEncoder(
            embed_dim=DINO_DIM,
            num_st_layers=int(cfg.get("num_st_layers", ENC_NUM_ST_LAYERS)),
            num_heads=ENC_NUM_HEADS,
            ffn_dim=ENC_FFN_DIM,
            max_frames=CHUNK_FRAMES_S4,
            num_cameras=NUM_CAMERAS,
            num_patches=NUM_PATCHES_4X4,
            dropout=0.0,
        )
        anchor_enc.load_state_dict(pl["anchor_encoder_state_dict"], strict=True)

    wrapper = D7AFrozenBehaviorEncoder(
        local_encoder=local_enc,
        history_chunks=history_chunks,
        active_cell_reuse=active_cell_reuse,
        anchor_encoder=anchor_enc,
        target_y_rms=float(pl.get("target_y_rms", 1.0)),
        static_alpha=float(cfg.get("static_alpha", STATIC_ALPHA)),
        top_k_active_cells=int(cfg.get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        bg_floor=float(cfg.get("bg_floor", BG_SALIENCY_FLOOR)),
        default_mask_history=bool(mask_history),
    )
    wrapper.to(torch.device(device)).eval()
    return wrapper, pl


def load_d7a_full_model_ema(
    full_ckpt: Any,
    device: torch.device | str = "cuda",
) -> D7ABehaviorModel:
    pl = torch.load(full_ckpt, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    history_chunks = int(cfg["history_chunks"])
    dev = torch.device(device)
    m = D7ABehaviorModel(
        history_chunks=history_chunks,
        top_k_active_cells=int(cfg.get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        init_seed=int(cfg.get("seed", 42)),
        num_st_layers=int(cfg.get("num_st_layers", ENC_NUM_ST_LAYERS)),
        state_dim=STATE_DIM,
        top_k_donors=int(cfg.get("top_k_donors", CELL_TOP_K_DONORS)),
        top1_reuse_weight=0.40,
        init_temp=0.07,
        static_alpha=float(cfg.get("static_alpha", STATIC_ALPHA)),
        dropout=ENC_DROPOUT,
    ).to(dev)
    m.load_state_dict(pl["model"], strict=True)
    trainable = [p for p in m.parameters() if p.requires_grad]
    shadow = pl["ema"]["shadow_params"]
    assert len(trainable) == len(shadow), f"EMA len mismatch: {len(trainable)} vs {len(shadow)}"
    with torch.no_grad():
        for p, s in zip(trainable, shadow):
            p.data.copy_(s.to(device=dev, dtype=p.dtype))
    m.eval()
    return m
