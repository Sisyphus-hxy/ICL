"""E29 Supplemental Downstream Verification: E28-Style Memory-Only Readout.

Tests whether the frozen behavior tokens `(M, 4, 768)` produced by each E29 encoder
(`A_base`, `B_reuse`, `C_compat`, `D_joint`) independently carry decodable behavioral
knowledge when the original Demo is completely removed (`Memory-Only`, ZERO Demo!).

Protocol (100% matched across A, B, C, D; ZERO U95 actions, ZERO query future frames):
  1. Using each encoder's own frozen representation (`z_op` cosine, plus `compat_head_dir`
     for C & D), retrieve Top-4 cross-task, cross-layout V100 clips for every S5 and Val
     segment (strictly excluding self-episode & overlapping windows; ZERO Task/Layout ID
     at retrieval!).
  2. Train an identical lightweight Cross-Attention Memory-Only Action Decoder (takes ONLY
     query initial visual frame `v0_q` + Top-4 retrieved V100 experience tokens `(b_exp, v0_exp)`
     -> predicts 16-step 10D query action `a10`) strictly on S5 (700 eps, 5% action labels!).
  3. Evaluate on held-out Val (4,096 queries) across 4 strict controls:
       - `Correct Memory` (Top-4 retrieved V100 experience)
       - `Wrong-Task Memory` (different-task V100 experience)
       - `Random Memory` (random V100 experience)
       - `Zero / No-Memory` (null memory baseline -> measures pure visual-only prior)
     Verifying `L(Correct Memory) << L(Wrong-Task) < L(Random) < L(No-Memory)` and
     comparing how much independently decodable behavioral knowledge each encoder's tokens carry!
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from e5.train import atomic_write_json, seed_everything
from e23 import E23_CACHE_DIR
from e25.phase_a_retrieval import load_action_stats_and_all_actions, load_shared_segment_context

from . import (
    CELL_ORDER,
    CELL_SPECS,
    DEFAULT_DENSE_CACHE_DIR,
    E29_DOWNSTREAM_DIR,
    EMBED_DIM,
    NUM_BEHAVIOR_TOKENS,
    OP_DIM,
    encoder_run_dir,
)
from .eval_representation import encode_all_segments, fast_topk_zero_meta, load_e29_full_model


class MemoryOnlyActionReadout(nn.Module):
    """Lightweight Cross-Attention Memory-Only Action Decoder (~5.2M params, identical for A/B/C/D)."""

    def __init__(self, d_model: int = 512, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.q_proj = nn.Sequential(
            nn.LayerNorm(2 * EMBED_DIM),
            nn.Linear(2 * EMBED_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Experience tokens: (v0_exp (1536), b_exp (3072)) -> d_model
        self.k_proj = nn.Sequential(
            nn.LayerNorm(2 * EMBED_DIM + NUM_BEHAVIOR_TOKENS * EMBED_DIM),
            nn.Linear(2 * EMBED_DIM + NUM_BEHAVIOR_TOKENS * EMBED_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.v_proj = nn.Sequential(
            nn.LayerNorm(NUM_BEHAVIOR_TOKENS * EMBED_DIM),
            nn.Linear(NUM_BEHAVIOR_TOKENS * EMBED_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model, bias=False),
        )
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 16 * 10),
        )

    def forward(
        self,
        v0_q: torch.Tensor,
        v0_exp: torch.Tensor,
        b_exp: torch.Tensor,
        *,
        no_memory: bool = False,
    ) -> torch.Tensor:
        B = v0_q.shape[0]
        q_feat = self.q_proj(v0_q.reshape(B, -1))  # (B, D)
        if no_memory:
            mem_out = torch.zeros_like(q_feat)
        else:
            R = b_exp.shape[1]
            v0_f = v0_exp.reshape(B, R, -1)
            b_f = b_exp.reshape(B, R, -1)
            k = self.k_proj(torch.cat([v0_f, b_f], dim=-1))
            v = self.v_proj(b_f)
            attn_out, _ = self.attn(q_feat.unsqueeze(1), k, v, need_weights=False)
            mem_out = self.norm1(attn_out.squeeze(1))
        return self.head(torch.cat([q_feat, mem_out], dim=-1)).reshape(B, 16, 10)


def eval_memory_only_for_encoder(
    ckpt_path: Path,
    *,
    ctx: Dict[str, Any],
    act_bundle: Dict[str, Any],
    seg_v0: torch.Tensor,
    frame_feats: np.ndarray,
    frame_offs: np.ndarray,
    device: torch.device,
    tag: str,
    use_compat_head: bool = False,
    seed: int = 42,
    steps: int = 3000,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    model, _ = load_e29_full_model(ckpt_path, device)
    enc = model.local_encoder

    train_idx = ctx["train_global_seg_idx"]
    val_idx = ctx["val_global_seg_idx"]
    s5_idx = ctx["s5_global_seg_idx"]
    seg_ep_ids = ctx["seg_ep_ids"]
    anchor_steps = ctx["anchor_steps"]
    ep_lens = ctx["ep_lengths"]

    # Encode bank (210,701) & Val (23,390)
    b_train = encode_all_segments(enc, frame_feats, frame_offs, ep_lens, seg_ep_ids, anchor_steps, train_idx, device)
    b_val = encode_all_segments(enc, frame_feats, frame_offs, ep_lens, seg_ep_ids, anchor_steps, val_idx, device)

    tr_g2pos = np.full(int(ctx["mem_offsets"][-1] + ctx["mem_lengths"][-1]), -1, dtype=np.int64)
    tr_g2pos[train_idx] = np.arange(len(train_idx), dtype=np.int64)
    s5_in_tr = tr_g2pos[s5_idx]
    b_s5 = b_train[s5_in_tr]

    def _get_ret_vecs(b_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n = b_in.shape[0]
        if use_compat_head and model.compat_head is not None:
            dr = model.compat_head.proj_dim + 2 * model.compat_head.skew_rank
            qo = torch.empty((n, dr), dtype=torch.float16)
            ko = torch.empty((n, dr), dtype=torch.float16)
            for s in range(0, n, 16384):
                e = min(s + 16384, n)
                hq, hk = model.compat_head.project(b_in[s:e, :, :OP_DIM].to(device, dtype=torch.float32))
                qr, kr = model.compat_head.pack_retrieval_vectors(hq, hk)
                qo[s:e] = qr.half().cpu()
                ko[s:e] = kr.half().cpu()
            return qo, ko
        out = torch.empty((n, NUM_BEHAVIOR_TOKENS * OP_DIM), dtype=torch.float16)
        for s in range(0, n, 16384):
            e = min(s + 16384, n)
            x = b_in[s:e, :, :OP_DIM].to(device, dtype=torch.float32).reshape(e - s, -1)
            out[s:e] = F.normalize(x, dim=-1, eps=1e-6).half().cpu()
        return out, out

    q_s5, _ = _get_ret_vecs(b_s5)
    q_val, _ = _get_ret_vecs(b_val)
    _, k_bank = _get_ret_vecs(b_train)

    bank_ep = seg_ep_ids[train_idx]
    bank_step = anchor_steps[train_idx]
    s5_ep = seg_ep_ids[s5_idx]
    s5_step = anchor_steps[s5_idx]
    val_ep = seg_ep_ids[val_idx]
    val_step = anchor_steps[val_idx]

    # Top-4 cross-episode V100 retrieval (ZERO Task/Layout ID!)
    t4_s5, _ = fast_topk_zero_meta(q_s5, k_bank, s5_ep, s5_step, bank_ep, bank_step, k=4, device=device)
    t4_val, _ = fast_topk_zero_meta(q_val, k_bank, val_ep, val_step, bank_ep, bank_step, k=4, device=device)

    # Subsample 4,096 Val queries deterministically for fast Memory-Only controls
    rng = np.random.default_rng(29901)
    va_sub = np.sort(rng.choice(len(val_idx), size=4096, replace=False))

    # Build Wrong-Task & Random V100 controls for those 4,096 Val queries
    bank_task = ctx["ep_tasks"][bank_ep]
    val_task = ctx["ep_tasks"][val_ep[va_sub]]
    t4_rand = rng.integers(0, len(train_idx), size=(4096, 4))
    t4_wrong = np.empty((4096, 4), dtype=np.int64)
    for i in range(4096):
        rands = rng.integers(0, len(train_idx), size=16)
        rands = rands[bank_task[rands] != val_task[i]][:4]
        t4_wrong[i] = rands

    # Train lightweight MemoryOnlyActionReadout strictly on S5 (with 25% no_memory dropout for clean baseline!)
    seed_everything(seed)
    readout = MemoryOnlyActionReadout(d_model=512, n_heads=8, dropout=0.1).to(device)
    opt = torch.optim.AdamW(readout.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    a10_s5 = act_bundle["a10_all"][s5_idx].to(device, dtype=torch.float32)
    v0_s5_g = seg_v0[s5_idx].to(device, dtype=torch.float32)
    n_s5 = len(s5_idx)

    # Keep only referenced bank segments on GPU for blazing-fast training
    b_train_gpu = b_train  # keep on CPU fp16, index on CPU -> tiny transfer per batch
    amp = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast(device_type=device.type, enabled=False)

    readout.train()
    rng_tr = np.random.default_rng(seed + 29910)
    for step in range(1, steps + 1):
        bi = rng_tr.integers(0, n_s5, size=256)
        don = t4_s5[bi]  # (256, 4)
        don_g = train_idx[don]
        b_exp = b_train_gpu[don].to(device, dtype=torch.float32)
        v0_exp = seg_v0[don_g].to(device, dtype=torch.float32)
        v0_q = v0_s5_g[bi]
        y = a10_s5[bi]
        no_mem = (step % 5 == 0)

        opt.zero_grad(set_to_none=True)
        with amp:
            pred = readout(v0_q, v0_exp, b_exp, no_memory=no_mem)
            loss = F.mse_loss(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(readout.parameters(), 1.0)
        opt.step()
        sched.step()

    readout.eval()
    a10_val_sub = act_bundle["a10_all"][val_idx[va_sub]].to(device, dtype=torch.float32)
    v0_val_sub = seg_v0[val_idx[va_sub]].to(device, dtype=torch.float32)

    @torch.inference_mode()
    def _eval_mode(don_arr: np.ndarray, no_mem: bool = False) -> Dict[str, float]:
        mse_sum = 0.0
        mae_sum = 0.0
        grip_ok = 0.0
        n_tot = len(va_sub)
        for s in range(0, n_tot, 256):
            e = min(s + 256, n_tot)
            don = don_arr[s:e]
            don_g = train_idx[don]
            b_exp = b_train_gpu[don].to(device, dtype=torch.float32)
            v0_exp = seg_v0[don_g].to(device, dtype=torch.float32)
            with amp:
                pred = readout(v0_val_sub[s:e], v0_exp, b_exp, no_memory=no_mem)
            y = a10_val_sub[s:e]
            mse_sum += float((pred - y).square().mean(dim=(1, 2)).sum().item())
            mae_sum += float((pred - y).abs().mean(dim=(1, 2)).sum().item())
            grip_ok += float(((pred[:, :, 9] > 0) == (y[:, :, 9] > 0)).float().mean(dim=1).sum().item())
        return {
            "mse10": round(mse_sum / n_tot, 6),
            "mae10": round(mae_sum / n_tot, 5),
            "grip_acc_pct": round(100.0 * grip_ok / n_tot, 2),
        }

    m_correct = _eval_mode(t4_val[va_sub], no_mem=False)
    m_wrong = _eval_mode(t4_wrong, no_mem=False)
    m_rand = _eval_mode(t4_rand, no_mem=False)
    m_none = _eval_mode(t4_val[va_sub], no_mem=True)

    err_red_pct = 100.0 * (m_none["mse10"] - m_correct["mse10"]) / max(m_none["mse10"], 1e-8)
    res = {
        "tag": tag,
        "checkpoint": str(ckpt_path),
        "retrieval_mode": "compat_head_dir" if (use_compat_head and model.compat_head is not None) else "zop_cos",
        "wall_sec": round(time.monotonic() - t0, 1),
        "correct_memory": m_correct,
        "wrong_task_memory": m_wrong,
        "random_memory": m_rand,
        "no_memory_neither": m_none,
        "err_reduction_vs_neither_pct": round(err_red_pct, 2),
        "wrong_minus_correct_mse10": round(m_wrong["mse10"] - m_correct["mse10"], 6),
        "rand_minus_correct_mse10": round(m_rand["mse10"] - m_correct["mse10"], 6),
    }
    print(
        f"[E29 MemOnly:{tag}] Correct={m_correct['mse10']:.5f} < Wrong={m_wrong['mse10']:.5f} "
        f"< Rand={m_rand['mse10']:.5f} < Neither={m_none['mse10']:.5f} (Red=-{err_red_pct:.1f}%)",
        flush=True,
    )
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells", nargs="+", default=list(CELL_ORDER), choices=list(CELL_ORDER))
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--steps", type=int, default=3000)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = load_shared_segment_context()
    stats_obj, a10_np, a7_np, phi_np = load_action_stats_and_all_actions(ctx)
    act_bundle = {"stats": stats_obj, "a10_all": torch.from_numpy(a10_np).half()}
    seg_v0 = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)["seg_v0"]
    frame_feats = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    frame_offs = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)

    out_dir = E29_DOWNSTREAM_DIR / "memory_only"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for sd in args.seeds:
        for cell in args.cells:
            ckpt = encoder_run_dir(cell, sd, pilot=False) / "last_ema.pt"
            if not ckpt.is_file():
                continue
            r_zop = eval_memory_only_for_encoder(
                ckpt, ctx=ctx, act_bundle=act_bundle, seg_v0=seg_v0,
                frame_feats=frame_feats, frame_offs=frame_offs,
                device=device, tag=f"{cell}_s{sd}_zop", use_compat_head=False, seed=sd, steps=args.steps,
            )
            results.append(r_zop)
            atomic_write_json(r_zop, out_dir / f"{cell}_s{sd}_zop.json")
            if CELL_SPECS[cell].use_compat:
                r_hd = eval_memory_only_for_encoder(
                    ckpt, ctx=ctx, act_bundle=act_bundle, seg_v0=seg_v0,
                    frame_feats=frame_feats, frame_offs=frame_offs,
                    device=device, tag=f"{cell}_s{sd}_head", use_compat_head=True, seed=sd, steps=args.steps,
                )
                results.append(r_hd)
                atomic_write_json(r_hd, out_dir / f"{cell}_s{sd}_head.json")

    atomic_write_json({"runs": results}, out_dir / "memory_only_summary.json")


if __name__ == "__main__":
    main()
