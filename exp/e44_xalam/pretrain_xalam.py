#!/usr/bin/env python3
"""E44 Minimal Pretraining: Cross-Demo Algebraic Operators with TC-SIGReg (`pretrain_xalam.py`).

100% Unlabeled 3-Dataset Pretraining (Goal Chain + Spatial Combination + RLBench-18 = 21,885 eps;
ZERO actions, ZERO task labels, ZERO layout IDs, ZERO vision backbone re-extraction).

Two Strictly Matched Arms (seed=42, 16K steps, BF16 forward + FP32 loss, B=64 episodes, L=12..16):
  - Arm 1 (`--arm single`, `e44_alam_single`):
      Single-Video Algebraic Baseline (self residual transport + L_alg + TC-SIGReg).
  - Arm 2 (`--arm cross`, `e44_xalam_cross`):
      Cross-Demo Soft Operator Borrowing (top-K=16 cross-episode softmax borrowing at tau=0.1,
      counterfactual margin L_cf with margin=0.1 from lower-similarity half + self transport
      + L_alg + TC-SIGReg).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e9.stage1_local_model import LocalBehaviorEncoder
from e20 import BEHAVIOR_STRIDE, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, NUM_HEADS
from e34 import (
    E5_CACHE_DIR,
    E9_DENSE_CACHE_DIR,
    E30_COMBO_CACHE_DIR,
    OP_DIM,
)
from e34.build_multidata_cache import RLBENCH_TRAIN1800_DIR

from e44_xalam import E34_D_CKPT, ensure_dirs
from e44_xalam.xalam_encoder import XalamOperatorModule


def sigreg_loss(
    Z: torch.Tensor,
    num_slices: int = 512,
    num_knots: int = 17,
    t_max: float = 3.0,
) -> torch.Tensor:
    """FP32 Sliced Epps-Pulley Gaussian Regularizer (integration along dim=-1)."""
    Z = Z.float()
    N, D = Z.shape
    t = torch.linspace(0.2, t_max, num_knots, device=Z.device, dtype=torch.float32)  # (K,)
    U = F.normalize(
        torch.randn(D, num_slices, device=Z.device, dtype=torch.float32), dim=0
    )  # (D, M)
    H = Z @ U  # (N, M)
    angles = H.unsqueeze(-1) * t  # (N, M, K)
    c_emp = torch.cos(angles).mean(dim=0)  # (M, K)
    s_emp = torch.sin(angles).mean(dim=0)  # (M, K)
    phi_0 = torch.exp(-0.5 * t.square()).unsqueeze(0)  # (1, K)
    integrand = ((c_emp - phi_0).square() + s_emp.square()) * phi_0 * N  # (M, K)
    return torch.trapezoid(integrand, t, dim=-1).mean()


class PrecomputedLocalOpBank:
    """GPU-resident bank of train-only episode local operator tokens h_t = b_loc[..., :384] (fp16)."""

    def __init__(
        self,
        name: str,
        dataset_id: int,
        episodes_json: Path,
        frame_features_npy: Path,
        frame_offsets_npy: Path,
        ep_lengths_npy: Path,
        local_encoder: LocalBehaviorEncoder,
        device: torch.device,
        stride: int = BEHAVIOR_STRIDE,
        min_segments: int = 3,
    ):
        t0 = time.monotonic()
        self.name = name
        self.dataset_id = int(dataset_id)
        self.device = device

        eps = json.loads(episodes_json.read_text())
        ff = np.load(frame_features_npy, mmap_mode="r")
        fo = np.load(frame_offsets_npy, allow_pickle=False).astype(np.int64)
        el = np.load(ep_lengths_npy, allow_pickle=False).astype(np.int32)

        train_eps = [i for i, e in enumerate(eps) if e["fold"] == "train"]
        a_ep_l: List[np.ndarray] = []
        a_st_l: List[np.ndarray] = []
        ep_off_l: List[int] = []
        ep_len_l: List[int] = []
        cur = 0
        skipped_short = 0
        for ei in train_eps:
            T = int(el[ei])
            sts = np.arange(0, T, int(stride), dtype=np.int32)
            if len(sts) < int(min_segments):
                skipped_short += 1
                continue
            ep_off_l.append(cur)
            ep_len_l.append(len(sts))
            a_ep_l.append(np.full(len(sts), ei, dtype=np.int64))
            a_st_l.append(sts)
            cur += len(sts)

        self.ep_offsets = np.asarray(ep_off_l, dtype=np.int64)
        self.ep_lens = np.asarray(ep_len_l, dtype=np.int32)
        self.num_episodes = len(ep_off_l)
        all_eps = np.concatenate(a_ep_l)
        all_sts = np.concatenate(a_st_l)
        N = len(all_eps)

        h_gpu = torch.empty((N, NUM_BEHAVIOR_TOKENS, OP_DIM), dtype=torch.float16, device=device)
        clip_offs = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)
        bs = 1024
        local_encoder.eval()
        with torch.no_grad():
            for s in range(0, N, bs):
                e = min(s + bs, N)
                b_ep = all_eps[s:e]
                b_st = all_sts[s:e]
                b_T = el[b_ep]
                b_fo = fo[b_ep]
                fr = b_st[:, None] + clip_offs[None, :]
                pad = fr >= b_T[:, None]
                fr_safe = np.minimum(fr, (b_T - 1)[:, None])
                flat_idx = (b_fo[:, None] + fr_safe).reshape(-1)
                clips_np = np.array(ff[flat_idx], dtype=np.float16).reshape(
                    e - s, LOCAL_WINDOW_LEN, 2, EMBED_DIM
                )
                clips_t = torch.from_numpy(clips_np).to(device, non_blocking=True)
                pad_t = torch.from_numpy(pad).to(device, non_blocking=True)
                clips_t = clips_t.masked_fill(pad_t[:, :, None, None], 0.0)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=(device.type == "cuda"),
                ):
                    b_out = local_encoder(clips_t.float(), clip_pad_mask=pad_t)
                h_gpu[s:e] = b_out[:, :, :OP_DIM].half()

        self.h_loc = h_gpu
        print(
            f"[XalamBank:{name}] {self.num_episodes:,} train eps ({N:,} stride-{stride} segs, "
            f"skipped_short={skipped_short}) in {time.monotonic() - t0:.1f}s "
            f"({h_gpu.nbytes / 1e9:.2f} GB VRAM)",
            flush=True,
        )


def _enumerate_valid_triplets(L: int) -> np.ndarray:
    """Return all ordered triplets (a, b, c) with 0 <= a < b < c < L and b-a, c-b in {1, 2}."""
    out: List[Tuple[int, int, int]] = []
    for a in range(L):
        for d1 in (1, 2):
            b = a + d1
            if b >= L:
                continue
            for d2 in (1, 2):
                c = b + d2
                if c < L:
                    out.append((a, b, c))
    return np.asarray(out, dtype=np.int64)


_TRIPLET_CACHE: Dict[int, np.ndarray] = {L: _enumerate_valid_triplets(L) for L in range(3, 33)}


def sample_batch_windows_and_triplets(
    banks: List[PrecomputedLocalOpBank],
    batch_size: int,
    step: int,
    rng: np.random.Generator,
    *,
    min_L: int = 12,
    max_L: int = 16,
    triplets_per_ep: int = 6,
    id_ratio: float = 0.10,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Sample B=64 balanced episodes across 3 datasets (window length L in [12..16]) + triplets + 10% identity pairs."""
    n_banks = len(banks)
    base_n = batch_size // n_banks
    rem = batch_size % n_banks
    counts = [base_n + (1 if ((bi + step) % n_banks) < rem else 0) for bi in range(n_banks)]
    L_cap = int(rng.integers(min_L, max_L + 1))

    h_list: List[torch.Tensor] = []
    valid_np = np.zeros((batch_size, L_cap), dtype=bool)
    win_lens = np.zeros(batch_size, dtype=np.int32)
    ds_ids = np.zeros(batch_size, dtype=np.int64)

    tr_ep_l: List[int] = []
    tr_a_l: List[int] = []
    tr_b_l: List[int] = []
    tr_c_l: List[int] = []

    b_cursor = 0
    for bi, (bank, cnt) in enumerate(zip(banks, counts)):
        ep_indices = rng.integers(0, bank.num_episodes, size=cnt)
        # Gather flat segment indices for this bank's episodes
        g_idx_np = np.zeros((cnt, L_cap), dtype=np.int64)
        for j, ei in enumerate(ep_indices):
            ei = int(ei)
            off = int(bank.ep_offsets[ei])
            M = int(bank.ep_lens[ei])
            if M > L_cap:
                st = int(rng.integers(0, M - L_cap + 1))
                Lw = L_cap
            else:
                st = 0
                Lw = M
            pos = np.arange(L_cap, dtype=np.int64)
            pos_safe = np.minimum(pos, Lw - 1)
            g_idx_np[j] = off + st + pos_safe

            row = b_cursor + j
            valid_np[row, :Lw] = True
            win_lens[row] = Lw
            ds_ids[row] = bi

            trips = _TRIPLET_CACHE[Lw]
            pick = rng.integers(0, len(trips), size=triplets_per_ep)
            for p_idx in pick:
                a, b, c = trips[p_idx]
                tr_ep_l.append(row)
                tr_a_l.append(int(a))
                tr_b_l.append(int(b))
                tr_c_l.append(int(c))

        g_idx_t = torch.from_numpy(g_idx_np).to(device, non_blocking=True)
        h_part = bank.h_loc[g_idx_t]  # (cnt, L_cap, 4, 384) fp16
        h_list.append(h_part)
        b_cursor += cnt

    h_win = torch.cat(h_list, dim=0)  # (B, L_cap, 4, 384) fp16
    valid_mask = torch.from_numpy(valid_np).to(device)
    h_win = h_win.masked_fill(~valid_mask[:, :, None, None], 0.0)

    # Sample ~10% identity pairs (a = b) across batch episodes
    n_tr = len(tr_ep_l)
    n_id = max(1, int(round(float(id_ratio) * n_tr)))
    id_ep_np = rng.integers(0, batch_size, size=n_id)
    id_a_np = np.array([int(rng.integers(0, int(win_lens[e]))) for e in id_ep_np], dtype=np.int64)

    return {
        "h_win": h_win,
        "valid_mask": valid_mask,
        "ds_ids": torch.from_numpy(ds_ids).to(device),
        "tr_ep": torch.tensor(tr_ep_l, dtype=torch.long, device=device),
        "tr_a": torch.tensor(tr_a_l, dtype=torch.long, device=device),
        "tr_b": torch.tensor(tr_b_l, dtype=torch.long, device=device),
        "tr_c": torch.tensor(tr_c_l, dtype=torch.long, device=device),
        "id_ep": torch.from_numpy(id_ep_np.astype(np.int64)).to(device),
        "id_a": torch.from_numpy(id_a_np).to(device),
    }


def run_pretraining(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E44 XALAM] Skipping completed run: {run_dir}", flush=True)
        return run_dir / "last_ema.pt"

    seed_everything(args.seed)
    t_all = time.monotonic()

    # Load strictly frozen E34-D LocalBehaviorEncoder
    init_ckpt = Path(args.init_ckpt)
    assert init_ckpt.is_file(), f"Missing frozen E34-D checkpoint: {init_ckpt}"
    pl = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    local_enc = (
        LocalBehaviorEncoder(
            embed_dim=EMBED_DIM,
            num_layers=6,
            num_heads=NUM_HEADS,
            ffn_dim=4 * EMBED_DIM,
            max_window_len=LOCAL_WINDOW_LEN,
            num_cameras=2,
            num_behavior_tokens=NUM_BEHAVIOR_TOKENS,
            dropout=0.1,
        )
        .to(device)
        .eval()
    )
    local_enc.load_state_dict(pl["local_encoder"], strict=True)
    for p in local_enc.parameters():
        p.requires_grad_(False)

    bank_chain = PrecomputedLocalOpBank(
        "chain",
        0,
        E5_CACHE_DIR / "episodes.json",
        E9_DENSE_CACHE_DIR / "frame_features.npy",
        E9_DENSE_CACHE_DIR / "frame_offsets.npy",
        E9_DENSE_CACHE_DIR / "ep_lengths.npy",
        local_enc,
        device,
    )
    bank_combo = PrecomputedLocalOpBank(
        "combination",
        1,
        E30_COMBO_CACHE_DIR / "episodes.json",
        E30_COMBO_CACHE_DIR / "frame_features.npy",
        E30_COMBO_CACHE_DIR / "frame_offsets.npy",
        E30_COMBO_CACHE_DIR / "ep_lengths.npy",
        local_enc,
        device,
    )
    bank_rlb = PrecomputedLocalOpBank(
        "rlbench",
        2,
        RLBENCH_TRAIN1800_DIR / "episodes.json",
        RLBENCH_TRAIN1800_DIR / "frame_features.npy",
        RLBENCH_TRAIN1800_DIR / "frame_offsets.npy",
        RLBENCH_TRAIN1800_DIR / "ep_lengths.npy",
        local_enc,
        device,
    )
    banks = [bank_chain, bank_combo, bank_rlb]

    xalam = XalamOperatorModule(
        state_hidden_dim=args.state_hidden_dim,
        d_model=args.d_model,
        num_layers=args.num_layers,
        nhead=8,
        ffn_dim=args.ffn_dim,
        adapter_hidden_dim=args.adapter_hidden_dim,
        dropout=args.dropout,
    ).to(device)

    n_state = sum(p.numel() for p in xalam.state_head.parameters())
    n_trans = sum(p.numel() for p in xalam.trans_head.parameters())
    n_adapter = sum(p.numel() for p in xalam.adapter.parameters())
    n_export = n_state + n_trans
    n_total = n_export + n_adapter
    print(
        f"[E44 XALAM:{args.run_tag} arm={args.arm}] "
        f"S_theta={n_state:,} E_theta={n_trans:,} (export={n_export/1e6:.3f}M) | "
        f"G_psi={n_adapter:,} | total_trainable={n_total/1e6:.3f}M",
        flush=True,
    )

    xalam_params = list(xalam.parameters())
    optimizer = torch.optim.AdamW(
        xalam_params,
        lr=args.lr,
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(0.05 * total_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = EMAModel(
        xalam_params,
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    lambda_alg = float(args.lambda_alg)
    lambda_sig = float(args.lambda_sig)
    lambda_sig_adjusted = False
    step1000_diag: Dict[str, Any] = {}

    config: Dict[str, Any] = {
        "experiment": "e44_xalam",
        "run_tag": args.run_tag,
        "arm": args.arm,
        "seed": int(args.seed),
        "init_ckpt": str(init_ckpt.resolve()),
        "uses_actions": False,
        "batch_episodes": int(args.batch_episodes),
        "min_L": int(args.min_L),
        "max_L": int(args.max_L),
        "triplets_per_ep": int(args.triplets_per_ep),
        "id_ratio": float(args.id_ratio),
        "top_k": int(args.top_k),
        "tau": float(args.tau),
        "cf_margin": float(args.cf_margin),
        "lambda_alg": lambda_alg,
        "lambda_sig_init": lambda_sig,
        "total_steps": total_steps,
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "ema_decay": float(args.ema_decay),
        "xalam_config": xalam.config_dict(),
        "params_state_head": n_state,
        "params_trans_head": n_trans,
        "params_export_total": n_export,
        "params_adapter": n_adapter,
        "params_trainable_total": n_total,
    }
    atomic_write_json(config, run_dir / "config.json")

    rng = np.random.default_rng(args.seed + 4400)
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast(device_type="cpu", enabled=False)
    )

    acc_keys = (
        "total",
        "trans",
        "self",
        "err_pos",
        "err_neg",
        "cf",
        "dd",
        "alg",
        "rev",
        "add",
        "sig",
        "e_std",
        "r_std",
        "rel_rev",
        "rel_add",
    )
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    history: List[Dict[str, Any]] = []
    t_train = time.monotonic()
    wt0 = time.monotonic()

    for step in range(1, total_steps + 1):
        xalam.train()
        batch = sample_batch_windows_and_triplets(
            banks,
            args.batch_episodes,
            step,
            rng,
            min_L=args.min_L,
            max_L=args.max_L,
            triplets_per_ep=args.triplets_per_ep,
            id_ratio=args.id_ratio,
            device=device,
        )
        h_win = batch["h_win"].float()  # (B, L_cap, 4, 384)
        valid_mask = batch["valid_mask"]  # (B, L_cap)
        tr_ep = batch["tr_ep"]
        tr_a = batch["tr_a"]
        tr_b = batch["tr_b"]
        tr_c = batch["tr_c"]
        id_ep = batch["id_ep"]
        id_a = batch["id_a"]

        # Valid 1-step adjacent pairs (t, t+1) for TC-SIGReg
        adj_mask = valid_mask[:, :-1] & valid_mask[:, 1:]  # (B, L_cap - 1)
        h_u_src = h_win[:, :-1][adj_mask]  # (N_unit, 4, 384)
        h_u_dst = h_win[:, 1:][adj_mask]  # (N_unit, 4, 384)

        h_a = h_win[tr_ep, tr_a]  # (N_tr, 4, 384)
        h_b = h_win[tr_ep, tr_b]
        h_c = h_win[tr_ep, tr_c]
        h_id = h_win[id_ep, id_a]  # (N_id, 4, 384)

        n_u = h_u_src.shape[0]
        n_tr = h_a.shape[0]
        n_id = h_id.shape[0]

        # Fuse all pairwise E_theta queries into a single batched BF16 forward pass
        h_src_cat = torch.cat([h_u_src, h_a, h_b, h_b, h_a, h_id], dim=0)
        h_dst_cat = torch.cat([h_u_dst, h_b, h_a, h_c, h_c, h_id], dim=0)

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            s_win = xalam.state_head(h_win)  # (B, L_cap, 2, 384)
            e_all = xalam.trans_head(h_src_cat, h_dst_cat)  # (N_all, 2, 384)

        # Strictly FP32 for SIGReg and all losses
        s_win_f = s_win.float().reshape(h_win.shape[0], h_win.shape[1], -1)  # (B, L_cap, 768)
        e_all_f = e_all.float().reshape(-1, 768)

        e_unit, e_ab, e_ba, e_bc, e_ac, e_id = torch.split(
            e_all_f, [n_u, n_tr, n_tr, n_tr, n_tr, n_id], dim=0
        )

        # 1. Temporally Centered SIGReg (unit-scale quantities ONLY)
        valid_f = valid_mask.float().unsqueeze(-1)
        s_ep_mean = (s_win_f * valid_f).sum(dim=1, keepdim=True) / valid_f.sum(
            dim=1, keepdim=True
        ).clamp_min(1.0)
        r_valid = (s_win_f - s_ep_mean)[valid_mask]  # (N_valid_s, 768)
        L_sig = 0.5 * (
            sigreg_loss(r_valid, num_slices=args.sigreg_slices)
            + sigreg_loss(e_unit, num_slices=args.sigreg_slices)
        )

        # 2. Multi-Scale Algebraic Consistency (L_rev + L_add)
        rev_err_real = e_ab + e_ba
        rev_err_id = e_id + e_id  # a = b -> E(a,a) + E(a,a) = 2*E(a,a)
        L_rev = torch.cat([rev_err_real, rev_err_id], dim=0).square().mean()

        add_err_real = e_ac - (e_ab + e_bc)
        add_err_id = -e_id  # E(a,c) - (E(a,a) + E(a,c)) = -E(a,a)
        L_add = torch.cat([add_err_real, add_err_id], dim=0).square().mean()
        L_alg = L_rev + L_add

        # 3. Residual State Transport (Arm 1 single vs Arm 2 cross)
        s_a_tr = s_win_f[tr_ep, tr_a]  # (N_tr, 768)
        s_b_tr = s_win_f[tr_ep, tr_b]
        s_id = s_win_f[id_ep, id_a]  # (N_id, 768)

        s_a_self = torch.cat([s_a_tr, s_id], dim=0)
        s_b_self = torch.cat([s_b_tr, s_id], dim=0)
        e_self = torch.cat([e_ab, e_id], dim=0)

        with amp_ctx:
            delta_self = xalam.adapter(s_a_self, e_self)
        s_hat_self = s_a_self + delta_self.float()
        L_self = F.mse_loss(s_hat_self, s_b_self)

        if args.arm == "single":
            L_trans = L_self
            L_cf = torch.zeros((), device=device, dtype=torch.float32)
            err_pos_val = float(L_self.detach().item())
            err_neg_val = 0.0
            dd_val = 0.0
        else:
            # Cross-demo soft operator borrowing on non-identity transitions (ep_j != ep_i)
            e_norm = F.normalize(e_ab, dim=-1, eps=1e-6)
            S = (e_norm @ e_norm.T) / float(args.tau)  # (N_tr, N_tr)
            same_ep = tr_ep[:, None] == tr_ep[None, :]
            S_pos = S.masked_fill(same_ep, float("-inf"))
            k_eff = min(int(args.top_k), n_tr - int(args.triplets_per_ep))
            top_vals, top_idx = torch.topk(S_pos, k=k_eff, dim=-1)
            w = torch.softmax(top_vals, dim=-1)  # (N_tr, K)
            e_borrow = torch.einsum("nk,nkd->nd", w, e_ab[top_idx])  # (N_tr, 768)

            # Mismatched cross-episode negative from lower-similarity half (strictly ep_j != ep_i)
            S_neg_search = S.masked_fill(same_ep, float("inf"))
            n_cross_min = n_tr - int(args.triplets_per_ep)
            half_k = max(1, n_cross_min // 2)
            _, low_half_idx = torch.topk(S_neg_search, k=half_k, dim=-1, largest=False)
            rand_col = torch.randint(0, half_k, (n_tr,), device=device)
            neg_idx = low_half_idx[torch.arange(n_tr, device=device), rand_col]
            if step == 1:
                assert bool((tr_ep[neg_idx] != tr_ep).all().item()), "Negative matched same episode!"
            e_neg = e_ab[neg_idx].detach()

            with amp_ctx:
                delta_cross = xalam.adapter(s_a_tr, e_borrow)
                delta_neg = xalam.adapter(s_a_tr, e_neg)
            s_hat_cross = s_a_tr + delta_cross.float()
            s_hat_neg = s_a_tr + delta_neg.float()

            err_pos = (s_hat_cross - s_b_tr).square().mean(dim=-1)  # (N_tr,)
            err_neg = (s_hat_neg - s_b_tr).square().mean(dim=-1)  # (N_tr,)
            L_cf = F.relu(float(args.cf_margin) + err_pos - err_neg).mean()
            L_trans = 0.5 * L_self + 0.5 * err_pos.mean() + 0.5 * L_cf

            err_pos_val = float(err_pos.detach().mean().item())
            err_neg_val = float(err_neg.detach().mean().item())
            dd_val = err_neg_val / max(err_pos_val, 1e-8)

        L_total = L_trans + lambda_alg * L_alg + lambda_sig * L_sig
        if not torch.isfinite(L_total):
            raise RuntimeError(f"Non-finite loss at step {step}: {L_total.item()}")

        L_total.backward()
        torch.nn.utils.clip_grad_norm_(xalam_params, args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(xalam_params)

        with torch.no_grad():
            e_std = float(e_unit.std().item())
            r_std = float(r_valid.std().item())
            rel_rev = float(
                (rev_err_real.norm(dim=-1) / (e_ab.norm(dim=-1) + 1e-6)).mean().item()
            )
            rel_add = float(
                (add_err_real.norm(dim=-1) / (e_ac.norm(dim=-1) + 1e-6)).mean().item()
            )

        acc["total"] += float(L_total.item())
        acc["trans"] += float(L_trans.item())
        acc["self"] += float(L_self.item())
        acc["err_pos"] += err_pos_val
        acc["err_neg"] += err_neg_val
        acc["cf"] += float(L_cf.item())
        acc["dd"] += dd_val
        acc["alg"] += float(L_alg.item())
        acc["rev"] += float(L_rev.item())
        acc["add"] += float(L_add.item())
        acc["sig"] += float(L_sig.item())
        acc["e_std"] += e_std
        acc["r_std"] += r_std
        acc["rel_rev"] += rel_rev
        acc["rel_add"] += rel_add
        acc_n += 1

        # Step-1,000 mandatory std(e_unit) check & single lambda_sig adjustment if outside [0.3, 2.0]
        if step == 1000 and not lambda_sig_adjusted:
            mean_e_std = acc["e_std"] / max(acc_n, 1)
            old_lsig = lambda_sig
            action = "kept"
            if e_std < 0.3 or e_std > 2.0:
                lambda_sig = lambda_sig * 2.5
                lambda_sig_adjusted = True
                action = f"increased {old_lsig:.4f} -> {lambda_sig:.4f}"
            step1000_diag = {
                "step": 1000,
                "e_unit_std_step1000": round(e_std, 4),
                "e_unit_std_window_mean": round(mean_e_std, 4),
                "r_t_std_step1000": round(r_std, 4),
                "lambda_sig_before": old_lsig,
                "lambda_sig_after": lambda_sig,
                "action": action,
            }
            config["step1000_sigreg_check"] = step1000_diag
            config["lambda_sig_final"] = lambda_sig
            atomic_write_json(config, run_dir / "config.json")
            print(
                f"[E44 XALAM:{args.run_tag} STEP-1000 CHECK] "
                f"std(e_unit)={e_std:.4f} (win={mean_e_std:.4f}, target 0.8..1.2), "
                f"std(r_t)={r_std:.4f} -> lambda_sig {action}",
                flush=True,
            )

        if step % args.log_every == 0 or step == 1000 or step == total_steps:
            dt = time.monotonic() - wt0
            d = max(acc_n, 1)
            tr_m = {k: round(v / d, 5) for k, v in acc.items()}
            rec = {
                "step": step,
                "elapsed_sec": round(time.monotonic() - t_train, 1),
                "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
                "lambda_sig": lambda_sig,
                "train": tr_m,
            }
            history.append(rec)
            atomic_write_json(
                {"config": config, "step1000_check": step1000_diag, "history": history},
                run_dir / "metrics.json",
            )
            print(
                f"[XALAM:{args.run_tag} {step:5d}/{total_steps}] "
                f"tot={tr_m['total']:.4f} tr={tr_m['trans']:.4f} self={tr_m['self']:.4f} "
                f"pos={tr_m['err_pos']:.4f} neg={tr_m['err_neg']:.4f} DD={tr_m['dd']:.2f} "
                f"alg={tr_m['alg']:.4f} (rRev={tr_m['rel_rev']:.3f} rAdd={tr_m['rel_add']:.3f}) "
                f"sig={tr_m['sig']:.3f} std(e)={tr_m['e_std']:.3f} std(r)={tr_m['r_std']:.3f} | "
                f"{rec['steps_per_sec']:.1f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            for k in acc:
                acc[k] = 0.0
            acc_n = 0

        if step == total_steps // 2 or step == total_steps:
            ema.store(xalam_params)
            ema.copy_to(xalam_params)
            payload = {
                "stage": f"e44_xalam_{args.run_tag}_s{args.seed}",
                "step": step,
                "arm": args.arm,
                "local_encoder": {k: v.detach().cpu() for k, v in local_enc.state_dict().items()},
                "xalam": {k: v.detach().cpu() for k, v in xalam.state_dict().items()},
                "xalam_config": xalam.config_dict(),
                "config": config,
            }
            fname = "last_ema.pt" if step == total_steps else f"ema_step_{step}.pt"
            atomic_torch_save(payload, run_dir / fname)
            ema.restore(xalam_params)

    print(
        f"[E44 XALAM DONE] {args.run_tag} -> {run_dir / 'last_ema.pt'} "
        f"in {time.monotonic() - t_all:.1f}s",
        flush=True,
    )
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", type=str, required=True, choices=("single", "cross"))
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, default=E34_D_CKPT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-episodes", type=int, default=64)
    p.add_argument("--min-L", type=int, default=12)
    p.add_argument("--max-L", type=int, default=16)
    p.add_argument("--triplets-per-ep", type=int, default=6)
    p.add_argument("--id-ratio", type=float, default=0.10)
    p.add_argument("--top-k", type=int, default=16)
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--cf-margin", type=float, default=0.1)
    p.add_argument("--lambda-alg", type=float, default=0.5)
    p.add_argument("--lambda-sig", type=float, default=0.02)
    p.add_argument("--sigreg-slices", type=int, default=512)
    p.add_argument("--state-hidden-dim", type=int, default=640)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--ffn-dim", type=int, default=1536)
    p.add_argument("--adapter-hidden-dim", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--total-steps", type=int, default=16000)
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--clip-grad-norm", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_pretraining(parse_args())
