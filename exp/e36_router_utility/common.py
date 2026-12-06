"""Shared frozen-model loading, exact Router forward, exact Predictor utility engine, and stats."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import kendalltau, rankdata, spearmanr

from e16.video_relations import compute_clip_state_change_targets
from e34.eval_repr_multidata import _classify_kinematic_stage_and_grip
from e35.eval_donor_necessity import _load_e35_full_model, load_heldout_clips_for_donor_audit

from . import (
    CACHE_DIR,
    DATASETS,
    DEFAULT_N_PER_DS,
    DEFAULT_SAMPLE_SEED,
    E36_FINAL_CKPT,
    OP_DIM,
    ensure_dirs,
)


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def load_frozen_e36(device: torch.device, ckpt_path: Path = E36_FINAL_CKPT):
    """Load E36 final checkpoint strictly frozen (`eval()`, `requires_grad=False`)."""
    assert ckpt_path.is_file(), f"Missing E36 checkpoint: {ckpt_path}"
    model, pl = _load_e35_full_model(ckpt_path, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    assert not any(p.requires_grad for p in model.parameters()), "E36 model must be 100% frozen!"
    assert model.reuse_module is not None, "E36 model must have reuse_module!"
    return model, pl


def gini_coeff(x: np.ndarray) -> float:
    arr = np.sort(np.asarray(x, dtype=np.float64).clip(min=0.0))
    n = len(arr)
    s = float(arr.sum())
    if n == 0 or s <= 1e-12:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * arr) / (n * s)) - (n + 1.0) / n)


def effective_rank(x: np.ndarray) -> float:
    xc = np.asarray(x, dtype=np.float64)
    xc = xc - xc.mean(axis=0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    p = (s * s) / max(float((s * s).sum()), 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


@torch.inference_mode()
def extract_and_cache_pool(
    device: torch.device,
    *,
    n_per_ds: int = DEFAULT_N_PER_DS,
    seed: int = DEFAULT_SAMPLE_SEED,
    force: bool = False,
) -> Path:
    """Encode 3x512=1,536 held-out clips with frozen E36 encoder and cache inputs + targets."""
    ensure_dirs()
    cache_path = CACHE_DIR / f"pooled_{n_per_ds}x3_s{seed}.npz"
    if (not force) and cache_path.is_file():
        return cache_path

    t0 = time.monotonic()
    print(f"[Pool] Loading frozen E36 from {E36_FINAL_CKPT} ...", flush=True)
    model, pl = load_frozen_e36(device)
    enc = model.local_encoder

    print(f"[Pool] Loading held-out Val/Test clips (n_per_ds={n_per_ds}, seed={seed}) ...", flush=True)
    raw_ds = load_heldout_clips_for_donor_audit(n_per_ds=n_per_ds, seed=seed)

    z_list, v0_list, dv_list, sv_list = [], [], [], []
    ep_list, ds_list, a7_list, st_list, grip_list = [], [], [], [], []

    for ds_idx, ds_name in enumerate(DATASETS):
        raw = raw_ds[ds_name]
        rgb_t = torch.from_numpy(raw["clip_rgb"]).to(device=device, dtype=torch.float32)
        pad_t = torch.from_numpy(raw["clip_pad"]).to(device=device, dtype=torch.bool)
        N = len(rgb_t)

        z_parts = []
        for s in range(0, N, 256):
            e = min(s + 256, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b = enc(rgb_t[s:e], clip_pad_mask=pad_t[s:e])
            z_parts.append(b[:, :, :OP_DIM].float().reshape(e - s, -1).cpu())
        z_op = torch.cat(z_parts, dim=0).numpy().astype(np.float32)

        tg = compute_clip_state_change_targets(rgb_t, pad_t, None)
        v0 = tg["v0"].float().cpu().numpy().astype(np.float32)
        dv_tgt = tg["delta_v_seg"].float().cpu().numpy().astype(np.float32)
        seg_valid = tg["seg_valid"].float().cpu().numpy().astype(np.float32)

        # Offset ep_ids per dataset to prevent cross-dataset episode ID collision
        ep_ids = np.asarray(raw["ep_id"], dtype=np.int64) + ds_idx * 100_000
        ds_ids = np.full((N,), ds_idx, dtype=np.int64)

        # Post-hoc offline behavioral labels (NEVER fed to Router!):
        # Align LIBERO gripper sign (-a7[:, :, 6]) so +1=open, -1=closed across all 3 datasets!
        a7_phys = np.asarray(raw["a7_seq"], dtype=np.float32).copy()
        if ds_name in ("chain", "combination"):
            a7_phys[:, :, 6] = -a7_phys[:, :, 6]
        gbin, _, mst_u = _classify_kinematic_stage_and_grip(a7_phys[:, :, :3], a7_phys[:, :, 6])

        z_list.append(z_op)
        v0_list.append(v0)
        dv_list.append(dv_tgt)
        sv_list.append(seg_valid)
        ep_list.append(ep_ids)
        ds_list.append(ds_ids)
        a7_list.append(a7_phys)
        st_list.append(mst_u.astype(np.int64))
        grip_list.append(gbin.astype(np.int64))

    pack = {
        "z_op": np.concatenate(z_list, axis=0),          # (N, 1536)
        "v0": np.concatenate(v0_list, axis=0),            # (N, 2, 768)
        "dv_tgt": np.concatenate(dv_list, axis=0),        # (N, 4, 2, 768)
        "seg_valid": np.concatenate(sv_list, axis=0),     # (N, 4)
        "ep_ids": np.concatenate(ep_list, axis=0),        # (N,)
        "ds_ids": np.concatenate(ds_list, axis=0),        # (N,)
        "a7_phys": np.concatenate(a7_list, axis=0),       # (N, 16, 7) physical-sign-aligned
        "manip_stage_u": np.concatenate(st_list, axis=0), # (N,) unified 6-class stage
        "grip_bin": np.concatenate(grip_list, axis=0),    # (N,) 0=closed, 1=open
        "ckpt_step": np.array([int(pl.get("step", -1))], dtype=np.int64),
    }
    tmp = cache_path.with_suffix(".tmp.npz")
    np.savez(tmp, **pack)
    tmp.replace(cache_path)
    print(
        f"[Pool] Saved {cache_path} | N={len(pack['z_op'])} "
        f"(uniq eps: {[len(np.unique(e)) for e in ep_list]}) in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return cache_path


def load_cached_pool(cache_path: Path, device: torch.device) -> Dict[str, Any]:
    data = np.load(cache_path, allow_pickle=False)
    out: Dict[str, Any] = {
        "z_op": torch.from_numpy(data["z_op"]).to(device=device, dtype=torch.float32),
        "v0": torch.from_numpy(data["v0"]).to(device=device, dtype=torch.float32),
        "dv_tgt": torch.from_numpy(data["dv_tgt"]).to(device=device, dtype=torch.float32),
        "seg_valid": torch.from_numpy(data["seg_valid"]).to(device=device, dtype=torch.float32),
        "ep_ids": torch.from_numpy(data["ep_ids"]).to(device=device, dtype=torch.long),
        "ds_ids": torch.from_numpy(data["ds_ids"]).to(device=device, dtype=torch.long),
        "a7_phys": data["a7_phys"],
        "manip_stage_u": data["manip_stage_u"],
        "grip_bin": data["grip_bin"],
        "ckpt_step": int(data["ckpt_step"][0]),
    }
    return out


def compute_dv_variance(dv_tgt: torch.Tensor, seg_valid: torch.Tensor) -> Tuple[float, float]:
    """Exact variance of dv_tgt matching `eval_donor_necessity.py`."""
    w_all = seg_valid[:, :, None, None]
    n_elem = float(w_all.sum().item()) * 2.0 * 768.0
    mean_dv = float((dv_tgt * w_all).sum().item()) / max(n_elem, 1.0)
    var_dv = max(
        float((dv_tgt.square() * w_all).sum().item()) / max(n_elem, 1.0) - mean_dv * mean_dv,
        1e-12,
    )
    return mean_dv, var_dv


def weighted_mse_and_r2(
    per_query_mse: np.ndarray,
    seg_valid_sum: np.ndarray,
    var_dv: float,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Exact dataset-level weighted MSE (identical to `_masked_pred_loss`) & R^2."""
    if mask is not None:
        mse_arr = per_query_mse[mask]
        w_arr = seg_valid_sum[mask]
    else:
        mse_arr = per_query_mse
        w_arr = seg_valid_sum
    w_tot = max(float(w_arr.sum()), 1.0)
    exact_mse = float(np.sum(mse_arr * w_arr) / w_tot)
    r2 = 1.0 - exact_mse / max(var_dv, 1e-12)
    return {
        "dv_mse": round(exact_mse, 6),
        "dv_r2": round(r2, 4),
        "per_query_mse_mean": round(float(np.mean(mse_arr)), 6),
        "per_query_mse_median": round(float(np.median(mse_arr)), 6),
    }


@torch.inference_mode()
def extract_exact_router_outputs(
    reuse_mod: torch.nn.Module,
    z_op: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    verify_against_module: bool = True,
) -> Dict[str, Any]:
    """Exact real Router forward matching `UnifiedReuseModule.compute_relation_weights`.

    Returns:
      - `qn`, `kn`: normalized 256D query/key projections
      - `temp`: learned clamped temperature
      - `cos_sim`: raw `qn @ kn.T` (N, N)
      - `pre_softmax_score`: `(qn @ kn.T) / temp` (N, N), unmasked
      - `logits_valid`: masked by `~valid_mask -> -1e4`
      - `logits_top16`: masked outside Top-K (`top_k_donors=16`) to `-1e4`
      - `W_top16`: exact Top-16 softmax weights `(N, N)`
      - `W_full`: full-pool softmax weights over all valid donors `(N, N)` (diagnostic ref)
      - `top16_idx`: `(N, k_eff)` donor indices sorted descending by exact score
      - `top16_weights`: `(N, k_eff)` exact weights on those Top-16 donors
      - `top1_idx`: `(N,)` exact Top-1 donor index
      - `z_tilde_soft16`: `(N, 1536)` exact `W_top16 @ z_op`
    """
    B = z_op.shape[0]
    zf = z_op.float().reshape(B, -1)
    qn = F.normalize(reuse_mod.q_proj(zf), dim=-1)
    kn = F.normalize(reuse_mod.k_proj(zf), dim=-1)
    temp = reuse_mod.log_temp.exp().clamp(0.05, 0.5)
    cos_sim = qn @ kn.T
    pre_softmax = cos_sim / temp
    logits_valid = pre_softmax.masked_fill(~valid_mask, -1e4)

    k_eff = int(reuse_mod.top_k_donors) if reuse_mod.top_k_donors is not None else B - 1
    min_valid = int(valid_mask.sum(dim=-1).min().clamp_min(1).item())
    k_eff = min(k_eff, min_valid)

    logits_top16 = logits_valid.clone()
    if reuse_mod.top_k_donors is not None and k_eff < B - 1:
        topk_val, topk_idx = torch.topk(logits_valid, k=k_eff, dim=-1, largest=True, sorted=True)
        logits_top16 = logits_top16.masked_fill(logits_top16 < topk_val[:, -1:], -1e4)
    else:
        topk_val, topk_idx = torch.topk(logits_valid, k=k_eff, dim=-1, largest=True, sorted=True)

    W_top16 = torch.softmax(logits_top16, dim=-1)
    W_full = torch.softmax(logits_valid, dim=-1)
    z_tilde_soft16 = W_top16 @ zf

    if verify_against_module:
        W_ref, z_ref, _ = reuse_mod.compute_relation_weights(zf, valid_mask)
        max_w_diff = float((W_top16 - W_ref).abs().max().item())
        max_z_diff = float((z_tilde_soft16 - z_ref).abs().max().item())
        assert max_w_diff < 1e-6, f"Router W mismatch vs module: {max_w_diff}"
        assert max_z_diff < 1e-5, f"Router z_tilde mismatch vs module: {max_z_diff}"

    top16_weights = torch.gather(W_top16, dim=1, index=topk_idx)
    top1_idx = topk_idx[:, 0]

    return {
        "qn": qn,
        "kn": kn,
        "temp": float(temp.item()),
        "k_eff": int(k_eff),
        "cos_sim": cos_sim,
        "pre_softmax_score": pre_softmax,
        "logits_valid": logits_valid,
        "W_top16": W_top16,
        "W_full": W_full,
        "top16_idx": topk_idx,
        "top16_weights": top16_weights,
        "top1_idx": top1_idx,
        "z_tilde_soft16": z_tilde_soft16,
    }


@torch.inference_mode()
def eval_per_query_loss_batched(
    reuse_mod: torch.nn.Module,
    v0: torch.Tensor,
    dv_tgt: torch.Tensor,
    seg_valid: torch.Tensor,
    z_in: torch.Tensor,
    batch_size: int = 512,
) -> torch.Tensor:
    """Exact per-query `reuse_pred` MSE using `reuse_mod.forward_pred(v0, z_in)` directly."""
    N = v0.shape[0]
    out = torch.empty(N, device=v0.device, dtype=torch.float32)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        pred, _ = reuse_mod.forward_pred(v0[s:e], z_in[s:e])
        w = seg_valid[s:e, :, None, None]
        denom = seg_valid[s:e].sum(dim=1).clamp_min(1.0) * (2.0 * 768.0)
        out[s:e] = ((pred.float() - dv_tgt[s:e]).square() * w).sum(dim=(1, 2, 3)) / denom
    return out


@torch.inference_mode()
def compute_single_donor_loss_matrix(
    reuse_mod: torch.nn.Module,
    v0: torch.Tensor,         # (Q, 2, 768)
    dv_tgt: torch.Tensor,     # (Q, 4, 2, 768)
    seg_valid: torch.Tensor,  # (Q, 4)
    z_donors: torch.Tensor,   # (M, 1536)
    *,
    q_chunk: int = 32,
    verify: bool = True,
) -> torch.Tensor:
    """Compute exact `(Q, M)` single-donor `reuse_pred` MSE matrix `L[i, j] = L_pred(i | z_j)`.

    Uses exact `forward_pred` weights with precomputed query `hs` and donor `(scale, shift)`
    (100% mathematically identical to `forward_pred(v0_i, z_j)`, verified by assertion!).
    """
    fp = reuse_mod.forward_pred
    Q = v0.shape[0]
    M = z_donors.shape[0]
    dev = v0.device

    hs_all = fp.scene_enc(v0.float().reshape(Q, -1))          # (Q, H)
    hz_all = fp.z_enc(z_donors.float().reshape(M, -1))        # (M, H)
    gamma_all, beta_all = fp.film(hz_all).chunk(2, dim=-1)    # (M, H)
    scale_all = 1.0 + 0.5 * torch.tanh(gamma_all)             # (M, H)
    shift_all = beta_all + hz_all                             # (M, H)

    dv_flat = dv_tgt.float().reshape(Q, 4, 1536)
    denom_q = seg_valid.float().sum(dim=1).clamp_min(1.0) * 1536.0  # (Q,)
    L_mat = torch.empty((Q, M), device=dev, dtype=torch.float32)

    for qs in range(0, Q, q_chunk):
        qe = min(qs + q_chunk, Q)
        qc = qe - qs
        hs_q = hs_all[qs:qe]            # (qc, H)
        dv_q = dv_flat[qs:qe]           # (qc, 4, 1536)
        sv_q = seg_valid[qs:qe]         # (qc, 4)
        den_q = denom_q[qs:qe]          # (qc,)

        # Evaluate in donor sub-chunks to keep peak GPU memory low (<2 GB)
        m_chunk = 256
        for ms in range(0, M, m_chunk):
            me = min(ms + m_chunk, M)
            mc = me - ms
            # (qc, mc, H)
            h_in = hs_q[:, None, :] * scale_all[None, ms:me, :] + shift_all[None, ms:me, :]
            h_out = fp.trunk(h_in.reshape(qc * mc, -1))
            pred = fp.delta_v_head(h_out).reshape(qc, mc, 4, 1536)
            diff_sq = (pred - dv_q[:, None, :, :]).square().sum(dim=-1)  # (qc, mc, 4)
            L_mat[qs:qe, ms:me] = (diff_sq * sv_q[:, None, :]).sum(dim=-1) / den_q[:, None]

    if verify:
        g = torch.Generator(device=dev)
        g.manual_seed(123)
        qi = torch.randint(0, Q, (128,), generator=g, device=dev)
        mj = torch.randint(0, M, (128,), generator=g, device=dev)
        ref = eval_per_query_loss_batched(reuse_mod, v0[qi], dv_tgt[qi], seg_valid[qi], z_donors[mj])
        got = L_mat[qi, mj]
        max_diff = float((ref - got).abs().max().item())
        assert max_diff < 1e-5, f"Single-donor loss matrix mismatch vs forward_pred: {max_diff}"

    return L_mat


@torch.inference_mode()
def compute_soft16_context_replacement_loss_matrix(
    reuse_mod: torch.nn.Module,
    v0: torch.Tensor,            # (Q, 2, 768)
    dv_tgt: torch.Tensor,        # (Q, 4, 2, 768)
    seg_valid: torch.Tensor,     # (Q, 4)
    z_donors: torch.Tensor,      # (M, 1536)
    z_soft16: torch.Tensor,      # (Q, 1536) exact W_top16 @ z_donors
    slot_idx: torch.Tensor,      # (Q,) donor index at the slot being replaced (e.g., top1_idx)
    slot_weight: torch.Tensor,   # (Q,) exact Router softmax weight w_r at that slot
    *,
    q_chunk: int = 16,
    m_chunk: int = 256,
    verify: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact `(Q, M)` Soft-16 context donor replacement loss matrix.

    Holding Query i's remaining-15 Soft-16 context `c_{-r}(i) = z_soft16[i] - w_r * z_{j_r}`
    and exact weight `w_r` FIXED, substitute every candidate donor `j` into slot `r`:
      `z_rep(i, j) = w_r * z_j + c_{-r}(i)`
    and run the exact original `forward_pred(v0_i, z_rep(i, j))`.

    Also returns:
      - `L_renorm_base`: `(Q,)` loss with slot `r` dropped & remaining 15 renormalized:
        `z_renorm(i) = c_{-r}(i) / (1 - w_r)` (so `L_renorm_base[i] - L_rep[i, j_r] == LODO(i, j_r)`!)
      - `L_mean_slot_base`: `(Q,)` loss with `z_mean` placed into slot `r`:
        `w_r * z_mean + c_{-r}(i)`.
    """
    fp = reuse_mod.forward_pred
    Q = v0.shape[0]
    M = z_donors.shape[0]
    dev = v0.device

    z_slot_orig = z_donors[slot_idx]                                     # (Q, 1536)
    c_rest = z_soft16 - slot_weight[:, None] * z_slot_orig               # (Q, 1536)
    z_renorm = c_rest / (1.0 - slot_weight[:, None]).clamp_min(1e-6)     # (Q, 1536)
    z_mean_slot = slot_weight[:, None] * z_donors.mean(dim=0, keepdim=True) + c_rest

    L_renorm_base = eval_per_query_loss_batched(reuse_mod, v0, dv_tgt, seg_valid, z_renorm)
    L_mean_slot_base = eval_per_query_loss_batched(reuse_mod, v0, dv_tgt, seg_valid, z_mean_slot)

    hs_all = fp.scene_enc(v0.float().reshape(Q, -1))  # (Q, H)
    dv_flat = dv_tgt.float().reshape(Q, 4, 1536)
    denom_q = seg_valid.float().sum(dim=1).clamp_min(1.0) * 1536.0
    L_rep = torch.empty((Q, M), device=dev, dtype=torch.float32)

    for qs in range(0, Q, q_chunk):
        qe = min(qs + q_chunk, Q)
        qc = qe - qs
        hs_q = hs_all[qs:qe]            # (qc, H)
        dv_q = dv_flat[qs:qe]           # (qc, 4, 1536)
        sv_q = seg_valid[qs:qe]         # (qc, 4)
        den_q = denom_q[qs:qe]          # (qc,)
        w_q = slot_weight[qs:qe]        # (qc,)
        c_q = c_rest[qs:qe]             # (qc, 1536)

        for ms in range(0, M, m_chunk):
            me = min(ms + m_chunk, M)
            mc = me - ms
            # (qc, mc, 1536)
            z_mix = w_q[:, None, None] * z_donors[None, ms:me, :] + c_q[:, None, :]
            hz = fp.z_enc(z_mix.reshape(qc * mc, -1))
            gamma, beta = fp.film(hz).chunk(2, dim=-1)
            hs_exp = hs_q[:, None, :].expand(qc, mc, -1).reshape(qc * mc, -1)
            h_out = fp.trunk(hs_exp * (1.0 + 0.5 * torch.tanh(gamma)) + beta + hz)
            pred = fp.delta_v_head(h_out).reshape(qc, mc, 4, 1536)
            diff_sq = (pred - dv_q[:, None, :, :]).square().sum(dim=-1)
            L_rep[qs:qe, ms:me] = (diff_sq * sv_q[:, None, :]).sum(dim=-1) / den_q[:, None]

    if verify:
        g = torch.Generator(device=dev)
        g.manual_seed(456)
        qi = torch.randint(0, Q, (128,), generator=g, device=dev)
        mj = torch.randint(0, M, (128,), generator=g, device=dev)
        z_chk = slot_weight[qi, None] * z_donors[mj] + c_rest[qi]
        ref = eval_per_query_loss_batched(reuse_mod, v0[qi], dv_tgt[qi], seg_valid[qi], z_chk)
        got = L_rep[qi, mj]
        max_diff = float((ref - got).abs().max().item())
        assert max_diff < 1e-5, f"Soft16 replacement loss mismatch vs forward_pred: {max_diff}"
        # Also verify j == slot_idx reproduces exact Soft-16 loss!
        L_s16_ref = eval_per_query_loss_batched(reuse_mod, v0, dv_tgt, seg_valid, z_soft16)
        L_s16_got = L_rep[torch.arange(Q, device=dev), slot_idx]
        max_s16_diff = float((L_s16_ref - L_s16_got).abs().max().item())
        assert max_s16_diff < 1e-5, f"Soft16 identity mismatch: {max_s16_diff}"

    return L_rep, L_renorm_base, L_mean_slot_base


@torch.inference_mode()
def compute_lodo_ablation(
    reuse_mod: torch.nn.Module,
    v0: torch.Tensor,             # (Q, 2, 768)
    dv_tgt: torch.Tensor,         # (Q, 4, 2, 768)
    seg_valid: torch.Tensor,      # (Q, 4)
    z_donors: torch.Tensor,       # (M, 1536)
    z_soft16: torch.Tensor,       # (Q, 1536)
    top16_idx: torch.Tensor,      # (Q, K)
    top16_weights: torch.Tensor,  # (Q, K)
) -> Dict[str, torch.Tensor]:
    """Exact Leave-One-Donor-Out (LODO) ablation for every Top-K donor of every Query.

    For query i and rank r in 0..K-1:
      z_lodo(i, r) = (z_soft16[i] - w_{i,r} * z_{j_{i,r}}) / (1 - w_{i,r})
      U_LODO(i, r) = L_pred(i | z_lodo(i, r)) - L_pred(i | z_soft16[i])
      (> 0 means donor j_{i,r} helps Soft-16; < 0 means donor j_{i,r} harms Soft-16!)
    """
    Q, K = top16_idx.shape
    dev = v0.device

    L_soft16 = eval_per_query_loss_batched(reuse_mod, v0, dv_tgt, seg_valid, z_soft16)
    L_lodo = torch.empty((Q, K), device=dev, dtype=torch.float32)

    for r in range(K):
        w_r = top16_weights[:, r : r + 1]
        z_r = z_donors[top16_idx[:, r]]
        z_minus_r = (z_soft16 - w_r * z_r) / (1.0 - w_r).clamp_min(1e-6)
        L_lodo[:, r] = eval_per_query_loss_batched(reuse_mod, v0, dv_tgt, seg_valid, z_minus_r)

    U_lodo = L_lodo - L_soft16[:, None]
    U_lodo_per_w = U_lodo / top16_weights.clamp_min(1e-6)

    # Counterfactual LODO pruning diagnostic: keep only donors with U_LODO > 0 (fallback: keep top1)
    keep = U_lodo > 0.0
    all_neg = ~keep.any(dim=1)
    if all_neg.any():
        best_r = U_lodo.argmax(dim=1)
        keep[all_neg, best_r[all_neg]] = True
    w_pruned = top16_weights * keep.float()
    w_pruned = w_pruned / w_pruned.sum(dim=1, keepdim=True).clamp_min(1e-6)
    z_pruned = (w_pruned[:, :, None] * z_donors[top16_idx]).sum(dim=1)
    L_lodo_pruned = eval_per_query_loss_batched(reuse_mod, v0, dv_tgt, seg_valid, z_pruned)

    return {
        "L_soft16": L_soft16,
        "L_lodo": L_lodo,
        "U_lodo": U_lodo,
        "U_lodo_per_w": U_lodo_per_w,
        "L_lodo_pruned": L_lodo_pruned,
        "n_pos_per_query": keep.float().sum(dim=1),
    }


def rowwise_rank_metrics(
    score_mat: np.ndarray,
    util_mat: np.ndarray,
    valid_mask: np.ndarray,
    *,
    compute_kendall: bool = True,
) -> Dict[str, Any]:
    """Compute per-row Spearman, Kendall, Top-1/Top-5/Top-16 overlap, NDCG@16, and percentile rank."""
    Q, M = score_mat.shape
    spearmans = np.full(Q, np.nan, dtype=np.float64)
    kendalls = np.full(Q, np.nan, dtype=np.float64)
    ov_top1 = np.zeros(Q, dtype=np.float64)
    ov_top5 = np.zeros(Q, dtype=np.float64)
    ov_top16 = np.zeros(Q, dtype=np.float64)
    jac_top5 = np.zeros(Q, dtype=np.float64)
    jac_top16 = np.zeros(Q, dtype=np.float64)
    u1_in_r5 = np.zeros(Q, dtype=np.float64)
    u1_in_r16 = np.zeros(Q, dtype=np.float64)
    r1_in_u5 = np.zeros(Q, dtype=np.float64)
    r1_in_u16 = np.zeros(Q, dtype=np.float64)
    r1_util_pct = np.full(Q, np.nan, dtype=np.float64)  # 100 = best donor, 0 = worst donor
    r16_util_pct = np.full(Q, np.nan, dtype=np.float64)

    for i in range(Q):
        vm = valid_mask[i]
        n_v = int(vm.sum())
        if n_v < 2:
            continue
        s = score_mat[i, vm]
        u = util_mat[i, vm]

        rs = rankdata(s, method="average")
        ru = rankdata(u, method="average")
        rs_c = rs - rs.mean()
        ru_c = ru - ru.mean()
        denom = float(np.sqrt(np.sum(rs_c * rs_c) * np.sum(ru_c * ru_c)))
        if denom > 1e-12:
            spearmans[i] = float(np.sum(rs_c * ru_c) / denom)
        if compute_kendall:
            kt = kendalltau(s, u).statistic
            if np.isfinite(kt):
                kendalls[i] = float(kt)

        s_ord = np.argsort(-s)
        u_ord = np.argsort(-u)

        r1, u1 = int(s_ord[0]), int(u_ord[0])
        k5 = min(5, n_v)
        k16 = min(16, n_v)
        r5_set = set(s_ord[:k5].tolist())
        u5_set = set(u_ord[:k5].tolist())
        r16_set = set(s_ord[:k16].tolist())
        u16_set = set(u_ord[:k16].tolist())

        ov_top1[i] = 1.0 if r1 == u1 else 0.0
        ov_top5[i] = len(r5_set & u5_set) / float(k5)
        ov_top16[i] = len(r16_set & u16_set) / float(k16)
        jac_top5[i] = len(r5_set & u5_set) / float(len(r5_set | u5_set))
        jac_top16[i] = len(r16_set & u16_set) / float(len(r16_set | u16_set))
        u1_in_r5[i] = 1.0 if u1 in r5_set else 0.0
        u1_in_r16[i] = 1.0 if u1 in r16_set else 0.0
        r1_in_u5[i] = 1.0 if r1 in u5_set else 0.0
        r1_in_u16[i] = 1.0 if r1 in u16_set else 0.0

        # Utility percentile rank of Router Top-1 and Router Top-16 mean (100 = highest utility)
        pct = 100.0 * (ru - 1.0) / max(n_v - 1.0, 1.0)
        r1_util_pct[i] = float(pct[r1])
        r16_util_pct[i] = float(np.mean(pct[s_ord[:k16]]))

    def _summ(arr: np.ndarray) -> Dict[str, float]:
        a = arr[np.isfinite(arr)]
        if len(a) == 0:
            return {"mean": float("nan"), "median": float("nan"), "std": float("nan"), "p10": float("nan"), "p90": float("nan")}
        return {
            "mean": round(float(np.mean(a)), 4),
            "median": round(float(np.median(a)), 4),
            "std": round(float(np.std(a)), 4),
            "p10": round(float(np.percentile(a, 10)), 4),
            "p90": round(float(np.percentile(a, 90)), 4),
        }

    return {
        "n_valid_rows": int(np.isfinite(spearmans).sum()),
        "spearman": _summ(spearmans),
        "kendall": _summ(kendalls) if compute_kendall else None,
        "spearman_pos_pct": round(100.0 * float(np.nanmean(spearmans > 0.0)), 2),
        "top1_exact_overlap_pct": round(100.0 * float(np.mean(ov_top1)), 2),
        "top5_overlap_pct": round(100.0 * float(np.mean(ov_top5)), 2),
        "top5_jaccard_pct": round(100.0 * float(np.mean(jac_top5)), 2),
        "top16_overlap_pct": round(100.0 * float(np.mean(ov_top16)), 2),
        "top16_jaccard_pct": round(100.0 * float(np.mean(jac_top16)), 2),
        "util_top1_in_router_top5_pct": round(100.0 * float(np.mean(u1_in_r5)), 2),
        "util_top1_in_router_top16_pct": round(100.0 * float(np.mean(u1_in_r16)), 2),
        "router_top1_in_util_top5_pct": round(100.0 * float(np.mean(r1_in_u5)), 2),
        "router_top1_in_util_top16_pct": round(100.0 * float(np.mean(r1_in_u16)), 2),
        "router_top1_util_percentile": _summ(r1_util_pct),
        "router_top16_util_percentile": _summ(r16_util_pct),
        "_arrays": {
            "spearman": spearmans,
            "kendall": kendalls,
            "r1_util_pct": r1_util_pct,
            "ov_top5": ov_top5,
            "ov_top16": ov_top16,
        },
    }


def strip_arrays(d: Any) -> Any:
    """Recursively remove `_arrays` keys before JSON serialization."""
    if isinstance(d, dict):
        return {k: strip_arrays(v) for k, v in d.items() if k != "_arrays"}
    if isinstance(d, list):
        return [strip_arrays(v) for v in d]
    return d
