#!/usr/bin/env python3
"""E44 Fast Offline Algebraic Gate & E43 Leakage Audit (`audit_xalam.py`).

Evaluates a pretrained XALAM checkpoint (`e44_alam_single` or `e44_xalam_cross`) on:
  1. Validation-set Algebraic Gate (Combination val + Goal Chain val):
     - Relative Reversibility Error: ||e_{ab} + e_{ba}||_2 / (||e_{ab}||_2 + 1e-6)
     - Relative Additivity Error:    ||e_{ac} - (e_{ab} + e_{bc})||_2 / (||e_{ac}||_2 + 1e-6)
     - Relative Identity Error:      ||e_{aa}||_2 / (||e_{ab}||_2 + 1e-6)
     - Demonstration Dependence Ratio: DD = mean(err_neg) / mean(err_pos)
       (both batch-64 matched protocol and full-val cross-episode bank)
     - Unit-scale diagnostics: std(r_t), std(e_unit)
  2. Effective Rank (`eRank`) of `s_m` (768), `e_m` (768), and exported `z_op` (1536).
  3. Exact E43 External Leakage Metrics on Combination (`n_perm=500`):
     - Zero-Shot X-Ray, Conditional V-Information, CIRCE (nHSIC), Cross-Stage CKA (`CKA_within`, `CKA_sameB`, ratio).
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

from e5.train import atomic_write_json
from e20 import BEHAVIOR_STRIDE, EMBED_DIM, LOCAL_WINDOW_LEN
from e34 import E5_CACHE_DIR, E9_DENSE_CACHE_DIR, E30_COMBO_CACHE_DIR, OP_DIM
from e43.audit_leakage_e43 import (
    PHASES,
    compute_circe_hsic,
    compute_cka_ratios,
    compute_conditional_v_info,
    compute_erank,
    compute_xray_metrics,
    parse_ab,
)

from e44_xalam import E44_AUDIT_DIR, ensure_dirs
from e44_xalam.pretrain_xalam import _enumerate_valid_triplets
from e44_xalam.xalam_encoder import XalamBehaviorEncoder, load_xalam_encoder


@torch.no_grad()
def _encode_fold_local_ops(
    enc: XalamBehaviorEncoder,
    eps: List[Dict[str, Any]],
    ff: np.ndarray,
    fo: np.ndarray,
    el: np.ndarray,
    fold: str,
    device: torch.device,
) -> List[torch.Tensor]:
    """Encode all episodes of a fold into per-episode h_seq `(M_i, 4, 384)` on CPU (float32)."""
    idxs = [i for i, e in enumerate(eps) if e["fold"] == fold]
    clip_offs = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)
    out: List[torch.Tensor] = []

    ep_bs = 128
    for s in range(0, len(idxs), ep_bs):
        batch_eps = idxs[s : s + ep_bs]
        clip_list, pad_list, lens = [], [], []
        for ei in batch_eps:
            T = int(el[ei])
            off = int(fo[ei])
            sts = np.arange(0, T, BEHAVIOR_STRIDE, dtype=np.int64)
            fr = sts[:, None] + clip_offs[None, :]
            pad = fr >= T
            fr_s = np.minimum(fr, T - 1)
            clips = np.array(ff[(off + fr_s).reshape(-1)], dtype=np.float16).reshape(
                len(sts), LOCAL_WINDOW_LEN, 2, EMBED_DIM
            )
            clips[pad] = 0.0
            clip_list.append(clips)
            pad_list.append(pad)
            lens.append(len(sts))

        all_clips = np.concatenate(clip_list, axis=0)
        all_pads = np.concatenate(pad_list, axis=0)
        h_chunks = []
        for cs in range(0, len(all_clips), 1024):
            ce = min(cs + 1024, len(all_clips))
            ct = torch.from_numpy(all_clips[cs:ce]).to(device, dtype=torch.float32)
            pt = torch.from_numpy(all_pads[cs:ce]).to(device)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                bl = enc.encode_local(ct, clip_pad_mask=pt)
            h_chunks.append(bl[:, :, :OP_DIM].float().cpu())
        h_flat = torch.cat(h_chunks, dim=0)
        cur = 0
        for Lm in lens:
            out.append(h_flat[cur : cur + Lm])
            cur += Lm
    return out


@torch.no_grad()
def evaluate_algebraic_gate_on_val(
    enc: XalamBehaviorEncoder,
    h_episodes: List[torch.Tensor],
    device: torch.device,
    *,
    triplets_per_ep: int = 6,
    top_k: int = 16,
    tau: float = 0.1,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute Relative Reversibility/Additivity Error, Identity Error, DD, and eRank on val episodes."""
    rng = np.random.default_rng(seed)
    xalam = enc.xalam.eval()

    all_s_a, all_s_b = [], []
    all_e_ab, all_e_ba, all_e_bc, all_e_ac, all_e_id = [], [], [], [], []
    all_ep_ids = []

    all_s_seg, all_e_seg, all_r_seg, all_zop_seg = [], [], [], []
    all_e_unit = []

    # First pass: collect segment-level states/operators and sampled triplets
    trip_h_a, trip_h_b, trip_h_c, trip_h_id = [], [], [], []
    trip_ep_idx: List[int] = []
    trip_a_idx: List[int] = []
    trip_b_idx: List[int] = []
    ep_s_list: List[torch.Tensor] = []

    for ei, h_ep in enumerate(h_episodes):
        M = int(h_ep.shape[0])
        if M < 3:
            continue
        h_dev = h_ep.to(device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            z_op, s_ep, e_ep = xalam.export_op_sequence(h_dev.unsqueeze(0))
        s_flat = s_ep.squeeze(0).float().reshape(M, -1)  # (M, 768)
        e_flat = e_ep.squeeze(0).float().reshape(M, -1)  # (M, 768)
        z_flat = z_op.squeeze(0).float().reshape(M, -1)  # (M, 1536)
        r_flat = s_flat - s_flat.mean(dim=0, keepdim=True)

        all_s_seg.append(s_flat.cpu())
        all_e_seg.append(e_flat.cpu())
        all_r_seg.append(r_flat.cpu())
        all_zop_seg.append(z_flat.cpu())
        if M >= 2:
            all_e_unit.append(e_flat[:-1].cpu())  # true 1-step transitions (m -> m+1)
        ep_s_list.append(s_flat.cpu())

        trips = _enumerate_valid_triplets(M)
        k_pick = min(triplets_per_ep, len(trips))
        chosen = rng.choice(len(trips), size=k_pick, replace=False)
        local_ep_id = len(ep_s_list) - 1
        for idx in chosen:
            a, b, c = int(trips[idx, 0]), int(trips[idx, 1]), int(trips[idx, 2])
            trip_h_a.append(h_ep[a])
            trip_h_b.append(h_ep[b])
            trip_h_c.append(h_ep[c])
            trip_h_id.append(h_ep[a])
            trip_ep_idx.append(local_ep_id)
            trip_a_idx.append(a)
            trip_b_idx.append(b)
            all_s_a.append(ep_s_list[local_ep_id][a])
            all_s_b.append(ep_s_list[local_ep_id][b])

    h_a_t = torch.stack(trip_h_a, dim=0)
    h_b_t = torch.stack(trip_h_b, dim=0)
    h_c_t = torch.stack(trip_h_c, dim=0)
    s_a_t = torch.stack(all_s_a, dim=0).to(device)
    s_b_t = torch.stack(all_s_b, dim=0).to(device)
    ep_id_t = torch.tensor(trip_ep_idx, dtype=torch.long, device=device)

    N_tr = len(trip_ep_idx)
    bs = 1024
    for s in range(0, N_tr, bs):
        e = min(s + bs, N_tr)
        ha = h_a_t[s:e].to(device)
        hb = h_b_t[s:e].to(device)
        hc = h_c_t[s:e].to(device)
        src = torch.cat([ha, hb, hb, ha, ha], dim=0)
        dst = torch.cat([hb, ha, hc, hc, ha], dim=0)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            e_out = xalam.trans_head(src, dst)
        ef = e_out.float().reshape(5, e - s, -1)
        all_e_ab.append(ef[0])
        all_e_ba.append(ef[1])
        all_e_bc.append(ef[2])
        all_e_ac.append(ef[3])
        all_e_id.append(ef[4])

    e_ab = torch.cat(all_e_ab, dim=0)  # (N_tr, 768) on device
    e_ba = torch.cat(all_e_ba, dim=0)
    e_bc = torch.cat(all_e_bc, dim=0)
    e_ac = torch.cat(all_e_ac, dim=0)
    e_id = torch.cat(all_e_id, dim=0)

    rel_rev = float(((e_ab + e_ba).norm(dim=-1) / (e_ab.norm(dim=-1) + 1e-6)).mean().item())
    rel_add = float(((e_ac - (e_ab + e_bc)).norm(dim=-1) / (e_ac.norm(dim=-1) + 1e-6)).mean().item())
    rel_id = float((e_id.norm(dim=-1) / (e_ab.norm(dim=-1) + 1e-6)).mean().item())
    l_rev = float((e_ab + e_ba).square().mean().item())
    l_add = float((e_ac - (e_ab + e_bc)).square().mean().item())

    # Self transport MSE
    delta_self_l = []
    for s in range(0, N_tr, bs):
        e = min(s + bs, N_tr)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            delta_self_l.append(xalam.adapter(s_a_t[s:e], e_ab[s:e]).float())
    delta_self = torch.cat(delta_self_l, dim=0)
    err_self = float(((s_a_t + delta_self) - s_b_t).square().mean().item())

    # Cross-episode borrowing (full val bank, ep_j != ep_i, top-K=16, tau=0.1)
    e_norm = F.normalize(e_ab, dim=-1, eps=1e-6)
    err_pos_chunks, err_neg_chunks = [], []
    gen = torch.Generator(device=device).manual_seed(seed + 17)
    for s in range(0, N_tr, 512):
        e = min(s + 512, N_tr)
        S = (e_norm[s:e] @ e_norm.T) / float(tau)  # (chunk, N_tr)
        same_ep = ep_id_t[s:e, None] == ep_id_t[None, :]
        S_pos = S.masked_fill(same_ep, float("-inf"))
        top_vals, top_idx = torch.topk(S_pos, k=top_k, dim=-1)
        w = torch.softmax(top_vals, dim=-1)
        e_borrow = torch.einsum("nk,nkd->nd", w, e_ab[top_idx])

        S_neg = S.masked_fill(same_ep, float("inf"))
        half_k = max(1, (N_tr - triplets_per_ep) // 2)
        _, low_half = torch.topk(S_neg, k=half_k, dim=-1, largest=False)
        col = torch.randint(0, half_k, (e - s,), generator=gen, device=device)
        neg_idx = low_half[torch.arange(e - s, device=device), col]
        e_neg = e_ab[neg_idx]

        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            d_pos = xalam.adapter(s_a_t[s:e], e_borrow).float()
            d_neg = xalam.adapter(s_a_t[s:e], e_neg).float()
        err_pos_chunks.append(((s_a_t[s:e] + d_pos) - s_b_t[s:e]).square().mean(dim=-1))
        err_neg_chunks.append(((s_a_t[s:e] + d_neg) - s_b_t[s:e]).square().mean(dim=-1))

    err_pos_all = torch.cat(err_pos_chunks, dim=0)
    err_neg_all = torch.cat(err_neg_chunks, dim=0)
    mean_err_pos = float(err_pos_all.mean().item())
    mean_err_neg = float(err_neg_all.mean().item())
    dd_ratio = mean_err_neg / max(mean_err_pos, 1e-8)

    # eRank & scale stats across all val segments
    s_cat = torch.cat(all_s_seg, dim=0)
    e_cat = torch.cat(all_e_seg, dim=0)
    r_cat = torch.cat(all_r_seg, dim=0)
    zop_cat = torch.cat(all_zop_seg, dim=0)
    e_unit_cat = torch.cat(all_e_unit, dim=0)

    return {
        "n_episodes": len(ep_s_list),
        "n_triplets": N_tr,
        "n_segments": int(s_cat.shape[0]),
        "rel_reversibility_err": round(rel_rev, 4),
        "rel_additivity_err": round(rel_add, 4),
        "rel_identity_err": round(rel_id, 4),
        "mse_rev": round(l_rev, 5),
        "mse_add": round(l_add, 5),
        "err_self": round(err_self, 5),
        "err_pos": round(mean_err_pos, 5),
        "err_neg": round(mean_err_neg, 5),
        "dd_ratio": round(dd_ratio, 4),
        "std_r_t": round(float(r_cat.std().item()), 4),
        "std_e_unit": round(float(e_unit_cat.std().item()), 4),
        "mean_norm_s_m": round(float(s_cat.norm(dim=-1).mean().item()), 3),
        "mean_norm_e_m": round(float(e_unit_cat.norm(dim=-1).mean().item()), 3),
        "erank_s_m": round(compute_erank(s_cat, device=device), 2),
        "erank_e_m": round(compute_erank(e_cat, device=device), 2),
        "erank_z_op_all_segs": round(compute_erank(zop_cat, device=device), 2),
    }


@torch.no_grad()
def encode_combo_folds_xalam(
    enc: XalamBehaviorEncoder,
    eps: List[Dict[str, Any]],
    ff: np.ndarray,
    fo: np.ndarray,
    el: np.ndarray,
    device: torch.device,
    folds: Tuple[str, ...] = ("train", "val", "test"),
    ep_batch_size: int = 128,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Encode Combination train/val/test folds into phase tensors for full z_op (1536), s_m (768), and e_m (768)."""
    enc.eval()
    clip_offs = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)
    out_z: Dict[str, Dict[str, Any]] = {}
    out_s: Dict[str, Dict[str, Any]] = {}
    out_e: Dict[str, Dict[str, Any]] = {}

    for fold in folds:
        idxs = [i for i, e in enumerate(eps) if e["fold"] == fold]
        a_list, b_list = [], []
        z_ph = {pn: [] for pn, _ in PHASES}
        s_ph = {pn: [] for pn, _ in PHASES}
        e_ph = {pn: [] for pn, _ in PHASES}

        for s in range(0, len(idxs), ep_batch_size):
            batch_eps = idxs[s : s + ep_batch_size]
            clip_list, pad_list, ep_lens_m = [], [], []
            for ei in batch_eps:
                a, b = parse_ab(eps[ei]["task"])
                a_list.append(a)
                b_list.append(b)
                T = int(el[ei])
                off = int(fo[ei])
                sts = np.arange(0, T, BEHAVIOR_STRIDE, dtype=np.int64)
                fr = sts[:, None] + clip_offs[None, :]
                pad = fr >= T
                fr_s = np.minimum(fr, T - 1)
                clips = np.array(ff[(off + fr_s).reshape(-1)], dtype=np.float16).reshape(
                    len(sts), LOCAL_WINDOW_LEN, 2, EMBED_DIM
                )
                clips[pad] = 0.0
                clip_list.append(clips)
                pad_list.append(pad)
                ep_lens_m.append(len(sts))

            all_clips = np.concatenate(clip_list, axis=0)
            all_pads = np.concatenate(pad_list, axis=0)
            b_chunks = []
            for cs in range(0, len(all_clips), 1024):
                ce = min(cs + 1024, len(all_clips))
                ct = torch.from_numpy(all_clips[cs:ce]).to(device, dtype=torch.float32)
                pt = torch.from_numpy(all_pads[cs:ce]).to(device)
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
                ):
                    bl = enc.encode_local(ct, clip_pad_mask=pt)
                b_chunks.append(bl[:, :, :OP_DIM].float())
            h_flat = torch.cat(b_chunks, dim=0)

            Be = len(batch_eps)
            M_max = max(ep_lens_m)
            h_ep = torch.zeros((Be, M_max, 4, OP_DIM), dtype=torch.float32, device=device)
            p_ep = torch.ones((Be, M_max), dtype=torch.bool, device=device)
            cur = 0
            for i, Lm in enumerate(ep_lens_m):
                h_ep[i, :Lm] = h_flat[cur : cur + Lm]
                p_ep[i, :Lm] = False
                cur += Lm

            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                z_op_ep, s_ep, e_ep = enc.xalam.export_op_sequence(h_ep, pad_mask=p_ep)

            z_cpu = z_op_ep.float().reshape(Be, M_max, -1).cpu()
            s_cpu = s_ep.float().reshape(Be, M_max, -1).cpu()
            e_cpu = e_ep.float().reshape(Be, M_max, -1).cpu()

            for i, Lm in enumerate(ep_lens_m):
                for pn, frac in PHASES:
                    m_idx = min(max(0, int(round(frac * (Lm - 1)))), Lm - 1)
                    z_ph[pn].append(z_cpu[i, m_idx])
                    s_ph[pn].append(s_cpu[i, m_idx])
                    e_ph[pn].append(e_cpu[i, m_idx])

        out_z[fold] = {
            "ep_indices": idxs,
            "A": a_list,
            "B": b_list,
            "z": {pn: torch.stack(z_ph[pn], dim=0) for pn, _ in PHASES},
        }
        out_s[fold] = {
            "ep_indices": idxs,
            "A": a_list,
            "B": b_list,
            "z": {pn: torch.stack(s_ph[pn], dim=0) for pn, _ in PHASES},
        }
        out_e[fold] = {
            "ep_indices": idxs,
            "A": a_list,
            "B": b_list,
            "z": {pn: torch.stack(e_ph[pn], dim=0) for pn, _ in PHASES},
        }
    return out_z, out_s, out_e


def audit_single_checkpoint(
    name: str,
    ckpt_path: Path,
    device: torch.device,
    *,
    n_perm: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    enc = load_xalam_encoder(ckpt_path, device=device)

    # 1. Combination algebraic gate + E43 leakage audit
    combo_eps = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())
    combo_ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    combo_fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
    combo_el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int32)

    h_val_combo = _encode_fold_local_ops(enc, combo_eps, combo_ff, combo_fo, combo_el, "val", device)
    alg_combo = evaluate_algebraic_gate_on_val(enc, h_val_combo, device, seed=seed)

    # 2. Goal Chain algebraic gate
    chain_eps = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    chain_ff = np.load(E9_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    chain_fo = np.load(E9_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
    chain_el = np.load(E9_DENSE_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int32)

    h_val_chain = _encode_fold_local_ops(enc, chain_eps, chain_ff, chain_fo, chain_el, "val", device)
    alg_chain = evaluate_algebraic_gate_on_val(enc, h_val_chain, device, seed=seed + 1)

    # 3. Exact E43 Leakage Metrics on Combination (full z_op, plus s_m & e_m breakdown)
    fold_z, fold_s, fold_e = encode_combo_folds_xalam(
        enc, combo_eps, combo_ff, combo_fo, combo_el, device
    )
    xray_z = compute_xray_metrics(fold_z)
    xray_s = compute_xray_metrics(fold_s)
    xray_e = compute_xray_metrics(fold_e)

    vinfo_t = compute_conditional_v_info(fold_z, "trans", device, n_perm=n_perm, seed=seed)
    vinfo_p = compute_conditional_v_info(fold_z, "place", device, n_perm=n_perm, seed=seed)
    circe_t = compute_circe_hsic(fold_z, "trans", device, n_perm=n_perm, seed=seed)
    circe_p = compute_circe_hsic(fold_z, "place", device, n_perm=n_perm, seed=seed)
    cka_z = compute_cka_ratios(fold_z, seed=seed)

    # Subspace diagnostics (s_m vs e_m)
    circe_s_t = compute_circe_hsic(fold_s, "trans", device, n_perm=100, seed=seed)
    circe_e_t = compute_circe_hsic(fold_e, "trans", device, n_perm=100, seed=seed)
    cka_s = compute_cka_ratios(fold_s, seed=seed)
    cka_e = compute_cka_ratios(fold_e, seed=seed)

    res = {
        "name": name,
        "ckpt": str(ckpt_path.resolve()),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "algebraic_gate_combo_val": alg_combo,
        "algebraic_gate_chain_val": alg_chain,
        "xray_z_op": xray_z,
        "xray_s_m": xray_s,
        "xray_e_m": xray_e,
        "vinfo_trans": vinfo_t,
        "vinfo_place": vinfo_p,
        "circe_trans": circe_t,
        "circe_place": circe_p,
        "cka": cka_z,
        "subspace_leakage": {
            "s_m_circe_trans_nhsic": circe_s_t["nhsic_rbf"],
            "e_m_circe_trans_nhsic": circe_e_t["nhsic_rbf"],
            "s_m_cka": cka_s,
            "e_m_cka": cka_e,
        },
    }
    print(
        f"[AUDIT {name}] "
        f"ComboVal: relRev={alg_combo['rel_reversibility_err']:.4f} "
        f"relAdd={alg_combo['rel_additivity_err']:.4f} "
        f"DD={alg_combo['dd_ratio']:.3f} (pos={alg_combo['err_pos']:.4f} neg={alg_combo['err_neg']:.4f}) "
        f"std(r)={alg_combo['std_r_t']:.3f} std(e)={alg_combo['std_e_unit']:.3f} "
        f"eRank(s/e/z)={alg_combo['erank_s_m']:.1f}/{alg_combo['erank_e_m']:.1f}/{alg_combo['erank_z_op_all_segs']:.1f} | "
        f"ChainVal: relRev={alg_chain['rel_reversibility_err']:.4f} "
        f"relAdd={alg_chain['rel_additivity_err']:.4f} DD={alg_chain['dd_ratio']:.3f} | "
        f"E43-Leak: Pick@1={xray_z['pick_a_at1']}% Trans->B@1={xray_z['trans_b_at1']}% "
        f"Place->B@1={xray_z['place_b_at1']}% eRank_ph={xray_z['erank_pooled']} "
        f"CIRCE_T/P={circe_t['nhsic_rbf']:.4f}/{circe_p['nhsic_rbf']:.4f} "
        f"CKA(in/sB/r)={cka_z['cka_within_place_pick']:.3f}/{cka_z['cka_sameB_place']:.3f}/"
        f"{cka_z['cka_ratio_place_sameB_over_within']:.2f}",
        flush=True,
    )
    return res


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n-perm", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    res = audit_single_checkpoint(args.name, args.ckpt, device, n_perm=args.n_perm, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(res, args.output)
    print(f"[AUDIT SAVED] {args.output}", flush=True)


if __name__ == "__main__":
    main()
