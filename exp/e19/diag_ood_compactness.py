"""E19 Pillar 5: Mechanistic Diagnosis of Compact Representation Cross-Domain OOD Generalization Deficit.

Quantifies WHY compact-manifold models (A0, A1, A2, G2, LAPA-VQ, Oracle-E9) under-perform
higher-rank models (E16-D1 Pure LAM, E16-D3 VidRel-Op, A5 NoCompact) on strict cross-domain
linear transfer (LIBERO-Unseen AU-100 & RLBench-18 AU-100 / AU-1%):

  1. Subspace Decomposition (`z_op` vs `z_res` vs `z_full` probing at 1%/10%/100%) across:
       - In-Domain LIBERO (val 311 tasks)
       - Unseen LIBERO (`libero_object`, `libero_spatial`, `libero_10`)
       - Cross-Simulator RLBench-18 (strictly Adapter-Unseen 12->6 tasks)
  2. Spectral Energy & Source-vs-Target Principal Subspace Alignment:
       - Compute SVD of source LIBERO latents `Z_src = U S V^T`
       - Project target RLBench & LIBERO-Unseen latents onto:
           * Top-K source PCs (`k in {16, 32, 64, 128, 256, 512}`)
           * Tail source PCs (`k > 64`, `k > 128`)
       - Measure:
           (a) Target variance captured by top-64 source PCs vs tail PCs
           (b) Target action predictability `R^2` from top-K source PCs vs tail PCs!
           (c) Singular value decay slope, `z_res / z_op` RMS energy ratio, and effective rank ratio!
  3. Tests whether `p5_g2_preserve_res` (keeping `z_op` compact while restoring high-rank `z_res`)
     closes the cross-domain OOD gap without sacrificing in-domain editability!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from e5.actions import action_10d_to_7d
from e5.train import atomic_write_json
from e9 import LOCAL_WINDOW_LEN
from e12.eval_suite import ValClipCache, _effective_rank_stats, _ridge_fit_predict
from e18 import E16_OUTPUT_ROOT, GEN_CACHE_DIR, REFERENCE_PRETRAIN_CKPTS
from e18.eval_generalization import _encode_clips, _load_encoder_only

from . import E18_OUTPUT_ROOT, OUTPUT_ROOT, SEEDS_DEFAULT


def _load_target_domain(cache_dir: Path, is_rlbench: bool = False) -> Dict[str, Any]:
    episodes = json.loads((cache_dir / "episodes.json").read_text())
    feats = np.load(cache_dir / "frame_features.npy", mmap_mode="r")
    a7_all = np.load(cache_dir / "actions_7d.npy", mmap_mode="r")
    ep_lengths = np.load(cache_dir / "ep_lengths.npy", allow_pickle=False)
    frame_offsets = np.load(cache_dir / "frame_offsets.npy", allow_pickle=False)
    tasks_sorted = sorted({e["task"] for e in episodes})
    t2i = {t: i for i, t in enumerate(tasks_sorted)}
    ep_tids = np.array([t2i[e["task"]] for e in episodes], dtype=np.int64)

    stride = 6 if is_rlbench else 8
    ep_l, fr_l, suite_l = [], [], []
    for ep_i, row in enumerate(episodes):
        T = int(row["frames"])
        max_s = max(1, T - LOCAL_WINDOW_LEN + 1)
        fs = np.arange(0, max_s, stride, dtype=np.int64)
        ep_l.append(np.full(len(fs), ep_i, dtype=np.int64))
        fr_l.append(fs)
        suite_l.extend([row.get("suite", "rlbench_18")] * len(fs))
    ep_arr = np.concatenate(ep_l)
    fr_arr = np.concatenate(fr_l)
    tids = ep_tids[ep_arr]
    suites = np.array(suite_l, dtype=object)

    if not is_rlbench:
        # Focus on true cross-object/spatial/room unseen suites (exclude goal_chain_selected_view)
        keep = np.isin(suites, ["libero_object", "libero_spatial", "libero_10"])
        ep_arr, fr_arr, tids, suites = ep_arr[keep], fr_arr[keep], tids[keep], suites[keep]

    rng = np.random.default_rng(19550)
    if len(ep_arr) > 6000:
        sub = np.sort(rng.choice(len(ep_arr), size=6000, replace=False))
        ep_arr, fr_arr, tids, suites = ep_arr[sub], fr_arr[sub], tids[sub], suites[sub]

    win = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
    g = frame_offsets[ep_arr][:, None] + np.minimum(fr_arr[:, None] + win, (ep_lengths[ep_arr] - 1)[:, None])
    A7_f = np.asarray(a7_all[g], dtype=np.float32).reshape(len(ep_arr), -1)
    return {
        "feats": feats,
        "ep_lengths": ep_lengths,
        "frame_offsets": frame_offsets,
        "ep_arr": ep_arr,
        "fr_arr": fr_arr,
        "tids": tids,
        "A7_f": A7_f,
    }


def _probe_au(Z: np.ndarray, A7_f: np.ndarray, tids: np.ndarray, device: torch.device, frac_tr_tasks: float = 0.67) -> Dict[str, float]:
    unique_t = np.unique(tids)
    out_l: Dict[str, List[float]] = {"r2_100": [], "r2_10": [], "r2_01": []}
    for sd in SEEDS_DEFAULT:
        r = np.random.default_rng(sd + 19560)
        perm = r.permutation(unique_t)
        n_tr = max(2, int(round(frac_tr_tasks * len(unique_t))))
        tr_t = set(perm[:n_tr].tolist())
        tri = np.flatnonzero(np.array([int(t) in tr_t for t in tids]))
        tei = np.flatnonzero(np.array([int(t) not in tr_t for t in tids]))
        va = float(((A7_f[tei] - A7_f[tei].mean(0, keepdims=True)) ** 2).mean())
        for tag, frac in [("r2_100", 1.0), ("r2_10", 0.10), ("r2_01", 0.01)]:
            if frac < 0.999:
                k = max(8, int(round(frac * len(tri))))
                ti = tri[r.choice(len(tri), size=min(k, len(tri)), replace=False)]
            else:
                ti = tri
            pr, _ = _ridge_fit_predict(Z[ti], A7_f[ti], Z[tei], device=device)
            out_l[tag].append(float(1.0 - np.mean((pr - A7_f[tei]) ** 2) / max(va, 1e-12)))
    return {k: float(np.mean(v)) for k, v in out_l.items()}


def _spectral_source_target_audit(
    Z_src: np.ndarray, Z_tgt: np.ndarray, A7_tgt: np.ndarray, tids_tgt: np.ndarray, device: torch.device
) -> Dict[str, Any]:
    """Compute source SVD basis and measure target energy + target action R^2 in top-K vs tail source PCs!"""
    mu_s = Z_src.mean(axis=0, keepdims=True)
    Xs = torch.from_numpy(Z_src - mu_s).to(device=device, dtype=torch.float32)
    # Economy SVD on source latents (N_src x 3072) -> Vh (min(N,D), 3072)
    _, S, Vh = torch.linalg.svd(Xs, full_matrices=False)
    s_np = S.cpu().numpy()
    s2 = s_np ** 2
    s2_frac = s2 / max(s2.sum(), 1e-12)

    Xt = torch.from_numpy(Z_tgt - Z_tgt.mean(axis=0, keepdims=True)).to(device=device, dtype=torch.float32)
    # Coordinates of target latents in source principal basis: C_t = Xt @ Vh.T
    C_t = (Xt @ Vh.T).cpu().numpy()  # (N_tgt, r)
    tot_t_var = float(np.sum(C_t ** 2))

    # Measure target variance fraction & target action R^2 for top-K vs tail PCs
    top_k_stats: Dict[str, Any] = {}
    for k in (16, 32, 64, 128, 256, 512):
        k_eff = min(k, C_t.shape[1])
        var_frac = float(np.sum(C_t[:, :k_eff] ** 2) / max(tot_t_var, 1e-12))
        src_var_frac = float(s2_frac[:k_eff].sum())
        r2_top = _probe_au(C_t[:, :k_eff], A7_tgt, tids_tgt, device)["r2_100"]
        top_k_stats[f"top_{k}"] = {
            "src_var_frac": src_var_frac,
            "tgt_var_frac": var_frac,
            "tgt_au_r2_100": r2_top,
        }
    tail64_var = float(np.sum(C_t[:, 64:] ** 2) / max(tot_t_var, 1e-12))
    tail64_r2 = _probe_au(C_t[:, 64:512], A7_tgt, tids_tgt, device)["r2_100"]
    tail128_r2 = _probe_au(C_t[:, 128:512], A7_tgt, tids_tgt, device)["r2_100"]
    return {
        "src_top64_var_frac": float(s2_frac[:64].sum()),
        "tgt_tail_gt64_var_frac": tail64_var,
        "tgt_tail_64_512_au_r2": tail64_r2,
        "tgt_tail_128_512_au_r2": tail128_r2,
        "by_k": top_k_stats,
    }


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT / "pillar5_ood_compactness")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache = ValClipCache(seed=42)

    # Source domain: 2,500 non-tail LIBERO val clips
    is_tail = (cache.val_frames + 16) > cache.ep_lengths_np[cache.val_episodes]
    nt = np.flatnonzero(~is_tail)
    rng = np.random.default_rng(19551)
    src_sel = np.sort(rng.choice(nt, size=min(2500, len(nt)), replace=False))
    src_cr, src_cm, src_a10, _ = cache.gather(cache.val_episodes[src_sel], cache.val_frames[src_sel])
    src_a7_f = action_10d_to_7d(src_a10.numpy()).reshape(len(src_sel), -1)
    src_tids = cache.val_task_ids[src_sel]

    lib_u = _load_target_domain(GEN_CACHE_DIR / "libero_unseen", is_rlbench=False)
    rlb = _load_target_domain(GEN_CACHE_DIR / "rlbench_18", is_rlbench=True)

    candidates: Dict[str, Path] = {
        "e16_d1_pure_lam": REFERENCE_PRETRAIN_CKPTS["e16_d1_lam"],
        "e16_d3_vid_op": REFERENCE_PRETRAIN_CKPTS["e16_d3_vid_op"],
        "e16_d4_learn_op": REFERENCE_PRETRAIN_CKPTS["e16_d4_learn_op"],
        "oracle_e9": REFERENCE_PRETRAIN_CKPTS["oracle_e9"],
        "a0_compact_lam_s42": E18_OUTPUT_ROOT / "p1_a0_compact_lam_s42/last_ema.pt",
        "a1_pure_reuse_min_s42": E18_OUTPUT_ROOT / "p1_a1_pure_reuse_min/last_ema.pt",
        "a2_urbe_s42": E18_OUTPUT_ROOT / "p1_a2_urbe_s42/last_ema.pt",
        "a5_nocompact_sharp": E18_OUTPUT_ROOT / "p1_a5_nocompact_sharp/last_ema.pt",
        "g2_cvgeo_urbe_s42": E18_OUTPUT_ROOT / "p2_g2_crossview_geo/last_ema.pt",
        "lapa_vq_s42": E18_OUTPUT_ROOT / "p4_ext_lapa_vq_s42/last_ema.pt",
    }
    # Add E19 controlled Pillar 5 & Pillar 2 models if available
    for extra_name in ("p5_g2_preserve_res", "p5_a1_preserve_res", "p2_g2_min_nocycle", "p2_a1_sg_cycle"):
        ep = OUTPUT_ROOT / extra_name / "last_ema.pt"
        if ep.is_file():
            candidates[extra_name] = ep

    out: Dict[str, Any] = {}
    for key, ckpt in candidates.items():
        if not ckpt.is_file():
            continue
        t0 = time.monotonic()
        enc = _load_encoder_only(ckpt, device)

        # Encode source LIBERO val
        Z_src_l = []
        for s in range(0, len(src_sel), 512):
            e = min(s + 512, len(src_sel))
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                b = enc(src_cr[s:e].to(device, dtype=torch.float32), clip_pad_mask=src_cm[s:e].to(device))
            Z_src_l.append(b.float().cpu().numpy())
        Z_src4 = np.concatenate(Z_src_l, axis=0)
        Z_src_f = Z_src4.reshape(len(Z_src4), -1)
        Z_src_op = Z_src4[:, :, :384].reshape(len(Z_src4), -1)
        Z_src_rs = Z_src4[:, :, 384:].reshape(len(Z_src4), -1)

        # Encode LIBERO-Unseen & RLBench-18
        Z_lib4, _ = _encode_clips(enc, lib_u["feats"], lib_u["frame_offsets"], lib_u["ep_lengths"], lib_u["ep_arr"], lib_u["fr_arr"], device)
        Z_rlb4, _ = _encode_clips(enc, rlb["feats"], rlb["frame_offsets"], rlb["ep_lengths"], rlb["ep_arr"], rlb["fr_arr"], device)

        def _domain_block(Z4: np.ndarray, A7_f: np.ndarray, tids: np.ndarray) -> Dict[str, Any]:
            Zf = Z4.reshape(len(Z4), -1)
            Zo = Z4[:, :, :384].reshape(len(Z4), -1)
            Zr = Z4[:, :, 384:].reshape(len(Z4), -1)
            rms_op = float(np.sqrt(np.mean(Zo ** 2)))
            rms_res = float(np.sqrt(np.mean(Zr ** 2)))
            return {
                "probe_full": _probe_au(Zf, A7_f, tids, device),
                "probe_op": _probe_au(Zo, A7_f, tids, device),
                "probe_res": _probe_au(Zr, A7_f, tids, device),
                "erank_full": float(_effective_rank_stats(Zf[:2048], device=device)["erank_energy"]),
                "erank_op": float(_effective_rank_stats(Zo[:2048], device=device)["erank_energy"]),
                "erank_res": float(_effective_rank_stats(Zr[:2048], device=device)["erank_energy"]),
                "res_to_op_rms_ratio": float(rms_res / max(rms_op, 1e-6)),
            }

        rec = {
            "source_libero": _domain_block(Z_src4, src_a7_f, src_tids),
            "unseen_libero": _domain_block(Z_lib4, lib_u["A7_f"], lib_u["tids"]),
            "rlbench_18": _domain_block(Z_rlb4, rlb["A7_f"], rlb["tids"]),
            "spectral_src_to_unseen_libero": _spectral_source_target_audit(
                Z_src_f, Z_lib4.reshape(len(Z_lib4), -1), lib_u["A7_f"], lib_u["tids"], device
            ),
            "spectral_src_to_rlbench": _spectral_source_target_audit(
                Z_src_f, Z_rlb4.reshape(len(Z_rlb4), -1), rlb["A7_f"], rlb["tids"], device
            ),
        }
        out[key] = rec
        sr = rec["source_libero"]
        rb = rec["rlbench_18"]
        sp = rec["spectral_src_to_rlbench"]
        print(
            f"[P5 OOD-Diag:{key:22s}] Src(F/Op/Rs)={sr['probe_full']['r2_100']:.3f}/{sr['probe_op']['r2_100']:.3f}/{sr['probe_res']['r2_100']:.3f} | "
            f"RLB(F/Op/Rs)={rb['probe_full']['r2_100']:.3f}/{rb['probe_op']['r2_100']:.3f}/{rb['probe_res']['r2_100']:.3f} (1%={rb['probe_full']['r2_01']:.3f}) | "
            f"erank(S/R)={sr['erank_full']:.0f}/{rb['erank_full']:.0f} res/op={rb['res_to_op_rms_ratio']:.2f} | "
            f"RLB_Top64={sp['by_k']['top_64']['tgt_au_r2_100']:.3f} Tail64-512={sp['tgt_tail_64_512_au_r2']:.3f} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )
        atomic_write_json(out, args.out_dir / "ood_compactness_diagnosis.json")


if __name__ == "__main__":
    main()
