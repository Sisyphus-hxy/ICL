"""E33 Evaluation Engine — Exact E32 Protocol + Full Covariance Spectrum Diagnostics.

1. Encodes `val_v100`, `s5_train`, and `libero_unseen` for frozen E33 models
   (`B_mean`, `C_unif`, `D_vicreg` across seeds 42/101/202) using exact single-clip
   independent encoding (`local_encoder` frozen, zero predictor/retrieval modules).
2. Runs the EXACT E32 diagnostic functions (`compute_spectral_and_collapse_stats`,
   `compute_geometry_and_controls`, `evaluate_retrieval_and_multiscale`,
   `evaluate_linear_probes`) on the exact E32 `val_v100` & `libero_unseen` kinematics
   and pair benchmarks.
3. Computes full Covariance Spectrum metrics (`cov_spectrum_*.json` & `*.npz`) for ALL
   5 groups (`A_base`, `B_reuse`, `B_mean`, `C_unif`, `D_vicreg`) across all 3 seeds
   and both benchmarks (`val_v100`, `libero_unseen`).
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from e5.train import atomic_torch_save, atomic_write_json
from e9 import DEFAULT_DENSE_CACHE_DIR
from e18 import GEN_CACHE_DIR
from e25.phase_a_retrieval import load_action_stats_and_all_actions, load_shared_segment_context
from e29.eval_representation import encode_all_segments, encode_clips_from_arrays, load_e29_full_model
from e32.run_diagnostics import (
    compute_geometry_and_controls,
    compute_spectral_and_collapse_stats,
    evaluate_linear_probes,
    evaluate_retrieval_and_multiscale,
    extract_repr_array,
)

from . import (
    ALL_GROUPS,
    E32_CACHE_DIR,
    E32_METRICS_DIR,
    E32_PAIRS_DIR,
    E33_EMB_DIR,
    E33_METRICS_DIR,
    GROUP_SPECS,
    REPRS,
    SEEDS,
    TRAIN_GROUPS,
    ckpt_path,
    embedding_path,
    ensure_dirs,
)


def compute_covariance_spectrum(
    Z: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Compute complete covariance eigenvalue spectrum & off-diagonal correlation statistics."""
    zt = torch.from_numpy(Z).to(device=device, dtype=torch.float64)
    N, D = zt.shape
    zc = zt - zt.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(float(N - 1), 1.0)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(0.0).flip(0)
    tot = eigvals.sum().clamp_min(1e-12)
    p = (eigvals / tot).clamp_min(1e-12)
    cum = torch.cumsum(eigvals, dim=0) / tot

    entropy = float(-(p * torch.log(p)).sum().item())
    erank = float(math.exp(entropy))
    pr = float((tot * tot / (eigvals * eigvals).sum().clamp_min(1e-12)).item())

    # Off-diagonal covariance & Pearson correlation statistics
    off = ~torch.eye(D, device=device, dtype=torch.bool)
    cov_off = cov[off]
    cov_off_frob = float(cov_off.square().sum().sqrt().item())
    cov_off_rms = float(cov_off.square().mean().sqrt().item())
    cov_vicreg_term = float((cov_off.square().sum() / float(D)).item())

    vars_d = torch.diag(cov).clamp_min(1e-12)
    stds_d = vars_d.sqrt()
    corr = cov / (stds_d[:, None] * stds_d[None, :])
    corr_off_abs = corr[off].abs()
    mean_abs_corr = float(corr_off_abs.mean().item())
    frac_corr_gt_03 = float((corr_off_abs > 0.3).float().mean().item())
    frac_corr_gt_05 = float((corr_off_abs > 0.5).float().mean().item())

    # Power-law decay exponent alpha over ranks 5..200: log(eig_k) ~ -alpha * log(k)
    ev_np = eigvals.cpu().numpy()
    cum_np = cum.cpu().numpy()
    k_lo, k_hi = 4, min(200, D)
    ks = np.arange(k_lo + 1, k_hi + 1, dtype=np.float64)
    evs_fit = np.maximum(ev_np[k_lo:k_hi], 1e-12)
    slope = float(np.polyfit(np.log(ks), np.log(evs_fit), 1)[0])
    alpha_decay = -slope

    def _k_for(thresh: float) -> int:
        idx = int(np.searchsorted(cum_np, thresh))
        return min(idx + 1, D)

    vars_np = vars_d.cpu().numpy()
    stds_np = stds_d.cpu().numpy()
    summary = {
        "dim": int(D),
        "effective_rank": round(erank, 3),
        "participation_ratio": round(pr, 3),
        "spectral_entropy_nats": round(entropy, 5),
        "powerlaw_alpha_5_200": round(alpha_decay, 5),
        "top1_var_ratio": round(float(cum_np[0]), 5),
        "top10_var_ratio": round(float(cum_np[min(9, D - 1)]), 5),
        "top50_var_ratio": round(float(cum_np[min(49, D - 1)]), 5),
        "top100_var_ratio": round(float(cum_np[min(99, D - 1)]), 5),
        "k_50pct_var": _k_for(0.50),
        "k_80pct_var": _k_for(0.80),
        "k_90pct_var": _k_for(0.90),
        "k_95pct_var": _k_for(0.95),
        "k_99pct_var": _k_for(0.99),
        "cov_offdiag_frob": round(cov_off_frob, 5),
        "cov_offdiag_rms": round(cov_off_rms, 6),
        "cov_vicreg_term": round(cov_vicreg_term, 5),
        "mean_abs_pearson_corr": round(mean_abs_corr, 6),
        "frac_corr_gt_03_pct": round(100.0 * frac_corr_gt_03, 4),
        "frac_corr_gt_05_pct": round(100.0 * frac_corr_gt_05, 4),
        "dim_var_mean": round(float(vars_np.mean()), 6),
        "dim_var_std": round(float(vars_np.std()), 6),
        "dim_var_min": round(float(vars_np.min()), 6),
        "dim_var_max": round(float(vars_np.max()), 6),
        "dim_var_cv": round(float(vars_np.std() / max(float(vars_np.mean()), 1e-12)), 5),
        "dim_std_mean": round(float(stds_np.mean()), 6),
        "dim_std_min": round(float(stds_np.min()), 6),
        "eigval_max": round(float(ev_np[0]), 6),
        "eigval_sum": round(float(ev_np.sum()), 5),
    }
    arrays = {
        "eigvals": ev_np.astype(np.float32),
        "eigvals_norm": (ev_np / max(float(ev_np.sum()), 1e-12)).astype(np.float32),
        "cum_var": cum_np.astype(np.float32),
        "dim_vars": vars_np.astype(np.float32),
    }
    return summary, arrays


def encode_e33_group_seed(
    group_key: str,
    seed: int,
    device: torch.device,
    *,
    ctx: Dict,
    frame_feats_v100: np.ndarray,
    frame_offs_v100: np.ndarray,
    lu_ff: np.ndarray,
    lu_fo: np.ndarray,
    lu_el: np.ndarray,
    lu_seg_ep: np.ndarray,
    lu_seg_fr: np.ndarray,
    force: bool = False,
) -> Path:
    spec = GROUP_SPECS[group_key]
    out_path = embedding_path(group_key, seed)
    if spec.is_e29_ref:
        assert out_path.is_file(), f"Expected existing E32 embedding: {out_path}"
        return out_path
    if (not force) and out_path.is_file():
        print(f"[E33 Encode] Skip existing {out_path.name}", flush=True)
        return out_path

    t0 = time.monotonic()
    cp = ckpt_path(group_key, seed)
    model, pl = load_e29_full_model(cp, device)
    cfg = pl["config"]
    enc = model.local_encoder
    assert not any(p.requires_grad for p in enc.parameters()), "Encoder must be frozen!"
    assert bool(cfg["use_reuse"]) is True
    assert bool(cfg["use_compat"]) is False
    assert bool(cfg["s5_action_supervision"]) is False

    b_val = encode_all_segments(
        enc,
        frame_feats_v100,
        frame_offs_v100,
        ctx["ep_lengths"],
        ctx["seg_ep_ids"],
        ctx["anchor_steps"],
        ctx["val_global_seg_idx"],
        device,
        batch_size=2048,
    )
    b_s5 = encode_all_segments(
        enc,
        frame_feats_v100,
        frame_offs_v100,
        ctx["ep_lengths"],
        ctx["seg_ep_ids"],
        ctx["anchor_steps"],
        ctx["s5_global_seg_idx"],
        device,
        batch_size=2048,
    )
    z_lu_f32, _ = encode_clips_from_arrays(
        enc,
        lu_ff,
        lu_fo,
        lu_el,
        lu_seg_ep,
        lu_seg_fr,
        device,
        batch_size=1024,
    )
    b_lu = torch.from_numpy(z_lu_f32).half()

    payload = {
        "model": group_key,
        "seed": int(seed),
        "ckpt_path": str(cp),
        "config": cfg,
        "val_v100_b_fp16": b_val,
        "s5_train_b_fp16": b_s5,
        "libero_unseen_b_fp16": b_lu,
    }
    atomic_torch_save(payload, out_path)
    print(
        f"[E33 Encode] {group_key} seed={seed} -> val={tuple(b_val.shape)}, s5={tuple(b_s5.shape)}, "
        f"unseen={tuple(b_lu.shape)} in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return out_path


def evaluate_e33_one_bench_repr(
    bench_name: str,
    group_key: str,
    seed: int,
    repr_name: str,
    Z: np.ndarray,
    kin: Dict[str, Any],
    pair_bench: Dict[str, Any],
    device: torch.device,
    *,
    b_tokens_fp16: Optional[torch.Tensor] = None,
    Z_s5: Optional[np.ndarray] = None,
    A10_s5: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    spec = compute_spectral_and_collapse_stats(Z, device, b_tokens_fp16=b_tokens_fp16, repr_name=repr_name)
    geom, saved_dists = compute_geometry_and_controls(Z, kin, pair_bench, device)
    ret, saved_q = evaluate_retrieval_and_multiscale(
        Z, kin, pair_bench, device, save_top10=(repr_name == "z_op")
    )
    probes = evaluate_linear_probes(Z, kin, device, Z_s5=Z_s5, A10_s5=A10_s5, seed=seed)

    arr_path = E33_METRICS_DIR / f"arrays_{bench_name}_{group_key}_seed_{seed}_{repr_name}.npz"
    np.savez_compressed(arr_path, **saved_dists, **saved_q)

    dt = time.monotonic() - t0
    print(
        f"  [{bench_name}] {group_key:8s} s={seed:3d} {repr_name:7s} | "
        f"aniso={geom['alignment_uniformity']['anisotropy_mean_cos_raw']:.4f} "
        f"unif={geom['alignment_uniformity']['uniformity_t2_raw']:.3f} "
        f"erank={spec['effective_rank']:6.1f} | "
        f"xsc/same={geom['ratios_and_aurocs']['ratio_xscene_vs_samescene_raw']:.3f} "
        f"AUC_bv={geom['ratios_and_aurocs']['auroc_beh_over_vis_2x2_raw']:.4f} | "
        f"xsc_mAP={ret['retrieval']['cross_scene']['mAP_pct']:5.1f}% "
        f"xobj_mAP={ret['retrieval']['cross_object']['mAP_pct']:5.1f}% | "
        f"ActR2={probes['action_probe']['disjoint_split_r2_all']:.4f} "
        f"ObjR2={probes['obj_motion_probe']['r2_all_12d']:.4f} "
        f"StgF1={probes['manip_stage_probe']['macro_f1_pct']:5.1f}% ({dt:.1f}s)",
        flush=True,
    )
    return {
        "benchmark": bench_name,
        "model": group_key,
        "seed": int(seed),
        "repr": repr_name,
        "spectral_collapse": spec,
        "geometry_controls": geom,
        "retrieval_multiscale": ret,
        "linear_probes": probes,
        "elapsed_sec": round(dt, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", nargs="+", default=list(ALL_GROUPS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(
        f"[E33 Eval] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})",
        flush=True,
    )

    # Check if any newly trained groups need encoding
    need_encode = [
        (g, s)
        for g in args.groups
        for s in args.seeds
        if (not GROUP_SPECS[g].is_e29_ref) and (args.force or not embedding_path(g, s).is_file())
    ]

    ctx = load_shared_segment_context()
    val_kin = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
    val_pairs = torch.load(E32_PAIRS_DIR / "val_v100_pairs.pt", map_location="cpu", weights_only=False)
    lu_kin = torch.load(E32_CACHE_DIR / "libero_unseen_kinematics.pt", map_location="cpu", weights_only=False)
    lu_pairs = torch.load(E32_PAIRS_DIR / "libero_unseen_pairs.pt", map_location="cpu", weights_only=False)

    if need_encode:
        frame_feats_v100 = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
        frame_offs_v100 = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
        lu_dir = GEN_CACHE_DIR / "libero_unseen"
        lu_ff = np.load(lu_dir / "frame_features.npy", mmap_mode="r")
        lu_fo = np.load(lu_dir / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
        lu_el = np.load(lu_dir / "ep_lengths.npy", allow_pickle=False).astype(np.int64)
        for g, s in need_encode:
            encode_e33_group_seed(
                g,
                s,
                device,
                ctx=ctx,
                frame_feats_v100=frame_feats_v100,
                frame_offs_v100=frame_offs_v100,
                lu_ff=lu_ff,
                lu_fo=lu_fo,
                lu_el=lu_el,
                lu_seg_ep=lu_kin["ep_ids"],
                lu_seg_fr=lu_kin["seg_starts"],
                force=args.force,
            )

    _, a10_all, _, _ = load_action_stats_and_all_actions(ctx)
    A10_s5 = a10_all[ctx["s5_global_seg_idx"]].reshape(len(ctx["s5_global_seg_idx"]), -1).astype(np.float32)

    for g in args.groups:
        spec = GROUP_SPECS[g]
        for s in args.seeds:
            emb_p = embedding_path(g, s)
            emb = torch.load(emb_p, map_location="cpu", weights_only=False)
            b_val = emb["val_v100_b_fp16"]
            b_s5 = emb["s5_train_b_fp16"]
            b_lu = emb["libero_unseen_b_fp16"]

            # 1. Always compute full Covariance Spectrum on z_op for ALL 5 groups!
            cov_json = E33_METRICS_DIR / f"cov_spectrum_{g}_seed_{s}.json"
            if args.force or not cov_json.is_file():
                z_val_op = extract_repr_array(b_val, "z_op")
                z_lu_op = extract_repr_array(b_lu, "z_op")
                cs_val, arr_val = compute_covariance_spectrum(z_val_op, device)
                cs_lu, arr_lu = compute_covariance_spectrum(z_lu_op, device)
                np.savez_compressed(E33_METRICS_DIR / f"cov_spectrum_val_v100_{g}_seed_{s}.npz", **arr_val)
                np.savez_compressed(E33_METRICS_DIR / f"cov_spectrum_libero_unseen_{g}_seed_{s}.npz", **arr_lu)
                atomic_write_json(
                    {"model": g, "seed": int(s), "val_v100": cs_val, "libero_unseen": cs_lu},
                    cov_json,
                )
                print(
                    f"[E33 CovSpec] {g:8s} s={s:3d} | val: erank={cs_val['effective_rank']:.1f} "
                    f"k90={cs_val['k_90pct_var']} |r|={cs_val['mean_abs_pearson_corr']:.4f} "
                    f"cov_rms={cs_val['cov_offdiag_rms']:.5f} | unseen: erank={cs_lu['effective_rank']:.1f} "
                    f"k90={cs_lu['k_90pct_var']} |r|={cs_lu['mean_abs_pearson_corr']:.4f}",
                    flush=True,
                )

            # 2. For E29 refs (A_base, B_reuse), E32 already ran full diagnostics!
            if spec.is_e29_ref:
                e32_m = E32_METRICS_DIR / f"metrics_{g}_seed_{s}.json"
                assert e32_m.is_file(), f"Missing E32 metrics file: {e32_m}"
                continue

            # 3. For newly trained E33 groups (B_mean, C_unif, D_vicreg), run full E32 diagnostics!
            out_json = E33_METRICS_DIR / f"metrics_{g}_seed_{s}.json"
            if (not args.force) and out_json.is_file():
                print(f"[E33 Eval] Skip existing {out_json.name}", flush=True)
                continue

            print(f"\n=== E33 Full E32-Protocol Evaluation: {g} (seed={s}) ===", flush=True)
            out_payload: Dict[str, Any] = {
                "model": g,
                "seed": int(s),
                "ckpt_path": emb["ckpt_path"],
                "val_v100": {},
                "libero_unseen": {},
            }
            for rname in REPRS:
                Z_val = extract_repr_array(b_val, rname)
                Z_s5 = extract_repr_array(b_s5, rname)
                Z_lu = extract_repr_array(b_lu, rname)

                out_payload["val_v100"][rname] = evaluate_e33_one_bench_repr(
                    "val_v100",
                    g,
                    s,
                    rname,
                    Z_val,
                    val_kin,
                    val_pairs,
                    device,
                    b_tokens_fp16=b_val,
                    Z_s5=Z_s5,
                    A10_s5=A10_s5,
                )
                out_payload["libero_unseen"][rname] = evaluate_e33_one_bench_repr(
                    "libero_unseen",
                    g,
                    s,
                    rname,
                    Z_lu,
                    lu_kin,
                    lu_pairs,
                    device,
                    b_tokens_fp16=b_lu,
                )
            atomic_write_json(out_payload, out_json)
            print(f"[E33 Eval] Saved {out_json.name}", flush=True)


if __name__ == "__main__":
    main()
