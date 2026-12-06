"""E34 Phase C: Comprehensive Representation, Global Geometry & Cross-Dataset Geometry Evaluation.

Evaluates all Phase C ablation encoders (`A_multi_reuse`, `B_multi_within`, `C_multi_noreuse`,
`D_multi_domainmean`) alongside reused references (`E34_multi_B_mean`, `E33_B_mean`, `E29_B_reuse`)
under 100% identical held-out Val/Test protocols across all 3 benchmarks + `libero_unseen`:

  1. Behavior Representation:
       - Action Probe R^2 (Chain val_v100, libero_unseen, Combination Val & Unseen-10 S5,
         RLBench S5 Val & Test & 12->6 held-out unseen tasks)
       - 3D Object Motion R^2 (Chain 12D, libero_unseen 12D, Combination 12D, RLBench 3D Scene Flow)
       - Contact Macro-F1 & Manipulation Stage Macro-F1 (all datasets)
       - Cross-Scene / Cross-Object Retrieval mAP (Chain, libero_unseen) & Cross-Task/Var R@1 (Combo, RLBench)
  2. Global Geometry (per dataset & pooled):
       - Anisotropy, Effective Rank, Participation Ratio, Uniformity (raw & centered)
       - Explicit Feature Covariance (`cov_diag_mean`, `cov_off_rms`, `cov_off_abs_mean`,
         `vicreg_l_cov`, `corr_off_rms`, `top1_eig_ratio`, `top10_eig_ratio`)
       - Dataset Identity Probe (3-way & pairwise, raw `z_op` / `z_full` / CLIP `v0`, plus
         domain-centered `z_op` diagnostic!)
  3. Cross-Dataset Geometry:
       - Pairwise Dataset Centroid Cosine & Linear MMD^2
       - Raw Cross-Dataset kNN@1/@10 (plus centered kNN@1/@10 diagnostic)
       - Raw & Centered Cross-Dataset Retrieval across all 6 directed pairs (`dz`, `stage`, `grip`)
       - Cross-Dataset Donor Utility:
           (a) `reuse_module` 3x3 donor routing weights & cross-dataset forward prediction error reduction
           (b) Encoder-native `lam_dyn_pred` cross-dataset forward prediction error reduction
               (raw cosine top-16 & centered cosine top-16 vs random donor & same-dataset donor),
               ensuring 100% fair comparison including Group C (`C_multi_noreuse`)!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_write_json
from e9 import DEFAULT_DENSE_CACHE_DIR
from e16.video_relations import compute_clip_state_change_targets
from e18 import GEN_CACHE_DIR
from e25.phase_a_retrieval import load_action_stats_and_all_actions, load_shared_segment_context
from e29.eval_representation import (
    encode_all_segments,
    encode_clips_from_arrays,
    fit_gpu_linear_classifier,
)
from e29.model import E29BehaviorModel


def _load_full_model(ckpt_path: Path, device: torch.device):
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = pl["config"]
    model = E29BehaviorModel(
        use_reuse=bool(cfg.get("use_reuse", "reuse_module" in pl)),
        use_compat=bool(cfg.get("use_compat", False)),
        init_seed=int(cfg.get("seed", 42)),
        max_skew_alpha=float(cfg.get("max_skew_alpha", 0.10)),
        dropout=0.0,
    )
    model.load_state_dict(pl["model"], strict=True)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, pl
from e30.eval_probes import eval_combination_probes, eval_rlbench_complementary_probes
from e32.run_diagnostics import (
    compute_geometry_and_controls,
    compute_spectral_and_collapse_stats,
    evaluate_linear_probes,
    evaluate_retrieval_and_multiscale,
    extract_repr_array,
    l2_normalize_np,
)

from e34 import (
    E30_COMBO_CACHE_DIR,
    E30_RLBENCH_CACHE_DIR,
    E32_CACHE_DIR,
    E32_PAIRS_DIR,
    OP_DIM,
)
from e34.eval_repr_multidata import (
    _build_rlbench_eval_kinematics,
    _classify_kinematic_stage_and_grip,
    _eval_within_dataset_probes_and_retrieval,
    _extract_combo_test_3d_kinematics,
    _gather_clip_rgb_sample,
)

from . import (
    ALL_MULTI_GROUPS,
    PHASE_C_REPR_DIR,
    ensure_phase_c_dirs,
    phase_c_encoder_ckpt,
)


def _compute_geom_and_cov_metrics(Z: np.ndarray, device: torch.device, seed: int = 42) -> Dict[str, float]:
    """Effective Rank, Participation Ratio, Anisotropy, Uniformity (raw & centered), and Feature Covariance."""
    zt = torch.from_numpy(Z).to(device=device, dtype=torch.float64)
    N, D = zt.shape
    zc = zt - zt.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(float(N - 1), 1.0)
    ev = torch.linalg.eigvalsh(cov).clamp_min(0.0).flip(0)
    tot = ev.sum().clamp_min(1e-12)
    p = (ev / tot).clamp_min(1e-12)
    erank = float(torch.exp(-(p * torch.log(p)).sum()).item())
    pr = float((tot * tot / (ev * ev).sum().clamp_min(1e-12)).item())
    top1_eig_ratio = float((ev[0] / tot).item())
    top10_eig_ratio = float((ev[: min(10, D)].sum() / tot).item())

    # Explicit feature covariance metrics
    diag = torch.diag(cov).clamp_min(0.0)
    off = ~torch.eye(D, device=device, dtype=torch.bool)
    cov_off = cov[off]
    cov_diag_mean = float(diag.mean().item())
    cov_diag_std = float(diag.std(unbiased=False).item())
    cov_off_rms = float(cov_off.square().mean().sqrt().item())
    cov_off_abs_mean = float(cov_off.abs().mean().item())
    vicreg_l_cov = float((cov_off.square().sum() / float(D)).item())

    std = diag.sqrt().clamp_min(1e-6)
    corr = cov / (std[:, None] * std[None, :])
    corr_off_rms = float(corr[off].square().mean().sqrt().item())

    zn = F.normalize(zt.float(), dim=-1, eps=1e-6)
    aniso = float((zn.mean(dim=0).square().sum().item() * N - 1.0) / max(N - 1, 1))

    # Exact uniformity on up to 4096 random subsample (deterministic seed)
    rng = np.random.default_rng(seed)
    m = min(4096, N)
    sub = rng.choice(N, size=m, replace=False) if m < N else np.arange(N)
    zs = zn[sub]
    sim = zs @ zs.T
    sqd = (2.0 - 2.0 * sim).clamp_min(0.0)
    off_m = ~torch.eye(m, device=device, dtype=torch.bool)
    unif_raw = float((torch.logsumexp(-2.0 * sqd[off_m], dim=0) - math.log(int(off_m.sum().item()))).item())

    zsc = F.normalize(zc.float()[sub], dim=-1, eps=1e-6)
    simc = zsc @ zsc.T
    sqdc = (2.0 - 2.0 * simc).clamp_min(0.0)
    unif_cent = float((torch.logsumexp(-2.0 * sqdc[off_m], dim=0) - math.log(int(off_m.sum().item()))).item())

    return {
        "effective_rank": round(erank, 2),
        "participation_ratio": round(pr, 2),
        "anisotropy_raw": round(aniso, 5),
        "uniformity_raw": round(unif_raw, 4),
        "uniformity_centered": round(unif_cent, 4),
        "cov_diag_mean": round(cov_diag_mean, 5),
        "cov_diag_std": round(cov_diag_std, 5),
        "cov_off_rms": round(cov_off_rms, 5),
        "cov_off_abs_mean": round(cov_off_abs_mean, 5),
        "vicreg_l_cov": round(vicreg_l_cov, 4),
        "corr_off_rms": round(corr_off_rms, 5),
        "top1_eig_ratio": round(top1_eig_ratio, 5),
        "top10_eig_ratio": round(top10_eig_ratio, 5),
    }


def _eval_cross_dataset_geometry_and_utility(
    ds_packs: Dict[str, Dict[str, Any]],
    model: torch.nn.Module,
    device: torch.device,
    n_per_ds: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Cross-dataset geometry, raw & centered retrieval, DS-ID probe, and both reuse_module & LAM-native donor utility."""
    ds_names = ("chain", "combination", "rlbench")
    rng = np.random.default_rng(seed + 3499)

    sub: Dict[str, Dict[str, np.ndarray]] = {}
    for name in ds_names:
        pk = ds_packs[name]
        N = len(pk["Z_op"])
        m = min(n_per_ds, N)
        idx = rng.choice(N, size=m, replace=False) if m < N else np.arange(N)
        sub[name] = {k: v[idx] for k, v in pk.items() if isinstance(v, np.ndarray)}

    # 1. Pooled 3-dataset geometry (raw & per-domain-centered diagnostic)
    Zop_pool = np.concatenate([sub[n]["Z_op"] for n in ds_names], axis=0)
    Zop_cent_pool = np.concatenate(
        [sub[n]["Z_op"] - sub[n]["Z_op"].mean(axis=0, keepdims=True) for n in ds_names], axis=0
    )
    Zfull_pool = np.concatenate([sub[n]["Z_full"] for n in ds_names], axis=0)
    V0_pool = np.concatenate([sub[n]["V0"] for n in ds_names], axis=0)
    ds_labels = np.concatenate([np.full(len(sub[n]["Z_op"]), i, dtype=np.int64) for i, n in enumerate(ds_names)])
    ep_pool = np.concatenate([sub[n]["ep_id"] + i * 100000 for i, n in enumerate(ds_names)])

    pooled_geom_zop = _compute_geom_and_cov_metrics(Zop_pool, device, seed=seed)
    pooled_geom_zop_domcent = _compute_geom_and_cov_metrics(Zop_cent_pool, device, seed=seed)
    pooled_geom_full = _compute_geom_and_cov_metrics(Zfull_pool, device, seed=seed)

    # 2. Dataset Identity Probe (episode-disjoint 50/50 split) on raw z_op, centered z_op, z_full, CLIP v0
    uniq_ep = np.unique(ep_pool)
    perm_ep = rng.permutation(uniq_ep)
    tr_ep_set = set(perm_ep[: len(perm_ep) // 2].tolist())
    tr_m = np.array([int(e) in tr_ep_set for e in ep_pool], dtype=bool)
    te_m = ~tr_m

    def _id_probe(X: np.ndarray, y: np.ndarray, n_cls: int) -> float:
        pred = fit_gpu_linear_classifier(X[tr_m], y[tr_m], X[te_m], num_classes=n_cls, device=device, seed=seed)
        return round(100.0 * float((pred == y[te_m]).mean()), 2)

    id_3way = {
        "z_op_acc_pct": _id_probe(Zop_pool, ds_labels, 3),
        "z_op_dom_centered_acc_pct": _id_probe(Zop_cent_pool, ds_labels, 3),
        "z_full_acc_pct": _id_probe(Zfull_pool, ds_labels, 3),
        "clip_v0_acc_pct": _id_probe(V0_pool, ds_labels, 3),
    }

    # Pairwise Dataset Identity Probe + Centroid Cosine + Linear MMD^2
    zn_by_ds = {n: torch.from_numpy(l2_normalize_np(sub[n]["Z_op"])).to(device) for n in ds_names}
    pairwise_domain: Dict[str, Any] = {}
    for i in range(3):
        for j in range(i + 1, 3):
            ni, nj = ds_names[i], ds_names[j]
            mask_ij = (ds_labels == i) | (ds_labels == j)
            y_ij = (ds_labels[mask_ij] == j).astype(np.int64)
            tr_ij = tr_m[mask_ij]
            te_ij = te_m[mask_ij]
            p_op = fit_gpu_linear_classifier(
                Zop_pool[mask_ij][tr_ij], y_ij[tr_ij], Zop_pool[mask_ij][te_ij], num_classes=2, device=device, seed=seed
            )
            p_v0 = fit_gpu_linear_classifier(
                V0_pool[mask_ij][tr_ij], y_ij[tr_ij], V0_pool[mask_ij][te_ij], num_classes=2, device=device, seed=seed
            )
            mu_i = zn_by_ds[ni].mean(dim=0)
            mu_j = zn_by_ds[nj].mean(dim=0)
            centroid_cos = float(F.cosine_similarity(mu_i[None], mu_j[None]).item())
            mmd_lin = float((mu_i - mu_j).square().sum().item())
            pairwise_domain[f"{ni}_vs_{nj}"] = {
                "z_op_id_acc_pct": round(100.0 * float((p_op == y_ij[te_ij]).mean()), 2),
                "clip_v0_id_acc_pct": round(100.0 * float((p_v0 == y_ij[te_ij]).mean()), 2),
                "centroid_cosine_zop": round(centroid_cos, 4),
                "linear_mmd2_zop": round(mmd_lin, 5),
                "centroid_norm_i": round(float(mu_i.norm().item()), 4),
                "centroid_norm_j": round(float(mu_j.norm().item()), 4),
            }

    # Pooled kNN cross-dataset neighbor fraction (BOTH raw and per-domain-centered diagnostic!)
    ep_t = torch.from_numpy(ep_pool).to(device)
    ds_t = torch.from_numpy(ds_labels).to(device)

    def _pooled_xds_knn(Z_arr: np.ndarray) -> Tuple[float, float]:
        zn = torch.from_numpy(l2_normalize_np(Z_arr)).to(device)
        sim = zn @ zn.T
        sim.masked_fill_(ep_t[:, None] == ep_t[None, :], -1e9)
        t1 = sim.argmax(dim=-1)
        t10 = sim.topk(10, dim=-1).indices
        f1 = 100.0 * float((ds_t[t1] != ds_t).float().mean().item())
        f10 = 100.0 * float((ds_t[t10] != ds_t[:, None]).float().mean().item())
        return round(f1, 2), round(f10, 2)

    raw_knn1, raw_knn10 = _pooled_xds_knn(Zop_pool)
    cent_knn1, cent_knn10 = _pooled_xds_knn(Zop_cent_pool)

    # 3. Cross-Dataset Retrieval (all 6 directed pairs A -> B, raw & domain-centered!)
    cross_ret: Dict[str, Any] = {}
    zn_cent_by_ds = {
        n: F.normalize(
            torch.from_numpy(sub[n]["Z_op"]).to(device)
            - torch.from_numpy(sub[n]["Z_op"]).to(device).mean(dim=0, keepdim=True),
            dim=-1,
            eps=1e-6,
        )
        for n in ds_names
    }

    for src in ds_names:
        for dst in ds_names:
            if src == dst:
                continue
            pair_key = f"{src}_to_{dst}"
            s_pk, d_pk = sub[src], sub[dst]
            sim_raw = (zn_by_ds[src] @ zn_by_ds[dst].T).cpu().numpy()
            top1 = np.argmax(sim_raw, axis=1)
            top5 = np.argpartition(-sim_raw, 5, axis=1)[:, :5]

            sim_cent = (zn_cent_by_ds[src] @ zn_cent_by_ds[dst].T).cpu().numpy()
            top1_c = np.argmax(sim_cent, axis=1)
            top5_c = np.argpartition(-sim_cent, 5, axis=1)[:, :5]

            rand_grip = float(np.mean(s_pk["grip_bin"][:, None] == d_pk["grip_bin"][None, :]))
            rand_stage = float(np.mean(s_pk["manip_stage"][:, None] == d_pk["manip_stage"][None, :]))

            s_dz = s_pk["dz"]
            d_dz = d_pk["dz"]
            s_act = np.abs(s_dz) > np.percentile(np.abs(s_dz), 40)
            dz_agree_raw = float(np.mean(np.sign(s_dz[s_act]) == np.sign(d_dz[top1[s_act]])))
            dz_agree_cent = float(np.mean(np.sign(s_dz[s_act]) == np.sign(d_dz[top1_c[s_act]])))
            dz_rand = float(np.mean(np.sign(s_dz[s_act])[:, None] == np.sign(d_dz)[None, :]))

            stage_r1 = float(np.mean(s_pk["manip_stage"] == d_pk["manip_stage"][top1]))
            stage_r5 = float(np.mean(np.any(s_pk["manip_stage"][:, None] == d_pk["manip_stage"][top5], axis=1)))
            stage_r1_c = float(np.mean(s_pk["manip_stage"] == d_pk["manip_stage"][top1_c]))
            stage_r5_c = float(np.mean(np.any(s_pk["manip_stage"][:, None] == d_pk["manip_stage"][top5_c], axis=1)))

            grip_r1 = float(np.mean(s_pk["grip_bin"] == d_pk["grip_bin"][top1]))
            grip_r1_c = float(np.mean(s_pk["grip_bin"] == d_pk["grip_bin"][top1_c]))
            gphase_r1 = float(np.mean(s_pk["grip_phase"] == d_pk["grip_phase"][top1]))
            gphase_r1_c = float(np.mean(s_pk["grip_phase"] == d_pk["grip_phase"][top1_c]))

            cross_ret[pair_key] = {
                "raw_top1_cos": round(float(np.max(sim_raw, axis=1).mean()), 4),
                "centered_top1_cos": round(float(np.max(sim_cent, axis=1).mean()), 4),
                "grip_state_r1_pct": round(100.0 * grip_r1, 2),
                "grip_state_r1_centered_pct": round(100.0 * grip_r1_c, 2),
                "grip_state_random_pct": round(100.0 * rand_grip, 2),
                "grip_phase_r1_pct": round(100.0 * gphase_r1, 2),
                "grip_phase_r1_centered_pct": round(100.0 * gphase_r1_c, 2),
                "manip_stage_r1_pct": round(100.0 * stage_r1, 2),
                "manip_stage_r5_pct": round(100.0 * stage_r5, 2),
                "manip_stage_r1_centered_pct": round(100.0 * stage_r1_c, 2),
                "manip_stage_r5_centered_pct": round(100.0 * stage_r5_c, 2),
                "manip_stage_random_pct": round(100.0 * rand_stage, 2),
                "vertical_dz_sign_r1_pct": round(100.0 * dz_agree_raw, 2),
                "vertical_dz_sign_r1_centered_pct": round(100.0 * dz_agree_cent, 2),
                "vertical_dz_sign_random_pct": round(100.0 * dz_rand, 2),
            }

    # 4. Cross-Dataset Donor Utility:
    #    (a) reuse_module 3x3 routing weights + cross-dataset forward prediction transfer
    #    (b) Encoder-native LAM forward predictor (`lam_dyn_proj + lam_dyn_pred`) with raw & centered
    #        cosine top-16 donors (100% fair across all 5 groups including C_multi_noreuse!)
    m_sub = 192
    z_l, ep_l, ds_l, rgb_l, pad_l = [], [], [], [], []
    for di, name in enumerate(ds_names):
        z_l.append(torch.from_numpy(sub[name]["Z_op"][:m_sub]).to(device))
        ep_l.append(torch.from_numpy(sub[name]["ep_id"][:m_sub] + di * 100000).to(device))
        ds_l.append(torch.full((m_sub,), di, dtype=torch.long, device=device))
        rgb_l.append(torch.from_numpy(sub[name]["clip_rgb"][:m_sub]).to(device))
        pad_l.append(torch.from_numpy(sub[name]["clip_pad"][:m_sub]).to(device))
    Z_r = torch.cat(z_l, dim=0)
    EP_r = torch.cat(ep_l, dim=0)
    DS_r = torch.cat(ds_l, dim=0)
    RGB_r = torch.cat(rgb_l, dim=0)
    PAD_r = torch.cat(pad_l, dim=0)

    donor_mat = np.zeros((3, 3), dtype=np.float64)
    cross_ds_reuse_red: Dict[str, Any] = {}
    lam_native_raw_red: Dict[str, Any] = {}
    lam_native_cent_red: Dict[str, Any] = {}
    raw_cos_donor_mat = np.zeros((3, 3), dtype=np.float64)

    with torch.no_grad():
        tg = compute_clip_state_change_targets(RGB_r, PAD_r, None)
        v0 = tg["v0"].float()
        dv = tg["delta_v_seg"].float()
        sv = tg["seg_valid"].float()

        def _seg_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
            return float((((pred - target).square().mean((2, 3)) * mask).sum() / mask.sum().clamp_min(1.0)).item())

        def _lam_pred(v0_in: torch.Tensor, z_in: torch.Tensor) -> torch.Tensor:
            u_dyn = model.urbe.lam_dyn_proj(z_in.float().reshape(z_in.shape[0], -1))
            pdv, _ = model.urbe.lam_dyn_pred(v0_in, u_dyn)
            return pdv.float()

        # Raw cosine top-16 3x3 routing matrix (encoder-native)
        valid_all = EP_r[:, None] != EP_r[None, :]
        zn_r = F.normalize(Z_r.float(), dim=-1, eps=1e-6)
        sim_all = (zn_r @ zn_r.T).masked_fill(~valid_all, -1e4)
        tk_all = sim_all.topk(16, dim=-1).values[:, -1:]
        W_cos_all = torch.softmax(sim_all.masked_fill(sim_all < tk_all, -1e4) / 0.07, dim=-1)
        for qd in range(3):
            qm = DS_r == qd
            for dd in range(3):
                dm = DS_r == dd
                raw_cos_donor_mat[qd, dd] = float(W_cos_all[qm][:, dm].sum(dim=-1).mean().item())

        # Deterministic random permutation generator for fair random donor baseline
        g_rnd = torch.Generator(device=device)
        g_rnd.manual_seed(seed + 9999)

        # (a) Reuse module diagnostics
        if getattr(model, "reuse_module", None) is not None:
            W_all, _, _ = model.reuse_module.compute_relation_weights(Z_r, valid_all)
            for qd in range(3):
                qm = DS_r == qd
                for dd in range(3):
                    dm = DS_r == dd
                    donor_mat[qd, dd] = float(W_all[qm][:, dm].sum(dim=-1).mean().item())

            for qd, qn in enumerate(ds_names):
                qm = DS_r == qd
                pred_self, _ = model.reuse_module.forward_pred(v0[qm], Z_r[qm])
                mse_self = _seg_mse(pred_self, dv[qm], sv[qm])
                # Also same-dataset diff-ep donor baseline (within-dataset reference)
                valid_same = (EP_r[qm][:, None] != EP_r[qm][None, :])
                W_same, _, _ = model.reuse_module.compute_relation_weights(Z_r[qm], valid_same)
                pred_same, _ = model.reuse_module.forward_pred(v0[qm], W_same @ Z_r[qm])
                mse_same = _seg_mse(pred_same, dv[qm], sv[qm])

                for dd, dn in enumerate(ds_names):
                    if qd == dd:
                        continue
                    dm = DS_r == dd
                    qn_v = F.normalize(model.reuse_module.q_proj(Z_r[qm]), dim=-1)
                    kn_v = F.normalize(model.reuse_module.k_proj(Z_r[dm]), dim=-1)
                    temp = model.reuse_module.log_temp.exp().clamp(0.05, 0.5)
                    logits = (qn_v @ kn_v.T) / temp
                    k_eff = min(16, logits.shape[1])
                    tk = logits.topk(k_eff, dim=-1)
                    w_qd = torch.softmax(tk.values, dim=-1)
                    z_don = (w_qd.unsqueeze(-1) * Z_r[dm][tk.indices]).sum(dim=1)
                    pred_xds, _ = model.reuse_module.forward_pred(v0[qm], z_don)
                    mse_xds = _seg_mse(pred_xds, dv[qm], sv[qm])

                    rand_perm = torch.randperm(int(dm.sum()), generator=g_rnd, device=device)[: int(qm.sum())]
                    pred_rnd, _ = model.reuse_module.forward_pred(v0[qm], Z_r[dm][rand_perm])
                    mse_rnd = _seg_mse(pred_rnd, dv[qm], sv[qm])
                    red_pct = 100.0 * (mse_rnd - mse_xds) / max(mse_rnd, 1e-12)
                    cross_ds_reuse_red[f"{qn}_from_{dn}"] = {
                        "self_mse": round(mse_self, 6),
                        "same_ds_donor_mse": round(mse_same, 6),
                        "cross_ds_donor_mse": round(mse_xds, 6),
                        "random_ds_donor_mse": round(mse_rnd, 6),
                        "error_reduction_vs_rand_pct": round(red_pct, 2),
                    }

        # (b) Encoder-native LAM forward predictor donor utility (raw cosine & centered cosine!)
        z_cent_by_d = {}
        z_mean_by_d = {}
        for di in range(3):
            dm = DS_r == di
            mu_d = Z_r[dm].mean(dim=0, keepdim=True)
            z_mean_by_d[di] = mu_d
            z_cent_by_d[di] = F.normalize(Z_r[dm] - mu_d, dim=-1, eps=1e-6)

        for qd, qn in enumerate(ds_names):
            qm = DS_r == qd
            mse_self = _seg_mse(_lam_pred(v0[qm], Z_r[qm]), dv[qm], sv[qm])
            # Within-dataset raw cosine top-16 donor
            sim_s = (zn_r[qm] @ zn_r[qm].T).masked_fill(EP_r[qm][:, None] == EP_r[qm][None, :], -1e4)
            tk_s = sim_s.topk(16, dim=-1)
            w_s = torch.softmax(tk_s.values / 0.07, dim=-1)
            z_don_same = (w_s.unsqueeze(-1) * Z_r[qm][tk_s.indices]).sum(dim=1)
            mse_same = _seg_mse(_lam_pred(v0[qm], z_don_same), dv[qm], sv[qm])

            for dd, dn in enumerate(ds_names):
                if qd == dd:
                    continue
                dm = DS_r == dd
                rand_perm = torch.randperm(int(dm.sum()), generator=g_rnd, device=device)[: int(qm.sum())]
                mse_rnd = _seg_mse(_lam_pred(v0[qm], Z_r[dm][rand_perm]), dv[qm], sv[qm])

                # Raw cosine cross-dataset top-16 donor (direct substitution of donor z_op)
                sim_raw_qd = zn_r[qm] @ zn_r[dm].T
                tk_r = sim_raw_qd.topk(16, dim=-1)
                w_r = torch.softmax(tk_r.values / 0.07, dim=-1)
                z_don_raw = (w_r.unsqueeze(-1) * Z_r[dm][tk_r.indices]).sum(dim=1)
                mse_xds_raw = _seg_mse(_lam_pred(v0[qm], z_don_raw), dv[qm], sv[qm])
                lam_native_raw_red[f"{qn}_from_{dn}"] = {
                    "self_mse": round(mse_self, 6),
                    "same_ds_donor_mse": round(mse_same, 6),
                    "cross_ds_donor_mse": round(mse_xds_raw, 6),
                    "random_ds_donor_mse": round(mse_rnd, 6),
                    "error_reduction_vs_rand_pct": round(100.0 * (mse_rnd - mse_xds_raw) / max(mse_rnd, 1e-12), 2),
                }

                # Domain-centered diagnostic: retrieve in centered space & recenter donor into query domain mean
                sim_c_qd = z_cent_by_d[qd] @ z_cent_by_d[dd].T
                tk_c = sim_c_qd.topk(16, dim=-1)
                w_c = torch.softmax(tk_c.values / 0.07, dim=-1)
                z_don_c_raw = (w_c.unsqueeze(-1) * (Z_r[dm][tk_c.indices] - z_mean_by_d[dd] + z_mean_by_d[qd])).sum(dim=1)
                mse_xds_cent = _seg_mse(_lam_pred(v0[qm], z_don_c_raw), dv[qm], sv[qm])
                lam_native_cent_red[f"{qn}_from_{dn}"] = {
                    "self_mse": round(mse_self, 6),
                    "cross_ds_donor_mse": round(mse_xds_cent, 6),
                    "random_ds_donor_mse": round(mse_rnd, 6),
                    "error_reduction_vs_rand_pct": round(100.0 * (mse_rnd - mse_xds_cent) / max(mse_rnd, 1e-12), 2),
                }

    return {
        "pooled_geometry_zop": pooled_geom_zop,
        "pooled_geometry_zop_dom_centered": pooled_geom_zop_domcent,
        "pooled_geometry_full": pooled_geom_full,
        "dataset_identity_probe_3way": id_3way,
        "pairwise_domain_shift": pairwise_domain,
        "pooled_knn_cross_dataset_top1_pct": raw_knn1,
        "pooled_knn_cross_dataset_top10_pct": raw_knn10,
        "pooled_knn_cross_dataset_centered_top1_pct": cent_knn1,
        "pooled_knn_cross_dataset_centered_top10_pct": cent_knn10,
        "cross_dataset_retrieval": cross_ret,
        "reuse_module_3x3_donor_weights": {
            "order": list(ds_names),
            "matrix": [[round(float(x), 4) for x in row] for row in donor_mat.tolist()],
            "cross_dataset_total_weight_pct": round(100.0 * float(1.0 - np.trace(donor_mat) / 3.0), 2),
        },
        "raw_cosine_3x3_donor_weights": {
            "order": list(ds_names),
            "matrix": [[round(float(x), 4) for x in row] for row in raw_cos_donor_mat.tolist()],
            "cross_dataset_total_weight_pct": round(100.0 * float(1.0 - np.trace(raw_cos_donor_mat) / 3.0), 2),
        },
        "cross_dataset_reuse_forward_transfer": cross_ds_reuse_red,
        "cross_dataset_lam_native_raw_transfer": lam_native_raw_red,
        "cross_dataset_lam_native_centered_transfer": lam_native_cent_red,
    }


def evaluate_encoder_phase_c(
    name: str,
    ckpt_path: Path,
    device: torch.device,
    *,
    ctx: Dict[str, Any],
    v100_ff: np.ndarray,
    v100_fo: np.ndarray,
    v100_kin: Dict[str, Any],
    v100_pairs: Dict[str, Any],
    v100_a10_s5: np.ndarray,
    lu_ff: np.ndarray,
    lu_fo: np.ndarray,
    lu_el: np.ndarray,
    lu_kin: Dict[str, Any],
    lu_pairs: Dict[str, Any],
    combo_kin: Dict[str, Any],
    rlb_kin: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.monotonic()
    print(f"\n[PhaseC ReprEval] === Evaluating {name} ({ckpt_path}) ===", flush=True)
    model, _ = _load_full_model(ckpt_path, device)
    enc = model.local_encoder
    assert not any(p.requires_grad for p in enc.parameters())

    # 1. Chain val_v100 & S5
    b_val = encode_all_segments(
        enc, v100_ff, v100_fo, ctx["ep_lengths"], ctx["seg_ep_ids"], ctx["anchor_steps"],
        ctx["val_global_seg_idx"], device, batch_size=2048,
    )
    b_s5 = encode_all_segments(
        enc, v100_ff, v100_fo, ctx["ep_lengths"], ctx["seg_ep_ids"], ctx["anchor_steps"],
        ctx["s5_global_seg_idx"], device, batch_size=2048,
    )
    Z_val_op = extract_repr_array(b_val, "z_op")
    Z_val_full = extract_repr_array(b_val, "z_full")
    Z_s5_op = extract_repr_array(b_s5, "z_op")
    Z_s5_full = extract_repr_array(b_s5, "z_full")

    chain_spec = compute_spectral_and_collapse_stats(Z_val_op, device, b_tokens_fp16=b_val, repr_name="z_op")
    chain_geom, _ = compute_geometry_and_controls(Z_val_op, v100_kin, v100_pairs, device)
    chain_ret, _ = evaluate_retrieval_and_multiscale(Z_val_op, v100_kin, v100_pairs, device, save_top10=False)
    chain_probes_op = evaluate_linear_probes(Z_val_op, v100_kin, device, Z_s5=Z_s5_op, A10_s5=v100_a10_s5, seed=42)
    chain_probes_full = evaluate_linear_probes(Z_val_full, v100_kin, device, Z_s5=Z_s5_full, A10_s5=v100_a10_s5, seed=42)
    chain_geom_cov = _compute_geom_and_cov_metrics(Z_val_op, device, seed=42)

    # 2. libero_unseen (4 unseen LIBERO suites)
    z_lu_f32, _ = encode_clips_from_arrays(
        enc, lu_ff, lu_fo, lu_el,
        np.asarray(lu_kin["ep_ids"], dtype=np.int64), np.asarray(lu_kin["seg_starts"], dtype=np.int64),
        device, batch_size=1024,
    )
    b_lu = torch.from_numpy(z_lu_f32).half()
    Z_lu_op = extract_repr_array(b_lu, "z_op")
    lu_spec = compute_spectral_and_collapse_stats(Z_lu_op, device, b_tokens_fp16=b_lu, repr_name="z_op")
    lu_geom, _ = compute_geometry_and_controls(Z_lu_op, lu_kin, lu_pairs, device)
    lu_ret, _ = evaluate_retrieval_and_multiscale(Z_lu_op, lu_kin, lu_pairs, device, save_top10=False)
    lu_probes_op = evaluate_linear_probes(Z_lu_op, lu_kin, device, seed=42)
    lu_geom_cov = _compute_geom_and_cov_metrics(Z_lu_op, device, seed=42)

    # 3. LIBERO Spatial Combination
    combo_e30_probes = eval_combination_probes(enc, device, seed=42)
    c_ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    c_fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    c_el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    Z_co4, V0_co = encode_clips_from_arrays(
        enc, c_ff, c_fo, c_el, combo_kin["ep_arr"], combo_kin["fr_arr"], device, batch_size=1024
    )
    Z_co_op = Z_co4[:, :, :OP_DIM].reshape(len(Z_co4), -1)
    Z_co_full = Z_co4.reshape(len(Z_co4), -1)
    combo_geom_cov = _compute_geom_and_cov_metrics(Z_co_op, device, seed=42)
    combo_ext = _eval_within_dataset_probes_and_retrieval(
        Z_co_op, Z_co_full,
        combo_kin["ep_arr"], combo_kin["tid_arr"], combo_kin["a7_seq"],
        combo_kin["obj_motion_12d"], combo_kin["obj_moved_flag"],
        combo_kin["grip_phase"], combo_kin["manip_stage"],
        device=device, seed=42,
    )

    # 4. RLBench-18
    rlb_e30_probes = eval_rlbench_complementary_probes(enc, device, cell="B_reuse", seed=42)
    r_ff = np.load(E30_RLBENCH_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    r_fo = np.load(E30_RLBENCH_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    r_el = np.load(E30_RLBENCH_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    Z_rl4, V0_rl = encode_clips_from_arrays(
        enc, r_ff, r_fo, r_el, rlb_kin["ep_arr"], rlb_kin["fr_arr"], device, batch_size=1024
    )
    Z_rl_op = Z_rl4[:, :, :OP_DIM].reshape(len(Z_rl4), -1)
    Z_rl_full = Z_rl4.reshape(len(Z_rl4), -1)
    rlb_geom_cov = _compute_geom_and_cov_metrics(Z_rl_op, device, seed=42)
    rlb_ext = _eval_within_dataset_probes_and_retrieval(
        Z_rl_op, Z_rl_full,
        rlb_kin["ep_arr"], rlb_kin["tid_arr"], rlb_kin["a7_seq"],
        rlb_kin["obj_motion_3d"], rlb_kin["active_contact_flag"],
        rlb_kin["grip_phase"], rlb_kin["manip_stage"],
        device=device, seed=42, var_arr=rlb_kin["var_arr"],
    )

    # 5. Cross-Dataset Geometry, Retrieval & Donor Utility
    ch_ep = ctx["seg_ep_ids"][ctx["val_global_seg_idx"]].astype(np.int64)
    ch_fr = ctx["anchor_steps"][ctx["val_global_seg_idx"]].astype(np.int64)
    ch_a7 = np.asarray(v100_kin["a7"], dtype=np.float32)
    ch_gbin, ch_gph, ch_mst = _classify_kinematic_stage_and_grip(ch_a7[:, :, :3], ch_a7[:, :, 6])
    ch_v0 = np.asarray(v100_kin["v0_both_norm"], dtype=np.float32).reshape(len(Z_val_op), -1)

    rng_c = np.random.default_rng(34042)
    ch_sub_i = rng_c.choice(len(Z_val_op), size=min(2000, len(Z_val_op)), replace=False)
    co_sub_i = rng_c.choice(len(Z_co_op), size=min(2000, len(Z_co_op)), replace=False)
    rl_sub_i = rng_c.choice(len(Z_rl_op), size=min(2000, len(Z_rl_op)), replace=False)

    ch_rgb, ch_pad = _gather_clip_rgb_sample(v100_ff, v100_fo, ctx["ep_lengths"], ch_ep[ch_sub_i], ch_fr[ch_sub_i])
    co_rgb, co_pad = _gather_clip_rgb_sample(c_ff, c_fo, c_el, combo_kin["ep_arr"][co_sub_i], combo_kin["fr_arr"][co_sub_i])
    rl_rgb, rl_pad = _gather_clip_rgb_sample(r_ff, r_fo, r_el, rlb_kin["ep_arr"][rl_sub_i], rlb_kin["fr_arr"][rl_sub_i])

    ds_packs = {
        "chain": {
            "Z_op": Z_val_op[ch_sub_i],
            "Z_full": Z_val_full[ch_sub_i],
            "V0": ch_v0[ch_sub_i],
            "ep_id": ch_ep[ch_sub_i],
            "grip_bin": ch_gbin[ch_sub_i],
            "grip_phase": ch_gph[ch_sub_i],
            "manip_stage": ch_mst[ch_sub_i],
            "dz": ch_a7[ch_sub_i, :, 2].sum(axis=1),
            "clip_rgb": ch_rgb,
            "clip_pad": ch_pad,
        },
        "combination": {
            "Z_op": Z_co_op[co_sub_i],
            "Z_full": Z_co_full[co_sub_i],
            "V0": V0_co.reshape(len(Z_co_op), -1)[co_sub_i],
            "ep_id": combo_kin["ep_arr"][co_sub_i],
            "grip_bin": combo_kin["grip_bin"][co_sub_i],
            "grip_phase": combo_kin["grip_phase"][co_sub_i],
            "manip_stage": combo_kin["manip_stage"][co_sub_i],
            "dz": combo_kin["a7_seq"][co_sub_i, :, 2].sum(axis=1),
            "clip_rgb": co_rgb,
            "clip_pad": co_pad,
        },
        "rlbench": {
            "Z_op": Z_rl_op[rl_sub_i],
            "Z_full": Z_rl_full[rl_sub_i],
            "V0": V0_rl.reshape(len(Z_rl_op), -1)[rl_sub_i],
            "ep_id": rlb_kin["ep_arr"][rl_sub_i],
            "grip_bin": rlb_kin["grip_bin"][rl_sub_i],
            "grip_phase": rlb_kin["grip_phase"][rl_sub_i],
            "manip_stage": rlb_kin["manip_stage"][rl_sub_i],
            "dz": rlb_kin["a7_seq"][rl_sub_i, :, 2].sum(axis=1),
            "clip_rgb": rl_rgb,
            "clip_pad": rl_pad,
        },
    }

    cross_ds = _eval_cross_dataset_geometry_and_utility(ds_packs, model, device, n_per_ds=2000, seed=42)

    elapsed = round(time.monotonic() - t0, 1)
    res = {
        "encoder_name": name,
        "ckpt_path": str(ckpt_path),
        "elapsed_sec": elapsed,
        "chain_val_v100": {
            "geometry_cov": chain_geom_cov,
            "spectral": chain_spec,
            "geometry": chain_geom,
            "retrieval": chain_ret,
            "probes_zop": chain_probes_op,
            "probes_full": chain_probes_full,
        },
        "libero_unseen": {
            "geometry_cov": lu_geom_cov,
            "spectral": lu_spec,
            "geometry": lu_geom,
            "retrieval": lu_ret,
            "probes_zop": lu_probes_op,
        },
        "combination": {
            "geometry_cov": combo_geom_cov,
            "e30_probes": combo_e30_probes,
            "extended_3d_stage_retrieval": combo_ext,
        },
        "rlbench": {
            "geometry_cov": rlb_geom_cov,
            "e30_probes": rlb_e30_probes,
            "extended_3d_stage_retrieval": rlb_ext,
        },
        "cross_dataset": cross_ds,
    }
    atomic_write_json(res, PHASE_C_REPR_DIR / f"repr_{name}.json")
    pw = cross_ds["pairwise_domain_shift"]
    print(
        f"[PhaseC ReprEval DONE] {name} in {elapsed}s | "
        f"Chain(op/3D)={chain_probes_op['action_probe']['disjoint_split_r2_all']:.4f}/{chain_probes_op['obj_motion_probe']['r2_all_12d']:.4f} | "
        f"Combo(S5/3D)={combo_e30_probes['unseen_combo_10']['probe_s5_full']['all']:.4f}/{combo_ext['obj_motion_3d_r2_zop']:.4f} | "
        f"RLB(S5/12-6/3D)={rlb_e30_probes['s5_test_velocity_probe_full']['all']:.4f}/"
        f"{rlb_e30_probes['s5_heldout_6tasks_velocity_probe']['all']:.4f}/{rlb_ext['obj_motion_3d_r2_zop']:.4f} | "
        f"DS-ID={cross_ds['dataset_identity_probe_3way']['z_op_acc_pct']:.2f}% "
        f"cos={pw['chain_vs_combination']['centroid_cosine_zop']:.2f}/{pw['chain_vs_rlbench']['centroid_cosine_zop']:.2f}/{pw['combination_vs_rlbench']['centroid_cosine_zop']:.2f} "
        f"xDS-kNN@1={cross_ds['pooled_knn_cross_dataset_top1_pct']:.2f}%",
        flush=True,
    )
    return res


def main() -> None:
    ensure_phase_c_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--encoders",
        nargs="+",
        default=list(ALL_MULTI_GROUPS) + ["E33_B_mean", "E29_B_reuse"],
    )
    p.add_argument("--force", action="store_true")
    p.add_argument("--write-summary", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[PhaseC ReprEval] Loading shared offline evaluation caches...", flush=True)
    ctx = load_shared_segment_context()
    v100_ff = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    v100_fo = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    v100_kin = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
    v100_pairs = torch.load(E32_PAIRS_DIR / "val_v100_pairs.pt", map_location="cpu", weights_only=False)
    _, all_a10, _, _ = load_action_stats_and_all_actions(ctx)
    v100_a10_s5 = all_a10[ctx["s5_global_seg_idx"]].reshape(len(ctx["s5_global_seg_idx"]), -1).astype(np.float32)

    lu_dir = GEN_CACHE_DIR / "libero_unseen"
    lu_ff = np.load(lu_dir / "frame_features.npy", mmap_mode="r")
    lu_fo = np.load(lu_dir / "frame_offsets.npy", allow_pickle=False)
    lu_el = np.load(lu_dir / "ep_lengths.npy", allow_pickle=False)
    lu_kin = torch.load(E32_CACHE_DIR / "libero_unseen_kinematics.pt", map_location="cpu", weights_only=False)
    lu_pairs = torch.load(E32_PAIRS_DIR / "libero_unseen_pairs.pt", map_location="cpu", weights_only=False)

    combo_kin = _extract_combo_test_3d_kinematics()
    rlb_kin = _build_rlbench_eval_kinematics()

    summary: Dict[str, Any] = {}
    for enc_name in args.encoders:
        out_p = PHASE_C_REPR_DIR / f"repr_{enc_name}.json"
        if (not args.force) and out_p.is_file():
            print(f"[PhaseC ReprEval] Reusing cached {out_p}", flush=True)
            summary[enc_name] = json.loads(out_p.read_text())
            continue
        ckpt = phase_c_encoder_ckpt(enc_name, seed=42)
        summary[enc_name] = evaluate_encoder_phase_c(
            enc_name,
            ckpt,
            device,
            ctx=ctx,
            v100_ff=v100_ff,
            v100_fo=v100_fo,
            v100_kin=v100_kin,
            v100_pairs=v100_pairs,
            v100_a10_s5=v100_a10_s5,
            lu_ff=lu_ff,
            lu_fo=lu_fo,
            lu_el=lu_el,
            lu_kin=lu_kin,
            lu_pairs=lu_pairs,
            combo_kin=combo_kin,
            rlb_kin=rlb_kin,
        )

    if args.write_summary:
        # Merge all existing repr_*.json in PHASE_C_REPR_DIR
        all_sum = {}
        for f in sorted(PHASE_C_REPR_DIR.glob("repr_*.json")):
            if f.name == "repr_eval_summary.json":
                continue
            d = json.loads(f.read_text())
            all_sum[d["encoder_name"]] = d
        atomic_write_json(all_sum, PHASE_C_REPR_DIR / "repr_eval_summary.json")
        print(f"[PhaseC ReprEval] Merged summary ({len(all_sum)} encoders) -> {PHASE_C_REPR_DIR / 'repr_eval_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
