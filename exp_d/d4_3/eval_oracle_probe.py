#!/usr/bin/env python3
"""Section 4 Calibrated Predictor Probe: Apples-to-Apples comparison of
Fixed Grid (`D4.1-Full`) vs `D4.3-DINO-Vis` vs `D4.3-DINO` vs `D4.3-Oracle`
on strictly disjoint episode train/test splits with equal predictor adaptation.

Eliminates predictor Null-ratio / coordinate-convention mismatch so Oracle's true
upper-bound payload remapping quality & local anchor prediction error are fairly measured.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from e34.eval_repr_multidata import _extract_combo_test_3d_kinematics
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d4.model import build_cross_episode_mask
from exp_d.d4_1.model import compute_hybrid_edge_distribution

from exp_d.d4_3 import (
    CHUNK_FRAMES_S4,
    D41_FULL_ENCODER_EMA_CKPT,
    D43_DIAG_DIR,
    DEFAULT_SEED,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    HYBRID_GAMMA_DYN,
    HYBRID_NULL_PRIOR_RATIO,
    HYBRID_TOP_K,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    TEMPORAL_STRIDE_S4,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d4_3.correspondence import (
    CorrespondenceConfig,
    compute_dino_correspondence_topk,
    remap_donor_payloads_topk,
)
from exp_d.d4_3.eval_oracle_diag import _build_anchor_cell_mask, extract_oracle_annotations_for_clips
from exp_d.d4_3.model import D43BehaviorModel, load_d41_full_into_d43
from exp_d.d4_3.oracle import build_oracle_correspondence_matrix


def _fit_and_eval_predictor_probe(
    base_pred: torch.nn.Module,
    CTX: torch.Tensor,
    TGT: torch.Tensor,
    Z_tilde: torch.Tensor,
    anchor_mask: torch.Tensor,
    train_mask: torch.Tensor,
    test_mask: torch.Tensor,
    *,
    steps: int = 400,
    lr: float = 5e-4,
    seed: int = 42,
) -> Dict[str, float]:
    """Adapt a fresh copy of `D2SpatialFuturePredictor` strictly on train episodes, eval on disjoint test episodes."""
    torch.manual_seed(seed)
    pred_mod = copy.deepcopy(base_pred).train()
    opt = torch.optim.AdamW(pred_mod.parameters(), lr=lr, weight_decay=1e-4)

    ctx_tr, tgt_tr, z_tr = CTX[train_mask], TGT[train_mask], Z_tilde[train_mask]
    ctx_te, tgt_te, z_te = CTX[test_mask], TGT[test_mask], Z_tilde[test_mask]
    anc_te = anchor_mask[test_mask]

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        out = pred_mod(ctx_tr, z_tr)
        loss = F.mse_loss(out, tgt_tr)
        loss.backward()
        opt.step()

    pred_mod.eval()
    with torch.inference_mode():
        p_te = pred_mod(ctx_te, z_te)
        var_g = float((tgt_te - tgt_te.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
        mse_g = float((p_te - tgt_te).square().mean().item())
        t_a = tgt_te[anc_te]
        var_a = float((t_a - t_a.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
        mse_a = float((p_te[anc_te] - t_a).square().mean().item())
    return {
        "test_r2": round(1.0 - mse_g / var_g, 4),
        "test_mse": round(mse_g, 5),
        "test_anchor_r2": round(1.0 - mse_a / var_a, 4),
        "test_anchor_mse": round(mse_a, 5),
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="Section 4 Calibrated Predictor Probe (Fixed vs DINO vs Oracle)")
    p.add_argument("--arms", nargs="+", default=["d41_full", "d43_dino"])
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--max-clips", type=int, default=512)
    p.add_argument("--steps", type=int, default=400)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    chain_kin = extract_chain_val_kinematics(max_eps=500, seed=42)
    combo_kin_raw = _extract_combo_test_3d_kinematics()
    co_keep = (combo_kin_raw["fr_arr"] % 16) == 0
    combo_kin = {k: v[co_keep] for k, v in combo_kin_raw.items()}

    results: Dict[str, Any] = {}
    for arm in args.arms:
        ckpt = D41_FULL_ENCODER_EMA_CKPT if arm == "d41_full" else (variant_pretrain_dir(arm, args.seed) / "encoder_ema.pt")
        model = D43BehaviorModel(init_seed=args.seed, rel_distill_enabled=True)
        load_d41_full_into_d43(model, ckpt)
        model = model.to(device).eval()

        arm_out: Dict[str, Any] = {}
        for bm, kin in (("combination", combo_kin), ("chain", chain_kin)):
            bm_meta = load_benchmark_metadata_and_actions(bm)
            ep_base = int(bm_meta["ep_id_base"])
            idx = P4x4ShardIndex(DINOV2_P4X4_CACHE_DIR, DINOV2_S4_CACHE_DIR, bm)
            rng = np.random.default_rng(4204)
            sel = np.sort(rng.choice(len(kin["ep_arr"]), size=min(args.max_clips, len(kin["ep_arr"])), replace=False))
            ep_arr = kin["ep_arr"][sel]
            fr_arr = kin["fr_arr"][sel]
            stage_arr = kin["manip_stage"][sel].astype(np.int64)
            grip_arr = kin["grip_bin"][sel].astype(np.int64)
            act_arr = kin["a7_seq"][sel].reshape(len(sel), -1).astype(np.float32)

            annos = extract_oracle_annotations_for_clips(bm, ep_arr, fr_arr)
            need_gids = sorted({ep_base + int(e) for e in np.unique(ep_arr).tolist()})
            s4_feats, loc_gid = idx.load_episodes_to_gpu(need_gids, device=device)

            N = len(sel)
            ep_t = torch.from_numpy(ep_arr.astype(np.int64)).to(device)
            fr_t = torch.from_numpy(fr_arr.astype(np.int64)).to(device)
            offs_map = torch.empty((max(int(ep_arr.max()) + 1, 1),), dtype=torch.long, device=device)
            lens_map = torch.empty_like(offs_map)
            for e in np.unique(ep_arr).tolist():
                offs_map[int(e)], lens_map[int(e)] = loc_gid[ep_base + int(e)]

            step_c = torch.arange(CHUNK_FRAMES_S4, device=device, dtype=torch.long)[None, :]
            cc_l, zop_l, ctx_l, tgt_l = [], [], [], []
            with torch.inference_mode():
                for s in range(0, N, 128):
                    e = min(s + 128, N)
                    eb = ep_t[s:e]
                    k0 = fr_t[s:e] // TEMPORAL_STRIDE_S4
                    kc = torch.minimum(k0[:, None] + step_c, (lens_map[eb] - 1)[:, None])
                    kf = torch.minimum(k0[:, None] + CHUNK_FRAMES_S4 + step_c, (lens_map[eb] - 1)[:, None])
                    cc = s4_feats[offs_map[eb][:, None] + kc].float()
                    cf = s4_feats[offs_map[eb][:, None] + kf].float()
                    cc_l.append(cc)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        b_t = model.encode_local_behavior(cc)
                    zop_l.append(model.extract_z_op(b_t).float())
                    anc = model.encode_e38b_anchor_signals(cc, None, cf, None)
                    ctx_l.append(anc["ctx_reuse"])
                    tgt_l.append(anc["tgt_reuse"])
                CC = torch.cat(cc_l, dim=0)
                Z_op = torch.cat(zop_l, dim=0)
                CTX = torch.cat(ctx_l, dim=0)
                TGT = torch.cat(tgt_l, dim=0)
                pw = model.bilinear_pred.compute_pairwise_matrix(CTX, TGT, Z_op, z_op_self_detached=Z_op)
                hyb = compute_hybrid_edge_distribution(
                    model.reuse_module, Z_op, Z_op, pw["u_ij"], ep_t, ep_t,
                    gamma_dyn=HYBRID_GAMMA_DYN, null_prior_ratio=HYBRID_NULL_PRIOR_RATIO, top_k=HYBRID_TOP_K,
                )
                topk_idx = hyb["topk_idx"]
                w_cond_topk = hyb["W_cond"].gather(1, topk_idx)

                # Cross-position behavior-matched Top-1 donor
                valid = build_cross_episode_mask(ep_t, ep_t)
                stage_t = torch.from_numpy(stage_arr).to(device)
                grip_t = torch.from_numpy(grip_arr).to(device)
                act_n = F.normalize(torch.from_numpy(act_arr).to(device), dim=-1, eps=1e-6)
                acos = act_n @ act_n.T
                beh_match = (stage_t[:, None] == stage_t[None, :]) & (grip_t[:, None] == grip_t[None, :]) & (acos > 0.5)
                src_cell_ag = torch.tensor([a["cams"][0]["src"]["cell"] for a in annos], device=device)
                goal_cell_ag = torch.tensor([a["cams"][0]["goal"]["cell"] for a in annos], device=device)
                xpos_cand = valid & ((src_cell_ag[:, None] != src_cell_ag[None, :]) | (goal_cell_ag[:, None] != goal_cell_ag[None, :]))
                has_xpos = (xpos_cand & beh_match).any(dim=-1)
                xpos_don = acos.masked_fill(~(xpos_cand & beh_match), -1e9).argmax(dim=-1)

            # Disjoint episode 75/25 train/test split
            uniq_eps = np.unique(ep_arr)
            rng_sp = np.random.default_rng(777)
            perm_eps = rng_sp.permutation(uniq_eps)
            n_tr_ep = int(0.75 * len(perm_eps))
            tr_ep_set = set(perm_eps[:n_tr_ep].tolist())
            tr_mask = torch.tensor([int(e) in tr_ep_set for e in ep_arr], device=device, dtype=torch.bool)
            te_mask = ~tr_mask
            anchor_mask = _build_anchor_cell_mask(annos, device)

            # Build Oracle correspondence tensors once
            topk_np = topk_idx.cpu().numpy()
            xpos_np = xpos_don.cpu().numpy()[:, None]

            def _ora_A(d_idx_np: np.ndarray, bg_mode: str) -> torch.Tensor:
                B0, K0 = d_idx_np.shape
                A_np = np.zeros((B0, K0, NUM_CAMERAS, NUM_PATCHES_4X4, NUM_PATCHES_4X4), dtype=np.float32)
                for i in range(B0):
                    for k in range(K0):
                        j = int(d_idx_np[i, k])
                        for c in range(NUM_CAMERAS):
                            a_m, _ = build_oracle_correspondence_matrix(annos[i]["cams"][c], annos[j]["cams"][c], bg_mode=bg_mode)
                            A_np[i, k, c] = a_m
                return torch.from_numpy(A_np).to(device)

            methods = [
                ("null_zero", None, None),
                ("fixed", CorrespondenceConfig(mode="fixed"), None),
                ("dino_vis", CorrespondenceConfig(mode="dino_vis", center_view=True, detrend_cell_alpha=0.70, temp=0.10, null_sim=0.30), None),
                ("dino_role", CorrespondenceConfig(mode="dino_role", center_view=True, detrend_cell_alpha=0.70, temp=0.10, null_sim=0.30), None),
                ("oracle_null", None, "null"),
                ("oracle_blend", None, "identity_blend"),
            ]
            bm_out: Dict[str, Any] = {"n_train": int(tr_mask.sum()), "n_test": int(te_mask.sum()), "methods": {}}
            w_one = torch.ones((N, 1), device=device, dtype=torch.float32)

            for mname, cfg, ora_bg in methods:
                if mname == "null_zero":
                    z_hyb = torch.zeros_like(Z_op)
                    z_xp = torch.zeros_like(Z_op)
                elif cfg is not None:
                    A_hyb = compute_dino_correspondence_topk(CC, CC, topk_idx, cfg)["A"]
                    z_hyb, _ = remap_donor_payloads_topk(Z_op, topk_idx, A_hyb, w_cond_topk)
                    A_xp = compute_dino_correspondence_topk(CC, CC, xpos_don[:, None], cfg)["A"]
                    z_xp, _ = remap_donor_payloads_topk(Z_op, xpos_don[:, None], A_xp, w_one)
                else:
                    assert ora_bg is not None
                    A_hyb = _ora_A(topk_np, ora_bg)
                    z_hyb, _ = remap_donor_payloads_topk(Z_op, topk_idx, A_hyb, w_cond_topk)
                    A_xp = _ora_A(xpos_np, ora_bg)
                    z_xp, _ = remap_donor_payloads_topk(Z_op, xpos_don[:, None], A_xp, w_one)

                res_hyb = _fit_and_eval_predictor_probe(
                    model.reuse_module.forward_pred, CTX, TGT, z_hyb, anchor_mask, tr_mask, te_mask, steps=args.steps
                )
                res_xp = _fit_and_eval_predictor_probe(
                    model.reuse_module.forward_pred, CTX, TGT, z_xp, anchor_mask,
                    tr_mask & has_xpos, te_mask & has_xpos, steps=args.steps,
                )
                bm_out["methods"][mname] = {"hyb_topk": res_hyb, "xpos_beh_t1": res_xp}

            arm_out[bm] = bm_out
            print(f"\n=== [Calibrated Predictor Probe | {arm} | {bm}] (tr={bm_out['n_train']}, te={bm_out['n_test']}) ===")
            print(f"{'Method':15s} | {'Hyb R2':>7s} {'Hyb MSE':>8s} {'HybAncR2':>8s} {'HybAncMSE':>9s} | {'xPos R2':>7s} {'xPosMSE':>8s} {'xPosAncR2':>9s} {'xPosAncMSE':>10s}")
            print("-" * 102)
            for mname, md in bm_out["methods"].items():
                h, x = md["hyb_topk"], md["xpos_beh_t1"]
                print(
                    f"{mname:15s} | {h['test_r2']:7.4f} {h['test_mse']:8.5f} {h['test_anchor_r2']:8.4f} {h['test_anchor_mse']:9.5f} | "
                    f"{x['test_r2']:7.4f} {x['test_mse']:8.5f} {x['test_anchor_r2']:9.4f} {x['test_anchor_mse']:10.5f}"
                )
        results[arm] = arm_out

    out_p = D43_DIAG_DIR / f"oracle_calibrated_probe_seed{args.seed}.json"
    atomic_write_json(results, out_p)
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
