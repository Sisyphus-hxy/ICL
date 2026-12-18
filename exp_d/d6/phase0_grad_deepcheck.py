#!/usr/bin/env python3
"""D6 Phase 0 Deep Check: Parameter-level, Clip-level, Net-LAM-Ascent & Stage-2/3 Gradient Interference."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d2 import CTX_DIM, ENC_DROPOUT, ENC_NUM_ST_LAYERS, NUM_SPATIAL_TOKENS, OP_DIM, STATE_DIM, STATIC_ALPHA
from exp_d.d3 import BG_SALIENCY_FLOOR, CELL_TOP_K_DONORS, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import D3BehaviorModel, compute_self_supervised_saliency
from exp_d.d6 import BASELINE_MODELS, D6_PHASE0_DIR
from exp_d.d6.phase0_grad_audit import LabeledDiagnosticPool, compute_decomposed_grads_on_batch


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float((a * b).sum().item() / (na * nb))


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(6002)

    pl = torch.load(BASELINE_MODELS["d3_cell_reuse"]["full_ckpt"], map_location="cpu", weights_only=False)
    model = D3BehaviorModel(
        active_cell_reuse=True,
        struct_code=False,
        top_k_active_cells=TOP_K_ACTIVE_CELLS,
        init_seed=42,
        num_st_layers=ENC_NUM_ST_LAYERS,
        state_dim=STATE_DIM,
        top_k_donors=CELL_TOP_K_DONORS,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        static_alpha=STATIC_ALPHA,
        dropout=ENC_DROPOUT,
    ).to(device)
    model.load_state_dict(pl["model"], strict=True)
    model.eval()

    pool = LabeledDiagnosticPool(device=device)
    rng = np.random.default_rng(6002)

    # 1. Cell-level first-order LAM descent interference under Stage-3 weights (w_lam=0.1, w_reuse=1.0)
    #    Check net_dot_ratio = (w_reuse * dot(g_reuse_payload, g_lam)) / (w_lam * ||g_lam||^2)
    #    When net_dot_ratio < -1.0, Reuse payload gradient OVERPOWERS LAM and causes net ASCENT on L_LAM!
    w_lam = 0.1
    w_reuse = 1.0
    ratios_payload: List[np.ndarray] = []
    ratios_total: List[np.ndarray] = []
    rel_l2_diff_payload: List[np.ndarray] = []
    clip_cos_payload: List[np.ndarray] = []
    batch_cos_payload: List[float] = []
    indeg_all: List[np.ndarray] = []
    bib_all: List[np.ndarray] = []
    stage_all: List[np.ndarray] = []

    for bi in range(10):
        batch = pool.sample_batch(rng, mode="train_mix", batch_size=256)
        res = compute_decomposed_grads_on_batch(model, batch, w_lam=w_lam, w_reuse=w_reuse)
        is_top = res["is_top"]
        gl = res["g_self"][is_top]               # (N_act, 384)
        gp = res["g_reuse_payload"][is_top]      # (N_act, 384)
        gt = res["g_reuse_total"][is_top]        # (N_act, 384)
        nz = (gp.norm(dim=-1) > 1e-10) & (gl.norm(dim=-1) > 1e-10)

        gl_sq = gl[nz].square().sum(dim=-1).clamp_min(1e-20)
        dot_p = (gp[nz] * gl[nz]).sum(dim=-1)
        dot_t = (gt[nz] * gl[nz]).sum(dim=-1)
        ratios_payload.append(((w_reuse * dot_p) / (w_lam * gl_sq)).cpu().numpy())
        ratios_total.append(((w_reuse * dot_t) / (w_lam * gl_sq)).cpu().numpy())

        # Relative L2 vector change ||g_proj - g_p|| / ||g_p|| = |cos| on conflicting cells, 0 on aligned
        cos_p = dot_p / (gp[nz].norm(dim=-1) * gl[nz].norm(dim=-1)).clamp_min(1e-12)
        l2_ch = torch.where(cos_p < 0, cos_p.abs(), torch.zeros_like(cos_p))
        rel_l2_diff_payload.append(l2_ch.cpu().numpy())

        indeg_all.append(res["in_deg"][is_top][nz].cpu().numpy())
        B = batch["clip_curr"].shape[0]
        S = NUM_SPATIAL_TOKENS
        bib_rep = np.repeat(batch["is_bib"], S).reshape(B, S)
        st_rep = np.repeat(batch["macro_stage"], S).reshape(B, S)
        is_top_np = is_top.cpu().numpy()
        nz_np = nz.cpu().numpy()
        bib_all.append(bib_rep[is_top_np][nz_np])
        stage_all.append(st_rep[is_top_np][nz_np])

        # Clip-level (flattened 32*384) and batch-level cosine
        gp_clip = res["g_reuse_payload"].reshape(B, -1)
        gl_clip = res["g_self"].reshape(B, -1)
        cc_nz = (gp_clip.norm(dim=-1) > 1e-10) & (gl_clip.norm(dim=-1) > 1e-10)
        clip_c = torch.nn.functional.cosine_similarity(gp_clip[cc_nz], gl_clip[cc_nz], dim=-1)
        clip_cos_payload.append(clip_c.cpu().numpy())
        batch_cos_payload.append(_cos(gp_clip.reshape(-1), gl_clip.reshape(-1)))

    rp = np.concatenate(ratios_payload)
    rt = np.concatenate(ratios_total)
    l2c = np.concatenate(rel_l2_diff_payload)
    ind = np.concatenate(indeg_all)
    clip_c_all = np.concatenate(clip_cos_payload)

    # 2. Parameter-level gradient conflict across local_encoder modules (4 batches)
    enc_named = [(n, p) for n, p in model.local_encoder.named_parameters() if p.requires_grad]
    enc_params = [p for _, p in enc_named]
    param_cos_payload: List[float] = []
    param_cos_total: List[float] = []
    param_cos_router: List[float] = []
    param_norm_ratio_s3_payload: List[float] = []
    param_norm_ratio_s3_total: List[float] = []
    layer_stats: Dict[str, List[Tuple[float, float]]] = {
        "in_norm_emb": [],
        "st_transformer": [],
        "temporal_pool": [],
        "spatial_refine": [],
        "out_norm": [],
    }

    for bi in range(4):
        batch = pool.sample_batch(rng, mode="train_mix", batch_size=256)
        cc, cf, cn, ep = batch["clip_curr"], batch["clip_fut"], batch["clip_neg"], batch["ep_ids"]
        B = cc.shape[0]
        K_act = model.top_k_active_cells
        with torch.no_grad():
            anc = model.encode_e38b_anchor_signals(cc, None, cf, None)
            ctx_local, tgt_local = anc["ctx_reuse"], anc["tgt_reuse"]
            gate, top_idx, _, _ = compute_self_supervised_saliency(tgt_local, top_k=K_act, bg_floor=BG_SALIENCY_FLOOR)

        # Forward WITH grad through local_encoder
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            b_curr = model.encode_local_behavior(cc, None)
        z_op = b_curr[:, :, CTX_DIM:].float()
        raw_lam, _ = model.compute_lam_loss(b_curr, cc, None, cf, None, cn, None, n_rev=48)
        g_lam_p = torch.autograd.grad(raw_lam, enc_params, retain_graph=True, allow_unused=True)

        # Reuse total, payload-only, router-only wrt enc_params
        idx_exp = top_idx[..., None].expand(B, K_act, OP_DIM)
        z_cells = (z_op * gate.unsqueeze(-1)).gather(1, idx_exp).reshape(B * K_act, OP_DIM)
        ctx_cells = ctx_local.gather(1, idx_exp).reshape(B * K_act, OP_DIM)
        tgt_cells = tgt_local.gather(1, idx_exp).reshape(B * K_act, OP_DIM)
        cell_local = top_idx.reshape(B * K_act)
        ep_cells = ep[:, None].expand(B, K_act).reshape(B * K_act)

        # Payload-only loss (detach router weights W, W_st)
        W, W_st, _, l_bal, _ = model.reuse_module.compute_relation_weights(
            z_cells, z_cells, cell_local, cell_local, ep_cells, ep_cells
        )
        l_soft_p = model.reuse_module.per_cell_pred_loss(
            model.reuse_module.forward_pred(ctx_cells, W.detach() @ z_cells, cell_local, None), tgt_cells
        ).mean()
        l_top1_p = model.reuse_module.per_cell_pred_loss(
            model.reuse_module.forward_pred(ctx_cells, W_st.detach() @ z_cells, cell_local, None), tgt_cells
        ).mean()
        loss_payload_only = 0.80 * l_soft_p + 0.40 * l_top1_p

        # Router-only loss (detach payload z_cells)
        l_soft_r = model.reuse_module.per_cell_pred_loss(
            model.reuse_module.forward_pred(ctx_cells, W @ z_cells.detach(), cell_local, None), tgt_cells
        ).mean()
        l_top1_r = model.reuse_module.per_cell_pred_loss(
            model.reuse_module.forward_pred(ctx_cells, W_st @ z_cells.detach(), cell_local, None), tgt_cells
        ).mean()
        loss_router_only = 0.80 * l_soft_r + 0.40 * l_top1_r + 0.05 * l_bal

        g_pay_p = torch.autograd.grad(loss_payload_only, enc_params, retain_graph=True, allow_unused=True)
        g_rou_p = torch.autograd.grad(loss_router_only, enc_params, retain_graph=False, allow_unused=True)

        def _flat(gs):
            return torch.cat([(g.detach().float().reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1)) for g, p in zip(gs, enc_params)])

        fl = _flat(g_lam_p)
        fp = _flat(g_pay_p)
        fr = _flat(g_rou_p)
        ft = fp + fr
        param_cos_payload.append(_cos(fp, fl))
        param_cos_router.append(_cos(fr, fl))
        param_cos_total.append(_cos(ft, fl))
        param_norm_ratio_s3_payload.append(float((w_reuse * fp.norm()) / (w_lam * fl.norm()).clamp_min(1e-12)))
        param_norm_ratio_s3_total.append(float((w_reuse * ft.norm()) / (w_lam * fl.norm()).clamp_min(1e-12)))

        # Per module group
        for grp in layer_stats.keys():
            l_v, p_v = [], []
            for (n, p), gl_i, gp_i in zip(enc_named, g_lam_p, g_pay_p):
                hit = (
                    (grp == "in_norm_emb" and (n.startswith("in_norm") or "emb" in n or "anchor_query" in n))
                    or (grp == "st_transformer" and n.startswith("st_transformer"))
                    or (grp == "temporal_pool" and n.startswith("temporal_pool"))
                    or (grp == "spatial_refine" and n.startswith("spatial_refine"))
                    or (grp == "out_norm" and n.startswith("out_norm"))
                )
                if hit:
                    l_v.append(gl_i.detach().float().reshape(-1) if gl_i is not None else torch.zeros_like(p).reshape(-1))
                    p_v.append(gp_i.detach().float().reshape(-1) if gp_i is not None else torch.zeros_like(p).reshape(-1))
            if l_v:
                lv, pv = torch.cat(l_v), torch.cat(p_v)
                layer_stats[grp].append((_cos(pv, lv), float((w_reuse * pv.norm()) / (w_lam * lv.norm()).clamp_min(1e-12))))

    out = {
        "cell_level_stage3_lam_interference_payload": {
            "n_nonzero_active_cells": int(len(rp)),
            "pct_opposing_lam_dot_lt_0": round(100.0 * float((rp < 0.0).mean()), 2),
            "pct_overpowering_lam_net_ascent_lt_neg1": round(100.0 * float((rp < -1.0).mean()), 2),
            "pct_severe_ascent_lt_neg2": round(100.0 * float((rp < -2.0).mean()), 2),
            "pct_overpowering_hub_indeg_ge2": round(100.0 * float((rp[ind >= 2.0] < -1.0).mean()), 2) if (ind >= 2.0).any() else 0.0,
            "mean_net_dot_ratio": round(float(rp.mean()), 4),
            "p10_net_dot_ratio": round(float(np.percentile(rp, 10)), 4),
            "p05_net_dot_ratio": round(float(np.percentile(rp, 5)), 4),
            "p90_net_dot_ratio": round(float(np.percentile(rp, 90)), 4),
            "mean_rel_l2_vector_change_all": round(float(l2c.mean()), 4),
            "mean_rel_l2_vector_change_on_conflict": round(float(l2c[rp < 0.0].mean()), 4),
        },
        "cell_level_stage3_lam_interference_reuse_total": {
            "pct_opposing_lam_dot_lt_0": round(100.0 * float((rt < 0.0).mean()), 2),
            "pct_overpowering_lam_net_ascent_lt_neg1": round(100.0 * float((rt < -1.0).mean()), 2),
            "p10_net_dot_ratio": round(float(np.percentile(rt, 10)), 4),
            "p05_net_dot_ratio": round(float(np.percentile(rt, 5)), 4),
        },
        "clip_and_batch_level_payload_vs_lam": {
            "clip_cos_mean": round(float(clip_c_all.mean()), 4),
            "clip_conflict_pct": round(100.0 * float((clip_c_all < 0).mean()), 2),
            "batch_cos_mean": round(float(np.mean(batch_cos_payload)), 4),
        },
        "parameter_level_local_encoder": {
            "payload_vs_lam_cos_mean": round(float(np.mean(param_cos_payload)), 4),
            "router_vs_lam_cos_mean": round(float(np.mean(param_cos_router)), 4),
            "reuse_total_vs_lam_cos_mean": round(float(np.mean(param_cos_total)), 4),
            "payload_vs_lam_s3_norm_ratio": round(float(np.mean(param_norm_ratio_s3_payload)), 4),
            "reuse_total_vs_lam_s3_norm_ratio": round(float(np.mean(param_norm_ratio_s3_total)), 4),
            "by_module_payload_vs_lam": {
                k: {
                    "cos_mean": round(float(np.mean([x[0] for x in v])), 4),
                    "s3_norm_ratio": round(float(np.mean([x[1] for x in v])), 4),
                }
                for k, v in layer_stats.items()
            },
        },
    }
    atomic_write_json(out, D6_PHASE0_DIR / "phase0_grad_deepcheck.json")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
