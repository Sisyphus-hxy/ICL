#!/usr/bin/env python3
"""D6 Phase 0 Extra Checks: Per-Parameter Breakdown, Query-Donor Edge Conflict, and D2 E38-B Comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d2 import CTX_DIM, D2_PRETRAIN_DIR, ENC_DROPOUT, ENC_NUM_ST_LAYERS, OP_DIM, STATE_DIM, STATIC_ALPHA
from exp_d.d2.model import D2BehaviorModel
from exp_d.d3 import BG_SALIENCY_FLOOR, CELL_TOP_K_DONORS, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import D3BehaviorModel, compute_self_supervised_saliency
from exp_d.d6 import BASELINE_MODELS, D6_PHASE0_DIR
from exp_d.d6.phase0_grad_audit import LabeledDiagnosticPool


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = float(a.norm().item()), float(b.norm().item())
    return float((a * b).sum().item() / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(6003)
    pool = LabeledDiagnosticPool(device=device)
    rng = np.random.default_rng(6003)

    # ---- 1. D3-CellReuse: fine-grained parameter breakdown + per-edge query->donor conflict ----
    pl_d3 = torch.load(BASELINE_MODELS["d3_cell_reuse"]["full_ckpt"], map_location="cpu", weights_only=False)
    m_d3 = D3BehaviorModel(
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
    m_d3.load_state_dict(pl_d3["model"], strict=True)
    m_d3.eval()

    enc_named = [(n, p) for n, p in m_d3.local_encoder.named_parameters() if p.requires_grad]
    enc_params = [p for _, p in enc_named]
    key_param_names = [
        "in_norm.weight", "in_norm.bias", "temporal_pos_emb", "camera_emb",
        "spatial_pos_emb", "spatial_anchor_query", "out_norm.weight", "out_norm.bias",
    ]
    param_cos_acc: Dict[str, List[float]] = {k: [] for k in key_param_names}
    st_layer_cos_acc: Dict[str, List[float]] = {f"st_layer_{i}": [] for i in range(4)}

    edge_cos_lam: List[np.ndarray] = []
    edge_cos_interquery: List[float] = []
    # Also check: gradient of L_reuse wrt z_tilde_soft (prediction gradient in z_op space) vs self-pred gradient!
    self_vs_cross_pred_cos: List[np.ndarray] = []

    for bi in range(4):
        batch = pool.sample_batch(rng, mode="train_mix", batch_size=256)
        cc, cf, cn, ep = batch["clip_curr"], batch["clip_fut"], batch["clip_neg"], batch["ep_ids"]
        B = cc.shape[0]
        K_act = m_d3.top_k_active_cells
        with torch.no_grad():
            anc = m_d3.encode_e38b_anchor_signals(cc, None, cf, None)
            ctx_local, tgt_local = anc["ctx_reuse"], anc["tgt_reuse"]
            gate, top_idx, _, _ = compute_self_supervised_saliency(tgt_local, top_k=K_act, bg_floor=BG_SALIENCY_FLOOR)

        # (a) Per-parameter breakdown
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            b_curr = m_d3.encode_local_behavior(cc, None)
        z_op = b_curr[:, :, CTX_DIM:].float()
        raw_lam, _ = m_d3.compute_lam_loss(b_curr, cc, None, cf, None, cn, None, n_rev=48)
        g_lam_p = torch.autograd.grad(raw_lam, enc_params, retain_graph=True, allow_unused=True)

        idx_exp = top_idx[..., None].expand(B, K_act, OP_DIM)
        z_cells = (z_op * gate.unsqueeze(-1)).gather(1, idx_exp).reshape(B * K_act, OP_DIM)
        ctx_cells = ctx_local.gather(1, idx_exp).reshape(B * K_act, OP_DIM)
        tgt_cells = tgt_local.gather(1, idx_exp).reshape(B * K_act, OP_DIM)
        cell_local = top_idx.reshape(B * K_act)
        ep_cells = ep[:, None].expand(B, K_act).reshape(B * K_act)
        W, W_st, _, _, top1_idx = m_d3.reuse_module.compute_relation_weights(
            z_cells, z_cells, cell_local, cell_local, ep_cells, ep_cells
        )
        l_pay = (
            0.80 * m_d3.reuse_module.per_cell_pred_loss(
                m_d3.reuse_module.forward_pred(ctx_cells, W.detach() @ z_cells, cell_local, None), tgt_cells
            ).mean()
            + 0.40 * m_d3.reuse_module.per_cell_pred_loss(
                m_d3.reuse_module.forward_pred(ctx_cells, W_st.detach() @ z_cells, cell_local, None), tgt_cells
            ).mean()
        )
        g_pay_p = torch.autograd.grad(l_pay, enc_params, retain_graph=False, allow_unused=True)

        by_name = {n: (gl, gp) for (n, _), gl, gp in zip(enc_named, g_lam_p, g_pay_p)}
        for k in key_param_names:
            gl, gp = by_name[k]
            if gl is not None and gp is not None:
                param_cos_acc[k].append(_cos(gp.float().reshape(-1), gl.float().reshape(-1)))
        for li in range(4):
            lv = torch.cat([gl.float().reshape(-1) for (n, _), gl, _ in zip(enc_named, g_lam_p, g_pay_p) if n.startswith(f"st_transformer.layers.{li}.") and gl is not None])
            pv = torch.cat([gp.float().reshape(-1) for (n, _), _, gp in zip(enc_named, g_lam_p, g_pay_p) if n.startswith(f"st_transformer.layers.{li}.") and gp is not None])
            st_layer_cos_acc[f"st_layer_{li}"].append(_cos(pv, lv))

        # (b) Per query->donor edge conflict & self-pred vs cross-pred gradient on same cell!
        z_op_leaf = z_op.detach().requires_grad_(True)
        raw_lam_z, _ = m_d3.compute_lam_loss(torch.cat([b_curr[:, :, :CTX_DIM].float().detach(), z_op_leaf], dim=-1), cc, None, cf, None, cn, None, n_rev=48)
        g_lam_z = torch.autograd.grad(raw_lam_z, z_op_leaf)[0].detach()
        g_lam_cells = g_lam_z.gather(1, idx_exp).reshape(B * K_act, OP_DIM)

        # Self future-prediction gradient (if cell j predicted its OWN future via forward_pred)
        zc_self = z_cells.detach().requires_grad_(True)
        l_self_c = m_d3.reuse_module.per_cell_pred_loss(
            m_d3.reuse_module.forward_pred(ctx_cells, zc_self, cell_local, None), tgt_cells
        ).mean()
        g_self_pred = torch.autograd.grad(l_self_c, zc_self)[0].detach()

        # Cross-demo payload gradient on cell j (when cell j serves as donor for OTHER queries i)
        zc_don = z_cells.detach().requires_grad_(True)
        z_tilde_s = W.detach() @ zc_don
        z_tilde_s.retain_grad()
        l_soft_c = 0.80 * m_d3.reuse_module.per_cell_pred_loss(
            m_d3.reuse_module.forward_pred(ctx_cells, z_tilde_s, cell_local, None), tgt_cells
        ).mean()
        g_cross_don = torch.autograd.grad(l_soft_c, zc_don, retain_graph=True)[0].detach()
        g_ztilde = torch.autograd.grad(l_soft_c, z_tilde_s)[0].detach()  # (N, 384): per-query demand!

        # Cosine between self-future-pred grad and cross-donor grad on same cell j!
        nz = (g_cross_don.norm(dim=-1) > 1e-10) & (g_self_pred.norm(dim=-1) > 1e-10)
        self_vs_cross_pred_cos.append(F.cosine_similarity(g_cross_don[nz], g_self_pred[nz], dim=-1).cpu().numpy())

        # Per Top-1 edge: query i demands g_ztilde[i] on donor j = top1_idx[i]; compare to g_lam_cells[j]
        g_lam_of_j = g_lam_cells[top1_idx]
        edge_cos_lam.append(F.cosine_similarity(g_ztilde, g_lam_of_j, dim=-1).cpu().numpy())

        # Inter-query cosine: for donors selected as Top-1 by >= 2 queries, pairwise cos of g_ztilde[i1], g_ztilde[i2]
        t1_np = top1_idx.cpu().numpy()
        by_don: Dict[int, List[int]] = {}
        for qi, dj in enumerate(t1_np.tolist()):
            by_don.setdefault(dj, []).append(qi)
        g_zt_n = F.normalize(g_ztilde, dim=-1)
        for dj, qis in by_don.items():
            if len(qis) >= 2:
                sub = g_zt_n[qis]
                cm = sub @ sub.T
                m_len = len(qis)
                off_diag = (cm.sum() - m_len) / (m_len * (m_len - 1))
                edge_cos_interquery.append(float(off_diag.item()))

    # ---- 2. D2 E38-B (16K) comparison: payload_vs_lam at z_op (32 cells) ----
    pl_d2 = torch.load(D2_PRETRAIN_DIR / "dino32_e38b" / "seed42" / "latest_full.pt", map_location="cpu", weights_only=False)
    m_d2 = D2BehaviorModel(
        init_seed=42, num_st_layers=ENC_NUM_ST_LAYERS, state_dim=STATE_DIM,
        top_k_donors=16, top1_reuse_weight=0.40, init_temp=0.07, static_alpha=STATIC_ALPHA, dropout=ENC_DROPOUT
    ).to(device)
    m_d2.load_state_dict(pl_d2["model"], strict=True)
    m_d2.eval()
    d2_cos_l, d2_nr_s3_l = [], []
    for bi in range(4):
        batch = pool.sample_batch(rng, mode="train_mix", batch_size=256)
        cc, cf, cn, ep = batch["clip_curr"], batch["clip_fut"], batch["clip_neg"], batch["ep_ids"]
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                b_raw = m_d2.encode_local_behavior(cc, None)
            anc = m_d2.encode_e38b_anchor_signals(cc, None, cf, None)
        z_ctx = b_raw[:, :, :CTX_DIM].float().detach()
        z_op = b_raw[:, :, CTX_DIM:].float().detach().requires_grad_(True)
        raw_lam, _ = m_d2.compute_lam_loss(torch.cat([z_ctx, z_op], dim=-1), cc, None, cf, None, cn, None, n_rev=48)
        gl = torch.autograd.grad(raw_lam, z_op)[0].detach()
        z_op2 = b_raw[:, :, CTX_DIM:].float().detach().requires_grad_(True)
        W, W_st, _, _, _ = m_d2.reuse_module.compute_relation_weights(z_op2.detach(), z_op2.detach(), ep, ep)
        z_soft = torch.einsum("bn,nsd->bsd", W.detach(), z_op2)
        z_t1 = torch.einsum("bn,nsd->bsd", W_st.detach(), z_op2)
        l_p = (
            0.80 * m_d2.reuse_module.per_sample_pred_loss(m_d2.reuse_module.forward_pred(anc["ctx_reuse"], z_soft), anc["tgt_reuse"]).mean()
            + 0.40 * m_d2.reuse_module.per_sample_pred_loss(m_d2.reuse_module.forward_pred(anc["ctx_reuse"], z_t1), anc["tgt_reuse"]).mean()
        )
        gp = torch.autograd.grad(l_p, z_op2)[0].detach()
        c = F.cosine_similarity(gp.reshape(-1, OP_DIM), gl.reshape(-1, OP_DIM), dim=-1)
        nr = (gp.reshape(-1, OP_DIM).norm(dim=-1) / gl.reshape(-1, OP_DIM).norm(dim=-1).clamp_min(1e-12)) * 10.0
        d2_cos_l.append(c.cpu().numpy())
        d2_nr_s3_l.append(nr.cpu().numpy())

    sc_all = np.concatenate(self_vs_cross_pred_cos)
    el_all = np.concatenate(edge_cos_lam)
    d2c = np.concatenate(d2_cos_l)
    d2nr = np.concatenate(d2_nr_s3_l)

    out = {
        "d3_key_param_payload_vs_lam_cos": {k: round(float(np.mean(v)), 4) for k, v in param_cos_acc.items() if v},
        "d3_st_layer_payload_vs_lam_cos": {k: round(float(np.mean(v)), 4) for k, v in st_layer_cos_acc.items()},
        "d3_self_future_pred_vs_cross_donor_grad_on_same_cell": {
            "cos_mean": round(float(sc_all.mean()), 4),
            "cos_median": round(float(np.median(sc_all)), 4),
            "conflict_pct": round(100.0 * float((sc_all < 0).mean()), 2),
            "cos_p10": round(float(np.percentile(sc_all, 10)), 4),
            "cos_p90": round(float(np.percentile(sc_all, 90)), 4),
            "proj_retain_mean": round(float(np.where(sc_all < 0, np.sqrt(np.clip(1 - sc_all**2, 0, 1)), 1.0).mean()), 4),
        },
        "d3_per_top1_edge_demand_vs_donor_lam": {
            "cos_mean": round(float(el_all.mean()), 4),
            "conflict_pct": round(100.0 * float((el_all < 0).mean()), 2),
        },
        "d3_interquery_cos_sharing_same_top1_donor": {
            "n_multi_donors": len(edge_cos_interquery),
            "mean_pairwise_cos": round(float(np.mean(edge_cos_interquery)), 4) if edge_cos_interquery else 0.0,
            "pct_negative_interquery": round(100.0 * float((np.array(edge_cos_interquery) < 0).mean()), 2) if edge_cos_interquery else 0.0,
        },
        "d2_e38b_payload_vs_lam_per_cell": {
            "cos_mean": round(float(d2c.mean()), 4),
            "conflict_pct": round(100.0 * float((d2c < 0).mean()), 2),
            "s3_norm_ratio_median": round(float(np.median(d2nr)), 4),
        },
    }
    atomic_write_json(out, D6_PHASE0_DIR / "phase0_extra_checks.json")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
