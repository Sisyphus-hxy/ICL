#!/usr/bin/env python3
"""Unit tests for DEX1 Encoder, Dual-Rank Dynamics, Cross-Demo Reuse & Padding Invariance."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path("/data2/huangxiangyun/project/icl")
sys.path.insert(0, str(REPO_ROOT))

from dex.dex1.models import DEXPretrainModel, compute_dex_state_change_targets

VARIANTS = ["main_only", "late_fusion", "xattn_compact", "xattn_noreuse", "xattn_preserve_res"]


def main() -> None:
    torch.manual_seed(0)
    B, L, V, P, D = 8, 16, 3, 16, 768
    cls_x = torch.randn(B, L, V, D)
    sp_x = torch.randn(B, L, V, P, D)
    pad = torch.zeros(B, L, dtype=torch.bool)
    pad[0, 10:] = True
    pad[1, 12:] = True
    ep_ids = torch.tensor([0, 0, 1, 1, 2, 3, 4, 5], dtype=torch.long)

    print("=== DEX1 Model Unit Tests ===", flush=True)
    for var in VARIANTS:
        m = DEXPretrainModel(variant=var, top_k_donors=4)
        m.eval()
        enc_p = sum(p.numel() for p in m.encoder.parameters())
        tot_p = sum(p.numel() for p in m.parameters())

        # 1. Exact padding invariance test
        cls_mod = cls_x.clone()
        sp_mod = sp_x.clone()
        cls_mod[0, 10:] = 999.0
        sp_mod[0, 10:] = -999.0
        cls_mod[1, 12:] = -777.0
        sp_mod[1, 12:] = 777.0

        with torch.no_grad():
            b1, vs1 = m.encode(cls_x, sp_x, pad, return_view_summaries=True)
            b2, vs2 = m.encode(cls_mod, sp_mod, pad, return_view_summaries=True)
        diff_b = float((b1 - b2).abs().max().item())
        assert b1.shape == (B, 4, 512), f"{var}: bad shape {b1.shape}"
        assert diff_b < 1e-5, f"{var}: padding invariance FAILED! diff={diff_b}"

        # 2. Training forward + backward test
        m.train()
        if m.use_cv_sync:
            b_t, v_sum = m.encode(cls_x, sp_x, pad, return_view_summaries=True)
        else:
            b_t = m.encode(cls_x, sp_x, pad, return_view_summaries=False)
            v_sum = None
        tgts = compute_dex_state_change_targets(
            cls_x[:, :, : m.num_views], sp_x[:, :, : m.num_views], pad
        )
        lam_loss, _ = m.compute_lam_loss(b_t, tgts)
        reu_loss = b_t.new_zeros(())
        if m.reuse_module is not None:
            reu_loss, _ = m.reuse_module.forward_loss(b_t[:, :, : m.op_dim], tgts, ep_ids)
        cv_loss = b_t.new_zeros(())
        if m.use_cv_sync:
            cv_loss, _ = m.compute_cv_sync_loss(v_sum)
        tot = lam_loss + 0.25 * reu_loss + 0.10 * cv_loss
        tot.backward()

        grad_ok = all(
            (p.grad is None) or torch.isfinite(p.grad).all().item() for p in m.parameters()
        )
        assert grad_ok, f"{var}: non-finite gradient!"
        enc_grad_norm = sum(
            p.grad.norm().item() for p in m.encoder.parameters() if p.grad is not None
        )
        assert enc_grad_norm > 0.0, f"{var}: zero encoder gradient!"

        print(
            f"  [PASS] {var:20s} | enc={enc_p/1e6:5.2f}M tot={tot_p/1e6:5.2f}M | "
            f"pad_diff={diff_b:.2e} | loss={tot.item():.4f} (lam={lam_loss.item():.4f} "
            f"reu={reu_loss.item():.4f} cv={cv_loss.item():.4f})",
            flush=True,
        )

    print("ALL DEX1 UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
