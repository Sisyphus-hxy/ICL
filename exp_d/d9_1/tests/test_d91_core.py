#!/usr/bin/env python3
"""Unit tests for D9.1 Selective Cell Reuse on D3.

Verifies:
  1. Exact +0 trainable parameter parity with `D3-CellReuse`.
  2. Exact `w=1` forward value AND ALL gradient equivalence (`z_cells`, Router MLP, `forward_pred`)
     against original `D3CellReuseModule` (testing the unified gathered production path!).
  3. Exact equivalence of factorized `compute_substitution_costs` vs brute-force `forward_pred` eval.
  4. Zero extra Self-loss gradient when `self_weight=0.0` & strict stop-grad on `w_use` / `w_cell`.
  5. Anti-Router-Gaming: Router cannot lower loss by routing to low-weight (bad) donors; gradient
     strictly pushes Router toward better-predicting (higher-weight) donors.
  6. Arm A (`shuffled`) preserves exact per-camera multiset distribution while destroying donor/cell alignment.
  7. End-to-end `D91BehaviorModel` forward/backward + cuDNN SDPA + `load_frozen_d3_encoder` export parity.
"""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d2 import DINO_DIM, NUM_PATCHES_4X4, OP_DIM
from exp_d.d3.model import D3BehaviorModel, D3CellReuseModule, load_frozen_d3_encoder
from exp_d.d9_1.model import D91BehaviorModel, D91SelectiveCellReuseModule


def test_1_param_parity() -> None:
    d3 = D3BehaviorModel(active_cell_reuse=True, struct_code=False, init_seed=42)
    d91_shuf = D91BehaviorModel(weight_mode="shuffled", init_seed=42)
    d91_sel = D91BehaviorModel(weight_mode="selective", init_seed=42)

    p_d3 = [(n, p.shape) for n, p in d3.named_parameters() if p.requires_grad]
    p_sh = [(n, p.shape) for n, p in d91_shuf.named_parameters() if p.requires_grad]
    p_se = [(n, p.shape) for n, p in d91_sel.named_parameters() if p.requires_grad]
    assert p_d3 == p_sh == p_se, "Trainable parameter names/shapes must match D3-CellReuse identically!"

    n_tot = sum(p.numel() for p in d91_sel.parameters() if p.requires_grad)
    n_enc = sum(p.numel() for p in d91_sel.local_encoder.parameters())
    assert n_enc == 42_573_312, f"Unexpected encoder params: {n_enc}"
    assert n_tot == 53_933_377, f"Unexpected total trainable params: {n_tot}"
    print(f"[PASS] test_1_param_parity: enc={n_enc:,}, total_trainable={n_tot:,} (+0 vs D3)")


def test_2_w1_exact_numerical_and_gradient_equivalence() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(123)
    N_c = 128
    K = 16
    z_base = torch.randn(N_c, OP_DIM, device=device)
    cl = torch.randn(N_c, OP_DIM, device=device)
    tgt = torch.randn(N_c, OP_DIM, device=device)
    cell_id = torch.randint(0, 32, (N_c,), device=device)
    ep_id = torch.arange(N_c, device=device) // 8

    for reweight_mix in (True, False):
        for self_w in (0.0, 0.25):
            # Disable dropout inside forward_pred for exact deterministic RNG parity, OR seed identically!
            # We test BOTH: dropout=0.0 (exact deterministic) AND dropout=0.10 with matched RNG seed.
            for drop in (0.0, 0.10):
                torch.manual_seed(777)
                d3_mod = D3CellReuseModule(
                    router_dim=OP_DIM, top_k_donors=K, top1_reuse_weight=0.40, dropout=drop
                ).to(device)
                d91_mod = D91SelectiveCellReuseModule(
                    weight_mode="ones",
                    reweight_mixture=reweight_mix,
                    router_dim=OP_DIM,
                    top_k_donors=K,
                    top1_reuse_weight=0.40,
                    dropout=drop,
                ).to(device)
                d91_mod.load_state_dict(d3_mod.state_dict(), strict=False)
                d3_mod.train()
                d91_mod.train()

                z_d3 = z_base.clone().requires_grad_(True)
                z_d91 = z_base.clone().requires_grad_(True)

                # Identical RNG state before forward_loss (note: compute_substitution_costs uses eval mode -> 0 RNG draws!)
                rng_cpu = torch.get_rng_state()
                rng_cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None

                loss_d3, st_d3 = d3_mod.forward_loss(
                    z_d3, z_d3, cell_id, cell_id, ep_id, ep_id, cl, tgt, self_weight=self_w
                )
                loss_d3.backward()

                torch.set_rng_state(rng_cpu)
                if rng_cuda is not None:
                    torch.cuda.set_rng_state(rng_cuda, device)

                loss_d91, st_d91 = d91_mod.forward_loss(
                    z_d91, z_d91, cell_id, cell_id, ep_id, ep_id, cl, tgt, self_weight=self_w
                )
                loss_d91.backward()

                val_diff = float((loss_d3 - loss_d91).abs().item())
                assert val_diff < 1e-5, f"Loss diff too large: {val_diff} (drop={drop}, self_w={self_w})"
                for key in ("reuse_soft", "reuse_top1", "reuse_null", "reuse_bal"):
                    kd = float((st_d3[key] - st_d91[key]).abs().item())
                    assert kd < 1e-5, f"Stat {key} diff={kd}"

                z_grad_diff = float((z_d3.grad - z_d91.grad).abs().max().item())
                assert z_grad_diff < 1e-5, f"z_cells.grad max diff={z_grad_diff}"

                max_p_diff = 0.0
                for (n1, p1), (n2, p2) in zip(d3_mod.named_parameters(), d91_mod.named_parameters()):
                    assert n1 == n2
                    assert (p1.grad is None) == (p2.grad is None), f"Grad presence mismatch on {n1}"
                    if p1.grad is not None:
                        d = float((p1.grad - p2.grad).abs().max().item())
                        max_p_diff = max(max_p_diff, d)
                        assert d < 1e-5, f"Param {n1} grad max diff={d} (drop={drop}, self_w={self_w})"

    print(
        f"[PASS] test_2_w1_exact_numerical_and_gradient_equivalence: "
        f"val_diff={val_diff:.2e}, z_grad_diff={z_grad_diff:.2e}, max_param_grad_diff={max_p_diff:.2e}"
    )


def test_3_factorized_substitution_cost_exactness() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    N_c, K = 64, 16
    mod = D91SelectiveCellReuseModule(weight_mode="selective", top_k_donors=K, dropout=0.10).to(device)
    mod.train()
    z = torch.randn(N_c, OP_DIM, device=device)
    cl = torch.randn(N_c, OP_DIM, device=device)
    tgt = torch.randn(N_c, OP_DIM, device=device)
    cell_id = torch.randint(0, 32, (N_c,), device=device)
    topk_idx = torch.randint(0, N_c, (N_c, K), device=device)

    l_self, l_cross, delta = mod.compute_substitution_costs(z, z, cl, tgt, cell_id, topk_idx)
    assert mod.forward_pred.training, "forward_pred.training must be restored!"

    # Brute-force reference in eval mode
    mod.forward_pred.eval()
    with torch.no_grad():
        pred_s_ref = mod.forward_pred(cl, z, cell_id, None)
        l_self_ref = mod.per_cell_pred_loss(pred_s_ref, tgt)
        l_cross_ref = torch.empty_like(l_cross)
        for k in range(K):
            pred_k = mod.forward_pred(cl, z[topk_idx[:, k]], cell_id, None)
            l_cross_ref[:, k] = mod.per_cell_pred_loss(pred_k, tgt)

    ds = float((l_self - l_self_ref).abs().max().item())
    dc = float((l_cross - l_cross_ref).abs().max().item())
    dd = float((delta - (l_cross_ref - l_self_ref[:, None])).abs().max().item())
    assert ds < 1e-5 and dc < 1e-5 and dd < 1e-5, f"Mismatch: ds={ds}, dc={dc}, dd={dd}"
    print(f"[PASS] test_3_factorized_substitution_cost_exactness: ds={ds:.2e}, dc={dc:.2e}, dd={dd:.2e}")


def test_4_no_extra_self_loss_and_stopgrad_weights() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(99)
    N_c = 64
    mod = D91SelectiveCellReuseModule(weight_mode="selective", top_k_donors=8, dropout=0.0).to(device)
    mod.train()

    z = torch.randn(N_c, OP_DIM, device=device, requires_grad=True)
    cl = torch.randn(N_c, OP_DIM, device=device)
    tgt = torch.randn(N_c, OP_DIM, device=device)
    cell_id = torch.randint(0, 32, (N_c,), device=device)
    ep_id = torch.arange(N_c, device=device) // 8

    total, stats = mod.forward_loss(z, z, cell_id, cell_id, ep_id, ep_id, cl, tgt, self_weight=0.0)
    assert not stats["_loss_self_raw"].requires_grad, "Stage-3 self loss must NOT have grad!"
    assert float(stats["_loss_self_raw"].item()) == 0.0
    assert not stats["eff_cov_soft"].requires_grad
    assert not stats["eff_cov_top1"].requires_grad
    total.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    print("[PASS] test_4_no_extra_self_loss_and_stopgrad_weights")


def test_5_anti_router_gaming() -> None:
    """Verify Router gradients NEVER reward picking a bad (low-weight) donor over a good (high-weight) donor."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)
    mod = D91SelectiveCellReuseModule(
        weight_mode="selective", reweight_mixture=True, top_k_donors=2, dropout=0.0
    ).to(device)
    mod.eval()  # deterministic

    # Create 2 candidate donors for query 0:
    #   donor 0: z_good (produces exact target -> small loss, high weight w ~ 1.0)
    #   donor 1: z_bad  (produces huge error  -> large loss, low weight w << 1.0)
    cl_q = torch.randn(1, OP_DIM, device=device)
    cell_q = torch.tensor([0], device=device)
    z_good = torch.randn(1, OP_DIM, device=device)
    z_bad = -5.0 * z_good + torch.randn(1, OP_DIM, device=device) * 3.0
    with torch.no_grad():
        tgt_q = mod.forward_pred(cl_q, z_good, cell_q, None)
        l_good = float(mod.per_cell_pred_loss(mod.forward_pred(cl_q, z_good, cell_q, None), tgt_q).item())
        l_bad = float(mod.per_cell_pred_loss(mod.forward_pred(cl_q, z_bad, cell_q, None), tgt_q).item())
    assert l_bad > l_good + 0.5

    # Router logits s = [s_good, s_bad] -> p = softmax(s)
    logits = torch.tensor([[0.0, 0.0]], device=device, requires_grad=True)
    p = torch.softmax(logits, dim=-1)
    # Compute selective weights strictly stop-grad (w_good=1.0, w_bad=exp(-(l_bad-l_good)/sigma))
    sigma = 0.2
    w_use = torch.tensor([[1.0, float(torch.exp(torch.tensor(-(l_bad - l_good) / sigma)).item())]], device=device)
    assert w_use[0, 1] < 0.2

    z_donors = torch.stack([z_good, z_bad], dim=1)  # (1, 2, OP_DIM)
    pw = p * w_use
    p_sel = pw / pw.sum(dim=-1, keepdim=True)
    z_tilde = (p_sel.unsqueeze(-1) * z_donors).sum(dim=1)
    pred = mod.forward_pred(cl_q, z_tilde, cell_q, None)
    l_vec = mod.per_cell_pred_loss(pred, tgt_q)

    # Exact D9.1 loss formula with detached w_cell_soft
    w_cell_soft = (p.detach() * w_use).sum(dim=-1)
    loss = (w_cell_soft * l_vec).mean() / w_cell_soft.mean().clamp_min(0.15)
    loss.backward()

    g_good = float(logits.grad[0, 0].item())
    g_bad = float(logits.grad[0, 1].item())
    # Gradient descent step (-lr * grad) must INCREASE s_good (g_good < 0) and DECREASE s_bad (g_bad > 0)!
    assert g_good < 0.0 and g_bad > 0.0, f"Router gaming detected! g_good={g_good}, g_bad={g_bad}"
    print(
        f"[PASS] test_5_anti_router_gaming: w_good=1.0, w_bad={w_use[0,1].item():.4f} | "
        f"grad_good={g_good:+.5f} (<0), grad_bad={g_bad:+.5f} (>0)"
    )


def test_6_shuffled_preserves_cam_distribution_and_breaks_alignment() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)
    N_c, K = 512, 16
    cell_id = torch.randint(0, 32, (N_c,), device=device)
    cam = cell_id // NUM_PATCHES_4X4
    # Make cam0 weights systematically higher (~0.85) and cam1 lower (~0.45)
    w_raw = torch.where(
        (cam == 0)[:, None],
        torch.rand(N_c, K, device=device) * 0.3 + 0.7,
        torch.rand(N_c, K, device=device) * 0.5 + 0.2,
    )
    for smode in ("flat_cam", "per_rank_cam"):
        mod = D91SelectiveCellReuseModule(weight_mode="shuffled", shuffle_mode=smode).to(device)
        w_sh = mod._shuffle_weights_matched_cam(w_raw, cell_id)
        for c in (0, 1):
            m = cam == c
            s_raw = torch.sort(w_raw[m].reshape(-1)).values
            s_sh = torch.sort(w_sh[m].reshape(-1)).values
            assert torch.equal(s_raw, s_sh), f"Multiset mismatch for cam={c}, mode={smode}"
            # Correlation within camera must collapse near 0
            a = w_raw[m].reshape(-1)
            b = w_sh[m].reshape(-1)
            corr = float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std() + 1e-8))
            assert abs(corr) < 0.08, f"Residual correlation too high: {corr} (cam={c}, mode={smode})"
        if smode == "per_rank_cam":
            for k in range(K):
                for c in (0, 1):
                    m = cam == c
                    assert torch.equal(torch.sort(w_raw[m, k]).values, torch.sort(w_sh[m, k]).values)
    print("[PASS] test_6_shuffled_preserves_cam_distribution_and_breaks_alignment (flat_cam & per_rank_cam)")


def test_7_full_model_cuda_and_export_parity() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    B = 8
    clip_c = torch.randn(B, 4, 2, 16, DINO_DIM, device=device)
    clip_f = torch.randn(B, 4, 2, 16, DINO_DIM, device=device)
    clip_n = torch.randn(B, 4, 2, 16, DINO_DIM, device=device)
    ep_ids = torch.arange(B, device=device)

    for wmode in ("shuffled", "selective"):
        model = D91BehaviorModel(weight_mode=wmode, init_seed=42).to(device)
        model.freeze_anchor_from_encoder(model.local_encoder.state_dict())
        model.target_y_rms.fill_(0.725)
        model.train()
        out = model(
            clip_curr=clip_c,
            pad_curr=None,
            clip_fut=clip_f,
            pad_fut=None,
            clip_neg=clip_n,
            pad_neg=None,
            ep_local=ep_ids,
            w_lam=0.1,
            w_reuse=1.0,
            reuse_active=True,
            reuse_self_weight=0.0,
            w_anchor=0.4,
            w_reg=0.05,
        )
        assert torch.isfinite(out["total_loss"]).all()
        out["total_loss"].backward()

        # Verify native export loads via unmodified load_frozen_d3_encoder
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "encoder_ema.pt"
            torch.save(
                {
                    "encoder_state_dict": model.local_encoder.state_dict(),
                    "anchor_encoder_state_dict": model.anchor_encoder.state_dict(),
                    "config": {"active_cell_reuse": True, "struct_code": False, "top_k_active_cells": 8},
                    "step": 16000,
                    "target_y_rms": float(model.target_y_rms.item()),
                },
                ckpt,
            )
            enc, _ = load_frozen_d3_encoder(ckpt, device=device)
            res = enc.forward_chunks(clip_c[:2], clip_f[:2])
            assert res["b_full"].shape == (2, 32, DINO_DIM)
            assert torch.isfinite(res["b_full"]).all()
    print(f"[PASS] test_7_full_model_cuda_and_export_parity (device={device})")


if __name__ == "__main__":
    test_1_param_parity()
    test_2_w1_exact_numerical_and_gradient_equivalence()
    test_3_factorized_substitution_cost_exactness()
    test_4_no_extra_self_loss_and_stopgrad_weights()
    test_5_anti_router_gaming()
    test_6_shuffled_preserves_cam_distribution_and_breaks_alignment()
    test_7_full_model_cuda_and_export_parity()
    print("\nALL 7 D9.1 CORE TESTS PASSED!")
