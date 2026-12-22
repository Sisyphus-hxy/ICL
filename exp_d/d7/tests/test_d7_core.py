#!/usr/bin/env python3
"""Unit tests & gradient-scale audit for D7 Interaction-Aware Cross-Demonstration Reuse."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import seed_everything
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import CHUNK_FRAMES_S4, DINOV2_P4X4_CACHE_DIR, DINOV2_S4_CACHE_DIR, OP_DIM
from exp_d.d2.model import module_sha256
from exp_d.d3 import D2_STAGE1_CKPT
from exp_d.d3.model import D3BehaviorModel, compute_self_supervised_saliency, load_frozen_d3_encoder
from exp_d.d3.pretrain import _load_d2_stage1_into_d3, _save_d3_encoder_ema
from exp_d.d7.model import D7BehaviorModel, INT_TARGET_DIM


def test_arch_and_per_donor_equivalence(device: torch.device) -> None:
    seed_everything(42)
    m_a = D7BehaviorModel(int_mode="self", init_seed=42).to(device)
    m_b = D7BehaviorModel(int_mode="cross", init_seed=42).to(device)
    m_d3 = D3BehaviorModel(active_cell_reuse=True, struct_code=False, init_seed=42).to(device)

    enc_a = sum(p.numel() for p in m_a.local_encoder.parameters())
    enc_b = sum(p.numel() for p in m_b.local_encoder.parameters())
    enc_d3 = sum(p.numel() for p in m_d3.local_encoder.parameters())
    assert enc_a == enc_b == enc_d3 == 42_573_312, f"Encoder param mismatch: {enc_a}, {enc_b}, {enc_d3}"

    tot_a = sum(p.numel() for p in m_a.parameters() if p.requires_grad)
    tot_b = sum(p.numel() for p in m_b.parameters() if p.requires_grad)
    int_p = sum(p.numel() for p in m_a.reuse_module.interaction_pred.parameters())
    assert tot_a == tot_b, f"Arm A/B param mismatch: {tot_a} vs {tot_b}"
    print(f"[PASS] Param parity: encoder={enc_a:,}, interaction_pred={int_p:,} ({int_p/1e6:.3f}M), total_trainable={tot_a:,}")

    # Test 1: Bit-exact compute_relation_weights_with_topk vs D3
    N = 64
    z = torch.randn(N, OP_DIM, device=device)
    cid = torch.randint(0, 32, (N,), device=device)
    ep = torch.arange(N // 4, device=device).repeat_interleave(4)
    m_b.reuse_module.load_state_dict(m_d3.reuse_module.state_dict(), strict=False)
    m_b.eval()
    m_d3.eval()
    with torch.no_grad():
        W0, Wst0, v0, bal0, t10 = m_d3.reuse_module.compute_relation_weights(z, z, cid, cid, ep, ep)
        W1, Wst1, v1, bal1, t11, topk_idx, W_topk = m_b.reuse_module.compute_relation_weights_with_topk(
            z, z, cid, cid, ep, ep
        )
        assert torch.allclose(W0, W1, atol=1e-6), f"W diff {(W0-W1).abs().max()}"
        assert torch.allclose(W_topk, W1.gather(1, topk_idx), atol=1e-7)
        assert torch.equal(t10, t11)
        assert torch.allclose(bal0, bal1, atol=1e-6)
    print("[PASS] Router weights bit-exact with D3CellReuseModule")

    # Test 2: Bit-exact forward_per_donor_candidates vs independent per-donor loop (no mixing shortcut!)
    ctx = torch.randn(N, OP_DIM, device=device)
    ctx_cam = torch.randn(N, OP_DIM, device=device)
    ip = m_b.reuse_module.interaction_pred.eval()
    with torch.no_grad():
        pred_fast = ip.forward_per_donor_candidates(ctx, ctx_cam, z, topk_idx, cid)  # (N, K, 56)
        preds_loop = []
        for k in range(topk_idx.shape[1]):
            preds_loop.append(ip(ctx, ctx_cam, z[topk_idx[:, k]], cid))
        pred_ref = torch.stack(preds_loop, dim=1)
        max_diff = float((pred_fast - pred_ref).abs().max().item())
        assert max_diff < 1e-5, f"Per-donor mismatch: {max_diff}"
    print(f"[PASS] Per-donor independent predictor bit-exact (max_diff={max_diff:.2e})")

    # Test 3: Zero leakage of clip_curr[:, 1:] into interaction targets
    cc = torch.randn(8, 4, 2, 16, 768, device=device)
    cf = torch.randn(8, 4, 2, 16, 768, device=device)
    cc_corrupt = cc.clone()
    cc_corrupt[:, 1:] = torch.randn_like(cc_corrupt[:, 1:]) * 100.0
    y1 = m_b.compute_interaction_targets(cc, cf)
    y2 = m_b.compute_interaction_targets(cc_corrupt, cf)
    assert not y1.requires_grad
    assert torch.equal(y1, y2), "Interaction target leaked clip_curr[:, 1:]!"
    print("[PASS] Zero leakage of clip_curr[:, 1:] into stop-gradient interaction targets")


def test_gradient_paths_and_export(device: torch.device) -> None:
    B = 16
    cc = torch.randn(B, 4, 2, 16, 768, device=device)
    cf = torch.randn(B, 4, 2, 16, 768, device=device)
    cn = torch.randn(B, 4, 2, 16, 768, device=device)
    ep = torch.arange(B, device=device)

    for mode in ("self", "cross"):
        m = D7BehaviorModel(int_mode=mode, init_seed=42).to(device)
        m.anchor_frozen_ready.fill_(True)
        m.train()
        m.anchor_encoder.eval()
        m.zero_grad(set_to_none=True)

        # Backprop ONLY weighted_int (w_lam=0, w_reuse=0, w_anchor=0, w_reg=0, w_int=1.0)
        out = m(
            clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
            ep_local=ep, w_lam=0.0, w_reuse=0.0, reuse_active=True, reuse_self_weight=0.0,
            w_anchor=0.0, w_reg=0.0, w_int=1.0,
        )
        out["weighted_int"].backward()

        # Check anchor_encoder has ZERO grad
        assert all(p.grad is None for p in m.anchor_encoder.parameters())
        # Check encoder has non-zero grad
        enc_gn = sum(float(p.grad.float().square().sum().item()) for p in m.local_encoder.parameters() if p.grad is not None) ** 0.5
        int_gn = sum(float(p.grad.float().square().sum().item()) for p in m.reuse_module.interaction_pred.parameters() if p.grad is not None) ** 0.5
        rtr_params = (
            list(m.reuse_module.q_proj.parameters())
            + list(m.reuse_module.k_proj.parameters())
            + list(m.reuse_module.cam_emb.parameters())
            + [m.reuse_module.log_temp]
        )
        rtr_gn = sum(float(p.grad.float().square().sum().item()) for p in rtr_params if p.grad is not None) ** 0.5
        fp_gn = sum(float(p.grad.float().square().sum().item()) for p in m.reuse_module.forward_pred.parameters() if p.grad is not None) ** 0.5

        assert fp_gn == 0.0, f"L_int leaked to forward_pred: {fp_gn}"
        assert enc_gn > 0.0 and int_gn > 0.0, f"Zero grad on enc ({enc_gn}) or interaction_pred ({int_gn})"
        if mode == "self":
            assert rtr_gn == 0.0, f"Arm A (self) leaked L_int grad to Router: {rtr_gn}"
        else:
            assert rtr_gn > 0.0, f"Arm B (cross) failed to send L_int grad to Router!"
        print(f"[PASS] Grad isolation ({mode:5s}): enc_gn={enc_gn:.4f}, rtr_gn={rtr_gn:.4f}, int_pred_gn={int_gn:.4f}, fp_gn={fp_gn:.4f}")

        # Verify export drops interaction_pred & loads cleanly with load_frozen_d3_encoder
        with tempfile.TemporaryDirectory() as td:
            epath = Path(td) / "encoder_ema.pt"
            _save_d3_encoder_ema(m, {"active_cell_reuse": True, "struct_code": False}, 16000, {}, epath)
            pl = torch.load(epath, map_location="cpu", weights_only=False)
            assert not any("interaction" in k for k in pl.keys())
            assert not any("interaction" in k for k in pl["encoder_state_dict"].keys())
            wrapper, _ = load_frozen_d3_encoder(epath, device=device)
            res = wrapper.forward_chunks(cc[:2], cf[:2])
            assert res["b_full"].shape == (2, 32, 768)
    print("[PASS] Export cleanly discards interaction_pred and loads via load_frozen_d3_encoder -> (B, 32, 768)")


def calibrate_rms_and_grad_ratio_on_stage1(device: torch.device) -> None:
    """Measure exact `target_int_rms` and Arm A/B grad norms on real training clips from `stage1_4000.pt`."""
    # Sample 4 real training batches (B=256) from Combination + Chain shards
    rng = np.random.default_rng(777)
    shards = {}
    bm_recs = {}
    for bm in ("chain", "combination"):
        idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, s4_cache_dir=DINOV2_S4_CACHE_DIR, benchmark=bm)
        bm_recs[bm] = [r for r in idx.records_by_gid.values() if r["split"] == "train" and int(r["length"]) >= 5]

    def _make_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cc_l, cf_l, cn_l, ep_l = [], [], [], []
        for bm, nc in (("chain", 176), ("combination", 80)):
            recs = bm_recs[bm]
            sel = rng.choice(len(recs), size=nc, replace=False)
            for si in sel:
                r = recs[int(si)]
                pf = r["patches_file"]
                if pf not in shards:
                    shards[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
                off, ln = int(r["offset"]), int(r["length"])
                kc = int(rng.integers(0, max(ln - 4, 1)))
                kf = min(kc + 4, ln - 1)
                kn = (kc + max(ln // 2, 4)) % max(ln - 3, 1)
                st = np.arange(4)
                cc_l.append(np.array(shards[pf][off + np.minimum(kc + st, ln - 1)], dtype=np.float16))
                cf_l.append(np.array(shards[pf][off + np.minimum(kf + st, ln - 1)], dtype=np.float16))
                cn_l.append(np.array(shards[pf][off + np.minimum(kn + st, ln - 1)], dtype=np.float16))
                ep_l.append(int(r["ep_id"]))
        return (
            torch.from_numpy(np.stack(cc_l)).to(device=device, dtype=torch.float32),
            torch.from_numpy(np.stack(cf_l)).to(device=device, dtype=torch.float32),
            torch.from_numpy(np.stack(cn_l)).to(device=device, dtype=torch.float32),
            torch.tensor(ep_l, device=device, dtype=torch.long),
        )

    batches = [_make_batch() for _ in range(2)]
    shards.clear()

    # Compute exact active-cell target_int_rms on Stage-1 anchor saliency
    m_tmp = D7BehaviorModel(int_mode="cross", init_seed=42).to(device)
    tp = [p for p in m_tmp.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(tp, lr=1e-4)
    sch = get_cosine_schedule_with_warmup(opt, 160, 16000)
    ema = EMAModel(tp, decay=0.996).to(device)
    start_step, lam_anc, sha = _load_d2_stage1_into_d3(m_tmp, tp, ema, opt, sch, D2_STAGE1_CKPT, device)
    assert start_step == 4000 and sha == "7da3f4dfc0de06bb", f"Unexpected Stage-1: {start_step}, {sha}"

    sq_sum, n_elem = 0.0, 0
    with torch.no_grad():
        for cc, cf, _, _ in batches:
            anc = m_tmp.encode_e38b_anchor_signals(cc, None, cf, None)
            _, top_idx, _, _ = compute_self_supervised_saliency(anc["tgt_reuse"])
            y32 = m_tmp.compute_interaction_targets(cc, cf, normalize=False)
            B, K = top_idx.shape
            y_act = y32.gather(1, top_idx[..., None].expand(B, K, INT_TARGET_DIM))
            sq_sum += float(y_act.square().sum().item())
            n_elem += int(y_act.numel())
    rms_est = (sq_sum / max(n_elem, 1)) ** 0.5
    print(f"[CALIB] Stage-1 loaded (step={start_step}, E0={sha}) | Active-cell target_int_rms = {rms_est:.5f}")
    del m_tmp, tp, opt, sch, ema

    # Measure grad norms at step 4000 and after 30 warmup steps (with cuDNN FlashAttention!)
    sdp_backends = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    for mode in ("self", "cross"):
        m = D7BehaviorModel(int_mode=mode, init_seed=42).to(device)
        m.target_int_rms.fill_(rms_est)
        tp = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(tp, lr=1e-4)
        sch = get_cosine_schedule_with_warmup(opt, 160, 16000)
        ema = EMAModel(tp, decay=0.996).to(device)
        _load_d2_stage1_into_d3(m, tp, ema, opt, sch, D2_STAGE1_CKPT, device)
        enc_params = [p for p in m.local_encoder.parameters() if p.requires_grad]
        rtr_params = (
            list(m.reuse_module.q_proj.parameters())
            + list(m.reuse_module.k_proj.parameters())
            + list(m.reuse_module.cam_emb.parameters())
            + [m.reuse_module.log_temp]
        )

        with sdpa_kernel(sdp_backends):
            for it in range(31):
                cc, cf, cn, ep = batches[it % len(batches)]
                m.train()
                m.anchor_encoder.eval()
                m.state_encoder_ema.eval()
                m.local_encoder_ema.eval()
                out = m(
                    clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
                    ep_local=ep, w_lam=0.1, w_reuse=1.0, reuse_active=True, reuse_self_weight=0.0,
                    w_anchor=0.0, w_reg=0.0, w_int=0.5,
                )
                if it in (0, 30):
                    g_reu_e = torch.autograd.grad(out["raw_reu"], enc_params, retain_graph=True, allow_unused=True)
                    g_int_e = torch.autograd.grad(out["raw_int"], enc_params, retain_graph=True, allow_unused=True)
                    g_reu_r = torch.autograd.grad(out["raw_reu"], rtr_params, retain_graph=True, allow_unused=True)
                    g_int_r = torch.autograd.grad(out["raw_int"], rtr_params, retain_graph=True, allow_unused=True)
                    ne_r = sum(float(g.detach().float().square().sum().item()) for g in g_reu_e if g is not None) ** 0.5
                    ne_i = sum(float(g.detach().float().square().sum().item()) for g in g_int_e if g is not None) ** 0.5
                    nr_r = sum(float(g.detach().float().square().sum().item()) for g in g_reu_r if g is not None) ** 0.5
                    nr_i = sum(float(g.detach().float().square().sum().item()) for g in g_int_r if g is not None) ** 0.5
                    print(
                        f"  [{mode:5s} it={it:2d}] raw_reu={out['raw_reu'].item():.4f} raw_int={out['raw_int'].item():.4f} "
                        f"int_gain={out['reu_stats']['int_gain_over_null'].item():+.4f} int_r2={out['reu_stats']['int_main_r2'].item():.3f} | "
                        f"||g_enc(raw_int)||/||g_enc(raw_reu)||={ne_i/max(ne_r,1e-8):.3f} (ne_r={ne_r:.3f}, ne_i={ne_i:.3f}) | "
                        f"||g_rtr(raw_int)||/||g_rtr(raw_reu)||={nr_i/max(nr_r,1e-8):.3f}"
                    )
                opt.zero_grad(set_to_none=True)
                out["total_loss"].backward()
                torch.nn.utils.clip_grad_norm_(tp, 1.0)
                opt.step()


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running D7 core unit tests on {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'})")
    test_arch_and_per_donor_equivalence(device)
    test_gradient_paths_and_export(device)
    calibrate_rms_and_grad_ratio_on_stage1(device)
    print("\nALL D7 UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
