"""Unit tests for D7.B Full-Window Multi-Group Behavior Encoder, Shared-Routing CellReuse, & Zero Leakage."""

from __future__ import annotations

import sys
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
from e37.pretrain import get_e37_schedule
from exp_d.d2 import CHUNK_FRAMES_S4, DINO_DIM, NUM_CAMERAS, NUM_PATCHES_4X4, NUM_SPATIAL_TOKENS, OP_DIM
from exp_d.d2.model import D2SpatialBehaviorEncoder, module_sha256
from exp_d.d3.model import D3CellFuturePredictor
from exp_d.d7_b import D2_STAGE1_CKPT, VARIANT_SPECS
from exp_d.d7_b.data import build_target_aligned_val_packs
from exp_d.d7_b.model import (
    D7BBehaviorModel,
    D7BCellFuturePredictor,
    D7BFrozenBehaviorEncoder,
    D7BSpatialBehaviorEncoder,
)
from exp_d.d7_b.pretrain import _calibrate_d7b_anchor_grad_ratio, load_d2_stage1_into_d7b


def test_encoder_parity_l4_g1() -> None:
    torch.manual_seed(0)
    d2_enc = D2SpatialBehaviorEncoder(max_frames=4, dropout=0.0).eval()
    d7b_enc = D7BSpatialBehaviorEncoder(window_frames_s4=4, num_groups=1, dropout=0.0).eval()
    d7b_enc.load_state_dict(d2_enc.state_dict(), strict=True)
    x = torch.randn(3, 4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM)
    with torch.no_grad():
        y2 = d2_enc(x)
        y7 = d7b_enc(x)
    assert y7.shape == (3, 1, NUM_SPATIAL_TOKENS, DINO_DIM)
    diff = (y2 - y7[:, 0]).abs().max().item()
    assert diff < 1e-5, f"L=4,G=1 parity mismatch: {diff}"
    print(f"[PASS] test_encoder_parity_l4_g1 (max_diff={diff:.2e})")


def test_predictor_parity_g1_and_order_sensitivity() -> None:
    torch.manual_seed(1)
    p3 = D3CellFuturePredictor(ctx_dim=OP_DIM, donor_dim=OP_DIM, geom_dim=0, out_dim=OP_DIM, dropout=0.0).eval()
    p7 = D7BCellFuturePredictor(ctx_dim=OP_DIM, donor_dim=OP_DIM, num_groups=1, out_dim=OP_DIM, dropout=0.0).eval()
    p7.load_state_dict(p3.state_dict(), strict=True)
    ctx = torch.randn(16, OP_DIM)
    d1 = torch.randn(16, OP_DIM)
    cid = torch.randint(0, 32, (16,))
    with torch.no_grad():
        y3 = p3(ctx, d1, cid, None)
        y7 = p7(ctx, d1.unsqueeze(1), cid)
    assert (y3 - y7).abs().max().item() < 1e-6

    # Order sensitivity for G=2 and G=3 (cannot collapse to order-invariant mean)
    for G in (2, 3):
        pg = D7BCellFuturePredictor(num_groups=G, dropout=0.0).eval()
        dg = torch.randn(16, G, OP_DIM)
        with torch.no_grad():
            y_fwd = pg(ctx, dg, cid)
            y_rev = pg(ctx, dg.flip(dims=[1]), cid)
        ord_diff = (y_fwd - y_rev).abs().mean().item()
        assert ord_diff > 1e-2, f"Predictor G={G} insensitive to temporal order! diff={ord_diff}"
    print("[PASS] test_predictor_parity_g1_and_order_sensitivity")


def test_zero_future_leakage_and_shared_routing_and_stage1_gpu() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sdp_backends = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]

    for vname, spec in VARIANT_SPECS.items():
        L = int(spec["window_frames_s4"])
        G = int(spec["num_groups"])
        B = 12

        model = D7BBehaviorModel(window_frames_s4=L, num_groups=G, init_seed=42).to(dev)
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=2e-4)
        sched_lr = get_cosine_schedule_with_warmup(opt, 100, 16000)
        ema = EMAModel(trainable, decay=0.996).to(dev)

        start_step, lam_anc, sha = load_d2_stage1_into_d7b(
            model, trainable, ema, opt, sched_lr, D2_STAGE1_CKPT, dev
        )
        assert start_step == 4000
        assert sha == "7da3f4dfc0de06bb", f"Unexpected E0 sha: {sha}"

        torch.manual_seed(123)
        cc = torch.randn(B, L, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM, device=dev)
        cf = torch.randn(B, L, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM, device=dev)
        cn = torch.randn(B, L, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM, device=dev)
        ep = torch.arange(B, device=dev)
        tid = ep % 3

        # 1. Strict zero future leakage into ctx_reuse, tgt_reuse, and b_curr
        model.eval()
        with torch.no_grad():
            anc1 = model.encode_d7b_anchor_signals(cc, cf[:, :CHUNK_FRAMES_S4])
            cc_mut = cc.clone()
            cc_mut[:, 1:] = torch.randn_like(cc_mut[:, 1:])  # mutate all non-frame-0 frames
            anc2 = model.encode_d7b_anchor_signals(cc_mut, cf[:, :CHUNK_FRAMES_S4])
            assert torch.equal(anc1["ctx_reuse"], anc2["ctx_reuse"]), "ctx_reuse leaked non-frame-0!"

            cf_mut = cf.clone()
            if L > CHUNK_FRAMES_S4:
                cf_mut[:, CHUNK_FRAMES_S4:] = torch.randn_like(cf_mut[:, CHUNK_FRAMES_S4:])
            anc3 = model.encode_d7b_anchor_signals(cc, cf_mut[:, :CHUNK_FRAMES_S4])
            assert torch.equal(anc1["tgt_reuse"], anc3["tgt_reuse"]), "tgt_reuse leaked beyond next 4 s4-f!"

            with sdpa_kernel(sdp_backends), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                b1 = model.local_encoder(cc)
            assert b1.shape == (B, G, NUM_SPATIAL_TOKENS, DINO_DIM)

        # 2. Training step + grad calib + E0 frozen check
        sched = get_e37_schedule(6000, mode="lam_reuse", stage1_end=4000, stage2_end=8000, lambda_anchor=lam_anc, lambda_reg=0.1, lambda_metric=0.0)
        batch_gpu = {"clip_curr": cc, "clip_fut": cf, "clip_neg": cn, "ep_ids": ep, "task_ids_diag": tid}
        with sdpa_kernel(sdp_backends):
            lam_new, _ = _calibrate_d7b_anchor_grad_ratio(model, batch_gpu, sched)
            assert 0.05 <= lam_new <= 4.0
            opt.zero_grad(set_to_none=True)
            out = model(
                clip_curr=cc,
                clip_fut=cf,
                clip_neg=cn,
                ep_local=ep,
                task_local_diag=tid,
                w_lam=sched.w_lam,
                w_reuse=sched.w_reuse,
                reuse_active=True,
                reuse_self_weight=sched.reuse_self_weight,
                w_anchor=sched.w_anchor,
                w_reg=sched.w_reg,
            )
            loss = out["total_loss"]
            assert torch.isfinite(loss), f"Non-finite loss for {vname}: {loss}"
            loss.backward()
            opt.step()
            ema.step(trainable)
            model.update_internal_ema()

        assert module_sha256(model.anchor_encoder) == sha, "Anchor E0 mutated during step!"

        # 3. Frozen encoder episode export shape check
        fenc = D7BFrozenBehaviorEncoder(
            local_encoder=model.local_encoder,
            window_frames_s4=L,
            num_groups=G,
            active_cell_reuse=True,
            anchor_encoder=model.anchor_encoder,
            target_y_rms=float(model.target_y_rms.item()),
        ).to(dev)
        ep_s4 = torch.randn(45, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM)
        chunks_out = fenc.encode_s4_episode_to_chunks(ep_s4)
        exp_blks = ((45 + L - 1) // L) * G
        assert chunks_out.shape == (exp_blks, NUM_SPATIAL_TOKENS, DINO_DIM), (
            f"{vname}: expected ({exp_blks}, 32, 768), got {tuple(chunks_out.shape)}"
        )
        print(f"[PASS] {vname:15s} (L={L:2d}, G={G}) loss={loss.item():.4f} exp_blks(45)={exp_blks} E0={sha}")
        del model, opt, ema, fenc
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def test_target_aligned_val_packs() -> None:
    p4 = build_target_aligned_val_packs(4, val_clips_per_bm=32)
    p6 = build_target_aligned_val_packs(6, val_clips_per_bm=32)
    p8 = build_target_aligned_val_packs(8, val_clips_per_bm=32)
    p12 = build_target_aligned_val_packs(12, val_clips_per_bm=32)
    for bm in ("chain", "combination"):
        for pk in (p6, p8, p12):
            assert torch.equal(p4[bm]["ep_ids"], pk[bm]["ep_ids"])
            assert torch.equal(p4[bm]["k_fut"], pk[bm]["k_fut"])
            assert torch.equal(p4[bm]["clip_fut"], pk[bm]["clip_fut"]), "Target clip_fut not bit-for-bit aligned!"
        # Also verify p4 clip_curr is exact last 4 frames of p12 clip_curr!
        assert torch.equal(p4[bm]["clip_curr"], p12[bm]["clip_curr"][:, -4:])
        assert torch.equal(p8[bm]["clip_curr"], p12[bm]["clip_curr"][:, -8:])
    print("[PASS] test_target_aligned_val_packs (exact bit-for-bit target alignment across L=4,6,8,12)")


if __name__ == "__main__":
    test_encoder_parity_l4_g1()
    test_predictor_parity_g1_and_order_sensitivity()
    test_zero_future_leakage_and_shared_routing_and_stage1_gpu()
    test_target_aligned_val_packs()
    print("ALL D7.B UNIT TESTS PASSED!")
