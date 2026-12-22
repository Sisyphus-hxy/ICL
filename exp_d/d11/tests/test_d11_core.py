#!/usr/bin/env python3
"""Unit Tests for D11 Core Components (Sampling, Dual-Arm Pools, Reader, Gradients, Export, Consistency)."""

from __future__ import annotations

import tempfile
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import seed_everything
from exp_d.d2 import CHUNK_FRAMES_S4, DINO_DIM, NUM_CAMERAS, NUM_PATCHES_4X4, NUM_SPATIAL_TOKENS, OP_DIM
from exp_d.d3.model import load_frozen_d3_encoder

from exp_d.d11 import D11_READER_DIM, D11_READER_HEADS
from exp_d.d11.data import build_dual_arm_pools, sample_4_quartile_starts
from exp_d.d11.model import D11BehaviorModel, D11ConditionalReuseReader
from exp_d.d11.pretrain import _save_d11_encoder_ema
from exp_d.d11.report_consistency import assert_d101_report_markdown_consistent


def _make_synthetic_64x4_batch(E: int = 16, device: torch.device = torch.device("cpu"), seed: int = 777):
    rng = np.random.default_rng(seed)
    B = E * 4
    lens = rng.integers(16, 48, size=E)
    kc, kf, kn, rt, qid = sample_4_quartile_starts(lens, rng)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Give each episode a distinct scene bias + stage motion so distribution matching is non-trivial
    ep_bg = torch.randn((E, 1, 1, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), generator=gen)
    ch_dyn = torch.randn((E, 4, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), generator=gen) * 0.4
    clip_curr = (ep_bg + ch_dyn).reshape(B, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM).to(device)
    clip_fut = torch.randn((B, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), generator=gen).to(device)
    clip_neg = torch.randn((B, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), generator=gen).to(device)
    query_2f = clip_curr[:, :2].clone()
    z0_curr = torch.randn((B, NUM_SPATIAL_TOKENS, OP_DIM), generator=gen).to(device)
    ep_ids = torch.arange(E, device=device).repeat_interleave(4)
    rel_time = torch.from_numpy(rt.reshape(B)).to(device)
    quartile_id = torch.from_numpy(qid.reshape(B)).to(device)
    return {
        "clip_curr": clip_curr,
        "clip_fut": clip_fut,
        "clip_neg": clip_neg,
        "query_2f": query_2f,
        "z0_curr": z0_curr,
        "ep_ids": ep_ids,
        "rel_time": rel_time,
        "quartile_id": quartile_id,
    }


def test_1_quartile_sampling_invariants() -> None:
    rng = np.random.default_rng(123)
    lens = np.array([5, 8, 12, 20, 45, 70], dtype=np.int64)
    kc, kf, kn, rt, qid = sample_4_quartile_starts(lens, rng)
    assert kc.shape == (6, 4) and rt.shape == (6, 4)
    assert (rt >= 0.0).all() and (rt <= 1.0).all()
    assert (kc[:, 0] <= kc[:, 1]).all() and (kc[:, 1] <= kc[:, 2]).all() and (kc[:, 2] <= kc[:, 3]).all()
    # For episodes with len >= 20, chunks strictly increase across quartiles
    for i in (3, 4, 5):
        assert len(np.unique(kc[i])) == 4, f"Expected 4 distinct chunks for len={lens[i]}, got {kc[i]}"
    assert (kf < lens[:, None]).all()
    print("[PASS] test_1_quartile_sampling_invariants")


def test_2_dual_arm_pool_invariants_and_zero_future_leak() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    b = _make_synthetic_64x4_batch(E=16, device=dev, seed=42)
    B = b["clip_curr"].shape[0]

    p1 = build_dual_arm_pools(b["z0_curr"], b["clip_curr"], b["ep_ids"], b["rel_time"], b["quartile_id"], perm_seed=999)
    p2 = build_dual_arm_pools(b["z0_curr"], b["clip_curr"], b["ep_ids"], b["rel_time"], b["quartile_id"], perm_seed=999)

    assert torch.equal(p1["pos_idx"], p2["pos_idx"])
    assert torch.equal(p1["pool_group"], p2["pool_group"])
    assert torch.equal(p1["pool_indep"], p2["pool_indep"])

    # Positive donor is strictly cross-trajectory and lands at the EXACT same permuted slot in both arms!
    row = torch.arange(B, device=dev)
    pos_slot = p1["pos_slot_in_pool"]
    assert (b["ep_ids"][p1["pos_idx"]] != b["ep_ids"]).all()
    assert torch.equal(p1["pool_group"][row, pos_slot], p1["pos_idx"])
    assert torch.equal(p1["pool_indep"][row, pos_slot], p1["pos_idx"])

    # Arm B: all 4 candidates belong to the EXACT SAME donor trajectory != ep_q
    ep_grp = b["ep_ids"][p1["pool_group"]]  # (B, 4)
    assert (ep_grp == ep_grp[:, :1]).all(), "Arm B pool must come from 1 donor trajectory!"
    assert (ep_grp[:, 0] != b["ep_ids"]).all()
    # And all 4 chunks of that donor trajectory are distinct
    for i in range(B):
        assert len(set(p1["pool_group"][i].tolist())) == 4

    # Arm A: all 4 candidates belong to 4 DISTINCT trajectories, all != ep_q
    ep_ind = b["ep_ids"][p1["pool_indep"]]  # (B, 4)
    assert (ep_ind != b["ep_ids"][:, None]).all(), "Arm A pool must exclude query trajectory!"
    for i in range(B):
        assert len(set(ep_ind[i].tolist())) == 4, f"Arm A row {i} must have 4 distinct trajectories!"

    # Distribution matching sanity: Arm A distractors match Arm B siblings' quartiles & rel_time closely
    da = p1["dist_audit"]
    assert da["abs_diff_rel_time"] < 0.15, f"Rel time mismatch too large: {da}"

    # Zero future leakage: clip_fut is not even an argument to build_dual_arm_pools!
    print(f"[PASS] test_2_dual_arm_pool_invariants_and_zero_future_leak (dist_audit={da})")


def test_3_reader_permutation_invariance_and_sdpa_parity() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(101)
    reader = D11ConditionalReuseReader(in_dim=DINO_DIM, reader_dim=D11_READER_DIM, num_heads=D11_READER_HEADS).to(dev).eval()
    B = 8
    q2f = torch.randn((B, 2, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), device=dev)
    z_demo = torch.randn((B, 4, NUM_SPATIAL_TOKENS, DINO_DIM), device=dev)
    rt_demo = torch.rand((B, 4), device=dev)

    # Exact permutation invariance under arbitrary candidate order shuffles!
    perm = torch.tensor([2, 0, 3, 1], device=dev)
    with torch.no_grad():
        r_orig, w_orig = reader(q2f, z_demo, rt_demo, need_weights=True)
        r_perm, w_perm = reader(q2f, z_demo[:, perm], rt_demo[:, perm], need_weights=True)
        max_perm_diff = float((r_orig - r_perm).abs().max().item())
        assert max_perm_diff < 1e-5, f"Reader broke candidate permutation invariance: {max_perm_diff}"

        # SDPA (cuDNN FlashAttention on CUDA) vs exact manual fp32 attention parity
        r_sdpa, _ = reader(q2f, z_demo, rt_demo, need_weights=False)
        sdpa_diff = float((r_orig - r_sdpa).abs().max().item())
        assert sdpa_diff < 5e-2, f"SDPA vs manual fp32 mismatch: {sdpa_diff}"

    # Confirm bias-free QKV
    for lin in (reader.w_q, reader.w_k, reader.w_v, reader.out_proj):
        assert lin.bias is None, "QKV/out projections must be bias-free!"
    print(
        f"[PASS] test_3_reader_permutation_invariance_and_sdpa_parity "
        f"(perm_diff={max_perm_diff:.2e}, sdpa_bf16_diff={sdpa_diff:.2e})"
    )


def test_4_dual_arm_gradient_flow_and_isolation() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    b = _make_synthetic_64x4_batch(E=8, device=dev, seed=55)

    for mode in ("independent", "trajectory_group"):
        seed_everything(42)
        m = D11BehaviorModel(pool_mode=mode, init_seed=42).to(dev)
        # Freeze anchor E0 properly
        m.freeze_anchor_from_encoder(m.local_encoder.state_dict())

        # Check Arm A vs Arm B exact parameter count equality
        enc_n = sum(p.numel() for p in m.local_encoder.parameters())
        assert enc_n == 42573312, f"Encoder param count drifted: {enc_n}"

        out = m(
            clip_curr=b["clip_curr"],
            query_2f=b["query_2f"],
            clip_fut=b["clip_fut"],
            clip_neg=b["clip_neg"],
            ep_ids=b["ep_ids"],
            rel_time=b["rel_time"],
            quartile_id=b["quartile_id"],
            w_lam=0.5,
            w_reuse=1.0,
            reuse_active=True,
            w_anchor=0.25,
            w_reg=0.05,
            perm_seed=1234,
            compute_full_audit=True,
        )
        # Verify Reuse loss sends non-zero gradients to BOTH z_ctx and z_op of local_encoder AND to Reader!
        g_b = torch.autograd.grad(out["weighted_reu"], out["b_curr"], retain_graph=True)[0]
        assert float(g_b[:, :, :384].abs().sum().item()) > 0.0, f"{mode}: zero Reuse grad on z_ctx!"
        assert float(g_b[:, :, 384:].abs().sum().item()) > 0.0, f"{mode}: zero Reuse grad on z_op!"

        out["total_loss"].backward()
        enc_grad = sum(float(p.grad.abs().sum().item()) for p in m.local_encoder.parameters() if p.grad is not None)
        rd_grad = sum(float(p.grad.abs().sum().item()) for p in m.reuse_module.reader.parameters() if p.grad is not None)
        qo_grad = sum(float(p.grad.abs().sum().item()) for p in m.reuse_module.q_only_probe.parameters() if p.grad is not None)
        anc_grad = sum(float(p.grad.abs().sum().item()) for p in m.anchor_encoder.parameters() if p.grad is not None)
        assert enc_grad > 0.0 and rd_grad > 0.0
        assert qo_grad == 0.0, "total_loss must NOT backprop into detached q_only_probe!"
        assert anc_grad == 0.0, "anchor_encoder must remain strictly frozen!"

        # Check detached q_only_probe backward does NOT touch Encoder/Reader!
        m.zero_grad(set_to_none=True)
        out["reu_stats"]["qonly_loss_tensor"].backward()
        enc_grad_q = sum(float(p.grad.abs().sum().item()) for p in m.local_encoder.parameters() if p.grad is not None)
        rd_grad_q = sum(float(p.grad.abs().sum().item()) for p in m.reuse_module.reader.parameters() if p.grad is not None)
        qo_grad_q = sum(float(p.grad.abs().sum().item()) for p in m.reuse_module.q_only_probe.parameters() if p.grad is not None)
        assert enc_grad_q == 0.0 and rd_grad_q == 0.0 and qo_grad_q > 0.0

        # Check audit fields populated
        aud = out["reu_stats"]["audit"]
        assert "attn" in aud and len(aud["attn"]["pos_mass_per_head"]) == D11_READER_HEADS
    print("[PASS] test_4_dual_arm_gradient_flow_and_isolation")


def test_5_export_and_d2_policy_compatibility() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(42)
    m = D11BehaviorModel(pool_mode="trajectory_group", init_seed=42).to(dev)
    m.freeze_anchor_from_encoder(m.local_encoder.state_dict())

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "encoder_ema.pt"
        _save_d11_encoder_ema(m, {"variant": "d11_group"}, 4000, {}, p)
        enc, pl = load_frozen_d3_encoder(p, device=dev)
        assert not enc.active_cell_reuse and not enc.struct_code
        assert sum(x.numel() for x in enc.local_encoder.parameters()) == 42573312
        assert "reader" not in str(pl.keys()) and "reuse_module" not in str(pl.keys())
        s4 = torch.randn((14, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
        chunks = enc.encode_s4_episode_to_chunks(s4)
        assert chunks.shape == (4, NUM_SPATIAL_TOKENS, DINO_DIM), f"Unexpected export shape: {chunks.shape}"
    print("[PASS] test_5_export_and_d2_policy_compatibility")


def test_6_d101_report_consistency() -> None:
    d101 = REPO_ROOT / "exp_d/d10_1"
    res = assert_d101_report_markdown_consistent(
        report_path=d101 / "REPORT.md",
        audit_json_path=d101 / "outputs/phase0a/phase0a_closed_loop_audit.json",
        combo_csv_path=d101 / "outputs/tables/table_0a_combo_tasks.csv",
    )
    assert res["status"] == "PASS"
    print("[PASS] test_6_d101_report_consistency")


def main() -> None:
    test_1_quartile_sampling_invariants()
    test_2_dual_arm_pool_invariants_and_zero_future_leak()
    test_3_reader_permutation_invariance_and_sdpa_parity()
    test_4_dual_arm_gradient_flow_and_isolation()
    test_5_export_and_d2_policy_compatibility()
    test_6_d101_report_consistency()
    print("\nALL 6 D11 CORE UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
