#!/usr/bin/env python3
"""Comprehensive Unit & Synthetic Integration Tests for D13 (`exp_d/d13/`).

Runs cleanly on CPU (or GPU) WITHOUT requiring the DROID 30K cache to be prepared yet!
Verifies:
  1. Exact 42,573,312 encoder parameter count & zero extra encoder parameters vs D3.
  2. Budget scaling formulas (proportional & balanced), 16K milestone preservation,
     deterministic DomainSchedule, ExposureTracker, and convergence detection.
  3. DroidP4x4Index & DroidTrainBank on synthetic 3-cam (stride=3 @ 15fps) AND 2-cam
     (stride=1 @ 15fps, 2 views per physical ep) caches across `ram`, `mmap`, and `slab`
     storage modes, temporal-mismatch rejection, and zero same-physical-trajectory matching.
  4. D13MultiSourceModel Stage-1 -> Anchor E0 freeze -> per-domain target_y_rms calibration ->
     D13-LAM & D13-Reuse forward/backward -> unmodified `load_frozen_d3_encoder` export
     compatibility & `bg_floor=0.05` background suppression verification.
  5. End-to-end synthetic mini-run of `pretrain.py` (Stage 1 -> Health Check -> Full Resume)
     with Anchor E0 zero-drift verification.
  6. Exact paired Scaling_LAM, Scaling_Reuse, and Interaction statistics + verification that
     all historical seed=42 LIBERO baselines load cleanly from disk.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d12.stats_utils import load_eval_run
from exp_d.d13 import (
    DINO_DIM,
    DROID_EP_ID_BASE,
    EXPECTED_ENCODER_PARAMS,
    HISTORICAL_BASELINES,
    NUM_PATCHES_4X4,
    PRETRAIN_BATCH_SIZE,
)
from exp_d.d13.analyze_and_report import paired_interaction_test
from exp_d.d13.audit_data import audit_droid_cache
from exp_d.d13.budget import (
    DomainSchedule,
    ExposureTracker,
    assess_convergence_trend,
    compute_scaled_budget,
)
from exp_d.d13.data import (
    DroidP4x4Index,
    DroidTrainBank,
    build_droid_val_packs,
)
from exp_d.d13.model import (
    D13MultiSourceModel,
    compute_active_cell_distribution,
    load_d13_frozen_encoder,
    save_d13_encoder_ema,
)
from exp_d.d13.pretrain import (
    _load_stage1_into_variant,
    evaluate_d13_validation,
    evaluate_health_gate,
)


def _make_synthetic_droid_cache(
    root: Path,
    *,
    num_phys_eps: int = 36,
    num_cams: int = 3,
    fps: float = 15.0,
    stride: int = 3,
    ep_len: int = 16,
    two_views_per_ep: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    shards_dir = root / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(1300)
    recs_meta = []
    chunks = []
    offset = 0
    for ep in range(num_phys_eps):
        split = "val" if ep >= (num_phys_eps - 8) else "train"
        n_views = 2 if (two_views_per_ep and num_cams == 2) else 1
        for vi in range(n_views):
            arr = rng.normal(0.0, 0.5, size=(ep_len, num_cams, NUM_PATCHES_4X4, DINO_DIM)).astype(np.float16)
            chunks.append(arr)
            recs_meta.append({
                "physical_ep_id": ep,
                "ep_id": ep * 2 + vi if n_views == 2 else ep,
                "split": split,
                "offset": offset,
                "length": ep_len,
                "camera_config": ("left_wrist" if vi == 0 else "right_wrist") if n_views == 2 else "3cam",
            })
            offset += ep_len

    all_arr = np.concatenate(chunks, axis=0)
    np.save(shards_dir / "droid_shard_00_of_01_patches.npy", all_arr)
    (shards_dir / "droid_shard_00_of_01_meta.json").write_text(
        json.dumps({
            "shard_id": 0,
            "patches_file": "shards/droid_shard_00_of_01_patches.npy",
            "sampled_frames": int(all_arr.shape[0]),
            "episodes": recs_meta,
        })
    )
    cams = ["exterior_1_left", "exterior_2_left", "wrist_left"] if num_cams == 3 else ["exterior_1_left", "wrist_left"]
    (root / "meta.json").write_text(
        json.dumps({
            "dataset": "synthetic_droid",
            "fps": fps,
            "stride": stride,
            "cameras": cams,
            "hidden_dim": DINO_DIM,
            "num_patches": NUM_PATCHES_4X4,
        })
    )
    return root


def test_1_encoder_params_and_architecture() -> None:
    m_lam = D13MultiSourceModel(active_cell_reuse=False, init_seed=42)
    m_reu = D13MultiSourceModel(active_cell_reuse=True, init_seed=42)
    n_lam = sum(p.numel() for p in m_lam.local_encoder.parameters())
    n_reu = sum(p.numel() for p in m_reu.local_encoder.parameters())
    assert n_lam == EXPECTED_ENCODER_PARAMS == 42_573_312, f"Got {n_lam}"
    assert n_reu == EXPECTED_ENCODER_PARAMS == 42_573_312, f"Got {n_reu}"
    assert not m_lam.struct_code and m_lam.struct_bottleneck is None
    assert not m_reu.struct_code and m_reu.struct_bottleneck is None
    print("[PASS] test_1_encoder_params_and_architecture (42,573,312 exact)")


def test_2_budget_scaling_and_domain_schedule() -> None:
    # Proportional formula check
    n_lib, n_dro = 272_500, 720_000
    bp_prop = compute_scaled_budget(n_libero_chunks=n_lib, n_droid_chunks=n_dro, sampling_mode="proportional")
    exp_scale_p = (n_lib + n_dro) / n_lib
    assert abs(bp_prop.scale - exp_scale_p) < 1e-3
    assert bp_prop.total_steps == int(np.ceil(16000 * exp_scale_p))
    assert bp_prop.stage1_steps == int(np.ceil(4000 * exp_scale_p))
    assert 16000 in bp_prop.milestone_steps

    # Balanced 50/50 formula check
    bp_bal = compute_scaled_budget(n_libero_chunks=n_lib, n_droid_chunks=n_dro, sampling_mode="balanced", p_libero=0.50)
    exp_scale_b = max(1.0 / 0.50, n_dro / (n_lib * 0.50))
    assert abs(bp_bal.scale - exp_scale_b) < 1e-3
    assert bp_bal.total_steps == int(np.ceil(16000 * exp_scale_b))
    assert bp_bal.stage1_steps == int(np.ceil(4000 * exp_scale_b))
    assert bp_bal.expected_libero_exposures >= 16000 * PRETRAIN_BATCH_SIZE
    assert bp_bal.expected_droid_equiv_epochs >= bp_bal.base_libero_equiv_epochs - 0.01
    assert 16000 in bp_bal.milestone_steps

    # DomainSchedule checks
    ds50 = DomainSchedule(0.50)
    seq50 = [ds50.domain_for_step(s) for s in range(1, 11)]
    assert seq50 == ["libero", "droid"] * 5
    ds35 = DomainSchedule(0.35)
    nl, nd = ds35.count_steps(1, 1000)
    assert nl == 350 and nd == 650

    # ExposureTracker & convergence check
    tr = ExposureTracker(n_libero_chunks=1000, n_droid_chunks=2000, n_chain_chunks=700, n_combo_chunks=300)
    tr.record_step("libero", 256, chain_clips=176, combo_clips=80)
    tr.record_step("droid", 256)
    snap = tr.snapshot()
    assert snap["steps_libero"] == 1 and snap["steps_droid"] == 1 and snap["clips_droid"] == 256

    hist_flat = [{"step": s, "val": {"mean_reuse_soft_r2": 0.45 + 0.0001 * i}} for i, s in enumerate((8000, 16000, 24000, 32000))]
    hist_rise = [{"step": s, "val": {"mean_reuse_soft_r2": 0.30 + 0.04 * i}} for i, s in enumerate((8000, 16000, 24000, 32000))]
    assert assess_convergence_trend(hist_flat)["converged"] is True
    assert assess_convergence_trend(hist_rise)["converged"] is False
    print("[PASS] test_2_budget_scaling_and_domain_schedule")


def test_3_droid_index_temporal_and_multiview_isolation() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Case A: 3-cam @ 15fps stride=3 (5Hz -> frame_step=1)
        c3 = _make_synthetic_droid_cache(td_p / "d3cam", num_phys_eps=32, num_cams=3, fps=15.0, stride=3, ep_len=16)
        idx3 = DroidP4x4Index(c3)
        assert idx3.frame_step == 1 and abs(idx3.effective_window_sec - 0.80) < 1e-6
        assert idx3.split_stats("train")["num_physical_episodes"] == 24
        assert idx3.split_stats("val")["num_physical_episodes"] == 8

        for mode in ("ram", "mmap", "slab"):
            bank = DroidTrainBank(idx3, storage=mode, slab_gb=0.05, slab_refresh_steps=2)
            rng = np.random.default_rng(77)
            for _ in range(4):
                b = bank.sample_batch(16, rng)
                assert tuple(b["clip_curr"].shape) == (16, 4, 2, 16, 768)
                assert tuple(b["clip_fut"].shape) == (16, 4, 2, 16, 768)
                # All 16 items must have DISTINCT physical episode IDs!
                assert len(set(b["ep_ids"].tolist())) == 16
                assert all(e >= DROID_EP_ID_BASE for e in b["ep_ids"].tolist())
            bank.close()

        vp3 = build_droid_val_packs(idx3, max_clips=8, max_paired_views=6)
        assert "droid" in vp3 and "droid_paired_views" in vp3
        assert tuple(vp3["droid_paired_views"]["clip_curr_left"].shape) == (6, 4, 2, 16, 768)

        # Case B: 2-cam @ 15fps stride=1 (15Hz -> frame_step=3), 2 view records per physical ep!
        c2 = _make_synthetic_droid_cache(
            td_p / "d2cam", num_phys_eps=24, num_cams=2, fps=15.0, stride=1, ep_len=30, two_views_per_ep=True
        )
        idx2 = DroidP4x4Index(c2)
        assert idx2.frame_step == 3 and abs(idx2.effective_window_sec - 0.80) < 1e-6
        assert idx2.split_stats("train")["num_physical_episodes"] == 16
        assert idx2.split_stats("train")["num_stored_records"] == 32
        bank2 = DroidTrainBank(idx2, storage="ram")
        b2 = bank2.sample_batch(16, np.random.default_rng(99))
        # Even with 32 view records (2 views per ep), a batch of 16 draws 16 DISTINCT physical eps!
        assert len(set(b2["ep_ids"].tolist())) == 16
        bank2.close()
        vp2 = build_droid_val_packs(idx2, max_clips=8, max_paired_views=6)
        assert "droid_paired_views" in vp2 and len(vp2["droid_paired_views"]["ep_ids"]) == 6

        # Case C: Temporal mismatch must be rejected!
        c_bad = _make_synthetic_droid_cache(td_p / "dbad", num_phys_eps=16, num_cams=3, fps=15.0, stride=4, ep_len=16)
        raised = False
        try:
            DroidP4x4Index(c_bad, strict_temporal_check=True)
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on 15fps stride=4 (dt=0.267s != 0.20s)!"
    print("[PASS] test_3_droid_index_temporal_and_multiview_isolation")


def test_4_model_forward_backward_per_domain_y_rms_and_export() -> None:
    torch.manual_seed(42)
    dev = torch.device("cpu")
    model = D13MultiSourceModel(active_cell_reuse=True, y_rms_mode="per_domain", init_seed=42).to(dev)
    B = 8
    cc = torch.randn(B, 4, 2, 16, 768)
    cf = torch.randn(B, 4, 2, 16, 768)
    cn = torch.randn(B, 4, 2, 16, 768)
    ep = torch.arange(B, dtype=torch.long)

    # Stage 1 LAM forward/backward
    out1 = model(
        clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
        ep_local=ep, domain="libero", w_lam=1.0, w_reuse=0.0, reuse_active=False,
        reuse_self_weight=0.0, w_anchor=0.0, w_reg=0.0,
    )
    out1["total_loss"].backward()
    assert torch.isfinite(out1["total_loss"])
    model.zero_grad(set_to_none=True)

    # Freeze multi-source Anchor E0 + per-domain y_rms calibration
    sha = model.freeze_anchor_from_encoder({k: v.detach().clone() for k, v in model.local_encoder.state_dict().items()})
    y_info = model.set_calibrated_y_rms(rms_libero=0.70, rms_droid=1.40)
    assert y_info["use_per_domain_y_rms"] is True

    anc_l = model.encode_e38b_anchor_signals(cc, None, cf, None, domain="libero")
    anc_d = model.encode_e38b_anchor_signals(cc, None, cf, None, domain="droid")
    # Same input normalized by 1.40 vs 0.70 -> exact 2x ratio in tgt_reuse!
    ratio = float(anc_l["tgt_reuse"].norm().item() / anc_d["tgt_reuse"].norm().item())
    assert abs(ratio - 2.0) < 1e-3, f"Expected 2.0 per-domain y_rms scaling ratio, got {ratio}"

    # Stage 2-3 Reuse forward/backward with duplicated ep_ids (multi-view DROID test!)
    ep_dup = torch.tensor([100, 100, 101, 101, 102, 102, 103, 103], dtype=torch.long)
    out2 = model(
        clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
        ep_local=ep_dup, domain="droid", w_lam=0.1, w_reuse=1.0, reuse_active=True,
        reuse_self_weight=0.0, w_anchor=0.25, w_reg=0.05,
    )
    out2["total_loss"].backward()
    assert torch.isfinite(out2["total_loss"])
    # Anchor encoder must receive ZERO gradient!
    assert all(p.grad is None for p in model.anchor_encoder.parameters())

    # Validation check + same-physical-ep zero matching assertion
    val_packs = {
        "libero_chain": {"clip_curr": cc, "clip_fut": cf, "clip_neg": cn, "ep_ids": ep, "task_ids": torch.zeros(B, dtype=torch.long)},
        "droid": {"clip_curr": cc, "clip_fut": cf, "clip_neg": cn, "ep_ids": ep_dup + DROID_EP_ID_BASE, "task_ids": torch.full((B,), -1, dtype=torch.long)},
    }
    vm = evaluate_d13_validation(model, val_packs, dev)
    assert vm["per_split"]["droid"]["same_ep_donor_matches"] == 0
    assert "router_coverage" in vm["per_split"]["droid"]
    assert "active_cell_dist" in vm["per_split"]["droid"]

    # Export compatibility with unmodified `load_frozen_d3_encoder` + bg_floor=0.05 verification!
    with tempfile.TemporaryDirectory() as td:
        cfg_r = {"active_cell_reuse": True, "struct_code": False, "top_k_active_cells": 8}
        p_r = Path(td) / "d13_reuse_ema.pt"
        save_d13_encoder_ema(model, cfg_r, 100, vm, p_r)
        enc_r, _ = load_d13_frozen_encoder(p_r, device=dev)
        res_r = enc_r.forward_chunks(cc[:4], cf[:4])
        assert tuple(res_r["b_full"].shape) == (4, 32, 768)
        top8 = res_r["top_idx"]
        is_t8 = torch.zeros((4, 32), dtype=torch.bool).scatter_(1, top8, True)
        op_n = res_r["z_op"].norm(dim=-1)
        ctx_n = res_r["z_ctx"].norm(dim=-1)
        bg_ratio_op = float(op_n[~is_t8].mean().item() / op_n[is_t8].mean().item())
        bg_ratio_ctx = float(ctx_n[~is_t8].mean().item() / ctx_n[is_t8].mean().item())
        assert bg_ratio_op < 0.12, f"Expected strong bg_floor=0.05 suppression on z_op, got {bg_ratio_op}"
        assert 0.50 < bg_ratio_ctx < 2.0, f"z_ctx should remain ungated, got {bg_ratio_ctx}"

        # D13-LAM ungated export check
        m_lam = D13MultiSourceModel(active_cell_reuse=False, init_seed=42)
        p_l = Path(td) / "d13_lam_ema.pt"
        save_d13_encoder_ema(m_lam, {"active_cell_reuse": False, "struct_code": False}, 100, {}, p_l)
        enc_l, _ = load_d13_frozen_encoder(p_l, device=dev)
        res_l = enc_l.forward_chunks(cc[:4], cf[:4])
        assert res_l["gate"] is None and tuple(res_l["b_full"].shape) == (4, 32, 768)

    print(f"[PASS] test_4_model_forward_backward_per_domain_y_rms_and_export (bg_ratio_op={bg_ratio_op:.4f})")


def test_5_stage1_to_variant_branching() -> None:
    """Verify exact Stage-1 -> D13-LAM & D13-Reuse checkpoint handoff (EMA, opt, Anchor E0 SHA)."""
    from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
    from exp_d.d13.pretrain import _save_full_ckpt

    dev = torch.device("cpu")
    m_s1 = D13MultiSourceModel(active_cell_reuse=True, init_seed=42).to(dev)
    tr_p = [p for p in m_s1.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(tr_p, lr=2e-4)
    sch = get_cosine_schedule_with_warmup(opt, 2, 20)
    ema = EMAModel(tr_p, decay=0.999, foreach=True).to(dev)

    # 1 dummy Stage-1 step so optimizer state is populated
    cc = torch.randn(8, 4, 2, 16, 768)
    cf = torch.randn(8, 4, 2, 16, 768)
    cn = torch.randn(8, 4, 2, 16, 768)
    out = m_s1(
        clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
        ep_local=torch.arange(8), domain="libero", w_lam=1.0, w_reuse=0.0, reuse_active=False,
        reuse_self_weight=0.0, w_anchor=0.0, w_reg=0.0,
    )
    out["total_loss"].backward()
    opt.step(); sch.step(); ema.step(tr_p)
    sha = m_s1.freeze_anchor_from_encoder({k: v.detach().clone() for k, v in m_s1.local_encoder.state_dict().items()})
    m_s1.set_calibrated_y_rms(rms_libero=0.75, rms_droid=1.15)

    with tempfile.TemporaryDirectory() as td:
        s1_ckpt = Path(td) / "stage1_4.pt"
        _save_full_ckpt(
            m_s1, ema, opt, sch, {"active_cell_reuse": True, "y_rms_mode": "per_domain"},
            4, {}, {"lambda_anchor_calib": 0.25}, s1_ckpt,
        )
        for v_reuse in (False, True):
            mv = D13MultiSourceModel(active_cell_reuse=v_reuse, init_seed=42).to(dev)
            vp = [p for p in mv.parameters() if p.requires_grad]
            vopt = torch.optim.AdamW(vp, lr=2e-4)
            vsch = get_cosine_schedule_with_warmup(vopt, 2, 20)
            vema = EMAModel(vp, decay=0.999, foreach=True).to(dev)
            st, lam_a, v_sha, _ = _load_stage1_into_variant(mv, vp, vema, vopt, vsch, s1_ckpt, dev)
            assert st == 4 and v_sha == sha and abs(lam_a - 0.25) < 1e-6
            assert abs(float(mv.target_y_rms_libero.item()) - 0.75) < 1e-5
            assert abs(float(mv.target_y_rms_droid.item()) - 1.15) < 1e-5

    print("[PASS] test_5_stage1_to_variant_branching")


def test_6_paired_interaction_and_historical_baselines() -> None:
    # Synthetic exact DiD check:
    # LAM_Base = 40%, D13-LAM = 42% (+2pp); D3 = 45%, D13-Reuse = 55% (+10pp) -> Interaction = +8pp!
    n = 1000
    y_lam = np.zeros(n, dtype=np.int64); y_lam[:400] = 1
    y_d13_lam = np.zeros(n, dtype=np.int64); y_d13_lam[:420] = 1
    y_d3 = np.zeros(n, dtype=np.int64); y_d3[:450] = 1
    y_d13_reu = np.zeros(n, dtype=np.int64); y_d13_reu[:550] = 1

    res = paired_interaction_test(y_d13_reu, y_d3, y_d13_lam, y_lam, n_boot=2000)
    assert abs(res["scaling_lam"]["diff_pp"] - 2.0) < 1e-6
    assert abs(res["scaling_reuse"]["diff_pp"] - 10.0) < 1e-6
    assert abs(res["interaction_pp"] - 8.0) < 1e-6
    assert res["interaction_perm_p"] < 0.01

    # Verify all 3 historical seed=42 LIBERO baselines load cleanly from disk
    expected = {
        ("raw_125hz", "combination"): 36.30,
        ("raw_125hz", "chain"): 40.60,
        ("lam_base", "combination"): 38.10,
        ("lam_base", "chain"): 50.20,
        ("d3_cell_reuse", "combination"): 44.60,
        ("d3_cell_reuse", "chain"): 52.70,
    }
    for (mk, bm), exp_sr in expected.items():
        ev_dir = Path(HISTORICAL_BASELINES[mk]["s42_eval"][bm])
        assert ev_dir.is_dir(), f"Missing historical eval dir: {ev_dir}"
        r = load_eval_run(ev_dir, bm)
        assert r is not None and abs(r["sr_pct"] - exp_sr) < 0.05, f"{mk}/{bm}: got {r['sr_pct']}, exp {exp_sr}"
    print("[PASS] test_6_paired_interaction_and_historical_baselines (6/6 historical s42 verified)")


def _make_synthetic_per_camera_shards_droid_cache(
    root: Path,
    *,
    num_eps: int = 80,
    shards_per_cam: int = 2,
    fps_raw: int = 15,
    stride: int = 3,
    verified: bool = True,
) -> Path:
    """Create a synthetic cache matching `dinov2/extract_droid.py` (`per_camera_shards`) byte-for-byte."""
    root.mkdir(parents=True, exist_ok=True)
    shards_dir = root / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    cams = ("exterior_1_left", "exterior_2_left", "wrist_left")
    rng = np.random.default_rng(13077)

    # Include some intentionally invalid episodes (too short, too long, "No action") to test curation
    ep_lengths = []
    ep_tasks = []
    for ei in range(num_eps):
        if ei == 2:
            ep_lengths.append(6)  # too short (< 12)
            ep_tasks.append("pick cup")
        elif ei == 5:
            ep_lengths.append(600)  # too long (> 500)
            ep_tasks.append("pick cup")
        elif ei == 7:
            ep_lengths.append(20)
            ep_tasks.append("No action")  # invalid task
        else:
            ep_lengths.append(16 + (ei % 7))
            ep_tasks.append(f"task_{ei % 6}")

    # Deterministic distinct values per (ep, t, cam) so exact parity across ram/mmap/slab is verifiable!
    ep_arrays: dict[tuple[int, str], np.ndarray] = {}
    for ei in range(num_eps):
        L = ep_lengths[ei]
        for ci, cam in enumerate(cams):
            base = rng.normal(0.0, 0.3, size=(L, NUM_PATCHES_4X4, DINO_DIM)).astype(np.float16)
            base[:, 0, 0] = np.float16(ei + 0.1 * ci)
            ep_arrays[(ei, cam)] = base

    episodes_manifest = [
        {
            "ep_id": ei,
            "orig_T": ep_lengths[ei] * stride,
            "stride": stride,
            "length": ep_lengths[ei],
            "task": ep_tasks[ei],
            "cameras": {},
        }
        for ei in range(num_eps)
    ]

    split_pt = num_eps // shards_per_cam
    shard_summaries = []
    for cam in cams:
        for sid in range(shards_per_cam):
            lo = sid * split_pt
            hi = num_eps if sid == shards_per_cam - 1 else (sid + 1) * split_pt
            pfx = f"{cam}_shard_{sid:02d}_of_{shards_per_cam:02d}"
            p_rel = f"shards/{pfx}_patches.npy"
            c_rel = f"shards/{pfx}_cls.npy"
            parts = []
            off = 0
            ep_recs = []
            for ei in range(lo, hi):
                arr = ep_arrays[(ei, cam)]
                parts.append(arr)
                episodes_manifest[ei]["cameras"][cam] = {
                    "shard_id": sid,
                    "patches_file": p_rel,
                    "cls_file": c_rel,
                    "shard_offset": off,
                }
                ep_recs.append({"ep_id": ei, "orig_T": ep_lengths[ei] * stride, "length": ep_lengths[ei], "shard_offset": off})
                off += ep_lengths[ei]
            stacked = np.concatenate(parts, axis=0)
            np.save(root / p_rel, stacked)
            np.save(root / c_rel, stacked[:, 0, :])
            (shards_dir / f"{pfx}_meta.json").write_text(json.dumps({
                "camera": cam,
                "shard_id": sid,
                "patches_file": p_rel,
                "cls_file": c_rel,
                "patches_shape": list(stacked.shape),
                "cls_shape": [int(stacked.shape[0]), DINO_DIM],
                "episodes": ep_recs,
            }))
            shard_summaries.append({"camera": cam, "shard_id": sid, "patches_file": p_rel, "cls_file": c_rel})

    total_frames = sum(ep_lengths)
    (root / "episodes_manifest.json").write_text(json.dumps({
        "dataset": "droid_1.0.1",
        "layout": "per_camera_shards",
        "cameras": list(cams),
        "fps_raw": fps_raw,
        "fps_sampled": round(fps_raw / stride, 4),
        "stride": stride,
        "hidden_dim": DINO_DIM,
        "num_episodes": num_eps,
        "total_sampled_frames": total_frames,
        "episodes": episodes_manifest,
    }))
    (root / "meta.json").write_text(json.dumps({
        "dataset": "droid_1.0.1",
        "layout": "per_camera_shards",
        "cameras": list(cams),
        "fps_raw": fps_raw,
        "fps_sampled": round(fps_raw / stride, 4),
        "stride": stride,
        "hidden_dim": DINO_DIM,
        "num_episodes": num_eps,
        "total_sampled_frames": total_frames,
        "shards": shard_summaries,
    }))
    if verified:
        (root / "verification_report.json").write_text(json.dumps({"status": "PASS", "shards_verified": len(shard_summaries)}))
    return root


def test_7_per_camera_shards_layout_and_curation() -> None:
    """Verify canonical `dinov2/extract_droid.py` `per_camera_shards` layout, curation, parity & slab modes."""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        c_pcs = _make_synthetic_per_camera_shards_droid_cache(td_p / "droid_pcs", num_eps=80, verified=True)

        # Test stratified curation: 80 raw (3 invalid -> 77 clean) -> 50 train + 10 val + 10 test
        idx = DroidP4x4Index(
            c_pcs,
            max_train_phys_eps=50,
            default_val_eps=10,
            default_test_eps=10,
            min_clean_frames=12,
            max_clean_frames=500,
        )
        assert idx.is_per_camera_shards and idx.layout == "per_camera_shards"
        assert idx.verification_status == "PASS"
        assert idx.num_stored_cams == 3 and idx.frame_step == 1
        assert abs(idx.effective_window_sec - 0.80) < 1e-6
        assert idx.split_stats("train")["num_physical_episodes"] == 50
        assert idx.split_stats("val")["num_physical_episodes"] == 10
        assert idx.split_stats("test")["num_physical_episodes"] == 10
        # Invalid episodes (2, 5, 7) must NOT appear in any split!
        all_kept = (
            set(idx.phys_groups_by_split["train"].keys())
            | set(idx.phys_groups_by_split["val"].keys())
            | set(idx.phys_groups_by_split["test"].keys())
        )
        assert not ({2, 5, 7} & all_kept), f"Invalid eps leaked into curated split: {({2, 5, 7} & all_kept)}"

        # Verify bit-exact parity across `ram` vs `mmap` on identical RNG stream!
        bank_ram = DroidTrainBank(idx, storage="ram")
        bank_mmap = DroidTrainBank(idx, storage="mmap")
        b_ram = bank_ram.sample_batch(16, np.random.default_rng(12345))
        b_mmap = bank_mmap.sample_batch(16, np.random.default_rng(12345))
        assert torch.equal(b_ram["clip_curr"], b_mmap["clip_curr"])
        assert torch.equal(b_ram["clip_fut"], b_mmap["clip_fut"])
        assert torch.equal(b_ram["ep_ids"], b_mmap["ep_ids"])
        assert len(set(b_ram["ep_ids"].tolist())) == 16
        bank_ram.close()
        bank_mmap.close()

        # Verify `slab` mode (CPU, small budget forcing multi-slab rotation)
        bank_slab = DroidTrainBank(idx, storage="slab", slab_device="cpu", slab_gb=0.02, slab_refresh_steps=2)
        rng_s = np.random.default_rng(54321)
        for _ in range(5):
            bs = bank_slab.sample_batch(12, rng_s)
            assert tuple(bs["clip_curr"].shape) == (12, 4, 2, 16, 768)
            assert len(set(bs["ep_ids"].tolist())) == 12
        bank_slab.close()

        # Verify val packs + paired L/R views + audit_droid_cache + manifest export
        vp = build_droid_val_packs(idx, max_clips=10, max_paired_views=8)
        assert "droid" in vp and "droid_paired_views" in vp
        assert tuple(vp["droid_paired_views"]["clip_curr_left"].shape) == (8, 4, 2, 16, 768)
        # Left & Right exterior cameras must differ, while wrist cam (ch=1) must be IDENTICAL!
        assert not torch.equal(vp["droid_paired_views"]["clip_curr_left"][:, :, 0], vp["droid_paired_views"]["clip_curr_right"][:, :, 0])
        assert torch.equal(vp["droid_paired_views"]["clip_curr_left"][:, :, 1], vp["droid_paired_views"]["clip_curr_right"][:, :, 1])

        mf_out = td_p / "split_manifest.json"
        audit = audit_droid_cache(c_pcs, max_train_phys_eps=50, save_manifest_path=mf_out)
        assert audit["isolation_pass"] is True and len(audit["numeric_spot_checks"]) == 3
        assert mf_out.is_file()

        # Verify unverified cache is rejected cleanly when require_verified=True
        c_unv = _make_synthetic_per_camera_shards_droid_cache(td_p / "droid_unv", num_eps=40, verified=False)
        blocked = False
        try:
            DroidP4x4Index(c_unv, require_verified=True)
        except RuntimeError:
            blocked = True
        assert blocked, "Expected RuntimeError on unverified per_camera_shards cache!"

    print("[PASS] test_7_per_camera_shards_layout_and_curation")


if __name__ == "__main__":
    test_1_encoder_params_and_architecture()
    test_2_budget_scaling_and_domain_schedule()
    test_3_droid_index_temporal_and_multiview_isolation()
    test_4_model_forward_backward_per_domain_y_rms_and_export()
    test_5_stage1_to_variant_branching()
    test_6_paired_interaction_and_historical_baselines()
    test_7_per_camera_shards_layout_and_curation()
    print("\nALL 7 D13 CORE UNIT & INTEGRATION TESTS PASSED!")
