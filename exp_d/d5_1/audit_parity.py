#!/usr/bin/env python3
"""D5.1 Step 1 Audit: Reshape, Order, Pos-Emb, Conv Spatial Alignment, Param Count, Q4 Parity & D3/D5 Stats."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.actions import ActionNormalizer
from e5.train import atomic_write_json

from exp_d.d2.policy import load_d2_policy_from_ckpt
from exp_d.d5.data_bank import D5AsymmetricS5Bank
from exp_d.d5.policy import _interp_2d_pos_grid, load_d5_policy_from_ckpt

from exp_d.d5_1 import (
    D3_CELL_REUSE_CHUNK_CACHE,
    D3_CELL_REUSE_COMBO_CKPT,
    D5_CELL_REUSE_COMBO_CKPT,
    D51_DIAG_DIR,
    ensure_dirs,
)
from exp_d.d5_1.policy import (
    D51DualScalePolicy,
    convert_d3_state_dict_to_d51_q4,
    pool_16x16_to_4x4,
    split_16x16_to_cells,
)


@torch.inference_mode()
def run_audit(device: torch.device) -> Dict[str, Any]:
    ensure_dirs()
    results: Dict[str, Any] = {}

    # 1. Token reshape & cell partitioning check
    torch.manual_seed(0)
    obs16 = torch.randn(4, 2, 2, 256, 768, device=device)
    obs4_pool = pool_16x16_to_4x4(obs16)
    cells = split_16x16_to_cells(obs16)  # (4, 64, 16, 768)
    obs4_from_cells = cells.mean(dim=2).reshape(4, 2, 2, 16, 768)
    reshape_max_diff = float((obs4_pool - obs4_from_cells).abs().max().item())

    # Verify exact spatial coordinate correspondence for every (f, c, Y, X, dy, dx)
    coord_grid = torch.arange(256, device=device, dtype=torch.float32).view(1, 1, 1, 256, 1)
    coord_obs = coord_grid.expand(1, 2, 2, 256, 1)
    coord_cells = split_16x16_to_cells(coord_obs)  # (1, 64, 16, 1)
    coord_ok = True
    for view in range(4):
        for Y in range(4):
            for X in range(4):
                cell_idx = view * 16 + Y * 4 + X
                vals = coord_cells[0, cell_idx, :, 0].long().tolist()
                expected = [(Y * 4 + dy) * 16 + (X * 4 + dx) for dy in range(4) for dx in range(4)]
                if vals != expected:
                    coord_ok = False
                    break

    results["token_reshape_and_order"] = {
        "pool_vs_cell_mean_max_abs_diff": reshape_max_diff,
        "subcell_2d_index_exact_match": coord_ok,
        "view_order": ["(t-1, agentview)", "(t-1, eye_in_hand)", "(t, agentview)", "(t, eye_in_hand)"],
    }
    assert reshape_max_diff < 1e-6 and coord_ok

    # 2. Conv2d(k=4, s=4) spatial alignment check against D3 Linear on avg-pooled 4x4
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    lin = nn.Linear(768, 12, device=device)
    conv = nn.Conv2d(768, 12, kernel_size=4, stride=4, bias=True, device=device)
    with torch.no_grad():
        conv.weight.copy_(lin.weight[:, :, None, None].expand(12, 768, 4, 4) / 16.0)
        conv.bias.copy_(lin.bias)
    # Feed view 0 of obs16 vs obs4_pool
    x16_v0 = obs16[:, 0, 0].view(4, 16, 16, 768).permute(0, 3, 1, 2).contiguous()
    y_conv = conv(x16_v0).permute(0, 2, 3, 1).reshape(4, -1)
    y_lin = lin(obs4_pool[:, 0, 0]).reshape(4, -1)
    conv_align_diff = float((y_conv - y_lin).abs().max().item())
    results["conv_spatial_alignment"] = {
        "uniform_kernel_conv4x4_vs_linear_avgpool_max_abs_diff": conv_align_diff,
        "aligned": conv_align_diff < 1e-5,
    }
    assert conv_align_diff < 1e-5, f"conv_align_diff={conv_align_diff}"

    # 3. Positional embedding interpolation check
    pos_4 = torch.randn(4, 4, 4, 384, device=device)
    pos_4_interp = _interp_2d_pos_grid(pos_4, target_grid=4)
    bicubic_id_diff = float((pos_4.reshape(4, 16, 384) - pos_4_interp).abs().max().item())
    results["pos_emb_check"] = {
        "bicubic_4x4_to_4x4_identity_max_abs_diff": bicubic_id_diff,
        "d51_q4_skips_interp": True,
    }

    # 4. Parameter count audit across D3, D5, Arm A, Arm B, Arm C
    dummy_norm = ActionNormalizer(scale=torch.ones(10), offset=torch.zeros(10))
    param_table: Dict[str, Any] = {}
    for mode in ("q4_parity", "arm_a", "arm_b", "arm_c", "d5_full16"):
        m = D51DualScalePolicy(action_normalizer=dummy_norm, arch_mode=mode)
        param_table[mode] = m.parameter_summary()
    results["parameter_audit"] = param_table

    # 5. Exact Q4 Parity verification: D3 (D2CompactPolicy) vs D51DualScalePolicy(arch_mode="q4_parity")
    d3_policy, d3_pl = load_d2_policy_from_ckpt(D3_CELL_REUSE_COMBO_CKPT, device=device)
    an = d3_pl["action_normalizer"]
    d51_q4 = D51DualScalePolicy(
        action_normalizer=ActionNormalizer(scale=an["scale"], offset=an["offset"]),
        arch_mode="q4_parity",
    ).to(device).eval()
    d51_q4.load_state_dict(convert_d3_state_dict_to_d51_q4(d3_pl["policy_state_dict"]), strict=True)

    bank = D5AsymmetricS5Bank(
        benchmark="combination",
        demo_mode="chunk_32",
        chunk_cache_path=D3_CELL_REUSE_CHUNK_CACHE,
        device=device,
    )
    val_batch = next(bank.iter_val_batches("cross_a", batch_size=16, max_samples=16))
    obs16_b = val_batch["obs_16x16"]
    obs4_b = pool_16x16_to_4x4(obs16_b)
    demo_b = val_batch["precomputed_demo_768"]
    pad_b = val_batch["demo_pad_mask"]
    act_b = val_batch["actions_10d"]

    g = torch.Generator(device="cpu").manual_seed(2026)
    init_noise = torch.randn((16, 16, 10), generator=g).to(device)
    diff_noise = torch.randn((16, 16, 10), generator=g).to(device)
    diff_pertub = torch.randn((16, 16, 10), generator=g).to(device)
    diff_t = torch.randint(0, 50, (16,), generator=g, dtype=torch.long).to(device)

    # FP32 exact parity
    h3_raw, h3_r = d3_policy.encode_query(obs4_b)
    h5_raw, h5_r = d51_q4.encode_query(obs_16x16=obs16_b)
    z3, w3, s3 = d3_policy.read_demo(
        h3_r, chunk_pad_mask=pad_b, precomputed_demo_768=demo_b, need_weights=True
    )
    z5, w5, s5 = d51_q4.read_demo(
        h5_r, demo_pad_mask=pad_b, precomputed_demo_768=demo_b, need_weights=True
    )
    gc3 = d3_policy.visual_skip_cond(z3, h3_raw)
    gc5 = d51_q4.build_global_cond(z5, h5_raw, obs_16x16=obs16_b)
    l3 = d3_policy.diffusion_loss(
        z3, h3_raw, act_b, noise=diff_noise, pertub=diff_pertub, timesteps=diff_t
    )
    l5 = d51_q4.diffusion_loss(
        z5, h5_raw, act_b, obs_16x16=obs16_b, noise=diff_noise, pertub=diff_pertub, timesteps=diff_t
    )
    p3 = d3_policy.predict_action(
        obs4_b, chunk_pad_mask=pad_b, precomputed_demo_768=demo_b, init_noise=init_noise
    )["action_10d"]
    p5 = d51_q4.predict_action(
        obs16_b, demo_pad_mask=pad_b, precomputed_demo_768=demo_b, init_noise=init_noise
    )["action_10d"]

    # BF16 parity (same autocast as training/eval)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        p3_bf16 = d3_policy.predict_action(
            obs4_b, chunk_pad_mask=pad_b, precomputed_demo_768=demo_b, init_noise=init_noise
        )["action_10d"]
        p5_bf16 = d51_q4.predict_action(
            obs16_b, demo_pad_mask=pad_b, precomputed_demo_768=demo_b, init_noise=init_noise
        )["action_10d"]

    q4_parity = {
        "fp32_h_q_raw_max_abs": float((h3_raw - h5_raw).abs().max().item()),
        "fp32_h_q_reader_max_abs": float((h3_r - h5_r).abs().max().item()),
        "fp32_z_ref_max_abs": float((z3 - z5).abs().max().item()),
        "fp32_weights_max_abs": float((w3 - w5).abs().max().item()),
        "fp32_global_cond_max_abs": float((gc3 - gc5).abs().max().item()),
        "fp32_diff_loss_max_abs": float((l3 - l5).abs().max().item()),
        "fp32_action_10d_max_abs": float((p3 - p5).abs().max().item()),
        "bf16_action_10d_max_abs": float((p3_bf16 - p5_bf16).abs().max().item()),
        "bf16_action_10d_mean_abs": float((p3_bf16 - p5_bf16).abs().mean().item()),
    }
    q4_parity["passed"] = (
        q4_parity["fp32_global_cond_max_abs"] < 1e-5
        and q4_parity["fp32_diff_loss_max_abs"] < 1e-5
        and q4_parity["fp32_action_10d_max_abs"] < 1e-4
    )
    results["q4_parity_vs_d3"] = q4_parity
    assert q4_parity["passed"], f"Q4 parity failed: {q4_parity}"

    # 6. Baseline representation & h_part/z_part std ratio audit on D3-CellReuse vs D5-CellReuse (1,024 val)
    torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
    d5_policy, _ = load_d5_policy_from_ckpt(D5_CELL_REUSE_COMBO_CKPT, device=device)

    def _measure_h_z_and_attn(model: Any, is_d5: bool) -> Dict[str, Any]:
        z_stds, h_stds, ratios = [], [], []
        z_norms, h_norms = [], []
        ent_layers = [[] for _ in range(4)]
        sinks = []
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for idx_b, bc in enumerate(bank.iter_val_batches("cross_a", batch_size=32, max_samples=1024)):
                o16 = bc["obs_16x16"]
                dem = bc["precomputed_demo_768"]
                msk = bc["demo_pad_mask"]
                if is_d5:
                    hq_raw, hq_r = model.encode_query(o16)
                    need_d = idx_b < 4
                    if need_d:
                        zr, _, sm, diags = model.read_demo(
                            hq_r, demo_pad_mask=msk, precomputed_demo_768=dem, need_weights=True, return_diagnostics=True
                        )
                        for li, dg in enumerate(diags):
                            ent_layers[li].append(dg["attn_entropy"])
                        sinks.append(float(sm.mean().item()))
                    else:
                        zr, _, _ = model.read_demo(hq_r, demo_pad_mask=msk, precomputed_demo_768=dem, need_weights=False)
                    gc = model.visual_skip_cond(zr.to(dtype=hq_raw.dtype), hq_raw)
                else:
                    o4 = pool_16x16_to_4x4(o16)
                    hq_raw, hq_r = model.encode_query(o4)
                    need_d = idx_b < 4
                    if need_d:
                        zr, _, sm, diags = model.read_demo(
                            hq_r, chunk_pad_mask=msk, precomputed_demo_768=dem, need_weights=True, return_diagnostics=True
                        )
                        for li, dg in enumerate(diags):
                            ent_layers[li].append(dg["attn_entropy"])
                        sinks.append(float(sm.mean().item()))
                    else:
                        zr, _, _ = model.read_demo(hq_r, chunk_pad_mask=msk, precomputed_demo_768=dem, need_weights=False)
                    gc = model.visual_skip_cond(zr.to(dtype=hq_raw.dtype), hq_raw)
                zp = gc[:, :768].float()
                hp = gc[:, 768:].float()
                zs = float(zp.std().item())
                hs = float(hp.std().item())
                z_stds.append(zs)
                h_stds.append(hs)
                ratios.append(hs / max(zs, 1e-8))
                z_norms.append(float(zp.norm(dim=-1).mean().item()))
                h_norms.append(float(hp.norm(dim=-1).mean().item()))
        return {
            "z_part_std_mean": round(float(np.mean(z_stds)), 5),
            "h_part_std_mean": round(float(np.mean(h_stds)), 5),
            "h_to_z_std_ratio": round(float(np.mean(ratios)), 5),
            "z_part_l2_norm_mean": round(float(np.mean(z_norms)), 4),
            "h_part_l2_norm_mean": round(float(np.mean(h_norms)), 4),
            "h_to_z_norm_ratio": round(float(np.mean(h_norms) / np.mean(z_norms)), 5),
            "attn_entropy_per_layer": [round(float(np.mean(e)), 4) for e in ent_layers],
            "attn_entropy_mean": round(float(np.mean([np.mean(e) for e in ent_layers])), 4),
            "last_layer_sink_mass": round(float(np.mean(sinks)), 5),
        }

    results["baseline_val_stats"] = {
        "d3_cell_reuse": _measure_h_z_and_attn(d3_policy, is_d5=False),
        "d5_cell_reuse": _measure_h_z_and_attn(d5_policy, is_d5=True),
    }

    out_path = D51_DIAG_DIR / "audit_parity.json"
    atomic_write_json(results, out_path)
    print(json.dumps(results, indent=2))
    print(f"\nSaved audit report -> {out_path}")
    return results


if __name__ == "__main__":
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_audit(dev)
