"""E27 Phase C.1 — Frozen E24-B1 Policy Readout Verification & Deep Diagnostics.

Evaluates the strictly FROZEN E24-B1 policy (`B1_local_beh_aug/seed42/best.pt`) with
zero weight updates across:
  1. `no_aug`                    : Intact Demo only (`b_aug = None`), plus E24-B0 ref
  2. `g2_cos_top1`               : G2 z_op Cosine Top-1 (E24-B1 baseline)
  3. `g2_cos_top8_mean`          : G2 z_op Cosine Top-8 naive average
  4. `g2_cos_top4_indep`         : G2 z_op Cosine Independent Top-4 tokens (no averaging)
  5. `e26_sym_top1`              : E26 Sym Top-1
  6. `e27_full_top1`             : E27 Full Reranked Top-1
  7. `e27_full_top8_wavg`        : E27 Full Reranked Top-8 score-weighted average
  8. `e27_full_top4_indep`       : E27 Full Reranked Independent Top-4 tokens (no averaging)
  9. `e27_full_top8_indep`       : E27 Full Reranked Independent Top-8 tokens (no averaging)
 10. `e27_full_top4_prior`       : E27 Full Independent Top-4 + Compatibility Attention Prior
 11. `e27_s5_only_top1`          : E27 S5-Only Ablation Top-1
 12. `e27_no_reuse_top1`         : E27 No-Reuse Ablation Top-1
 13. `e27_action_only_top1`      : E27 Pure-Action Ablation Top-1
 14. `oracle_top128_compat_top1` : Offline Oracle Compat inside Top-128
 15. `oracle_top128_action_top1` : Offline Oracle Action inside Top-128
 16. `oracle_top128_act_top4_indep`: Offline Oracle Action Independent Top-4 tokens
 17. `oracle_global_action_top1` : Offline Global 210k Oracle Action Top-1
 18. `hard_neg_top128_top1`      : Adversarial Hard Negative inside Top-128
 19. `random_v100_top1`          : Random V100 clip baseline

Measures:
  - Action Cross-MSE10 (both exact E24/E25/E26 `n=1024` AND high-power `n=4096` with paired
    bootstrap 95% CIs vs `g2_cos_top1` and vs `no_aug`)
  - Correct vs Wrong Experience Readout Utility (`wrong_demo_ratio`, `no_demo_ratio`,
    `aug_utility_vs_no_aug`, `correct_vs_hard_neg_gap`, `z_c` / `z_hat` alignment cosine)
  - Reader Auxiliary Attention Mass (`aug_attn_mass`) overall and per behavioral phase
  - Per-Behavioral-Phase (`open_hold`, `grasp_transition`, `closed_hold`, `release_transition`)
    Action Cross-MSE10 and Gripper Sign Accuracy.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.actions import action_10d_to_7d
from e5.train import atomic_write_json
from e21 import ACTION_DIM_10D, ACTION_HORIZON
from e21.policy import _sinusoidal_pos_encoding
from e24.phase_b_policy import E24PhaseBPolicy
from e24.phase_b_server import load_phase_b_policy_from_ckpt
from e24.train_phase_b import E24PhaseBTransferBank
from e24_c.audit_and_diagnostics import GRIP_PHASES, classify_gripper_phase
from e25 import E25_TABLES_DIR
from e25.phase_b_eval import _paired_bootstrap_diff

from . import E24_PHASE_B_DIR, E24_TABLES_DIR, E27_PHASE_C_DIR, E27_TABLES_DIR


def predict_latent_flexible_aug(
    policy: E24PhaseBPolicy,
    *,
    h_q: torch.Tensor,
    h_mem: torch.Tensor,
    b_mem: torch.Tensor,
    mem_pad_mask: Optional[torch.Tensor] = None,
    b_aug_multi: Optional[torch.Tensor] = None,   # (B, M, R, 4, 768) independent R clips per slot, or None
    aug_scores: Optional[torch.Tensor] = None,    # (B, M, R) compatibility scores for attention prior
    prior_beta: Any = 0.0,                        # float or scalar/tensor
    aug_logit_offset: Any = 0.0,                  # float or scalar tensor (e.g. -log(R) mass balance)
    rank_emb: Optional[torch.Tensor] = None,      # optional (1, 1, R, 1, 768) learned rank offset
    apply_adapter: bool = True,
) -> Dict[str, torch.Tensor]:
    """Exact generalization of `E24PhaseBPolicy.predict_latent_with_aug` supporting:
      - `b_aug_multi=None` (No-Aug)
      - `R=1` (exact bit-for-bit match to E24PhaseBPolicy when `prior_beta=0, rank_emb=None`)
      - `R>1` independent Top-R auxiliary tokens per Demo slot (avoiding mode averaging!)
      - Optional Compatibility Score Attention Prior added to auxiliary token logits.
    """
    b_mem_norm = policy.normalize_z(b_mem)
    reader = policy.reader
    B, M, K, D = b_mem_norm.shape

    x = reader.k_in_proj(reader.k_in_norm(h_mem.reshape(B, M, reader.in_dim)))
    pe = _sinusoidal_pos_encoding(M, reader.embed_dim, x.device).to(dtype=x.dtype)
    x = x + pe
    if mem_pad_mask is not None:
        mask_b = mem_pad_mask.to(device=x.device, dtype=torch.bool)
        k_vis = reader.demo_context(x, src_key_padding_mask=mask_b)
    else:
        k_vis = reader.demo_context(x)

    b_key_orig = reader.b_key_proj(reader.b_key_norm(b_mem_norm))
    k_orig = reader.k_tok_norm(k_vis.unsqueeze(2) + reader.tok_key_emb + b_key_orig).reshape(B, M * K, D)
    v_orig = b_mem_norm.reshape(B, M * K, D)

    base_mask: Optional[torch.Tensor] = None
    if mem_pad_mask is not None:
        base_mask = (
            mem_pad_mask.to(device=h_q.device, dtype=torch.bool)
            .unsqueeze(-1)
            .expand(B, M, K)
            .reshape(B, M * K)
        )

    if b_aug_multi is None:
        k_demo, v_demo = k_orig, v_orig
        tok_pad_mask = base_mask
        R = 0
        logit_bias: Optional[torch.Tensor] = None
    else:
        # b_aug_multi: (B, M, R, K, D)
        R = b_aug_multi.shape[2]
        b_aug_norm = policy.normalize_z(b_aug_multi)
        b_key_aug = reader.b_key_proj(reader.b_key_norm(b_aug_norm))
        k_aug_raw = (
            k_vis[:, :, None, None, :]
            + reader.tok_key_emb[:, :, None, :, :]
            + policy.aug_key_emb[:, :, None, :, :]
            + b_key_aug
        )
        if rank_emb is not None:
            k_aug_raw = k_aug_raw + rank_emb[:, :, :R, :, :]
        k_aug = reader.k_tok_norm(k_aug_raw).reshape(B, M * R * K, D)
        v_aug = b_aug_norm.reshape(B, M * R * K, D)
        k_demo = torch.cat([k_orig, k_aug], dim=1)
        v_demo = torch.cat([v_orig, v_aug], dim=1)

        if base_mask is not None:
            aug_mask = (
                mem_pad_mask.to(device=h_q.device, dtype=torch.bool)[:, :, None, None]
                .expand(B, M, R, K)
                .reshape(B, M * R * K)
            )
            tok_pad_mask = torch.cat([base_mask, aug_mask], dim=1)
        else:
            tok_pad_mask = None

        need_bias = (
            isinstance(prior_beta, torch.Tensor)
            or isinstance(aug_logit_offset, torch.Tensor)
            or abs(float(prior_beta)) > 1e-8
            or abs(float(aug_logit_offset)) > 1e-8
        )
        if need_bias:
            # Within-slot normalized compatibility prior across ranks r in {0..R-1}
            # (preserves cross-slot temporal alignment while guiding mode selection within each slot!)
            if (aug_scores is not None) and (isinstance(prior_beta, torch.Tensor) or abs(float(prior_beta)) > 1e-8):
                sc = aug_scores.float()  # (B, M, R)
                if R > 1:
                    mu = sc.mean(dim=-1, keepdim=True)
                    sd = sc.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-3)
                    sc_norm = ((sc - mu) / sd).clamp(-3.0, 3.0)
                else:
                    sc_norm = torch.zeros_like(sc)
                slot_prior = prior_beta * sc_norm + aug_logit_offset
            else:
                slot_prior = torch.full((B, M, R), 0.0, device=h_q.device, dtype=torch.float32) + aug_logit_offset
            aug_b = slot_prior[:, :, :, None].expand(B, M, R, K).reshape(B, M * R * K)
            orig_b = torch.zeros((B, M * K), device=h_q.device, dtype=aug_b.dtype)
            logit_bias = torch.cat([orig_b, aug_b], dim=1)  # (B, L_demo)
        else:
            logit_bias = None

    # Manual cross-attention loop so we can inject `logit_bias` cleanly into `_BehaviorCrossAttnLayer`
    u: Optional[torch.Tensor] = None
    last_attn: Optional[torch.Tensor] = None
    for layer in reader.layers:
        if layer.is_first_layer:
            q_in = layer.ca_h_norm(h_q) + reader.q_pos_emb
            ca_out, attn = _cross_attend_with_bias(layer, q_in, k_demo, v_demo, tok_pad_mask, logit_bias)
            u = ca_out + layer.ffn(layer.ffn_norm(ca_out))
            last_attn = attn
        else:
            assert u is not None
            sa_in = layer.sa_norm(u)
            sa_out, _ = layer.sa_attn(sa_in, sa_in, sa_in, need_weights=False)
            x_u = u + sa_out
            q_in = layer.ca_u_norm(x_u) + layer.q_cond_proj(layer.ca_h_norm(h_q) + reader.q_pos_emb)
            ca_out, attn = _cross_attend_with_bias(layer, q_in, k_demo, v_demo, tok_pad_mask, logit_bias)
            x_u = x_u + ca_out
            u = x_u + layer.ffn(layer.ffn_norm(x_u))
            last_attn = attn

    assert u is not None and last_attn is not None
    attn_mean = last_attn.mean(dim=(1, 2))  # (B, L_demo)
    if R > 0:
        orig_w = attn_mean[:, : M * K].reshape(B, M, K).sum(dim=-1)
        aug_w_all = attn_mean[:, M * K :].reshape(B, M, R, K).sum(dim=-1)  # (B, M, R)
        aug_attn_mass = aug_w_all.sum(dim=(1, 2))
        slot_weights = orig_w + aug_w_all.sum(dim=-1)
    else:
        slot_weights = attn_mean.reshape(B, M, K).sum(dim=-1)
        aug_attn_mass = torch.zeros(B, device=h_q.device, dtype=attn_mean.dtype)

    z_c_norm = u
    if apply_adapter and policy.spatial_adapter is not None:
        delta_z = policy.spatial_adapter(z_c_norm, h_q)
        z_hat_norm = z_c_norm + delta_z
    else:
        delta_z = torch.zeros_like(z_c_norm)
        z_hat_norm = z_c_norm

    return {
        "z_c_norm": z_c_norm,
        "delta_z": delta_z,
        "z_hat_norm": z_hat_norm,
        "weights": slot_weights,
        "aug_attn_mass": aug_attn_mass,
    }


def _cross_attend_with_bias(
    layer: Any,
    q_in: torch.Tensor,
    k_demo: torch.Tensor,
    v_demo: torch.Tensor,
    tok_pad_mask: Optional[torch.Tensor],
    logit_bias: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, Lq, D = q_in.shape
    Lk = k_demo.shape[1]
    H = layer.num_heads
    Dh = layer.head_dim

    q = layer.q_proj(q_in).view(B, Lq, H, Dh).transpose(1, 2)
    k = layer.k_proj(k_demo).view(B, Lk, H, Dh).transpose(1, 2)
    v = layer.v_proj(v_demo).view(B, Lk, H, Dh).transpose(1, 2)

    logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * layer.scale
    if logit_bias is not None:
        logits = logits + logit_bias[:, None, None, :]
    if tok_pad_mask is not None:
        mask_b = tok_pad_mask.to(device=logits.device, dtype=torch.bool)
        logits = logits.masked_fill(mask_b[:, None, None, :], float("-inf"))
    attn = torch.softmax(logits, dim=-1)
    attn_dropped = layer.attn_drop(attn)

    out = torch.matmul(attn_dropped.to(dtype=v.dtype), v)
    out = out.transpose(1, 2).contiguous().view(B, Lq, D)
    out = layer.proj_drop(layer.out_proj(out))
    return out, attn


def _load_lookup_and_scores(
    table_path: Path,
    bank: E24PhaseBTransferBank,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    tbl = torch.load(table_path, map_location="cpu", weights_only=False)
    total_rows = int(bank.mem_b.shape[0])
    K = int(tbl["local_top_k"])
    seg_lookup = np.zeros((total_rows, K), dtype=np.int64)
    sc_lookup = np.zeros((total_rows, K), dtype=np.float32)
    for ep, arr in tbl["ep_seg_map"].items():
        lo = int(bank.mem_offsets_np[ep])
        ln = int(bank.mem_lengths_np[ep])
        seg_lookup[lo : lo + ln] = arr.astype(np.int64)
        if "ep_score_map" in tbl and ep in tbl["ep_score_map"]:
            sc_lookup[lo : lo + ln] = tbl["ep_score_map"][ep].astype(np.float32)
    return torch.from_numpy(seg_lookup).to(device), torch.from_numpy(sc_lookup).to(device)


@torch.inference_mode()
def evaluate_readout_condition(
    *,
    policy: E24PhaseBPolicy,
    encoder: torch.nn.Module,
    bank: E24PhaseBTransferBank,
    seg_lookup: Optional[torch.Tensor],
    sc_lookup: Optional[torch.Tensor],
    aug_mode: str,  # "none" | "top1" | "top8_mean" | "top8_wavg" | "indep_k"
    top_r: int = 1,
    prior_beta: Any = 0.0,
    aug_logit_offset: Any = 0.0,
    rank_emb: Optional[torch.Tensor] = None,
    n_samples: int = 4096,
    batch_size: int = 256,
    val_seed: int = 12345,
    eval_wrong_and_nodemo: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Evaluate a readout mode with exact deterministic DDIM noise on `n_samples` Val queries."""
    policy.eval()
    device = bank.device
    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16)

    valid_idx = np.flatnonzero(bank.val_valid_cross_mask)
    n_val = min(int(n_samples), len(valid_idx))
    valid_idx = valid_idx[:n_val]
    q_eps = bank.val_episodes[valid_idx]
    q_frs = bank.val_frames[valid_idx]
    d_cross = bank.val_cross_a[valid_idx]
    d_wrong = bank.val_wrong_demos[valid_idx]

    gen = torch.Generator(device="cpu").manual_seed(val_seed)
    all_init_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)

    def _gather_multi_aug(demo_eps: np.ndarray, M_max: int, pad_mask: torch.Tensor) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if aug_mode == "none" or seg_lookup is None:
            return None, None
        d_ep_t = torch.from_numpy(demo_eps.astype(np.int64)).to(device)
        d_lens = bank.mem_lengths[d_ep_t]
        d_offs = bank.mem_offsets[d_ep_t]
        pos = torch.arange(M_max, device=device, dtype=torch.long)[None, :]
        safe_pos = torch.minimum(pos, (d_lens - 1)[:, None])
        mem_idx = d_offs[:, None] + safe_pos  # (B, M)

        if aug_mode == "top1":
            idx1 = seg_lookup[mem_idx, 0:1]  # (B, M, 1)
            b_aug = bank.mem_b[idx1].float()  # (B, M, 1, 4, 768)
            sc = sc_lookup[mem_idx, 0:1] if sc_lookup is not None else None
        elif aug_mode in ("top8_mean", "top8_wavg"):
            idx8 = seg_lookup[mem_idx, :8]  # (B, M, 8)
            b8 = bank.mem_b[idx8].float()   # (B, M, 8, 4, 768)
            if aug_mode == "top8_mean" or sc_lookup is None:
                b_avg = b8.mean(dim=2, keepdim=True)
            else:
                s8 = sc_lookup[mem_idx, :8].float()
                w8 = torch.softmax(s8 * 4.0, dim=-1)[:, :, :, None, None]
                b_avg = (b8 * w8).sum(dim=2, keepdim=True)
            b_aug = b_avg
            sc = sc_lookup[mem_idx, 0:1] if sc_lookup is not None else None
        elif aug_mode == "indep_k":
            idx_r = seg_lookup[mem_idx, :top_r]  # (B, M, R)
            b_aug = bank.mem_b[idx_r].float()    # (B, M, R, 4, 768)
            sc = sc_lookup[mem_idx, :top_r] if sc_lookup is not None else None
        else:
            raise ValueError(f"Unknown aug_mode={aug_mode}")

        b_aug = b_aug.masked_fill(pad_mask[:, :, None, None, None], 0.0)
        return b_aug, sc

    cross_preds: List[np.ndarray] = []
    wrong_preds: List[np.ndarray] = []
    nodemo_preds: List[np.ndarray] = []
    gts: List[np.ndarray] = []
    aug_masses: List[np.ndarray] = []
    zc_cos_list: List[np.ndarray] = []
    zhat_cos_list: List[np.ndarray] = []

    for s in range(0, n_val, batch_size):
        e = min(s + batch_size, n_val)
        z0 = all_init_noise[s:e].to(device, non_blocking=True)
        bc = bank._gather_batch(q_eps[s:e], q_frs[s:e], d_cross[s:e], include_query_clip=True)
        b_aug_c, sc_c = _gather_multi_aug(d_cross[s:e], bc["h_mem"].shape[1], bc["mem_pad_mask"])

        with amp_ctx:
            z_self = encoder(bc["clip_rgb_q"], clip_pad_mask=bc["clip_pad_mask_q"])
            z_self_n = policy.normalize_z(z_self.detach()).float()

            lat_c = predict_latent_flexible_aug(
                policy,
                h_q=bc["h_q"],
                h_mem=bc["h_mem"],
                b_mem=bc["b_mem"],
                mem_pad_mask=bc["mem_pad_mask"],
                b_aug_multi=b_aug_c,
                aug_scores=sc_c,
                prior_beta=prior_beta,
                aug_logit_offset=aug_logit_offset,
                rank_emb=rank_emb,
            )
            act_c = policy.sample_actions_from_latent(lat_c["z_hat_norm"], bc["h_q"], init_noise=z0)

            zc_cos = F.cosine_similarity(
                lat_c["z_c_norm"].float().reshape(e - s, -1), z_self_n.reshape(e - s, -1), dim=-1
            )
            zh_cos = F.cosine_similarity(
                lat_c["z_hat_norm"].float().reshape(e - s, -1), z_self_n.reshape(e - s, -1), dim=-1
            )

            if eval_wrong_and_nodemo:
                bw = bank._gather_batch(q_eps[s:e], q_frs[s:e], d_wrong[s:e], include_query_clip=False)
                b_aug_w, sc_w = _gather_multi_aug(d_wrong[s:e], bw["h_mem"].shape[1], bw["mem_pad_mask"])
                lat_w = predict_latent_flexible_aug(
                    policy,
                    h_q=bw["h_q"],
                    h_mem=bw["h_mem"],
                    b_mem=bw["b_mem"],
                    mem_pad_mask=bw["mem_pad_mask"],
                    b_aug_multi=b_aug_w,
                    aug_scores=sc_w,
                    prior_beta=prior_beta,
                    aug_logit_offset=aug_logit_offset,
                    rank_emb=rank_emb,
                )
                act_w = policy.sample_actions_from_latent(lat_w["z_hat_norm"], bw["h_q"], init_noise=z0)
                act_n = policy.sample_actions_from_latent(torch.zeros_like(bc["h_q"]), bc["h_q"], init_noise=z0)
                wrong_preds.append(act_w.float().cpu().numpy())
                nodemo_preds.append(act_n.float().cpu().numpy())

        cross_preds.append(act_c.float().cpu().numpy())
        gts.append(bc["actions_10d"].float().cpu().numpy())
        aug_masses.append(lat_c["aug_attn_mass"].float().cpu().numpy())
        zc_cos_list.append(zc_cos.float().cpu().numpy())
        zhat_cos_list.append(zh_cos.float().cpu().numpy())

    gt_arr = np.concatenate(gts, axis=0)              # (N, 16, 10)
    cp_arr = np.concatenate(cross_preds, axis=0)      # (N, 16, 10)
    aug_m_arr = np.concatenate(aug_masses, axis=0)    # (N,)
    zc_arr = np.concatenate(zc_cos_list, axis=0)      # (N,)
    zh_arr = np.concatenate(zhat_cos_list, axis=0)    # (N,)

    per_sample_mse10 = np.mean((cp_arr - gt_arr) ** 2, axis=(1, 2)).astype(np.float64)
    per_sample_grip = np.mean((cp_arr[..., -1] > 0.0) == (gt_arr[..., -1] > 0.0), axis=1).astype(np.float64)

    # Exact E24/E25/E26 1024-sample slice + full n_val slice
    mse10_1024 = float(per_sample_mse10[:1024].mean())
    mse10_all = float(per_sample_mse10.mean())
    grip_all = float(per_sample_grip.mean())

    # Behavioral phase stratification (open_hold, grasp_transition, closed_hold, release_transition)
    gt_a7 = action_10d_to_7d(torch.from_numpy(gt_arr)).numpy()
    phases = classify_gripper_phase(gt_a7[:, :, 6])
    phase_breakdown: Dict[str, Any] = {}
    for pid, pname in enumerate(GRIP_PHASES[:4]):
        m = phases == pid
        if m.any():
            phase_breakdown[pname] = {
                "count": int(m.sum()),
                "cross_mse10": round(float(per_sample_mse10[m].mean()), 6),
                "grip_acc_pct": round(100.0 * float(per_sample_grip[m].mean()), 2),
                "aug_attn_mass_pct": round(100.0 * float(aug_m_arr[m].mean()), 2),
            }

    out: Dict[str, Any] = {
        "n_samples": int(n_val),
        "cross_mse10_1024": round(mse10_1024, 6),
        "cross_mse10": round(mse10_all, 6),
        "cross_grip_acc_pct": round(100.0 * grip_all, 2),
        "aug_attn_mass_pct": round(100.0 * float(aug_m_arr.mean()), 2),
        "z_c_align_cos": round(float(zc_arr.mean()), 5),
        "z_hat_align_cos": round(float(zh_arr.mean()), 5),
        "phase_breakdown": phase_breakdown,
    }
    if eval_wrong_and_nodemo:
        wp_arr = np.concatenate(wrong_preds, axis=0)
        np_arr = np.concatenate(nodemo_preds, axis=0)
        w_mse = float(np.mean((wp_arr - gt_arr) ** 2))
        n_mse = float(np.mean((np_arr - gt_arr) ** 2))
        out["wrong_demo_mse10"] = round(w_mse, 6)
        out["no_demo_mse10"] = round(n_mse, 6)
        out["wrong_demo_ratio"] = round(w_mse / max(mse10_all, 1e-8), 4)
        out["no_demo_ratio"] = round(n_mse / max(mse10_all, 1e-8), 4)

    return out, {
        "per_sample_mse10": per_sample_mse10,
        "per_sample_grip": per_sample_grip,
        "per_sample_aug_mass": aug_m_arr,
        "per_sample_zc_cos": zc_arr,
        "per_sample_zhat_cos": zh_arr,
        "phases": phases,
    }


def run_phase_c_frozen_eval(
    device: torch.device = torch.device("cuda"),
    n_samples: int = 4096,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    E27_PHASE_C_DIR.mkdir(parents=True, exist_ok=True)

    b1_ckpt = E24_PHASE_B_DIR / "policies" / "B1_local_beh_aug" / "seed42" / "best.pt"
    assert b1_ckpt.is_file(), f"Missing E24-B1 checkpoint {b1_ckpt}"
    policy, encoder, _ = load_phase_b_policy_from_ckpt(b1_ckpt, device=device)
    policy.eval()

    bank = E24PhaseBTransferBank(
        encoder=encoder,
        donor_table_path=E24_TABLES_DIR / "s5_oracle_task_k8.pt",
        clip_table_path=E24_PHASE_B_DIR / "tables" / "b1_local_beh_aug_top8.pt",
        device=device,
        use_bf16=True,
    )

    # Load all retrieval tables
    tables: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {
        "g2_zop_cos": _load_lookup_and_scores(E27_TABLES_DIR / "g2_zop_cos_top8.pt", bank, device),
        "e26_sym": _load_lookup_and_scores(E27_TABLES_DIR / "e26_sym_top8.pt", bank, device),
        "e27_full": _load_lookup_and_scores(E27_TABLES_DIR / "e27_full_top8.pt", bank, device),
        "e27_s5_only": _load_lookup_and_scores(E27_TABLES_DIR / "e27_s5_only_top8.pt", bank, device),
        "e27_no_reuse": _load_lookup_and_scores(E27_TABLES_DIR / "e27_no_reuse_top8.pt", bank, device),
        "e27_action_only": _load_lookup_and_scores(E27_TABLES_DIR / "e27_action_only_top8.pt", bank, device),
        "e27_ap_direct": _load_lookup_and_scores(E27_TABLES_DIR / "e27_action_proxy_direct_top8.pt", bank, device),
        "oracle_top128_compat": _load_lookup_and_scores(E27_TABLES_DIR / "oracle_top128_compat_val_top8.pt", bank, device),
        "oracle_top128_action": _load_lookup_and_scores(E27_TABLES_DIR / "oracle_top128_action_val_top8.pt", bank, device),
        "oracle_global_action": _load_lookup_and_scores(E25_TABLES_DIR / "oracle_action_top8.pt", bank, device),
        "hard_neg_top128": _load_lookup_and_scores(E27_TABLES_DIR / "hard_neg_top128_val_top8.pt", bank, device),
        "random_v100": _load_lookup_and_scores(E25_TABLES_DIR / "random_v100_top8.pt", bank, device),
    }

    import math
    conditions = [
        ("no_aug", None, "none", 0, 0.0, 0.0, "No-Aug (Intact Demo Only, Frozen B1)"),
        ("g2_cos_top1", "g2_zop_cos", "top1", 1, 0.0, 0.0, "G2 Cosine Top-1 (Baseline)"),
        ("g2_cos_top8_mean", "g2_zop_cos", "top8_mean", 8, 0.0, 0.0, "G2 Cosine Top-8 Mean"),
        ("g2_cos_top4_indep_bal", "g2_zop_cos", "indep_k", 4, 0.0, -math.log(4.0), "G2 Cosine Indep Top-4 (Mass-Balanced)"),
        ("e26_sym_top1", "e26_sym", "top1", 1, 0.0, 0.0, "E26 Sym Top-1"),
        ("e27_full_top1", "e27_full", "top1", 1, 0.0, 0.0, "E27 Reranked Top-1"),
        ("e27_full_top8_wavg", "e27_full", "top8_wavg", 8, 0.0, 0.0, "E27 Reranked Top-8 Weighted Avg"),
        ("e27_full_top4_indep_raw", "e27_full", "indep_k", 4, 0.0, 0.0, "E27 Indep Top-4 (Raw Unbalanced)"),
        ("e27_full_top4_indep_bal", "e27_full", "indep_k", 4, 0.0, -math.log(4.0), "E27 Indep Top-4 (Mass-Balanced)"),
        ("e27_full_top4_prior", "e27_full", "indep_k", 4, 0.5, -math.log(4.0), "E27 Indep Top-4 + Within-Slot Prior"),
        ("e27_full_top8_indep_bal", "e27_full", "indep_k", 8, 0.0, -math.log(8.0), "E27 Indep Top-8 (Mass-Balanced)"),
        ("e27_s5_only_top1", "e27_s5_only", "top1", 1, 0.0, 0.0, "E27 S5-Only Top-1"),
        ("e27_no_reuse_top1", "e27_no_reuse", "top1", 1, 0.0, 0.0, "E27 No-Reuse Top-1"),
        ("e27_action_only_top1", "e27_action_only", "top1", 1, 0.0, 0.0, "E27 Pure-Action Top-1"),
        ("e27_ap_direct_top1", "e27_ap_direct", "top1", 1, 0.0, 0.0, "S5 Action Proxy Direct Top-1"),
        ("oracle_top128_compat_top1", "oracle_top128_compat", "top1", 1, 0.0, 0.0, "Oracle Top-128 Compat Top-1 (Diag)"),
        ("oracle_top128_action_top1", "oracle_top128_action", "top1", 1, 0.0, 0.0, "Oracle Top-128 Action Top-1 (Diag)"),
        ("oracle_top128_act_top4_bal", "oracle_top128_action", "indep_k", 4, 0.0, -math.log(4.0), "Oracle Top-128 Action Indep Top-4 Bal (Diag)"),
        ("oracle_global_action_top1", "oracle_global_action", "top1", 1, 0.0, 0.0, "Oracle Global 210k Action Top-1 (Diag)"),
        ("hard_neg_top128_top1", "hard_neg_top128", "top1", 1, 0.0, 0.0, "Hard Negative Top-128 Top-1 (Adversarial)"),
        ("random_v100_top1", "random_v100", "top1", 1, 0.0, 0.0, "Random V100 Top-1 (Lower Bound)"),
    ]

    summaries: Dict[str, Any] = {}
    per_sample: Dict[str, Dict[str, np.ndarray]] = {}

    print(f"=== [E27 Phase C.1] Frozen E24-B1 Policy Readout (n={n_samples}, val_seed=12345) ===", flush=True)
    for ckey, tkey, amode, tr, beta, log_off, dname in conditions:
        seg_l, sc_l = tables[tkey] if tkey is not None else (None, None)
        res, ps = evaluate_readout_condition(
            policy=policy,
            encoder=encoder,
            bank=bank,
            seg_lookup=seg_l,
            sc_lookup=sc_l,
            aug_mode=amode,
            top_r=tr,
            prior_beta=beta,
            aug_logit_offset=log_off,
            n_samples=n_samples,
            eval_wrong_and_nodemo=True,
        )
        res["display_name"] = dname
        summaries[ckey] = res
        per_sample[ckey] = ps
        print(
            f"  {ckey:<28s} | MSE10(4k)={res['cross_mse10']:.6f} (1k={res['cross_mse10_1024']:.6f}) "
            f"| Grip={res['cross_grip_acc_pct']:.2f}% | aug_w={res['aug_attn_mass_pct']:.2f}% "
            f"| z_c={res['z_c_align_cos']:.4f} z_hat={res['z_hat_align_cos']:.4f} "
            f"| W/N={res['wrong_demo_ratio']:.3f}/{res['no_demo_ratio']:.3f}",
            flush=True,
        )

    # Readout Utility metrics relative to No-Aug, G2 Cosine, and Hard Negative
    no_aug_mse = summaries["no_aug"]["cross_mse10"]
    g2_mse = summaries["g2_cos_top1"]["cross_mse10"]
    hn_mse = summaries["hard_neg_top128_top1"]["cross_mse10"]
    ora_mse = summaries["oracle_top128_action_top1"]["cross_mse10"]

    for ckey, res in summaries.items():
        m = res["cross_mse10"]
        res["utility_vs_no_aug"] = round(no_aug_mse - m, 6)
        res["delta_vs_g2_top1"] = round(m - g2_mse, 6)
        res["utility_vs_hard_neg"] = round(hn_mse - m, 6)
        res["oracle128_gap_closed_pct"] = round(100.0 * (g2_mse - m) / max(g2_mse - ora_mse, 1e-9), 1)

    # Paired bootstrap 95% CIs (n=4096) for key contrasts
    contrasts = [
        ("g2_top1_vs_no_aug", "no_aug", "g2_cos_top1"),
        ("e27_top1_vs_no_aug", "no_aug", "e27_full_top1"),
        ("e27_top1_vs_g2_top1", "g2_cos_top1", "e27_full_top1"),
        ("e27_top8_wavg_vs_g2_top1", "g2_cos_top1", "e27_full_top8_wavg"),
        ("e27_top4_bal_vs_g2_top1", "g2_cos_top1", "e27_full_top4_indep_bal"),
        ("e27_top4_bal_vs_g2_top4_bal", "g2_cos_top4_indep_bal", "e27_full_top4_indep_bal"),
        ("e27_top4_prior_vs_g2_top1", "g2_cos_top1", "e27_full_top4_prior"),
        ("e27_top8_bal_vs_g2_top1", "g2_cos_top1", "e27_full_top8_indep_bal"),
        ("e27_top1_vs_e27_action_only", "e27_action_only_top1", "e27_full_top1"),
        ("e27_top1_vs_hard_neg", "hard_neg_top128_top1", "e27_full_top1"),
        ("oracle128_act_vs_g2_top1", "g2_cos_top1", "oracle_top128_action_top1"),
        ("oracle128_compat_vs_g2_top1", "g2_cos_top1", "oracle_top128_compat_top1"),
        ("oracle_global_vs_g2_top1", "g2_cos_top1", "oracle_global_action_top1"),
        ("hard_neg_vs_no_aug", "no_aug", "hard_neg_top128_top1"),
        ("random_vs_no_aug", "no_aug", "random_v100_top1"),
    ]
    boot: Dict[str, Any] = {}
    print("\n=== [E27 Phase C.1] Frozen B1 Paired Bootstrap Contrasts (n=4096) ===", flush=True)
    for cname, ak, bk in contrasts:
        b_mse = _paired_bootstrap_diff(per_sample[ak]["per_sample_mse10"], per_sample[bk]["per_sample_mse10"], n_boot=2000, seed=27042)
        b_zc = _paired_bootstrap_diff(per_sample[ak]["per_sample_zc_cos"], per_sample[bk]["per_sample_zc_cos"], n_boot=2000, seed=27042)
        b_zh = _paired_bootstrap_diff(per_sample[ak]["per_sample_zhat_cos"], per_sample[bk]["per_sample_zhat_cos"], n_boot=2000, seed=27042)
        boot[cname] = {"cross_mse10": b_mse, "z_c_align_cos": b_zc, "z_hat_align_cos": b_zh}
        print(
            f"  {cname:<32s} | dMSE10={b_mse['delta']:+.6f} [{b_mse['ci_lo']:+.6f}, {b_mse['ci_hi']:+.6f}] "
            f"({'*' if b_mse['significant_95'] else ' '}) | dz_c={b_zc['delta']:+.5f} ({'*' if b_zc['significant_95'] else ' '})",
            flush=True,
        )

    out_payload = {
        "experiment": "e27_phase_c1_frozen_readout",
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "n_samples": int(n_samples),
        "conditions": summaries,
        "paired_bootstrap": boot,
    }
    out_json = E27_PHASE_C_DIR / "phase_c1_frozen_readout.json"
    atomic_write_json(out_payload, out_json)

    # Save CSV summary
    csv_path = E27_PHASE_C_DIR / "phase_c1_frozen_summary.csv"
    cols = [
        "condition",
        "display_name",
        "cross_mse10",
        "cross_mse10_1024",
        "delta_vs_g2_top1",
        "utility_vs_no_aug",
        "utility_vs_hard_neg",
        "cross_grip_acc_pct",
        "aug_attn_mass_pct",
        "z_c_align_cos",
        "z_hat_align_cos",
        "wrong_demo_ratio",
        "no_demo_ratio",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for ckey, res in summaries.items():
            w.writerow({"condition": ckey, **{c: res.get(c, "") for c in cols[1:]}})

    print(f"\n[E27 Phase C.1] Finished in {out_payload['elapsed_sec']}s -> {out_json}", flush=True)
    return out_payload


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_phase_c_frozen_eval(device=dev, n_samples=4096)
