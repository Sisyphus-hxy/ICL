#!/usr/bin/env python3
"""Phase 0E: Frozen Downstream Policy Subspace Interventions & Key/Value Path Disentanglement.

Runs strictly on Val queries (`n_val = 1024`, exact `D2FrozenChunkS5Bank` `val_episode_ids`
and `val_seed = 12345`) using frozen D10-A (`d10_diff`) downstream policies on BOTH
Combination and Goal Chain (ZERO retraining, ZERO parameter edits, ZERO test episodes!).

Interventions on demo `z_op` (leaving `z_ctx` intact):
  - E0: Original `[z_ctx, z_op]`
  - E1: Uniform magnitude scaling aligned to D3's `z_op / z_ctx` relative energy (`~0.74x`)
  - E2: Remove candidate subspace `P` -> `(I - P) z_op` (`W_coarse, W_mid, W_fine_ssm, W_fine_vis, W_fine, W_joint` at `r=16, 32`)
  - E3: Continuous attenuation `(I - P)z + alpha * Pz` for `alpha in {0, 0.25, 0.5, 0.75, 1.0}`
  - E4: Swap `P z_op` between macro-task- and stage-matched demonstrations
  - E5: Equal-rank (5 seeds) AND equal-energy (5 seeds) random orthogonal subspace controls
  - E6: PCA (`pca_top`, `pca_eqvar`) and low-SV tail (`diff_low_sv`) controls

Temporary read-only Key vs Value diagnostic hooks (verified bit-exact at E0):
  - `KV`: Intervene on BOTH Key and Value memory streams
  - `K_only`: Intervene ONLY on Key stream (routing/addressing), keep original Value stream
  - `V_only`: Intervene ONLY on Value stream (action content), keep original Key stream

Reports Cross MSE10, WrongDemo/Cross, NoDemo/Cross, per-stage MSE (grasp, carry, descent,
release, stage-transition), action change magnitude & GT-improvement cosine, and ReferenceReader
stage/target attention reading metrics (`sink_mass`, `correct_stage_mass/lift`, `goal_cell_lift`).
"""

from __future__ import annotations

import collections
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d0_2_slim4x4.train import _action_metrics
from exp_d.d2 import ACTION_DIM_10D, ACTION_HORIZON, CTX_DIM, DEFAULT_SEED, OP_DIM, TEMPORAL_STRIDE_S4
from exp_d.d2.downstream_bank import D2FrozenChunkS5Bank
from exp_d.d2.policy import D2CompactPolicy, load_d2_policy_from_ckpt
from exp_d.d6_2 import D62_GT_DIR
from exp_d.d10.phase0_diag import D8_VAL_GT_PKL
from exp_d.d10_1 import D101_P0B_DIR, D101_P0E_DIR, MODELS, PRIMARY_RANKS, ensure_dirs


@torch.inference_mode()
def forward_policy_kv_split(
    policy: D2CompactPolicy,
    obs_4x4: torch.Tensor,
    demo_768_key: Optional[torch.Tensor],
    demo_768_val: Optional[torch.Tensor],
    chunk_pad_mask: Optional[torch.Tensor],
    init_noise: torch.Tensor,
    *,
    no_demo: bool = False,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Read-only KV-split inference through frozen `D2CompactPolicy` (zero parameter modification).

    When `demo_768_key is demo_768_val`, mathematically identical to `policy.predict_action`.
    Returns `action_10d (B, 16, 10)`, L3 chunk weights `(B, M)`, L3 token weights `(B, M, 32)`,
    and per-layer sink_mass & entropy.
    """
    device = obs_4x4.device
    B = obs_4x4.shape[0]
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )

    with amp_ctx:
        h_q_raw, h_q_reader = policy.encode_query(obs_4x4)
        rr = policy.reference_reader

        if no_demo:
            z_ref = torch.zeros_like(h_q_reader)
            chunk_w = torch.zeros((B, 1), device=device, dtype=torch.float32)
            tok_w = None
            sink_mass = torch.zeros((B,), device=device, dtype=torch.float32)
            attn_ent = torch.zeros((B,), device=device, dtype=torch.float32)
        else:
            assert demo_768_key is not None and demo_768_val is not None
            m_k = policy.project_demo_tokens(demo_768_key, chunk_pad_mask=chunk_pad_mask)
            if demo_768_val is demo_768_key:
                m_v = m_k
            else:
                m_v = policy.project_demo_tokens(demo_768_val, chunk_pad_mask=chunk_pad_mask)

            M = m_k.shape[1]
            K = rr.tokens_per_chunk
            D = rr.embed_dim
            P = M * K
            c_pos = rr.chunk_pos_emb[:, :M, :, :].expand(1, M, K, D).reshape(1, P, D)
            mem_k = m_k.reshape(B, P, D) + c_pos
            mem_v = m_v.reshape(B, P, D) + c_pos

            pad_flat = (
                chunk_pad_mask[:, :, None].expand(B, M, K).reshape(B, P)
                if chunk_pad_mask is not None
                else None
            )
            n_sinks = rr.num_attention_sink_tokens
            if rr.attention_sink_tokens is not None:
                sink = rr.attention_sink_tokens.expand(B, n_sinks, D)
                mem_k = torch.cat([sink, mem_k], dim=1)
                mem_v = torch.cat([sink, mem_v], dim=1)
                if pad_flat is not None:
                    s_mask = torch.zeros((B, n_sinks), device=device, dtype=torch.bool)
                    pad_flat = torch.cat([s_mask, pad_flat], dim=1)

            x = h_q_reader + rr.prompt_current_obs_pos_emb
            last_attn = None
            for layer in rr.layers:
                # Self-attention (exact match to QKNormTransformerDecoderLayer)
                x_sa_in = layer.norm1(x)
                sa_out, _ = layer.self_attn(x_sa_in, x_sa_in, x_sa_in, need_weights=False)
                x = x + layer.dropout1(sa_out)

                # Split-KV cross-attention (exact match to QKNormCrossAttention)
                ca = layer.cross_attn
                qn = layer.norm2(x)
                L_q = qn.shape[1]
                L_m = mem_k.shape[1]
                q = ca.q_proj(qn).view(B, L_q, ca.num_heads, ca.head_dim).transpose(1, 2)
                k = ca.k_proj(mem_k).view(B, L_m, ca.num_heads, ca.head_dim).transpose(1, 2)
                v = ca.v_proj(mem_v).view(B, L_m, ca.num_heads, ca.head_dim).transpose(1, 2)
                q = ca.q_norm(q)
                k = ca.k_norm(k)

                scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * ca.scale
                if pad_flat is not None:
                    scores = scores.masked_fill(pad_flat[:, None, None, :], float("-inf"))
                probs = F.softmax(scores, dim=-1)  # (B, H, L_q, L_m) fp32
                ca_out = torch.matmul(probs.to(dtype=v.dtype), v)
                ca_out = ca_out.transpose(1, 2).contiguous().view(B, L_q, D)
                ca_out = ca.out_proj(ca_out)
                x = x + layer.dropout2(ca_out)

                ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm3(x)))))
                x = x + layer.dropout3(ff)
                last_attn = probs.mean(dim=1)  # (B, L_q, L_m)

            z_ref = x
            # Extract L3 attention diagnostics
            demo_w = last_attn[:, :, n_sinks:] if n_sinks > 0 else last_attn  # (B, 64, P)
            raw_slot = demo_w.mean(dim=1)  # (B, P)
            demo_mass = raw_slot.sum(dim=-1)
            sink_mass = (1.0 - demo_mass).clamp(0.0, 1.0)
            tok_norm = raw_slot / demo_mass.unsqueeze(-1).clamp_min(1e-8)
            tok_w = tok_norm.reshape(B, M, K)
            chunk_w = tok_w.sum(dim=-1)  # (B, M)
            attn_ent = -(tok_norm * torch.log(tok_norm.clamp_min(1e-12))).sum(dim=-1) / math.log(max(P, 2))

        # Conditioning + deterministic DDIM sampling (exact match to FixedSlimSpatialBPPPolicy.predict_action)
        global_cond = policy.visual_skip_cond(z_ref.to(dtype=h_q_raw.dtype), h_q_raw)
        sched = policy.noise_scheduler
        sched.set_timesteps(int(policy.num_inference_steps), device=device)
        sample = init_noise.clone().to(device=device, dtype=torch.float32)
        for t in sched.timesteps:
            t_b = t.expand(B) if t.ndim == 0 else t
            eps = policy.action_decoder(
                sample.to(dtype=global_cond.dtype), t_b, global_cond=global_cond
            ).float()
            sample = sched.step(eps, t, sample).prev_sample
        action_10d = policy.action_normalizer.unnormalize(sample)

    return {
        "action_10d": action_10d.float(),
        "chunk_w": chunk_w.float(),
        "tok_w": tok_w.float() if tok_w is not None else None,
        "sink_mass": sink_mass.float(),
        "attn_ent": attn_ent.float(),
    }


def _load_stage_and_goal_gt(benchmark: str, bank: D2FrozenChunkS5Bank) -> Dict[int, Dict[str, Any]]:
    """Map local episode id -> per-chunk stage array, per-s4-frame stage, transition mask, and goal cell mask."""
    ep_base = bank.ep_id_base
    out: Dict[int, Dict[str, Any]] = {}
    if benchmark == "combination":
        with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
            cg = pickle.load(f)
        for ep_loc in bank.val_episode_ids:
            gid = ep_base + ep_loc
            e = cg[gid]
            M = int(e["M"])
            ch_st = np.array([int(c["macro_stage"]) for c in e["chunks"]], dtype=np.int64)
            m_rel = int(e["m_release"])
            # Fine stage per chunk: 0=approach, 1=grasp, 2=carry, 3=descent(m_rel-1), 4=release(m_rel), 5=retreat
            ch_fine = ch_st.copy()
            # Map retreat(4)->5, release(3)->4, descent(m_rel-1)->3
            ch_fine[ch_st == 4] = 5
            ch_fine[ch_st == 3] = 4
            if 0 <= m_rel - 1 < M:
                ch_fine[m_rel - 1] = 3
            goal_mask = np.asarray(e["goal_cell_mask"], dtype=bool)  # (M, 32)
            out[ep_loc] = {
                "chunk_stage": ch_st,
                "chunk_fine_stage": ch_fine,
                "m_release": m_rel,
                "goal_cell_mask": goal_mask,
                "task": str(e["task"]),
            }
    else:
        with open(D8_VAL_GT_PKL, "rb") as f:
            d8 = pickle.load(f)
        ch_eps = d8["benchmarks"]["chain"]["episodes"]
        for ep_loc in bank.val_episode_ids:
            gid = ep_base + ep_loc
            e = ch_eps[gid]
            ks20 = np.asarray(e["kin_stage_20hz"], dtype=np.int64)
            T = len(ks20)
            ln = int(e["s4_len"])
            M = (ln + 3) // 4
            ch_st = np.zeros(M, dtype=np.int64)
            for m in range(M):
                t0 = min(m * 16, T - 1)
                t1 = min(m * 16 + 16, T)
                vals, cnts = np.unique(ks20[t0:t1], return_counts=True)
                ch_st[m] = int(vals[np.argmax(cnts)])
            out[ep_loc] = {
                "chunk_stage": ch_st,
                "chunk_fine_stage": ch_st,
                "s4_stage": ks20[np.minimum(np.arange(ln) * 4, T - 1)],
                "task": str(e["task"]),
            }
    return out


def _build_stage_matched_swap_demos(
    bank: D2FrozenChunkS5Bank,
    ep_gt: Dict[int, Dict[str, Any]],
    q_eps: np.ndarray,
    d_eps: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """For each `(q_ep, d_ep)` in Val, build a stage-matched donor tensor `(N, M_max, 32, 768)`
    taken from a THIRD same-task episode `d2_ep != q_ep, d_ep` for E4 (`Pz` swap)!"""
    by_task = collections.defaultdict(list)
    for ep_loc in bank.val_episode_ids:
        by_task[bank.episodes[ep_loc]["task"]].append(ep_loc)

    N = len(q_eps)
    d_lens = bank.chunk_lengths[torch.from_numpy(d_eps.astype(np.int64)).to(device)].cpu().numpy()
    M_max = int(d_lens.max())
    swap_zop = torch.zeros((N, M_max, 32, OP_DIM), dtype=torch.float32, device=device)
    has_third = np.zeros(N, dtype=bool)
    rng = np.random.default_rng(10404)

    for i in range(N):
        qe, de = int(q_eps[i]), int(d_eps[i])
        t = bank.episodes[qe]["task"]
        cands = [e for e in by_task[t] if e != qe and e != de]
        if not cands:
            cands = [de]
        else:
            has_third[i] = True
        d2 = int(cands[rng.integers(0, len(cands))])

        st_d = ep_gt[de]["chunk_stage"]
        st_d2 = ep_gt[d2]["chunk_stage"]
        Md = int(d_lens[i])
        Md2 = len(st_d2)

        off_d2 = int(bank.chunk_offsets[d2].item())
        zop_d2 = bank.demo_chunk_latents[off_d2 : off_d2 + Md2, :, CTX_DIM:].float()  # (Md2, 32, 384)

        # Match each chunk m of d_ep to same-stage chunk m' of d2_ep (matching relative rank within stage)
        m_map = np.zeros(Md, dtype=np.int64)
        for m in range(Md):
            s_val = int(st_d[min(m, len(st_d) - 1)])
            same_s = np.where(st_d2 == s_val)[0]
            if len(same_s) > 0:
                d_same = np.where(st_d == s_val)[0]
                rel_pos = float(np.searchsorted(d_same, m)) / max(len(d_same) - 1, 1)
                pick = int(round(rel_pos * (len(same_s) - 1)))
                m_map[m] = int(same_s[pick])
            else:
                m_map[m] = min(int(round(m * (Md2 - 1) / max(Md - 1, 1))), Md2 - 1)
        swap_zop[i, :Md] = zop_d2[torch.from_numpy(m_map).to(device)]

    return swap_zop, torch.from_numpy(has_third).to(device)


def run_benchmark_0e(
    benchmark: str,
    bases: Dict[int, Dict[str, Any]],
    energy_scale: float,
    device: torch.device,
    *,
    n_val: int = 1024,
    batch_size: int = 128,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    print(f"\n=== [Phase 0E] Benchmark = {benchmark} (n_val={n_val}, scale={energy_scale:.4f}) ===", flush=True)

    pol_ckpt = MODELS["d10_diff"][f"{'combo' if benchmark == 'combination' else 'chain'}_policy_ckpt"]
    policy, _ = load_d2_policy_from_ckpt(pol_ckpt, device=device)
    policy.eval()

    bank = D2FrozenChunkS5Bank(
        benchmark=benchmark,
        chunk_cache_path=MODELS["d10_diff"]["chunk_cache"],
        device=device,
        seed=DEFAULT_SEED,
    )
    ep_gt = _load_stage_and_goal_gt(benchmark, bank)

    # Gather exact fixed Val dataset (identical to D2/D10 evaluate_validation_frozen!)
    n_use = min(n_val, bank.num_val_cross_samples())
    valid_idx = bank._val_eval_order[:n_use]
    q_eps = bank.val_episodes[valid_idx]
    q_ks = bank.val_ks[valid_idx]
    d_cross_eps = bank.val_cross_a[valid_idx]
    d_wrong_eps = bank.val_wrong_demos[valid_idx]

    # Pre-materialize full Val batches on GPU (tiny: ~0.6 GB!) for fast repeated intervention sweeps
    cross_b = bank._gather_batch(q_eps, q_ks, d_cross_eps)
    wrong_b = bank._gather_batch(q_eps, q_ks, d_wrong_eps)
    swap_zop_all, has_third_all = _build_stage_matched_swap_demos(bank, ep_gt, q_eps, d_cross_eps, device)

    # Fixed DDIM init noise (exact D2 seed 12345!)
    gen = torch.Generator(device="cpu").manual_seed(12345)
    all_noise = torch.randn((n_use, ACTION_HORIZON, ACTION_DIM_10D), generator=gen).to(device)

    # Parity check: KV-split wrapper vs native `policy.predict_action` on first 16 samples!
    with torch.inference_mode():
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            nat = policy.predict_action(
                cross_b["obs_4x4"][:16],
                precomputed_demo_768=cross_b["precomputed_demo_768"][:16],
                chunk_pad_mask=cross_b["chunk_pad_mask"][:16],
                init_noise=all_noise[:16],
                need_weights=True,
            )["action_10d"].float()
        kv0 = forward_policy_kv_split(
            policy,
            cross_b["obs_4x4"][:16],
            cross_b["precomputed_demo_768"][:16],
            cross_b["precomputed_demo_768"][:16],
            cross_b["chunk_pad_mask"][:16],
            all_noise[:16],
        )["action_10d"]
    max_par_diff = float((nat - kv0).abs().max().item())
    print(f"  [Parity Check] KV-split vs native predict_action max_abs_diff = {max_par_diff:.6e}", flush=True)
    assert max_par_diff < 5e-3, f"Parity mismatch: {max_par_diff}"

    # Per-query stage labels & stage-transition indicator & demo chunk stage/goal masks
    M_max = cross_b["precomputed_demo_768"].shape[1]
    q_fine_stage = np.zeros(n_use, dtype=np.int64)
    q_macro_stage = np.zeros(n_use, dtype=np.int64)
    q_is_transition = np.zeros(n_use, dtype=bool)
    demo_chunk_stage = np.full((n_use, M_max), -1, dtype=np.int64)
    demo_goal_cell = np.zeros((n_use, M_max, 32), dtype=bool) if benchmark == "combination" else None

    for i in range(n_use):
        qe, qk, de = int(q_eps[i]), int(q_ks[i]), int(d_cross_eps[i])
        cm = qk // 4
        qgt = ep_gt[qe]
        dgt = ep_gt[de]
        q_macro_stage[i] = int(qgt["chunk_stage"][min(cm, len(qgt["chunk_stage"]) - 1)])
        q_fine_stage[i] = int(qgt["chunk_fine_stage"][min(cm, len(qgt["chunk_fine_stage"]) - 1)])
        # Transition query: adjacent chunk has different macro stage
        c_prev = int(qgt["chunk_stage"][max(0, min(cm - 1, len(qgt["chunk_stage"]) - 1))])
        c_next = int(qgt["chunk_stage"][min(cm + 1, len(qgt["chunk_stage"]) - 1)])
        q_is_transition[i] = (c_prev != q_macro_stage[i]) or (c_next != q_macro_stage[i])

        Md = len(dgt["chunk_stage"])
        demo_chunk_stage[i, : min(Md, M_max)] = dgt["chunk_stage"][: min(Md, M_max)]
        if demo_goal_cell is not None:
            demo_goal_cell[i, : min(Md, M_max)] = dgt["goal_cell_mask"][: min(Md, M_max)]

    gt_act = cross_b["actions_10d"].float().cpu().numpy()  # (N, 16, 10)
    pad_np = cross_b["chunk_pad_mask"].cpu().numpy()        # (N, M)

    # Evaluate NoDemo once (fixed across all interventions!)
    def _run_batched(demo_k: Optional[torch.Tensor], demo_v: Optional[torch.Tensor], pad_m: torch.Tensor, *, no_demo: bool = False):
        acts, cw_l, tw_l, sm_l, ent_l = [], [], [], [], []
        for s in range(0, n_use, batch_size):
            e = min(s + batch_size, n_use)
            r = forward_policy_kv_split(
                policy,
                cross_b["obs_4x4"][s:e],
                demo_k[s:e] if demo_k is not None else None,
                demo_v[s:e] if demo_v is not None else None,
                pad_m[s:e],
                all_noise[s:e],
                no_demo=no_demo,
            )
            acts.append(r["action_10d"].cpu().numpy())
            cw_l.append(r["chunk_w"].cpu().numpy())
            if r["tok_w"] is not None:
                tw_l.append(r["tok_w"].cpu().numpy())
            sm_l.append(r["sink_mass"].cpu().numpy())
            ent_l.append(r["attn_ent"].cpu().numpy())
        return {
            "act": np.concatenate(acts, 0),
            "chunk_w": np.concatenate(cw_l, 0),
            "tok_w": np.concatenate(tw_l, 0) if tw_l else None,
            "sink": np.concatenate(sm_l, 0),
            "ent": np.concatenate(ent_l, 0),
        }

    out_nodemo = _run_batched(None, None, cross_b["chunk_pad_mask"], no_demo=True)
    nodemo_mse10 = _action_metrics(out_nodemo["act"], gt_act)["action10_mse"]

    # Evaluate E0 (original Cross + WrongDemo)
    demo_c_orig = cross_b["precomputed_demo_768"]
    demo_w_orig = wrong_b["precomputed_demo_768"]
    out_E0 = _run_batched(demo_c_orig, demo_c_orig, cross_b["chunk_pad_mask"])
    out_W0 = _run_batched(demo_w_orig, demo_w_orig, wrong_b["chunk_pad_mask"])
    w0_mse10 = _action_metrics(out_W0["act"], gt_act)["action10_mse"]
    act_E0 = out_E0["act"]
    cw_E0 = out_E0["chunk_w"]
    gt_resid_E0 = gt_act - act_E0  # direction toward ground-truth action!

    stage_names = (
        {0: "approach", 1: "grasp", 2: "carry", 3: "descent", 4: "release", 5: "retreat"}
        if benchmark == "combination"
        else {i: f"kin_stage_{i}" for i in range(6)}
    )

    def _summarize_run(out_r: Dict[str, Any], wrong_mse10: float) -> Dict[str, Any]:
        act = out_r["act"]
        m_all = _action_metrics(act, gt_act)
        c_mse = m_all["action10_mse"]

        # Per-stage MSE10 + stage-transition MSE10
        per_stg = {}
        for sid, sname in stage_names.items():
            sm = q_fine_stage == sid
            if sm.sum() >= 5:
                per_stg[sname] = round(float(((act[sm] - gt_act[sm]) ** 2).mean()), 5)
        if q_is_transition.sum() >= 5:
            per_stg["stage_transition"] = round(float(((act[q_is_transition] - gt_act[q_is_transition]) ** 2).mean()), 5)

        # Action change direction & magnitude vs E0
        da = act - act_E0
        da_flat = da.reshape(n_use, -1)
        gt_flat = gt_resid_E0.reshape(n_use, -1)
        da_norm = np.linalg.norm(da_flat, axis=-1)
        gt_norm = np.linalg.norm(gt_flat, axis=-1)
        valid_c = (da_norm > 1e-6) & (gt_norm > 1e-6)
        dir_cos_gt = float(np.mean((da_flat[valid_c] * gt_flat[valid_c]).sum(-1) / (da_norm[valid_c] * gt_norm[valid_c]))) if valid_c.any() else 0.0
        per_sample_mse_e0 = ((act_E0 - gt_act) ** 2).mean(axis=(1, 2))
        per_sample_mse_cur = ((act - gt_act) ** 2).mean(axis=(1, 2))
        frac_improved = float((per_sample_mse_cur < per_sample_mse_e0).mean())

        # ReferenceReader attention reading metrics
        cw = out_r["chunk_w"]  # (N, M)
        valid_m = ~pad_np
        same_st_m = (demo_chunk_stage == q_macro_stage[:, None]) & valid_m
        st_mass_arr = (cw * same_st_m.astype(np.float32)).sum(axis=-1)
        rand_st_arr = same_st_m.sum(axis=-1) / np.maximum(valid_m.sum(axis=-1), 1)
        has_st = rand_st_arr > 0
        st_lift = float(np.mean(st_mass_arr[has_st] / rand_st_arr[has_st])) if has_st.any() else 0.0
        tv_shift = float(0.5 * np.abs(cw - cw_E0).sum(axis=-1).mean())

        goal_lift = None
        if demo_goal_cell is not None and out_r["tok_w"] is not None:
            tw = out_r["tok_w"]  # (N, M, 32)
            gm = demo_goal_cell & valid_m[:, :, None]
            g_mass = (tw * gm.astype(np.float32)).sum(axis=(1, 2))
            g_rand = gm.sum(axis=(1, 2)) / np.maximum(valid_m.sum(axis=-1) * 32.0, 1.0)
            hg = g_rand > 0
            goal_lift = round(float(np.mean(g_mass[hg] / g_rand[hg])), 4) if hg.any() else None

        return {
            "cross_mse10": round(c_mse, 5),
            "delta_mse10_vs_E0": round(c_mse - _action_metrics(act_E0, gt_act)["action10_mse"], 5),
            "pos_l2": round(m_all["pos_l2"], 5),
            "grip_acc_pct": round(100.0 * m_all["grip_sign_acc"], 2),
            "wrong_over_cross": round(wrong_mse10 / max(c_mse, 1e-9), 4),
            "wrong_orig_over_cross": round(w0_mse10 / max(c_mse, 1e-9), 4),
            "nodemo_over_cross": round(nodemo_mse10 / max(c_mse, 1e-9), 4),
            "per_stage_mse10": per_stg,
            "action_delta": {
                "full_l2": round(float(np.linalg.norm(da, axis=-1).mean()), 5),
                "xyz_l2": round(float(np.linalg.norm(da[..., :3], axis=-1).mean()), 5),
                "grip_mae": round(float(np.abs(da[..., 9]).mean()), 5),
                "cos_toward_gt_resid": round(dir_cos_gt, 4),
                "frac_samples_improved": round(frac_improved, 4),
            },
            "reader_attn": {
                "sink_mass": round(float(out_r["sink"].mean()), 5),
                "max_w": round(float(cw.max(axis=-1).mean()), 4),
                "norm_entropy": round(float(out_r["ent"].mean()), 4),
                "correct_stage_mass": round(float(st_mass_arr[has_st].mean()), 4),
                "correct_stage_lift": round(st_lift, 4),
                "goal_cell_lift": goal_lift,
                "tv_shift_vs_E0": round(tv_shift, 4),
            },
        }

    def _transform_demo(demo_768: torch.Tensor, fn) -> torch.Tensor:
        out_t = demo_768.clone()
        out_t[..., CTX_DIM:] = fn(demo_768[..., CTX_DIM:])
        return out_t

    def _eval_kv_modes(
        demo_c_int: torch.Tensor,
        demo_w_int: Optional[torch.Tensor] = None,
        modes: Sequence[str] = ("KV", "K_only", "V_only"),
    ) -> Dict[str, Any]:
        res_m = {}
        for md in modes:
            dk = demo_c_int if md in ("KV", "K_only") else demo_c_orig
            dv = demo_c_int if md in ("KV", "V_only") else demo_c_orig
            rc = _run_batched(dk, dv, cross_b["chunk_pad_mask"])
            if demo_w_int is not None:
                dwk = demo_w_int if md in ("KV", "K_only") else demo_w_orig
                dwv = demo_w_int if md in ("KV", "V_only") else demo_w_orig
                rw = _run_batched(dwk, dwv, wrong_b["chunk_pad_mask"])
                wmse = _action_metrics(rw["act"], gt_act)["action10_mse"]
            else:
                wmse = w0_mse10
            res_m[md] = _summarize_run(rc, wmse)
        return res_m

    results: Dict[str, Any] = {
        "benchmark": benchmark,
        "n_val": n_use,
        "parity_max_abs_diff": round(max_par_diff, 7),
        "nodemo_mse10": round(nodemo_mse10, 5),
        "E0_orig": _summarize_run(out_E0, w0_mse10),
    }
    e0_m = results["E0_orig"]
    print(
        f"  [E0 orig] MSE10={e0_m['cross_mse10']:.5f} W/C={e0_m['wrong_over_cross']:.3f}x ND/C={e0_m['nodemo_over_cross']:.3f}x "
        f"Sink={e0_m['reader_attn']['sink_mass']:.4f} StgLift={e0_m['reader_attn']['correct_stage_lift']:.3f}x",
        flush=True,
    )

    # E1: Uniform magnitude scaling aligned to D3's z_op / z_ctx relative energy
    dc_e1 = _transform_demo(demo_c_orig, lambda z: z * energy_scale)
    dw_e1 = _transform_demo(demo_w_orig, lambda z: z * energy_scale)
    results["E1_energy_scale_d3"] = _eval_kv_modes(dc_e1, dw_e1, ("KV", "K_only", "V_only"))
    for md, d in results["E1_energy_scale_d3"].items():
        print(f"  [E1 scale {md:6s}] MSE10={d['cross_mse10']:.5f} (Δ={d['delta_mse10_vs_E0']:+.5f}) W/C={d['wrong_over_cross']:.3f}x Sink={d['reader_attn']['sink_mass']:.4f} StgLift={d['reader_attn']['correct_stage_lift']:.3f}x", flush=True)

    # E2 & E6: Remove candidate subspaces (diff heads + PCA + diff_low_sv) at r = 16, 32 with KV / K_only / V_only
    results["E2_E6_remove_subspace"] = {}
    for r in PRIMARY_RANKS:
        br = bases[r]
        r_d: Dict[str, Any] = {}
        for nm in ("W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint", "pca_top", "pca_eqvar", "diff_low_sv"):
            V = torch.from_numpy(br[nm]).to(device=device, dtype=torch.float32)
            dc_i = _transform_demo(demo_c_orig, lambda z, V=V: z - (z @ V) @ V.T)
            dw_i = _transform_demo(demo_w_orig, lambda z, V=V: z - (z @ V) @ V.T) if nm in ("W_joint", "W_fine", "pca_top", "pca_eqvar") else None
            r_d[nm] = _eval_kv_modes(dc_i, dw_i, ("KV", "K_only", "V_only"))
            # Measure exact fractional z_op energy removed by P on this Val demo set
            z_op_c = demo_c_orig[..., CTX_DIM:]
            rem_frac = float(((z_op_c @ V).square().sum() / z_op_c.square().sum().clamp_min(1e-6)).item())
            r_d[nm]["zop_energy_removed_frac"] = round(rem_frac, 4)
            kv = r_d[nm]["KV"]; ko = r_d[nm]["K_only"]; vo = r_d[nm]["V_only"]
            print(
                f"  [E2/E6 r={r:2d} {nm:11s} rem={rem_frac:.3f}] ΔMSE10(KV/K/V)="
                f"{kv['delta_mse10_vs_E0']:+.5f}/{ko['delta_mse10_vs_E0']:+.5f}/{vo['delta_mse10_vs_E0']:+.5f} | "
                f"StgLift(KV/K/V)={kv['reader_attn']['correct_stage_lift']:.3f}/{ko['reader_attn']['correct_stage_lift']:.3f}/{vo['reader_attn']['correct_stage_lift']:.3f} | "
                f"Sink(KV/K)={kv['reader_attn']['sink_mass']:.4f}/{ko['reader_attn']['sink_mass']:.4f}",
                flush=True,
            )
        results["E2_E6_remove_subspace"][str(r)] = r_d

    # E3: Continuous attenuation sweep alpha in {0, 0.25, 0.5, 0.75, 1.0} on W_joint & W_fine (r=16, 32)
    results["E3_alpha_sweep"] = {}
    for r in PRIMARY_RANKS:
        results["E3_alpha_sweep"][str(r)] = {}
        for nm in ("W_joint", "W_fine"):
            V = torch.from_numpy(bases[r][nm]).to(device=device, dtype=torch.float32)
            sw_d = {}
            for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
                dc_a = _transform_demo(demo_c_orig, lambda z, V=V, a=alpha: z - (1.0 - a) * ((z @ V) @ V.T))
                modes = ("KV", "K_only", "V_only") if (r == 32 and nm == "W_joint") else ("KV",)
                sw_d[f"{alpha:.2f}"] = _eval_kv_modes(dc_a, None, modes)
            results["E3_alpha_sweep"][str(r)][nm] = sw_d

    # E4: Swap P z_op between matched macro-task & stage demonstrations (r=16, 32 on W_joint, W_fine, pca_top, rand_orth)
    results["E4_matched_stage_Pz_swap"] = {}
    # Also include full-zop swap from stage-matched demo for reference
    dc_full_swap = demo_c_orig.clone()
    dc_full_swap[..., CTX_DIM:] = swap_zop_all
    results["E4_matched_stage_Pz_swap"]["full_zop_stage_swap"] = _eval_kv_modes(dc_full_swap, None, ("KV", "K_only", "V_only"))
    results["E4_matched_stage_Pz_swap"]["frac_with_third_ep"] = round(float(has_third_all.float().mean().item()), 4)
    for r in PRIMARY_RANKS:
        r_s = {}
        for nm in ("W_joint", "W_fine", "W_fine_ssm", "W_fine_vis", "pca_top", "pca_eqvar"):
            V = torch.from_numpy(bases[r][nm]).to(device=device, dtype=torch.float32)
            dc_sw = _transform_demo(
                demo_c_orig,
                lambda z, V=V: (z - (z @ V) @ V.T) + ((swap_zop_all @ V) @ V.T),
            )
            r_s[nm] = _eval_kv_modes(dc_sw, None, ("KV", "K_only", "V_only"))
            kv = r_s[nm]["KV"]; ko = r_s[nm]["K_only"]; vo = r_s[nm]["V_only"]
            print(
                f"  [E4 swap r={r:2d} {nm:11s}] ΔMSE10(KV/K/V)={kv['delta_mse10_vs_E0']:+.5f}/{ko['delta_mse10_vs_E0']:+.5f}/{vo['delta_mse10_vs_E0']:+.5f} | "
                f"ActΔ(KV/K/V)={kv['action_delta']['full_l2']:.4f}/{ko['action_delta']['full_l2']:.4f}/{vo['action_delta']['full_l2']:.4f}",
                flush=True,
            )
        # Equal-rank random orth swap (5 seeds)
        sw_ro = []
        for si in range(5):
            Vr = torch.from_numpy(bases[r]["rand_orth"][si]).to(device=device, dtype=torch.float32)
            dc_r = _transform_demo(demo_c_orig, lambda z, V=Vr: (z - (z @ V) @ V.T) + ((swap_zop_all @ V) @ V.T))
            sw_ro.append(_eval_kv_modes(dc_r, None, ("KV", "K_only", "V_only")))
        r_s["rand_orth_5"] = {
            md: {
                "cross_mse10_mean": round(float(np.mean([x[md]["cross_mse10"] for x in sw_ro])), 5),
                "delta_mse10_mean": round(float(np.mean([x[md]["delta_mse10_vs_E0"] for x in sw_ro])), 5),
                "delta_mse10_std": round(float(np.std([x[md]["delta_mse10_vs_E0"] for x in sw_ro])), 5),
                "act_delta_l2_mean": round(float(np.mean([x[md]["action_delta"]["full_l2"] for x in sw_ro])), 5),
            }
            for md in ("KV", "K_only", "V_only")
        }
        results["E4_matched_stage_Pz_swap"][str(r)] = r_s

    # E5: Equal-rank (5 seeds) AND Equal-energy (5 seeds) random orthogonal removal controls
    results["E5_random_controls"] = {}
    rng_eq = np.random.default_rng(10555)
    for r in PRIMARY_RANKS:
        # 5 equal-rank random orth seeds
        eq_r_runs = []
        for si in range(5):
            Vr = torch.from_numpy(bases[r]["rand_orth"][si]).to(device=device, dtype=torch.float32)
            dc_r = _transform_demo(demo_c_orig, lambda z, V=Vr: z - (z @ V) @ V.T)
            eq_r_runs.append(_eval_kv_modes(dc_r, None, ("KV", "K_only", "V_only")))

        # 5 equal-energy random orth seeds matched to W_joint's exact removed energy fraction!
        target_rem = results["E2_E6_remove_subspace"][str(r)]["W_joint"]["zop_energy_removed_frac"]
        r_eq = max(1, min(OP_DIM - 1, int(round(target_rem * OP_DIM))))
        eq_e_runs = []
        eq_e_rems = []
        for si in range(5):
            g = rng_eq.standard_normal((OP_DIM, r_eq)).astype(np.float64)
            q, _ = np.linalg.qr(g, mode="reduced")
            Vr = torch.from_numpy(q.astype(np.float32)).to(device)
            z_op_c = demo_c_orig[..., CTX_DIM:]
            eq_e_rems.append(float(((z_op_c @ Vr).square().sum() / z_op_c.square().sum().clamp_min(1e-6)).item()))
            dc_r = _transform_demo(demo_c_orig, lambda z, V=Vr: z - (z @ V) @ V.T)
            eq_e_runs.append(_eval_kv_modes(dc_r, None, ("KV", "K_only", "V_only")))

        # Plus isotropic scaling matching W_joint removed energy: scale = sqrt(1 - target_rem)
        iso_sc = math.sqrt(max(1.0 - target_rem, 1e-6))
        dc_iso = _transform_demo(demo_c_orig, lambda z, s=iso_sc: z * s)
        iso_run = _eval_kv_modes(dc_iso, None, ("KV", "K_only", "V_only"))

        def _agg_e5(lst):
            return {
                md: {
                    "cross_mse10_mean": round(float(np.mean([x[md]["cross_mse10"] for x in lst])), 5),
                    "delta_mse10_mean": round(float(np.mean([x[md]["delta_mse10_vs_E0"] for x in lst])), 5),
                    "delta_mse10_std": round(float(np.std([x[md]["delta_mse10_vs_E0"] for x in lst])), 5),
                    "sink_mean": round(float(np.mean([x[md]["reader_attn"]["sink_mass"] for x in lst])), 5),
                    "stage_lift_mean": round(float(np.mean([x[md]["reader_attn"]["correct_stage_lift"] for x in lst])), 4),
                    "act_delta_l2_mean": round(float(np.mean([x[md]["action_delta"]["full_l2"] for x in lst])), 5),
                }
                for md in ("KV", "K_only", "V_only")
            }

        results["E5_random_controls"][str(r)] = {
            "target_wjoint_energy_removed": target_rem,
            "equal_rank_5": _agg_e5(eq_r_runs),
            "equal_energy_rank": r_eq,
            "equal_energy_actual_rem_mean": round(float(np.mean(eq_e_rems)), 4),
            "equal_energy_5": _agg_e5(eq_e_runs),
            "isotropic_energy_matched": {"scale": round(iso_sc, 4), **iso_run},
        }
        ee = results["E5_random_controls"][str(r)]["equal_energy_5"]
        print(
            f"  [E5 eq-energy r_eq={r_eq:2d} rem={np.mean(eq_e_rems):.3f}] ΔMSE10(KV/K/V)="
            f"{ee['KV']['delta_mse10_mean']:+.5f}/{ee['K_only']['delta_mse10_mean']:+.5f}/{ee['V_only']['delta_mse10_mean']:+.5f} | "
            f"StgLift(KV/K)={ee['KV']['stage_lift_mean']:.3f}/{ee['K_only']['stage_lift_mean']:.3f}",
            flush=True,
        )

    results["elapsed_sec"] = round(time.monotonic() - t0, 1)
    del policy, bank, cross_b, wrong_b, swap_zop_all
    torch.cuda.empty_cache()
    return results


def main() -> None:
    ensure_dirs()
    t0 = time.monotonic()
    seed_everything(DEFAULT_SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    bundle = torch.load(D101_P0B_DIR / "subspaces.pt", map_location="cpu", weights_only=False)
    bases = bundle["bases"]
    ea = bundle["energy_audit"]

    res_co = run_benchmark_0e(
        "combination", bases, float(ea["combo_val_fit"]["scale_d10a_to_d3_ratio"]), device=device, n_val=1024
    )
    res_ch = run_benchmark_0e(
        "chain", bases, float(ea["chain_val_fit"]["scale_d10a_to_d3_ratio"]), device=device, n_val=1024
    )

    out = {
        "strict_val_only": True,
        "contains_test_episodes": False,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "combination": res_co,
        "chain": res_ch,
    }
    out_path = D101_P0E_DIR / "phase0e_policy_interv.json"
    atomic_write_json(out, out_path)
    print(f"\n[Phase 0E DONE] Saved -> {out_path} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
