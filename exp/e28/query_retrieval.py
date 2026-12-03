"""E28 Scheme C (Exploratory) — Query-Conditioned Behavioral & Spatial Retrieval.

Extends Demo-Anchored E27 retrieval by incorporating the CURRENT Query observation
`v0_q = h_q[:, 2:4, :]` (strictly frame t: agentview_t + eye_in_hand_t; ZERO Query
future frames!) to rerank each Demo slot's E27 Top-32 behaviorally compatible pool:

    s_QC(q, m, c) = z(s_E27(m, c)) + lambda_v * z(sim_vis(v0_q, v0_c)) + lambda_e * z(s_exec(v0_q, m, c))

where:
  - `s_E27(m, c)` is the frozen E27 Cross-Pair Reranker behavioral compatibility score
    (ensuring the retrieved clip preserves Demo behavioral & physical contact semantics).
  - `sim_vis(v0_q, v0_c)` is the dual-camera initial-scene cosine similarity between the
    current Query scene `v0_q` and the candidate clip's initial frame `v0_c` (t=0).
  - `s_exec(v0_q, m, c)` is the frozen E19 Forward Predictor spatial executability score:
    `-||FP(v0_q, z_op_c) - FP(v0_q, z_op_m)||^2` (strictly ZERO Query future frames!).

Strictly Zero-Leakage:
  - ZERO Query future frames (only `v0_q` at current frame `t`).
  - ZERO U95 GT actions, ZERO Task/Layout IDs.
  - Identical on-the-fly Query-Conditioned Retrieval used during BOTH training and inference.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e21.policy_server import load_e21_policy_from_ckpt
from e23 import E23_CACHE_DIR
from e24_c.audit_and_diagnostics import classify_gripper_phase
from e25.audit import load_e19_reuse_heads_and_predictor
from e25.phase_a_retrieval import load_action_stats_and_all_actions, load_shared_segment_context
from e25.phase_b_eval import _paired_bootstrap_diff
from e26.eval_offline import _load_all_proprio_geometry_for_eval
from e27 import E27_PHASE_A_DIR, E27_PHASE_B_DIR, G2_FULL_CKPT, OP_DIM
from e27.features import SegmentFeatureBank
from e27.reranker import CrossPairReranker, RERANKER_SPECS, score_pool_with_reranker

from . import DEFAULT_SEED, E24_B0_CKPT, E28_MODELS_DIR, E28_QC_DIR, E28_READOUT_DIR
from .data import E28ExperienceBank
from .eval_readout import evaluate_e28_readout
from .policy import ExperienceConditionedPolicy
from .train_readout import E28RunSpec, _save_run_outputs


E27_TOP32_POOL_PATH = E28_QC_DIR / "e27_top32_pool.pt"


@torch.inference_mode()
def build_or_load_e27_top32_pool(
    device: torch.device,
    pool_k: int = 32,
    force: bool = False,
) -> Dict[str, Any]:
    """Score all 33,889 (S5 + Val) segments over Phase A's M=128 primary pool using frozen
    `e27_full/best.pt`, saving the Top-32 behaviorally compatible candidates & E27 scores."""
    E28_QC_DIR.mkdir(parents=True, exist_ok=True)
    if E27_TOP32_POOL_PATH.is_file() and not force:
        return torch.load(E27_TOP32_POOL_PATH, map_location="cpu", weights_only=False)

    t0 = time.monotonic()
    print("[E28 QC] Building Top-32 E27 behavioral candidate pool for all 33,889 (S5+Val) segments...", flush=True)
    fb = SegmentFeatureBank(device=device)
    ctx = fb.ctx

    pa_cache = torch.load(E27_PHASE_A_DIR / "coarse_candidates_top128.pt", map_location="cpu", weights_only=False)
    target_idx = pa_cache["target_global_seg_idx"].astype(np.int64)
    primary_pool_name = pa_cache["best_by_budget_s5_cal_val"]["M128"]
    cand_all = pa_cache["pools_M128"][primary_pool_name]  # (33889, 128)
    feats_all = fb.compute_pair_scalars(target_idx, cand_all)

    ck = torch.load(E27_PHASE_B_DIR / "models" / "e27_full" / "best.pt", map_location="cpu", weights_only=False)
    assert ck["uses_u95_actions"] is False
    assert ck["uses_val_actions"] is False
    assert ck["uses_future_frames"] is False
    spec = RERANKER_SPECS["e27_full"]
    reranker = CrossPairReranker(
        use_latent=spec.use_latent,
        use_action_proxy=spec.use_action_proxy,
        use_reuse_dv=spec.use_reuse_dv,
        use_v0_ctx=spec.use_v0_ctx,
        dropout=spec.dropout,
    ).to(device)
    reranker.load_state_dict(ck["state_dict"], strict=True)
    reranker.eval()

    scores_128 = score_pool_with_reranker(
        reranker, fb=fb, q_global=target_idx, cand_global=cand_all, feats=feats_all, device=device, batch_size=256
    )
    order = np.argsort(-scores_128, axis=1)[:, :pool_k]
    rows = np.arange(len(cand_all))[:, None]
    top_idx = cand_all[rows, order].astype(np.int32)
    top_sc = scores_128[rows, order].astype(np.float32)

    # Pack into full 234,091 lookup arrays (matching global segment indexing)
    n_total = int(fb.n_all)
    seg_lookup = np.zeros((n_total, pool_k), dtype=np.int32)
    sc_lookup = np.zeros((n_total, pool_k), dtype=np.float32)
    seg_lookup[target_idx] = top_idx
    sc_lookup[target_idx] = top_sc

    payload = {
        "experiment": "e28_qc_e27_top32_pool",
        "pool_k": int(pool_k),
        "primary_coarse_pool": str(primary_pool_name),
        "uses_u95_actions": False,
        "uses_val_actions": False,
        "uses_task_id": False,
        "uses_layout_id": False,
        "uses_query_future_frames": False,
        "target_global_seg_idx": target_idx.astype(np.int32),
        "seg_lookup": seg_lookup,
        "sc_lookup": sc_lookup,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    atomic_torch_save(payload, E27_TOP32_POOL_PATH)
    print(f"[E28 QC] Saved Top-{pool_k} E27 pool in {payload['elapsed_sec']}s -> {E27_TOP32_POOL_PATH}", flush=True)
    del fb, reranker
    torch.cuda.empty_cache()
    return payload


class QueryConditionedRetriever:
    """Fast GPU on-the-fly Query-Conditioned Reranker inside E27 Top-32 behavioral pool.

    Strictly ZERO Query future frames: uses ONLY `h_q[:, 2:4, :]` (current frame t).
    """

    def __init__(
        self,
        *,
        exp_bank: E28ExperienceBank,
        pool_payload: Dict[str, Any],
        device: torch.device,
        use_fp_exec: bool = True,
    ):
        self.exp_bank = exp_bank
        self.bank = exp_bank.bank
        self.device = device
        self.pool_k = int(pool_payload["pool_k"])
        self.use_fp_exec = bool(use_fp_exec)

        self.pool_seg = torch.from_numpy(pool_payload["seg_lookup"].astype(np.int64)).to(device)  # (N, 32)
        self.pool_sc = torch.from_numpy(pool_payload["sc_lookup"].astype(np.float32)).to(device)  # (N, 32)

        # Pre-normalize dual-camera t=0 initial frames (STRICTLY frame t=0 of each segment!)
        v0 = exp_bank.seg_v0.float()  # (N, 2, 768)
        self.v0_agent_u = F.normalize(v0[:, 0, :], dim=-1).half()  # (N, 768)
        self.v0_wrist_u = F.normalize(v0[:, 1, :], dim=-1).half()  # (N, 768)

        # Precompute frozen E19 Forward Predictor FiLM parameters (g, b) per segment for O(1) spatial exec!
        self.fp = None
        self.fp_g = None
        self.fp_b = None
        if self.use_fp_exec:
            reuse_b = load_e19_reuse_heads_and_predictor(G2_FULL_CKPT, device=device)
            self.fp = reuse_b["forward_pred"].eval()
            for p in self.fp.parameters():
                p.requires_grad_(False)

            n_all = int(self.bank.mem_b.shape[0])
            fp_g = torch.empty((n_all, 1024), dtype=torch.float16, device=device)
            fp_b = torch.empty((n_all, 1024), dtype=torch.float16, device=device)
            with torch.inference_mode():
                for s in range(0, n_all, 8192):
                    e = min(s + 8192, n_all)
                    zop = self.bank.mem_b[s:e, :, :OP_DIM].float().reshape(e - s, -1)
                    hz = self.fp.z_enc(zop)
                    gamma, beta = self.fp.film(hz).chunk(2, dim=-1)
                    fp_g[s:e] = (1.0 + 0.5 * torch.tanh(gamma)).half()
                    fp_b[s:e] = (beta + hz).half()
            self.fp_g = fp_g
            self.fp_b = fp_b

    @staticmethod
    def _zscore_last(x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=-1, keepdim=True)
        sd = x.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-4)
        return ((x - mu) / sd).clamp(-4.0, 4.0)

    @torch.inference_mode()
    def rerank_for_batch(
        self,
        *,
        h_q: torch.Tensor,         # (B, 4, 768) — [agent_{t-1}, wrist_{t-1}, agent_t, wrist_t]
        demo_eps: np.ndarray,      # (B,)
        M_max: int,
        top_r: int = 4,
        lambda_v: float = 1.0,
        lambda_e: float = 0.35,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(top_seg_idx (B, M, R), top_qc_scores (B, M, R))` using ONLY current frame `h_q[:, 2:4]`."""
        B = h_q.shape[0]
        dev = self.device
        d_ep_t = torch.from_numpy(demo_eps.astype(np.int64)).to(dev, non_blocking=True)
        d_lens = self.bank.mem_lengths[d_ep_t]
        d_offs = self.bank.mem_offsets[d_ep_t]
        pos = torch.arange(M_max, device=dev, dtype=torch.long)[None, :]
        safe_pos = torch.minimum(pos, (d_lens - 1)[:, None])
        mem_idx = d_offs[:, None] + safe_pos  # (B, M)

        cand_idx = self.pool_seg[mem_idx]     # (B, M, 32)
        s_beh = self._zscore_last(self.pool_sc[mem_idx])  # (B, M, 32)

        # Current Query frame t ONLY (strictly ZERO future frames!)
        qa_u = F.normalize(h_q[:, 2, :].float(), dim=-1)  # (B, 768) agentview_t
        qw_u = F.normalize(h_q[:, 3, :].float(), dim=-1)  # (B, 768) eye_in_hand_t

        ca_u = self.v0_agent_u[cand_idx].float()          # (B, M, 32, 768)
        cw_u = self.v0_wrist_u[cand_idx].float()          # (B, M, 32, 768)
        sim_a = torch.einsum("bd,bmkd->bmk", qa_u, ca_u)
        sim_w = torch.einsum("bd,bmkd->bmk", qw_u, cw_u)
        s_vis = self._zscore_last(0.5 * (sim_a + sim_w))  # (B, M, 32)

        score_total = s_beh + float(lambda_v) * s_vis

        if self.use_fp_exec and abs(float(lambda_e)) > 1e-8:
            assert self.fp is not None and self.fp_g is not None and self.fp_b is not None
            # Spatial executability on current Query scene v0_q (ZERO Query future frames!)
            v0_q = h_q[:, 2:4, :].float().reshape(B, -1)           # (B, 1536)
            hs_q = self.fp.scene_enc(v0_q)                         # (B, 1024)
            # Demo behavior applied to v0_q: (B, M, 1024)
            g_m = self.fp_g[mem_idx].float()
            b_m = self.fp_b[mem_idx].float()
            h_dm = self.fp.trunk(hs_q[:, None, :] * g_m + b_m)     # (B, M, 1024)
            # Candidate behaviors applied to v0_q: (B, M, 32, 1024)
            g_c = self.fp_g[cand_idx].float()
            b_c = self.fp_b[cand_idx].float()
            h_dc = self.fp.trunk(hs_q[:, None, None, :] * g_c + b_c)
            # Negative latent state-change discrepancy (faster & same monotonicity as delta_v_head)
            d_exec = (h_dc - h_dm[:, :, None, :]).square().mean(dim=-1)  # (B, M, 32)
            s_exec = self._zscore_last(-d_exec)
            score_total = score_total + float(lambda_e) * s_exec

        top_sc, top_pos = torch.topk(score_total, k=top_r, dim=-1)  # (B, M, R)
        top_seg = torch.gather(cand_idx, dim=-1, index=top_pos)     # (B, M, R)
        return top_seg, top_sc

    def make_gatherer(
        self,
        *,
        top_r: int = 4,
        lambda_v: float = 1.0,
        lambda_e: float = 0.35,
        need_b: bool = True,
        need_action_prior: bool = False,
    ):
        def _gather(q_eps, q_frs, d_eps, h_q, pad_mask):
            top_seg, top_sc = self.rerank_for_batch(
                h_q=h_q,
                demo_eps=d_eps,
                M_max=pad_mask.shape[1],
                top_r=top_r,
                lambda_v=lambda_v,
                lambda_e=lambda_e,
            )
            return self.exp_bank.gather_experience_tensors_from_indices(
                top_seg,
                top_sc,
                pad_mask,
                need_b=need_b,
                need_v0=True,
                need_action_prior=need_action_prior,
            )
        return _gather


@torch.inference_mode()
def run_qc_retrieval_diagnostic(
    *,
    qc_ret: QueryConditionedRetriever,
    base_b0: Any,
    device: torch.device,
    n_samples: int = 4096,
) -> Dict[str, Any]:
    """Measure Query-to-Experience Action Error (`MAE10(a_cand, a_query)`),
    Demo-to-Experience Action Error (`MAE10(a_cand, a_demo)`), and 7-class Contact Purity
    for Demo-Anchored vs Query-Conditioned Retrieval on Val (strictly zero future frames)."""
    t0 = time.monotonic()
    bank = qc_ret.bank
    ctx = load_shared_segment_context()
    _, a10_seg, a7_seg, _ = load_action_stats_and_all_actions(ctx)
    grip_phase = classify_gripper_phase(a7_seg[:, :, 6])
    prop_eval = _load_all_proprio_geometry_for_eval(ctx, grip_phase)
    ct_all = torch.from_numpy(prop_eval["contact_state"].astype(np.int64)).to(device)
    a10_gpu = torch.from_numpy(a10_seg).to(device, dtype=torch.float32)

    valid_idx = np.flatnonzero(bank.val_valid_cross_mask)[:n_samples]
    q_eps = bank.val_episodes[valid_idx]
    q_frs = bank.val_frames[valid_idx]
    d_cross = bank.val_cross_a[valid_idx]

    # Settings to diagnose
    qc_configs = [
        ("g2_demo_anchored", "table", "g2_zop_cos", 0.0, 0.0),
        ("e27_demo_anchored", "table", "e27_full", 0.0, 0.0),
        ("qc_v0_lam05", "qc", None, 0.5, 0.0),
        ("qc_v0_lam10", "qc", None, 1.0, 0.0),
        ("qc_v0_lam20", "qc", None, 2.0, 0.0),
        ("qc_v0_fp_10_035", "qc", None, 1.0, 0.35),
        ("qc_v0_fp_15_050", "qc", None, 1.5, 0.50),
        ("qc_oracle_in_e27_top32", "oracle_q", None, 0.0, 0.0),
    ]

    acc: Dict[str, Dict[str, List[np.ndarray]]] = {
        k: {"q_mae_t1": [], "q_mae_t4": [], "q_min_t4": [], "d_mae_t1": [], "ct_same": [], "v0_cos_q": []}
        for k, *_ in qc_configs
    }
    demo_to_query_mae: List[np.ndarray] = []

    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    base_b0.eval()
    for s in range(0, len(valid_idx), 256):
        e = min(s + 256, len(valid_idx))
        bc = bank._gather_batch(q_eps[s:e], q_frs[s:e], d_cross[s:e], include_query_clip=False)
        B, M_max = bc["h_mem"].shape[0], bc["h_mem"].shape[1]
        with amp_ctx:
            lat = base_b0.predict_latent(bc["h_q"], bc["h_mem"], bc["b_mem"], bc["mem_pad_mask"])
        top_m = lat["weights"].argmax(dim=1)  # (B,) attended Demo slot!

        d_ep_t = torch.from_numpy(d_cross[s:e].astype(np.int64)).to(device)
        d_lens = bank.mem_lengths[d_ep_t]
        d_offs = bank.mem_offsets[d_ep_t]
        pos = torch.arange(M_max, device=device, dtype=torch.long)[None, :]
        mem_idx = d_offs[:, None] + torch.minimum(pos, (d_lens - 1)[:, None])  # (B, M)
        att_demo_seg = mem_idx[torch.arange(B, device=device), top_m]         # (B,)
        att_demo_a10 = a10_gpu[att_demo_seg]                                  # (B, 16, 10)
        att_demo_ct = ct_all[att_demo_seg]                                    # (B,)
        q_a10 = bc["actions_10d"].float()                                     # (B, 16, 10)
        demo_to_query_mae.append((q_a10 - att_demo_a10).abs().mean(dim=(1, 2)).cpu().numpy())

        qa_u = F.normalize(bc["h_q"][:, 2, :].float(), dim=-1)
        qw_u = F.normalize(bc["h_q"][:, 3, :].float(), dim=-1)

        for name, mode, tkey, lv, le in qc_configs:
            if mode == "table":
                idx4, _ = qc_ret.exp_bank.gather_experience_indices(d_cross[s:e], M_max, tkey, 4)
                c4 = idx4[torch.arange(B, device=device), top_m]  # (B, 4)
            elif mode == "qc":
                idx4, _ = qc_ret.rerank_for_batch(
                    h_q=bc["h_q"], demo_eps=d_cross[s:e], M_max=M_max, top_r=4, lambda_v=lv, lambda_e=le
                )
                c4 = idx4[torch.arange(B, device=device), top_m]  # (B, 4)
            else:
                # Oracle inside E27 Top-32 minimizing Query MAE10 (diagnostic upper bound!)
                pool32 = qc_ret.pool_seg[att_demo_seg]            # (B, 32)
                p32_a10 = a10_gpu[pool32]                         # (B, 32, 16, 10)
                q_err32 = (p32_a10 - q_a10[:, None, :, :]).abs().mean(dim=(2, 3))  # (B, 32)
                _, best4 = torch.topk(-q_err32, k=4, dim=-1)
                c4 = torch.gather(pool32, dim=-1, index=best4)

            c4_a10 = a10_gpu[c4]  # (B, 4, 16, 10)
            q_err = (c4_a10 - q_a10[:, None, :, :]).abs().mean(dim=(2, 3))        # (B, 4)
            d_err = (c4_a10 - att_demo_a10[:, None, :, :]).abs().mean(dim=(2, 3)) # (B, 4)
            ct_ok = (ct_all[c4[:, 0]] == att_demo_ct).float()
            c1_va = qc_ret.v0_agent_u[c4[:, 0]].float()
            c1_vw = qc_ret.v0_wrist_u[c4[:, 0]].float()
            vcos = 0.5 * ((qa_u * c1_va).sum(dim=-1) + (qw_u * c1_vw).sum(dim=-1))

            acc[name]["q_mae_t1"].append(q_err[:, 0].cpu().numpy())
            acc[name]["q_mae_t4"].append(q_err.mean(dim=-1).cpu().numpy())
            acc[name]["q_min_t4"].append(q_err.min(dim=-1).values.cpu().numpy())
            acc[name]["d_mae_t1"].append(d_err[:, 0].cpu().numpy())
            acc[name]["ct_same"].append(ct_ok.cpu().numpy())
            acc[name]["v0_cos_q"].append(vcos.cpu().numpy())

    q2d = np.concatenate(demo_to_query_mae)
    summary: Dict[str, Any] = {
        "n_samples": int(len(valid_idx)),
        "demo_to_query_mae10_mean": round(float(q2d.mean()), 5),
        "methods": {},
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    print(f"\n=== [E28 Scheme C] Query-Conditioned Retrieval Diagnostic (Val n={len(valid_idx)}, Demo->Query MAE10={q2d.mean():.5f}) ===", flush=True)
    e27_q1 = np.concatenate(acc["e27_demo_anchored"]["q_mae_t1"])
    for name, *_ in qc_configs:
        q1 = np.concatenate(acc[name]["q_mae_t1"])
        q4 = np.concatenate(acc[name]["q_mae_t4"])
        qmin = np.concatenate(acc[name]["q_min_t4"])
        d1 = np.concatenate(acc[name]["d_mae_t1"])
        ct = np.concatenate(acc[name]["ct_same"])
        vc = np.concatenate(acc[name]["v0_cos_q"])
        b_vs_e27 = _paired_bootstrap_diff(e27_q1, q1, n_boot=2000, seed=28042)
        summary["methods"][name] = {
            "query_mae10_top1": round(float(q1.mean()), 5),
            "query_mae10_top4_mean": round(float(q4.mean()), 5),
            "query_mae10_top4_min": round(float(qmin.mean()), 5),
            "demo_mae10_top1": round(float(d1.mean()), 5),
            "contact_purity_pct": round(100.0 * float(ct.mean()), 2),
            "query_v0_cos": round(float(vc.mean()), 4),
            "delta_q_mae10_vs_e27": b_vs_e27,
        }
        star = "*" if b_vs_e27["significant_95"] else " "
        print(
            f"  {name:<24s} | Q-MAE10@1={q1.mean():.5f} (d={b_vs_e27['delta']:+.5f}{star}) "
            f"| Q-MAE10@4={q4.mean():.5f} (min={qmin.mean():.5f}) "
            f"| D-MAE10@1={d1.mean():.5f} | CT={100*ct.mean():.2f}% | v0_cos={vc.mean():.4f}",
            flush=True,
        )
    atomic_write_json(summary, E28_QC_DIR / "qc_retrieval_diagnostic.json")
    return summary


def train_and_eval_qc_policy(
    *,
    run_key: str,
    display_name: str,
    exp_mode: str,
    qc_ret: QueryConditionedRetriever,
    base_b0_state: Dict[str, Any],
    base_b0: Any,
    device: torch.device,
    lambda_v: float = 1.0,
    lambda_e: float = 0.35,
    top_r: int = 4,
    steps: int = 3600,
    batch_size: int = 128,
    lr: float = 3e-4,
    lr_decoder: float = 3e-5,
    weight_decay: float = 1e-2,
    ema_decay: float = 0.995,
    unfreeze_decoder_layers: int = 0,
    use_two_phase_coach: bool = True,
    coach_warmup_steps: int = 1000,
    aux_mem_only_weight: float = 0.25,
    n_val_eval: int = 4096,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Train E28 policy with on-the-fly Query-Conditioned Retrieval (strictly zero future frames)."""
    t0 = time.monotonic()
    seed_everything(seed)
    exp_bank = qc_ret.exp_bank
    bank = exp_bank.bank
    run_dir = E28_MODELS_DIR / run_key
    run_dir.mkdir(parents=True, exist_ok=True)

    base_b0.reader.load_state_dict(base_b0_state["reader"], strict=True)
    base_b0.spatial_adapter.load_state_dict(base_b0_state["spatial_adapter"], strict=True)
    base_b0.visual_skip_cond.load_state_dict(base_b0_state["visual_skip_cond"], strict=True)
    base_b0.action_decoder.load_state_dict(base_b0_state["action_decoder"], strict=True)

    pol = ExperienceConditionedPolicy(
        base_policy=base_b0,
        exp_mode=exp_mode,
        use_compat_prior=True,
        use_v0_key=True,
        use_temporal_up=True,
    ).to(device)
    param_counts = pol.freeze_base_policy(unfreeze_decoder_last_layers=unfreeze_decoder_layers)
    chk_before = pol.frozen_backbone_checksum()

    exp_params = [
        p
        for m in (pol.token_module, pol.action_prior_module)
        if m is not None
        for p in m.parameters()
        if p.requires_grad
    ]
    dec_params = [p for p in pol.base.parameters() if p.requires_grad]
    param_groups = [{"params": exp_params, "lr": lr}]
    if dec_params:
        param_groups.append({"params": dec_params, "lr": lr_decoder})
    all_trainable = [p for g in param_groups for p in g["params"]]
    trainable_params = sum(p.numel() for p in all_trainable)
    opt = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    warmup = min(200, max(1, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda st: (st + 1) / warmup
        if st < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min((st - warmup) / max(1, steps - warmup), 1.0))),
    )
    ema_shadow = [p.detach().float().clone() for p in all_trainable]

    pol.base.eval()
    if unfreeze_decoder_layers >= 1:
        pol.base.action_decoder.final_conv.train()
    if unfreeze_decoder_layers >= 2:
        pol.base.action_decoder.up_modules[-1].train()
    if pol.token_module is not None:
        pol.token_module.train()
    if pol.action_prior_module is not None:
        pol.action_prior_module.train()

    need_b = pol.token_module is not None
    need_ap = pol.action_prior_module is not None
    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    gate_params = [
        p
        for m in (pol.token_module, pol.action_prior_module)
        if m is not None
        for p in m.gate_mlp.parameters()
    ]

    step = 0
    pass_idx = 0
    while step < steps:
        pass_idx += 1
        order, demos, _ = bank.sample_epoch_schedule(pass_idx)
        n_batches = len(order) // batch_size
        for bi in range(n_batches):
            lo, hi = bi * batch_size, (bi + 1) * batch_size
            idx = order[lo:hi]
            batch = bank._gather_batch(
                bank.train_episodes[idx], bank.train_frames[idx], demos[lo:hi], include_query_clip=False
            )
            top_seg, top_sc = qc_ret.rerank_for_batch(
                h_q=batch["h_q"],
                demo_eps=demos[lo:hi],
                M_max=batch["h_mem"].shape[1],
                top_r=top_r,
                lambda_v=lambda_v,
                lambda_e=lambda_e,
            )
            exp_kw = exp_bank.gather_experience_tensors_from_indices(
                top_seg, top_sc, batch["mem_pad_mask"], need_b=need_b, need_v0=True, need_action_prior=need_ap
            )
            opt.zero_grad(set_to_none=True)
            in_coach = use_two_phase_coach and (step < coach_warmup_steps)
            if in_coach:
                with amp_ctx:
                    ld_full = pol.compute_loss(
                        h_q=batch["h_q"], h_mem=batch["h_mem"], b_mem=batch["b_mem"],
                        mem_pad_mask=batch["mem_pad_mask"], actions_10d=batch["actions_10d"],
                        no_memory=False, **exp_kw,
                    )
                (0.5 * ld_full["loss"]).backward()
                with amp_ctx:
                    ld_mo = pol.compute_loss(
                        h_q=batch["h_q"], h_mem=batch["h_mem"], b_mem=batch["b_mem"],
                        mem_pad_mask=batch["mem_pad_mask"], actions_10d=batch["actions_10d"],
                        no_demo=True, no_memory=False, **exp_kw,
                    )
                (0.5 * ld_mo["loss"]).backward()
                for gp in gate_params:
                    gp.grad = None
            else:
                with amp_ctx:
                    ld = pol.compute_loss(
                        h_q=batch["h_q"], h_mem=batch["h_mem"], b_mem=batch["b_mem"],
                        mem_pad_mask=batch["mem_pad_mask"], actions_10d=batch["actions_10d"],
                        no_memory=False, **exp_kw,
                    )
                ld["loss"].backward()
                if aux_mem_only_weight > 0.0:
                    saved_g = [gp.grad.clone() if gp.grad is not None else None for gp in gate_params]
                    with amp_ctx:
                        ld_mo = pol.compute_loss(
                            h_q=batch["h_q"], h_mem=batch["h_mem"], b_mem=batch["b_mem"],
                            mem_pad_mask=batch["mem_pad_mask"], actions_10d=batch["actions_10d"],
                            no_demo=True, no_memory=False, **exp_kw,
                        )
                    (float(aux_mem_only_weight) * ld_mo["loss"]).backward()
                    for gp, sg in zip(gate_params, saved_g):
                        gp.grad = sg
            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for sh, p in zip(ema_shadow, all_trainable):
                    sh.mul_(ema_decay).add_(p.detach().float(), alpha=1.0 - ema_decay)
            step += 1
            if step >= steps:
                break

    with torch.no_grad():
        for sh, p in zip(ema_shadow, all_trainable):
            p.data.copy_(sh.to(dtype=p.dtype))
    chk_after = pol.frozen_backbone_checksum()
    assert abs(chk_after - chk_before) < 1e-5

    pol.eval()
    qc_gatherer = qc_ret.make_gatherer(
        top_r=top_r, lambda_v=lambda_v, lambda_e=lambda_e, need_b=need_b, need_action_prior=need_ap
    )
    res, ps = evaluate_e28_readout(
        policy=pol,
        exp_bank=exp_bank,
        table_key="qc_e27",
        top_r=top_r,
        n_samples=n_val_eval,
        run_full_counterfactuals=True,
        custom_exp_gatherer=qc_gatherer,
    )
    res["run_key"] = run_key
    res["display_name"] = display_name
    res["kind"] = "e28_qc"
    res["exp_mode"] = exp_mode
    res["lambda_v"] = float(lambda_v)
    res["lambda_e"] = float(lambda_e)
    res["trainable_params"] = int(trainable_params)
    res["param_counts"] = param_counts
    res["backbone_frozen_verified"] = True
    res["uses_u95_actions"] = False
    res["uses_query_future_frames"] = False
    res["elapsed_sec"] = round(time.monotonic() - t0, 1)

    atomic_torch_save(
        {
            "experiment": "e28_qc_policy",
            "run_key": run_key,
            "exp_mode": exp_mode,
            "lambda_v": float(lambda_v),
            "lambda_e": float(lambda_e),
            "top_r": int(top_r),
            "backbone_frozen_verified": True,
            "uses_u95_actions": False,
            "uses_query_future_frames": False,
            "token_module": {k: v.detach().cpu() for k, v in pol.token_module.state_dict().items()}
            if pol.token_module is not None
            else None,
            "action_prior_module": {k: v.detach().cpu() for k, v in pol.action_prior_module.state_dict().items()}
            if pol.action_prior_module is not None
            else None,
            "val_metrics": res,
        },
        run_dir / "ema_final.pt",
    )
    _save_run_outputs(run_key, res, ps)
    cf = res["counterfactuals"]
    print(
        f"  [E28-QC] {run_key:<26s} | MSE4k={res['cross_mse10']:.6f} (1k={res['cross_mse10_1024']:.6f}) "
        f"| DemoOnly={res['demo_only_mse10']:.6f} | RandW={cf['wrong_mem_random_mse10']:.6f} "
        f"| memW={res['mem_attn_weight_pct']:5.1f}% gate={res['gate_val']:.3f} dCond={res['rel_cond_delta_pct']:5.2f}% "
        f"| {res['elapsed_sec']}s",
        flush=True,
    )
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diag-only", action="store_true")
    p.add_argument("--train-modes", nargs="*", default=["indep_tokens", "action_prior"])
    p.add_argument("--lambda-v", type=float, default=1.5)
    p.add_argument("--lambda-e", type=float, default=0.50)
    p.add_argument("--unfreeze-decoder-layers", type=int, default=0)
    p.add_argument("--steps", type=int, default=3600)
    p.add_argument("--n-val-eval", type=int, default=4096)
    p.add_argument("--skip-diag", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool_pl = build_or_load_e27_top32_pool(device=device, pool_k=32)

    base_b0, encoder, _ = load_e21_policy_from_ckpt(E24_B0_CKPT, device=device)
    base_b0.eval()
    base_b0_state = {
        "reader": copy.deepcopy({k: v.detach().cpu() for k, v in base_b0.reader.state_dict().items()}),
        "spatial_adapter": copy.deepcopy({k: v.detach().cpu() for k, v in base_b0.spatial_adapter.state_dict().items()}),
        "visual_skip_cond": copy.deepcopy({k: v.detach().cpu() for k, v in base_b0.visual_skip_cond.state_dict().items()}),
        "action_decoder": copy.deepcopy({k: v.detach().cpu() for k, v in base_b0.action_decoder.state_dict().items()}),
    }
    exp_bank = E28ExperienceBank(encoder=encoder, device=device, use_bf16=True)
    qc_ret = QueryConditionedRetriever(exp_bank=exp_bank, pool_payload=pool_pl, device=device, use_fp_exec=True)

    if not args.skip_diag:
        run_qc_retrieval_diagnostic(qc_ret=qc_ret, base_b0=base_b0, device=device, n_samples=args.n_val_eval)

    if not args.diag_only:
        suf = f"_u{args.unfreeze_decoder_layers}" if args.unfreeze_decoder_layers > 0 else ""
        for mode in args.train_modes:
            if mode == "indep_tokens":
                rk = f"e28_b_qc_tokens{suf}"
                dn = f"E28-B (QC): Query-Cond E27 (lv={args.lambda_v}, le={args.lambda_e}, u={args.unfreeze_decoder_layers}) | Indep Tokens"
            elif mode == "action_prior":
                rk = f"e28_c_qc_actprior{suf}"
                dn = f"E28-C (QC): Query-Cond E27 (lv={args.lambda_v}, le={args.lambda_e}, u={args.unfreeze_decoder_layers}) | Action Prior"
            else:
                raise ValueError(f"Unsupported mode={mode}")
            train_and_eval_qc_policy(
                run_key=rk,
                display_name=dn,
                exp_mode=mode,
                qc_ret=qc_ret,
                base_b0_state=base_b0_state,
                base_b0=base_b0,
                device=device,
                lambda_v=args.lambda_v,
                lambda_e=args.lambda_e,
                unfreeze_decoder_layers=args.unfreeze_decoder_layers,
                steps=args.steps,
                n_val_eval=args.n_val_eval,
            )


if __name__ == "__main__":
    main()
