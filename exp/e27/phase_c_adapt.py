"""E27 Phase C.2 — Controlled Reader-Only & `aug_key_emb` Adaptation (Policy Backbone Frozen).

Tests whether lightweight Reader adaptation unlocks policy readout gains from E27
fine-grained reranking while keeping the entire Policy backbone (`spatial_adapter`,
`visual_skip_cond`, `action_decoder` = 138.36M params) STRICTLY FROZEN:
  1. Independent Top-K Tokens (`R=4`) without averaging distinct behavioral modes
  2. Within-slot Compatibility Score Attention Prior (`prior_beta * norm_score`) +
     learnable mass-balance offset (`aug_logit_offset`, init `-log(R)`) + `rank_emb`
  3. Matched-budget adaptation strictly on the 5% S5 labeled split (`s5_oracle_task_k8.pt`,
     ZERO U95 GT actions, ZERO Val training).

8 Controlled Conditions (cleanly isolating Reranker Gain vs Reader Adaptation Gain vs
Attention Prior vs Independent Top-K Tokens):
  1. `adapt_augemb_g2_top4`       : `aug_key_emb` + prior + rank_emb ONLY (~3.8K params), G2 Indep Top-4
  2. `adapt_augemb_e27_top4`      : `aug_key_emb` + prior + rank_emb ONLY (~3.8K params), E27 Indep Top-4
  3. `adapt_reader_no_aug`        : `reader` ONLY (~17.7M), No-Aug control (backbone frozen)
  4. `adapt_reader_g2_top1`       : `reader` + `aug_key_emb` ONLY, G2 Top-1
  5. `adapt_reader_e27_top1`      : `reader` + `aug_key_emb` ONLY, E27 Top-1
  6. `adapt_reader_g2_top4_prior` : `reader` + `aug_key_emb` + prior + rank_emb, G2 Indep Top-4 + Prior
  7. `adapt_reader_e27_top4_prior`: `reader` + `aug_key_emb` + prior + rank_emb, E27 Indep Top-4 + Prior
  8. `adapt_reader_e27_top4_noprior`: Ablation: E27 Indep Top-4 with `prior_beta = 0` frozen
"""

from __future__ import annotations

import copy
import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e20.policy import compute_fair_alignment_loss
from e24.phase_b_policy import E24PhaseBPolicy
from e24.phase_b_server import load_phase_b_policy_from_ckpt
from e24.train_phase_b import E24PhaseBTransferBank
from e25.phase_b_eval import _paired_bootstrap_diff

from . import (
    DEFAULT_SEED,
    E24_PHASE_B_DIR,
    E24_TABLES_DIR,
    E27_PHASE_C_DIR,
    E27_TABLES_DIR,
    EMBED_DIM,
)
from .phase_c_frozen import (
    _load_lookup_and_scores,
    evaluate_readout_condition,
    predict_latent_flexible_aug,
)


@dataclass(frozen=True)
class ReaderAdaptSpec:
    run_key: str
    display_name: str
    table_key: Optional[str]     # None | "g2_zop_cos" | "e27_full"
    aug_mode: str                # "none" | "top1" | "indep_k"
    top_r: int = 1
    tune_reader: bool = True
    use_prior: bool = True
    steps: int = 2400
    batch_size: int = 128
    lr_reader: float = 4e-5
    lr_aux: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = DEFAULT_SEED


ADAPT_SPECS: Tuple[ReaderAdaptSpec, ...] = (
    ReaderAdaptSpec(
        run_key="adapt_augemb_g2_top4",
        display_name="AugEmb+Prior Only (3.8K): G2 Indep Top-4",
        table_key="g2_zop_cos",
        aug_mode="indep_k",
        top_r=4,
        tune_reader=False,
        use_prior=True,
    ),
    ReaderAdaptSpec(
        run_key="adapt_augemb_e27_top4",
        display_name="AugEmb+Prior Only (3.8K): E27 Indep Top-4",
        table_key="e27_full",
        aug_mode="indep_k",
        top_r=4,
        tune_reader=False,
        use_prior=True,
    ),
    ReaderAdaptSpec(
        run_key="adapt_reader_no_aug",
        display_name="Reader-Only Adapt: No-Aug Control",
        table_key=None,
        aug_mode="none",
        top_r=0,
        tune_reader=True,
        use_prior=False,
    ),
    ReaderAdaptSpec(
        run_key="adapt_reader_g2_top1",
        display_name="Reader-Only Adapt: G2 Top-1",
        table_key="g2_zop_cos",
        aug_mode="top1",
        top_r=1,
        tune_reader=True,
        use_prior=False,
    ),
    ReaderAdaptSpec(
        run_key="adapt_reader_e27_top1",
        display_name="Reader-Only Adapt: E27 Top-1",
        table_key="e27_full",
        aug_mode="top1",
        top_r=1,
        tune_reader=True,
        use_prior=False,
    ),
    ReaderAdaptSpec(
        run_key="adapt_reader_g2_top4_prior",
        display_name="Reader-Only Adapt: G2 Indep Top-4 + Prior",
        table_key="g2_zop_cos",
        aug_mode="indep_k",
        top_r=4,
        tune_reader=True,
        use_prior=True,
    ),
    ReaderAdaptSpec(
        run_key="adapt_reader_e27_top4_prior",
        display_name="Reader-Only Adapt: E27 Indep Top-4 + Prior",
        table_key="e27_full",
        aug_mode="indep_k",
        top_r=4,
        tune_reader=True,
        use_prior=True,
    ),
    ReaderAdaptSpec(
        run_key="adapt_reader_e27_top4_noprior",
        display_name="Reader-Only Adapt: E27 Indep Top-4 (No Prior)",
        table_key="e27_full",
        aug_mode="indep_k",
        top_r=4,
        tune_reader=True,
        use_prior=False,
    ),
)


class AuxPriorParams(nn.Module):
    """Minimal auxiliary readout parameters: `rank_emb`, `prior_beta`, `aug_logit_offset`."""

    def __init__(self, top_r: int, use_prior: bool):
        super().__init__()
        self.top_r = int(top_r)
        self.use_prior = bool(use_prior)
        if self.top_r > 1:
            self.rank_emb = nn.Parameter(torch.zeros(1, 1, self.top_r, 1, EMBED_DIM))
            self.aug_logit_offset = nn.Parameter(torch.tensor(-math.log(float(self.top_r)), dtype=torch.float32))
        else:
            self.register_parameter("rank_emb", None)
            self.aug_logit_offset = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        if self.use_prior and self.top_r > 1:
            self.prior_beta = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        else:
            self.register_buffer("prior_beta", torch.tensor(0.0, dtype=torch.float32))


def _backbone_checksum(policy: E24PhaseBPolicy) -> float:
    s = 0.0
    for mod in (policy.spatial_adapter, policy.visual_skip_cond, policy.action_decoder):
        if mod is not None:
            for p in mod.parameters():
                s += float(p.detach().float().abs().sum().item())
    return s


def _train_single_adapted_reader(
    spec: ReaderAdaptSpec,
    *,
    base_state: Dict[str, Any],
    policy: E24PhaseBPolicy,
    encoder: torch.nn.Module,
    bank: E24PhaseBTransferBank,
    seg_lookup: Optional[torch.Tensor],
    sc_lookup: Optional[torch.Tensor],
    device: torch.device,
    n_val_eval: int = 4096,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t0 = time.monotonic()
    seed_everything(spec.seed)
    run_dir = E27_PHASE_C_DIR / "adapted" / spec.run_key
    run_dir.mkdir(parents=True, exist_ok=True)

    # Restore exact frozen E24-B1 checkpoint weights before every run
    policy.reader.load_state_dict(base_state["reader"], strict=True)
    policy.aug_key_emb.data.copy_(base_state["aug_key_emb"].to(device))
    if policy.spatial_adapter is not None:
        policy.spatial_adapter.load_state_dict(base_state["spatial_adapter"], strict=True)
    if policy.visual_skip_cond is not None:
        policy.visual_skip_cond.load_state_dict(base_state["visual_skip_cond"], strict=True)
    policy.action_decoder.load_state_dict(base_state["action_decoder"], strict=True)

    # STRICTLY FREEZE Policy backbone (spatial_adapter, visual_skip_cond, action_decoder)
    for p in policy.parameters():
        p.requires_grad_(False)
    bb_sum_before = _backbone_checksum(policy)

    aux_mod = AuxPriorParams(spec.top_r, spec.use_prior).to(device)
    param_groups: List[Dict[str, Any]] = []
    if spec.tune_reader:
        for p in policy.reader.parameters():
            p.requires_grad_(True)
        param_groups.append({"params": list(policy.reader.parameters()), "lr": spec.lr_reader})
    if spec.aug_mode != "none":
        policy.aug_key_emb.requires_grad_(True)
        aux_params = [policy.aug_key_emb] + [p for p in aux_mod.parameters() if p.requires_grad]
        param_groups.append({"params": aux_params, "lr": spec.lr_aux})

    trainable_params = sum(p.numel() for g in param_groups for p in g["params"])
    opt = torch.optim.AdamW(param_groups, weight_decay=spec.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=spec.steps, eta_min=1e-6)
    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16)

    # Keep backbone modules in eval mode (no dropout noise inside frozen backbone)
    policy.eval()
    if spec.tune_reader:
        policy.reader.train()
    aux_mod.train()

    # S5-only fixed-step training loop (ZERO U95 GT actions, ZERO Val training!)
    step = 0
    pass_idx = 0
    act_loss_ema = 0.0
    aln_loss_ema = 0.0
    while step < spec.steps:
        pass_idx += 1
        order, demos, _ = bank.sample_epoch_schedule(pass_idx)
        n = len(order)
        n_batches = n // spec.batch_size
        for b_i in range(n_batches):
            lo = b_i * spec.batch_size
            hi = lo + spec.batch_size
            idx = order[lo:hi]
            q_eps = bank.train_episodes[idx]
            q_frs = bank.train_frames[idx]
            d_eps = demos[lo:hi]
            batch = bank._gather_batch(q_eps, q_frs, d_eps, include_query_clip=False)
            idx_t = torch.from_numpy(idx.astype(np.int64)).to(device, non_blocking=True)
            z_self = bank.train_z_self[idx_t]

            # Gather multi-token auxiliary clips on GPU
            if spec.aug_mode == "none" or seg_lookup is None:
                b_aug_m = None
                sc_m = None
            else:
                d_ep_t = torch.from_numpy(d_eps.astype(np.int64)).to(device, non_blocking=True)
                d_lens = bank.mem_lengths[d_ep_t]
                d_offs = bank.mem_offsets[d_ep_t]
                M_max = batch["h_mem"].shape[1]
                pos = torch.arange(M_max, device=device, dtype=torch.long)[None, :]
                safe_pos = torch.minimum(pos, (d_lens - 1)[:, None])
                mem_idx = d_offs[:, None] + safe_pos
                if spec.aug_mode == "top1":
                    idx_a = seg_lookup[mem_idx, 0:1]
                    sc_m = sc_lookup[mem_idx, 0:1] if sc_lookup is not None else None
                else:
                    idx_a = seg_lookup[mem_idx, : spec.top_r]
                    sc_m = sc_lookup[mem_idx, : spec.top_r] if sc_lookup is not None else None
                b_aug_m = bank.mem_b[idx_a].float()
                b_aug_m = b_aug_m.masked_fill(batch["mem_pad_mask"][:, :, None, None, None], 0.0)

            with amp_ctx:
                lat = predict_latent_flexible_aug(
                    policy,
                    h_q=batch["h_q"],
                    h_mem=batch["h_mem"],
                    b_mem=batch["b_mem"],
                    mem_pad_mask=batch["mem_pad_mask"],
                    b_aug_multi=b_aug_m,
                    aug_scores=sc_m,
                    prior_beta=aux_mod.prior_beta,
                    aug_logit_offset=aux_mod.aug_logit_offset,
                    rank_emb=aux_mod.rank_emb,
                    apply_adapter=True,
                )
                act_loss = policy.diffusion_loss(lat["z_hat_norm"], batch["h_q"], batch["actions_10d"]).mean()
                z_self_n = policy.normalize_z(z_self.detach())
                aln = compute_fair_alignment_loss(lat["z_hat_norm"], z_self_n)
                loss = act_loss + policy.lambda_align * aln["align_loss"]

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in param_groups for p in g["params"]], 1.0)
            opt.step()
            sched.step()

            step += 1
            act_loss_ema = 0.98 * act_loss_ema + 0.02 * float(act_loss.item()) if step > 1 else float(act_loss.item())
            aln_loss_ema = 0.98 * aln_loss_ema + 0.02 * float(aln["align_loss"].item()) if step > 1 else float(aln["align_loss"].item())
            if step >= spec.steps:
                break

    # Verify Policy backbone remained 100.000% bitwise frozen!
    bb_sum_after = _backbone_checksum(policy)
    assert abs(bb_sum_after - bb_sum_before) < 1e-6, (
        f"FROZEN BACKBONE INVARIANT VIOLATED: before={bb_sum_before}, after={bb_sum_after}"
    )

    # Evaluate final fixed-step adapted Reader on independent Val (n=4096, deterministic DDIM)
    policy.eval()
    aux_mod.eval()
    res, ps = evaluate_readout_condition(
        policy=policy,
        encoder=encoder,
        bank=bank,
        seg_lookup=seg_lookup,
        sc_lookup=sc_lookup,
        aug_mode=spec.aug_mode,
        top_r=spec.top_r,
        prior_beta=float(aux_mod.prior_beta.detach().item()),
        aug_logit_offset=float(aux_mod.aug_logit_offset.detach().item()),
        rank_emb=aux_mod.rank_emb.detach() if aux_mod.rank_emb is not None else None,
        n_samples=n_val_eval,
        eval_wrong_and_nodemo=True,
    )
    res["display_name"] = spec.display_name
    res["trainable_params"] = int(trainable_params)
    res["learned_prior_beta"] = round(float(aux_mod.prior_beta.detach().item()), 4)
    res["learned_aug_logit_offset"] = round(float(aux_mod.aug_logit_offset.detach().item()), 4)
    res["final_train_act_loss_ema"] = round(act_loss_ema, 5)
    res["final_train_aln_loss_ema"] = round(aln_loss_ema, 5)
    res["backbone_frozen_verified"] = True
    res["elapsed_sec"] = round(time.monotonic() - t0, 1)

    # Save lightweight adapted Reader weights
    atomic_torch_save(
        {
            "experiment": "e27_phase_c2_reader_adapt",
            "spec": asdict(spec),
            "trainable_params": int(trainable_params),
            "backbone_frozen_verified": True,
            "reader": {k: v.detach().cpu() for k, v in policy.reader.state_dict().items()},
            "aug_key_emb": policy.aug_key_emb.detach().cpu(),
            "aux_mod": {k: v.detach().cpu() for k, v in aux_mod.state_dict().items()},
            "val_metrics": res,
        },
        run_dir / "adapted_reader.pt",
    )

    print(
        f"  {spec.run_key:<30s} ({trainable_params/1e3:7.1f}K) | MSE10(4k)={res['cross_mse10']:.6f} "
        f"(1k={res['cross_mse10_1024']:.6f}) | Grip={res['cross_grip_acc_pct']:.2f}% | aug_w={res['aug_attn_mass_pct']:.2f}% "
        f"| z_c={res['z_c_align_cos']:.4f} z_hat={res['z_hat_align_cos']:.4f} "
        f"| beta={res['learned_prior_beta']:+.3f} off={res['learned_aug_logit_offset']:+.3f} | {res['elapsed_sec']}s",
        flush=True,
    )
    return res, ps


def run_phase_c_reader_adapt(
    device: torch.device = torch.device("cuda"),
    n_val_eval: int = 4096,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    E27_PHASE_C_DIR.mkdir(parents=True, exist_ok=True)

    b1_ckpt = E24_PHASE_B_DIR / "policies" / "B1_local_beh_aug" / "seed42" / "best.pt"
    policy, encoder, _ = load_phase_b_policy_from_ckpt(b1_ckpt, device=device)
    base_state = {
        "reader": copy.deepcopy({k: v.detach().cpu() for k, v in policy.reader.state_dict().items()}),
        "aug_key_emb": policy.aug_key_emb.detach().cpu().clone(),
        "spatial_adapter": copy.deepcopy({k: v.detach().cpu() for k, v in policy.spatial_adapter.state_dict().items()}),
        "visual_skip_cond": copy.deepcopy({k: v.detach().cpu() for k, v in policy.visual_skip_cond.state_dict().items()}),
        "action_decoder": copy.deepcopy({k: v.detach().cpu() for k, v in policy.action_decoder.state_dict().items()}),
    }

    bank = E24PhaseBTransferBank(
        encoder=encoder,
        donor_table_path=E24_TABLES_DIR / "s5_oracle_task_k8.pt",
        clip_table_path=E24_PHASE_B_DIR / "tables" / "b1_local_beh_aug_top8.pt",
        device=device,
        use_bf16=True,
    )

    tables = {
        "g2_zop_cos": _load_lookup_and_scores(E27_TABLES_DIR / "g2_zop_cos_top8.pt", bank, device),
        "e27_full": _load_lookup_and_scores(E27_TABLES_DIR / "e27_full_top8.pt", bank, device),
    }

    # Also evaluate exact Frozen B1 baseline (`g2_cos_top1`) in the same process for exact paired bootstrap
    frozen_g2_res, frozen_g2_ps = evaluate_readout_condition(
        policy=policy,
        encoder=encoder,
        bank=bank,
        seg_lookup=tables["g2_zop_cos"][0],
        sc_lookup=tables["g2_zop_cos"][1],
        aug_mode="top1",
        top_r=1,
        n_samples=n_val_eval,
        eval_wrong_and_nodemo=True,
    )

    summaries: Dict[str, Any] = {"frozen_b1_g2_top1": frozen_g2_res}
    per_sample: Dict[str, Dict[str, np.ndarray]] = {"frozen_b1_g2_top1": frozen_g2_ps}

    print(f"\n=== [E27 Phase C.2] Reader-Only & AugEmb Adaptation (Backbone Frozen, S5 5% Only, Val n={n_val_eval}) ===", flush=True)
    for spec in ADAPT_SPECS:
        seg_l, sc_l = tables[spec.table_key] if spec.table_key is not None else (None, None)
        res, ps = _train_single_adapted_reader(
            spec,
            base_state=base_state,
            policy=policy,
            encoder=encoder,
            bank=bank,
            seg_lookup=seg_l,
            sc_lookup=sc_l,
            device=device,
            n_val_eval=n_val_eval,
        )
        summaries[spec.run_key] = res
        per_sample[spec.run_key] = ps

    # Paired bootstrap contrasts separating Reader Adaptation Gain, Reranker Gain, Top-K Tokens, and Prior
    contrasts = [
        ("augemb_e27_vs_g2_top4", "adapt_augemb_g2_top4", "adapt_augemb_e27_top4"),
        ("augemb_e27_vs_frozen_g2", "frozen_b1_g2_top1", "adapt_augemb_e27_top4"),
        ("reader_e27_top1_vs_g2_top1", "adapt_reader_g2_top1", "adapt_reader_e27_top1"),
        ("reader_e27_top4p_vs_g2_top4p", "adapt_reader_g2_top4_prior", "adapt_reader_e27_top4_prior"),
        ("reader_e27_top4p_vs_e27_top1", "adapt_reader_e27_top1", "adapt_reader_e27_top4_prior"),
        ("reader_e27_top4p_vs_noprior", "adapt_reader_e27_top4_noprior", "adapt_reader_e27_top4_prior"),
        ("reader_e27_top4p_vs_no_aug", "adapt_reader_no_aug", "adapt_reader_e27_top4_prior"),
        ("reader_g2_top4p_vs_no_aug", "adapt_reader_no_aug", "adapt_reader_g2_top4_prior"),
        ("reader_e27_top4p_vs_frozen_g2", "frozen_b1_g2_top1", "adapt_reader_e27_top4_prior"),
        ("reader_g2_top1_vs_frozen_g2", "frozen_b1_g2_top1", "adapt_reader_g2_top1"),
    ]
    boot: Dict[str, Any] = {}
    print("\n=== [E27 Phase C.2] Adapted Reader Paired Bootstrap Contrasts (Val n=4096) ===", flush=True)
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
        "experiment": "e27_phase_c2_reader_adapt",
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "n_val_eval": int(n_val_eval),
        "runs": summaries,
        "paired_bootstrap": boot,
    }
    out_json = E27_PHASE_C_DIR / "phase_c2_reader_adapt.json"
    atomic_write_json(out_payload, out_json)

    csv_path = E27_PHASE_C_DIR / "phase_c2_adapt_summary.csv"
    cols = [
        "run_key",
        "display_name",
        "trainable_params",
        "cross_mse10",
        "cross_mse10_1024",
        "cross_grip_acc_pct",
        "aug_attn_mass_pct",
        "z_c_align_cos",
        "z_hat_align_cos",
        "wrong_demo_ratio",
        "no_demo_ratio",
        "learned_prior_beta",
        "learned_aug_logit_offset",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for rk, res in summaries.items():
            w.writerow({"run_key": rk, **{c: res.get(c, "") for c in cols[1:]}})

    print(f"\n[E27 Phase C.2] Finished in {out_payload['elapsed_sec']}s -> {out_json}", flush=True)
    return out_payload


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_phase_c_reader_adapt(device=dev, n_val_eval=4096)
