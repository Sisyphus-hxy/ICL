"""E19 Pillar 1 Audit: Train & Evaluate Unified Frozen Diffusion Decoder on TRUE Post-VQ Quantized Codewords `b_q`.

Directly audits the critical evaluation discrepancy in E18's LAPA-VQ baseline:
  - In E18, `train_unified_decoder.py` loaded only `local_encoder` (continuous pre-VQ `b_t`),
    bypassing the discrete VQ bottleneck!
  - Here we freeze the COMPLETE `(local_encoder + pre_vq + vq + post_vq)` pipeline so the frozen
    diffusion decoder and ALL 6-axis E15 metrics operate on LAPA's TRUE discrete quantized latents `b_q`!
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e9 import DEFAULT_DENSE_CACHE_DIR, E5_CACHE_DIR, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, NUM_HEADS
from e9.stage1_local_model import E9Stage1LocalPolicy
from e12.eval_suite import ValClipCache, _action_metrics_dict, _effective_rank_stats, _ridge_fit_predict
from e13.exp1_training_free import _build_fixed_analogy_quadruples
from e13.exp2_action_baselines import _gather_future_actions
from e14.common import build_block_rms_features, build_seed_bundle, ddim_decode_fixed_noise, fit_predict_rbf_krr, fit_predict_scaled_ridge
from e16.video_relations import VideoMotionLocalBank
from e18.models import LAPAVQModel

from .models_e19 import LAPANSVQModel


class PostVQEncoderWrapper(nn.Module):
    """Drop-in replacement for `policy.local_encoder` returning TRUE discrete quantized codewords `b_q`."""

    def __init__(self, lapa_model: nn.Module):
        super().__init__()
        self.lapa = lapa_model
        for p in self.lapa.parameters():
            p.requires_grad_(False)
        self.lapa.eval()

    @torch.no_grad()
    def forward(self, clip_rgb: torch.Tensor, clip_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        self.lapa.eval()
        b_t = self.lapa.encode_local_behavior(clip_rgb, clip_pad_mask=clip_pad_mask)
        if isinstance(self.lapa, LAPAVQModel):
            b_q, _, _ = self.lapa.quantize_b(b_t.float())
        else:
            b_q, _ = self.lapa.quantize_b(b_t.float())
        return b_q.to(dtype=b_t.dtype)


def load_lapa_model_from_ckpt(ckpt_path: Path, device: torch.device) -> nn.Module:
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    variant = cfg.get("variant", "lapa_vq")
    k = int(cfg.get("vq_codebook_size", 256 if variant == "lapa_vq" else 16))
    d = int(cfg.get("vq_code_dim", 128))
    if variant == "lapa_nsvq":
        m: nn.Module = LAPANSVQModel(codebook_size=k, code_dim=d, fdm_hidden=1920)
    else:
        m = LAPAVQModel(codebook_size=k, code_dim=d, fdm_hidden=1920)
    m.load_state_dict(pl["model"], strict=True)
    return m.to(device).eval()


@torch.inference_mode()
def eval_postvq_6axis(policy: E9Stage1LocalPolicy, cache: ValClipCache, device: torch.device, model_key: str) -> Dict[str, Any]:
    """Full unified Fidelity + Tier-2 Editability + Probing + Zero-Leakage Visual ICL on TRUE `b_q`!"""
    from e5.actions import action_10d_to_7d
    N = len(cache.val_episodes)
    lat4 = np.zeros((N, 4, 768), dtype=np.float32)
    a10_all = np.zeros((N, 16, 10), dtype=np.float32)
    hq_all = np.zeros((N, 2, 768), dtype=np.float32)
    is_tail = (cache.val_frames + 16) > cache.ep_lengths_np[cache.val_episodes]
    for s in range(0, N, 512):
        e = min(s + 512, N)
        cr, cm, a10, _ = cache.gather(cache.val_episodes[s:e], cache.val_frames[s:e])
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            bq = policy.local_encoder(cr.to(device, dtype=torch.float32), clip_pad_mask=cm.to(device))
        lat4[s:e] = bq.float().cpu().numpy()
        a10_all[s:e] = a10.cpu().numpy()
        hq_all[s:e] = cr[:, 0].cpu().numpy()

    lat_flat = lat4.reshape(N, -1)
    a7_all = action_10d_to_7d(a10_all)
    nt = np.flatnonzero(~is_tail)

    # 1. Fidelity (uniform 1024 non-tail + full 5799 non-tail)
    rng = np.random.default_rng(42 + 101)
    sel1024 = np.sort(rng.choice(nt, size=min(1024, len(nt)), replace=False))
    p1024 = ddim_decode_fixed_noise(policy, [lat_flat[sel1024]], device, seed=12345, batch_size=512)[0]
    m1024 = _action_metrics_dict(p1024, a10_all[sel1024])
    p5799 = ddim_decode_fixed_noise(policy, [lat_flat[nt]], device, seed=12345, batch_size=512)[0]
    m5799 = _action_metrics_dict(p5799, a10_all[nt])

    # 2. Tier-2 Editability (full & op-only)
    encoded = {
        "latents": lat4,
        "latents_flat": lat_flat,
        "actions_10d": a10_all,
        "actions_7d": a7_all,
        "h_queries": hq_all,
        "is_tail": is_tail,
    }
    quads = _build_fixed_analogy_quadruples(cache, encoded, device, seed=42)
    A1, A2, B1, B2 = quads["tier2"]
    gt_B2 = a10_all[B2]
    z_full_ar = (lat4[B1] + (lat4[A2] - lat4[A1])).reshape(len(B1), -1)
    z_op_ar = lat4[B1].copy()
    z_op_ar[:, :, :384] = lat4[B1, :, :384] + (lat4[A2, :, :384] - lat4[A1, :, :384])
    p_ora, p_bas, p_ful, p_op = ddim_decode_fixed_noise(
        policy, [lat_flat[B2], lat_flat[B1], z_full_ar, z_op_ar.reshape(len(B1), -1)], device, seed=12345, batch_size=512
    )
    mo = _action_metrics_dict(p_ora, gt_B2)["action10_mse"]
    mb = _action_metrics_dict(p_bas, gt_B2)["action10_mse"]
    mf = _action_metrics_dict(p_ful, gt_B2)["action10_mse"]
    mp = _action_metrics_dict(p_op, gt_B2)["action10_mse"]
    tier2_arr = (mb - mf) / max(mb - mo, 1e-9)
    op_arr = (mb - mp) / max(mb - mo, 1e-9)

    # 3. 3-seed Linear Probe R^2(z_q -> a7) & Fut R^2 & erank
    fut_a10, fut_valid = _gather_future_actions(cache, horizon_offset=16)
    fut_a7 = action_10d_to_7d(fut_a10).reshape(N, -1)
    a7_f = a7_all.reshape(N, -1)
    unique_t = np.unique(cache.val_task_ids[nt])
    r2_a7_l, r2_fut_l = [], []
    for sd in (42, 123, 777):
        r = np.random.default_rng(sd + 1501)
        perm = r.permutation(unique_t)
        tr_t = set(perm[: int(0.7 * len(perm))].tolist())
        tri = nt[np.array([int(t) in tr_t for t in cache.val_task_ids[nt]])]
        tei = nt[np.array([int(t) not in tr_t for t in cache.val_task_ids[nt]])]
        pr, _ = _ridge_fit_predict(lat_flat[tri], a7_f[tri], lat_flat[tei], device=device)
        va = float(((a7_f[tei] - a7_f[tei].mean(0, keepdims=True)) ** 2).mean())
        r2_a7_l.append(float(1.0 - np.mean((pr - a7_f[tei]) ** 2) / max(va, 1e-12)))

        tri_f = tri[fut_valid[tri]]
        tei_f = tei[fut_valid[tei]]
        prf, _ = _ridge_fit_predict(lat_flat[tri_f], fut_a7[tri_f], lat_flat[tei_f], device=device)
        vf = float(((fut_a7[tei_f] - fut_a7[tei_f].mean(0, keepdims=True)) ** 2).mean())
        r2_fut_l.append(float(1.0 - np.mean((prf - fut_a7[tei_f]) ** 2) / max(vf, 1e-12)))

    er = _effective_rank_stats(lat_flat[nt[:2048]], device=device)["erank_energy"]

    # 4. 3-seed Zero-Leakage Visual ICL (rel_progress & visual_knn, Lin4k & RBF4k)
    icl_res: Dict[str, float] = {}
    policies = {model_key: policy}
    for mm in ("rel_progress", "visual_knn"):
        lin_l, rbf_l, r2z_l = [], [], []
        for sd in (42, 123, 777):
            bundle = build_seed_bundle(cache, policies, match_mode=mm, seed=sd, device=device, n_train_pairs=4000)
            obs, acts, lats = bundle["obs"], bundle["acts"], bundle["latents"][model_key]
            X_tr, X_ev = build_block_rms_features(
                [obs["train"]["dh"], obs["train"]["h_q"], lats["train"]["d"]],
                [[obs["test_unseen"]["dh"]], [obs["test_unseen"]["h_q"]], [lats["test_unseen"]["d"]]],
            )
            Y_tr = lats["train"]["q"]
            Y_te = lats["test_unseen"]["q"]
            gt_u = acts["test_unseen"]["q"]
            p_lin = fit_predict_scaled_ridge(X_tr, Y_tr, X_ev, device)[0][0]
            p_rbf = fit_predict_rbf_krr(X_tr, Y_tr, X_ev, device)[0][0]
            vz = float(((Y_te - Y_te.mean(0, keepdims=True)) ** 2).mean())
            r2z_l.append(float(1.0 - np.mean((p_rbf - Y_te) ** 2) / max(vz, 1e-12)))
            a_lin, a_rbf = ddim_decode_fixed_noise(policy, [p_lin, p_rbf], device, seed=12345, batch_size=512)
            lin_l.append(float(_action_metrics_dict(a_lin, gt_u)["action10_mse"]))
            rbf_l.append(float(_action_metrics_dict(a_rbf, gt_u)["action10_mse"]))
        icl_res[f"{mm}_lin4k"] = float(np.mean(lin_l))
        icl_res[f"{mm}_rbf4k"] = float(np.mean(rbf_l))
        icl_res[f"{mm}_r2_z"] = float(np.mean(r2z_l))

    return {
        "model_key": model_key,
        "fid_1024_mse10": float(m1024["action10_mse"]),
        "fid_5799_mse10": float(m5799["action10_mse"]),
        "fid_5799_mae7": float(m5799["action7_mae"]),
        "fid_5799_grip": float(m5799["grip_sign_acc"]),
        "tier2_arr": float(tier2_arr),
        "op_edit_arr": float(op_arr),
        "r2_z_to_a7": float(np.mean(r2_a7_l)),
        "fut_r2": float(np.mean(r2_fut_l)),
        "erank": float(er),
        **icl_res,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--lapa-ckpt", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--total-steps", type=int, default=10728)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    bank = VideoMotionLocalBank(
        e5_cache_dir=E5_CACHE_DIR,
        dense_cache_dir=DEFAULT_DENSE_CACHE_DIR,
        motion_cache_dir=None,
        device=device,
        resident_on_device=True,
        seed=args.seed,
    )
    lapa = load_lapa_model_from_ckpt(args.lapa_ckpt, device)
    policy = E9Stage1LocalPolicy(
        embed_dim=EMBED_DIM,
        window_len=LOCAL_WINDOW_LEN,
        num_behavior_tokens=NUM_BEHAVIOR_TOKENS,
        encoder_layers=6,
        encoder_heads=NUM_HEADS,
        encoder_ffn_dim=4 * EMBED_DIM,
        dropout=0.1,
        action_normalizer=bank.action_normalizer,
    ).to(device)
    policy.local_encoder = PostVQEncoderWrapper(lapa).to(device)
    dec_params = [p for p in policy.action_decoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(dec_params, lr=args.lr, betas=(0.95, 0.999), weight_decay=1e-5)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * args.total_steps)), args.total_steps)
    ema = EMAModel(dec_params, decay=0.999, min_decay=0.0, update_after_step=0, foreach=True).to(device)

    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)

    def _inf() -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        ep = 1
        while True:
            yield from bank.iter_train_batches(ep, args.batch_size)
            ep += 1

    biter = _inf()
    t0 = time.monotonic()
    for step in range(1, args.total_steps + 1):
        policy.action_decoder.train()
        cr, cm, a10 = next(biter)
        opt.zero_grad(set_to_none=True)
        with amp_ctx:
            with torch.no_grad():
                b_q = policy.encode_local_behavior(cr, clip_pad_mask=cm)
            loss = policy.diffusion_loss_from_z_self(b_q, a10).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dec_params, 1.0)
        opt.step()
        sched.step()
        ema.step(dec_params)
        if step % 2000 == 0 or step == args.total_steps:
            print(f"[PostVQ Dec:{args.run_name} {step:5d}/{args.total_steps}] loss={loss.item():.5f} ({time.monotonic()-t0:.1f}s)", flush=True)

    ema.copy_to(dec_params)
    policy.eval()
    atomic_torch_save({"action_decoder": {k: v.cpu() for k, v in policy.action_decoder.state_dict().items()}, "lapa_ckpt": str(args.lapa_ckpt)}, args.output_dir / "postvq_dec_last_ema.pt")

    cache = ValClipCache(seed=42)
    res = eval_postvq_6axis(policy, cache, device, args.run_name)
    atomic_write_json(res, args.output_dir / "eval_postvq_6axis.json")
    print(f"[PostVQ Eval:{args.run_name}] {json.dumps(res, indent=2)}", flush=True)


if __name__ == "__main__":
    import json
    main()
