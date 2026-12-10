#!/usr/bin/env python3
"""Experiment 2 Diagnostic: Per-Horizon Cross-Demo Utility & Cross-Skill Boundary Leakage Probe.

Evaluates any list of frozen WholeVid encoders (`LocalBehaviorEncoder + AntiCausalTrajectoryEncoder`) on:
  1. LIBERO Spatial Combination Unseen-10 Zero-Shot X-Ray (`Pick->A`, `Pick->B_leak`, `Trans->B`, `Trans->A_leak`, `Place->B`, `Place->A_leak`).
  2. LIBERO Goal Chain 2-Step Zero-Shot Cross-Skill Boundary Leakage Probe (`700` 2-step val eps across `140` tasks):
     measures Skill-1 fidelity, forward `Step1 -> Step2` boundary leakage at early/mid Skill-1,
     `cos(same_s1, diff_s2)` vs `cos(diff_s1, same_s2)` margin, and anti-causal `Step2 -> Step1` leak.
  3. Per-Horizon (`k = 0, 1, 2, 3, 4`, i.e. +0..+64 frames ahead) Cross-Demo Utility:
     fits a frozen-encoder forward-dynamics probe `(v0_{m+k}, h_op[m], k) -> dv_{m+k}` on train fold
     and evaluates strictly cross-episode (`ep_j != ep_i`) donor utility on held-out validation episodes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_EXP = Path("/data2/huangxiangyun/project/icl/exp")
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e20 import BEHAVIOR_STRIDE, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS
from e34 import E5_CACHE_DIR, E9_DENSE_CACHE_DIR, E30_COMBO_CACHE_DIR, OP_DIM
from e42.wholevid_encoder import WholeVidBehaviorEncoder, load_wholevid_encoder


@torch.no_grad()
def encode_episodes_wholevid(
    enc: WholeVidBehaviorEncoder,
    ep_indices: List[int],
    ff: np.ndarray,
    fo: np.ndarray,
    el: np.ndarray,
    device: torch.device,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """Encode episodes into per-episode `(z_op_norm [M, 1536], v0 [M, 2, 768], dv [M, 2, 768])` on CPU."""
    clip_offs = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)
    z_list, v0_list, dv_list = [], [], []
    for ei in ep_indices:
        T = int(el[ei])
        off = int(fo[ei])
        sts = np.arange(0, T, BEHAVIOR_STRIDE, dtype=np.int64)
        fr = sts[:, None] + clip_offs[None, :]
        pad = fr >= T
        fr_s = np.minimum(fr, T - 1)
        clips_np = np.array(ff[(off + fr_s).reshape(-1)], dtype=np.float32).reshape(len(sts), LOCAL_WINDOW_LEN, 2, EMBED_DIM)
        clips_t = torch.from_numpy(clips_np).to(device)
        pad_t = torch.from_numpy(pad).to(device)
        clips_t = clips_t.masked_fill(pad_t[:, :, None, None], 0.0)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b_loc = enc.local_encoder(clips_t, clip_pad_mask=pad_t)
            b_traj = enc.traj_encoder(b_loc.unsqueeze(0)).squeeze(0)
        z_op = b_traj[:, :, :OP_DIM].float().reshape(len(sts), -1).cpu()
        v0 = clips_t[:, 0].float().cpu()
        last_idx = (~pad_t).sum(dim=1).clamp_min(1) - 1
        vend = clips_t[torch.arange(len(sts), device=device), last_idx].float().cpu()
        z_list.append(z_op)
        v0_list.append(v0)
        dv_list.append(vend - v0)
    return z_list, v0_list, dv_list


@torch.no_grad()
def eval_combo_xray_extended(enc: WholeVidBehaviorEncoder, device: torch.device) -> Dict[str, float]:
    eps = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())
    ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy")
    el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy")

    def parse_ab(t: str) -> Tuple[str, str]:
        a, b = t.split("_and_place_it_")
        return a.replace("pick_up_the_black_bowl_", ""), b

    phases = [("pick", 0.20), ("trans", 0.52), ("place", 0.78)]

    def enc_fold(fold: str):
        idxs = [i for i, e in enumerate(eps) if e["fold"] == fold]
        z_l, _, _ = encode_episodes_wholevid(enc, idxs, ff, fo, el, device)
        out_z = {pn: [] for pn, _ in phases}
        a_l, b_l = [], []
        for ei, z in zip(idxs, z_l):
            a, b = parse_ab(eps[ei]["task"])
            a_l.append(a)
            b_l.append(b)
            zn = F.normalize(z, dim=-1)
            M = len(zn)
            for pn, frac in phases:
                m_idx = min(max(0, int(round(frac * (M - 1)))), M - 1)
                out_z[pn].append(zn[m_idx])
        for pn, _ in phases:
            out_z[pn] = torch.stack(out_z[pn], dim=0)
        return out_z, a_l, b_l

    vz, va, vb = enc_fold("val")
    tz, ta, tb = enc_fold("test")
    res: Dict[str, float] = {}
    for pn, _ in phases:
        sim = tz[pn] @ vz[pn].T
        top1 = sim.argmax(dim=-1).numpy()
        top5 = sim.topk(5, dim=-1).indices.numpy()
        if pn == "pick":
            res["pick_a_at1"] = round(float(np.mean([va[j] == ta[i] for i, j in enumerate(top1)]) * 100), 2)
            res["pick_a_at5"] = round(float(np.mean([any(va[j] == ta[i] for j in top5[i]) for i in range(len(top1))]) * 100), 2)
            # Check forward cross-skill boundary leakage: does Pick A leak Place B?
            res["pick_b_leak_at1"] = round(float(np.mean([vb[j] == tb[i] for i, j in enumerate(top1)]) * 100), 2)
            res["pick_b_leak_at5"] = round(float(np.mean([any(vb[j] == tb[i] for j in top5[i]) for i in range(len(top1))]) * 100), 2)
        else:
            res[f"{pn}_b_at1"] = round(float(np.mean([vb[j] == tb[i] for i, j in enumerate(top1)]) * 100), 2)
            res[f"{pn}_b_at5"] = round(float(np.mean([any(vb[j] == tb[i] for j in top5[i]) for i in range(len(top1))]) * 100), 2)
            res[f"{pn}_a_leak"] = round(float(np.mean([va[j] == ta[i] for i, j in enumerate(top1)]) * 100), 2)
    return res


@torch.no_grad()
def eval_chain_boundary_leakage(enc: WholeVidBehaviorEncoder, device: torch.device) -> Dict[str, float]:
    """Zero-shot 2-step Goal Chain boundary leakage probe on 700 val episodes (140 2-step tasks)."""
    eps = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    ff = np.load(E9_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    fo = np.load(E9_DENSE_CACHE_DIR / "frame_offsets.npy")
    el = np.load(E9_DENSE_CACHE_DIR / "ep_lengths.npy")

    idxs = [i for i, e in enumerate(eps) if e["fold"] == "val" and "_and_then_" in e["task"]]
    s1_list, s2_list, full_list = [], [], []
    for i in idxs:
        t = eps[i]["task"].split("/")[-1]
        s1, s2 = t.split("_and_then_")
        s1_list.append(s1)
        s2_list.append(s2)
        full_list.append(t)

    z_l, _, _ = encode_episodes_wholevid(enc, idxs, ff, fo, el, device)
    N = len(idxs)
    same_full = np.array([[full_list[i] == full_list[j] for j in range(N)] for i in range(N)], dtype=bool)
    same_s1 = np.array([[s1_list[i] == s1_list[j] for j in range(N)] for i in range(N)], dtype=bool)
    same_s2 = np.array([[s2_list[i] == s2_list[j] for j in range(N)] for i in range(N)], dtype=bool)

    phases = [
        ("step1_early", 0.15),
        ("step1_mid", 0.30),
        ("boundary_pre", 0.42),
        ("step2_mid", 0.75),
    ]
    res: Dict[str, float] = {"n_val_2step_eps": N}
    for pn, frac in phases:
        Z = torch.stack([F.normalize(z[min(max(0, int(round(frac * (len(z) - 1)))), len(z) - 1)], dim=-1) for z in z_l], dim=0)
        sim = (Z @ Z.T).numpy()
        # Exclude same full task (s1, s2) so retrieval MUST cross-recombine!
        sim_cross = np.where(same_full, -1e9, sim)
        top1 = sim_cross.argmax(axis=1)
        s1_acc = float(np.mean([s1_list[top1[i]] == s1_list[i] for i in range(N)]) * 100.0)
        s2_acc = float(np.mean([s2_list[top1[i]] == s2_list[i] for i in range(N)]) * 100.0)

        # Within-same-s1 cosine vs same-s2-diff-s1 cosine
        m_s1_only = same_s1 & (~same_s2)
        m_s2_only = same_s2 & (~same_s1)
        m_neither = (~same_s1) & (~same_s2)
        c_s1 = float(sim[m_s1_only].mean())
        c_s2 = float(sim[m_s2_only].mean())
        c_bg = float(sim[m_neither].mean())

        res[f"{pn}_s1_at1"] = round(s1_acc, 2)
        res[f"{pn}_s2_at1"] = round(s2_acc, 2)
        res[f"{pn}_cos_s1_gap"] = round(c_s1 - c_bg, 4)
        res[f"{pn}_cos_s2_gap"] = round(c_s2 - c_bg, 4)
    return res


class FrozenMultiHorizonProbe(nn.Module):
    def __init__(self, z_op_dim: int = 4 * OP_DIM, max_h: int = 5):
        super().__init__()
        self.v0_enc = nn.Sequential(nn.LayerNorm(2 * EMBED_DIM), nn.Linear(2 * EMBED_DIM, 384), nn.GELU())
        self.z_enc = nn.Sequential(nn.LayerNorm(z_op_dim), nn.Linear(z_op_dim, 384), nn.GELU())
        self.h_emb = nn.Embedding(max_h, 384)
        self.mlp = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 768), nn.GELU(), nn.Linear(768, 2 * EMBED_DIM))

    def forward(self, v0: torch.Tensor, z: torch.Tensor, k: int) -> torch.Tensor:
        S = v0.shape[0]
        hv = self.v0_enc(v0.reshape(S, -1))
        hz = self.z_enc(z) + self.h_emb.weight[k].unsqueeze(0)
        return self.mlp(torch.cat([hv, hz], dim=-1)).reshape(S, 2, EMBED_DIM)


def eval_per_horizon_utility(
    enc: WholeVidBehaviorEncoder,
    device: torch.device,
    *,
    benchmark: str = "combination",
    max_h: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit a frozen-encoder forward probe on train fold & measure cross-demo utility for k=0..max_h-1 on val."""
    rng = np.random.default_rng(seed)
    if benchmark == "combination":
        eps = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())
        ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
        fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy")
        el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy")
    else:
        eps = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
        ff = np.load(E9_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
        fo = np.load(E9_DENSE_CACHE_DIR / "frame_offsets.npy")
        el = np.load(E9_DENSE_CACHE_DIR / "ep_lengths.npy")

    tr_all = [i for i, e in enumerate(eps) if e["fold"] == "train"]
    va_all = [i for i, e in enumerate(eps) if e["fold"] == "val"]
    tr_sel = sorted(rng.choice(tr_all, size=min(600, len(tr_all)), replace=False).tolist())
    va_sel = sorted(rng.choice(va_all, size=min(400, len(va_all)), replace=False).tolist())

    def pack_anchors(ep_idxs: List[int]):
        z_l, v0_l, dv_l = encode_episodes_wholevid(enc, ep_idxs, ff, fo, el, device)
        zs, v0s, dvs, valids, eids = [], [], [], [], []
        for eid, (z, v0, dv) in zip(ep_idxs, zip(z_l, v0_l, dv_l)):
            M = len(z)
            for m in range(M):
                zs.append(z[m])
                v0_h = torch.zeros((max_h, 2, EMBED_DIM))
                dv_h = torch.zeros((max_h, 2, EMBED_DIM))
                vm = torch.zeros((max_h,), dtype=torch.bool)
                for k in range(max_h):
                    if m + k < M:
                        v0_h[k] = v0[m + k]
                        dv_h[k] = dv[m + k]
                        vm[k] = True
                v0s.append(v0_h)
                dvs.append(dv_h)
                valids.append(vm)
                eids.append(eid)
        return (
            torch.stack(zs).to(device),
            torch.stack(v0s).to(device),
            torch.stack(dvs).to(device),
            torch.stack(valids).to(device),
            torch.tensor(eids, dtype=torch.long, device=device),
        )

    tr_z, tr_v0, tr_dv, tr_vm, _ = pack_anchors(tr_sel)
    va_z, va_v0, va_dv, va_vm, va_eid = pack_anchors(va_sel)

    # Fit shared forward probe on train anchors (including 15% null-z dropout so null baseline is calibrated)
    torch.manual_seed(seed)
    probe = FrozenMultiHorizonProbe(max_h=max_h).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    N_tr = len(tr_z)
    for step in range(1200):
        idx = torch.randint(0, N_tr, (256,), device=device)
        z_b = tr_z[idx]
        v0_b = tr_v0[idx]
        dv_b = tr_dv[idx]
        vm_b = tr_vm[idx].float()
        null_m = (torch.rand((256, 1), device=device) < 0.15)
        z_in = z_b.masked_fill(null_m, 0.0)
        loss = z_b.new_zeros(())
        for k in range(max_h):
            pred = probe(v0_b[:, k], z_in, k)
            mse = (pred - dv_b[:, k]).square().mean(dim=(1, 2))
            loss = loss + (mse * vm_b[:, k]).sum() / vm_b[:, k].sum().clamp_min(1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    # Evaluate on held-out val fold: strictly cross-episode (`ep_j != ep_i`) cosine retrieval in `z_op`!
    probe.eval()
    with torch.no_grad():
        zn = F.normalize(va_z, dim=-1)
        N_va = len(zn)
        # Subsample up to 2500 val anchors for exact O(N^2) cross-episode retrieval
        if N_va > 2500:
            sel = torch.from_numpy(rng.choice(N_va, size=2500, replace=False)).to(device)
            zn, va_z, va_v0, va_dv, va_vm, va_eid = zn[sel], va_z[sel], va_v0[sel], va_dv[sel], va_vm[sel], va_eid[sel]
            N_va = 2500
        sim = zn @ zn.T
        same_ep = va_eid[:, None] == va_eid[None, :]
        sim = sim.masked_fill(same_ep, -1e4)
        top_v, top_i = sim.topk(16, dim=-1)
        w16 = torch.softmax(top_v / 0.10, dim=-1)
        z_t1 = va_z[top_i[:, 0]]
        z_t16 = torch.einsum("nk,nkd->nd", w16, va_z[top_i])
        z_zero = torch.zeros_like(va_z)

        per_h: Dict[str, Any] = {}
        for k in range(max_h):
            vm = va_vm[:, k]
            if int(vm.sum().item()) == 0:
                continue
            v0_k = va_v0[vm, k]
            dv_k = va_dv[vm, k]
            mse_self = (probe(v0_k, va_z[vm], k) - dv_k).square().mean(dim=(1, 2))
            mse_null = (probe(v0_k, z_zero[vm], k) - dv_k).square().mean(dim=(1, 2))
            mse_t1 = (probe(v0_k, z_t1[vm], k) - dv_k).square().mean(dim=(1, 2))
            mse_t16 = (probe(v0_k, z_t16[vm], k) - dv_k).square().mean(dim=(1, 2))

            u_self = torch.clamp((mse_null - mse_self) / mse_null.clamp_min(1e-4), 0.0, 1.0)
            u_t1 = torch.clamp((mse_null - mse_t1) / mse_null.clamp_min(1e-4), 0.0, 1.0)
            u_t16 = torch.clamp((mse_null - mse_t16) / mse_null.clamp_min(1e-4), 0.0, 1.0)
            per_h[f"k{k}_plus{k*16}f"] = {
                "n_valid": int(vm.sum().item()),
                "mse_null": round(float(mse_null.mean().item()), 5),
                "mse_self": round(float(mse_self.mean().item()), 5),
                "mse_donor_top1": round(float(mse_t1.mean().item()), 5),
                "mse_donor_top16": round(float(mse_t16.mean().item()), 5),
                "u_self_mean": round(float(u_self.mean().item()), 4),
                "u_top1_mean": round(float(u_t1.mean().item()), 4),
                "u_top16_mean": round(float(u_t16.mean().item()), 4),
                "eff_reuse_rate_top1_gt005": round(float((u_t1 > 0.05).float().mean().item()) * 100.0, 2),
                "eff_reuse_rate_top16_gt005": round(float((u_t16 > 0.05).float().mean().item()) * 100.0, 2),
            }
    return per_h


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoders-json", type=Path, required=True, help="JSON mapping label -> ckpt_path")
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    enc_map: Dict[str, str] = json.loads(args.encoders_json.read_text())
    results: Dict[str, Any] = {}
    for label, ckpt_str in enc_map.items():
        ckpt = Path(ckpt_str)
        if not ckpt.is_file():
            print(f"[SKIP] Missing {label}: {ckpt}", flush=True)
            continue
        t0 = time.monotonic()
        enc = load_wholevid_encoder(ckpt, device=device)
        combo_xr = eval_combo_xray_extended(enc, device)
        chain_bl = eval_chain_boundary_leakage(enc, device)
        util_combo = eval_per_horizon_utility(enc, device, benchmark="combination", max_h=5, seed=args.seed)
        util_chain = eval_per_horizon_utility(enc, device, benchmark="chain", max_h=5, seed=args.seed)
        results[label] = {
            "ckpt": str(ckpt),
            "lookahead_window": int(enc.traj_encoder.lookahead_window),
            "combo_xray": combo_xr,
            "chain_boundary_leakage": chain_bl,
            "per_horizon_utility_combo": util_combo,
            "per_horizon_utility_chain": util_chain,
            "elapsed_sec": round(time.monotonic() - t0, 1),
        }
        print(
            f"[{label}] W={enc.traj_encoder.lookahead_window} | "
            f"Combo Pick@1={combo_xr['pick_a_at1']}% (B_lk={combo_xr['pick_b_leak_at1']}%) "
            f"Trans->B@1={combo_xr['trans_b_at1']}% (A_lk={combo_xr['trans_a_leak']}%) | "
            f"Chain S1_mid s1={chain_bl['step1_mid_s1_at1']}% s2_lk={chain_bl['step1_mid_s2_at1']}% | "
            f"Combo u_t1(k0/k2/k4)={util_combo['k0_plus0f']['u_top1_mean']:.3f}/"
            f"{util_combo['k2_plus32f']['u_top1_mean']:.3f}/{util_combo['k4_plus64f']['u_top1_mean']:.3f} "
            f"({results[label]['elapsed_sec']}s)",
            flush=True,
        )
        del enc
        torch.cuda.empty_cache()

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2))
    print(f"Wrote {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
