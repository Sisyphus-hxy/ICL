#!/usr/bin/env python3
"""D2 Unified Representation, Cross-Scene/Cross-Object Retrieval & Action/ObjMotion/Stage Probe Suite.

Evaluates ALL 4 controlled arms under the exact same DINOv2 4x4 stride-4 chunks & kinematics:
  - `dino4_base`      : Existing D1 Arm 1 (`d1_4x4_parity_single`, 4 slots x 768D)
  - `dino32_base`     : D2 Spatially-Anchored 32-token No-Reuse Base
  - `dino32_e38b`     : D2 Spatially-Anchored 32-token + E38-B Dynamic Target Reuse
  - `dino32_e38b_e41` : D2 Spatially-Anchored 32-token + E38-B + E41 Task-Stratified Global Router

Benchmarks:
  1. LIBERO Goal Chain (`val` split, stratified episodes across 311 tasks & 50 layouts):
       - Cross-Scene Retrieval (`xSc mAP`, `xSc R@1`, `layout_j != layout_i`)
       - Cross-Object Retrieval (`xObj mAP`, `xObj R@1`, `obj_cat_j != obj_cat_i`)
       - Action R^2, 3D Object Motion R^2, Manipulation Stage Macro-F1%
       - Geometry (`eRank`, `Anisotropy`)
  2. LIBERO Combination (`Unseen-10 test`, 500 episodes, 10 unseen tasks):
       - Cross-Task/Cross-Scene Behavioral Retrieval (`xTask mAP`, `xTask R@1`, `task_j != task_i`)
       - Action R^2, 3D Object Motion R^2, Manipulation Stage Macro-F1%
       - Geometry (`eRank`, `Anisotropy`)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from e29.eval_representation import compute_macro_f1
from e32.build_kinematics_and_pairs import normalize_object_category, parse_xml_joints
from e34.eval_repr_multidata import _classify_kinematic_stage_and_grip, _extract_combo_test_3d_kinematics

from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d1_4x4_parity.eval_cl import load_frozen_parity_encoder

from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    D1_SINGLE_ENCODER_CKPT,
    D2_REPR_DIR,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    TEMPORAL_STRIDE_S4,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d2.eval_cl import load_frozen_d2_encoder


def _r2(pred: np.ndarray, gt: np.ndarray) -> float:
    var = float(((gt - gt.mean(axis=0, keepdims=True)) ** 2).mean())
    return float(1.0 - np.mean((pred - gt) ** 2) / max(var, 1e-12))


@torch.inference_mode()
def ridge_cv_predict_gpu(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    device: torch.device,
    alphas: Tuple[float, ...] = (1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4),
) -> Tuple[np.ndarray, float]:
    """Exact Ridge regression with 80/20 internal val alpha selection (primal or dual via SVD)."""
    Xtr = torch.from_numpy(X_tr).to(device=device, dtype=torch.float32)
    Ytr = torch.from_numpy(Y_tr).to(device=device, dtype=torch.float32)
    Xte = torch.from_numpy(X_te).to(device=device, dtype=torch.float32)

    mu = Xtr.mean(dim=0, keepdim=True)
    sd = Xtr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    ym = Ytr.mean(dim=0, keepdim=True)
    Ytr_c = Ytr - ym

    N, D = Xtr.shape
    n_fit = int(0.8 * N)
    Xf, Yf = Xtr[:n_fit], Ytr_c[:n_fit]
    Xv, Yv = Xtr[n_fit:], Ytr_c[n_fit:]

    if n_fit < D:
        K_val_base = Xf @ Xf.T
        K_xv = Xv @ Xf.T
    else:
        A_val_base = Xf.T @ Xf
        rhs_val = Xf.T @ Yf

    best_a = alphas[0]
    best_mse = float("inf")
    for a in alphas:
        if n_fit < D:
            K = K_val_base.clone()
            K.diagonal().add_(float(a))
            pv = K_xv @ torch.linalg.solve(K, Yf)
        else:
            A = A_val_base.clone()
            A.diagonal().add_(float(a))
            pv = Xv @ torch.linalg.solve(A, rhs_val)
        mse = float((pv - Yv).square().mean().item())
        if mse < best_mse:
            best_mse = mse
            best_a = float(a)

    if N < D:
        K_full = Xtr @ Xtr.T
        K_full.diagonal().add_(best_a)
        pred = (Xte @ Xtr.T) @ torch.linalg.solve(K_full, Ytr_c) + ym
    else:
        A_full = Xtr.T @ Xtr
        A_full.diagonal().add_(best_a)
        pred = Xte @ torch.linalg.solve(A_full, Xtr.T @ Ytr_c) + ym
    return pred.cpu().numpy(), best_a


def linear_cls_predict_gpu(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    num_classes: int,
    device: torch.device,
    steps: int = 350,
    lr: float = 0.05,
    wd: float = 1e-3,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    Xtr = torch.from_numpy(X_tr).to(device=device, dtype=torch.float32)
    ytr = torch.from_numpy(y_tr).to(device=device, dtype=torch.long)
    Xte = torch.from_numpy(X_te).to(device=device, dtype=torch.float32)
    mu = Xtr.mean(dim=0, keepdim=True)
    sd = Xtr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    clf = torch.nn.Linear(Xtr.shape[1], int(num_classes)).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(clf(Xtr), ytr)
        loss.backward()
        opt.step()
    with torch.inference_mode():
        return clf(Xte).argmax(dim=-1).cpu().numpy()


@torch.inference_mode()
def compute_retrieval_map_r1(
    Z: np.ndarray,
    *,
    ep_id: np.ndarray,
    group_excl: np.ndarray,
    stage: np.ndarray,
    grip_bin: np.ndarray,
    act_flat: np.ndarray,
    device: torch.device,
    max_queries: int = 1500,
    seed: int = 42,
    act_cos_thresh: float = 0.50,
) -> Dict[str, float]:
    """Compute Cross-Scene / Cross-Object Behavioral Retrieval mAP & R@1.

    Candidate gallery for query `i`: `ep_j != ep_i` AND `group_excl_j != group_excl_i`.
    Behavioral positive: same `manip_stage` AND same `grip_bin` AND action-chunk cosine > `act_cos_thresh`.
    """
    N = len(Z)
    zn = F.normalize(torch.from_numpy(Z).to(device=device, dtype=torch.float32), dim=-1, eps=1e-6)
    an = F.normalize(torch.from_numpy(act_flat).to(device=device, dtype=torch.float32), dim=-1, eps=1e-6)
    ep_t = torch.from_numpy(ep_id).to(device)
    grp_t = torch.from_numpy(group_excl).to(device)
    st_t = torch.from_numpy(stage).to(device)
    gb_t = torch.from_numpy(grip_bin).to(device)

    rng = np.random.default_rng(seed)
    q_idx = rng.choice(N, size=min(max_queries, N), replace=False)
    q_t = torch.from_numpy(q_idx).to(device)

    aps: List[float] = []
    r1s: List[float] = []
    r5s: List[float] = []
    for s in range(0, len(q_t), 256):
        qi = q_t[s : s + 256]
        sim = zn[qi] @ zn.T  # (B, N)
        cand = (ep_t[qi, None] != ep_t[None, :]) & (grp_t[qi, None] != grp_t[None, :])
        acos = an[qi] @ an.T
        pos = cand & (st_t[qi, None] == st_t[None, :]) & (gb_t[qi, None] == gb_t[None, :]) & (acos > act_cos_thresh)
        sim_m = sim.masked_fill(~cand, -1e9)

        order = torch.argsort(sim_m, dim=-1, descending=True)
        pos_sorted = torch.gather(pos, 1, order).float()
        n_pos = pos_sorted.sum(dim=-1)
        valid_q = n_pos > 0
        if not valid_q.any():
            continue
        ps = pos_sorted[valid_q]
        np_v = n_pos[valid_q]
        r1s.extend(ps[:, 0].cpu().tolist())
        r5s.extend((ps[:, :5].sum(dim=-1) > 0).float().cpu().tolist())
        ranks = torch.arange(1, N + 1, device=device, dtype=torch.float32)[None, :]
        prec = torch.cumsum(ps, dim=-1) / ranks
        ap = (prec * ps).sum(dim=-1) / np_v
        aps.extend(ap.cpu().tolist())

    return {
        "n_valid_queries": len(aps),
        "mAP_pct": round(100.0 * float(np.mean(aps)) if aps else 0.0, 2),
        "R1_pct": round(100.0 * float(np.mean(r1s)) if r1s else 0.0, 2),
        "R5_pct": round(100.0 * float(np.mean(r5s)) if r5s else 0.0, 2),
    }


@torch.inference_mode()
def compute_geom(Z: np.ndarray, device: torch.device) -> Dict[str, float]:
    zt = torch.from_numpy(Z).to(device=device, dtype=torch.float32)
    N, D = zt.shape
    zn = F.normalize(zt, dim=-1, eps=1e-6)
    aniso = float((zn.mean(dim=0).square().sum().item() * N - 1.0) / max(N - 1, 1))
    zc = zt - zt.mean(dim=0, keepdim=True)
    # Exact non-zero eigenvalues via smaller Gram/Cov matrix (500x faster than full SVD!)
    gram = (zc @ zc.T) if N <= D else (zc.T @ zc)
    ev = torch.linalg.eigvalsh(gram.double()).clamp_min(0.0)
    p = (ev / ev.sum().clamp_min(1e-12)).clamp_min(1e-12)
    erank = float(torch.exp(-(p * torch.log(p)).sum()).item())
    return {"erank": round(erank, 2), "aniso": round(aniso, 4)}


def extract_chain_val_kinematics(max_eps: int = 500, seed: int = 42) -> Dict[str, np.ndarray]:
    """Extract 16-frame stride-16 clip kinematics (actions, 3D obj motion, obj_cat, layout, stage) for Chain val."""
    cache_path = D2_REPR_DIR / f"chain_val_kinematics_e{max_eps}_s{seed}.npz"
    if cache_path.is_file():
        d = np.load(cache_path, allow_pickle=False)
        return {k: d[k] for k in d.files}

    t0 = time.monotonic()
    bm_meta = load_benchmark_metadata_and_actions("chain")
    episodes = bm_meta["episodes"]
    ep_base = int(bm_meta["ep_id_base"])
    man_all = json.loads((DINOV2_S4_CACHE_DIR / "episodes_manifest.json").read_text())["episodes"]
    man_by_gid = {int(m["ep_id"]): m for m in man_all if m["benchmark"] == "chain"}
    val_eps_all = sorted(bm_meta["val_local_eps"])
    rng = np.random.default_rng(seed)
    sel_eps = sorted(rng.choice(val_eps_all, size=min(max_eps, len(val_eps_all)), replace=False).tolist())

    ep_l, fr_l, lay_l, tid_l = [], [], [], []
    a7_l, obj_l, ocat_l = [], [], []
    tasks = sorted({episodes[e]["task"] for e in sel_eps})
    t2i = {t: i for i, t in enumerate(tasks)}
    cat2i: Dict[str, int] = {"none": 0}

    by_h5: Dict[str, List[int]] = defaultdict(list)
    for e in sel_eps:
        m_rec = man_by_gid[ep_base + int(e)]
        by_h5[m_rec["h5_path"]].append(e)

    for h5p, elist in sorted(by_h5.items()):
        with h5py.File(h5p, "r") as f:
            dg = f["data"]
            for e in elist:
                rec = episodes[e]
                m_rec = man_by_gid[ep_base + int(e)]
                demo = dg[m_rec["demo_key"]]
                states = demo["states"][:]
                ee_pos = demo["obs"]["ee_pos"][:].astype(np.float32)
                acts = demo["actions"][:].astype(np.float32)
                xml_str = demo.attrs.get("model_file", dg.attrs.get("model_file", ""))
                if isinstance(xml_str, bytes):
                    xml_str = xml_str.decode("utf-8")
                free_js, art_js = parse_xml_joints(xml_str) if xml_str else ([], [])
                T = len(states)
                fs = np.arange(0, max(1, T - 16 + 1), 16, dtype=np.int64)
                for s0 in fs.tolist():
                    s1 = min(s0 + 15, T - 1)
                    sm = min(s0 + 8, T - 1)
                    idx16 = np.minimum(s0 + np.arange(16, dtype=np.int64), T - 1)
                    a7 = acts[idx16]
                    best_disp = 0.0
                    best_vec = np.zeros(12, dtype=np.float32)
                    best_cat = "none"
                    for jname, _, qoff in free_js:
                        if qoff + 3 <= states.shape[1]:
                            p0 = states[s0, qoff : qoff + 3].astype(np.float32)
                            pm = states[sm, qoff : qoff + 3].astype(np.float32)
                            p1 = states[s1, qoff : qoff + 3].astype(np.float32)
                            dp = p1 - p0
                            dist = float(np.linalg.norm(dp))
                            if dist > best_disp:
                                best_disp = dist
                                rel0 = p0 - ee_pos[s0]
                                rel1 = p1 - ee_pos[s1]
                                best_vec = np.concatenate([dp, pm - p0, p1 - pm, rel1 - rel0]).astype(np.float32)
                                best_cat = normalize_object_category(jname)
                    for jname, _, qoff in art_js:
                        if qoff < states.shape[1]:
                            dq = float(states[s1, qoff] - states[s0, qoff])
                            if abs(dq) > best_disp:
                                best_disp = abs(dq)
                                best_vec = np.zeros(12, dtype=np.float32)
                                best_vec[0] = dq
                                best_vec[3] = float(states[sm, qoff] - states[s0, qoff])
                                best_vec[6] = float(states[s1, qoff] - states[sm, qoff])
                                best_cat = normalize_object_category(jname)
                    if best_disp < 0.005:
                        # Fallback to nearest object to EE at midpoint so even approach/grasp clips have object label
                        min_d = 1e9
                        for jname, _, qoff in free_js:
                            if qoff + 3 <= states.shape[1]:
                                d_ee = float(np.linalg.norm(states[sm, qoff : qoff + 3] - ee_pos[sm]))
                                if d_ee < min_d:
                                    min_d = d_ee
                                    best_cat = normalize_object_category(jname)
                    if best_cat not in cat2i:
                        cat2i[best_cat] = len(cat2i)
                    ep_l.append(e)
                    fr_l.append(s0)
                    lay_l.append(int(rec.get("layout", e % 50)))
                    tid_l.append(t2i[rec["task"]])
                    a7_l.append(a7)
                    obj_l.append(best_vec)
                    ocat_l.append(cat2i[best_cat])

    a7_arr = np.stack(a7_l, axis=0)
    grip_bin, grip_phase, manip_stage = _classify_kinematic_stage_and_grip(a7_arr[:, :, :3], a7_arr[:, :, 6])
    out = {
        "ep_arr": np.array(ep_l, dtype=np.int64),
        "fr_arr": np.array(fr_l, dtype=np.int64),
        "layout_arr": np.array(lay_l, dtype=np.int64),
        "tid_arr": np.array(tid_l, dtype=np.int64),
        "obj_cat_arr": np.array(ocat_l, dtype=np.int64),
        "a7_seq": a7_arr,
        "obj_motion_12d": np.stack(obj_l, axis=0),
        "grip_bin": grip_bin,
        "grip_phase": grip_phase,
        "manip_stage": manip_stage,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out)
    print(
        f"[D2Repr] Extracted Chain val kinematics: {len(ep_l):,} clips from {len(sel_eps)} eps "
        f"({len(cat2i)} obj cats) in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return out


@torch.inference_mode()
def encode_clips_p4x4(
    encoder_kind: str,
    encoder: torch.nn.Module,
    benchmark: str,
    ep_arr: np.ndarray,
    fr_arr: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode `(ep_arr, fr_arr)` 16-frame clips from DINOv2 4x4 stride-4 cache -> `(Z_op, Z_full)`."""
    bm_meta = load_benchmark_metadata_and_actions(benchmark)
    ep_base = int(bm_meta["ep_id_base"])
    idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark=benchmark)

    uniq_eps = sorted(set(int(e) for e in ep_arr.tolist()))
    gids = [ep_base + e for e in uniq_eps]
    s4_feats, loc = idx.load_episodes_to_gpu(gids, device=device)

    N = len(ep_arr)
    offs = np.array([loc[ep_base + int(e)][0] for e in ep_arr.tolist()], dtype=np.int64)
    lens = np.array([loc[ep_base + int(e)][1] for e in ep_arr.tolist()], dtype=np.int64)
    k0 = (fr_arr // TEMPORAL_STRIDE_S4).astype(np.int64)
    step = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)[None, :]
    safe = np.minimum(k0[:, None] + step, np.maximum(lens - 1, 0)[:, None])
    g_idx = torch.from_numpy(offs[:, None] + safe).to(device)

    z_op_parts, z_full_parts = [], []
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        clips = s4_feats[g_idx[s:e]].float()  # (B, 4, 2, 16, 768)
        with amp_ctx:
            if encoder_kind == "dino4":
                _, z_op, p_m = encoder(clips)
                z_op_b = z_op.float().reshape(e - s, -1)
                z_full_b = p_m.float().reshape(e - s, -1)
            else:
                b_t = encoder(clips)  # (B, 32, 768)
                z_op_b = b_t[:, :, 384:].float().reshape(e - s, -1)
                z_full_b = b_t.float().reshape(e - s, -1)
        z_op_parts.append(z_op_b.cpu().numpy())
        z_full_parts.append(z_full_b.cpu().numpy())

    del s4_feats
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(z_op_parts, axis=0), np.concatenate(z_full_parts, axis=0)


def evaluate_arm(
    arm_key: str,
    encoder_kind: str,
    encoder_ckpt: Path,
    chain_kin: Dict[str, np.ndarray],
    combo_kin: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    if encoder_kind == "dino4":
        enc = load_frozen_parity_encoder(encoder_ckpt, device=device)
    else:
        enc = load_frozen_d2_encoder(encoder_ckpt, device=device)
    enc_params = sum(p.numel() for p in enc.parameters())

    results: Dict[str, Any] = {
        "arm": arm_key,
        "encoder_kind": encoder_kind,
        "encoder_ckpt": str(encoder_ckpt),
        "encoder_params": int(enc_params),
    }

    # ---- 1. LIBERO Goal Chain Val ----
    z_op_ch, z_full_ch = encode_clips_p4x4(
        encoder_kind, enc, "chain", chain_kin["ep_arr"], chain_kin["fr_arr"], device
    )
    ch_ep = chain_kin["ep_arr"]
    ch_act = chain_kin["a7_seq"].reshape(len(ch_ep), -1).astype(np.float32)
    ch_obj = chain_kin["obj_motion_12d"].astype(np.float32)
    ch_stg = chain_kin["manip_stage"].astype(np.int64)
    ch_tr = (ch_ep % 2) == 0
    ch_te = ~ch_tr

    ch_res: Dict[str, Any] = {}
    for fname, Z in (("z_op", z_op_ch), ("full", z_full_ch)):
        p_act, _ = ridge_cv_predict_gpu(Z[ch_tr], ch_act[ch_tr], Z[ch_te], device)
        p_obj, _ = ridge_cv_predict_gpu(Z[ch_tr], ch_obj[ch_tr], Z[ch_te], device)
        p_stg = linear_cls_predict_gpu(Z[ch_tr], ch_stg[ch_tr], Z[ch_te], 6, device)
        ret_xsc = compute_retrieval_map_r1(
            Z, ep_id=ch_ep, group_excl=chain_kin["layout_arr"],
            stage=ch_stg, grip_bin=chain_kin["grip_bin"], act_flat=ch_act, device=device,
        )
        ret_xobj = compute_retrieval_map_r1(
            Z, ep_id=ch_ep, group_excl=chain_kin["obj_cat_arr"],
            stage=ch_stg, grip_bin=chain_kin["grip_bin"], act_flat=ch_act, device=device,
        )
        ch_res[fname] = {
            "dim": int(Z.shape[1]),
            "geom": compute_geom(Z, device),
            "xsc_retrieval": ret_xsc,
            "xobj_retrieval": ret_xobj,
            "act_r2": round(_r2(p_act, ch_act[ch_te]), 4),
            "obj_r2": round(_r2(p_obj, ch_obj[ch_te]), 4),
            "stage_f1_pct": round(100.0 * compute_macro_f1(ch_stg[ch_te], p_stg, 6), 2),
        }
    results["chain_val"] = ch_res

    # ---- 2. LIBERO Combination Unseen-10 Test ----
    # Subsample stride-16 (every 2nd clip from stride-8 co_kin) for crisp non-overlapping evaluation
    co_keep = (combo_kin["fr_arr"] % 16) == 0
    co_ep = combo_kin["ep_arr"][co_keep]
    co_fr = combo_kin["fr_arr"][co_keep]
    co_tid = combo_kin["tid_arr"][co_keep]
    co_act = combo_kin["a7_seq"][co_keep].reshape(len(co_ep), -1).astype(np.float32)
    co_obj = combo_kin["obj_motion_12d"][co_keep].astype(np.float32)
    co_stg = combo_kin["manip_stage"][co_keep].astype(np.int64)
    co_gb = combo_kin["grip_bin"][co_keep].astype(np.int64)

    z_op_co, z_full_co = encode_clips_p4x4(
        encoder_kind, enc, "combination", co_ep, co_fr, device
    )
    co_tr = (co_ep % 2) == 0
    co_te = ~co_tr

    co_res: Dict[str, Any] = {}
    for fname, Z in (("z_op", z_op_co), ("full", z_full_co)):
        p_act, _ = ridge_cv_predict_gpu(Z[co_tr], co_act[co_tr], Z[co_te], device)
        p_obj, _ = ridge_cv_predict_gpu(Z[co_tr], co_obj[co_tr], Z[co_te], device)
        p_stg = linear_cls_predict_gpu(Z[co_tr], co_stg[co_tr], Z[co_te], 6, device)
        ret_xtask = compute_retrieval_map_r1(
            Z, ep_id=co_ep, group_excl=co_tid,
            stage=co_stg, grip_bin=co_gb, act_flat=co_act, device=device,
        )
        co_res[fname] = {
            "dim": int(Z.shape[1]),
            "geom": compute_geom(Z, device),
            "xtask_retrieval": ret_xtask,
            "act_r2": round(_r2(p_act, co_act[co_te]), 4),
            "obj_r2": round(_r2(p_obj, co_obj[co_te]), 4),
            "stage_f1_pct": round(100.0 * compute_macro_f1(co_stg[co_te], p_stg, 6), 2),
        }
    results["combo_unseen10"] = co_res
    results["elapsed_sec"] = round(time.monotonic() - t0, 1)

    print(
        f"[D2Repr:{arm_key}] Chain(z_op): xSc={ch_res['z_op']['xsc_retrieval']['mAP_pct']:.2f}% "
        f"xObj={ch_res['z_op']['xobj_retrieval']['mAP_pct']:.2f}% "
        f"Act={ch_res['z_op']['act_r2']:.4f} Obj={ch_res['z_op']['obj_r2']:.4f} "
        f"Stg={ch_res['z_op']['stage_f1_pct']:.2f}% | "
        f"Combo(z_op): xTask={co_res['z_op']['xtask_retrieval']['mAP_pct']:.2f}% "
        f"Act={co_res['z_op']['act_r2']:.4f} Obj={co_res['z_op']['obj_r2']:.4f} "
        f"Stg={co_res['z_op']['stage_f1_pct']:.2f}% ({results['elapsed_sec']}s)",
        flush=True,
    )
    return results


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arms",
        nargs="+",
        default=["dino4_base", "dino32_base", "dino32_e38b", "dino32_e38b_e41"],
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    chain_kin = extract_chain_val_kinematics(max_eps=500, seed=42)
    combo_kin = _extract_combo_test_3d_kinematics()

    all_res: Dict[str, Any] = {}
    out_path = D2_REPR_DIR / "repr_summary.json"
    if out_path.is_file():
        all_res = json.loads(out_path.read_text())

    for arm in args.arms:
        if arm == "dino4_base":
            ckpt = D1_SINGLE_ENCODER_CKPT
            kind = "dino4"
        else:
            assert arm in VARIANT_SPECS, f"Unknown arm={arm!r}"
            ckpt = variant_pretrain_dir(arm, args.seed) / "encoder_ema.pt"
            kind = "dino32"
        assert ckpt.is_file(), f"Missing encoder ckpt for {arm}: {ckpt}"
        res = evaluate_arm(arm, kind, ckpt, chain_kin, combo_kin, device)
        all_res[arm] = res
        atomic_write_json(res, D2_REPR_DIR / f"{arm}_repr.json")
        atomic_write_json(all_res, out_path)


if __name__ == "__main__":
    main()
