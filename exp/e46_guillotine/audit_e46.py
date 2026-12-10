#!/usr/bin/env python3
"""E46 Mandatory Offline Space Audit & Updated Hard Compute Gate (Including CIRCE).

Reuses `e43.audit_leakage_e43` directly on exported `1536-D` `z_op`:
  - `Pick->A@1`, `Trans->B@1/@5`, `Trans A_leak`, `Place->B@1`
  - `eRank (ph)` (`erank_pooled`, `erank_trans`, `erank_place`)
  - `V-Info` (Trans / Place) + within-B permutation p-value (`n_perm=500`)
  - `CIRCE` (Trans / Place `nhsic_rbf` & `nhsic_lin`) + within-B permutation p-value (`n_perm=500`)
  - `CKA (within / sameB / ratio)`
  - `prefix_swap_drift`
  - For Arms 2 and 3 (where `g_phi_audit.pt` exists alongside `last_ema.pt`):
    also evaluates X-Ray (`Pick->A@1`, `Trans->B@1/@5`, `Trans A_leak`, `Place->B@1`, `eRank`)
    on projected `p = F.normalize(g_phi(z_op), dim=-1)` to verify projector donor retrieval.

Updated Hard Compute Gate:
  `eRank (ph) >= 90.0` AND `Pick->A@1 >= 95.0%` AND `CIRCE (Trans) <= 0.32`.
  (`e46_singlevid_relbase_w4` is always evaluated on both benchmarks as the `W=4` horizon control.)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e34 import E30_COMBO_CACHE_DIR
from e43.audit_leakage_e43 import (
    PHASES,
    compute_circe_hsic,
    compute_cka_ratios,
    compute_conditional_v_info,
    compute_prefix_swap_drift,
    compute_xray_metrics,
    encode_combo_folds,
)
from e46_guillotine import (
    GATE_CIRCE_TRANS_MAX,
    GATE_ERANK_MIN,
    GATE_PICK_AT1_MIN,
    ensure_dirs,
)
from e46_guillotine.pretrain_e46 import GuillotineProjector
from e46_guillotine.wholevid_encoder import load_e46_encoder


@torch.no_grad()
def _project_fold_data(
    fold_data: Dict[str, Dict[str, Any]],
    g_phi_ckpt: Path,
    device: torch.device,
) -> Dict[str, Dict[str, Any]]:
    pl = torch.load(g_phi_ckpt, map_location="cpu", weights_only=False)
    g_phi = GuillotineProjector(
        in_dim=int(pl["in_dim"]),
        hidden_dim=int(pl["hidden_dim"]),
        out_dim=int(pl["out_dim"]),
    ).to(device).eval()
    g_phi.load_state_dict(pl["g_phi"], strict=True)

    out: Dict[str, Dict[str, Any]] = {}
    for fold, fd in fold_data.items():
        z_proj = {}
        for pn, _ in PHASES:
            z = fd["z"][pn].to(device=device, dtype=torch.float32)
            z_proj[pn] = g_phi(z).cpu()
        out[fold] = {
            "ep_indices": fd["ep_indices"],
            "A": fd["A"],
            "B": fd["B"],
            "z": z_proj,
        }
    return out


def audit_e46_checkpoint(
    name: str,
    ckpt_path: Path,
    device: torch.device,
    *,
    g_phi_ckpt: Optional[Path] = None,
    n_perm: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.monotonic()

    # Verify exported checkpoint does NOT contain throwaway `g_phi` and preserves exact E42 param count
    raw_pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "g_phi" not in raw_pl, "Exported encoder checkpoint must NOT contain throwaway projector `g_phi`!"
    enc = load_e46_encoder(ckpt_path, device=device)
    local_params = sum(p.numel() for p in enc.local_encoder.parameters())
    traj_params = sum(p.numel() for p in enc.traj_encoder.parameters())

    eps = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())
    ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy")
    el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy")

    fold_data = encode_combo_folds(enc, eps, ff, fo, el, device)
    xray_full = compute_xray_metrics(fold_data)
    vinfo_trans = compute_conditional_v_info(fold_data, "trans", device, n_perm=n_perm, seed=seed)
    vinfo_place = compute_conditional_v_info(fold_data, "place", device, n_perm=n_perm, seed=seed)
    circe_trans = compute_circe_hsic(fold_data, "trans", device, n_perm=n_perm, seed=seed)
    circe_place = compute_circe_hsic(fold_data, "place", device, n_perm=n_perm, seed=seed)
    cka = compute_cka_ratios(fold_data, seed=seed)
    drift = compute_prefix_swap_drift(enc, eps, ff, fo, el, fold_data, device, seed=seed)

    # Optional projected `p` audit for Arms 2 and 3 (auto-discover `g_phi_audit.pt` beside `last_ema.pt`)
    resolved_g_ckpt = g_phi_ckpt if g_phi_ckpt is not None else (ckpt_path.parent / "g_phi_audit.pt")
    xray_proj_p: Optional[Dict[str, float]] = None
    if resolved_g_ckpt.is_file():
        fd_proj = _project_fold_data(fold_data, resolved_g_ckpt, device)
        xray_proj_p = compute_xray_metrics(fd_proj)

    erank_ph = float(xray_full["erank_pooled"])
    pick_a1 = float(xray_full["pick_a_at1"])
    circe_t = float(circe_trans["nhsic_rbf"])
    gate_pass = bool(
        (erank_ph >= GATE_ERANK_MIN)
        and (pick_a1 >= GATE_PICK_AT1_MIN)
        and (circe_t <= GATE_CIRCE_TRANS_MAX)
    )
    always_eval_ctrl = name == "e46_singlevid_relbase_w4"

    res: Dict[str, Any] = {
        "name": name,
        "ckpt": str(ckpt_path.resolve()),
        "lookahead_window": enc.lookahead_window,
        "local_encoder_params": int(local_params),
        "traj_encoder_params": int(traj_params),
        "total_exported_params": int(local_params + traj_params),
        "g_phi_in_exported_ckpt": False,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "xray": xray_full,
        "xray_proj_p": xray_proj_p,
        "vinfo_trans": vinfo_trans,
        "vinfo_place": vinfo_place,
        "circe_trans": circe_trans,
        "circe_place": circe_place,
        "cka": cka,
        "prefix_swap_drift": drift,
        "hard_compute_gate": {
            "erank_ph": erank_ph,
            "erank_threshold": GATE_ERANK_MIN,
            "pick_a_at1": pick_a1,
            "pick_threshold": GATE_PICK_AT1_MIN,
            "circe_trans": circe_t,
            "circe_trans_threshold": GATE_CIRCE_TRANS_MAX,
            "passed": gate_pass,
            "always_eval_horizon_control": always_eval_ctrl,
            "proceed_downstream": bool(gate_pass or always_eval_ctrl),
        },
    }

    proj_str = ""
    if xray_proj_p is not None:
        proj_str = (
            f" | Proj-p: T->B@1={xray_proj_p['trans_b_at1']:5.2f}%"
            f"(@5={xray_proj_p['trans_b_at5']:5.2f}%,A_lk={xray_proj_p['trans_a_leak']:5.2f}%)"
            f" P->B@1={xray_proj_p['place_b_at1']:5.2f}% eRk={xray_proj_p['erank_pooled']:5.2f}"
        )
    gate_lbl = "PASS" if gate_pass else ("CTRL-EVAL" if always_eval_ctrl else "FAIL")
    print(
        f"[E46 Audit:{name:<26}] params={local_params+traj_params:,} | "
        f"Pick@1={xray_full['pick_a_at1']:5.2f}% "
        f"T->B@1={xray_full['trans_b_at1']:5.2f}%(@5={xray_full['trans_b_at5']:5.2f}%,A_lk={xray_full['trans_a_leak']:5.2f}%) "
        f"P->B@1={xray_full['place_b_at1']:5.2f}% | eRk={erank_ph:6.2f} | "
        f"VInfo(T={vinfo_trans['I_V_bits']:.3f}, P={vinfo_place['I_V_bits']:.3f}) | "
        f"CIRCE(T={circe_t:.4f}, P={circe_place['nhsic_rbf']:.4f}) | "
        f"CKA(in={cka['cka_within_place_pick']:.3f}, sB={cka['cka_sameB_place']:.3f}, rat={cka['cka_ratio_place_sameB_over_within']:.2f})"
        f"{proj_str} | GATE={gate_lbl} ({res['elapsed_sec']}s)",
        flush=True,
    )
    return res


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--g-phi-ckpt", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n-perm", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    res = audit_e46_checkpoint(
        args.name,
        args.ckpt,
        device,
        g_phi_ckpt=args.g_phi_ckpt,
        n_perm=args.n_perm,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(res, args.output)
    print(f"[E46 Audit DONE] Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
