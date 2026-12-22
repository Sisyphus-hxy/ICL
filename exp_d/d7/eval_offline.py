#!/usr/bin/env python3
"""D7 Complete Offline Representation & Reuse Evaluation Suite (`d3_cell_reuse`, `d7_self_int`, `d7_cross_int`).

Computes ALL required offline metrics under an identical protocol to D3/D6:
  1. Reuse Gain, Null, Shuffle, Self R² & Donor Shuffle Drop on held-out Chain val + Combo val packs
     (for BOTH original dynamic `forward_pred` AND D7 `interaction_pred` Donor Necessity!).
  2. Representation Geometry (`eRank_tok`, `eRank_clip`, `Aniso`), `Act R²`, `Obj R²`, `Stage F1`
     (both fixed LIBERO `closed_sign=+1` and legacy), and Cross-Scene / Cross-Object / Cross-Task
     retrieval on Chain val (`N=6,952`) & Combo Unseen-10 test (`N=5,938`), for `z_op` and `full`.
  3. Same-BG Stage Margin (`fixed` and `legacy`) & Cross-Position Retrieval (`xPos mAP / R@1`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from e34.eval_repr_multidata import _extract_combo_test_3d_kinematics
from exp_d.d2 import ENC_DROPOUT, ENC_NUM_ST_LAYERS, OP_DIM, STATE_DIM, STATIC_ALPHA
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d3 import CELL_TOP_K_DONORS, TOP_K_ACTIVE_CELLS
from exp_d.d3.eval_repr import encode_d3_clips_for_kinematics, eval_probes_and_retrieval_d2_protocol
from exp_d.d3.model import load_frozen_d3_encoder
from exp_d.d4_4.stage_audit import fix_libero_kinematics
from exp_d.d6.eval_offline import _build_val_packs, _load_full_model_ema as _load_d3_full_ema, compute_same_bg_margin_and_xpos
from exp_d.d6.pretrain import evaluate_d6_validation
from exp_d.d7 import (
    BASELINE_MODELS,
    D7_REPR_DIR,
    DEFAULT_SEED,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d7.model import D7BehaviorModel
from exp_d.d7.pretrain import evaluate_d7_validation


def load_d7_full_model_ema(full_ckpt: Path, int_mode: str, device: torch.device) -> D7BehaviorModel:
    pl = torch.load(full_ckpt, map_location="cpu", weights_only=False)
    m = D7BehaviorModel(
        int_mode=int_mode,
        top_k_active_cells=TOP_K_ACTIVE_CELLS,
        init_seed=42,
        num_st_layers=ENC_NUM_ST_LAYERS,
        state_dim=STATE_DIM,
        top_k_donors=CELL_TOP_K_DONORS,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        static_alpha=STATIC_ALPHA,
        dropout=ENC_DROPOUT,
    ).to(device)
    m.load_state_dict(pl["model"], strict=True)
    trainable = [p for p in m.parameters() if p.requires_grad]
    shadow = pl["ema"]["shadow_params"]
    assert len(trainable) == len(shadow), f"EMA len mismatch: {len(trainable)} vs {len(shadow)}"
    with torch.no_grad():
        for p, s in zip(trainable, shadow):
            p.data.copy_(s.to(device=device, dtype=p.dtype))
    m.eval()
    return m


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D7 Complete Offline Evaluation")
    p.add_argument("--arms", nargs="+", default=["d3_cell_reuse", "d7_self_int", "d7_cross_int"])
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(42)

    val_packs = _build_val_packs()
    chain_kin = fix_libero_kinematics(extract_chain_val_kinematics(max_eps=500, seed=42))
    combo_raw = _extract_combo_test_3d_kinematics()
    co_keep = (combo_raw["fr_arr"] % 16) == 0
    combo_kin = fix_libero_kinematics({k: v[co_keep] for k, v in combo_raw.items()})

    out_path = D7_REPR_DIR / f"d7_offline_summary_seed{args.seed}.json"
    all_res: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {}

    for arm in args.arms:
        t0 = time.monotonic()
        if arm == "d3_cell_reuse":
            enc_ckpt = BASELINE_MODELS["d3_cell_reuse"]["encoder_ckpt"]
            full_ckpt = BASELINE_MODELS["d3_cell_reuse"]["full_ckpt"]
            label = BASELINE_MODELS["d3_cell_reuse"]["label"]
            full_m = _load_d3_full_ema(full_ckpt, device=device)
            val_reuse = evaluate_d6_validation(full_m, val_packs, device=device)
        else:
            spec = VARIANT_SPECS[arm]
            enc_ckpt = variant_pretrain_dir(arm, args.seed) / "encoder_ema.pt"
            full_ckpt = variant_pretrain_dir(arm, args.seed) / "latest_full.pt"
            label = spec["label"]
            full_m = load_d7_full_model_ema(full_ckpt, spec["int_mode"], device=device)
            val_reuse = evaluate_d7_validation(full_m, val_packs, device=device)
        del full_m
        torch.cuda.empty_cache()

        print(f"\n[D7Offline] Evaluating {arm} ({label})...", flush=True)
        enc, _ = load_frozen_d3_encoder(enc_ckpt, device=device)
        bm_res: Dict[str, Any] = {}
        same_bg_diag: Dict[str, Any] = {}

        for bm, kin in (("chain", chain_kin), ("combination", combo_kin)):
            feats = encode_d3_clips_for_kinematics(
                enc, benchmark=bm, ep_arr=kin["ep_arr"], fr_arr=kin["fr_arr"], device=device
            )
            ep_arr = kin["ep_arr"]
            act_flat = kin["a7_seq"].reshape(len(ep_arr), -1).astype(np.float32)
            obj_12d = kin["obj_motion_12d"].astype(np.float32)

            bm_entry: Dict[str, Any] = {"saliency_diag": feats.get("saliency_diag", {})}
            for fkey in ("z_op", "full"):
                bm_entry[fkey] = {
                    "fixed_sign": eval_probes_and_retrieval_d2_protocol(
                        feats[fkey],
                        ep_arr=ep_arr,
                        act_flat=act_flat,
                        obj_12d=obj_12d,
                        stage=kin["manip_stage"].astype(np.int64),
                        grip_bin=kin["grip_bin"].astype(np.int64),
                        benchmark=bm,
                        device=device,
                        layout_arr=kin.get("layout_arr"),
                        obj_cat_arr=kin.get("obj_cat_arr"),
                        tid_arr=kin.get("tid_arr"),
                    ),
                    "legacy_sign": eval_probes_and_retrieval_d2_protocol(
                        feats[fkey],
                        ep_arr=ep_arr,
                        act_flat=act_flat,
                        obj_12d=obj_12d,
                        stage=kin["legacy_manip_stage"].astype(np.int64),
                        grip_bin=kin["legacy_grip_bin"].astype(np.int64),
                        benchmark=bm,
                        device=device,
                        layout_arr=kin.get("layout_arr"),
                        obj_cat_arr=kin.get("obj_cat_arr"),
                        tid_arr=kin.get("tid_arr"),
                    ),
                }
            bm_res[bm] = bm_entry

            if bm == "chain":
                zop_norm = torch.from_numpy(feats["z_op"].reshape(len(ep_arr), 32, OP_DIM)).norm(dim=-1)
                _, top8 = torch.topk(zop_norm, k=8, dim=-1)
                same_bg_diag = compute_same_bg_margin_and_xpos(feats["z_op"], kin, top8.numpy(), device)

        del enc
        torch.cuda.empty_cache()

        all_res[arm] = {
            "label": label,
            "elapsed_sec": round(time.monotonic() - t0, 1),
            "val_reuse_and_shuffle": val_reuse,
            "benchmarks": bm_res,
            "same_bg_and_xpos": same_bg_diag,
        }
        atomic_write_json(all_res, out_path)
        int_str = ""
        if "mean_int_cross_r2" in val_reuse:
            int_str = (
                f" | int_r2(x/self/null/shuf)={val_reuse['mean_int_cross_r2']}/{val_reuse['mean_int_self_r2']}/"
                f"{val_reuse['mean_int_null_r2']}/{val_reuse['mean_int_shuf_r2']} "
                f"(xGain={val_reuse['mean_int_cross_gain_over_null']:+.4f}, xDrop={val_reuse['mean_int_shuf_drop_cross_r2']:+.3f})"
            )
        print(
            f"[D7Offline:{arm}] Done in {all_res[arm]['elapsed_sec']}s | "
            f"val_r2={val_reuse['mean_reuse_soft_r2']} (gain={val_reuse['mean_reuse_gain_over_null']:+.4f}, "
            f"shufDrop={val_reuse['mean_donor_shuffle_drop_r2']:+.3f}){int_str} | "
            f"eRank={val_reuse['pooled_z_op']['erank_tok']} aniso={val_reuse['pooled_z_op']['aniso']} | "
            f"Chain Act/Obj/F1={bm_res['chain']['z_op']['fixed_sign']['act_r2']}/{bm_res['chain']['z_op']['fixed_sign']['obj_r2']}/{bm_res['chain']['z_op']['fixed_sign']['stage_f1_pct']}% | "
            f"Combo Act/Obj/F1={bm_res['combination']['z_op']['fixed_sign']['act_r2']}/{bm_res['combination']['z_op']['fixed_sign']['obj_r2']}/{bm_res['combination']['z_op']['fixed_sign']['stage_f1_pct']}% | "
            f"SameBG={same_bg_diag['fixed_sign']['stage_margin']} xPos={same_bg_diag['fixed_sign']['xPos_mAP_pct']}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
