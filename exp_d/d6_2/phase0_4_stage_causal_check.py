#!/usr/bin/env python3
"""D6.2 Phase 0.4b: Stage-by-Stage Audit of Strictly Causal Step-Level Pairing.

Separates strictly PRE-RELEASE causal steps (`approach`, `grasp`, `carry`: `m < m_release`)
from AT/POST-RELEASE steps (`release`, `retreat`: `m >= m_release`), evaluating BOTH:
  1. Matching of episode-level release attributes (`Core-8`)
  2. Matching of CURRENT-STAGE physical motion (`stage_chunk_attrs`: `ee_disp`, `descent_vz`, `obj_goal_dz`, etc.)
across `s5_train` (u=1.33), `val_u4` (u=4), and `test_u49` (u=49).
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import CHUNK_FRAMES_S4, DINOV2_P4X4_CACHE_DIR
from exp_d.d6_2 import D3_CHUNK_CACHE, D62_GT_DIR, D62_PHASE0_DIR, MACRO_STAGE_NAMES, ensure_dirs
from exp_d.d6_2.phase0_pairing_compat import CORE8_ATTRS, STAGE_CHUNK_ATTRS, _stage_summaries, _unbiased_within_task_var

STAGE_KEYS = STAGE_CHUNK_ATTRS + ["ee_disp_x_cm", "ee_disp_y_cm", "ee_disp_z_cm"]


def main() -> None:
    ensure_dirs()
    t0 = time.monotonic()
    with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
        gt_all: Dict[int, Dict[str, Any]] = pickle.load(f)
    stage_sum = _stage_summaries(gt_all)

    all_gids = sorted(gt_all.keys())
    idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    s4_feats_cpu, loc_gid = idx.load_episodes_to_gpu(all_gids, device=torch.device("cpu"))
    cc = torch.load(D3_CHUNK_CACHE, map_location="cpu", weights_only=False)
    chunk_latents_cpu = cc["chunk_latents"]
    ep_chunk_spans = cc["ep_chunk_spans"]
    del cc

    s4_seq, d3_seq = {}, {}
    for g in all_gids:
        off, L = loc_gid[g]
        sf = s4_feats_cpu[off : off + L].float().mean(dim=(1, 2)).numpy()
        s4_seq[g] = (sf / (np.linalg.norm(sf, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)
        coff, M = ep_chunk_spans[g]
        dm = chunk_latents_cpu[coff : coff + M].float().mean(dim=1).numpy()
        d3_seq[g] = (dm / (np.linalg.norm(dm, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)

    out: Dict[str, Any] = {}
    for pname, split_tag in [("s5_train", "train"), ("val_u4", "val"), ("test_u49", "test")]:
        pgids = [g for g in all_gids if gt_all[g]["split"] == split_tag]
        by_t: Dict[str, List[int]] = defaultdict(list)
        for g in pgids:
            by_t[gt_all[g]["task"]].append(g)

        sw2_c8 = {k: _unbiased_within_task_var(by_t, lambda g, kk=k: gt_all[g][kk]) for k in CORE8_ATTRS}
        sw2_st = {}
        for s in range(5):
            sbt = {t: [g for g in gs if s in stage_sum[g]] for t, gs in by_t.items()}
            sw2_st[s] = {k: _unbiased_within_task_var(sbt, lambda g, kk=k, ss=s: stage_sum[g][ss][kk]) for k in STAGE_KEYS}

        # Collect matched (q, d) per macro_stage for obs_dino and prefix_d3
        pairs_by_method_stage = {
            "causal_step_obs_dino": defaultdict(list),
            "causal_step_prefix_d3": defaultdict(list),
        }
        for t, gids in by_t.items():
            if len(gids) < 2:
                continue
            for i, qg in enumerate(gids):
                qs4 = s4_seq[qg]
                qd3 = d3_seq[qg]
                chunks = gt_all[qg]["chunks"]
                for m_step, ch in enumerate(chunks):
                    st = int(ch["macro_stage"])
                    k_step = min(m_step * CHUNK_FRAMES_S4, len(qs4) - 1)
                    q_obs = qs4[k_step]
                    q_pref = qd3[: m_step + 1]
                    b_od, b_os = -1, -1e18
                    b_pd, b_ps = -1, -1e18
                    for j, dg in enumerate(gids):
                        if j == i:
                            continue
                        so = float((s4_seq[dg] @ q_obs).max())
                        if so > b_os:
                            b_os, b_od = so, dg
                        dd3 = d3_seq[dg]
                        idx_d = np.minimum(np.arange(m_step + 1), len(dd3) - 1)
                        sp = float(np.mean(np.sum(q_pref * dd3[idx_d], axis=-1)))
                        if sp > b_ps:
                            b_ps, b_pd = sp, dg
                    pairs_by_method_stage["causal_step_obs_dino"][st].append((qg, b_od))
                    pairs_by_method_stage["causal_step_prefix_d3"][st].append((qg, b_pd))

        p_res = {}
        for mname, st_map in pairs_by_method_stage.items():
            m_res = {}
            for s in range(5):
                ps = st_map[s]
                if not ps:
                    continue
                # 1) Episode-level release Core-8 r_wt_exact
                c8_rs = []
                for k in CORE8_ATTRS:
                    diff = np.array([gt_all[q][k] - gt_all[d][k] for q, d in ps], dtype=np.float64)
                    c8_rs.append(1.0 - float(np.mean(diff ** 2)) / (2.0 * max(sw2_c8[k], 1e-12)))
                # 2) Same-stage physical motion r_wt_exact
                st_ps = [(q, d) for q, d in ps if s in stage_sum[q] and s in stage_sum[d]]
                st_rs = []
                for k in STAGE_KEYS:
                    diff = np.array([stage_sum[q][s][k] - stage_sum[d][s][k] for q, d in st_ps], dtype=np.float64)
                    st_rs.append(1.0 - float(np.mean(diff ** 2)) / (2.0 * max(sw2_st[s][k], 1e-12)))
                m_res[MACRO_STAGE_NAMES[s]] = {
                    "n_chunks": len(ps),
                    "core8_release_r_wt": round(float(np.mean(c8_rs)), 4),
                    "same_stage_motion_r_wt": round(float(np.mean(st_rs)), 4),
                }
            # Pre-release aggregate (stages 0, 1, 2) vs release/retreat (stages 3, 4)
            pre_ps = st_map[0] + st_map[1] + st_map[2]
            post_ps = st_map[3] + st_map[4]
            for tag, pset in [("pre_release_012", pre_ps), ("at_post_release_34", post_ps)]:
                c8_rs = [
                    1.0 - float(np.mean(np.array([gt_all[q][k] - gt_all[d][k] for q, d in pset]) ** 2)) / (2.0 * max(sw2_c8[k], 1e-12))
                    for k in CORE8_ATTRS
                ]
                m_res[tag] = {"n_chunks": len(pset), "core8_release_r_wt": round(float(np.mean(c8_rs)), 4)}
            p_res[mname] = m_res
        out[pname] = p_res

    out["elapsed_sec"] = round(time.monotonic() - t0, 2)
    out_path = D62_PHASE0_DIR / "phase0_4b_stage_causal_audit.json"
    atomic_write_json(out, out_path)
    print(f"[D6.2 Phase 0.4b DONE] Saved -> {out_path} ({out['elapsed_sec']}s)", flush=True)
    for pname in ("s5_train", "val_u4", "test_u49"):
        print(f"\n=== {pname} ===", flush=True)
        for mname, md in out[pname].items():
            print(f"  [{mname}]", flush=True)
            for sname in ("approach", "grasp", "carry", "release", "retreat", "pre_release_012", "at_post_release_34"):
                if sname not in md:
                    continue
                v = md[sname]
                sm = f" | stage_motion_r={v['same_stage_motion_r_wt']:+.4f}" if "same_stage_motion_r_wt" in v else ""
                print(f"    {sname:20s} (n={v['n_chunks']:4d}) | rel_Core8_r={v['core8_release_r_wt']:+.4f}{sm}", flush=True)


if __name__ == "__main__":
    main()
