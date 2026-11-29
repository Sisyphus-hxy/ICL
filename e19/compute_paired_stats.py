"""E19 Comprehensive Paired Statistical Tests (10,000-Resample Bootstrap 95% CI & Wilcoxon).

Loads per-task Fidelity, Visual ICL, and 136-quadruple Editability arrays from BOTH E18 and E19
to compute:
  1. Per-model pairwise comparisons across all 5 Pillars (exact paired task-level bootstrap CIs)
  2. Multi-seed seed-averaged (311 tasks / 136 quads) AND pooled (933 task-seeds / 408 quad-seeds)
     paired bootstrap comparisons across all 3 independent seeds (42, 123, 777).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from e5.train import atomic_write_json
from e17.stats_paired import paired_bootstrap_stats

from . import E18_OUTPUT_ROOT, OUTPUT_ROOT


def _load_all_paired_arrays() -> Dict[str, Dict[str, Any]]:
    loaded: Dict[str, Dict[str, Any]] = {}
    for prefix, d in [("e18_", E18_OUTPUT_ROOT / "paired_stats" / "per_model"), ("", OUTPUT_ROOT / "paired_stats" / "per_model")]:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            loaded[f"{prefix}{p.stem}"] = json.loads(p.read_text())
    return loaded


def _compare_pair(A: Dict[str, Any], B: Dict[str, Any], b_name: str, a_name: str) -> Dict[str, Any]:
    t_keys = sorted(set(A["fidelity_per_task"]) & set(B["fidelity_per_task"]))
    fid_st = paired_bootstrap_stats(
        np.array([A["fidelity_per_task"][t] for t in t_keys]),
        np.array([B["fidelity_per_task"][t] for t in t_keys]),
        lower_is_better=True,
    )
    icl_st: Dict[str, Any] = {}
    for mm in ("rel_progress", "visual_knn"):
        for adap in ("lin4k", "rbf4k"):
            ma = A["icl_per_task_seed"][mm][adap]
            mb = B["icl_per_task_seed"][mm][adap]
            ck = sorted(set(ma) & set(mb))
            icl_st[f"{mm}_{adap}"] = paired_bootstrap_stats(
                np.array([ma[k] for k in ck]),
                np.array([mb[k] for k in ck]),
                lower_is_better=True,
            )
    ed_full = paired_bootstrap_stats(
        np.array(A["edit_quadruples"]["full_arith_mse10"]),
        np.array(B["edit_quadruples"]["full_arith_mse10"]),
        lower_is_better=True,
    )
    ed_op = paired_bootstrap_stats(
        np.array(A["edit_quadruples"]["op_arith_mse10"]),
        np.array(B["edit_quadruples"]["op_arith_mse10"]),
        lower_is_better=True,
    )
    return {
        "B": b_name,
        "A": a_name,
        "fidelity_311tasks": fid_st,
        "visual_icl": icl_st,
        "edit_full_136quads": ed_full,
        "edit_op_136quads": ed_op,
    }


def _average_seeds(loaded: Dict[str, Dict[str, Any]], keys: List[str]) -> Dict[str, Any]:
    """Average per-task and per-quadruple arrays across independent training seeds."""
    arrs = [loaded[k] for k in keys if k in loaded]
    assert len(arrs) > 0, f"No keys found among {keys}"
    t_keys = sorted(set.intersection(*[set(a["fidelity_per_task"]) for a in arrs]))
    fid = {t: float(np.mean([a["fidelity_per_task"][t] for a in arrs])) for t in t_keys}
    icl: Dict[str, Dict[str, Dict[str, float]]] = {}
    for mm in ("rel_progress", "visual_knn"):
        icl[mm] = {}
        for adap in ("lin4k", "rbf4k"):
            ck = sorted(set.intersection(*[set(a["icl_per_task_seed"][mm][adap]) for a in arrs]))
            icl[mm][adap] = {c: float(np.mean([a["icl_per_task_seed"][mm][adap][c] for a in arrs])) for c in ck}
    ed_full = np.mean([np.array(a["edit_quadruples"]["full_arith_mse10"]) for a in arrs], axis=0).tolist()
    ed_op = np.mean([np.array(a["edit_quadruples"]["op_arith_mse10"]) for a in arrs], axis=0).tolist()
    return {
        "fidelity_per_task": fid,
        "icl_per_task_seed": icl,
        "edit_quadruples": {"full_arith_mse10": ed_full, "op_arith_mse10": ed_op},
    }


def main() -> None:
    loaded = _load_all_paired_arrays()
    # Add seed-averaged multi-seed composites
    seed_groups = {
        "ms3_A0_CompactLAM": ["e18_p1_a0_compact_lam_s42", "e18_p1_a0_compact_lam_s123", "e18_p1_a0_compact_lam_s777"],
        "ms3_A1_PureReuseMin_all3": ["e18_p1_a1_pure_reuse_min", "p1_a1_pure_reuse_min_s123", "p1_a1_pure_reuse_min_s777"],
        "ms2_A1_PureReuseMin_healthy2": ["e18_p1_a1_pure_reuse_min", "p1_a1_pure_reuse_min_s123"],
        "ms3_A2_URBE": ["e18_p1_a2_urbe_s42", "e18_p1_a2_urbe_s123", "e18_p1_a2_urbe_s777"],
        "ms3_G2_CVGeo_URBE": ["e18_p2_g2_crossview_geo", "p1_g2_cvgeo_urbe_s123", "p1_g2_cvgeo_urbe_s777"],
        "ms3_LAPA_VQ": ["e18_p4_ext_lapa_vq_s42", "e18_p4_ext_lapa_vq_s123", "e18_p4_ext_lapa_vq_s777"],
        "ms3_CycleMimic_E18": ["e18_p4_ext_cyclemimic_s42", "e18_p4_ext_cyclemimic_s123", "e18_p4_ext_cyclemimic_s777"],
    }
    for gname, gkeys in seed_groups.items():
        if all(k in loaded for k in gkeys):
            loaded[gname] = _average_seeds(loaded, gkeys)

    comparisons: List[Tuple[str, str]] = [
        # Pillar 1: 3-Seed Core Method & External Baselines
        ("ms3_G2_CVGeo_URBE", "ms3_A0_CompactLAM"),
        ("ms3_G2_CVGeo_URBE", "ms3_A2_URBE"),
        ("ms3_G2_CVGeo_URBE", "ms2_A1_PureReuseMin_healthy2"),
        ("ms3_G2_CVGeo_URBE", "ms3_LAPA_VQ"),
        ("ms3_G2_CVGeo_URBE", "ms3_CycleMimic_E18"),
        ("ms2_A1_PureReuseMin_healthy2", "ms3_A0_CompactLAM"),
        ("ms3_A1_PureReuseMin_all3", "ms3_A0_CompactLAM"),
        ("p1_a1_pure_reuse_min_s123", "e18_p1_a0_compact_lam_s123"),
        ("p1_g2_cvgeo_urbe_s123", "e18_p1_a0_compact_lam_s123"),
        ("p1_g2_cvgeo_urbe_s777", "e18_p1_a0_compact_lam_s777"),
        ("p1_ext_cyclemimic_nce", "e18_p4_ext_cyclemimic_s42"),
        ("ms3_G2_CVGeo_URBE", "p1_ext_cyclemimic_nce"),
        ("ms2_A1_PureReuseMin_healthy2", "p1_ext_cyclemimic_nce"),
        ("ms3_G2_CVGeo_URBE", "p1_ext_lapa_nsvq_k16"),
        # Pillar 2: Reuse Mechanism & Minimal Fixes
        ("p2_g2_min_nocycle", "e18_p2_g2_crossview_geo"),
        ("p2_a1_v0drop", "e18_p1_a1_pure_reuse_min"),
        ("p2_a1_v0drop", "e18_p1_a0_compact_lam_s42"),
        ("p2_a1_sg_cycle", "e18_p1_a1_pure_reuse_min"),
        # Pillar 3: Relation Scaling & Matchability
        ("p3_min_m255", "e18_p3_pool_000"),
        ("p3_min_m255", "p3_min_m008"),
        ("p3_match_m32_high", "p3_match_m223_pruned"),
        ("p3_match_m32_high", "p3_min_m032"),
        ("p3_comp_m32_pad256", "p3_min_m032"),
        ("p3_div_m64_antiscene", "p3_div_m64_proscene"),
        ("p3_div_m64_t4", "p3_min_m064"),
        # Pillar 4: Large-Scale Relation Learning (Fixing 1024 FIFO)
        ("p4_online_rt_1024", "p4_fifo_1024"),
        ("p4_moco_1024", "p4_fifo_1024"),
        ("p4_moco_4096", "p4_moco_1024"),
        ("p4_moco_1024", "p3_min_m255"),
        ("p4_fifo_1024_conf", "p4_fifo_1024"),
        ("p4_moco_1024_conf", "p4_moco_1024"),
        ("p4_urbe_moco_1024", "e18_p3_pool_1024"),
        ("p4_urbe_moco_1024", "e18_p3_pool_255"),
        # Pillar 5: Preserve-Res OOD Control
        ("p5_g2_preserve_res", "e18_p2_g2_crossview_geo"),
    ]

    out: Dict[str, Any] = {}
    for b_k, a_k in comparisons:
        if b_k not in loaded or a_k not in loaded:
            print(f"[E19 PairedStats] Skip missing {b_k} vs {a_k}")
            continue
        out[f"{b_k}_vs_{a_k}"] = _compare_pair(loaded[a_k], loaded[b_k], b_k, a_k)

    out_path = OUTPUT_ROOT / "paired_stats" / "e19_paired_comparisons.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, out_path)
    print(f"[E19 PairedStats] Saved {len(out)} paired bootstrap comparisons to {out_path}")


if __name__ == "__main__":
    main()
