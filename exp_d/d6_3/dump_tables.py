#!/usr/bin/env python3
"""Print all exact quantitative tables from D6.3 Parts 1-4 for verification & REPORT.md authoring."""

from __future__ import annotations

import json
from pathlib import Path

BASE = Path(__file__).resolve().parent / "outputs"
p1 = json.loads((BASE / "part1_cross_task_reuse/part1_summary.json").read_text())
p2 = json.loads((BASE / "part2_stage_switching/part2_summary.json").read_text())
p3 = json.loads((BASE / "part3_reuse_effectiveness/part3_summary.json").read_text())
p4 = json.loads((BASE / "part4_repr_downstream/part4_summary.json").read_text())

SHOW = [
    ("raw_125hz", "raw_cos"),
    ("lam_base", "z_op_cos"),
    ("d2_e38b", "router"),
    ("d2_e38b", "z_op_cos"),
    ("d3_cell_reuse", "router"),
    ("d3_cell_reuse", "z_op_cos"),
    ("d6_proj", "router"),
    ("d6_proj", "z_op_cos"),
    ("d6_norm", "router"),
    ("d6_norm", "z_op_cos"),
    ("d41_full", "router"),
    ("d41_full", "router_pz"),
    ("d41_full", "z_op_cos"),
    ("d43_unified", "router"),
    ("d43_unified", "router_pz"),
    ("d43_unified", "z_op_cos"),
]

print("=== PART 1A: 5-STAGE NATURAL ALL-STAGE (W%, Top1%, Top16%, Lift_W) ===")
for mk, cn in SHOW:
    d = p1["models"][mk]["channels"][cn]["nat_all"]["all_heldout"]
    ss_w = [d[s]["categories"]["SS_DG"]["weight_pct"] for s in ["approach", "grasp", "carry", "release", "retreat"]]
    ds_w = [d[s]["categories"]["DS_SG"]["weight_pct"] for s in ["approach", "grasp", "carry", "release", "retreat"]]
    g = d["grasp"]["categories"]["SS_DG"]
    r = d["release"]["categories"]["DS_SG"]
    c_ss = d["carry"]["categories"]["SS_DG"]["lift_w"]
    c_ds = d["carry"]["categories"]["DS_SG"]["lift_w"]
    print(
        f"{mk:13s} {cn:9s} | SS_DG W(5st)={ss_w} | DS_SG W(5st)={ds_w} | "
        f"Grp T1/T16/W/L={g['top1_pct']}/{g['top16_pct']}/{g['weight_pct']}/{g['lift_w']}x | "
        f"Rel T1/T16/W/L={r['top1_pct']}/{r['top16_pct']}/{r['weight_pct']}/{r['lift_w']}x | "
        f"Carry L(SS/DS)={c_ss}/{c_ds}x"
    )

print("\n=== PART 1B: BALANCED 3-WAY & 4-WAY (All Held-Out & Test Unseen-10) ===")
for mk, cn in SHOW:
    b3 = p1["models"][mk]["channels"][cn]["bal3_all"]["all_heldout"]
    b3s = p1["models"][mk]["channels"][cn]["bal3_same"]["all_heldout"]
    b3t = p1["models"][mk]["channels"][cn]["bal3_all"]["test_unseen10"]
    b4 = p1["models"][mk]["channels"][cn]["bal4_all"]["all_heldout"]
    b4g = [b4["grasp"]["categories"][c]["weight_pct"] for c in ["SS_SG", "SS_DG", "DS_SG", "DS_DG"]]
    b4r = [b4["release"]["categories"][c]["weight_pct"] for c in ["SS_SG", "SS_DG", "DS_SG", "DS_DG"]]
    print(
        f"{mk:13s} {cn:9s} | Bal3 Grp(T1/W)={b3['grasp']['categories']['SS_DG']['top1_pct']}/{b3['grasp']['categories']['SS_DG']['weight_pct']} "
        f"Rel(T1/W)={b3['release']['categories']['DS_SG']['top1_pct']}/{b3['release']['categories']['DS_SG']['weight_pct']} | "
        f"Bal3Test Grp/Rel W={b3t['grasp']['categories']['SS_DG']['weight_pct']}/{b3t['release']['categories']['DS_SG']['weight_pct']} | "
        f"Bal3Same Grp/Rel W={b3s['grasp']['categories']['SS_DG']['weight_pct']}/{b3s['release']['categories']['DS_SG']['weight_pct']} | "
        f"Bal4 Grp={b4g} Rel={b4r}"
    )

print("\n=== PART 1C: BiB vs Non-BiB AT RELEASE + GOAL-LOC vs CONTAINER CONFUSION ===")
for mk, cn in SHOW:
    db = p1["models"][mk]["channels"][cn]["nat_all"]["bib_all"]["release"]
    dn = p1["models"][mk]["channels"][cn]["nat_all"]["non_bib_all"]["release"]
    db3 = p1["models"][mk]["channels"][cn]["bal3_all"]["bib_all"]["release"]["categories"]["DS_SG"]["weight_pct"]
    dn3 = p1["models"][mk]["channels"][cn]["bal3_all"]["non_bib_all"]["release"]["categories"]["DS_SG"]["weight_pct"]
    glc = db["goal_loc_confusion"]
    opp_gl = round(glc["SS_sameGoalLoc_oppBib"]["weight_pct"] + glc["DS_sameGoalLoc_oppBib"]["weight_pct"], 2)
    ds_bib = db["categories"]["DS_SG"]
    ds_nb = dn["categories"]["DS_SG"]
    print(
        f"{mk:13s} {cn:9s} | Nat BiB: ExactDS={ds_bib['weight_pct']:5.1f}%({ds_bib['lift_w']:5.1f}x) "
        f"OppBibSameGL={opp_gl:5.1f}% (DS={glc['DS_sameGoalLoc_oppBib']['weight_pct']:4.1f}% SS={glc['SS_sameGoalLoc_oppBib']['weight_pct']:4.1f}%) "
        f"SameBib={glc['same_bib']['weight_pct']:5.1f}% SameGL={glc['same_goal_loc']['weight_pct']:5.1f}% | "
        f"Nat NB: ExactDS={ds_nb['weight_pct']:5.1f}%({ds_nb['lift_w']:4.1f}x) | Bal3 BiB/NB={db3:5.1f}%/{dn3:5.1f}%"
    )

print("\n=== PART 2: STAGE SWITCHING (All, Test, BiB, Non-BiB; NatAll vs Bal3All vs Bal3Same) ===")
for mk, cn in SHOW:
    na = p2["models"][mk]["channels"][cn]["nat_all"]["all_heldout"]
    b3a = p2["models"][mk]["channels"][cn]["bal3_all"]["all_heldout"]
    b3s = p2["models"][mk]["channels"][cn]["bal3_same"]["all_heldout"]
    b3_bib = p2["models"][mk]["channels"][cn]["bal3_all"]["bib_all"]
    b3_nb = p2["models"][mk]["channels"][cn]["bal3_all"]["non_bib_all"]
    na_bib = p2["models"][mk]["channels"][cn]["nat_all"]["bib_all"]
    na_nb = p2["models"][mk]["channels"][cn]["nat_all"]["non_bib_all"]
    tm = b3a["timing"]
    print(
        f"{mk:13s} {cn:9s} | NatAll Src/Goal/Sw/Flip={na['src_pref_w']:+.3f}/{na['goal_pref_w']:+.3f}/{na['switch_score_w']:+.3f}/{na['flip_strict_pct']:4.1f}% | "
        f"Bal3All Src/Goal/Sw/Flip/Rob={b3a['src_pref_w']:+.3f}/{b3a['goal_pref_w']:+.3f}/{b3a['switch_score_w']:+.3f}/{b3a['flip_strict_pct']:4.1f}%/{b3a['flip_robust_pct']:4.1f}% | "
        f"Bal3Same Sw/Flip={b3s['switch_score_w']:+.3f}/{b3s['flip_strict_pct']:4.1f}% | "
        f"BiB Nat/Bal3 Flip={na_bib['flip_strict_pct']:4.1f}%/{b3_bib['flip_strict_pct']:4.1f}% | "
        f"NB Nat/Bal3 Flip={na_nb['flip_strict_pct']:4.1f}%/{b3_nb['flip_strict_pct']:4.1f}% | "
        f"t_sw-g/r={tm['t_switch_minus_grasp_med_s']:+.2f}s/{tm['t_switch_minus_rel_med_s']:+.2f}s frac={tm['carry_frac_med']:.2f}"
    )

print("\n=== PART 2 PAIRED TESTS (Selected) ===")
for k, v in p2["paired_tests"]["router_vs_own_zop"].items():
    print("  Router vs z_op", k, "bal3_all:", v["bal3_all"]["switch_w"], "nat_all:", v["nat_all"]["switch_w"])
for k, v in p2["paired_tests"]["vs_lam_and_raw"].items():
    if "zop_vs_lam" in k or "lam_zop_vs_raw" in k:
        print(" ", k, "bal3_all:", v["bal3_all"], "bal3_same:", v["bal3_same"])

print("\n=== PART 3A: FORCED 4-CATEGORY REPLACEMENT (rand_same_stage & router_bal3_top1) ===")
for mk in ["d2_e38b", "d3_cell_reuse", "d6_proj", "d6_norm", "d41_full", "d43_unified"]:
    m3 = p3["models"][mk]["part3a_forced_replacement"]
    for st in ("grasp", "release"):
        c_all = m3["rand_same_stage"]["all"][st]["conditions"]
        c_ss = m3["rand_same_stage"]["ss_sg_covered"][st]["conditions"]
        c_b3 = m3["router_bal3_top1"]["all"][st]["conditions"]
        print(
            f"{mk:13s} {st:7s} | RandGain: Self={c_all['Self']['gain_vs_null']:+.4f} ST={c_all['ST_CrossEp']['gain_vs_null']:+.4f} "
            f"SS_SG(sub)={c_ss['SS_SG']['gain_vs_null']:+.4f} SS_DG={c_all['SS_DG']['gain_vs_null']:+.4f} "
            f"DS_SG={c_all['DS_SG']['gain_vs_null']:+.4f} DS_DG={c_all['DS_DG']['gain_vs_null']:+.4f} "
            f"Shuf={c_all['Donor_Shuffle']['gain_vs_null']:+.4f} ActRtr={c_all['Router_Actual_T1']['gain_vs_null']:+.4f} ActZop={c_all['ZopCos_Actual_T1']['gain_vs_null']:+.4f} | "
            f"Bal3T1(SS_DG/DS_SG/DS_DG)={c_b3['SS_DG']['gain_vs_null']:+.4f}/{c_b3['DS_SG']['gain_vs_null']:+.4f}/{c_b3['DS_DG']['gain_vs_null']:+.4f}"
        )

print("\n=== PART 3B: CONTROLLED PARTIAL-EFFECT REGRESSION (Grasp I_SS & Release I_SG) ===")
for mk in ["d2_e38b", "d3_cell_reuse", "d6_proj", "d6_norm", "d41_full", "d43_unified"]:
    b = p3["models"][mk]["part3b_controlled_regression"]
    g0, g1, g2, g3 = b["grasp"]["M0_unadjusted"], b["grasp"]["M1_ctrl_visual"], b["grasp"]["M2_ctrl_vis_motion"], b["grasp"]["M3_ctrl_full"]
    r0, r1, r2, r3 = b["release"]["M0_unadjusted"], b["release"]["M1_ctrl_visual"], b["release"]["M2_ctrl_vis_motion"], b["release"]["M3_ctrl_full"]
    rloc = b["release"]["M3_goal_loc_vs_exact"]["coefs"]
    print(
        f"{mk:13s} | Grasp β_SS: M0={g0['coefs']['I_SS']['beta']:+.4f} M1={g1['coefs']['I_SS']['beta']:+.4f} "
        f"M2={g2['coefs']['I_SS']['beta']:+.4f} M3={g3['coefs']['I_SS']['beta']:+.4f}(t={g3['coefs']['I_SS']['t']},p={g3['coefs']['I_SS']['p']}) ΔR²={b['grasp']['role_incremental_r2_after_full_ctrl']:.4f} | "
        f"Rel β_SG: M0={r0['coefs']['I_SG']['beta']:+.4f} M1={r1['coefs']['I_SG']['beta']:+.4f} "
        f"M2={r2['coefs']['I_SG']['beta']:+.4f} M3={r3['coefs']['I_SG']['beta']:+.4f}(t={r3['coefs']['I_SG']['t']},p={r3['coefs']['I_SG']['p']}) ΔR²={b['release']['role_incremental_r2_after_full_ctrl']:.4f} | "
        f"Rel Loc/Exact/Bib={rloc['I_same_goal_loc']['beta']:+.4f}/{rloc['I_same_goal_exact']['beta']:+.4f}/{rloc['I_same_bib']['beta']:+.4f}"
    )

print("\n=== PART 3C: PHYSICAL COMPATIBILITY BY CATEGORY & GAIN SENSITIVITY ===")
pc = p3["physical_compatibility"]["by_category_rand_same_stage"]
print("Grasp by category:")
for cn, v in pc["grasp"].items():
    print(f"  {cn:18s}: n={v['n']:4d} dino={v['raw_dino_cos']:.3f} appRMSE={v['traj_app_ee_src_rmse_cm']:.2f}cm ang3D={v['ang_ee_3d_deg']:.1f}° |Δvz|={v['abs_d_vz_cms']:.2f} d_src={v['d_p_src_xy_cm']:.1f}cm")
print("Release (All) by category:")
for cn, v in pc["release"].items():
    print(f"  {cn:18s}: n={v['n']:4d} dino={v['raw_dino_cos']:.3f} preRelRMSE={v['traj_prerel_rmse_cm']:.2f}cm shape={v['traj_prerel_shape_rmse_cm']:.2f} |ΔrelZ|={v['abs_d_ep_rel_dz_cm']:.2f}cm |Δvz|={v['abs_d_ep_pre_vz_cms']:.2f} |Δdecel|={v['abs_d_ep_decel_cms']:.2f} |Δcon|={v['abs_d_contact_before_rel_s']:.3f}s")
print("Release (BiB queries) by category:")
for cn, v in pc["release_bib"].items():
    if v.get("n", 0) == 0:
        continue
    print(f"  {cn:18s}: n={v['n']:4d} preRelRMSE={v['traj_prerel_rmse_cm']:.2f}cm |ΔrelZ|={v['abs_d_ep_rel_dz_cm']:.2f}cm (signed={v['signed_d_ep_rel_dz_cm']:+.2f}) |Δvz|={v['abs_d_ep_pre_vz_cms']:.2f} (signed={v['signed_d_ep_pre_vz_cms']:+.2f}) |Δdxy|={v['abs_d_ep_rel_dxy_cm']:.2f}cm")

print("\nGain within-query Spearman ρ with physical incompatibility at Release (all pairs / within DS_SG):")
for mk in ["d2_e38b", "d3_cell_reuse", "d6_proj", "d6_norm", "d41_full", "d43_unified"]:
    s_all = p3["models"][mk]["part3c_gain_phys_sensitivity"]["release_all_pairs"]
    s_ds = p3["models"][mk]["part3c_gain_phys_sensitivity"]["release_within_DSSG"]
    print(
        f"  {mk:13s} | ALL: dino={s_all['raw_dino_cos']['rho_within_q']:+.3f} ang3D={s_all['ang_ee_3d_deg']['rho_within_q']:+.3f} "
        f"preRel={s_all['traj_prerel_rmse_cm']['rho_within_q']:+.3f} |ΔrelZ|={s_all['abs_d_ep_rel_dz_cm']['rho_within_q']:+.3f} |Δvz|={s_all['abs_d_ep_pre_vz_cms']['rho_within_q']:+.3f} |Δdecel|={s_all['abs_d_ep_decel_cms']['rho_within_q']:+.3f} | "
        f"in-DSSG: dino={s_ds['raw_dino_cos']['rho_within_q']:+.3f} preRel={s_ds['traj_prerel_rmse_cm']['rho_within_q']:+.3f} |ΔrelZ|={s_ds['abs_d_ep_rel_dz_cm']['rho_within_q']:+.3f} |Δvz|={s_ds['abs_d_ep_pre_vz_cms']['rho_within_q']:+.3f}"
    )

print("\n=== PART 3D: BiB vs Non-BiB & 4-LEVEL PRECISION ASYMMETRY ===")
for mk in ["d2_e38b", "d3_cell_reuse", "d6_proj", "d6_norm", "d41_full", "d43_unified"]:
    d = p3["models"][mk]["part3d_bib_precision_asymmetry"]
    rev = d["reversible_same_goal_loc_release"]
    m2 = d["release_2x2_same_goal_loc"]
    pm = d["precision_4x4_gain_release"]
    pf = d["precision_4x4_router_top1_flow_pct"]
    print(
        f"  {mk:13s} | 2x2 SameGL: BiB←BiB={m2['bib_from_bib_exact_DSSG']:+.4f} BiB←NB={m2['bib_from_nb_sameGL']:+.4f} (p={m2['bib_exact_vs_sameGL_oppBib']['p']}) | "
        f"NB←NB={m2['nb_from_nb_exact_DSSG']:+.4f} NB←BiB={m2['nb_from_bib_sameGL']:+.4f} (p={m2['nb_exact_vs_sameGL_oppBib']['p']}) | "
        f"RevSameGL BiB←NB={rev['gain_bib_from_nb']:+.4f} vs NB←BiB={rev['gain_nb_from_bib']:+.4f} (p={rev['paired_diff_bib_minus_nb']['p']})"
    )
    print(
        f"    Router T1 Flow from BiB: to BiB={pf['high_precision_bib']['high_precision_bib']}% small={pf['high_precision_bib']['med_precision_small_obj']}% "
        f"fix={pf['high_precision_bib']['med_precision_fixture']}% tbl={pf['high_precision_bib']['low_precision_table_region']}%"
    )

print("\n=== PART 4: CHANNEL COMPARISON (Router vs z_op vs z_ctx vs full) ===")
for mk in ["raw_125hz", "lam_base", "d2_e38b", "d3_cell_reuse", "d6_proj", "d6_norm", "d41_full", "d43_unified"]:
    chs = p4["channel_comparison"][mk]["channels"]
    parts = []
    for cn in ["raw_cos", "router", "router_pz", "z_op_cos", "z_ctx_cos", "full_cos"]:
        if cn in chs:
            c = chs[cn]
            parts.append(f"{cn}(RelDS={c['nat_all_rel_dssg_w_pct']:.1f}%,Sw3={c['bal3_all_switch_w']:+.3f},BiBSame={c['nat_all_bib_rel_same_bib_w_pct']:.1f}%)")
    print(f"  {mk:13s}: " + " | ".join(parts))

print("\n=== REPRESENTATIVE CASES META ===")
for ck, cv in p2["representative_cases"].items():
    print(f"  {ck:28s}: gid={cv['gid']} is_bib={cv['is_bib']} {cv['src_loc']} -> {cv['goal_exact']} (M={cv['M']}, tg={cv['t_grasp_s']}s, tr={cv['t_release_s']}s)")

print("\n=== PART 3A SUPPLEMENT: LOSS & R2 & GAIN_VS_SHUF ===")
for mk in ["d2_e38b", "d3_cell_reuse", "d6_proj", "d6_norm", "d41_full", "d43_unified"]:
    m3 = p3["models"][mk]["part3a_forced_replacement"]
    for st in ("grasp", "release"):
        c = m3["rand_same_stage"]["all"][st]["conditions"]
        print(
            f"{mk:13s} {st:7s} | Null L={c['Null']['pred_loss']:.4f} R2={c['Null']['pred_r2']:.3f} | "
            f"Shuf L={c['Donor_Shuffle']['pred_loss']:.4f} | "
            f"SS_DG L/R2/Gn/Gs={c['SS_DG']['pred_loss']:.4f}/{c['SS_DG']['pred_r2']:.3f}/{c['SS_DG']['gain_vs_null']:+.4f}/{c['SS_DG']['gain_vs_shuf']:+.4f} | "
            f"DS_SG L/R2/Gn/Gs={c['DS_SG']['pred_loss']:.4f}/{c['DS_SG']['pred_r2']:.3f}/{c['DS_SG']['gain_vs_null']:+.4f}/{c['DS_SG']['gain_vs_shuf']:+.4f} | "
            f"DS_DG L/R2/Gn={c['DS_DG']['pred_loss']:.4f}/{c['DS_DG']['pred_r2']:.3f}/{c['DS_DG']['gain_vs_null']:+.4f}"
        )

print("\n=== PART 3C SUPPLEMENT: ACTUAL MODEL TOP-1 PHYSICAL COMPATIBILITY AT RELEASE ===")
for k, v in p3["physical_compatibility"]["by_model_top1"]["release"].items():
    vb = p3["physical_compatibility"]["by_model_top1"]["release_bib"][k]
    print(
        f"  {k:24s} | ALL: preRel={v['traj_prerel_rmse_cm']:.2f}cm |ΔrelZ|={v['abs_d_ep_rel_dz_cm']:.2f}cm "
        f"|Δvz|={v['abs_d_ep_pre_vz_cms']:.2f} |Δdecel|={v['abs_d_ep_decel_cms']:.2f} | "
        f"BiB: preRel={vb['traj_prerel_rmse_cm']:.2f}cm ΔrelZ={vb['signed_d_ep_rel_dz_cm']:+.2f}cm(|{vb['abs_d_ep_rel_dz_cm']:.2f}|) Δvz={vb['signed_d_ep_pre_vz_cms']:+.2f}"
    )

print("\n=== PART 3D SUPPLEMENT: 4x4 PRECISION DIRECTED GAIN MATRIX (D3-CellReuse vs D4.3-Unified) ===")
for mk in ["d3_cell_reuse", "d43_unified"]:
    pm = p3["models"][mk]["part3d_bib_precision_asymmetry"]["precision_4x4_gain_release"]
    print(f"Model: {mk}")
    for pq, row in pm.items():
        vals = {pd: row[pd]["gain_vs_null"] for pd in row}
        print(f"  Q={pq:26s} -> {vals}")

print("\n=== PART 4 SUPPLEMENT: REUSE-6 CORRELATIONS ===")
for fn, d in p4["correlations_reuse6_models"].items():
    print(f"  {fn:30s}: AllSR={d['all_sr_pct']['spearman_rho']:+.3f} NB_SR={d['non_bib_sr_pct']['spearman_rho']:+.3f} BiB_SR={d['bib_sr_pct']['spearman_rho']:+.3f}")

