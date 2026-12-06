"""Print comprehensive tabular summaries of all E36 Factorized Behavior Space diagnostics."""

from __future__ import annotations

import json
import os
import sys

from . import METRICS_DIR


def main() -> None:
    knn = json.loads((METRICS_DIR / "knn_graph_diagnostics.json").read_text())
    sub = json.loads((METRICS_DIR / "subspace_probe_diagnostics.json").read_text())

    print("================ 1. WITHIN-DATASET GEOMETRY ================")
    for ds, v in knn["within_dataset"].items():
        print(f"Dataset={ds} (N={v['n_clips']}) mean_shift={v['mean_shift_stats']}")
        for m, g in v["geometry"].items():
            print(f"  {m:16s}: eRank={g['effective_rank']:6.2f} top1={g['top1_var_ratio']:.4f} aniso={g['anisotropy']:.5f}")

    print("\n================ 2. WITHIN-DATASET kNN & HARD NEG ================")
    for ds in ("chain", "combination", "rlbench", "libero_unseen"):
        print(f"\n*** {ds} ***")
        rb = knn["within_dataset"][ds]["retrieval_by_repr"]
        for fac in ("motion", "interaction", "phase"):
            r0 = rb["raw"][fac]
            print(f"  [{fac}] rand_ov={r0['overall']['random_baseline_pct']}% rand_xs={r0['cross_scene'].get('random_baseline_pct', '-')}%")
            for m in ("raw", "global_centered", "domain_centered"):
                ov = rb[m][fac]["overall"]
                xs = rb[m][fac]["cross_scene"]
                hn = rb[m][fac]["hard_negative"]
                print(
                    f"    {m:15s} | OV k1/5/10={ov['knn_at_1_pct']:5.1f}/{ov['knn_at_5_pct']:5.1f}/{ov['knn_at_10_pct']:5.1f} mAP={ov['map_pct']:5.1f} | "
                    f"XS k1/5/10={xs.get('knn_at_1_pct',0):5.1f}/{xs.get('knn_at_5_pct',0):5.1f}/{xs.get('knn_at_10_pct',0):5.1f} mAP={xs.get('map_pct',0):5.1f} | "
                    f"HN intr1/5/10={hn.get('intrusion_at_1_pct',0):4.1f}/{hn.get('intrusion_at_5_pct',0):4.1f}/{hn.get('intrusion_at_10_pct',0):4.1f} "
                    f"beatsXS={hn.get('hn_beats_first_xscene_pos_pct',0):4.1f}% medRank(HN/XS)={hn.get('first_hn_rank_median',0):5.1f}/{hn.get('first_xscene_pos_rank_median',0):5.1f} "
                    f"AUC={hn.get('auroc_xscene_pos_vs_samescene_hn',0):.4f} cos(pos/hn/rn)={hn.get('mean_cos_xscene_pos',0):+.3f}/{hn.get('mean_cos_samescene_hn',0):+.3f}/{hn.get('mean_cos_rand_neg',0):+.3f}"
                )

    print("\n================ 3. CROSS-DATASET 6 PAIRS (PHYSICALLY ALIGNED) ================")
    cd = knn["cross_dataset"]
    print("Pooled geom:", cd["pooled_geometry"])
    print("Centroid cos:", cd["centroid_cosines"])
    for m, pv in cd["pooled_6000"].items():
        print(
            f"  POOLED {m:15s}: xds@1/5/10={pv['xds_neighbor_at_1_pct']}/{pv['xds_neighbor_at_5_pct']}/{pv['xds_neighbor_at_10_pct']} | "
            f"dz k5/mAP/xdsP10={pv['motion_dz']['knn_at_5_pct']}/{pv['motion_dz']['map_pct']}/{pv['motion_dz']['xds_pos_in_top10_pct']} | "
            f"i4={pv['interaction_4cls']['knn_at_5_pct']}/{pv['interaction_4cls']['map_pct']}/{pv['interaction_4cls']['xds_pos_in_top10_pct']} | "
            f"st6={pv['phase_stage6']['knn_at_5_pct']}/{pv['phase_stage6']['map_pct']}/{pv['phase_stage6']['xds_pos_in_top10_pct']}"
        )
    print("\nDirected 6 pairs:")
    for pk, pv in cd["directed_6pairs"].items():
        print(f"  {pk} (rand dz={pv['raw']['motion_dz']['random_pct']}%, i4={pv['raw']['interaction_4cls']['random_pct']}%, st6={pv['raw']['phase_stage6']['random_pct']}%):")
        for m in ("raw", "global_centered", "domain_centered"):
            r = pv[m]
            print(
                f"    {m:15s} | dz k1/5/mAP={r['motion_dz']['knn_at_1_pct']:5.1f}/{r['motion_dz']['knn_at_5_pct']:5.1f}/{r['motion_dz']['map_pct']:5.1f} "
                f"dir_k5={r['motion_dir']['knn_at_5_pct']:4.1f} dcos={r['top1_motion_dir_cos']:+.3f} | "
                f"grip_k1={r['interaction_grip']['knn_at_1_pct']:5.1f} ca_k1={r['interaction_contact']['knn_at_1_pct']:5.1f} "
                f"i4 k1/5/mAP={r['interaction_4cls']['knn_at_1_pct']:4.1f}/{r['interaction_4cls']['knn_at_5_pct']:4.1f}/{r['interaction_4cls']['map_pct']:4.1f} | "
                f"st6 k1/5/mAP={r['phase_stage6']['knn_at_1_pct']:4.1f}/{r['phase_stage6']['knn_at_5_pct']:4.1f}/{r['phase_stage6']['map_pct']:4.1f}"
            )

    print("\n================ 4. CHAIN SUBSPACE, PROBES & INLP ABLATION ================")
    ch = sub["chain_subspace_analysis"]
    print("Linear probes:", ch["linear_probes"])
    print("\n3x3 Cross-Factor kNN (Held-out Test):")
    for gname, gv in ch["cross_factor_knn_eval"].items():
        parts = []
        for f in ("motion", "interaction", "phase"):
            ov, xs, hn = gv[f]["overall"], gv[f]["cross_scene"], gv[f]["hard_negative"]
            parts.append(f"{f[:3]}:k5={ov['knn_at_5_pct']:4.1f}/mAP={ov['map_pct']:4.1f}/xs={xs['map_pct']:4.1f}/HN5={hn['intrusion_at_5_pct']:4.1f}/AUC={hn['auroc_xscene_pos_vs_samescene_hn']:.3f}")
        print(f"  {gname:24s} | " + " | ".join(parts))

    print("\nCausal Subspace Ablation (Single-Step + INLP):")
    for k, v in ch["causal_subspace_ablation"].items():
        print(
            f"  {k:28s}: r={v['removed_rank']:3d} var={v['retained_var_pct']:5.1f}% | "
            f"act48={v['motion_act48_r2']:.4f} mv11={v['motion_mv11_r2']:.4f} | "
            f"obj12={v['inter_obj12_r2']:.4f} cs7_F1={v['inter_cs7_f1_pct']:5.1f}% | st8_F1={v['phase_st8_f1_pct']:5.1f}%"
        )

    print("\n================ 5. ZERO-SHOT CROSS-DATASET PROBE TRANSFER (ALIGNED) ================")
    pl = sub["pooled_and_cross_dataset_subspaces"]
    print("Dataset ID probe acc:", pl["dataset_identity_probe_acc_pct"])
    for pk, pv in pl["zero_shot_cross_dataset_probe_transfer"].items():
        print(f"  {pk}:")
        for m in ("raw", "global_centered", "domain_centered"):
            r = pv[m]
            print(
                f"    {m:15s}: dz={r['motion_dz_acc_pct']:5.1f}% dcos={r['motion_dir3d_cos']:+.3f} uz_r={r['motion_uz_corr']:+.3f} | "
                f"ca={r['inter_contact_acc_pct']:5.1f}% grip={r['inter_grip_acc_pct']:5.1f}% i4={r['inter_4cls_acc_pct']:5.1f}% gpF1={r['inter_gphase5_f1_pct']:4.1f}% | "
                f"st6_acc={r['phase_stage6_acc_pct']:5.1f}% st6_F1={r['phase_stage6_f1_pct']:4.1f}%"
            )

    print("\n================ 6. STAGE EVOLUTION (4K -> 6K -> 32K) ================")
    for sk, sv in knn["stage_evolution"].items():
        print(f"  {sk}: {sv}")

    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
