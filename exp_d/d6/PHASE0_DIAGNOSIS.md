# D6 Phase 0 Diagnosis Report (Frozen Checkpoints, Zero Retraining)

> **Phase 0 Gate Conclusion**:
> - **Item 3 (Empirical Problem) CONFIRMED**: Starting from identical post-grasp physical states (`N=108`, `35 BiB + 73 Non-BiB`), both `D2 E38-B` (`8.57%`, `p=0.0039` vs LAM) and `D3-CellReuse` (`14.29%`, `p=0.0654` vs LAM) substantially lose bowl-in-bowl (套碗) placement fidelity compared to `LAM_Base` (`34.29%`), with higher release height, `2.2–2.8×` more goal knocking, and higher rim collision failure. Meanwhile `LAM_Base` exhibits clear sensitivity to swapping the placement segment with a same-goal different-execution demo (`-11.43 pp` on BiB), whereas `D3-CellReuse` is flat (`0.00 pp`) on BiB.
> - **Items 1 & 2 (Gradient Path & Conflict Gate) DO NOT SUPPORT the original per-cell `∇_{z_op} L_LAM` projection**: On active cells in 384D `z_op`, `g_reuse_payload` and `g_self = ∇_{z_op} L_LAM` are virtually orthogonal (`cos_mean = +0.0004`, `p10/p90 = [-0.075, +0.075]`, `conflict = 49.95%`), so 1D per-cell conflict projection removes only **`0.09%`** of norm (`proj_retain = 0.9991`, mean relative L2 change `2.35%`) and renders Norm-Matched Reuse (`0.9991×`) indistinguishable from unmodified D3.
> - **Actual Mechanisms Located**:
>   1. **Same-predictor self-vs-cross conflict (`g_self_pred` vs `g_reuse_payload`)**: Measuring conflict against the donor's own future-prediction gradient through the same `forward_pred` reveals **~7× stronger directional spread** (`p10/p90 = [-0.478, +0.489]`, `conflict = 49.2%`, `proj_retain = 0.9655`, **38× larger** projection effect than against `g_lam`).
>   2. **Encoder early-layer parameter conflict**: At parameter level, `∇_θ L_reuse_payload` strongly opposes `∇_θ L_LAM` in `in_norm.weight` (`cos = -0.427`), `temporal_pos_emb` (`-0.237`), `in_norm.bias` (`-0.180`), `camera_emb` (`-0.158`), `st_layer_0` (`-0.119`), and `spatial_pos_emb` (`-0.097`).
>   3. **Stage-3 gradient magnitude dominance**: With `w_lam = 0.1, w_reuse = 1.0`, active-cell Reuse gradients dominate LAM by **`5.82×` median (`7.49×` mean)** (`payload = 3.45×`, `router = 3.79×`), vs only `0.76×` in D2 E38-B.

---

## 1. D3-CellReuse Computation Graph Audit ([phase0_grad_audit.json](file:///data2/huangxiangyun/project/icl/exp_d/d6/outputs/phase0/phase0_grad_audit.json))

Audited on `exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/latest_full.pt` (`step=16,000`, `lambda_anchor_calib=0.4517`):

- **Exact Gradient Path Additivity** (verified to machine precision):
  - `g_lam = g_dyn_full + g_dyn_op + g_future + g_vic_l2` (`max_abs_err = 1.27e-11`, match vs unmodified `b_curr` = `0.0`). `l_state` and `l_rev` have zero gradient wrt forward `z_op`.
  - `g_reuse_total = g_reuse_payload + g_reuse_router_q + g_reuse_router_k` (`max_abs_err = 3.64e-11`), with `g_reuse_payload = g_payload_soft + g_payload_top1` (`max_abs_err = 1.82e-12`).
  - **24/32 Background cells** never enter `D3CellReuseModule` -> `max(|g_reuse_total[bg]|) = 0.0`, `max(|g_reuse_payload[bg]|) = 0.0`.
- **Active Top-8 Cell Unweighted Gradient Norms (`train_mix` batch 0)**:
  - `||g_lam|| = 5.89e-5` (`dyn_op 4.05e-5`, `dyn_full 2.33e-5`, `future 1.09e-5`, `vic_l2 3.32e-8`)
  - `||g_reuse_total|| = 4.25e-5`: `payload = 2.54e-5` (`soft 1.51e-5`, `top1 1.37e-5`), `router_q = 2.74e-5`, `router_k = 1.15e-5`
  - `||g_anchor|| = 6.14e-6`, `||g_reg|| = 3.40e-8`

---

## 2. Per-Cell & Parameter-Level Gradient Conflict Statistics ([phase0_grad_deepcheck.json](file:///data2/huangxiangyun/project/icl/exp_d/d6/outputs/phase0/phase0_grad_deepcheck.json), [phase0_extra_checks.json](file:///data2/huangxiangyun/project/icl/exp_d/d6/outputs/phase0/phase0_extra_checks.json))

### 2.1 Active Top-8 Cells (`train_mix`, 20 batches = 5,120 clips, 40,960 active cells)

| Gradient Pair | `cos` Mean (Med) | `[p10, p90]` | Conflict `%` (`dot<0`) | `cond_neg_cos` | `proj_retain` (`rm%`) | Raw `||a||/||b||` Med | Stage-3 (`w_lam=0.1`) Med |
|---|---:|---|---:|---:|---:|---:|---:|
| **`payload` vs `LAM`** | `+0.0004` (`+0.0000`) | `[-0.075, +0.075]` | `49.95%` | `-0.0467` | `0.9991` (`0.09%`) | `0.345` | **`3.448`** |
| `payload` vs `LAM_dyn` | `+0.0004` (`+0.0001`) | `[-0.075, +0.075]` | `49.95%` | `-0.0467` | `0.9991` (`0.09%`) | `0.345` | `3.447` |
| `reuse_total` vs `LAM` | `+0.0045` (`+0.0035`) | `[-0.117, +0.126]` | `48.25%` | `-0.0762` | `0.9973` (`0.27%`) | `0.582` | **`5.824`** |
| `router` vs `LAM` | `+0.0052` (`+0.0044`) | `[-0.141, +0.150]` | `47.91%` | `-0.0898` | `0.9964` (`0.36%`) | `0.379` | **`3.785`** |
| `anchor` vs `LAM` | `-0.0037` (`-0.0035`) | `[-0.070, +0.062]` | `53.03%` | `-0.0431` | `0.9991` (`0.09%`) | `0.106` | `1.064` |
| **`payload` vs `self_pred` (same `forward_pred`)** | `+0.0084` (`+0.0081`) | **`[-0.478, +0.489]`** | `49.21%` | — | **`0.9655` (`3.45%`)** | — | — |

### 2.2 Stage & BiB / Non-BiB Slicing (`payload` vs `LAM`, active cells)

- **`train_mix` by Macro Stage**:
  - `approach` (`n=15,701`): `cos=+0.0018`, `conflict=49.0%`, `s3_ratio_med=3.15`
  - `grasp` (`n=2,992`): `cos=-0.0004`, `conflict=50.3%`, `s3_ratio_med=4.44`
  - `carry` (`n=18,477`): `cos=-0.0005`, `conflict=50.6%`, `s3_ratio_med=3.65`
  - `release` (`n=2,784`): `cos=-0.0004`, `conflict=50.7%`, `s3_ratio_med=2.71`
- **`combo_balanced` (`BiB` vs `Non-BiB` × Stage)**:
  - `BiB`: approach `-0.0003 (50.8%)`, grasp `+0.0002 (51.0%)`, carry `-0.0002 (49.8%)`, release `-0.0031 (52.5%)`
  - `Non-BiB`: approach `+0.0020 (48.1%)`, grasp `-0.0021 (52.4%)`, carry `-0.0014 (51.0%)`, release `+0.0035 (47.4%)`
- **Stage-3 Net LAM Ascent (`w_reuse*dot / (w_lam*||g_lam||^2) < -1.0`)**: only `1.06%` of active cells for `payload` (`3.49%` on hubs `indeg>=2`), `8.38%` for `reuse_total`.
- **Encoder Parameter-Level Conflict (`payload` vs `LAM`)**:
  - `in_norm.weight = -0.4268`, `temporal_pos_emb = -0.2372`, `in_norm.bias = -0.1802`, `camera_emb = -0.1582`, `st_layer_0 = -0.1191`, `spatial_pos_emb = -0.0970`; deeper layers neutral/positive (`st_layer_2 = +0.0034`, `st_layer_3 = +0.0097`, `temporal_pool = +0.0102`, `spatial_refine = +0.0193`, `out_norm.weight = +0.3655`).

---

## 3. Post-Grasp Paired Rollout Diagnostics (`N=108` Identical Physical States: `35 BiB + 73 Non-BiB`)

Data: [lam_base](file:///data2/huangxiangyun/project/icl/exp_d/d6/outputs/phase0/postgrasp_rollout/lam_base/summary.json), [d2_e38b](file:///data2/huangxiangyun/project/icl/exp_d/d6/outputs/phase0/postgrasp_rollout/d2_e38b/summary.json), [d3_cell_reuse](file:///data2/huangxiangyun/project/icl/exp_d/d6/outputs/phase0/postgrasp_rollout/d3_cell_reuse/summary.json).

### 3.1 Cross-Model Comparison Under `orig` (Identical Post-Grasp States)

| Model | All Cond SR (`N=108`) | **BiB Cond SR (`N=35`)** | Non-BiB Cond SR (`N=73`) | BiB `rel_dxy / rel_dz` | BiB `knock / tip / col_fail` | BiB `wrong_tgt / offset` |
|---|---:|---:|---:|---:|---:|---:|
| **`LAM_Base`** | **`51.85%`** (56/108) | **`34.29%`** (12/35) | `60.27%` (44/73) | `6.29 / 4.51 cm` (`0.0%` high) | `14.3% / 8.6% / 34.3%` | `8.6% / 20.0%` |
| **`D2 E38-B`** | `48.15%` (52/108) | **`8.57%`** (3/35, **`p=0.0039`** vs LAM) | **`67.12%`** (49/73) | `7.09 / 4.61 cm` (`5.7%` high) | `40.0% / 25.7% / 65.7%` | `8.6% / 14.3%` |
| **`D3-CellReuse`** | `48.15%` (52/108) | **`14.29%`** (5/35, `p=0.0654` vs LAM) | `64.38%` (47/73) | `6.53 / 5.66 cm` (`5.7%` high) | `31.4% / 5.7% / 51.4%` | `20.0% / 14.3%` |

### 3.2 Paired Intervention Sensitivity (`mask_place` & `swap_place_exec` vs `orig`)

| Model | Condition | All SR (`Δpp`, McNemar `p`) | BiB SR (`Δpp`) | Non-BiB SR (`Δpp`) | Paired `||Δrel_xy||` / `|Δrel_dz|` | `rel_dxy` / `min_xy` | `knock` (BiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `LAM_Base` | `mask_place` | `0.93%` (`-50.93`, `<1e-15`) | `0.00%` (`-34.29`) | `1.37%` (`-58.90`) | `18.97 / 5.16 cm` | `22.43 / 20.67 cm` | `0.0%` |
| `LAM_Base` | `swap_place_exec` | `40.74%` (`-11.11`, `0.096`) | **`22.86%` (`-11.43`)** | `49.32%` (`-10.96`) | `6.92 / 1.89 cm` | `8.02 / 6.78 cm` | `28.6%` *(2×)* |
| `D2 E38-B` | `mask_place` | `0.00%` (`-48.15`, `<1e-15`) | `0.00%` (`-8.57`) | `0.00%` (`-67.12`) | `21.13 / 5.90 cm` | `24.84 / 22.10 cm` | `0.0%` |
| `D2 E38-B` | `swap_place_exec` | `41.67%` (`-6.48`, `0.248`) | `5.71%` (`-2.86`) | `58.90%` (`-8.22`) | `5.22 / 1.70 cm` | `7.37 / 6.51 cm` | `37.1%` |
| `D3-CellReuse` | `mask_place` | `0.00%` (`-48.15`, `<1e-15`) | `0.00%` (`-14.29`) | `0.00%` (`-64.38`) | `21.93 / 6.70 cm` | `24.51 / 22.49 cm` | `0.0%` |
| `D3-CellReuse` | `swap_place_exec` | `39.81%` (`-8.33`, `0.163`) | **`14.29%` (`0.00`)** | `52.05%` (`-12.33`) | `6.47 / 1.57 cm` | `7.47 / 6.51 cm` | `34.3%` |
