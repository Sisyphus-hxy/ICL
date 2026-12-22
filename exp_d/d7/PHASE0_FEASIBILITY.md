# D7 Phase 0 — Interaction Supervision Feasibility Report

> **Gate Decision: PASS — Proceed to Phase 1 (`Arm A: d7_self_int` vs `Arm B: d7_cross_int`)**
> Strictly zero test-set (`ep_split == 1`) data was loaded or used in Phase 0. All signal diagnostics and probes were conducted solely on the held-out Combination Validation split (`ep_split == 0`: `670` episodes, `134` tasks, `7,031` chunks with `has_next`).

---

## 1. Real Pretraining Batch Candidate Coverage Audit (`B = 256`: 176 Chain + 80 Combo)

Source: [phase0_batch_audit.json](file:///data2/huangxiangyun/project/icl/exp_d/d7/outputs/phase0/phase0_batch_audit.json) (`2,000` exact `D2P4x4DataPool(sampling="random")` batches, `seed=42`, plus `24` real batches audited with frozen `D3-CellReuse` 16K EMA Router).

### 1.1 Within-Batch Candidate Coverage for Combination Queries (`80` Combo clips/batch)

| Query Slice | Regime | `SameSrc (SS)` `cov≥1 (mean)` | `SameGoalExact (SG_ex)` `cov≥1 (mean)` | `CrossLoc_SameCont` `cov≥1 (mean)` | `SameLoc_DiffCont` `cov≥1 (mean)` | Ratio `SLDC / SG_ex` |
|---|---|---:|---:|---:|---:|---:|
| `Combo All` (`160K`) | All-Stage | `99.8% (7.62)` | `95.0% (6.48)` | `52.8% (11.45)` | `60.5% (1.52)` | `0.23×` |
| `Combo BiB` (`18.8K`) | All-Stage | `99.8% (7.41)` | `59.6% (0.94)` | **`99.9% (8.38)`** | **`93.5% (6.46)`** | **`6.89×`** |
| `Combo Non-BiB` (`141K`) | All-Stage | `99.8% (7.65)` | `99.8% (7.22)` | `46.5% (11.86)` | `56.1% (0.86)` | `0.12×` |
| `Combo All` | Same-Stage | `83.2% (2.37)` | `75.7% (2.02)` | `50.1% (3.59)` | `28.9% (0.47)` | `0.23×` |
| `Combo Grasp` | Same-Stage | `58.0% (0.89)` | `52.1% (0.78)` | `46.6% (1.37)` | `14.7% (0.18)` | `0.24×` |
| `Combo Release` | Same-Stage | `55.0% (0.80)` | `48.2% (0.69)` | `45.8% (1.24)` | `12.4% (0.15)` | `0.22×` |
| **`Combo BiB Release`** | **Same-Stage** | `53.5% (0.75)` | **`8.2% (0.09)`** | **`59.0% (0.84)`** | **`47.1% (0.68)`** | **`7.83×`** |

### 1.2 Frozen `D3-CellReuse` Router Behavior in Real `B = 256` Pretraining Batches

- For `Combo BiB Release` queries inside real training batches: `78.5%` of active-cell Router weight lands on Combo donors (`49.4%` same-stage), distributed as **`1.2%` `SG_ex`**, **`14.6%` `CrossLoc_SameContainer` (BiB at other locations)**, and **`10.9%` `SameLoc_DiffContainer` (Non-BiB at the same location)**.
- **Key Structural Finding**: In `91.8%` of real training batches, a BiB release query has **zero** same-stage `SameGoalExact` donor, whereas **`59.0%`** of batches contain same-stage **`CrossLoc_SameContainer`** donors (9.3× more abundant) alongside **`47.1%`** same-stage **`SameLoc_DiffContainer`** confounders (7.8× more abundant). Therefore, an effective interaction signal **must be translation-equivariant across spatial positions** so it can reward cross-location same-container donors while penalizing same-location different-container donors.
- **Active-Cell Camera Distribution (Val)**: `70.3%` (`5.63 / 8`) of D3's Top-8 active cells lie in `cam1 (eye_in_hand_rgb)` and `29.7%` (`2.37 / 8`) in `cam0 (agentview_rgb)` (`release`: `67.4%` wrist, `32.6%` agentview; `99.7%` of chunks include $\ge 1$ wrist active cell).

---

## 2. Local Interaction Signal Feasibility & Incremental Power (VAL ONLY)

Sources: [phase0_interaction_signal.json](file:///data2/huangxiangyun/project/icl/exp_d/d7/outputs/phase0/phase0_interaction_signal.json), [phase0_cell_signal_check.json](file:///data2/huangxiangyun/project/icl/exp_d/d7/outputs/phase0/phase0_cell_signal_check.json).

### 2.1 Why Pure `clip_fut`-Internal Diffs Fail vs Anchor-Referenced Local SSM Diffs

- Pure `clip_fut`-internal changes (`ssm_diff_fut`, `cross_flow_fut`, `motion_coupling_fut`, `raw_dino_fut_vel`) fail at release (`BiB Ex/Opp AUC = 0.469–0.512`, incremental `sameGL_I_same_container ΔR² ≤ 0.0011`), because at the release chunk `m = m_release`, `clip_fut` (`m+1`) captures post-release retreat where the object is already stationary in the container.
- Referencing `clip_fut` (`f_0..f_3`) against Query's **initial static frame $t_0$ (`clip_curr[:, 0]`)**—strictly visible in Query `ctx_0`, with zero access to `clip_curr[:, 1:]`—combined with consecutive step differences inside `clip_fut` ($\Delta A^{\text{ref}}_{k} = A_{f_k} - A_{t_0}$ and $\Delta A^{\text{step}}_\tau = A_{f_{\tau+1}} - A_{f_\tau}$ on view-centered L2-normalized intra-camera 4×4 DINO features) immediately suppresses static background and global DC shifts and exposes the full object-container interaction transition.

### 2.2 Quantitative Comparison on Val (`22,037` Release Pairs, `17,593` Grasp Pairs, Episode-Clustered SE)

| Signal (Pure Video, Zero Labels) | Dim | BiB `Ex vs sGL_Opp` AUC (`d`) | BiB `xLocSameC vs sGL_Opp` AUC | NonBiB `Ex vs sGL_Opp` AUC | Motion-Matched `Ex vs sGL_dC` AUC | `ρ(sGL RMSE / |ΔrelZ|)` | Inc. over `tgt_reuse+M3`: `sGL_Cont` `β (t, ΔR²)` | Inc. `sGL_|ΔrelZ|` `ΔR²` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tgt_reuse` (D3 full 32) | 12,288 | `0.629 (+0.47)` | **`0.325`** *(inv)* | `0.551` | `0.625` | `-0.313 / -0.238` | *(baseline)* | *(baseline)* |
| `tgt_reuse_act` (D3 Top-8 actual) | 12,288 | `0.548 (+0.19)` | **`0.481`** *(inv)* | `0.523` | `0.537` | `-0.146 / -0.119` | `-0.022 (-2.9, 0.0010)` | `0.0014` |
| `raw_dino_ref_diff` (per-cell, non-pairwise) | 98,304 | `0.714 (+0.81)` | **`0.478`** *(inv)* | `0.588` | `0.667` | `-0.351 / -0.224` | `+0.135 (+19.7, 0.0420)` | `0.0508` |
| `ssm_diff_fut` (no $t_0$ ref) | 960 | `0.482 (-0.08)` | `0.530` | `0.501` | `0.489` | `-0.083 / -0.028` | `-0.003 (-0.6, 0.0001)` | `0.0001` |
| `ssm_diff_ref` (full 16×16) | 1,680 | `0.719 (+0.88)` | `0.574` | `0.656` | `0.658` | `-0.255 / -0.250` | `+0.121 (+17.5, 0.0480)` | `0.0512` |
| **`rel3x3_ssm_ref` (Full32)** | **56/cell** | **`0.758 (+1.05)`** | **`0.633`** | **`0.740`** | **`0.717`** | **`-0.232 / -0.280`** | **`+0.157 (+23.2, 0.0862)`** | **`0.0788`** |
| **`rel3x3_ssm_ref` (ActGate Top-8)** | **56/cell** | **`0.664 (+0.61)`** | **`0.584`** | **`0.669`** | **`0.643`** | **`-0.163 / -0.213`** | **`+0.090 (+14.2, 0.0260)`** | **`0.0182`** |
| `rel3x3_ssm_flow` (Full32 / ActGate) | 112/cell | `0.753 / 0.661` | `0.624 / 0.582` | — | — | `-0.253 / -0.278` | `ΔR²=0.0792 / 0.0241` | `0.0744` |
| `rel3x3_ssm_flow_coup` (Full32 / ActGate) | 144/cell | `0.763 / 0.661` | `0.631 / 0.581` | — | — | `-0.246 / -0.277` | `ΔR²=0.0817 / 0.0233` | `0.0751` |

- **Pairwise Local Structure vs Raw Feature Diff**: `raw_dino_ref_diff` (98K dims) still prefers wrong-container same-location over cross-location same-container (`xLoc/Opp AUC = 0.478`), as does `tgt_reuse` (`0.325`) and `tgt_reuse_act` (`0.481`). By contrast, translation-equivariant **`rel3x3_ssm_ref`** (`56D/cell`, 8 immediate 3×3 neighbors around each cell) flips `xLoc/Opp` cleanly above chance (**`0.633` Full32 / `0.584` ActGate**) and delivers **`+0.0862` incremental within-query ΔR²** (`t = +23.2`) for container identity and **`+0.0788` ΔR²** (`t = +15.1`) for release height `|ΔrelZ|` over `tgt_reuse + full M3` controls.
- **Camera Decomposition**: `cam1 (eye_in_hand)` drives container discrimination (`BiB Ex/Opp AUC = 0.716`, `xLoc/Opp = 0.577`), while `cam0 (agentview)` strengthens trajectory sensitivity (`ρ(sGL RMSE) = -0.295`); combining both cameras is strictly superior.

### 2.3 Val 2-Fold Per-Cell FiLM Predictability & Donor Necessity Probe (`rel3x3_ssm_ref`)

Using frozen D3 `(ctx_0, z_op)` in the exact Phase 1 per-active-cell FiLM predictor interface (`ep_idx % 2` train/eval split, zero test leakage):
- **`R²_null = 0.3308`**, **`R²_self = 0.5088`** (`+0.1780` over Null), **`R²_shuf = 0.0622`** (**`Donor Shuffle Drop = +0.4466`**) — confirms strong predictability AND strong Donor Necessity (no Query shortcut).
- **Cross-Task Release Donor Ordering (already on frozen D3 features)**:
  - All release: `DS_SG (+0.00060 vs Null / +0.04116 vs Shuf)` > `SameGL_OppBib (-0.00456 / +0.03588)` > `DS_DG (-0.01367 / +0.02663)`.
  - BiB release: `xLoc_SameBib (-0.00271 / +0.02990)` and `DS_SG (-0.00595 / +0.02417)` both clearly outperform `SameGL_OppBib (-0.01350 / +0.01979)`.

---

## 3. Selected Phase 1 Target & Design Lock

We lock **`rel3x3_ssm_ref` (`56D` per active cell)** as D7's stop-gradient local interaction target:
- Simplest local spatio-temporal self-similarity matrix difference (zero heterogeneous sub-loss weighting, highest `ActGate` & `Full32` incremental container/height ΔR², highest Probe Self R², strongest cross-task BiB separation).
- Normalized by a fixed scalar `target_int_rms` calibrated once before step 4,001; trained with robust `SmoothL1(β=1.0) + 0.25 * (1 - cos)` via a lightweight pretraining-only `D7CellInteractionPredictor` (~0.66M params, discarded on export).
- **Arm A (`d7_self_int`)**: Self-interaction prediction (`ctx_0 + z_op_self -> y_int`), exact same predictor & loss scale, zero Router/cross-demo interaction gradient.
- **Arm B (`d7_cross_int`)**: Cross-demo interaction reuse — independent per-donor interaction error across all `K=16` routed cross-episode candidates weighted by original Router probabilities `W_topk`, updating BOTH original Router and Donor Encoder `z_op`.
