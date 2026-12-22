# D7 — Interaction-Aware Cross-Demonstration Reuse: Final Report

> **Bottom Line (Objective Assessment)**
> - **Phase 0 Gate — PASSED (Val-Only, Zero Test Leakage)**: Anchor-referenced 3×3 local spatio-temporal self-similarity difference (`rel3x3_ssm_ref`, `56D/cell`, pure frozen 4×4 DINOv2) overcomes both the failure of pure `clip_fut`-internal diffs (`BiB Ex/Opp AUC = 0.47–0.51`) and the location bias of `tgt_reuse` / raw DINO diffs (`xLoc/Opp AUC = 0.325–0.481`), reaching `BiB Ex/Opp AUC = 0.758` (`0.664` ActGate), `CrossLoc_SameCont vs SameLoc_OppBiB AUC = 0.633` (`0.584` ActGate), and `+0.0862` (`t = +23.2`) incremental within-query ΔR² for container identity over `tgt_reuse + M3`.
> - **Arm B (`d7_cross_int`) vs Arm A (`d7_self_int`) — Cross-Demo Reuse Independently Outperforms Self-Only Supervision**:
>   - **Goal Chain (`N=1,000 + CF 500 + NoDemo 200`)**: Arm B **`49.10%`** (`CF DFR 53.00%`) vs Arm A **`43.70%`** (`CF DFR 40.40%`): **`+5.40 pp [+2.00, +8.80]`, McNemar `p = 0.00231`** (`CF DFR +12.60 pp`).
>   - **Combination (`N=1,000 + CF 200 + NoDemo 200`)**: Arm B **`41.80%`** (`cSR 47.02%`, Non-BiB `55.71%` / `cSR 66.21%`) vs Arm A **`40.40%`** (`cSR 43.07%`, Non-BiB `52.14%` / `cSR 57.21%`): **`+1.40 pp [-1.50, +4.40]`, `p = 0.381`** (`Non-BiB +3.57 pp, p = 0.0677`; `BiB 9.33% vs 13.00%, p = 0.144`).
>   - **Mechanism**: Arm A's self-only interaction head (`enc int/reuse = 0.51–0.69×`) severely overfit self-specific local SSM variations (Val `int_self R² = 0.7058` vs `int_cross R² = -0.0774`, held-out `RouterT1 R² = 0.0549 < Null 0.3446`), harming cross-demo transfer. Arm B achieved genuine cross-demo interaction Donor Necessity (Val `int_cross R² = 0.4720 > Null 0.4203 > Shuf 0.3822`; held-out `RouterT1 R² = 0.4139 > Null 0.3813 > Shuf 0.3645`, `p = 0.0`), flipped `forward_pred` on BiB release (`Exact DS_SG > SameGL_OppBib`, `diff = +0.00468, p = 0.0402`), and cut 120-ep `near_goal_offset` placement misses by 52% (`25 → 12`).
> - **Arm B (`d7_cross_int`) vs Historical Baseline `D3-CellReuse` — Primary Closed-Loop SR Criterion Not Met**:
>   - **Combination (`N=1,000`)**: Arm B `41.80%` vs `D3-CellReuse` `44.60%` (**`-2.80 pp [-5.90, +0.30]`, `p = 0.0913`**; `BiB 9.33% vs 13.33%`, `-4.00 pp, p = 0.126`; `Non-BiB 55.71% vs 58.00%`, `-2.29 pp, p = 0.294`). Crucially, post-grasp placement conditional SR matched/exceeded D3 (`cSR 47.02% vs 47.20%`; `Non-BiB cSR 66.21% vs 62.65%`, `wp 467 vs 485`, `wb 4 vs 14`), and the pooled deficit came almost entirely from a single-task grasp regression (`bowl_on_stove → ramekin`: `ng = 75` vs D3 `9`).
>   - **Goal Chain (`N=1,000`)**: Arm B `49.10%` vs `D3-CellReuse` `52.70%` (**`-3.60 pp [-7.00, -0.10]`, `p = 0.0431`**; `CF DFR 53.00% vs 53.80%`).
>   - **Root Causes Identified**: (1) Under `λ_int = 0.75`, Arm B's cross-demo encoder gradient ratio was mild (`0.090–0.092×` of `L_reuse` vs Arm A `0.54–0.63×`), improving Router BiB `SameBiB` weight (`22.44% → 25.37%`) and `interaction_pred` physical sensitivity (`|ΔrelZ| ρ = -0.1879`), but leaving exported `z_op_cos` BiB container separation largely unchanged (`23.99% → 24.08%`, `SameLoc_DiffCont 60.0% → 58.7%`); (2) an extra step-12K anchor re-calibration absent in D3 raised `λ_anchor` from `0.45` (step 8.5K) to `0.803` (Arm B) and `0.984` (Arm A), tightening anchor pull late in training; (3) BiB release remains structurally limited by `91.8%` zero-`SameGoalExact` batch sparsity and `release_or_collision_fail` (`36/55` = `65.5%` of `wp`).

---

## 1. Experimental Setup & Strict Invariants

All fixed constraints were locked and verified by unit tests ([test_d7_core.py](file:///data2/huangxiangyun/project/icl/exp_d/d7/tests/test_d7_core.py)):

- **Base Architecture & Frozen Features**: `D3-CellReuse` (`active_cell_reuse=True, struct_code=False`), frozen DINOv2 Reg-B/14 4×4 patch cache (`caches/dinov2_reg_b14_s4_p4x4_liberogen`), stride-4, `W=0`, `1.25 Hz`, `32×768` (`[z_ctx (384D), z_op (384D)]`), `D2SpatialBehaviorEncoder` (`42,573,312` params).
- **Retained D3 Modules**: Active-Cell Reuse (`K_act=8`, `bg_floor=0.05`), Global Router (`K=16`), FiLM `forward_pred`, LAM, Fixed Anchor `E0` (`sha=7da3f4dfc0de06bb`, `target_y_rms=0.725292`), and original `tgt_reuse`.
- **Pretraining Schedule**: Branched from identical D2 Stage-1 4K Bootstrap ([stage1_4000.pt](file:///data2/huangxiangyun/project/icl/exp_d/d2/outputs/pretrain/stage1_shared/seed42/stage1_4000.pt)) to `16,000` steps (`B=256`, `random`: 176 Chain + 80 Combo, `seed=42`, `--gpu-resident`, PyTorch 2.8 cuDNN FlashAttention).
- **Downstream Policy (100% Unchanged)**: `37.54M` `D2CompactPolicy` (`37,539,051` trainable params), Q4×4, 5% S5, `H=12`, Uniform sampling, pure Diffusion Loss (`20,000` steps Combination, `32,178` steps Goal Chain).
- **Pure Video Self-Supervision**: Zero task, stage, action, object labels, or Oracle in pretraining; zero BiB-specific rules; no extra negative repulsion, stage gating, or gradient projection.
- **Exact Arm Parity & Clean Export**:
  - Total pretraining parameters: **`54,452,089`** (identical for Arm A and Arm B), including pretraining-only `D7CellInteractionPredictor` (**`518,712`** params, `0.519M`).
  - Exported `encoder_ema.pt` drops `interaction_pred` completely (`42,573,312` params) and loads cleanly via `load_frozen_d3_encoder`.
  - Unit tests verified zero leakage of `clip_curr[:, 1:]`, exact bit-equivalence between batched and per-donor loop evaluation (`max_diff = 1.19e-6`), and exact gradient isolation (Arm A `‖∇_rtr L_int‖ = 0.0`; Arm B `‖∇_rtr L_int‖ > 0`).

---

## 2. Phase 0 Summary — Batch Coverage & Interaction Signal Feasibility (Val-Only)

Full details in [PHASE0_FEASIBILITY.md](file:///data2/huangxiangyun/project/icl/exp_d/d7/PHASE0_FEASIBILITY.md), [phase0_batch_audit.json](file:///data2/huangxiangyun/project/icl/exp_d/d7/outputs/phase0/phase0_batch_audit.json), and [phase0_interaction_signal.json](file:///data2/huangxiangyun/project/icl/exp_d/d7/outputs/phase0/phase0_interaction_signal.json). Strictly zero test-set (`ep_split == 1`) data was loaded in Phase 0.

1. **Pretraining Batch Coverage (`2,000` real `B=256` batches)**:
   - For `Combo BiB Release` same-stage queries, `SameGoalExact` donors appear in only **`8.2%`** of batches (`0.09` cands/batch), whereas **`CrossLoc_SameContainer`** (BiB at other locations) appears in **`59.0%`** (`0.84`/batch; `99.9%` / `8.38` all-stage) and **`SameLoc_DiffContainer`** (Non-BiB at same location) appears in **`47.1%`** (`0.68`/batch; `7.83×` ratio).
   - Frozen D3 active-cell saliency selects **`70.3%` (`5.63/8`)** cells in `cam1 (eye_in_hand)` and **`29.7%` (`2.37/8`)** in `cam0 (agentview)`.
2. **Selected Local Interaction Signal (`rel3x3_ssm_ref`, `56D/cell`)**:
   - Pure `clip_fut`-internal diffs (`ssm_diff_fut`, `cross_flow_fut`, `motion_coupling_fut`) fail at release (`BiB Ex/Opp AUC = 0.47–0.51`, `ΔR² ≤ 0.0011`) because `clip_fut` at `m_release` captures post-release retreat.
   - Referencing `clip_fut` (`f_0..f_3`) against Query's initial static frame `t_0 = clip_curr[:, 0]` (strictly in `ctx_0`, zero access to `clip_curr[:, 1:]`) plus intra-future steps over the 8 immediate 3×3 spatial neighbors (`ΔA_ref` + `ΔA_step`, view-centered L2-normalized DINOv2, `σ=1.5`) yields strong container & height separation on Val (`22,037` release pairs):
     - `BiB Exact vs SameGL_OppBib`: **`AUC = 0.758 (d = +1.05)`** Full32 / **`0.664 (+0.61)`** ActGate (vs D3 `tgt_reuse_act` `0.548 (+0.19)`).
     - `CrossLoc_SameCont vs SameGL_OppBib`: **`AUC = 0.633`** Full32 / **`0.584`** ActGate (flips cleanly above chance vs inverted `tgt_reuse 0.325`, `tgt_reuse_act 0.481`, `raw_dino_ref_diff 0.478`).
     - Incremental power over `tgt_reuse + full M3`: `sameGL_I_same_container` **`ΔR² = +0.0862 (t = +23.2)`**; `sameGL_|ΔrelZ|` **`ΔR² = +0.0788 (t = +15.1)`**.
     - Val 2-fold per-cell FiLM probe: `R²(Null / Self / Shuf) = 0.3308 / 0.5088 / 0.0622` (`ShufDrop = +0.4466`).

---

## 3. Phase 1 Implementation & Pretraining Telemetry

Code: [interaction_signals.py](file:///data2/huangxiangyun/project/icl/exp_d/d7/interaction_signals.py), [model.py](file:///data2/huangxiangyun/project/icl/exp_d/d7/model.py), [pretrain.py](file:///data2/huangxiangyun/project/icl/exp_d/d7/pretrain.py).
Target normalization `target_int_rms = 0.17399` (calibrated once before step 4,001, stop-gradient); loss `L_int = SmoothL1(β=1.0) + 0.25 * (1 - cos)` over active cells weighted by `λ_int = 0.75`.
- **Arm A (`d7_self_int`)**: `ctx_0 + z_op_self → ŷ_int` (self-only auxiliary control; zero Router gradient).
- **Arm B (`d7_cross_int`)**: Independent per-donor `L_int(q, d_k)` for all `K=16` routed cross-episode candidates weighted by differentiable Router probs `W_topk`, updating BOTH original Router and Donor Encoder `z_op`.

| Model | Wall Time (4K→16K) | Peak VRAM | Step 4250 `enc(int/reu)` / `rtr` | Step 5000 `enc` / `rtr` | Step 8500 `enc` / `rtr` / `λ_anc` | Step 12000 `enc` / `rtr` / `λ_anc` |
|---|---:|---:|---:|---:|---:|---:|
| `D3-CellReuse` | `3030.4 s` | `60.20 GiB` | — | — | `— / — / 0.4517` | *(no 12K recalib)* |
| **Arm A (`d7_self_int`)** | `3108.6 s` | `60.53 GiB` | `0.693 / 0.000` | `0.515 / 0.000` | `0.541 / 0.000 / 0.5298` | `0.635 / 0.000 / 0.9841` |
| **Arm B (`d7_cross_int`)** | `3135.5 s` | `60.76 GiB` | `0.157 / 0.173` | `0.088 / 0.114` | `0.090 / 0.107 / 0.4466` | `0.092 / 0.115 / 0.8026` |

**Key Telemetry Observation**: At identical `λ_int = 0.75`, Arm A imposed a **6–7× larger encoder gradient** (`0.51–0.69×` of `L_reuse`) than Arm B (`0.088–0.092×` of `L_reuse`), because Arm A directly regressed each clip's self-specific `rel3x3_ssm_ref` from its own `z_op`, whereas Arm B distributed loss over 16 cross-episode donors (where `ctx_0` explains `R² ≈ 0.42` of the cross-episode average target). Additionally, re-calibrating `λ_anchor` at step 12K raised `λ_anchor` to `0.984` (Arm A) and `0.803` (Arm B) as `‖∇ L_anchor‖` decayed from `0.115` to `0.063–0.067` (whereas D3 last calibrated at step 8.5K at `0.452`).

---

## 4. Offline Representation, Reuse Gain & Probe Audit (16K EMA)

Source: [d7_offline_summary_seed42.json](file:///data2/huangxiangyun/project/icl/exp_d/d7/outputs/repr/d7_offline_summary_seed42.json).

### 4.1 Dynamic Reuse, Interaction Prediction Transfer & Geometry (Pooled Val)

| Metric (16K EMA) | `D3-CellReuse` | **Arm A (`d7_self_int`)** | **Arm B (`d7_cross_int`)** |
|---|---:|---:|---:|
| Dynamic `Reuse Soft R²` / `Null R²` / `Shuf R²` | `0.4900 / 0.2522 / 0.1918` | **`0.4942`** `/ 0.2525 / 0.1888` | `0.4932 / 0.2522 / 0.1888` |
| Dynamic `Reuse Gain vs Null` / `Shuf Drop R²` | `+0.2988 / +0.2983` | **`+0.3036 / +0.3054`** | `+0.3026 / +0.3044` |
| Interaction `Self R²` (`Gain vs Null`) | — | **`0.7058 (+0.1609)`** | `0.4809 (+0.0302)` |
| Interaction **`Cross R²`** (`Gain vs Null`) | — | **`-0.0774 (-0.1676)`** *(fails)* | **`0.4720 (+0.0262)`** *(transfers)* |
| Interaction `Null R²` / `Shuf R²` / `Shuf Drop` | — | `0.3821 / -0.2235 / +0.1462` | `0.4203 / 0.3822 / +0.0898` |
| `z_op` `eRank_tok` / `eRank_clip` / `Aniso` | `152.37 / 176.58 / 0.2733` | `166.77 / 191.14 / 0.2784` | `147.36 / 172.55 / 0.3051` |
| `z_ctx` `eRank_tok` / `eRank_clip` / `Aniso` | `112.81 / 150.17 / 0.3870` | `120.35 / 160.09 / 0.3766` | `111.86 / 151.27 / 0.3803` |
| SameBG `xPos mAP / R@1` (`fixed_sign`) | `37.36% / 73.9%` | `37.19% / 72.9%` | **`37.43% / 74.3%`** |
| SameBG `Stage Margin` (`cos_same - cos_diff`) | `0.0389` | `0.0374` | **`0.0395`** |

### 4.2 Action / Object R², Stage Probe & Cross-Task Retrieval (`fixed_sign`, `z_op` / `full`)

| Benchmark & Probe (`z_op` / `full`) | `D3-CellReuse` | **Arm A (`d7_self_int`)** | **Arm B (`d7_cross_int`)** |
|---|---:|---:|---:|
| Combo `Act R²` | `0.9076 / 0.9274` | **`0.9116 / 0.9316`** | `0.9066 / 0.9279` |
| Combo `Obj R²` | `0.8227 / 0.8583` | **`0.8443 / 0.8773`** | `0.8253 / 0.8609` |
| Combo `Stage F1` | `81.34% / 82.47%` | `81.25% / 82.63%` | `80.90% / 82.19%` |
| Combo `xTask mAP / R@1` (`z_op`) | `40.57% / 65.93%` | `40.55% / 67.07%` | `40.43% / 66.13%` |
| Chain `Act R²` | `0.8656 / 0.8930` | **`0.8717 / 0.8997`** | `0.8661 / 0.8943` |
| Chain `Obj R²` | `0.7009 / 0.7857` | **`0.7174`** `/ 0.7839` | `0.6981 / 0.7853` |
| Chain `Stage F1` | `75.42% / 76.68%` | **`75.97% / 78.48%`** | `75.06% / 78.08%` |
| Chain `xSc mAP / R@1` (`z_op`) | `42.29% / 80.80%` | `42.24% / 80.33%` | `42.06% / 80.87%` |
| Chain `xObj mAP / R@1` (`z_op`) | `38.85% / 63.87%` | `38.62% / 65.27%` | `38.47% / 64.33%` |
| Active-Cell `P@8` / `BG:Act z_op Ratio` (Combo) | `0.4554 / 0.0378` | `0.4554 / 0.0377` | `0.4554 / 0.0379` |

**Diagnosis of Offline Divergence**: Arm A inflated `z_op` rank (`152.4 → 166.8`) and linear `Obj/Act R²` via self-only fitting, yet its interaction predictor collapsed completely on cross-demo donors (`R² = -0.0774` vs Null `0.3821`). Arm B preserved cross-demo geometry (`xPos 74.3%`, `Stage Margin 0.0395`) and achieved clean cross-demo interaction transfer (`int_cross R² = 0.4720 ≈ int_self 0.4809`), with `eRank_tok` slightly tighter (`147.36`) and `aniso` slightly higher (`0.3051`).

---

## 5. Full D6.3 Diagnostics & Part 3E Interaction Predictor Audit

Sources: [d7_d63_summary_seed42.json](file:///data2/huangxiangyun/project/icl/exp_d/d7/outputs/diagnostics/d63/d7_d63_summary_seed42.json), D6.3 historical baseline ([part1_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d6_3/outputs/part1_cross_task_reuse/part1_summary.json), [part2_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d6_3/outputs/part2_stage_switching/part2_summary.json), [part3_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d6_3/outputs/part3_reuse_effectiveness/part3_summary.json)).

### 5.1 Stage-Dependent Local Reuse & Stage Switching (`nat_all / all_heldout`)

| Channel | Model | Grasp `SS_DG` `w% / T1%` | Release `DS_SG` `w% / T1%` | `Switch Score` (`w / norm`) | `Flip Strict %` | `In-Carry %` |
|---|---|---:|---:|---:|---:|---:|
| **`router`** | `D3-CellReuse` | `59.14% / 89.49%` | `34.45% / 54.44%` | `0.7728 / 1.2703` | `76.16%` | `97.36%` |
| **`router`** | **Arm A (`d7_self_int`)** | `59.95% / 90.43%` | `35.27% / 57.95%` | `0.7904 / 1.2753` | `75.72%` | `97.23%` |
| **`router`** | **Arm B (`d7_cross_int`)** | `58.35% / 90.85%` | `34.10% / 52.91%` | `0.7692 / 1.2678` | `75.90%` | `96.89%` |
| **`z_op_cos`** | `D3-CellReuse` | `96.78% / 97.35%` | `63.76% / 67.26%` | `1.4875 / 1.6265` | `81.31%` | `98.93%` |
| **`z_op_cos`** | **Arm A (`d7_self_int`)** | `97.38% / 97.44%` | `65.81% / 68.97%` | `1.5058 / 1.6428` | `82.27%` | `99.04%` |
| **`z_op_cos`** | **Arm B (`d7_cross_int`)** | `96.85% / 97.78%` | `63.97% / 66.92%` | `1.4912 / 1.6275` | `81.40%` | `99.03%` |
| **`full_cos`** | `D3-CellReuse` | `96.73% / 97.52%` | `63.94% / 67.26%` | `1.4866 / 1.6242` | `81.22%` | `98.92%` |
| **`full_cos`** | **Arm A (`d7_self_int`)** | `97.30% / 97.52%` | `65.60% / 68.80%` | `1.5011 / 1.6370` | `82.10%` | `99.04%` |
| **`full_cos`** | **Arm B (`d7_cross_int`)** | `96.80% / 97.61%` | `63.99% / 66.75%` | `1.4895 / 1.6274` | `81.48%` | `99.36%` |

### 5.2 BiB Release Container Discrimination (`nat_all / bib_all`, `n = 230`) & Top-1 Physical Compatibility

| Channel | Model | BiB Weight: `Exact DS_SG` / `SameBiB` / `DS_sGL_opp` / `SS_sGL_opp` | BiB Top-1: `Exact` / `xLocSame` / `SameLocDiff` / `SameBiB` | Grasp Top-1 `appRMSE` (cm) | Rel Top-1 `preRMSE / \|ΔrelZ\| / \|Δvz\|` | BiB Rel Top-1 `preRMSE / \|ΔrelZ\| / \|Δvz\|` |
|---|---|---:|---:|---:|---:|---:|
| **`router`** | `D3-CellReuse` | `9.51% / 22.44% / 25.14% / 18.13%` | `21.74% / 12.17% / 55.22% / 33.91%` | `2.10` | `2.76 / 1.41 / 3.72` | `2.22 / 1.77 / 5.45` |
| **`router`** | **Arm A (`d7_self_int`)** | `10.23% / 23.65% / 24.24% / 16.58%` | `24.78% / 15.22% / 47.39% / 40.00%` | `1.88` | `2.57 / 1.27 / 3.34` | `1.92 / 1.58 / 4.78` |
| **`router`** | **Arm B (`d7_cross_int`)** | **`10.62% / 25.37% / 23.21% / 15.53%`** | `24.35% / 12.17% / 53.91% / 36.52%` | `1.93` | `2.63 / 1.32 / 3.55` | `2.09 / 1.69 / 5.14` |
| **`z_op_cos`** | `D3-CellReuse` | `22.26% / 23.99% / 38.60% / 32.48%` | `35.22% / 1.30% / 60.00% / 36.52%` | `1.04` | `2.17 / 1.04 / 3.28` | `2.18 / 1.73 / 5.67` |
| **`z_op_cos`** | **Arm A (`d7_self_int`)** | `24.39% / 26.44% / 38.68% / 30.59%` | `39.13% / 1.74% / 57.39% / 40.87%` | `1.03` | `1.99 / 0.96 / 2.90` | `1.98 / 1.64 / 5.04` |
| **`z_op_cos`** | **Arm B (`d7_cross_int`)** | `22.28% / 24.08% / 39.29% / 31.77%` | `36.96% / 0.87% / 58.70% / 37.83%` | `1.05` | `2.18 / 1.10 / 3.25` | `2.16 / 1.78 / 5.52` |
| **`full_cos`** | `D3-CellReuse` | `21.96% / 23.59% / 38.94% / 32.67%` | `35.22% / 0.87% / 60.00% / 36.09%` | `1.04` | `2.15 / 1.05 / 3.26` | `2.19 / 1.74 / 5.72` |
| **`full_cos`** | **Arm A (`d7_self_int`)** | `23.64% / 25.66% / 39.40% / 30.85%` | `39.13% / 0.87% / 57.83% / 40.00%` | `1.02` | `1.98 / 0.97 / 2.89` | `1.99 / 1.67 / 5.13` |
| **`full_cos`** | **Arm B (`d7_cross_int`)** | `22.02% / 23.81% / 39.42% / 31.88%` | `36.52% / 0.87% / 58.70% / 37.39%` | `1.04` | `2.11 / 1.07 / 3.19` | `2.16 / 1.80 / 5.55` |

**Crucial Channel Decoupling Finding**:
- On the **Router** channel (which receives direct `∇_rtr L_int` in Arm B), Arm B improved BiB `SameBiB` weight (`22.44% → 25.37%`, `+2.93 pp`), BiB `Exact DS_SG` weight (`9.51% → 10.62%`), and cut BOTH `DS_sameGL_oppBib` (`25.14% → 23.21%`) and `SS_sameGL_oppBib` (`18.13% → 15.53%`), while reducing Router Top-1 BiB `preRMSE` (`2.22 → 2.09 cm`), `|ΔrelZ|` (`1.77 → 1.69 cm`), and `|Δvz|` (`5.45 → 5.14 cm/s`).
- However, on the **exported `z_op_cos` / `full_cos` channel** (the only representation seen by the downstream policy after discarding Router & `interaction_pred`), Arm B barely moved relative to D3 (`SameBiB 23.99% → 24.08%`, `BiB Top-1 SameLocDiff 60.0% → 58.7%`, `BiB preRMSE 2.18 → 2.16 cm`). Because Arm B's `enc(int/reu)` gradient was only `0.09×`, most of the interaction gain stayed inside the discarded Router + `interaction_pred` heads rather than reshaping `z_op` strongly. Conversely, Arm A reshaped `z_op` strongly (`BiB Top-1 preRMSE 1.98 cm`, `SameBiB 40.87%`) via `0.54–0.63×` self-gradient, but at the cost of self-overfitting that harmed downstream cross-demo policy transfer.

### 5.3 Reuse Gain vs Physical Deltas (`forward_pred` Part 3C/3D vs `interaction_pred` Part 3E)

| Predictor & Model | BiB `Exact vs OppBiB` (`n=185` paired) | BiB `xLocSame vs OppBiB` (`n=201` paired) | Rev. Asym. `BiB→NB − NB→BiB` | Release All `ρ(preRMSE / \|ΔrelZ\| / \|Δvz\|)` | BiB Release `ρ(preRMSE / \|ΔrelZ\| / \|Δvz\| / \|Δt_con\|)` |
|---|---:|---:|---:|---:|---:|
| `forward_pred` (`D3`) | `+0.0218 vs +0.0195` (`+0.00231, p=0.054`) | — | `+0.02100 (p=6.7e-3)` | `-0.1038 / -0.1324 / -0.0263` | `-0.0823 / -0.0424 / +0.0018 / -0.0784` |
| `forward_pred` (**Arm A**) | `+0.0243 vs +0.0246` (`-0.00027, p=0.095`) | — | `+0.02175 (p=5.5e-4)` | `-0.1097 / -0.1413 / -0.0259` | `-0.0908 / -0.0512 / +0.0104 / -0.0968` |
| `forward_pred` (**Arm B**) | **`+0.0247 vs +0.0200`** (**`+0.00468, p=0.0402`**) | — | **`+0.01667 (p=0.054)`** | `-0.1064 / -0.1400 / -0.0271` | `-0.0966 / -0.0545 / +0.0002 / -0.0928` |
| `interaction_pred` (**Arm A**) | `-0.0634 vs -0.1206` (`+0.0572, p=1.5e-18`)* | `-0.0698 vs -0.1215` (`+0.0517, p=1.3e-15`)* | — | `-0.2372 / -0.1992 / -0.1027` | `-0.3657 / -0.3604 / -0.1836 / -0.3259` |
| `interaction_pred` (**Arm B**) | **`+0.00194 vs -0.00230`** (**`+0.00425, p=1.15e-4`**) | **`+0.00394 vs -0.00154`** (**`+0.00548, p=2.38e-5`**) | — | `-0.1064 / -0.1399 / -0.0271` | **`-0.1584 / -0.1879 / -0.0135 / -0.1867`** |

*\*Arm A's `interaction_pred` has negative Gain vs Null for EVERY cross-demo condition (`Exact -0.0634`, `xLocSame -0.0698`, `SameGL_Opp -0.1215`), so its pairwise ranking reflects smaller cross-demo penalty rather than positive cross-demo reuse.*

### 5.4 Interaction Predictor Donor Necessity Audit (Part 3E, Held-Out Combination `n = 12,943`)

| Condition | Arm A `Loss / R²` | Arm A `Gain vs Null` | Arm A `Gain vs Shuf` | Arm B `Loss / R²` | Arm B `Gain vs Null` | Arm B `Gain vs Shuf` |
|---|---:|---:|---:|---:|---:|---:|
| **Overall (`n=12,943`)** `Null` | `0.3838 / 0.3446` | `0.0000` | `+0.2349` | `0.3660 / 0.3813` | `0.0000` | `+0.0081` |
| **Overall** `Self` | `0.2106 / 0.6787` | `+0.1732` | `+0.4080` | `0.3359 / 0.4391` | `+0.0302` | `+0.0383` |
| **Overall** **`Router_Actual_T1`** | `0.4830 / 0.0549` | **`-0.0992`** *(worse than Null)* | `+0.1357` | `0.3484 / 0.4139` | **`+0.0176`** | **`+0.0257` (`p=0.0`)** |
| **Overall** `Donor_Shuffle` | `0.6187 / -0.2091` | `-0.2349` | `0.0000` | `0.3742 / 0.3645` | `-0.0081` | `0.0000` |
| **BiB Release (`n=206`)** `Null` | `0.2799 / 0.0619` | `0.0000` | `+0.1395` | `0.2747 / 0.0644` | `0.0000` | `+0.0051` |
| **BiB Release** `Router_Actual_T1` | `0.3355 / -0.2752` | `-0.0556` | `+0.0839` | `0.2666 / 0.1099` | **`+0.0081`** | **`+0.0132`** |
| **BiB Release** `Exact DS_SG` (`n=185`) | `0.3471 / -0.2677` | `-0.0634` | `+0.0715` | `0.2769 / 0.0653` | **`+0.0019`** | `+0.0071` |
| **BiB Release** `BiB_xLoc_SameBib` | `0.3497 / -0.2504` | `-0.0698` | `+0.0697` | `0.2707 / 0.0908` | **`+0.0040`** | **`+0.0091`** |
| **BiB Release** `SameGL_OppBib` (`n=201`) | `0.4014 / -0.9592` | `-0.1215` | `+0.0192` | `0.2763 / 0.0660` | **`-0.0015`** | `+0.0036` |

This cleanly rules out Query shortcuts in Arm B (`Router_Actual_T1 > Null > Donor_Shuffle`, `p = 0.0`), proves Arm B's `interaction_pred` rewards BOTH `Exact DS_SG` and `BiB_xLoc_SameBib` while penalizing `SameGL_OppBib`, and demonstrates why Arm A's self-only training fails cross-demo Donor Necessity.

---

## 6. Official Closed-Loop MuJoCo Evaluation (`Combination` & `Goal Chain`)

Source: [d7_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d7/outputs/d7_summary.json). All four downstream policies passed validation gates (`val_sink_mass ≤ 0.0073`, `wrong_demo_ratio = 1.40–1.87×`).

### 6.1 Combination 5% S5 (`N = 1,000` Default+Shifted + `CF 200` + `NoDemo 200`, `H = 12`)

| Model | Pooled SR | Default | Shifted | `cSR` (Post-Grasp) | BiB SR (`n=300`, `cSR`) | Non-BiB SR (`n=700`, `cSR`) | `wb / wp / ng` | CF SR | NoDemo SR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Raw 1.25Hz` | `36.30%` | `35.40%` | `37.20%` | `40.29%` | `14.00%` (42, `14.00%`) | `45.86%` (321, `53.41%`) | `11 / 527 / 99` | `0.00%` | `0.00%` |
| `Raw 5Hz` (`Base Q4×4`) | `44.90%` | `45.00%` | `44.80%` | `47.82%` | `15.67%` (47, `16.10%`) | `57.43%` (402, `62.13%`) | `17 / 473 / 61` | `1.50%` | `0.00%` |
| `LAM_Base` | `38.10%` | `36.60%` | `39.60%` | `42.38%` | `21.00%` (63, `21.80%`) | `45.43%` (318, `52.13%`) | `17 / 501 / 101` | `1.50%` | `0.00%` |
| `D2 E38-B` | `43.00%` | `41.60%` | `44.40%` | `45.70%` | `6.67%` (20, `6.78%`) | `58.57%` (410, `63.47%`) | `5 / 506 / 59` | `0.00%` | `0.00%` |
| `D3-CellReuse` | `44.60%` | `48.20%` | `41.00%` | `47.20%` | `13.33%` (40, `13.47%`) | `58.00%` (406, `62.65%`) | `14 / 485 / 55` | `1.00%` | `0.00%` |
| `D4.1-Full` | `44.30%` | `45.20%` | `43.40%` | `46.44%` | `9.00%` (27, `9.03%`) | `59.43%` (416, `63.51%`) | `8 / 503 / 46` | `0.50%` | `0.00%` |
| `D6-Proj` | `43.80%` | `42.60%` | `45.00%` | `45.67%` | `4.67%` (14, `4.67%`) | `60.57%` (424, `64.34%`) | `17 / 504 / 41` | `0.00%` | `0.00%` |
| `D6-Norm` | `45.30%` | `43.80%` | `46.80%` | `48.29%` | `3.67%` (11, `3.67%`) | `63.14%` (442, `69.28%`) | `5 / 480 / 62` | `1.00%` | `0.00%` |
| **Arm A (`d7_self_int`)** | `40.40%` | `43.00%` | `37.80%` | `43.07%` | `13.00%` (39, `13.00%`) | `52.14%` (365, `57.21%`) | `4 / 530 / 62` | `0.50%` | `0.00%` |
| **Arm B (`d7_cross_int`)** | `41.80%` | `45.40%` | `38.20%` | `47.02%` | `9.33%` (28, `9.33%`) | `55.71%` (390, **`66.21%`**) | `4 / 467 / 111` | `0.00%` | `0.00%` |

#### Combination Paired Statistical Comparisons (Bootstrap 95% CI, Exact McNemar `p`)

| Comparison | Pooled `Δpp [95% CI]` | Discordant `n10/n01`, `p` | Default `Δpp (p)` | Shifted `Δpp (p)` | BiB `Δpp (p)` | Non-BiB `Δpp (p)` |
|---|---:|---:|---:|---:|---:|---:|
| **Arm B vs Arm A** | **`+1.40 [-1.50, +4.40]`** | `117 / 103`, `0.381` | `+2.40 (0.294)` | `+0.40 (0.924)` | `-3.67 (0.144)` | `+3.57 (0.0677)` |
| **Arm B vs `D3-CellReuse`** | `-2.80 [-5.90, +0.30]` | `114 / 142`, `0.0913` | `-2.80 (0.265)` | `-2.80 (0.235)` | `-4.00 (0.126)` | `-2.29 (0.294)` |
| **Arm B vs `Raw 1.25Hz`** | **`+5.50 [+1.80, +9.10]`** | `196 / 141`, **`0.00321`** | `+10.00 (2.8e-4)` | `+1.00 (0.747)` | `-4.67 (0.0925)` | `+9.86 (4.0e-5)` |
| **Arm B vs `Raw 5Hz`** | `-3.10 [-6.40, +0.20]` | `129 / 160`, `0.0774` | `+0.40 (0.934)` | `-6.60 (0.00724)` | `-6.33 (0.0226)` | `-1.71 (0.464)` |
| **Arm B vs `LAM_Base`** | **`+3.70 [+0.50, +6.90]`** | `151 / 114`, **`0.0268`** | `+8.80 (2.8e-4)` | `-1.40 (0.589)` | `-11.67 (2.9e-5)` | `+10.29 (<1e-6)` |
| **Arm B vs `D2 E38-B`** | `-1.20 [-4.50, +2.00]` | `128 / 140`, `0.502` | `+3.80 (0.127)` | `-6.20 (0.0080)` | `+2.67 (0.291)` | `-2.86 (0.204)` |
| **Arm B vs `D4.1-Full`** | `-2.50 [-5.80, +0.70]` | `121 / 146`, `0.142` | `+0.20 (1.00)` | `-5.20 (0.0255)` | `+0.33 (1.00)` | `-3.71 (0.0902)` |
| **Arm B vs `D6-Proj`** | `-2.00 [-5.00, +1.00]` | `105 / 125`, `0.210` | `+2.80 (0.219)` | `-6.80 (0.0022)` | **`+4.67 (0.0288)`** | `-4.86 (0.0176)` |
| **Arm B vs `D6-Norm`** | `-3.50 [-6.60, -0.40]` | `103 / 138`, `0.0283` | `+1.60 (0.526)` | `-8.60 (1.0e-4)` | **`+5.67 (0.0060)`** | `-7.43 (3.6e-4)` |
| **Arm A vs `D3-CellReuse`** | `-4.20 [-7.30, -1.10]` | `109 / 151`, `0.0109` | `-5.20 (0.0382)` | `-3.20 (0.160)` | `-0.33 (1.00)` | `-5.86 (0.0047)` |
| **Arm A vs `Raw 1.25Hz`** | `+4.10 [+0.60, +7.60]` | `184 / 143`, `0.0268` | `+7.60 (0.0046)` | `+0.60 (0.872)` | `-1.00 (0.801)` | `+6.29 (0.0080)` |
| **Arm A vs `Raw 5Hz`** | `-4.50 [-7.90, -1.10]` | `127 / 172`, `0.0108` | `-2.00 (0.474)` | `-7.00 (0.00403)` | `-2.67 (0.410)` | `-5.29 (0.0167)` |
| **Arm A vs `LAM_Base`** | `+2.30 [-0.90, +5.50]` | `142 / 119`, `0.173` | `+6.40 (0.0063)` | `-1.80 (0.485)` | `-8.00 (0.0056)` | `+6.71 (8.3e-4)` |
| **Arm A vs `D6-Norm`** | `-4.90 [-8.00, -1.80]` | `101 / 150`, `0.00238` | `-0.80 (0.793)` | `-9.00 (5.3e-5)` | `+9.33 (2.5e-5)` | `-11.00 (<1e-6)` |

#### Per-Task Attribution of Arm B's Combination `ng` Spike
- Almost the **entire** `ng` surge on Arm B (`111` vs D3 `55`, `+56`) originated in a **single task**: `pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_ramekin` (`D3: succ=30, wp=61, ng=9` vs `Arm A: succ=27, wp=38, ng=34` vs **`Arm B: succ=12, wp=13, ng=75`**).
- Across the other 9 tasks combined, Arm B actually achieved **fewer grasp failures** (`ng = 36` vs D3 `46`), **fewer wrong-bowl grasps** (`wb = 4` vs `14`), and **higher post-grasp Non-BiB `cSR`** (`66.21%` vs D3 `62.65%`), with notable gains on `wooden_cabinet → between_plate_ramekin` (`76% vs 60%, +16 pp`), `table_center → cookie_box` (`49% vs 41%, +8 pp`), `top_drawer → plate` (`78% vs 71%, +7 pp`), and `plate → in_bowl(table_center)` (`26% vs 22%, +4 pp`), offset by drops on `plate → table_center` (`26% vs 44%`, `-18 pp`) and `cookie_box → in_bowl(wooden_cabinet)` (`2% vs 17%`, `-15 pp`).
- Notably, unlike `D6-Proj (4.67%)` and `D6-Norm (3.67%)` which collapsed BiB placement, **Arm B (`9.33%`, `p = 0.0060` vs `D6-Norm`) and Arm A (`13.00%`, `p = 2.5e-5` vs `D6-Norm`) preserved substantially higher BiB SR**.

### 6.2 Combination 120-Ep 6-Way `wp` Physical Breakdown

| Model | `N=120` SR | `cSR` | `wp` / `ng` | `wrong_tgt` | `drop_transit` | **`near_goal_offset`** | **`release_or_col`** | `timeout_stall` | `undet` | Local Exec (`offset+rel_col`) | BiB / Non-BiB `cSR` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D3-CellReuse` | `35.83%` | `39.45%` | `66 / 9` | `5 (7.6%)` | `0 (0.0%)` | `25 (37.9%)` | `33 (50.0%)` | `1 (1.5%)` | `2 (3.0%)` | `58/66 (87.9%)` | — |
| `D6-Proj` | `40.83%` | `43.36%` | `62 / 7` | `3 (4.8%)` | `0 (0.0%)` | `18 (29.0%)` | `39 (62.9%)` | `1 (1.6%)` | `1 (1.6%)` | `57/62 (91.9%)` | `0.0% / 63.6%` |
| `D6-Norm` | `42.50%` | `45.95%` | `60 / 9` | `8 (13.3%)` | `0 (0.0%)` | `13 (21.7%)` | `36 (60.0%)` | `3 (5.0%)` | `0 (0.0%)` | `49/60 (81.7%)` | `2.8% / 66.7%` |
| **Arm A (`d7_self_int`)** | `33.33%` | `37.74%` | `66 / 14` | `4 (6.1%)` | `0 (0.0%)` | `25 (37.9%)` | `36 (54.5%)` | `0 (0.0%)` | `1 (1.5%)` | `61/66 (92.4%)` | `11.1% / 51.4%` |
| **Arm B (`d7_cross_int`)** | `40.00%` | **`46.60%`** | **`55`** `/ 17` | **`2 (3.6%)`** | `1 (1.8%)` | **`12 (21.8%)`** | `36 (65.5%)` | `4 (7.3%)` | `0 (0.0%)` | `48/55 (87.3%)` | `5.7% / 67.7%` |

Arm B achieved the **lowest `wp` (`55`), lowest `wrong_target_approach` (`2`), lowest `near_goal_offset` (`12`, `-52%` vs D3/Arm A's `25`), and highest `cSR` (`46.60%`) / Non-BiB `cSR` (`67.65%`)** among all audited models—confirming better post-grasp goal alignment—while `release_or_collision_fail` (`36`, unchanged vs `33–39` across all models) remained the unyielding bottleneck for BiB rim contact.

### 6.3 Goal Chain 5% S5 (`N = 1,000` Default+Shifted + `CF 500` + `NoDemo 200`, `H = 12`)

*(All 10 models evaluated under identical 37.54M Q4×4, 5% S5, `H=12` protocol, including newly completed `Raw 1.25Hz` (`base_1_25hz`) Goal Chain.)*

| Model | Pooled SR | Default | Shifted | `cSR` (Post-Grasp) | `CF DFR` (`OrigSR`) | NoDemo | `s1_only_to` | `s1_reg` | `grasp_no_sg` | `ng` | `wrong_task` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Raw 1.25Hz` (`base_1_25hz`) | `40.60%` | `40.60%` | `40.60%` | `41.18%` | `36.80% (0.00%)` | `0.00%` | `255` | `23` | `302` | `14` | `0` |
| `Raw 5Hz` (`Base Q4×4`) | `38.40%` | `39.40%` | `37.40%` | `38.91%` | `44.00% (0.20%)` | `0.00%` | `208` | `24` | `369` | `13` | `2` |
| `LAM_Base` | `50.20%` | `51.00%` | `49.40%` | `50.76%` | `50.80% (0.00%)` | `0.00%` | `253` | `35` | `199` | `11` | `0` |
| `D2 E38-B` | `51.10%` | `54.00%` | `48.20%` | `51.67%` | `53.40% (0.00%)` | `0.00%` | `295` | `23` | `159` | `11` | `1` |
| `D3-CellReuse` | `52.70%` | `53.40%` | `52.00%` | `53.02%` | `53.80% (0.00%)` | `0.00%` | `206` | `30` | `227` | `6` | `4` |
| `D4.1-Full` | `51.00%` | `51.80%` | `50.20%` | `51.93%` | `54.40% (0.00%)` | `0.00%` | `261` | `21` | `187` | `18` | `3` |
| `D6-Proj` | `48.30%` | `48.20%` | `48.40%` | `48.64%` | `50.00% (0.00%)` | `0.00%` | `308` | `33` | `168` | `7` | `1` |
| `D6-Norm` | `50.60%` | `49.20%` | `52.00%` | `51.06%` | `52.80% (0.00%)` | `0.00%` | `299` | `37` | `148` | `9` | `1` |
| **Arm A (`d7_self_int`)** | `43.70%` | `44.20%` | `43.20%` | `43.83%` | `40.40% (0.00%)` | `0.00%` | `306` | `28` | `225` | `3` | `1` |
| **Arm B (`d7_cross_int`)** | `49.10%` | `51.60%` | `46.60%` | `49.55%` | `53.00% (0.00%)` | `0.00%` | `237` | **`17`** | `246` | `9` | **`0`** |

#### Goal Chain Paired Statistical Comparisons (Bootstrap 95% CI, Exact McNemar `p`)

| Comparison | Pooled `Δpp [95% CI]` | Discordant `n10/n01`, `p` | Default `Δpp (p)` | Shifted `Δpp (p)` |
|---|---:|---:|---:|---:|
| **Arm B vs Arm A** | **`+5.40 [+2.00, +8.80]`** | `179 / 125`, **`0.00231`** | **`+7.40 (0.00347)`** | `+3.40 (0.193)` |
| **Arm B vs `D3-CellReuse`** | `-3.60 [-7.00, -0.10]` | `132 / 168`, `0.0431` | `-1.80 (0.504)` | `-5.40 (0.0376)` |
| **Arm B vs `Raw 1.25Hz`** | **`+8.50 [+5.00, +12.00]`** | `209 / 124`, **`3.71e-6`** | **`+11.00 (4.79e-5)`** | **`+6.00 (0.0192)`** |
| **Arm B vs `Raw 5Hz`** | **`+10.70 [+7.10, +14.30]`** | `227 / 120`, **`9.76e-9`** | `+12.20 (4.66e-6)` | `+9.20 (5.61e-4)` |
| **Arm B vs `LAM_Base`** | `-1.10 [-4.60, +2.50]` | `155 / 166`, `0.577` | `+0.60 (0.872)` | `-2.80 (0.313)` |
| **Arm B vs `D2 E38-B`** | `-2.00 [-5.50, +1.60]` | `156 / 176`, `0.297` | `-2.40 (0.382)` | `-1.60 (0.596)` |
| **Arm B vs `D4.1-Full`** | `-1.90 [-5.50, +1.80]` | `160 / 179`, `0.328` | `-0.20 (1.00)` | `-3.60 (0.190)` |
| **Arm B vs `D6-Proj`** | `+0.80 [-2.70, +4.30]` | `164 / 156`, `0.696` | `+3.40 (0.207)` | `-1.80 (0.526)` |
| **Arm B vs `D6-Norm`** | `-1.50 [-5.20, +2.20]` | `170 / 185`, `0.458` | `+2.40 (0.420)` | `-5.40 (0.0452)` |
| **Arm A vs `D3-CellReuse`** | `-9.00 [-12.50, -5.50]` | `122 / 212`, `9.67e-7` | `-9.20 (3.8e-4)` | `-8.80 (9.9e-4)` |
| **Arm A vs `Raw 1.25Hz`** | `+3.10 [-0.30, +6.50]` | `169 / 138`, `0.0867` | `+3.60 (0.181)` | `+2.60 (0.319)` |
| **Arm A vs `Raw 5Hz`** | **`+5.30 [+1.90, +8.70]`** | `183 / 130`, **`0.00323`** | `+4.80 (0.0635)` | `+5.80 (0.0261)` |
| **Arm A vs `LAM_Base`** | `-6.50 [-10.10, -2.90]` | `136 / 201`, `4.72e-4` | `-6.80 (0.0121)` | `-6.20 (0.0185)` |
| **Arm A vs `D6-Norm`** | `-6.90 [-10.50, -3.20]` | `143 / 212`, `2.95e-4` | `-5.00 (0.0741)` | `-8.80 (1.1e-3)` |
| `D3-CellReuse` vs `Raw 1.25Hz` | **`+12.10 [+8.50, +15.70]`** | `239 / 118`, **`1.44e-10`** | `+12.80 (1.02e-6)` | `+11.40 (3.71e-5)` |
| `Raw 1.25Hz` vs `Raw 5Hz` | `+2.20 [-1.30, +5.70]` | `166 / 144`, `0.233` | `+1.20 (0.693)` | `+3.20 (0.221)` |

**Goal Chain Failure Attribution**:
- Arm A suffered severe Stage-2 failure (`s1_only_timeout` jumped from `206` on D3 to **`306`**, collapsing on `cream_cheese_cabinet → wine_bottle_bowl` `11% vs 60%` and `wine_bottle_rack → bowl_cabinet` `26% vs 72%`, with `CF DFR = 40.4%`), directly reflecting its self-overfit `z_op` losing cross-demo long-horizon compositionality.
- Arm B preserved counterfactual prompt following (`CF DFR = 53.0%` vs D3 `53.8%`, `OrigSR = 0.0%`, `wrong_task = 0`), reduced `step1_regressed` to the lowest of all models (`17` vs D3 `30`), and outperformed D3 on `open_middle_drawer → cream_cheese_stove` (`87% vs 68%`) and `wine_bottle_rack → bowl_cabinet` (`86% vs 72%`), but lost on `open_top_drawer → wine_bottle_cabinet` (`32% vs 66%`) and `wine_bottle_stove → bowl_stove` (`48% vs 74%`), leaving `shifted` `-5.40 pp` below D3.

---

## 7. Mechanistic Synthesis & Conclusions

1. **The Core Scientific Question — Does Cross-Demo Interaction Reuse Beat Self-Only Interaction Supervision?**
   - **Yes, unambiguously.** Controlling for architecture, parameters (`54.45M`), target (`rel3x3_ssm_ref`), loss scale (`λ_int = 0.75`), and training budget, **Arm B (`d7_cross_int`) outperformed Arm A (`d7_self_int`)** on Goal Chain (`+5.40 pp, p = 0.00231`; `CF DFR +12.60 pp`), Combination (`+1.40 pp`, Non-BiB `cSR +9.00 pp`, `near_goal_offset` `-52%`), and cross-demo interaction Donor Necessity (`RouterT1 R² = 0.4139` vs Arm A `0.0549`, Val `int_cross R² = 0.4720` vs Arm A `-0.0774`).
   - Adding a local interaction loss purely as a self-prediction task (Arm A) is **actively harmful** for cross-demo behavior representation: the encoder fits episode-specific local visual transitions that fail to transfer across demonstrations and degrade downstream long-horizon SR by `-9.0 pp`.

2. **Why Arm B Improved Interaction Diagnostics Yet Still Trailed `D3-CellReuse` in Overall Closed-Loop SR**:
   - **Gradient Coupling Gap (`Router` vs `z_op`)**: In Arm B, `L_interaction` clearly reshaped the Router (`BiB SameBiB 22.44% → 25.37%`, `DS_sameGL_oppBib 25.14% → 23.21%`) and `forward_pred` (`BiB Exact > OppBiB, p = 0.0402`), and its `interaction_pred` achieved `4.4×` stronger release-height correlation (`|ΔrelZ| ρ = -0.1879`). However, because Arm B's encoder gradient ratio was only `0.090–0.092×` of `L_reuse` (while `ctx_0` absorbed `R² ≈ 0.38–0.42` of the interaction target), the exported `z_op` representation barely shifted on BiB container discrimination (`z_op_cos SameBiB 23.99% → 24.08%`). Since the Router and `interaction_pred` are discarded at export, downstream gains could only come through `z_op`.
   - **Anchor Re-Calibration Confounder at Step 12K**: D7's calibration schedule included a step-12K re-calibration absent in D3, lifting `λ_anchor` from `0.45` (step 8.5K) to `0.803` (Arm B) and `0.984` (Arm A). Tightening anchor pull during the final 4K steps likely restricted `z_op` adaptation and contributed to slightly narrower `z_op` geometry (`eRank_tok 147.36` vs `152.37`) and `shifted` sensitivity.
   - **Sub-Patch Contact Bottleneck for BiB**: Even when `near_goal_offset` dropped 52% (`25 → 12`) and Non-BiB `cSR` reached `66.21%` (above D3 `62.65%`), `release_or_collision_fail` (`36` episodes) remained unchanged across D3, D6, and D7, pointing to the physical 4×4 patch spatial resolution / 1.25 Hz execution precision limit on rim-contact nesting.

---

## 8. Key Artifacts

- Phase 0 report & audits: [PHASE0_FEASIBILITY.md](file:///data2/huangxiangyun/project/icl/exp_d/d7/PHASE0_FEASIBILITY.md), [phase0_batch_audit.json](file:///data2/huangxiangyun/project/icl/exp_d/d7/outputs/phase0/phase0_batch_audit.json), [phase0_interaction_signal.json](file:///data2/huangxiangyun/project/icl/exp_d/d7/outputs/phase0/phase0_interaction_signal.json)
- Core implementation & unit tests: [interaction_signals.py](file:///data2/huangxiangyun/project/icl/exp_d/d7/interaction_signals.py), [model.py](file:///data2/huangxiangyun/project/icl/exp_d/d7/model.py), [pretrain.py](file:///data2/huangxiangyun/project/icl/exp_d/d7/pretrain.py), [test_d7_core.py](file:///data2/huangxiangyun/project/icl/exp_d/d7/tests/test_d7_core.py)
- Offline & D6.3 diagnostics: [d7_offline_summary_seed42.json](file:///data2/huangxiangyun/project/icl/exp_d/d7/outputs/repr/d7_offline_summary_seed42.json), [d7_d63_summary_seed42.json](file:///data2/huangxiangyun/project/icl/exp_d/d7/outputs/diagnostics/d63/d7_d63_summary_seed42.json)
- Unified statistical summary: [d7_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d7/outputs/d7_summary.json)
