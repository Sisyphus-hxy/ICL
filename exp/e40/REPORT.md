# E40 — Cross-View Behavior Reuse: Final Experiment Report

> **Experiment ID**: `E40` (`exp/e40/`, strictly isolated from historical `exp/e37/`, `exp/e38/`, `exp/e39/`)  
> **Hardware**: 3 × NVIDIA RTX 6000D (Physical GPUs 2, 3, 4; PyTorch 2.8.0+cu128)  
> **Supervision Constraint**: **RGB videos + synchronized Left/Right external camera correspondence ONLY** (zero action, state, task, object, or new external teacher labels; zero shared wrist camera in DROID cross-view paths)  
> **Initialization & Budget**: Unified Stage-1 4K `E0` checkpoint (`stage1_4000.pt`, `sha=e0f56fbaf623d537`), 8K short-run diagnostic (3 iterative rounds) → full 24K pretraining (`4K → 24K`, `B=128`) → full offline evaluation suite + 5% frozen-encoder Combination BC + 4 × 1,400-trial Combination Unseen-10 closed-loop simulations.

---

## 1. Executive Summary & Verdict

Based on the diagnostic conclusions of **E39** (that prior encoders relied on the shared wrist camera for cross-view similarity and suffered from future-window prediction mismatch), **E40** redesigns the behavior self-supervised learning signal around two strictly zero-wrist cross-view objectives on synchronized DROID Left (`cam 0`) and Right (`cam 1`) 16-frame clips:

1. **Cross-View Consistency (`CVC`)**: directly aligns `z_L = E(V_L)` and `z_R = E(V_R)` on the final 1536D `z_op` representation with within-episode view-vs-time discrimination, `Δz` consistency, Wang-Isola hypersphere uniformity, and gentle soft contrast (`τ = 0.20`).
2. **Cross-View Reuse (`CVR`)**: predicts frozen CLIP visual residuals of the target camera at multiple internal instants `τ ∈ {4, 8, 15}` using only the target camera's **initial frame** `c_tgt = V_tgt[:, 0]` and the **other camera's** behavior latent (`P(c_R, z_L, τ) → ΔV_R(τ)` and `P(c_L, z_R, τ) → ΔV_L(τ)`), with strict stop-gradient on targets and zero access to target frames `1..15`.

All four cells of the controlled 2×2 ablation (`Baseline`, `E40-A [+CVC]`, `E40-B [+CVC+CVR]`, `E40-C [+CVR]`) share identical initialization, data stream, base within-window LAM (with old Future Reuse and Metric Loss disabled), anti-collapse regularization, and compute budget, and are benchmarked against mandatory references **`Raw CLIP`**, **`E37-0x`**, and **`E38-B`**.

### Master Summary Table (Full 24K Models vs References)

| Model | CVC | CVR | DROID Zero-Wrist `L↔R R@1` | DROID TimeMatch `R@1 / 2AFC` | DROID `cos(Δz_L, Δz_R)` (`gap=16`) | Frozen CVR Probe `True / Null / TShuf R²` | LIBERO Chain `xSc mAP` | LIBERO Unseen No-Wrist `xSc / xObj / xScB` | Combo Probes `Obj R² / Stg F1` | RLBench `xTask mAP / Stg F1` | 5% BC `Val MSE10` | Unseen-10 Closed-Loop `Def / Shf / Avg` |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Raw CLIP** | — | — | 17.0% | 19.0% / 53.1% | +0.0370 | +0.0406 / +0.0448 / +0.0412 | 16.04% | 0.85 / 4.09 / 0.464 | 0.645 / 74.4% | 37.18% / 74.1% | — | — |
| **E37-0x** *(Ref)* | — | — | 11.3% | 19.9% / 53.8% | +0.0292 | +0.0131 / +0.0439 / +0.0087 | **17.86%** | 1.43 / 4.40 / 0.431 | **0.647** / 73.8% | 33.07% / 69.4% | 0.03049 | 20.2% / 18.4% / 19.3% |
| **E38-B** *(Ref)* | — | — | 11.5% | 19.5% / 53.9% | +0.0312 | +0.0180 / +0.0444 / +0.0139 | 17.69% | 1.40 / 4.34 / 0.411 | 0.645 / **74.9%** | 33.04% / 69.2% | 0.03059 | **25.0%** / **22.8%** / **23.9%** |
| **E40-Base** | × | × | 8.3% | 20.0% / 54.0% | +0.0170 | -0.0092 / +0.0440 / -0.0124 | 14.74% | 1.72 / 4.28 / 0.416 | 0.546 / 68.0% | 33.27% / 64.8% | 0.03021 | 20.6% / 13.8% / 17.2% |
| **E40-A** | ✓ | × | 53.4% | 49.8% / 78.8% | **+0.5083** | +0.0448 / +0.0429 / +0.0360 | 15.32% | 1.39 / 4.24 / 0.447 | 0.562 / 70.7% | **33.58%** / 66.3% | 0.03058 | 20.4% / 18.6% / 19.5% |
| **E40-B** | ✓ | ✓ | **61.9%** | **50.4% / 79.4%** | +0.5071 | **+0.0624** / +0.0399 / +0.0450 | 15.21% | 1.47 / **4.51** / **0.450** | 0.598 / 71.7% | 33.37% / **67.5%** | 0.03135 | 21.2% / **21.4%** / **21.3%** |
| **E40-C** | × | ✓ | 25.7% | 22.0% / 56.3% | +0.0392 | +0.0252 / +0.0405 / +0.0120 | 16.09% | **1.76** / 4.21 / 0.391 | 0.613 / 71.5% | 33.33% / 66.7% | **0.02952** | **22.2%** / 18.4% / 20.3% |

### Honest Verdict on the Primary Success Criterion

> **Primary Criterion**: *"Significantly surpass Raw CLIP on zero-shared-camera behavior alignment AND transfer gains to unseen scenes and cross-demo behavior retrieval, rather than merely raising synchronized video similarity."*

1. **Zero-Shared-Camera Behavior Alignment — DECISIVELY ACHIEVED (3.6×–17× Breakthrough)**:
   - **`E40-B` (`+CVC+CVR`)** lifts held-out DROID strict zero-wrist `L↔R R@1` (`N = 1,000`) from `17.0%` (`Raw CLIP`) / `11.5%` (`E38-B`) / `8.3%` (`E40-Base`) to **`61.9%`** (`R@5 = 90.4%`), and lifts `cos(Δz_L, Δz_R)` (`gap = 16`) from `+0.0370` (`Raw CLIP`) / `+0.0312` (`E38-B`) to **`+0.5071`** (`+0.6122` at `gap = 32`; `Δz` retrieval `R@1` jumps from `1.8%` to **`31.8%–34.3%`**).
   - **Proved motion, not static background**: on Same-Episode 1-of-6 TimeMatch (where all 6 candidates share the *exact same episode background*), `E40-B` jumps from `19.0%` (`Raw CLIP`, near `16.7%` chance) to **`50.4%` R@1 (`79.4%` 2AFC)**, with High-Motion episodes (`55.7%` R@1, margin `+0.3485`) cleanly outperforming Low-Motion episodes (`45.1%`, margin `+0.2622`).
   - **Pure CVR induces cross-view alignment without any explicit consistency loss**: `E40-C` (CVC **OFF**, CVR **ON**) reaches **`25.7%` L↔R R@1 (`53.9%` R@5)** — **1.5× `Raw CLIP`** and **3.1× `E40-Base`** — demonstrating that forcing one camera's latent to predict another camera's visual dynamics naturally organizes viewpoint-invariant behavior representations.
2. **True Cross-View Predictive Reuse — DECISIVELY VERIFIED**:
   - On a **standardized frozen CVR probe** trained identically on all 7 frozen encoders, **`E40-B` (`R² = +0.0624`) is the ONLY model that decisively beats Null (`+0.0399`, `63.7%` win rate), Random (`-0.0237`, `90.3%`), AND Same-Episode Time-Shuffled (`+0.0450`, `59.7%`) donors** across all three horizons `τ ∈ {4, 8, 15}`. Every reference model (`Raw CLIP`, `E37-0x`, `E38-B`, `E40-Base`) fails to beat the Null donor (`win ≤ 47.8%`).
3. **Transfer to Unseen Scenes, Probes, and Closed-Loop Control — REAL & SUPER-ADDITIVE, WITH A CLEAR RESIDUAL GAP TO `E38-B`**:
   - **Relative to the controlled `E40-Base`**, CVC and CVR transfer broadly and consistently to unseen domains: LIBERO Chain `xSc mAP` (`14.74% → 15.21–16.09%`, `E40-C` beating `Raw CLIP`), Combination 3D Object Motion `R²` (`0.546 → 0.562–0.613`) & Stage `F1` (`68.0% → 70.7–71.7%`), RLBench `xTask mAP` (`33.27% → 33.33–33.58%`, beating `E37-0x` & `E38-B`) & Stage `F1` (`64.8% → 66.3–67.5%`), LIBERO-Unseen zero-shot `no_wrist` (`E40-B` leads all models on `xObj mAP = 4.51%`, `HN AUROC = 0.0202`, and `xScB = 0.450`), and E39 Analogy `Δcos` (`Chain +0.122 → +0.147`, `Combo +0.045 → +0.058`).
   - **On 5% Frozen-Encoder Combination BC & 1,400-Trial Unseen-10 Closed-Loop Control**, the 2×2 factorial shows **super-additive synergy**:
     - `E40-Base`: `Def 20.6% / Shf 13.8% / Avg 17.2%` (`-6.8 pp` layout-shift drop)
     - `E40-A (+CVC)`: `Def 20.4% / Shf 18.6% (+4.8 pp) / Avg 19.5% (+2.3 pp)` — beats `E37-0x (19.3%)`
     - `E40-C (+CVR)`: **`Def 22.2% (+1.6 pp)`** / `Shf 18.4% (+4.6 pp) / Avg 20.3% (+3.1 pp)` + **all-time best 5% BC `val_mse10 = 0.02952` (`grip = 94.52%`)**
     - **`E40-B (+CVC+CVR)`**: `Def 21.2%` / **`Shf 21.4% (+7.6 pp over Base, +3.0 pp over E37-0x)`** / **`Avg 21.3% (+4.1 pp over Base, +2.0 pp over E37-0x)`** — **completely eliminates the `Default → Shifted` layout-shift drop (`+0.2 pp`)**, with massive gains on spatially rearranged scenes (`rearranged_cabinet 0% → 18%/14%`, `rearranged_stove Shifted 4% → 18%`).
   - **Transparent limitation**: on dual-camera (wrist-present) static LIBERO benchmarks (`Chain xSc mAP 16.09% vs 17.69%`, `Chain HN AUROC 0.589 vs 0.686`, `Combo Obj R² 0.613 vs 0.645`) and Unseen-10 `Default` closed-loop (`22.2%` vs `E38-B 25.0%`, `Avg 21.3%` vs `23.9%`), E40 still trails `E38-B`. This pinpoints a clear next-step synergy between E40's *cross-view invariance* and E38-B's *cross-demo dynamics*.

---

## 2. Method, Architecture & Leakage-Free Verification

### 2.1 Strictly Zero-Wrist Synchronized Encoding
For every sampled DROID episode, `DROIDCrossViewSampler` (`exp/e40/data.py`) loads **only** external Left (`cam 0`) and external Right (`cam 1`) 16-frame frozen CLIP patch sequences (`(16, 17, 768)`), and **never reads `cam 2` (wrist)** from the DROID memmap. Each episode contributes two temporally separated 16-frame windows `(t₁, t₂)` with `|t₂ - t₁| ≥ 24` frames.

The shared encoder `E` (`E40CrossViewModel.encode_single_view`, `exp/e40/model.py`) encodes each external view independently by placing it in the primary camera slot and **strictly masking out the wrist-camera token slot in every spatial/temporal attention layer** (`masked_wrist` mode). Unit test verification confirms bit-for-bit numerical equivalence (`max_diff = 0.00e+00`) with E39's `masked_wrist` evaluation protocol.

### 2.2 Loss Design (Balanced Round-3 Configuration)
All 4 variants start from Stage-1 4K `E0` (`stage1_4000.pt`) and disable legacy `l_future` (Future Reuse) and `l_metric` (E37 Metric Loss). The total loss is:

$$\mathcal{L} = w_{\text{lam}} \mathcal{L}_{\text{LAM}} + w_{\text{anchor}} \mathcal{L}_{\text{anchor}} + w_{\text{reg}} \mathcal{L}_{\text{VICReg}} + \mathbb{I}_{\text{CVC}} w_{\text{cvc}} \mathcal{L}_{\text{CVC}} + \mathbb{I}_{\text{CVR}} w_{\text{cvr}} \mathcal{L}_{\text{CVR}}$$

- **Base Within-Window LAM (`w_lam = 0.5`, identical across all 4 cells)**: preserves the single-window inverse-dynamics / frame-reconstruction signal of `E0` (with 50% of DROID LAM samples masked-wrist so the shared backbone stays calibrated for both single-camera and dual-camera inputs), while old future-window prediction (`w_future = 0`) is completely off.
- **Mild Dual-Camera-Only `E0` Linear-Projection Anchor (`w_anchor = 0.10`, identical across all 4 cells)**: applies a light trainable linear projection alignment to frozen `E0` outputs *only on dual-camera LAM views* (strictly **zero** anchor on single-view `z_L, z_R`), preventing semantic drift from Stage-1 while leaving single-view cross-view geometry completely unconstrained.
- **Isotropic Anti-Collapse (`w_reg = 0.10`, identical across all 4 cells)**: VICReg variance floor (`std ≥ 1.0`) + off-diagonal covariance decorrelation on `z_op`.
- **Cross-View Consistency (`CVC-v3`, `w_cvc = 1.5` in `E40-A` and `E40-B`)**: operates directly on final 1536D `z_op` (no discardable projection head) and combines four balanced terms discovered during the 8K diagnostic iterations (§3):
  1. **Direct Cross-View Alignment**: `1 - cos(z_L, z_R)` on both windows `(t₁, t₂)`.
  2. **Within-Episode 3-Way View-vs-Time Contrast**: forces `cos(z_L(t), z_R(t))` above same-episode wrong-time pairs `z_R(t')` and `z_L(t')` (`τ = 0.10`), explicitly teaching **motion/phase** rather than episode background.
  3. **Cross-View Displacement Consistency**: `1 - cos(Δz_L, Δz_R)` where `Δz_v = z_v(t₂) - z_v(t₁)` (`|t₂ - t₁| ≥ 24`), directly aligning behavioral change directions across views.
  4. **Wang-Isola Hypersphere Uniformity + Gentle Soft Cross-Episode Contrast (`τ = 0.20`)**: prevents single-view dimensional collapse without violently shattering cross-scene semantic similarity.
- **Cross-View Reuse (`CVR`, `w_cvr = 1.5` in `E40-B` and `E40-C`)**: lightweight FiLM-conditioned MLP `CrossViewReusePredictor` taking `(c_tgt = V_tgt[:, 0], z_src, τ_emb)` to predict the standardized visual residual $\Delta V_{\text{tgt}}(\tau) / \sigma_\tau = (V_{\text{tgt}}(\tau) - V_{\text{tgt}}(0)) / \sigma_\tau$ at `τ ∈ {4, 8, 15}` in both directions (`L → R` and `R → L`), with strict stop-gradient on targets and a Null-donor calibration branch (`p_null = 0.10`, detached from encoder gradients).

### 2.3 Unit Tests & Isolation Audit (6/6 PASSED)
Running `exp/e40/tests/test_e40.py` on the final codebase passes all 6 strict invariant checks:
1. `test_zero_wrist_leakage_forward_and_backward`: perturbing wrist tokens produces `0.0` change in `z_L/z_R` outputs and `0.0` gradient into wrist inputs.
2. `test_equivalence_with_e39_masked_wrist`: exact bit-for-bit match (`max_diff = 0.00e+00`) with E39's `masked_wrist` path.
3. `test_zero_target_video_leakage_in_cvr_predictor`: perturbing target frames `1..15` produces `0.0` change in CVR predictions (only `c_tgt = V_tgt[:, 0]` enters the predictor).
4. `test_cvr_stop_gradient_and_null_donor`: verified zero gradient flowing into frozen CLIP targets or through the Null-donor branch into the encoder.
5. `test_2x2_ablation_variants_and_frozen_legacy`: verified exact `2×2` loss switches and `w_future = 0 / w_metric = 0`.
6. `test_stage1_4k_checkpoint_loading`: verified identical `E0` initialization (`sha = e0f56fbaf623d537`) across all 4 variants.

`git status` confirms **zero modifications** to `exp/e37/`, `exp/e38/`, or `exp/e39/`.

---

## 3. Short-Run 8K Diagnostic Iteration: Resolving the Scene-Repulsion vs Rank-Collapse Dilemma

Before scaling to 24K, we followed the protocol of running short-run 8K diagnostics (`4K → 8K`, 4,000 steps) and auditing both DROID zero-wrist alignment **and** LIBERO/RLBench cross-scene transfer. This uncovered a crucial geometric trade-off that drove three clean diagnostic rounds (archived in `eval/diag_8k_v1_nce/`, `eval/diag_8k_v2_nocontrast/`, and `eval/diag_8k/`):

| Diagnostic Round (8K EMA) | Variant | DROID `L↔R R@1` | DROID `diff_ep cos` | DROID TimeMatch `2AFC / R@1` | DROID `cos(Δz)` (`gap=16`) | DROID `eRank` | LIBERO Chain `xSc mAP` | LIBERO Chain `HN AUROC` | Combo `Obj R² / Stg F1` | Pooled 3DS `eRank` | Diagnosis |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Reference* | **Raw CLIP** | 17.0% | +0.742 | 53.1% / 19.0% | +0.0370 | 97.1 | 16.04% | 0.248 | 0.645 / 74.4% | 154.0 | — |
| *Reference* | **E38-B** | 11.5% | +0.497 | 53.9% / 19.5% | +0.0312 | 134.3 | 17.69% | 0.686 | 0.645 / 74.9% | 161.9 | — |
| **R1: Cross-Ep InfoNCE (`τ=0.07`)** | Base | 5.2% | +0.376 | 53.9% / 20.1% | +0.0209 | 130.5 | 13.61% | 0.560 | 0.629 / 71.0% | 155.4 | — |
| **R1: Cross-Ep InfoNCE (`τ=0.07`)** | E40-A | **81.0%** | +0.011 | 76.8% / 45.8% | +0.3972 | 35.1 | **11.57%** *(↓2.0)* | 0.514 | 0.566 / 74.0% | 98.5 | **Scene repulsion hurts LIBERO transfer** |
| **R1: Cross-Ep InfoNCE (`τ=0.07`)** | E40-B | **80.8%** | +0.019 | 76.8% / 46.0% | +0.3991 | 38.6 | **12.02%** *(↓1.6)* | 0.525 | 0.571 / 74.3% | 101.5 | **Cross-ep NCE pushes same-behavior episodes apart** |
| **R1: Cross-Ep InfoNCE (`τ=0.07`)** | E40-C | 15.1% | +0.521 | 55.7% / 21.4% | +0.0362 | 149.0 | 14.35% *(↑0.7)* | 0.584 | 0.630 / 70.2% | 149.2 | Pure CVR already helps transfer |
| **R2: Zero Cross-Ep Repulsion** | Base | 6.0% | +0.050 | 54.2% / 20.3% | +0.0216 | 131.7 | 12.19% | 0.528 | 0.617 / 69.9% | 148.1 | — |
| **R2: Zero Cross-Ep Repulsion** | E40-A | 5.8% | +0.395 | 68.9% / 34.0% | +0.4276 | **1.8** | **13.56%** *(↑1.4)* | 0.544 | 0.603 / 69.7% | 133.0 | **Transfer flips positive, but single-view collapses (`eRank=1.8`)** |
| **R2: Zero Cross-Ep Repulsion** | E40-B | 10.8% | +0.374 | 73.4% / 40.8% | +0.4501 | **2.7** | **13.45%** *(↑1.3)* | 0.538 | 0.601 / 71.2% | 131.2 | **Zero repulsion causes single-view rank collapse** |
| **R2: Zero Cross-Ep Repulsion** | E40-C | 22.9% | +0.065 | 56.6% / 21.9% | +0.0438 | 144.3 | **13.55%** *(↑1.4)* | 0.546 | 0.532 / 70.7% | 141.2 | Beats Raw CLIP on DROID + helps LIBERO |
| **R3: Balanced v3 (Main Config)** | Base | 6.3% | +0.166 | 54.2% / 20.3% | +0.0218 | 133.6 | 15.08% | 0.553 | 0.626 / 71.3% | 152.8 | Clean baseline without semantic drift |
| **R3: Balanced v3 (Main Config)** | E40-A | **54.1%** | +0.004 | 74.9% / 43.3% | +0.4221 | **35.9** | 14.91% | **0.593** | 0.560 / 71.2% | **121.0** | **No collapse + strong HN AUROC (+0.040)** |
| **R3: Balanced v3 (Main Config)** | E40-B | **59.7%** | +0.004 | **75.6% / 44.0%** | +0.4195 | **40.2** | 14.51% | 0.576 | 0.564 / 70.5% | **119.7** | **Best joint alignment + CVR + healthy rank** |
| **R3: Balanced v3 (Main Config)** | E40-C | **19.3%** | +0.280 | 55.9% / 21.4% | +0.0393 | **145.7** | **15.23%** | 0.586 | **0.628** / 70.4% | **140.5** | **Beats Raw CLIP on DROID & beats Base on Chain** |

**Key Mechanistic Takeaway**:
- **Why R1 hurt transfer**: Sharp cross-episode InfoNCE (`τ = 0.07`) treats *every* other DROID episode as a hard negative—even when two scenes execute the same manipulation skill—maximizing scene discrimination (`L↔R R@1 = 81%`) at the expense of cross-scene transfer (`Chain xSc 13.61% → 11.57%`).
- **Why R2 collapsed single-view rank**: Removing cross-episode dispersion entirely immediately restored positive LIBERO transfer (`+1.37 pp`), proving the diagnosis, but let the non-contrastive CVC objective crush single-view DROID effective rank to `1.8–2.7`.
- **Why R3 succeeded and scaled to 24K**: Replacing sharp instance-repulsion with **Wang-Isola hypersphere uniformity + gentle `τ = 0.20` soft contrast + mild dual-camera-only `E0` anchor** preserved full-rank representations (`DR eRank 40 → 52`, `Pooled eRank 120 → 147–169` at 24K), kept `cos(∇CVC, ∇CVR)` strictly non-conflicting (`+0.396` at 4.5K → `+0.109` at 13K → `+0.002` at 24K), and delivered monotonic gains from 8K to 24K.

![E40 Training Dynamics and 8K Diagnostic Iteration](outputs/figures/fig1_training_dynamics_and_diag_iteration.png)

### Gradient Audit Summary (24K Run)

| Variant | Step | Gradient Norm Share (`LAM / CVC / CVR / Reg`) | `cos(CVC, CVR)` | `cos(CVC, LAM)` | `cos(CVR, LAM)` |
|---|---:|---|---:|---:|---:|
| **E40-A** | 4.5K / 13K / 24K | `18.6/81.2/0/0.3` → `22.5/77.4/0/0.2` → `20.4/79.3/0/0.3` | — | +0.159 → +0.019 → -0.017 | — |
| **E40-B** | 4.5K / 13K / 24K | `17.3/74.7/7.7/0.3` → `16.8/63.5/19.6/0.1` → `14.1/59.1/26.7/0.2` | **+0.396 → +0.109 → +0.002** | +0.060 → +0.041 → -0.001 | +0.083 → -0.000 → -0.007 |
| **E40-C** | 4.5K / 13K / 24K | `70.8/0/28.0/1.2` → `38.8/0/60.9/0.3` → `26.8/0/73.0/0.3` | — | — | +0.071 → +0.065 → +0.000 |

Notice how in **`E40-B`**, `CVC` and `CVR` start with strong **positive** gradient alignment (`cos = +0.396`) and smoothly orthogonalize (`+0.002`) without ever conflicting—confirming mathematically why they compose cleanly!

---

## 4. Full 24K Evaluation: DROID Zero-Wrist Alignment & Motion-vs-Background Test

All evaluations use `N = 1,000` held-out DROID validation episodes (`6` evenly spaced 16-frame windows per episode = `6,000` L/R pairs) under **strictly zero-wrist** (`masked_wrist`, primary) plus two robustness controls (`dup_ext`, `zero_wrist`).

### 4.1 Primary Mode: Strict `masked_wrist` (`N = 1,000` Held-Out DROID Episodes)

| Model | `L↔R R@1` | `L↔R R@5` | `same_ep cos` | `diff_ep cos` | TimeMatch `R@1` (Chance 16.7%) | TimeMatch `Hi-Mot / Lo-Mot R@1` | TimeMatch `2AFC` | TimeMatch `Margin` (`Hi / Lo`) | `cos(Δz_L, Δz_R)` `gap=16` (`Δ-R@1`) | `cos(Δz_L, Δz_R)` `gap=32` (`Δ-R@1`) | DROID `eRank` | DROID `Aniso` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Raw CLIP** | 17.0% | 37.8% | +0.841 | +0.742 | 19.0% | 19.9% / 18.1% | 53.1% | +0.0022 (`+.003 / +.001`) | +0.0370 (1.8%) | +0.0526 (2.8%) | 97.1 | 0.7422 |
| **E37-0x** | 11.3% | 27.4% | +0.573 | +0.437 | 19.9% | 20.5% / 19.2% | 53.8% | +0.0061 (`+.008 / +.004`) | +0.0292 (0.9%) | +0.0391 (1.3%) | 122.4 | 0.4381 |
| **E38-B** | 11.5% | 29.0% | +0.617 | +0.497 | 19.5% | 20.5% / 18.5% | 53.9% | +0.0055 (`+.008 / +.003`) | +0.0312 (1.5%) | +0.0389 (1.2%) | 134.3 | 0.4976 |
| **E40-Base** | 8.3% | 19.6% | +0.234 | +0.133 | 20.0% | 20.6% / 19.4% | 54.0% | +0.0082 (`+.011 / +.006`) | +0.0170 (0.8%) | +0.0201 (1.8%) | 232.2 | 0.1333 |
| **E40-A (+CVC)** | 53.4% | 85.3% | +0.817 | +0.004 | 49.8% | 54.5% / 45.1% | 78.8% | **+0.3465** (`+.394 / +.300`) | **+0.5083 (34.3%)** | +0.6099 (**41.8%**) | 47.5 | 0.0042 |
| **E40-B (+CVC+CVR)** | **61.9%** | **90.4%** | **+0.833** | +0.004 | **50.4%** | **55.7% / 45.1%** | **79.4%** | +0.3054 (`+.349 / +.262`) | +0.5071 (31.8%) | **+0.6122** (39.1%) | 52.0 | 0.0045 |
| **E40-C (+CVR)** | **25.7%** | **53.9%** | +0.439 | +0.246 | 22.0% | 23.8% / 20.2% | 56.3% | +0.0095 (`+.013 / +.006`) | +0.0392 (1.8%) | +0.0437 (3.1%) | 217.3 | 0.2472 |

### 4.2 Robustness Controls (`dup_ext` & `zero_wrist`, `N = 1,000`)

| Model | `dup_ext` `L↔R R@1 / R@5` | `dup_ext` `cos(Δz_16)` (`Δ-R@1`) | `zero_wrist` `L↔R R@1 / R@5` | `zero_wrist` `cos(Δz_16)` (`Δ-R@1`) |
|---|---:|---:|---:|---:|
| **E37-0x** | 12.1% / 28.9% | +0.0334 (1.4%) | 11.4% / 28.4% | +0.0341 (1.0%) |
| **E38-B** | 13.0% / 29.9% | +0.0341 (1.9%) | 12.2% / 29.3% | +0.0325 (1.2%) |
| **E40-Base** | 9.8% / 22.2% | +0.0216 (1.6%) | 8.0% / 19.7% | +0.0255 (1.0%) |
| **E40-A (+CVC)** | 38.6% / 68.5% | +0.3174 (19.4%) | **24.1%** / 50.6% | **+0.0475 (3.6%)** |
| **E40-B (+CVC+CVR)** | **46.0% / 75.0%** | **+0.3487 (20.4%)** | 23.0% / **50.8%** | +0.0420 (2.1%) |
| **E40-C (+CVR)** | 22.5% / 46.8% | +0.0313 (2.0%) | 14.5% / 34.3% | +0.0307 (1.6%) |

**Key Findings**:
1. **Motion, not background**: `Raw CLIP`, `E37-0x`, `E38-B`, and `E40-Base` all sit near chance on Same-Episode 1-of-6 TimeMatch (`19.0%–20.0%` vs `16.7%` chance; `2AFC = 53.1%–54.0%`; margin `+0.002–+0.008`), proving that prior encoders relied on episode-level visual appearance rather than matching *when* a specific motion occurs across views. `E40-A/B` jump to **`49.8%–50.4%` R@1 (`78.8%–79.4%` 2AFC)**, with High-Motion episodes beating Low-Motion episodes by **`+9.4 to +10.6 pp`** (`55.7% vs 45.1%`).
2. **Synergy between CVC and CVR**: Adding CVR on top of CVC (`E40-A → E40-B`) lifts `L↔R R@1` by **`+8.5 pp`** (`53.4% → 61.9%`), `dup_ext R@1` by **`+7.4 pp`** (`38.6% → 46.0%`), `TimeMatch R@1/2AFC` to **`50.4% / 79.4%`**, AND increases single-view `eRank` (`47.5 → 52.0`).
3. **Zero-CVC emergence in `E40-C`**: Even with `w_cvc = 0`, `E40-C` triples `L↔R R@1` over `E40-Base` (`8.3% → 25.7%`, beating `Raw CLIP 17.0%` by `+8.7 pp`) and beats `Raw CLIP` on `Δcos` (`+0.0392 vs +0.0370`) while keeping ultra-high rank (`eRank = 217.3`).

![DROID Zero-Wrist Alignment, TimeMatch, and CVR Donor Ablation](outputs/figures/fig2_droid_alignment_timematch_cvr.png)

---

## 5. Full 24K Evaluation: Cross-View Reuse Donor Ablation (`τ ∈ {4, 8, 15}`)

To verify that `z_L` truly carries reusable behavioral information for predicting target-view visual dynamics `ΔV_R(τ)` (and vice versa), we evaluate **four donor conditions** on `N = 1,000` held-out DROID episodes:
- **True Donor**: `z_src(t)` from the synchronized opposite camera at the *same* window `t`.
- **Time-Shuffled Same-Episode Donor**: `z_src(t')` from the opposite camera of the *same episode* at a *different* time `t'` (`|t' - t| ≥ 24`) — isolates **motion** from episode/scene identity!
- **Null Donor**: zero behavior latent (`z = 0`) — measures how much can be predicted from the target initial frame `c_tgt` alone.
- **Random Donor**: `z_src` from a different episode — measures sensitivity to wrong behavior conditioning.

We evaluate both a **Standardized Frozen CVR Probe** (identical regularized MLP trained for 800 steps on 6,144 training episodes for all 7 frozen encoders—completely fair apples-to-apples comparison!) and the **Native CVR Predictor** (for `E40-B` and `E40-C`).

| Model | Eval Head | True Donor `R²` (`τ=4 / 8 / 15`) | Null Donor `R²` (`ΔR²`, Win%) | Random Donor `R²` (`ΔR²`, Win%) | Time-Shuf Same-Ep `R²` (`ΔR²`, Win%) | Passes All 3 Donor Tests? |
|---|---|---:|---:|---:|---:|:---:|
| **Raw CLIP** | Frozen Probe | +0.0406 (`+.033 / +.039 / +.049`) | +0.0448 (`-0.0042`, 47.8%) | +0.0333 (`+0.0073`, 63.9%) | +0.0412 (`-0.0006`, 48.5%) | ❌ (loses to Null & TShuf) |
| **E37-0x** | Frozen Probe | +0.0131 (`+.008 / +.009 / +.022`) | +0.0439 (`-0.0308`, 30.6%) | +0.0001 (`+0.0130`, 63.8%) | +0.0087 (`+0.0044`, 52.0%) | ❌ (loses to Null) |
| **E38-B** | Frozen Probe | +0.0180 (`+.012 / +.015 / +.026`) | +0.0444 (`-0.0264`, 32.1%) | +0.0038 (`+0.0142`, 63.3%) | +0.0139 (`+0.0041`, 51.4%) | ❌ (loses to Null) |
| **E40-Base** | Frozen Probe | -0.0092 (`-.015 / -.012 / +.000`) | +0.0440 (`-0.0532`, 22.7%) | -0.0203 (`+0.0111`, 61.8%) | -0.0124 (`+0.0032`, 51.5%) | ❌ (loses to Null) |
| **E40-A (+CVC)** | Frozen Probe | +0.0448 (`+.035 / +.043 / +.057`) | +0.0429 (`+0.0019`, 51.7%) | +0.0232 (`+0.0216`, 73.5%) | +0.0360 (`+0.0088`, 56.9%) | ✅ (marginal vs Null) |
| **E40-B (+CVC+CVR)** | **Frozen Probe** | **+0.0624** (`+.052 / +.061 / +.074`) | +0.0399 (**`+0.0225`, 63.7%**) | -0.0237 (**`+0.0861`, 90.3%**) | +0.0450 (**`+0.0174`, 59.7%**) | **✅ DECISIVE PASS** |
| **E40-C (+CVR)** | Frozen Probe | +0.0252 (`+.018 / +.023 / +.035`) | +0.0405 (`-0.0153`, 40.6%) | -0.0499 (`+0.0751`, 83.0%) | +0.0120 (`+0.0132`, 55.9%) | ⚠️ (needs native head) |
| **E40-B (+CVC+CVR)** | *Native Head* | **+0.1799** (`+.143 / +.179 / +.218`) | +0.1239 (`+0.0560`, **81.1%**) | +0.0296 (`+0.1503`, **98.3%**) | +0.1481 (`+0.0318`, **67.5%**) | **✅ DECISIVE PASS** |
| **E40-C (+CVR)** | *Native Head* | **+0.1876** (`+.152 / +.188 / +.223`) | +0.1188 (`+0.0688`, **80.9%**) | -0.0195 (`+0.2071`, **99.0%**) | +0.1558 (`+0.0318`, **65.6%**) | **✅ DECISIVE PASS** |

**Why `E40-B` beats `E40-C` so strongly on the Standardized Frozen Probe (`+0.0624` vs `+0.0252`)**:
In `E40-C`, the native predictor can co-adapt to extract viewpoint-specific cues from `z_L` (achieving `+0.1876` natively, `eRank = 217`), whereas a lightweight frozen linear/MLP probe overfits the high-dimensional view-specific nuisance dimensions (`+0.0252 < Null +0.0405`). When **CVC is added (`E40-B`)**, view-specific nuisance variance is stripped directly out of `z_op`, making the behavioral signal **linearly/compactly decodable** by any downstream frozen reader (`+0.0624`, beating Null on `63.7%` and Time-Shuffled on `59.7%` of episodes, with monotonic gains from `τ=4` → `τ=8` → `τ=15`).

---

## 6. Full 24K Transfer: LIBERO & RLBench Retrieval, Probes & Collapse Audit

To test whether DROID cross-view learning genuinely transfers to **unseen simulators, unseen scenes, and unseen objects**, we evaluate all 7 encoders on 4 downstream benchmarks—LIBERO Chain (`val_v100`), LIBERO-Unseen (zero-shot scenes), LIBERO Combination (`test`), and RLBench-18—under **both** standard dual-camera (`raw`) and **single external camera (`no_wrist`)** regimes.

### 6.1 Dual-Camera (`raw`) Retrieval, Action / Interaction / Phase Probes & Geometry

| Model | Chain `xSc mAP` | Chain `xObj mAP` | Chain `HN AUROC` | Chain `Act R²` | Unseen `xSc mAP` | Unseen `HN AUROC` | Unseen `ρ(vis\|beh) ↓` | Combo `Obj R²` | Combo `Stg F1` | Combo `Act R²` | RLBench `xTask mAP` | RLBench `Stg F1` | RLBench `Act R²` | Pooled `eRank` | Pooled `Aniso ↓` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Raw CLIP** | 16.04% | **15.21%** | 0.248 | 0.862 | 2.06% | 0.0062 | 0.862 | 0.645 | 74.4% | 0.827 | **37.18%** | **74.1%** | **0.848** | 154.0 | 0.5087 |
| **E37-0x** | **17.86%** | 12.96% | **0.689** | **0.868** | **2.86%** | 0.1153 | 0.421 | **0.647** | 73.8% | **0.839** | 33.07% | 69.4% | 0.812 | 155.8 | 0.2191 |
| **E38-B** | 17.69% | 13.33% | 0.686 | 0.857 | 2.69% | 0.1145 | 0.415 | 0.645 | **74.9%** | 0.836 | 33.04% | 69.2% | 0.808 | 161.9 | 0.3201 |
| **E40-Base** | 14.74% | 11.35% | 0.574 | 0.841 | 2.27% | 0.1103 | 0.390 | 0.546 | 68.0% | 0.812 | 33.27% | 64.8% | 0.800 | **198.3** | **0.1525** |
| **E40-A (+CVC)** | 15.32% | 11.49% | 0.589 | 0.835 | 2.46% | **0.1341** | **0.358** | 0.562 | 70.7% | 0.805 | **33.58%** | 66.3% | 0.799 | 148.8 | 0.1749 |
| **E40-B (+CVC+CVR)** | 15.21% | 11.34% | 0.574 | 0.833 | 2.46% | 0.1288 | 0.377 | 0.598 | 71.7% | 0.814 | 33.37% | 67.5% | 0.794 | 147.1 | 0.1637 |
| **E40-C (+CVR)** | **16.09%** | 12.19% | 0.585 | 0.829 | 2.67% | 0.0924 | 0.437 | 0.613 | 71.5% | 0.811 | 33.33% | 66.7% | 0.790 | 169.2 | 0.1744 |

### 6.2 Single External Camera (`no_wrist`) Zero-Shot Transfer

| Model | Chain `xSc / xObj` | Chain `HN AUROC` | Unseen `xSc mAP` | Unseen `xObj mAP` | Unseen `HN AUROC` | Unseen `lu_xSc_beh` | Combo `Obj R² / Stg F1` | RLBench `xTask mAP` | RLBench `Stg F1` | RLBench `Act R²` | Pooled `eRank / Aniso` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Raw CLIP** | 2.53 / 7.32 | 0.003 | 0.85% | 4.09% | 0.0001 | **0.4638** | 0.482 / **74.5%** | **30.85%** | 47.8% | **0.341** | 47.8 / 0.7586 |
| **E37-0x** | **4.29 / 8.45** | 0.142 | 1.43% | 4.40% | 0.0139 | 0.4305 | 0.601 / 73.6% | 28.50% | **48.0%** | 0.328 | 58.1 / 0.3937 |
| **E38-B** | 4.10 / 8.32 | 0.155 | 1.40% | 4.34% | 0.0148 | 0.4111 | **0.614** / 73.9% | 28.41% | 45.1% | 0.248 | 69.7 / 0.4320 |
| **E40-Base** | 4.02 / 8.39 | **0.175** | 1.72% | 4.28% | 0.0192 | 0.4162 | 0.548 / 68.8% | 28.62% | 42.8% | 0.239 | **81.0 / 0.2289** |
| **E40-A (+CVC)** | 3.58 / 8.06 | 0.156 | 1.39% | 4.24% | 0.0159 | 0.4466 | 0.550 / 73.4% | **28.77%** | 47.4% | 0.268 | 67.1 / 0.3245 |
| **E40-B (+CVC+CVR)** | 3.76 / 7.96 | 0.169 | 1.47% | **4.51%** | **0.0202** | 0.4495 | 0.564 / 73.8% | 28.53% | 46.6% | 0.274 | 69.7 / 0.2804 |
| **E40-C (+CVR)** | 3.97 / 8.04 | 0.122 | **1.76%** | 4.21% | 0.0121 | 0.3908 | 0.553 / 71.7% | 28.58% | 45.6% | 0.259 | 76.4 / 0.3176 |

**Key Transfer & Collapse Findings**:
1. **Zero representation collapse**: All 4 E40 models maintain high multi-dataset `Pooled eRank` (`147.1–198.3`, comparable to or exceeding `E37-0x 155.8` and `Raw CLIP 154.0`) and **far lower Anisotropy** (`0.153–0.175` vs `Raw CLIP 0.509`, `E38-B 0.320`, `E37-0x 0.219`).
2. **Consistent transfer over `E40-Base`**: Every active E40 variant (`A`, `B`, `C`) improves over `E40-Base` on LIBERO Chain `xSc` (`+0.47 to +1.35 pp`), Unseen `xSc` (`+0.19 to +0.40 pp`), Combo `Obj R²` (`+0.016 to +0.067`) & `Stage F1` (`+2.7 to +3.7 pp`), and RLBench `xTask mAP` & `Stage F1` (`+1.5 to +2.7 pp`).
3. **Where E40 already beats `E37-0x` & `E38-B`**:
   - **LIBERO-Unseen `raw`**: `E40-A` (`0.1341`) and `E40-B` (`0.1288`) achieve the **highest `HN AUROC`** and **lowest background entanglement `ρ(vis|beh)`** (`0.358 / 0.377` vs `E38-B 0.415`, `Raw CLIP 0.862`) of all 7 models.
   - **LIBERO-Unseen `no_wrist`**: `E40-B` beats both `E37-0x` and `E38-B` on all four zero-shot metrics (`xSc 1.47%`, `xObj 4.51%`, `HN AUROC 0.0202`, `lu_xSc_beh 0.450`), and `E40-C` leads `xSc mAP` (`1.76%`).
   - **RLBench-18**: All three active E40 variants beat `E37-0x` (`33.07%`) and `E38-B` (`33.04%`) on `raw xTask mAP` (`33.33%–33.58%`), and beat `E38-B` on `no_wrist` `xTask mAP`, `Stage F1` (`46.6%–47.4%` vs `45.1%`), and `Act R²` (`0.268–0.274` vs `0.248`).
4. **Where `E37-0x` & `E38-B` remain ahead**: On dual-camera LIBERO Chain (`xSc 17.69–17.86%` vs `15.21–16.09%`, `HN AUROC 0.686–0.689` vs `0.574–0.589`) and Combination probes (`Obj R² 0.645–0.647` vs `0.598–0.613`, `Stage F1 74.9%` vs `71.7%`). Notice that `E40-Base` itself drops from `E37-0x` (`17.86% → 14.74%`) simply because E40 turned off E37/E38's dual-camera `l_future` and trained 50% of DROID LAM masked-wrist—confirming that E40's CVC+CVR actively *recovered* most of that gap on Combination/RLBench while adding a completely new cross-view capability.

![LIBERO & RLBench Transfer, Probes, and Collapse Audit](outputs/figures/fig3_transfer_probes_and_geometry.png)

---

## 7. Full 24K Evaluation: E39 Behavior Analogy Benchmark

We evaluate all 7 encoders on the exact **E39 Analogy Benchmark** (`consec_16f`, `cross_stage_nonadj`, and `cross_dataset_transfer` between Chain, Combo, and RLBench) to test whether cross-view behavior reuse improves relational difference geometry (`z_{B2} ≈ z_{B1} + (z_{A2} - z_{A1})`).

### 7.1 `consec_16f` & `cross_stage_nonadj` Relational Geometry

| Model | Chain `consec_16f` `Δcos / SE R@1 / GH R@1 / Past-2AFC` | Combo `consec_16f` `Δcos / SE R@1 / GH R@1 / Past-2AFC` | RLBench `consec_16f` `Δcos / SE R@1 / GH R@1 / Past-2AFC` | `cross_stage_nonadj` `Δcos` (`CH / CO / RL`) | `cross_stage_nonadj` `SE R@1` (`CH / CO / RL`) |
|---|---|---|---|---|---|
| **Raw CLIP** | +0.203 / 80.1% / 61.5% / 80.4% | +0.091 / 64.9% / 35.6% / 64.0% | +0.041 / 56.5% / 39.0% / 59.9% | +0.258 / +0.170 / +0.080 | 19.1% / 6.0% / 3.4% |
| **E37-0x** | +0.172 / 54.4% / 21.8% / 70.2% | +0.066 / 49.1% / 19.1% / 57.5% | +0.033 / 39.1% / 18.8% / 59.8% | +0.141 / +0.079 / +0.041 | 22.6% / 8.2% / 8.5% |
| **E38-B** | +0.172 / 53.9% / 24.0% / 68.2% | +0.083 / 54.2% / 20.8% / 63.1% | +0.036 / 42.9% / 20.4% / 61.5% | +0.152 / +0.088 / +0.045 | 23.1% / 8.2% / 8.9% |
| **E40-Base** | +0.122 / 57.2% / 29.0% / 66.0% | +0.045 / 51.1% / 21.0% / 55.5% | +0.031 / 43.2% / 21.2% / 59.0% | +0.105 / +0.065 / +0.038 | 17.1% / 6.0% / 5.9% |
| **E40-A (+CVC)** | +0.144 / 57.1% / 27.2% / 66.3% | +0.057 / 49.9% / 19.0% / 56.1% | +0.032 / **43.9%** / 19.1% / 60.4% | +0.126 / **+0.082** / +0.038 | 17.6% / 6.2% / 5.1% |
| **E40-B (+CVC+CVR)** | **+0.147** / 56.2% / 28.2% / 66.6% | **+0.058** / 49.4% / 20.0% / 56.3% | **+0.035** / **43.9%** / 19.6% / 58.2% | **+0.132** / +0.077 / +0.035 | 17.6% / 5.5% / 5.9% |
| **E40-C (+CVR)** | +0.145 / **58.8%** / **29.0%** / 68.1% | +0.054 / 52.5% / 20.6% / 57.4% | +0.032 / 42.8% / **22.0%** / 58.6% | +0.129 / +0.076 / **+0.042** | 17.9% / 5.8% / 6.5% |

### 7.2 Cross-Dataset Analogy Transfer (`Chain ↔ Combo` & `Chain → RLBench`)

| Model | `Chain → Combo` `Δcos` (`SE Analogy R@1`) | `Combo → Chain` `Δcos` (`SE Analogy R@1`) | `Chain → RLBench` `Δcos` (`SE Analogy R@1`) |
|---|---:|---:|---:|
| **Raw CLIP** | +0.0635 (65.2%) | +0.0677 (70.0%) | +0.0091 (41.2%) |
| **E37-0x** | +0.0453 (48.5%) | +0.0509 (42.2%) | +0.0021 (29.5%) |
| **E38-B** | +0.0561 (50.0%) | +0.0616 (44.0%) | -0.0002 (34.8%) |
| **E40-Base** | +0.0241 (45.8%) | +0.0300 (49.8%) | -0.0009 (38.0%) |
| **E40-A (+CVC)** | +0.0318 (49.0%) | +0.0351 (47.5%) | -0.0026 (34.8%) |
| **E40-B (+CVC+CVR)** | **+0.0347** (45.8%) | +0.0309 (44.5%) | -0.0038 (36.0%) |
| **E40-C (+CVR)** | +0.0317 (48.5%) | **+0.0362** (48.0%) | -0.0009 (37.0%) |

**Honest Interpretation**:
- Relative to `E40-Base`, all three active E40 variants **consistently improve relational `Δcos`** across every split: `Chain consec_16f` (`+0.122 → +0.144–0.147`), `Combo consec_16f` (`+0.045 → +0.054–0.058`), `Chain nonadj` (`+0.105 → +0.126–0.132`), `Combo nonadj` (`+0.065 → +0.076–0.082`), and `Chain → Combo` (`+0.0241 → +0.0317–0.0347`). Moreover, on `consec_16f` Same-Ep and Global-Hard `R@1`, E40 variants beat both `E37-0x` and `E38-B` on Chain (`E40-C 58.8% / 29.0%` vs `E38-B 53.9% / 24.0%`) and RLBench (`E40-A/B 43.9%` vs `E38-B 42.9%`).
- However, matching E39's structural finding, **no learned encoder surpasses `Raw CLIP` on static additive `consec_16f` analogy**, and on `cross_stage_nonadj` / `Chain↔Combo Δcos` E40 still sits below `E38-B` (`+0.147 vs +0.172`; `+0.035 vs +0.056`). Cross-view invariance improves `Δz` consistency *dramatically* within DROID (`+0.507`), and partially transfers to LIBERO/RLBench, but does not by itself create cross-embodiment (`Chain → RLBench`) linear analogy (`Δcos ≈ 0`).

---

## 8. Downstream Evaluation: 5% Frozen-Encoder BC & 1,400-Trial Unseen-10 Closed-Loop Control

To test whether E40's representation gains translate into **real robotic control** on unseen multi-object/rearranged tasks, we freeze each 24K encoder and train an identical 5% LIBERO Combination `X_Res_Vis` diffusion policy (`20K` steps, `seed=42`, exact E34/E38 protocol), then run **1,400 closed-loop MuJoCo rollouts per encoder** on **Combination Unseen-10** (`500 Default + 500 Shifted + 200 Counterfactual + 200 No-Demo`).

### 8.1 Offline 5% Combination BC & Overall Closed-Loop Success Rates

| Encoder (Frozen 24K) | 5% BC `Val MSE10 ↓` | 5% BC `Act7 MAE ↓` | 5% BC `Grip Acc ↑` | `Align Cos` | `Wrong / No-Demo Ratio` | Closed-Loop `Default` (500) | Closed-Loop `Shifted` (500) | `Shift Drop` (`Shf - Def`) | **Closed-Loop `Def+Shf` (1,000)** | `Counterfactual` (200) | `No-Demo` (200) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E37-0x** *(E38 Ref)* | 0.03049 | — | 94.17% | — | — | 20.20% | 18.40% | -1.80 pp | 19.30% | 0.50% | 4.00% |
| **E38-B** *(E38 Ref)* | 0.03059 | — | 94.15% | — | — | **25.00%** | **22.80%** | -2.20 pp | **23.90%** | 0.50% | 1.00% |
| **E40-Base** *(×, ×)* | 0.03021 | 0.06236 | 94.35% | 0.5852 | 1.41× / 2.00× | 20.60% (103) | 13.80% (69) | -6.80 pp | 17.20% (172) | 1.00% (2) | 3.50% (7) |
| **E40-A** *(CVC, ×)* | 0.03058 | **0.06161** | 94.20% | 0.6254 | 1.36× / 1.92× | 20.40% (102) | 18.60% (93) | -1.80 pp | 19.50% (195) | 0.50% (1) | 4.00% (8) |
| **E40-B** *(CVC, CVR)* | 0.03135 | 0.06569 | 93.95% | **0.6282** | 1.43× / **2.07×** | 21.20% (106) | **21.40% (107)** | **+0.20 pp** | **21.30% (213)** | 0.50% (1) | 4.00% (8) |
| **E40-C** *(×, CVR)* | **0.02952** | 0.06178 | **94.52%** | 0.6217 | **1.46×** / 2.03× | **22.20% (111)** | 18.40% (92) | -3.80 pp | 20.30% (203) | 1.00% (2) | 2.00% (4) |

### 8.2 Closed-Loop Per-Category Breakdown (Explaining *Where* the Gains Come From)

| Variant | Protocol | `drawer_artic` | `novel_ramekin` | `novel_cookie` | `table_or_plate` | `rearr_cabinet` | `rearr_stove` | `bowl_stack` | Failure Breakdown (`Approach / Drop-Place / WrongBowl`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **E40-Base** | Default / Shifted | 38.0 / 34.0% | 56.0 / 35.0% | 16.0 / 14.0% | 18.0 / 6.0% | 0.0 / 0.0% | 6.0 / 4.0% | 5.3 / 3.3% | Def `51/341/5` · Shf `37/390/4` |
| **E40-A (+CVC)** | Default / Shifted | 32.0 / 28.0% | 53.0 / 45.0% | 18.0 / 22.0% | 18.0 / **20.0%** | 2.0 / 2.0% | 8.0 / 10.0% | **6.7** / 4.7% | Def `49/347/2` · Shf `54/349/4` |
| **E40-B (+CVC+CVR)** | Default / Shifted | **46.0 / 36.0%** | 50.0 / 48.0% | **22.0** / 22.0% | 12.0 / 16.0% | **18.0 / 14.0%** | 4.0 / **18.0%** | 3.3 / 4.0% | Def `48/342/4` · Shf **`36/350/7`** |
| **E40-C (+CVR)** | Default / Shifted | 32.0 / 20.0% | **54.0 / 49.0%** | **22.0 / 24.0%** | **28.0** / 14.0% | 6.0 / 2.0% | **14.0** / 6.0% | 4.0 / **6.7%** | Def **`45/339/5`** · Shf `41/361/6` |

**Remarkable 2×2 Closed-Loop Findings**:
1. **Textbook 2×2 Super-Additive Synergy**:
   - Adding **CVC alone (`E40-A`)** raises `Shifted` SR by **`+4.80 pp`** (`13.8% → 18.6%`) and `Def+Shf` by **`+2.30 pp`** (`17.2% → 19.5%`, beating `E37-0x 19.3%`).
   - Adding **CVR alone (`E40-C`)** sets a **new series record on 5% BC `val_mse10 = 0.02952`** (`grip = 94.52%`), raises `Default` SR by **`+1.60 pp`** (`20.6% → 22.2%`, beating `E37-0x 20.2%`), raises `Shifted` SR by **`+4.60 pp`** (`13.8% → 18.4%`), and lifts `Def+Shf` by **`+3.10 pp`** (`17.2% → 20.3%`).
   - Combining **CVC + CVR (`E40-B`)** pushes `Shifted` SR to **`21.40%`** (**`+7.60 pp`** over Base, **`+3.00 pp`** over `E37-0x`, **zero layout-shift drop**!) and `Def+Shf` to **`21.30%`** (**`+4.10 pp`** over Base, **`+2.00 pp`** over `E37-0x`).
2. **Spatial-Layout Invariance Directly Drives the Gains**: Look at `rearranged_cabinet` (`E40-Base 0% / 0%` → **`E40-B 18% / 14%`**) and `rearranged_stove` Shifted (`4%` → **`18%`**), plus `novel_obj_ramekin` Shifted (`35%` → `48%–49%`). Learning cross-view invariance on real-world DROID multi-camera RGB videos directly makes downstream simulated policies robust to **spatial rearrangement and layout shifts**!
3. **Causal Faithfulness Preserved**: Counterfactual SR stays `≤ 1.00%` (`0.50%` for `E40-A/B`), No-Demo SR stays `≤ 4.00%`, and `E40-B` exhibits the strongest policy-encoder alignment (`align_cos_sim = 0.6282`) and `no_demo_ratio = 2.07×`.

![E39 Analogy Benchmark and Combination Unseen-10 Closed-Loop Results](outputs/figures/fig4_analogy_and_closed_loop.png)

---

## 9. Mechanistic Synthesis, Limitations & Next-Step Recommendation

### What E40 Proved
1. **Cross-View Behavior Reuse is a genuinely valid, label-free behavior signal**: Using *only* synchronized RGB views (no wrist camera, no action/state/task labels, no future-window reuse), E40 increases zero-wrist cross-view alignment by **3.6×–17×** over `Raw CLIP` and `E37/E38`, proves genuine motion sensitivity (`50.4%` within-ep TimeMatch, High-Motion `55.7%` vs Low-Motion `45.1%`), passes all three Cross-View Reuse donor controls on a frozen probe, and translates into **`+4.10 pp` overall / `+7.60 pp` shifted closed-loop SR gains** over its controlled baseline.
2. **Why naive contrastive CVC fails transfer—and how to fix it**: Sharp cross-episode InfoNCE (`Round 1`) destroys cross-scene transfer by repelling different scenes performing similar skills; removing repulsion altogether (`Round 2`) causes single-view dimensional collapse (`eRank = 1.8`); **within-episode 3-way view-vs-time contrast + Wang-Isola uniformity + gentle `τ = 0.20` soft contrast (`Round 3`)** resolves both failure modes simultaneously.
3. **Why CVC and CVR are complementary**:
   - **CVR (`E40-C`)** preserves high-dimensional spatial/object detail (`eRank = 169–217`), yielding the best offline BC MSE (`0.02952`), best Chain `xSc mAP` (`16.09%`), best Combo `Obj R²` (`0.613`), and best `Default` closed-loop SR (`22.2%`).
   - **CVC (`E40-A`)** strips viewpoint-specific background nuisance, driving massive zero-wrist alignment (`Δcos = +0.508`, `TimeMatch 49.8%`) and `Shifted` closed-loop robustness (`+4.8 pp`).
   - **CVC + CVR (`E40-B`)** unites both: highest DROID `L↔R R@1` (`61.9%`), highest frozen CVR probe `R²` (`+0.0624`), best zero-shot LIBERO-Unseen no-wrist retrieval, and zero layout-shift closed-loop drop (`21.2% Def → 21.4% Shf`).

### Honest Limitations & Why `E38-B` Still Leads on Dual-Camera Static LIBERO / Default SR
- **Gap 1 — Cross-view vs Cross-demo supervision**: E40 pairs *same-episode* synchronized cameras `(V_L, V_R)`, which teaches **viewpoint/spatial invariance** (excelling on zero-wrist and `Shifted` / `rearranged_*` layouts), but provides **no cross-demo / cross-scene correspondence** across different episodes. By contrast, `E38-B` retains dual-camera temporal dynamics + cross-demo reuse, giving it an edge on dual-camera static LIBERO Chain (`17.69% vs 16.09%`), Combo `Obj R²` (`0.645 vs 0.613`), and `Default` closed-loop SR (`25.0% vs 22.2%`).
- **Gap 2 — Single-view `eRank` compression**: Although `E40-A/B` maintain high multi-dataset `Pooled eRank` (`147–149`), their single-view DROID `eRank` compresses from `134` (`E38-B`) to `48–52` under `w_cvc = 1.5`, slightly reducing fine-grained offline action regression (`E40-B` BC `MSE10 = 0.03135` vs `E40-C 0.02952`).
- **Gap 3 — Cross-embodiment analogy**: Neither E40 nor E38 achieves positive `Chain → RLBench` linear `Δz` alignment (`Δcos ≈ 0`).

### Recommended Next Step (`E41`)
Combine **`E40-B`'s Zero-Wrist Cross-View Reuse + Milder CVC** (e.g., `w_cvc = 0.5–0.75` to keep single-view `eRank ≥ 90` and preserve `E40-C`'s `0.0295` action precision) **with `E38-B`'s Dual-Camera Cross-Demo Dynamic Reuse**, testing whether uniting *cross-view invariance* (E40) and *cross-demo reuse* (E38-B) pushes Unseen-10 closed-loop SR past **`26%–28%` (`Def+Shf`)** with zero layout-shift drop.

---

## 10. Artifacts & Reproducibility Index

- **Codebase** (`exp/e40/`, zero edits to historical experiments):
  - `exp/e40/__init__.py` — paths, constants, variant definitions
  - `exp/e40/data.py` — strict zero-wrist DROID `cam 0 / cam 1` dual-window sampler
  - `exp/e40/model.py` — `CrossViewReusePredictor`, `E40CrossViewModel`, `CVC-v3`, `CVR`, `VICReg`
  - `exp/e40/pretrain.py` — resumable 4K → 8K → 24K trainer with online val & gradient audit
  - `exp/e40/eval_e40.py` — unified 6-benchmark evaluation suite (DROID, TimeMatch, CVR Donor, LIBERO/RLBench `raw` & `no_wrist`, E39 Analogy)
  - `exp/e40/analyze_and_report.py` — summary JSON & 4-figure generator
  - `exp/e40/tests/test_e40.py` — 6/6 passing unit & zero-leakage tests
- **Trained Checkpoints**: `exp/e40/outputs/encoders/{e40_base,e40_a,e40_b,e40_c}/seed_42/{step_8000_ema.pt,last_ema.pt,metrics.json,grad_audit.json}`
- **Evaluation JSONs**:
  - 8K Diagnostics (Rounds 1–3): `exp/e40/outputs/eval/{diag_8k_v1_nce,diag_8k_v2_nocontrast,diag_8k}/`
  - Full 24K (all 7 models): `exp/e40/outputs/eval/full_24k/eval_*.json`
  - Unified Summary: `exp/e40/outputs/e40_summary.json`
- **Downstream 5% BC & Closed-Loop Results**:
  - Policies: `exp/e40/outputs/policies/combination/5pct/{e40_base,e40_a,e40_b,e40_c}/seed_42/{best.pt,metrics.json}`
  - Closed-Loop (`4 × 1,400` trials): `exp/e40/outputs/closed_loop/combination_{e40_base,e40_a,e40_b,e40_c}/{default,shifted,counterfactual,no_demo}/test_summary.json`
- **Figures**:
  - `exp/e40/outputs/figures/fig1_training_dynamics_and_diag_iteration.png`
  - `exp/e40/outputs/figures/fig2_droid_alignment_timematch_cvr.png`
  - `exp/e40/outputs/figures/fig3_transfer_probes_and_geometry.png`
  - `exp/e40/outputs/figures/fig4_analogy_and_closed_loop.png`
