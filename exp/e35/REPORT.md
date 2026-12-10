# E35 — Multi-Dataset LAM-Free Reuse

> **核心问题**：*Can Cross-Demonstration Reuse independently learn transferable behavioral representations from heterogeneous unlabeled robot videos, without single-video predictive supervision?*

> **最终结论（清晰否定 + 完整机理定位）**：**No（在从随机初始化出发、完全移除单视频 LAM 自监督的条件下，现有 Cross-Demonstration Reuse 无法独立学出可迁移的行为表征）**。Group B (`Multi-Reuse-Dominant`, `0.25 L_CVGeo + 1.0 L_reuse`, 零 `L_LAM` / 零 `l_self`) 在训练早期即发生严重的 **Bootstrap / Rank-1 表征坍缩**（Pooled `eRank: 93.61 → 2.49`, `Anisotropy: 0.206 → 0.886`），在全部 4 个基准的表征探针、Donor Necessity 审计与下游 5% 策略上全面大幅劣于 Group A (`Multi-LAM + Reuse`)。按执行纪律，因 B 明显劣于 A，**停止且不补充 Seed 101 / 202**（并在 B 的离线 BC 明确呈现 `Wrong-Demo ≈ 1.00x` 无效条件信号后提前中止 B 的剩余 Chain BC 与 Combination 闭环评测以节约算力）。

## 执行摘要（Executive Summary）

- **严格单变量控制核验**：两组使用**比特级一致的随机初始化**（Seed 42，SHA-256 `local_encoder=085ad2810d829cf7`、`reuse_module=29d2dd98be272d75`）、完全相同的三数据集无标签平衡数据流（`86 Chain + 86 Combination + 84 RLBench`，21,885 条纯 RGB 视频，零 Action / Task ID / Language / Depth）、相同 Donor Pool（允许跨数据集 Donor）、相同 42.55M `LocalBehaviorEncoder`（`4×768` Tokens，保留 Compact Manifold、`op_dim=384` Op/Res Split 与 CV-Geo，**不使用 Global Mean Centering**）、相同 AdamW 优化器与 `32,184` 步预训练预算（GPU 1 `NVIDIA RTX A6000`）。
- **核心负面结果与机理发现（Group B 坍缩链条）**：
  1. **鸡生蛋启动瓶颈（Bootstrap Problem）**：无 LAM 自监督时，随机初始化的 `z_op` 不含运动动态信息，跨视频路由 `W` 选出的是无关 Donor，导致前向预测器 `F(v0, z_tilde)` 迅速退化为静态场景捷径（仅凭 `v0` 预测，停在 `dv_R² ≈ 0.38–0.42`）。
  2. **`L_cycle` 常数坍缩捷径与 Reuse–CV-Geo 梯度剧烈对抗**：Step 500 开启 `L_cycle = 1 - cos(enc(v_cf), z_donor)` 与 `L_equiv` 后，将所有视频压成同一常数向量可令 `L_cycle → 0`（step 4,023 时仅 `0.036`）；这与要求潜空间保留光流位移结构的 `L_CVGeo` 产生正面梯度冲突（step 2,000 时 **`cos(g_Reuse, g_CVGeo) = -0.973`**，step 24,138 达 **`-0.993`**）。
  3. **秩 1 坍缩引发梯度爆炸**：因 `λ_reuse=1.0` 压倒 `λ_CVGeo=0.25`，编码器在 step 4,023 前即坍缩至 `eRank = 1.03, Aniso = 0.978`；此后位移归一化与 VICReg 方差项分母趋零，导致编码器梯度范数从 `0.15` 飙升至 **`10⁴–10⁵`**，彻底破坏前向预测器与表征几何。
- **核心正面副发现（Group A 从零多数据集联合训练 + 无 Global Mean Centering）**：
  - 即使**完全从随机初始化起步**（不加载 E29 Chain 预训练权重）且**不使用 Global Mean Centering**，Group A (`1.0 LAM + 0.25 CV-Geo + 0.25 Reuse`) 依然全面收敛并取得极强跨数据集性能：
    - **Combination 5% 闭环 SR（主要下游指标）**：Val MSE10 **`0.02722`**（甚至略优于带 E29 暖启动的 E34 `0.02730`），闭环 Default **`38.00%`** (`190/500`)、Shifted **`37.20%`** (`186/500`)、CF **`1.50%`**、No-Demo **`0.00%`**。
    - **消除 E34 全局中心化带来的三顶点单纯形域分离**：原始未去均值 `z_op` 的跨仿真器垂直运动对齐（`dz` R@1）直接达到 **`Chain→RLB 82.4%`**、**`Combo→RLB 84.3%`**（E34 原始空间仅 `45.3% / 54.2%`），且零样本 `libero_unseen` 3D 物体运动 R² 达 **`0.6760`**（高于 E34 `0.6397`）。
    - **RLBench-18 5% Test BC**：MSE10 **`0.01698`**（优于 E34 `0.01792`），Wrong-Demo Ratio **`2.07x`**。

---

## 1. 实验设置与严格控制核验

| 控制维度 | Group A (`A_multi_lam_reuse`) | Group B (`B_multi_reuse_dom`, LAM-Free) |
| :--- | :---: | :---: |
| **目标函数** | `L_LAM + 0.25 L_CVGeo + 0.25 L_reuse` | `0.25 L_CVGeo + 1.0 L_reuse`（零 `L_LAM`，零 `l_self`） |
| **单视频未来预测监督** | 开启（`l_dv + 0.65 l_bot + 0.25*0.5 l_self`） | **完全移除（`0.0`，单元测试确认 LAM 头部梯度严格为 `None`）** |
| **非预测结构正则** | Compact Manifold + Op/Res (`l_vic`, `0.015 z_res²`, `0.003 z_op²`) | 相同（`l_vic` + `0.015 z_res²` + `0.003 z_op²`，梯度占比 `<1%`） |
| **Global Mean Centering** | 关闭（`λ_mean = 0`） | 关闭（`λ_mean = 0`） |
| **随机初始化指纹 (Seed 42)** | `enc=085ad2810d829cf7`, `reu=29d2dd98be272d75` | **完全一致** (`enc=085ad2810d829cf7`, `reu=29d2dd98be272d75`) |
| **数据与平衡采样** | Chain 13,995 + Combo 6,090 + RLB 1,800；`86/86/84` | 完全一致的随机采样流（`seed+3500`） |
| **训练预算与优化器** | `32,184` steps，AdamW `lr=2e-4`，5% Cosine，EMA `0.999` | 完全一致 |
| **监督禁令核查** | 零 Action / Task ID / Language / Depth | 零 Action / Task ID / Language / Depth |

---

## 2. 预训练动态与 Reuse / CV-Geo 实际梯度贡献审计

![Pretraining Dynamics and Gradient Audit](outputs/figures/fig1_pretrain_and_grad_audit.png)

### 2.1 `LocalBehaviorEncoder` 梯度贡献对比（Norm / 投影占比 `dot(g_k, g_tot)/||g_tot||²` / 梯度余弦）

| Step | A `||g_LAM||` / `||g_CVG||` / `||g_Reu||` | A `proj%` (LAM / CVG / Reu) | A `cos(Reu,CVG)` | B `||g_CVG||` / `||g_Reu||` / `||g_cReg||` | B `norm%` (CVG / Reu) | B `proj%` (CVG / Reu) | B `cos(Reu,CVG)` |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `100` | `0.020 / 0.003 / 0.005` | `93.5% / 1.5% / 5.1%` | `-0.001` | `0.003 / 0.140 / 0.013` | `2.2% / 89.8%` | `+0.0% / +99.5%` | **`-0.015`** |
| `600` | `0.009 / 0.047 / 0.037` | `4.2% / 86.0% / 9.8%` | `-0.759` | `0.004 / 0.004 / 0.002` | `39.8% / 40.3%` | `+44.7% / +45.2%` | **`+0.135`** |
| `2,000` | `0.040 / 0.014 / 0.014` | `82.3% / 7.5% / 10.2%` | `-0.308` | `0.319 / 0.215 / 0.002` | `59.5% / 40.2%` | `+240.9% / -141.7%` | **`-0.973`** |
| `4,023` | `0.031 / 0.011 / 0.012` | `81.6% / 7.3% / 11.1%` | `-0.307` | `0.152 / 0.164 / 0.004` | `47.5% / 51.2%` | `+3.4% / +96.5%` | **`-0.900`** |
| `8,046` | `0.027 / 0.009 / 0.015` | `76.7% / 2.3% / 21.0%` | `-0.415` | `6.135 / 108.496 / 0.781` | `5.3% / 94.0%` | `+0.7% / +99.0%` | **`+0.066`** |
| `12,069` | `0.022 / 0.009 / 0.012` | `76.0% / 5.3% / 18.8%` | `-0.434` | `226.436 / 232.490 / 4.210` | `48.9% / 50.2%` | `+48.1% / +51.0%` | **`-0.589`** |
| `16,092` | `0.021 / 0.009 / 0.011` | `82.4% / 6.1% / 11.5%` | `-0.492` | `45874.969 / 172214.094 / 348.696` | `21.0% / 78.8%` | `-33.4% / +133.1%` | **`-0.966`** |
| `20,115` | `0.020 / 0.010 / 0.012` | `81.1% / 8.5% / 10.4%` | `-0.614` | `956.944 / 7376.250 / 6.989` | `11.5% / 88.4%` | `-2.9% / +103.0%` | **`-0.339`** |
| `24,138` | `0.015 / 0.014 / 0.014` | `74.6% / 21.4% / 4.0%` | `-0.813` | `322234.594 / 368859.188 / 644.779` | `46.6% / 53.3%` | `-363.3% / +462.4%` | **`-0.993`** |
| `28,161` | `0.012 / 0.011 / 0.012` | `64.8% / 10.5% / 24.7%` | `-0.715` | `4402.604 / 62126.105 / 240.001` | `6.6% / 93.0%` | `-5.1% / +104.7%` | **`-0.718`** |
| `32,184` | `0.008 / 0.012 / 0.012` | `48.9% / 16.7% / 34.4%` | `-0.734` | `1225.625 / 11780.946 / 62.218` | `9.4% / 90.2%` | `+3.0% / +97.2%` | **`+0.199`** |

### 2.2 梯度审计核心解读

1. **Group A 中 LAM 承担了前期 75%–82% 的有效梯度主轴**：在 step `2,000–24,138` 间，LAM 提供稳定的高秩视频动力学基础（`||g_LAM|| ≈ 0.015–0.040`，`proj% = 74.6%–82.4%`），Reuse（`proj% = 10%–34%`）与 CV-Geo（`proj% = 2%–21%`）在 LAM 锚定好的良态流形上塑形跨视频复用与跨视角几何，整体梯度范数始终保持在 `O(10⁻²)` 级稳定收敛。
2. **Group B 中 Reuse 虽占据 50%–99% 梯度主导权，但由 `L_cycle + L_equiv` 主导了坍缩式对抗**：
   - Step 100（`L_cycle` 关闭）：`reuse_balvic` 占 `90.6%` 投影份额，跨视频预测 `reuse_pred` 仅占 `8.9%`（随机路由下缺乏可学习的跨视频信号）。
   - Step 2,000（`L_cycle` 开启后）：`reuse_cyceq` 梯度暴涨（`||g_cyceq|| = 0.182` vs `||g_pred|| = 0.008`），并与 `L_CVGeo`（`||g_cvgeo|| = 0.319`）形成近乎完全反向对抗（**`cos(g_Reuse, g_CVGeo) = -0.973`**），双方在总梯度上相互抵消（`proj%: CVG +240.9% vs Reu -141.7%`）。
   - Step 4,023–32,184：`z_op` 彻底坍缩至近秩 1（`eRank: 1.03 → 2.1`, `Aniso: 0.978 → 1.000 → 0.885`），导致归一化位移与方差项分母趋零，梯度爆炸至 **`10⁴–10⁵`**（step 24,138 `||g_Reuse|| = 368,859`, `||g_CVGeo|| = 322,235`, `cos = -0.993`），依靠 `grad_clip=0.5` 勉强保持数值有限但表征完全失效。
   - 同时证实非预测的 Op/Res 正则 `compact_reg` 并非罪魁：其投影贡献在全周期绝大部分步骤仅 `0.1%–0.9%`。

### 2.3 预训练验证轨迹（每 4,023 步 EMA）

| Step | A Donor `dv_R²` (Ch/Co/RL) | A `eRank` / `Aniso` | A `xDS%` | B Donor `dv_R²` (Ch/Co/RL) | B `eRank` / `Aniso` | B `xDS%` |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `-1.022 / -1.232 / -1.046` | `90.6 / 0.5614` | `67.6%` | `-1.022 / -1.232 / -1.046` | `90.6 / 0.5614` | `67.6%` |
| `4,023` | `0.517 / 0.472 / 0.454` | `75.9 / 0.4822` | `34.4%` | `0.392 / 0.331 / 0.321` | `1.0 / 0.9781` | `63.7%` |
| `8,046` | `0.566 / 0.526 / 0.507` | `80.4 / 0.2012` | `35.0%` | `0.422 / 0.376 / 0.379` | `1.9 / 0.9990` | `65.4%` |
| `12,069` | `0.582 / 0.544 / 0.528` | `81.6 / 0.1972` | `37.6%` | `-0.036 / -0.045 / -0.016` | `6.0 / 1.0000` | `61.7%` |
| `16,092` | `0.595 / 0.553 / 0.539` | `81.4 / 0.1938` | `39.3%` | `-0.025 / -0.031 / -0.030` | `2.5 / 0.9659` | `63.2%` |
| `20,115` | `0.603 / 0.562 / 0.550` | `80.8 / 0.2115` | `40.7%` | `-0.084 / -0.097 / -0.087` | `3.5 / 0.8829` | `63.3%` |
| `24,138` | `0.608 / 0.566 / 0.553` | `78.1 / 0.2216` | `41.5%` | `-0.985 / -1.805 / -1.389` | `1.6 / 0.9989` | `66.7%` |
| `28,161` | `0.610 / 0.568 / 0.555` | `74.4 / 0.2112` | `41.0%` | `-0.138 / -0.142 / -0.159` | `3.2 / 0.9598` | `58.8%` |
| `32,184` | `0.611 / 0.569 / 0.555` | `72.6 / 0.2074` | `40.9%` | `-0.355 / -0.301 / -0.183` | `2.1 / 0.8845` | `68.9%` |

---

## 3. 核心评测 I：三数据集 + 零样本未见域表征（Representation）

![Representation Comparison](outputs/figures/fig2_repr_comparison.png)

### 3.1 综合表征探针、检索与几何指标（Seed 42 `last_ema.pt`）

| Benchmark & 指标 | Group A (`Multi-LAM + Reuse`) | Group B (`Multi-Reuse-Dom`, LAM-Free) | Δ (`B − A`) |
| :--- | :---: | :---: | :---: |
| Chain `val_v100`: Action Probe R² (full) | **`0.9243`** | `0.5626` | `-0.3618` |
| Chain `val_v100`: Action Probe R² (`z_op`) | **`0.9111`** | `0.5478` | `-0.3633` |
| Chain `val_v100`: 3D Object Motion R² (12D) | **`0.8677`** | `0.3239` | `-0.5438` |
| Chain `val_v100`: Manip Stage Macro-F1 | **`88.42%`** | `41.26%` | `-47.17 pp` |
| Chain `val_v100`: Contact State Macro-F1 | **`89.60%`** | `46.01%` | `-43.59 pp` |
| Chain `val_v100`: Cross-Scene Retrieval mAP | **`34.01%`** | `1.28%` | `-32.73 pp` |
| Chain `val_v100`: Cross-Object Retrieval mAP | **`22.75%`** | `1.81%` | `-20.94 pp` |
| Zero-Shot `libero_unseen`: Action Probe R² (`z_op`) | **`0.7504`** | `0.2413` | `-0.5091` |
| Zero-Shot `libero_unseen`: 3D Object Motion R² | **`0.6760`** | `0.1189` | `-0.5571` |
| Zero-Shot `libero_unseen`: Manip Stage Macro-F1 | **`70.11%`** | `23.70%` | `-46.41 pp` |
| Zero-Shot `libero_unseen`: Contact State Macro-F1 | **`75.30%`** | `31.39%` | `-43.91 pp` |
| Zero-Shot `libero_unseen`: Cross-Scene / Cross-Obj mAP | **`6.25%`** | `0.86%` | `-5.39 pp` |
| Combination Unseen-10: S5 Action Probe R² (full) | **`0.8830`** | `-0.6617` | `-1.5447` |
| Combination Unseen-10: S5 Action Probe R² (`z_op`) | **`0.8769`** | `-0.4246` | `-1.3015` |
| Combination Unseen-10: 3D Object Motion R² (`z_op`) | **`0.8237`** | `0.0286` | `-0.7951` |
| Combination Unseen-10: Manip Stage Macro-F1 | **`83.06%`** | `42.27%` | `-40.79 pp` |
| Combination Unseen-10: Contact State Macro-F1 | **`97.26%`** | `71.66%` | `-25.60 pp` |
| Combination Unseen-10: Cross-Obj/Task Stage R@1 | **`82.53%`** | `41.87%` | `-40.66 pp` |
| RLBench-18: S5 Test Velocity Probe R² (full) | **`0.7604`** | `0.0909` | `-0.6695` |
| RLBench-18: 12→6 Held-Out Unseen Task Probe R² | **`0.4889`** | `-0.0869` | `-0.5758` |
| RLBench-18: 3D RGB-D Scene Flow R² (`z_op`) | **`0.2256`** | `0.0054` | `-0.2202` |
| RLBench-18: Manip Stage Macro-F1 | **`78.55%`** | `22.98%` | `-55.57 pp` |
| RLBench-18: Cross-Task Stage R@1 | **`64.47%`** | `30.93%` | `-33.54 pp` |

### 3.2 几何结构（Effective Rank / Anisotropy）、Dataset Identity Probe 与跨数据集检索

| 几何 / 域混淆指标 (`z_op` 1536D) | Group A (`Multi-LAM + Reuse`) | Group B (`Multi-Reuse-Dom`, LAM-Free) |
| :--- | :---: | :---: |
| Chain `val_v100` (eRank / Aniso / `z_res` 能量比) | **`106.3 / 0.3719 / 1.0%`** | `3.15 / 0.9412 / 9.6%` |
| Combination Unseen-10 (eRank / Aniso) | **`95.71 / 0.2967`** | `2.18 / 0.9528` |
| RLBench Val+Test (eRank / Aniso) | **`140.57 / 0.4764`** | `1.91 / 0.8012` |
| **Pooled 3-Dataset** (eRank / Aniso / Unif-raw) | **`93.61 / 0.2059 / -2.885`** | `2.49 / 0.8855 / -0.292` |
| **Dataset Identity Probe (3-Way `z_op` / `z_full` / CLIP `v0`)** | `99.27% / 99.31% / 99.80%` | `81.90% / 82.69% / 99.80%` *(坍缩伪影)* |
| **Pooled Cross-Dataset kNN (Top-1 / Top-10)** | `0.80% / 2.73%` | `21.93% / 28.28%` *(坍缩伪影)* |
| **Reuse Cross-Dataset Donor Weight (%)** | **`36.82%`** | `67.54%` *(≈随机 66.7%)* |

#### 跨数据集检索（6 个有向对，Raw / Centered `z_op`）

| 跨数据集检索对 (`Src → Dst`) | A `dz` R@1 (Raw / Cent) | B `dz` R@1 (Raw / Cent) | A Stage R@1 (Raw / Cent) | B Stage R@1 (Raw / Cent) |
| :--- | :---: | :---: | :---: | :---: |
| `Chain → Combination` | **`92.6%` / `91.2%`** | `60.6%` / `50.7%` | **`73.0%` / `70.7%`** | `34.5%` / `19.8%` |
| `Combination → Chain` | **`93.2%` / `91.7%`** | `48.8%` / `59.2%` | **`69.6%` / `66.0%`** | `29.2%` / `25.6%` |
| `Chain → RLBench` | **`82.4%` / `86.2%`** | `57.7%` / `42.8%` | **`14.3%` / `15.4%`** | `14.2%` / `5.7%` |
| `RLBench → Chain` | **`73.8%` / `73.3%`** | `43.0%` / `72.8%` | **`15.6%` / `19.4%`** | `9.7%` / `12.1%` |
| `Combination → RLBench` | **`84.3%` / `85.4%`** | `57.5%` / `36.4%` | **`10.7%` / `9.7%`** | `18.9%` / `4.2%` |
| `RLBench → Combination` | **`77.9%` / `79.2%`** | `57.4%` / `71.6%` | **`8.7%` / `13.7%`** | `18.1%` / `10.9%` |

---

## 4. 核心评测 II：Donor Necessity（正常 Donor vs Random/Shuffled vs Null）

![Donor Necessity Audit](outputs/figures/fig3_donor_necessity.png)

| 数据集 / 组别 | Normal Soft-16 `R²` | Normal Top-1 `R²` | Anti-Scene `R²` | Shuffled `R²` | Null Mean `R²` | Null Zero `R²` | Self `R²` (ref) | ErrRed vs Shuf | CF Donor Win % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A (`LAM+Reuse`) — `chain` | `0.5978` | `0.5354` | `0.5174` | `0.1403` | `0.4143` | `0.3004` | `0.7184` | `+53.2%` | `100.0%` |
| A (`LAM+Reuse`) — `combination` | `0.5322` | `0.4807` | `0.4702` | `0.2308` | `0.3661` | `0.3514` | `0.6682` | `+39.2%` | `62.9%` |
| A (`LAM+Reuse`) — `rlbench` | `0.5394` | `0.4818` | `0.5152` | `0.3282` | `0.4279` | `0.4141` | `0.6526` | `+31.4%` | `48.4%` |
| **A (`LAM+Reuse`) — `POOLED 3-DS`** | **`0.5641`** | `0.4901` | `0.5195` | `0.2256` | `0.3951` | `0.3552` | `0.6812` | Strict XDS `0.5362` (`+40.2%`) | `100.0%` |
| B (`Reuse-Dom`) — `chain` | `-0.4427` | `-0.3363` | `-0.4974` | `-0.7165` | `-0.7063` | `-11.8591` | `-0.7036` | `+15.9%` | `40.6%` |
| B (`Reuse-Dom`) — `combination` | `-0.3383` | `-0.2978` | `-0.3558` | `-0.5007` | `-0.4360` | `-10.0373` | `-0.4826` | `+10.8%` | `44.9%` |
| B (`Reuse-Dom`) — `rlbench` | `-0.1930` | `-0.2582` | `-0.1969` | `-0.5687` | `-0.1159` | `-1.9599` | `-0.5653` | `+23.9%` | `44.1%` |
| **B (`Reuse-Dom`) — `POOLED 3-DS`** | **`-0.2982`** | `-0.2698` | `-0.3112` | `-0.6176` | `-0.2654` | `-7.8146` | `-0.6062` | Strict XDS `-0.3055` (`+20.4%`) | `35.9%` |

- **Donor Necessity 结论**：
  - **Group A 展现了真实的跨视频/跨数据集 Donor 依赖**：Normal Soft Donor (`0.532–0.598`) 与单个 Top-1 Donor (`0.481–0.535`) 远高于 Shuffled Donor (`0.140–0.328`，降错 `+31%` 至 `+53%`)、Null Mean (`0.366–0.428`) 与 Null Zero (`0.300–0.414`)；在 Pooled 3-Dataset 上严格仅使用**异数据集 Donor** 仍达 `R² = 0.5362`（较异数据集 Shuffled 降错 **`+40.2%`**），且 Chain 反事实 Donor 采纳胜率达 **`100.0%`**。
  - **Group B 彻底失效**：所有条件 `dv_R²` 均为负值（Normal `-0.19 ~ -0.44`，劣于均值基线 `0.0`），反事实采纳胜率仅 `40.6%–44.9%`（低于 50% 随机猜测），且 Pooled 上 `Null Mean (-0.265)` 甚至高于 `Normal Soft (-0.298)`——证实 LAM-free 训练下的 Reuse 并未学出有效的跨视频复用机制。

---

## 5. 核心评测 III：固定 5% 下游策略迁移（冻结 Encoder + 未修改 `X_Res_Vis`）

![5% Downstream Policy Comparison](outputs/figures/fig4_downstream_5pct.png)

### 5.1 三基准 5% 离线 BC 汇总（Seed 42）

| 基准 | 指标 | Group A (`Multi-LAM + Reuse`) | Group B (`Multi-Reuse-Dom`, LAM-Free) | 解读 |
| :--- | :--- | :---: | :---: | :--- |
| **Combination (5%=369)** *(主指标)* | Val MSE10 ↓ / Grip Acc ↑ | **`0.02722`** / **`94.66%`** | `0.03621` / `93.52%` | B 误差高 **`+33.0%`** |
| **Combination (5%=369)** | Wrong-Demo / No-Demo Ratio ↑ | **`1.69x`** / **`2.47x`** | `1.01x` / `1.05x` | B **零 Demo 条件敏感度** |
| **RLBench-18 (5%=90)** | Test MSE10 ↓ / Grip Acc ↑ | **`0.01698`** / **`95.62%`** | `0.01984` / `94.89%` | B 误差高 **`+16.8%`** |
| **RLBench-18 (5%=90)** | Test Wrong-Demo / No-Demo ↑ | **`2.072x`** / **`2.230x`** | `1.000x` / `1.008x` | B **完全忽略 Demo** |
| **Goal Chain (5%=700)** | Val MSE10 ↓ / Grip Acc ↑ | **`0.01207`** / **`97.81%`** | `0.01561` / `97.65%` *(于 step 21,448 提前终止)* | B 误差高 **`+31.2%`** |
| **Goal Chain (5%=700)** | Wrong-Demo / No-Demo Ratio ↑ | **`1.48x`** / **`1.73x`** | `1.01x` / `1.03x` | B **完全忽略 Demo** |

### 5.2 Combination 5% 闭环 SR（Group A 完整实测；Group B 因表征坍缩 + `Wrong-Demo=1.00x` 提前中止）

| 协议（`seed_base=2000`, EGL GPU 1） | 局数 | Group A (`Multi-LAM + Reuse`, 从零训练) | 失败分解 |
| :--- | :---: | :---: | :--- |
| `default` | `500` | **`38.00%`** (`190/500`) | `{'grasped_wrong_place_or_drop': 263, 'success': 190, 'never_grasped_approach_fail': 32, 'wrong_bowl_grasped': 15}` |
| `shifted` | `500` | **`37.20%`** (`186/500`) | `{'success': 186, 'grasped_wrong_place_or_drop': 281, 'never_grasped_approach_fail': 24, 'wrong_bowl_grasped': 9}` |
| `counterfactual` | `200` | **`1.50%`** (`3/200`) | `{'never_grasped_approach_fail': 132, 'grasped_wrong_place_or_drop': 43, 'wrong_bowl_grasped': 22, 'success': 3}` |
| `no_demo` | `200` | **`0.00%`** (`0/200`) | `{'never_grasped_approach_fail': 129, 'grasped_wrong_place_or_drop': 46, 'wrong_bowl_grasped': 25}` |

> 注：Group A 在**完全从零随机初始化**、**无 Global Mean Centering** 的条件下，Combination 5% 闭环仍取得 **Default `38.00%` / Shifted `37.20%` / CF `1.50%` / No-Demo `0.00%`**（与 E34 暖启动版 Default `38.80%` 基本持平，且大幅超越所有单域 Chain-only 基线 `28.4%–34.0%`）；而 Group B 在三个基准的 5% 策略中 `Wrong-Demo Ratio` 均为 `1.00x`、`No-Demo Ratio` 均为 `1.01x–1.03x`，证明下游策略已退化为纯单帧视觉捷径（完全无法读取 Demo 行为表征），故经用户确认提前终止 Group B 剩余闭环评测。

---

## 6. 核心问题最终回答与下一步科学启示

> **Can Cross-Demonstration Reuse independently learn transferable behavioral representations from heterogeneous unlabeled robot videos, without single-video predictive supervision?**

**回答：不能（No — 至少在当前架构与从随机初始化直接训练的条件下不能）。**

E35 清晰揭示了 **LAM 与 Cross-Demonstration Reuse 之间非对称的协同分工**：
1. **LAM 是不可替代的“动力学冷启动锚（Bootstrap Anchor）”**：单视频状态变化预测（`L_LAM`）不需要任何路由就能从 step 1 开始把高维视觉变化映射为高秩、物理有意义的动作流形（`eRank ≈ 70–106`），为跨视频路由 `W_ij` 提供可用的初始相似度度量。
2. **无 LAM 时，现有 Reuse 目标存在致命的“鸡生蛋 + `L_cycle` 常数坍缩”双陷阱**：在随机初始化阶段，`W_ij` 无法选出语义匹配的跨视频 Donor，前向预测器退化为静态 `v0` 捷径；随后 `L_cycle` 驱动编码器将所有视频坍缩至同一常数点以零成本满足循环一致性，直接对抗 `L_CVGeo`（`cos = -0.973 ~ -0.993`），引发秩 1 坍缩与梯度爆炸。
3. **实证正向收获**：**Multi-Dataset `LAM + CV-Geo + Reuse`（去掉 Global Mean Centering，完全从随机初始化起步）** 不仅在 Combination 5% 闭环（`38.00%`）、RLBench Test BC（`0.01698`）和零样本 `libero_unseen`（3D Obj R² `0.6760`）上保持一线水准，还彻底解决了 E34 中 Global Mean Centering 造成的跨仿真器域分离问题（原始 `z_op` 跨仿真器 `dz` 检索直接达 `82%–84%`）。
4. **如果未来仍想探索 LAM-Free 或极低 LAM 权重 Reuse**：关键不在于简单放大 `λ_reuse`，而在于解决冷启动与坍缩根因——例如：(a) 移除或对 `L_cycle` 加入 stop-grad / 显式去均值对比负样本，避免常数解令 `L_cycle=0`；(b) 采用短程 LAM Warm-Start 或两阶段退火（前 2–4k 步 LAM 破冰，后期衰减至 0），区分“冷启动必需”与“稳态维持必需”。
