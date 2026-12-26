# D13.1 — Multi-Source Representation Diagnosis & Foreground Routing Report

> **Seed**: `seed=42`（全程单种子探索性证据；按 D12 三种子协同方差参考：LIBERO Combination SD `±5.2–7.3 pp`、Goal Chain SD `±2.3–6.0 pp`）。
> **隔离与范围**：所有新产物均保存在 `exp_d/d13_1/`，未覆盖原 D3 / D13 实验。按用户确认的**方案 A**，Phase 3 完成了 **LIBERO Combination A/B/C/D 完整 2×2 反事实矩阵（`N=1,000 + CF + NoDemo` + `D6.3 / 0E-KV / 0F`）**，主动跳过了边际收益低的导出期 Arm E、Goal Chain C/D 与跨模拟器版本（本机 Isaac Sim 6.0.1 vs 原 5.0）的 RoboLab 训练。

---

## 一、核心结论速览

1. **D13 不存在服务器迁移导致的执行偏差**（Phase 0，8/8 校验通过）。
2. **`D13-Reuse` 并非全局表征坍缩**：RoboLab 报告中的 `eRank=5.1` 实为全局 mean-pool `full (768D)` 的**特征值熵秩（`EV_eR`）**（`5.2` vs `D3=34.6`），而标准奇异值熵秩（`SV_eR`）仍为 `152.9`（`flat_32xD=326.6 > D3=317.3`），静态物体/任务/阶段/运动线性探针基本保留（`obj=100%, task=96.7%, progR2=+0.958, jdR2=+0.891`）。谱集中（`e1=0.683, k90=8`）在 **Stage 1 `16K`** 即已形成；真正退化的是 **`z_ctx`** 的精细静态区分（`task 97.2% → 93.3%`, `mustard L/R 98.9% → 88.3%`）。
3. **根因确认：`D13-E0` 在 LIBERO 上发生跨相机能量反转并锁死在静止边界**（Phase 2）。排除相机顺序/索引/归一化 Bug 后，五个域的 DINO 原始运动 93–98% 均在 `cam1`（腕部）。`D13-E0` 在 DROID/RoboLab 上集中于 `cam1`（`89–94%, c1/c0=1.39–1.40`），但在 LIBERO 上反转为 `cam0` 占 **`79.7%`**（`c1/c0=0.87`, `P@8: 0.450 → 0.066`），腕部前 3 行几乎归零，大量选格落到 `cam0` 底部桌面/边缘与顶部背景。
4. **导出期单独替换 `E0` 无法救回 `D13-Reuse`，但证实 `D13-E0` 本身具有显著破坏性**（Phase 3，Combination `N=1,000`）：
   - `D − A`（`D3 + D13-E0` vs `D3 + D3-E0`）：**`-5.70 pp`** (`[-8.9, -2.3]`, McNemar **`p=0.00084`**，`wb: 14→35, ng: 55→80`)
   - `C − B`（`D13-Reuse + D3-E0` vs `D13-Reuse + D13-E0`）：**`-0.50 pp`** (`[-3.8, +2.8]`, `p=0.815`, `ng: 41→93`)
   - 2×2 交互项 `(C − B) − (A − D)`：**`-6.20 pp`** (`[-10.8, -1.6]`, perm **`p=0.0070`**) — 表明 `D13-Reuse` 在 **59K 预训练期间已与 `D13-E0` 发生共适应**，必须修复**预训练期路由**。
5. **LIBERO 与 DROID 间存在正向跨域供体，但当前 Router 因相机分布错位而无法检索**（Phase 4）：`D13-Reuse` 的 `Oracle-256` 在双向均超过 `Null`（`L←D R²=+0.339 > +0.265`；`D←L R²=+0.237 > +0.076`），但 Router Soft 的 `GainNull` 分别为 `-0.112` 与 `-0.001`，直接对应其跨域同相机匹配率跌至 **`25.3%`**（同域 `95.0–98.5%`）。

---

## 二、Phase 0：D13 执行完整性审计

产物：[phase0_audit.json](outputs/phase0_audit/phase0_audit.json)

| 校验项 | 结果 | 关键实测值 |
|---|:---:|---|
| Stage-1 / D13-LAM / D13-Reuse `Anchor E0` 完全一致 | PASS | max abs diff = **`0.0`** |
| `target_y_rms` 缓冲区完全一致 | PASS | `libero=0.570733`, `droid=0.682301`, `pooled=0.628996` |
| `step_016000` milestone 与 Stage-1 一致 | PASS | max abs diff = **`0.0`** |
| EMA 影子权重与 `encoder_ema.pt` 一致 | PASS | `stage1 / d13_lam / d13_reuse` max diff = **`0.00e+00`** |
| Global step 单调递增、无 LR 跳变 | PASS | `gaps=[]`, `lr_jumps=0`；`d13_reuse` `opt_step=[59454, 79273]`（`reuse_module` 于 19819 接入，精确差 `79273-19819=59454`） |
| 导出 `chunk_cache_32x768.pt` 在线一致性（6 条 val eps） | PASS | `min_chunk_cosine`: `d3=0.999994`, `d13_lam=0.999999`, `d13_reuse=1.000000` |
| RoboLab Real-DROID Prompt 与 DROID-30K 物理轨迹重叠 | PASS | **`0/50`** slots（`0/36` unique）在 train/val/test 中，全部在 33K 池外 |
| 实际曝光比例 & RoboLab 5 模型配置一致性 | PASS | LIBERO `10,147,072` / DROID `10,146,816`（精确 50/50）；5 模型 `bs=256, steps=20000, lr=1.5e-4, seed=42, H=16` |

- **`converged=False` 原因核查**：
  - `stage1_shared`（19,819）：作为 4.95× 扩展的 bootstrap 阶段按计划停止，`lam_val` 仍在下降（`-2.880 → -2.853`）。
  - `d13_lam`（79,273）：**DROID** `lam_future_loss` 全程平直于 `1.400`（`1.393 → 1.400`），而 **LIBERO** `lam_future_loss` (`1.257 → 1.036`) 与 `lam_end_nce` (`2.005 → 0.674`) 在末尾 20K 仍在大幅下降，同时 `z_op eRank` 单调压缩（`73.7 → 59.8`）。
  - `d13_reuse`（79,273）：`mean_reuse_soft_r2` 趋于平台（`0.361 → 0.366`, `tail_delta=+0.0047 < 0.008`, `converged=True`），`eRank` 升至 `137.4`（LIBERO）/ `76.7`（DROID）。

---

## 三、Phase 1：多域冻结表征诊断

产物：[phase1_repr_diag.json](outputs/phase1_repr/phase1_repr_diag.json)

### 3.1 `RoboLab eRank=5.1` 差异复现与统一口径

对 `exp_d/d13/robolab/outputs/chunk_caches/*_s42_chunks_32x768.pt` 做 global mean-pool `(N, 768)` 的直接核对：

| 模型 | norm | `SV_eR(c)` (Roy&Vetterli) | `EV_eR(c)` (`σ²` 熵秩) | `PR(c)` | `z_op SV_eR(c)` | `z_op EV_eR(c)` |
|---|---:|---:|---:|---:|---:|---:|
| `raw_125hz` | 10.87 | 310.7 | 26.2 | 8.8 | — | — |
| `lam_base` | 18.76 | 271.5 | 36.5 | 13.6 | 184.7 | 35.1 |
| `d3_cell_reuse` | 14.49 | 268.3 | **34.6** | 13.5 | 200.8 | 41.5 |
| `d13_lam` | 15.34 | 160.0 | **8.5** | 2.9 | 109.9 | 5.9 |
| `d13_reuse` | 7.64 | **152.9** | **5.2** | 2.3 | **139.5** | 14.4 |

- 原报告 `32.8 / 8.2 / 5.1` 对应的是 **`EV_eR(c)`（方差熵秩）**，放大了主奇异值的权重；`d13_reuse` 在 `robolab_sim` 上的 `flat_32xD` eRank 仍为 **`326.6`**（高于 `d3` 的 `317.3`）。
- **发生时机**：`robolab_sim` 的谱集中（`e1=0.683, k90=8`）在 **`stage1_step_016000`** 就已形成（`stage1_19819: e1=0.661, k90=8`；`d13_reuse: e1=0.619, k90=8`；`d3: e1=0.199, k90=43`）。**不是**长周期 Reuse 训练后期突然坍缩。

### 3.2 统一口径表征几何（LIBERO Chain / DROID / RoboLab Sim，gated）

| 域 | 模型 | `z_op per_cell` | `z_op fg8` | `z_op gpool` | `z_op flat` | `full gpool` | `z_ctx gpool` | `center4 CKA (u/g)` | `ctx→op / op→ctx R² (g)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LIBERO Chain | `d3_cell_reuse` | 263.6 | 204.2 | 200.7 | 421.4 | 216.0 | 167.2 | 0.814 / 0.222 | +0.72 / +0.83 |
| LIBERO Chain | `d13_lam` | 187.6 | 157.9 | 141.9 | 307.9 | 193.4 | 166.2 | 0.908 / 0.908 | +0.92 / +0.90 |
| LIBERO Chain | `d13_reuse` | 255.4 | 202.2 | 198.9 | 410.0 | 225.1 | 163.5 | 0.827 / 0.196 | +0.67 / +0.83 |
| DROID | `d3_cell_reuse` | 250.9 | 233.2 | 229.0 | 422.8 | 257.8 | 204.5 | 0.859 / 0.122 | +0.60 / +0.72 |
| DROID | `d13_lam` | 171.3 | 145.2 | 141.3 | 425.2 | 172.3 | 137.6 | 0.589 / 0.589 | +0.93 / +0.95 |
| DROID | `d13_reuse` | 197.3 | 172.2 | 170.3 | 423.5 | 172.4 | 118.0 | 0.796 / 0.295 | +0.65 / +0.91 |
| RoboLab Sim | `d3_cell_reuse` | 203.3 | 181.1 | 178.3 | 317.3 | 192.7 | 146.8 | 0.965 / 0.203 | +0.68 / +0.89 |
| RoboLab Sim | `d13_lam` | 155.5 | 112.5 | 101.8 | 307.6 | 124.8 | 104.7 | 0.663 / 0.663 | +0.98 / +0.98 |
| RoboLab Sim | `d13_reuse` | 168.5 | 131.9 | 129.6 | 326.6 | 115.4 | 77.0 | 0.835 / 0.342 | +0.80 / +0.97 |

*注：`d3` 和 `d13_reuse` 门控前（ungated）`center4 CKA` 仍高达 `0.81–0.96`，导出门控（`bg_floor=0.05`）是双流 CKA 降到 `0.12–0.34` 的主要来源。*

### 3.3 RoboLab 线性探针（`train → val`，信息保留）

| 模型 | `full(g)` task / obj / tgt | `progR²` / `jdR²` / `grip` | `z_ctx(g)` task / tgt / `mustard L/R` | `z_op(g)` task / tgt / `progR²` | `step_Δ/norm` |
|---|---|---|---|---|---:|
| `raw_125hz` | 98.3% / 100.0% / 98.1% | +0.965 / +0.909 / 99.5% | — | — | 0.380 |
| `lam_base` | 98.6% / 100.0% / 98.6% | +0.956 / +0.895 / 98.9% | 98.9% / 98.9% / 98.9% | 98.3% / 98.1% / +0.937 | 0.375 |
| `d3_cell_reuse` | 98.1% / 100.0% / 98.1% | +0.961 / +0.906 / 98.6% | 97.2% / 97.8% / 98.9% | 97.2% / 97.2% / +0.929 | 0.503 |
| `d13_lam` | 96.4% / 100.0% / 97.2% | +0.942 / +0.861 / 98.1% | 95.0% / 95.3% / 88.3% | 96.7% / 95.8% / +0.914 | 0.754 |
| `d13_reuse` | 96.7% / 100.0% / 97.5% | +0.958 / +0.891 / 98.6% | **93.3% / 93.6% / 88.3%** | 96.7% / 96.7% / **+0.938** | 0.973 |

---

## 四、Phase 2：Active-Cell 与 Anchor E0 根因诊断

产物：[phase2_active_cell_diag.json](outputs/phase2_active_cell/phase2_active_cell_diag.json) | [fig_phase2_e0_cam_heatmaps.png](outputs/figures/fig_phase2_e0_cam_heatmaps.png) | [fig_phase2_phase_energy_breakdown.png](outputs/figures/fig_phase2_phase_energy_breakdown.png)

| 域 | DINO 运动 `cam0%` | `D3-E0` `cam0%` / `c1/c0` / `P@8` | `D13-E0` `cam0%` / `c1/c0` / `P@8` | `D13-E0 pc4` `P@8` | `LAM_Base` `cam0%` / `P@8` | `D13-LAM` `cam0%` / `c1/c0` / `P@8` |
|---|---:|---|---|---|---|---|
| `libero_chain` | 2.7% | 24.8% / 1.10 / **0.450** | **79.7% / 0.87 / 0.066** | 0.127 | 59.2% / 0.139 | 68.6% / 0.72 / 0.089 |
| `libero_combination` | 4.8% | 31.1% / 1.07 / **0.436** | **78.1% / 0.88 / 0.086** | 0.149 | 64.0% / 0.183 | 71.5% / 0.70 / 0.066 |
| `droid` | 2.2% | 8.8% / 1.11 / 0.561 | 5.8% / **1.40** / 0.566 | 0.332 | 13.0% / 0.521 | 1.5% / **1.70** / 0.581 |
| `robolab_sim` | 2.5% | 13.3% / 1.09 / 0.579 | 11.3% / **1.39** / 0.548 | 0.334 | 19.1% / 0.507 | 1.8% / **1.73** / 0.578 |
| `robolab_real` | 3.1% | 10.1% / 1.11 / 0.578 | 10.3% / **1.40** / 0.543 | 0.342 | 12.0% / 0.551 | 1.8% / **1.70** / 0.585 |

- **排除统计 Bug**：改用 `within_fut` 与 `fut_vs_fut0` 运动真值后结果完全一致（`D13-E0` LIBERO `P@8 = 0.088–0.121` vs `D3-E0 = 0.481–0.511`）。
- **空间热力图实证**：`D13-E0` 在 LIBERO 上将腕部前 3 行（12/16 格）压到 **`0%`**，转而将 Top-8 的 **`27–30%`** 投向 `cam0` 底部桌面边缘和顶部背景（`ctr8=0.12–0.13`）。
- **不只是 DROID 的问题**：连 LIBERO-only `LAM_Base`（16K）也已漂移到 `cam0=59.2%–64.0%`，而短程 `D3-E0`（4K）保持 `24.8%–31.1%`；`D13-LAM`（79.3K）进一步放大反转（`c1/c0` LIBERO `0.72` / DROID `1.70`, `ctr8=0.05`）。**说明学到的特征能量在长程 LAM 训练中会自发向静态背景/边界偏移，而多源域差加剧了跨相机反转。**

---

## 五、Phase 3：E0 交叉替换反事实实验（LIBERO Combination，方案 A）

产物：[d13_1_summary.json](outputs/d13_1_summary.json) | [table_phase3_libero_arms.csv](outputs/tables/table_phase3_libero_arms.csv) | [table_phase3_libero_contrasts.csv](outputs/tables/table_phase3_libero_contrasts.csv) | [fig_phase3_swap_2x2.png](outputs/figures/fig_phase3_swap_2x2.png)

门控前数值一致性校验（[swap_export_parity.json](outputs/phase3_swap/chunk_caches/swap_export_parity.json)）：Arm C/D/E 均通过 **`raw_diff = 0.0, zctx_diff = 0.0`**。

| Arm | Behavior Encoder | Export E0 | Def (`500`) | Shf (`500`) | **Pooled (`1,000`)** | `wb / wp / ng` | CF (`200`) / ND (`200`) | 0E-KV `zOp / zCtx / redKV` | 0F `C23_sym` / `C8` | D6.3 `z_op` `sw_w` |
|---|---|---|---:|---:|---:|---:|---:|---|---|---:|
| **A** | `D3` | `D3-E0`（基线） | 48.20% | 41.00% | **44.60%** | `14 / 485 / 55` | 1.0% / 0.0% | `+0.00323 / +0.02742 / 0.964` | 0.594 / 0.0883 | 0.7292 |
| **B** | `D13-Reuse` | `D13-E0`（基线） | 41.20% | 38.60% | **39.90%** | `12 / 548 / 41` | 0.5% / 0.0% | `+0.00210 / +0.02744 / 0.924` | 0.638 / 0.0878 | 1.0628 |
| **C** | `D13-Reuse` | `D3-E0` | 39.80% | 39.00% | **39.40%** | `6 / 507 / 93` | 0.5% / 0.0% | **`+0.00035`** `/ +0.01751 / 1.495` | 0.592 / **0.0776** | 0.7071 |
| **D** | `D3` | `D13-E0` | 39.40% | 38.40% | **38.90%** | `35 / 496 / 80` | 2.0% / 0.0% | `+0.00154 / +0.03246 / 0.973` | **0.527** / 0.0815 | 0.8463 |

配对检验（`N=1,000`，bootstrap 4000 / permutation 4000）：
- `B − A`：**`-4.70 pp`** (`[-8.0, -1.4]`, McNemar `p=0.006904`)
- `D − A`：**`-5.70 pp`** (`[-8.9, -2.3]`, McNemar **`p=0.000841`**)
- `C − B`：**`-0.50 pp`** (`[-3.8, +2.8]`, McNemar `p=0.8147`)
- `C − A`：**`-5.20 pp`** (`[-8.7, -1.7]`, McNemar `p=0.004533`)
- **2×2 交互项 `(C − B) − (A − D)`**：**`-6.20 pp`** (`[-10.8, -1.6]`, perm **`p=0.006998`**)

**机制解读**：
- 在 `D3` 上替换导出掩码为 `D13-E0`（Arm D），直接打掉 `-5.70 pp`，`wb` 从 `14 → 35`、`ng` 从 `55 → 80`、0F `C23_sym top1` 从 `0.594 → 0.527`，证明 `D13-E0` 掩码本身严重损毁操作定位。
- 在 `D13-Reuse` 上仅于导出期换回 `D3-E0`（Arm C），`z_op` 敏感度骤降 **6 倍**（`+0.00210 → +0.00035`）、`redKV` 反升至 `1.495`、示范依赖 `C8` 从 `0.0878 → 0.0776`、`ng` 从 `41 → 93`、`D6.3 switch_w` 从 `1.0628 → 0.7071`，说明 **`D13-Reuse` 已经在 59K 预训练中共适应了 `D13-E0` 掩码**。

---

## 六、Phase 4：跨数据集 Reuse 可行性诊断

产物：[phase4_cross_reuse.json](outputs/phase4_cross_reuse/phase4_cross_reuse.json) | [fig_phase4_cross_dataset_reuse.png](outputs/figures/fig_phase4_cross_dataset_reuse.png)

统一候选池 `M=256` episodes（`2,048` 活跃格），严格 `ep_query != ep_donor`，使用 Query 域自身 Anchor 与归一化：

| 模型 | 方向 | Router Soft `R²` | Null `R²` | Random `R²` | `Oracle-256 R²` | `GainNull` | `GainRand` | `Pos%` | `same_cam` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `D3` | `L ← L` | +0.478 | +0.249 | -0.004 | +0.458 | +0.2890 | +0.6081 | 87.5% | 97.5% |
| `D3` | `L ← D` | +0.240 | +0.249 | +0.131 | +0.311 | -0.0087 | +0.1416 | 49.1% | 80.7% |
| `D3` | `D ← D` | -0.144 | -0.262 | -0.169 | -0.025 | +0.0720 | +0.0152 | 84.1% | 93.6% |
| `D3` | `D ← L` | -0.503 | -0.262 | -0.518 | -0.001 | -0.1349 | +0.0098 | 35.5% | 79.5% |
| `D13-Reuse` | `L ← L` | +0.464 | +0.265 | +0.089 | +0.448 | +0.2437 | +0.4602 | 88.8% | **98.5%** |
| `D13-Reuse` | `L ← D` | +0.174 | +0.265 | +0.119 | **+0.339** | -0.1118 | +0.0691 | 25.9% | **25.3%** |
| `D13-Reuse` | `D ← D` | +0.169 | +0.076 | -0.008 | +0.326 | +0.0898 | +0.1709 | 72.3% | **95.0%** |
| `D13-Reuse` | `D ← L` | +0.074 | +0.076 | +0.004 | **+0.237** | -0.0013 | +0.0692 | 49.7% | **25.3%** |

- `Oracle-256` 虽带多候选搜索偏差，但在 `D13-Reuse` 双向均显著高于 `Null`（`L←D +0.074`, `D←L +0.161`），说明表征空间中**存在**跨域可复用运动供体。
- 但 Router Soft 跨域留存率相对 `Null` 为负（`-45.9%` / `-1.4%`），核心障碍是 `D13-E0` 把 LIBERO 置于 `cam0`、DROID 置于 `cam1`，导致跨域 `same_cam` 匹配率坍缩到 **`25.3%`**（相比 `D3` 的 `80%`）。

---

## 七、六个核心问题的直接回答

1. **D13 是否存在服务器迁移导致的执行偏差？** — **否**（8/8 校验通过，权重/EMA/RMS/cache/split 均精确一致）。
2. **多源负迁移是否主要来自 E0 与 Active-Cell 门控？** — **是重要且可证实的一环，但不止导出期**：`D13-E0` 本身在 LIBERO 上发生 `cam0/cam1` 反转并导致 `D3` 掉 `-5.70 pp` (`p=0.00084`)；但 `D13-Reuse` 已在 59K 预训练中共适应了该错误掩码（导出期换回 `D3-E0` 反而 `-0.50 pp` 且 `z_op` 失效）。
3. **D13-Reuse 是否真正发生表征坍缩，具体损失了什么信息？** — **不是全局坍缩，而是 Stage 1 起的谱集中与 `z_ctx` 静态辨别退化**（`EV_eR 34.6→5.2`, `SV_eR=152.9`, `obj=100%`, `z_ctx task 97.2%→93.3%`, `mustard L/R 98.9%→88.3%`）。
4. **修复导出门控后，多源 Encoder 能否超过 D3？** — **不能**（Arm C `39.40%` vs Arm A `44.60%`, `-5.20 pp`, `p=0.0045`）。要回答多源 Reuse 能否超越 D3，必须在**预训练期**修复活跃格路由。
5. **LIBERO 与 DROID 之间是否存在可利用的跨域行为复用关系？** — **存在离线潜在收益，但当前不可用**：`Oracle-256` 双向均优于 `Null`，而现行 Router 因 `same_cam=25.3%` 导致 `GainNull <= 0`。
6. **下一步应优先调整什么？** — 优先级：**预训练期前景路由修复 > 训练预算/早冻结 E0 > 跨域 Reuse > Encoder 容量与防谱集中**。

---

## 八、D13.2 下一步建议（按 ROI 与因果清晰度排序）

1. **P0（最先做，最低成本、最干净因果）**：**修复预训练期 Active-Cell 路由，替换失稳的 `D13-E0`**
   - **主对照 A（最推荐）**：直接使用 **DINOv2 原始帧差运动显著性 Top-8**（或在分相机归一化后取 Top-8）替代 `Stage-1 E0` 决定预训练与导出活跃格。实测 5 个域运动真值 93–98% 均在 `cam1`，零学习漂移、零域间能量反转。
   - **主对照 B**：**分相机独立 Top-k / 分相机归一化 `s_raw`**（如 `cam0 Top-4 + cam1 Top-4` 或两视角分别 z-score/RMS 归一化），确保腕部与第三视角在预训练期始终对齐。
   - 同步在固定预算（先用 `32K` 或 `16K+32K` 快筛）下检查：`cam0%`、`P@8`、跨域 `same_cam` 是否从 `25.3%` 恢复到 `>80%`，以及 `D13-Reuse` 闭环是否追平或超过 `D3`。
2. **P1**：**控制 Stage-1 冻结时机与 `z_ctx` 静态保留**
   - 本轮证实 `e1=0.683, k90=8` 在 `stage1_16k` 就已出现，而 `D3-E0`（`4K`）未反转。建议在 P0 通过后单独对照 **早冻结（如 `4K–8K`）vs `19.8K`**，并监控 `z_ctx` 静态探针（`mustard L/R`, `FruitsOnion vs Plate`）。
3. **P2**：**前两步若仍有残余负迁移，再做 Encoder 容量扩展（如 42.57M → ~80–100M）与跨域 Reuse 路由对齐**；不要在路由仍错位时盲目堆 VICReg 或扩大无标签数据集。

---

## 九、可复现命令

```bash
PY=/data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python
export PYTHONPATH=/data2/huangxiangyun/project/icl:/data2/huangxiangyun/project/icl/exp
# Phase 0 / 1 / 2 / 4
$PY -u -m exp_d.d13_1.phase0_audit
$PY -u -m exp_d.d13_1.phase1_repr_diag
$PY -u -m exp_d.d13_1.phase2_active_cell_diag
$PY -u -m exp_d.d13_1.phase4_cross_reuse
# Phase 3 (Export -> Train/Eval Arms C & D Combination -> Diagnostics -> Analysis)
$PY -u -m exp_d.d13_1.phase3_export_swap --arms arm_c_d13_d3e0 arm_d_d3_d13e0
$PY -u -m exp_d.d13_1.phase3_train_and_eval --cmd train_libero --arm arm_c_d13_d3e0 --benchmark combination --seed 42
$PY -u -m exp_d.d13_1.phase3_train_and_eval --cmd eval_libero  --arm arm_c_d13_d3e0 --benchmark combination --seed 42 --egl-id 2 --workers 8 --shard-size 10 --max-batch 32
$PY -u -m exp_d.d13_1.phase3_diagnostics --arms arm_a_d3_d3e0 arm_b_d13_d13e0 arm_c_d13_d3e0 arm_d_d3_d13e0 --stages d63 phase0e phase0f --seed 42
$PY -u -m exp_d.d13_1.analyze_d13_1
```
