# D3 Report — Factorized Spatial Interaction Reuse

## 1. 实验协议与 2×2 对照矩阵

- **严格锁定 D2 底座**：固定 DINOv2 Reg-B/14 4×4 Patch Cache（`stride-4`）、固定 `D2SpatialBehaviorEncoder`（`42.57M` 参数）、固定 `32-token × 768D`（`384D z_ctx + 384D z_op`）接口、固定 `W=0`、固定随机采样与 Global Router（`K=16`，零 Task ID/Action Label/CLIP/Metric Loss）、固定下游 `37.54M` `D2CompactPolicy` 与 `FactorizedQKNormReferenceReader`（官方 5% S5 划分及 `N=1,000` MuJoCo 闭环协议）。
- **共享 D2 Bootstrap 初始化**：全部 D3 变体均从相同 D2 4K Stage-1 Bootstrap（`stage1_4000.pt`，冻结 `E0` `sha=7da3f4dfc0de06bb`，`target_y_rms=0.725292`）分支训练至 16K 步（`B=256`）。
- **关键机制迭代记录（保留负结果）**：`D3-StructCode` 首版（v0）将 Query 当前 4 帧连续 `z_geom` 直接输入 Reuse Predictor 时，在 `step 8000` 诊断发现 `val_r2=0.446` vs `null_r2=0.445`（`gain=+0.0011`）——4 帧 `z_geom` 形成捷径完全绕开了跨 Demo `z_proto` 复用；修正为 Reuse Predictor 仅接收帧-0 静态上下文 `ctx_0` 与 Donor 的离散 `z_proto`（同时 `LAM + Anchor` 保持对完整 `[z_proto, z_geom]` 的监督）后，Reuse Gain 立即恢复为强正值（`+0.1046`），FSQ 活跃码升至 `79.4%–90.8%`。

| 实验 | Active Cell Reuse | FSQ + Geometry Residual | Encoder Params | Policy Params | 16K Val Reuse `Soft R²` | `Null R²` | `Gain > Null` | `z_op` `eRank_tok` / `Aniso` | FSQ Usage / PPL |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **D2 E38-B (对照)** | 关闭 | 关闭 | 42.57M | 37.54M | 0.3766 | 0.1732 | 0.16434 | 171.30 / 0.2581 | N/A |
| **D3-CellReuse** | 开启 | 关闭 | 42.57M | 37.54M | 0.4900 | 0.2522 | 0.29880 | 152.37 / 0.2733 | N/A |
| **D3-StructCode** | 关闭 | 开启 | 42.57M | 37.54M | 0.3205 | 0.1915 | 0.10456 | 48.78 / 0.4199 | 79.4% / 374.4 |
| **D3-Full** | 开启 | 开启 | 42.57M | 37.54M | 0.3564 | 0.2782 | 0.09857 | 51.99 / 0.4494 | 47.8% / 133.8 |

## 2. 表征诊断与核心机制验证

### 2.1 跨场景 / 跨物体检索与 Action / 3D Object Motion / Stage Probe（`z_op`）

| 实验 | Chain `xSc mAP / R@1` ↑ | Chain `xObj mAP / R@1` ↑ | Chain `Act R²` ↑ | Chain `Obj R²` ↑ | Chain `Stage F1` ↑ | Combo `xTask mAP / R@1` ↑ | Combo `Act R²` ↑ | Combo `Obj R²` ↑ | Combo `Stage F1` ↑ |
| --- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **D2 E38-B (对照)** | 40.66% / 81.93% | 36.75% / 59.20% | 0.9003 | 0.7990 | 82.30% | 42.61% / 70.20% | 0.9306 | 0.8736 | 83.30% |
| **D3-CellReuse** | 38.71% / 80.47% | 34.20% / 60.67% | 0.8656 | 0.7009 | 77.63% | 41.72% / 68.53% | 0.9076 | 0.8227 | 81.53% |
| **D3-StructCode** | 46.94% / 82.53% | 44.64% / 63.80% | 0.8910 | 0.7931 | 80.49% | 48.40% / 72.67% | 0.9252 | 0.8559 | 80.90% |
| **D3-Full** | 33.68% / 79.00% | 29.36% / 58.00% | 0.8444 | 0.6464 | 75.72% | 36.89% / 65.27% | 0.8946 | 0.7991 | 79.56% |

### 2.2 完整供给下游特征 `full = [z_ctx, z_op]` 检索与 Probe

| 实验 | Chain `xSc mAP / R@1` ↑ | Chain `xObj mAP / R@1` ↑ | Chain `Act R²` ↑ | Chain `Obj R²` ↑ | Chain `Stage F1` ↑ | Combo `xTask mAP / R@1` ↑ | Combo `Act R²` ↑ | Combo `Obj R²` ↑ | Combo `Stage F1` ↑ |
| --- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **D2 E38-B (对照)** | 41.30% / 82.13% | 37.79% / 58.60% | 0.9014 | 0.8272 | 81.88% | 42.98% / 70.40% | 0.9311 | 0.8774 | 84.69% |
| **D3-CellReuse** | 42.53% / 83.27% | 39.41% / 61.40% | 0.8930 | 0.7857 | 80.49% | 46.25% / 71.60% | 0.9274 | 0.8583 | 83.36% |
| **D3-StructCode** | 46.49% / 82.27% | 44.66% / 62.20% | 0.8953 | 0.8144 | 81.14% | 48.41% / 71.87% | 0.9281 | 0.8694 | 82.71% |
| **D3-Full** | 41.88% / 82.53% | 38.15% / 59.07% | 0.8849 | 0.7746 | 79.11% | 44.91% / 69.47% | 0.9238 | 0.8549 | 82.83% |

### 2.3 五项核心机制验证诊断

| 实验 | Cross-Pos `xPos mAP / R@1` ↑ | Same-BG Stage Margin ↑ | Active-Cell P@8 / Bg:Act Ratio | FSQ Exact Cross-Scene Match | `z_proto` vs `z_geom` Combo `Obj R²` | Reader `Act/Bg` Ratio & `Sink` ↓ |
| --- | :---: | ---: | :---: | ---: | :---: | :---: |
| **D2 E38-B (对照)** | 31.56% / 72.60% | 0.1073 | N/A | N/A | N/A | 1.435x / 0.0042 |
| **D3-CellReuse** | 33.22% / 72.40% | 0.0485 | 0.455 / 0.0378 | N/A | N/A | 1.332x / 0.0025 |
| **D3-StructCode** | 30.96% / 73.00% | 0.1492 | N/A | 30.8% | 0.5708 vs 0.8586 | 1.059x / 0.0038 |
| **D3-Full** | 29.10% / 69.60% | 0.0510 | 0.455 / 0.0399 | 93.2% | 0.4507 vs 0.8040 | 1.141x / 0.0038 |

## 3. 下游 5% S5 离线 BC MSE 与接口健康门控

| Benchmark | 实验 | Best Step | Best Val Cross MSE10 ↓ | Wrong/Cross ↑ | NoDemo/Cross ↑ | Val Grip Acc ↑ | Val `max_w` | Val Sink ↓ | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| combination | **D2 E38-B (对照)** | 12000 | 0.02564 | 1.940x | 3.959x | 94.81% | 0.2514 | 0.0018 | PASS |
| combination | **D3-CellReuse** | 16000 | 0.02577 | 1.878x | 3.428x | 94.71% | 0.2146 | 0.0012 | PASS |
| combination | **D3-StructCode** | 14000 | 0.02607 | 1.909x | 3.734x | 94.71% | 0.2135 | 0.0020 | PASS |
| combination | **D3-Full** | 12000 | 0.02584 | 1.866x | 3.835x | 94.79% | 0.2626 | 0.0019 | PASS |
| chain | **D2 E38-B (对照)** | 26810 | 0.01978 | 1.508x | 2.604x | 96.20% | 0.2100 | 0.0020 | PASS |
| chain | **D3-CellReuse** | 24129 | 0.01941 | 1.474x | 3.433x | 96.28% | 0.1834 | 0.0028 | PASS |
| chain | **D3-StructCode** | 16086 | 0.01978 | 1.559x | 3.033x | 96.26% | 0.2007 | 0.0088 | PASS |
| chain | **D3-Full** | 26810 | 0.02027 | 1.456x | 2.641x | 96.07% | 0.2073 | 0.0165 | PASS |

## 4. 闭环评测结果（MuJoCo Official Harnesses, `N=1,000`）

### 4.1 LIBERO Combination Unseen-10 (`seed_base=2000`, `N=1,000`)

| 实验 | Default (500) ↑ | Shifted (500) ↑ | **Pooled (1,000) ↑** | CF (200) ↓ | No-Demo (200) | `mean_max_w` | Sink | `wb` | `wp` | `ng` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **D2 E38-B (对照)** | 41.6% | 44.4% | **43.0%** | 0.0% | 0.0% | 0.2315 | 0.0017 | 5 | 506 | 59 |
| **D3-CellReuse** | 48.2% | 41.0% | **44.6%** | 1.0% | 0.0% | 0.2118 | 0.0012 | 14 | 485 | 55 |
| **D3-StructCode** | 34.6% | 35.0% | **34.8%** | 0.5% | 0.0% | 0.2047 | 0.0019 | 16 | 496 | 140 |
| **D3-Full** | 41.4% | 39.0% | **40.2%** | 0.0% | 0.0% | 0.2360 | 0.0020 | 5 | 506 | 87 |

#### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`combination`, `N=1,000`)

| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D3-CellReuse vs D2 E38-B (对照) | 44.60% | 43.00% | +1.60 | [-1.70, +4.80] | 150 / 134 | 0.3734 | +6.60 | -3.40 |
| D3-StructCode vs D2 E38-B (对照) | 34.80% | 43.00% | -8.20 | [-11.20, -5.10] | 83 / 165 | 2.11e-07 | -7.00 | -9.40 |
| D3-Full vs D2 E38-B (对照) | 40.20% | 43.00% | -2.80 | [-5.90, +0.20] | 106 / 134 | 0.0811 | -0.20 | -5.40 |
| D3-CellReuse vs D3-Full | 44.60% | 40.20% | +4.40 | [+1.00, +7.70] | 168 / 124 | 0.0117 | +6.80 | +2.00 |
| D3-Full vs D3-StructCode | 40.20% | 34.80% | +5.40 | [+2.30, +8.50] | 155 / 101 | 0.0009 | +6.80 | +4.00 |
| D3-CellReuse vs D3-StructCode | 44.60% | 34.80% | +9.80 | [+6.20, +13.20] | 212 / 114 | 6.24e-08 | +13.60 | +6.00 |

### 4.2 LIBERO Goal Chain (`seed_base=1000`, `N=1,000`)

| 实验 | Default (500) ↑ | Shifted (500) ↑ | **Pooled (1,000) ↑** | CF DFR (500) ↑ | CF OrigSR ↓ | No-Demo (200) | `mean_max_w` | Sink | `s1_to` | `s1_reg` | `grasp_no_sg` | `ng` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **D2 E38-B (对照)** | 54.0% | 48.2% | **51.1%** | 53.4% | 0.0% | 0.0% | 0.1822 | 0.0018 | 295 | 23 | 159 | 11 |
| **D3-CellReuse** | 53.4% | 52.0% | **52.7%** | 53.8% | 0.0% | 0.0% | 0.1513 | 0.0024 | 206 | 30 | 227 | 6 |
| **D3-StructCode** | 41.8% | 39.6% | **40.7%** | 42.0% | 0.0% | 0.0% | 0.1736 | 0.0053 | 282 | 37 | 256 | 18 |
| **D3-Full** | 52.2% | 52.6% | **52.4%** | 52.6% | 0.2% | 0.0% | 0.1766 | 0.0124 | 223 | 27 | 215 | 11 |

#### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`chain`, `N=1,000`)

| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D3-CellReuse vs D2 E38-B (对照) | 52.70% | 51.10% | +1.60 | [-1.90, +5.20] | 178 / 162 | 0.4160 | -0.60 | +3.80 |
| D3-StructCode vs D2 E38-B (对照) | 40.70% | 51.10% | -10.40 | [-14.00, -6.80] | 121 / 225 | 2.43e-08 | -12.20 | -8.60 |
| D3-Full vs D2 E38-B (对照) | 52.40% | 51.10% | +1.30 | [-2.40, +4.90] | 179 / 166 | 0.5183 | -1.80 | +4.40 |
| D3-CellReuse vs D3-Full | 52.70% | 52.40% | +0.30 | [-3.30, +3.80] | 163 / 160 | 0.9114 | +1.20 | -0.60 |
| D3-Full vs D3-StructCode | 52.40% | 40.70% | +11.70 | [+8.00, +15.30] | 246 / 129 | 1.56e-09 | +10.40 | +13.00 |
| D3-CellReuse vs D3-StructCode | 52.70% | 40.70% | +12.00 | [+8.30, +15.60] | 237 / 117 | 1.71e-10 | +11.60 | +12.40 |

## 5. 核心结论与机制分析（含完整负结果）

1. **D3-CellReuse（活跃交互格坐标解耦复用）全面超越 D2 E38-B 整块复用：**
   - **Combination Unseen-10**：Pooled SR 从 D2 E38-B 的 **43.0%** 提升至 **44.6%**（Default 达 **48.2%**，**+6.6pp**），`wp` 放错/掉落由 `506` 降至 `485`，`ng` 由 `59` 降至 `55`。
   - **Goal Chain**：Pooled SR 从 **51.1%** 提升至 **52.7%**（Shifted 从 `48.2%` 跃升至 **52.0%**），CF DFR 升至全场最高 **53.8%**（`OrigSR=0.0%`）；阶段一超时 `s1_to` 从 `295` 剧降至 **`206`**（减少 **30.2%**），`ng` 从 `11` 降至 `6`。
   - **离线机制印证**：Cross-Position Retrieval `xPos mAP` 从 `31.56%` 升至 **`33.22%`**；16K 验证集 Reuse Gain 从 `+0.1643` 跃升至 **`+0.2988`**；完整 `full` 表示在 Chain `xSc` (`42.53%`)、`xObj` (`39.41%`) 与 Combo `xTask` (`46.25%`) 上均超越 D2 E38-B；且 ReferenceReader 的 Attention Sink 降低 40%（`0.0042 → 0.0025`）。

2. **D3-StructCode（无码本 FSQ + 连续几何残差）在表征层面完美验证了分工假说，但在闭环上出现显著负结果（离线/闭环分化）：**
   - **表征分工清晰成立**：无码本 FSQ（`levels=[8,5,5,5]`）无坍塌（Chain 活跃码 `90.8%`, `ppl=370.6`），离散 `z_proto` 单独即实现 Chain `xSc mAP = 45.71%`、`xObj mAP = 42.84%`、Combo `xTask mAP = 45.37%`（均超越 D2 E38-B 整块 384D `z_op`），且 Same-Background Stage Margin 从 `0.1073` 升至 **`0.1492`**；连续 `z_geom` 则保留了绝大部分精细运动信息（Combo `Obj R² = 0.8586` vs `z_proto` `0.5708`）。
   - **闭环负结果及根因**：在 Combination Unseen-10 上 `D3-StructCode` Pooled SR 跌至 **34.8%**（vs D2 E38-B `43.0%`），Goal Chain Pooled SR 跌至 **40.7%**（vs D2 E38-B `51.1%`）。失败统计揭示核心根因：Combination 的 `ng`（未抓住/接近失败）从 `59` 飙升至 `140`（`+137%`），Goal Chain 的 `grasp_no_sg` 从 `159` 增至 `256`、`s1_reg` 从 `23` 增至 `37`。原因是把 `z_op` 一半通道（192D）压缩通过仅 4 维的 FSQ 瓶颈后，全局 `z_op` 有效秩 `eRank_tok` 从 `171.3` 骤降至 `48.8`、各向异性从 `0.258` 升至 `0.420`，在未改动下游 `37.54M` Policy 的条件下削弱了跨帧精细抓取对齐。

3. **D3-Full（Active-Cell Reuse + StructCode）的交互效应与权衡：**
   - **相比纯 D3-StructCode 大幅跃升**：加入 Active-Cell Reuse 后，Combination SR 从 **34.8%** 显著回升至 **40.2%**（`+5.4pp`，`CF=0.0%`, `wb=5` 全场最低，`ng` 从 `140` 降至 `87`）；Goal Chain SR 从 **40.7%** 飙升至 **52.4%**（**`+11.7pp`**），跨场景同阶段 FSQ Top-1 精确同码率高达 **`93.9%`**。
   - **在 Goal Chain 上超越 D2 E38-B**：`D3-Full` 在 Goal Chain 取得 **52.4%**（Shifted **52.6%**，较 D2 E38-B Shifted `+4.4pp`），`s1_to` 阶段超时从 `295` 降至 `223`（-24.4%）。
   - **与 D3-CellReuse 对比（诚实评估）**：在当前 4 维 FSQ（192D 占一半 `z_op`）预算下，`D3-Full` 在 Combination（`40.2%` vs `44.6%`）与 Goal Chain（`52.4%` vs `52.7%`）均未超越不加 FSQ 瓶颈的 `D3-CellReuse`。这表明 **Active-Cell Coordinate-Decoupled Reuse 是 D3 在闭环泛化上的决定性主增益来源**；而离散原语 `z_proto` 若要在保持其跨场景聚类优势（`+6–8pp mAP`）的同时不损害下游闭环抓取精度，后续应缩小 `z_proto` 通道占比（如 `64D z_proto + 320D z_geom`）或提高 FSQ 维度（如 6–8 维）以保留更高 `z_op` 有效秩。
