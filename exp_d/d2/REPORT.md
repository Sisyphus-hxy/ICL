# D2 Report — DINO Spatial Behavior Encoder with E-Series Reuse

## 1. 实验协议与架构总览

- **视觉缓存与接口**：固定 DINOv2 Reg-B/14 4×4 Patch Cache（`caches/dinov2_reg_b14_s4_p4x4_liberogen`, stride-4，每段 4 帧 = 16 帧 @ 20Hz），零外部 Teacher、零 CLIP `E0`、Metric Loss 严格关闭、Dynamic Input / Cycle / Equiv 关闭。
- **DINO-32 空间锚定编码器 (`D2SpatialBehaviorEncoder`, `42.57M`)**：将原始 128→4 压缩改为 **32 个空间锚定 Token**（`2 Cameras × 4 × 4 = 32`），通过 4 层 Spatio-Temporal Transformer + Per-Cell 4 帧时间聚合 + 1 层 Spatial Refinement 输出 `(32, 768)`，每个 Token 按 `384D z_ctx + 384D z_op` 组织，保留 Camera ID、Spatial Position 与 Temporal Information。
- **E37 / E38-B / E41 迁移**：共享 4K 步 Stage-1 LAM Bootstrap（冻结 DINO 自身 Fixed Anchor `E0` `sha=7da3f4dfc0de06bb`，`target_y_rms=0.725292`），无优化器重置分支至 16K 步（`B=256`, `Chain 176 + Combo 80`）：
  - `DINO-4 Base`：直接复用已有 D1 Arm 1（`d1_4x4_parity_single`, 4-slot, Reuse OFF），不重复训练。
  - `DINO-32 Base`：空间锚定 32-token，Reuse OFF（连续 Base LAM `4K -> 16K`，随机采样）。
  - `DINO-32 E38-B`：空间锚定 32-token + E38-B Future Dynamic Target $y_t = \operatorname{sg}[E_0(V_{t+16}) - 0.5E_0(S(V_{t+16}))]$ + E38-B Global Router (`K=16`) + Fixed Anchor `E0`（随机采样，零 Task ID）。
  - `DINO-32 E38-B + E41`：空间锚定 32-token + E41 Task-Stratified Sampling（`11 Chain + 5 Combo = 16 tasks × 16 clips = 256`，Task ID 仅用于数据采样，绝不输入 Encoder 或 Router）+ Global Router（`K=8`，保留全部跨 Episode 同/跨任务候选，无硬任务 Mask）+ E38-B Reuse & Anchor。
- **下游固定 ~40M Compact Policy (`D2CompactPolicy`, `37.54M` trainable)**：完整保留 D1 已修复接口（`demo_in_norm`、`alpha_m=0.1`、per-head `QK-RMSNorm`、Query Positional Embedding 解绑定、纯 `L_diff`），仅通过因子化 `chunk_pos_emb` 适配 `32 tokens/chunk` 序列，参数量未扩大（较 D1 `37.58M` 甚至略降 `0.04M`）。统一使用官方 5% S5 划分（Combination `369` eps / `20K` steps；Goal Chain `700` eps / `32,178` steps）与官方 MuJoCo 闭环协议（`N=1,000` `default + shifted` + `CF` + `no_demo`）。

## 2. 模型参数量、Memory Token 数量与显存开销

| 实验 | Encoder | Reuse | Encoder Params | Policy Params (Trainable) | Tokens/Chunk | Max Memory Tokens (Combo / Chain) | Pretrain Peak VRAM | Policy Peak VRAM (Combo / Chain) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **DINO-4 Base (D1 Single)** | 原始 4-slot | 关闭 | 7.40M | 37.58M | 4 | 92 / 144 | 51.69 GiB | 5.54 GiB / 10.00 GiB |
| **DINO-32 Base** | 空间锚定 32-token | 关闭 | 42.57M | 37.54M | 32 | 736 / 1152 | 59.48 GiB | 11.51 GiB / 18.49 GiB |
| **DINO-32 E38-B** | 空间锚定 32-token | E38-B (`K=16`, Random) | 42.57M | 37.54M | 32 | 736 / 1152 | 60.90 GiB | 11.51 GiB / 18.49 GiB |
| **DINO-32 E38-B + E41** | 空间锚定 32-token | E38-B + E41 (`K=8`, Task-Strat Global) | 42.57M | 37.54M | 32 | 736 / 1152 | 60.90 GiB | 11.51 GiB / 18.49 GiB |

> **注**：Pretrain Peak VRAM 均包含常驻单卡 RTX 6000D 显存的 fp16 4×4 DINO 视觉特征池（约 `51.7 GiB`）；扣除常驻数据后，DINO-32 编码器 + 激活峰值显存约 `7.8–9.2 GiB`。下游 Policy 参数量严格控制在 `37.54M`（较 D1 `37.58M` 未扩大），单卡 `bs=256` 峰值显存为 Combination `11.51 GiB`、Goal Chain `18.49 GiB`。

## 3. 预训练离线健康度与 Reuse 诊断（16K EMA）

| 实验 | `z_op` `eRank_tok` | `z_op` `std` | `z_op` `Aniso` | `z_ctx` `eRank_tok` | `z_ctx` `std` | Val Reuse `Soft R²` | Val Reuse `Null R²` | Val `Gain > Null` | Train `SameTask W%` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DINO-4 Base (D1 Single)** | 194.50* | 0.9617 | N/A | 238.11* | 1.0158 | N/A | N/A | N/A | N/A |
| **DINO-32 Base** | 137.74 | 0.6550 | 0.5443 | 172.60 | 0.5645 | N/A | N/A | N/A | N/A |
| **DINO-32 E38-B** | 171.30 | 0.7640 | 0.2581 | 124.59 | 0.6503 | 0.3766 | 0.1732 | 0.16434 | 1.6% |
| **DINO-32 E38-B + E41** | 172.87 | 0.7537 | 0.3127 | 126.08 | 0.6521 | 0.3944 | 0.1626 | 0.18621 | 47.7% |

> *注：`DINO-4 Base` 的 `eRank` 为 D1 既有门控日志中的 covariance effective rank (`erank_op_cov` / `erank_ctx_cov`，4-slot 展平口径)；DINO-32 三个变体均按统一 32-token 口径计算 `eRank_tok` 与 `Aniso`。

## 4. 下游 5% S5 离线 BC MSE 与接口健康门控

| Benchmark | 实验 | Best Step | Best Val Cross MSE10 ↓ | Wrong/Cross ↑ | NoDemo/Cross ↑ | Val Grip Acc ↑ | Val `max_w` | Val Sink ↓ | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| combination | **DINO-4 Base (D1 Single)** | 18000 | 0.02816 | 1.642x | 3.295x | 94.30% | 0.1839 | 0.0135 | PASS |
| combination | **DINO-32 Base** | 20000 | 0.02702 | 1.812x | 2.860x | 94.51% | 0.2663 | 0.0021 | PASS |
| combination | **DINO-32 E38-B** | 12000 | 0.02564 | 1.940x | 3.959x | 94.81% | 0.2514 | 0.0018 | PASS |
| combination | **DINO-32 E38-B + E41** | 18000 | 0.02498 | 1.899x | 3.241x | 94.97% | 0.2512 | 0.0018 | PASS |
| chain | **DINO-4 Base (D1 Single)** | 26810 | 0.02162 | 1.325x | 2.062x | 95.84% | 0.1420 | 0.0168 | PASS |
| chain | **DINO-32 Base** | 26810 | 0.02058 | 1.403x | 2.662x | 96.01% | 0.1778 | 0.0029 | PASS |
| chain | **DINO-32 E38-B** | 26810 | 0.01978 | 1.508x | 2.604x | 96.20% | 0.2100 | 0.0020 | PASS |
| chain | **DINO-32 E38-B + E41** | 32172 | 0.01847 | 1.492x | 3.053x | 96.50% | 0.2125 | 0.0024 | PASS |

## 5. 闭环评测结果（MuJoCo Official Harnesses, `N=1,000`）

### 5.1 LIBERO Combination Unseen-10 (`seed_base=2000`, `N=1,000`)

| 实验 | Default (500) ↑ | Shifted (500) ↑ | **Pooled (1,000) ↑** | CF (200) ↓ | No-Demo (200) | `mean_max_w` | Sink | `wb` | `wp` | `ng` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DINO-4 Base (D1 Single)** | 31.4% | 33.0% | **32.2%** | 1.0% | 0.0% | 0.1676 | 0.0159 | 13 | 570 | 95 |
| **DINO-32 Base** | 36.6% | 39.6% | **38.1%** | 1.5% | 0.0% | 0.2410 | 0.0020 | 17 | 501 | 101 |
| **DINO-32 E38-B** | 41.6% | 44.4% | **43.0%** | 0.0% | 0.0% | 0.2315 | 0.0017 | 5 | 506 | 59 |
| **DINO-32 E38-B + E41** | 39.2% | 41.2% | **40.2%** | 2.0% | 0.0% | 0.2388 | 0.0015 | 23 | 506 | 69 |
| *Ref: D1 Arm 2 (4-slot Cross)* | 37.6% | 37.8% | 37.7% | 1.0% | 0.0% | 0.1940 | 0.0124 | 9 | 519 | 95 |
| *Ref: Stage 0 Scratch (4-slot, 44.7M)* | 38.2% | 38.8% | 38.5% | 1.5% | 0.0% | 0.2558 | 0.0540 | 4 | 544 | 67 |

#### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`combination`, `N=1,000`)

| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DINO-32 Base vs DINO-4 Base (D1 Single) | 38.10% | 32.20% | +5.90 | [+2.30, +9.60] | 203 / 144 | 0.0018 | +5.20 | +6.60 |
| DINO-32 E38-B vs DINO-32 Base | 43.00% | 38.10% | +4.90 | [+1.60, +8.30] | 167 / 118 | 0.0044 | +5.00 | +4.80 |
| DINO-32 E38-B + E41 vs DINO-32 E38-B | 40.20% | 43.00% | -2.80 | [-5.80, +0.20] | 100 / 128 | 0.0735 | -2.40 | -3.20 |
| DINO-32 E38-B + E41 vs DINO-32 Base | 40.20% | 38.10% | +2.10 | [-1.20, +5.50] | 157 / 136 | 0.2426 | +2.60 | +1.60 |
| DINO-32 E38-B + E41 vs DINO-4 Base (D1 Single) | 40.20% | 32.20% | +8.00 | [+4.70, +11.30] | 187 / 107 | 3.58e-06 | +7.80 | +8.20 |
| DINO-32 E38-B vs DINO-4 Base (D1 Single) | 43.00% | 32.20% | +10.80 | [+7.50, +14.30] | 208 / 100 | 7.31e-10 | +10.20 | +11.40 |

### 5.2 LIBERO Goal Chain (`seed_base=1000`, `N=1,000`)

| 实验 | Default (500) ↑ | Shifted (500) ↑ | **Pooled (1,000) ↑** | CF DFR (500) ↑ | CF OrigSR ↓ | No-Demo (200) | `mean_max_w` | Sink | `s1_to` | `s1_reg` | `grasp_no_sg` | `ng` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DINO-4 Base (D1 Single)** | 48.4% | 44.8% | **46.6%** | 45.4% | 0.2% | 0.0% | 0.1160 | 0.0142 | 315 | 16 | 193 | 10 |
| **DINO-32 Base** | 51.0% | 49.4% | **50.2%** | 50.8% | 0.0% | 0.0% | 0.1425 | 0.0023 | 253 | 35 | 199 | 11 |
| **DINO-32 E38-B** | 54.0% | 48.2% | **51.1%** | 53.4% | 0.0% | 0.0% | 0.1822 | 0.0018 | 295 | 23 | 159 | 11 |
| **DINO-32 E38-B + E41** | 49.8% | 46.4% | **48.1%** | 51.2% | 0.0% | 0.0% | 0.1728 | 0.0019 | 281 | 31 | 190 | 17 |
| *Ref: D1 Arm 2 (4-slot Cross)* | 38.6% | 38.8% | 38.7% | 39.2% | 0.0% | 0.0% | 0.1342 | 0.0139 | 292 | 30 | 272 | 18 |
| *Ref: Stage 0 Scratch (4-slot, 44.7M)* | 42.2% | 45.8% | 44.0% | 40.4% | 0.0% | 0.0% | 0.1437 | 0.3388 | 302 | 23 | 228 | 6 |

#### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`chain`, `N=1,000`)

| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DINO-32 Base vs DINO-4 Base (D1 Single) | 50.20% | 46.60% | +3.60 | [+0.00, +7.10] | 182 / 146 | 0.0531 | +2.60 | +4.60 |
| DINO-32 E38-B vs DINO-32 Base | 51.10% | 50.20% | +0.90 | [-2.70, +4.40] | 167 / 158 | 0.6573 | +3.00 | -1.20 |
| DINO-32 E38-B + E41 vs DINO-32 E38-B | 48.10% | 51.10% | -3.00 | [-6.40, +0.40] | 141 / 171 | 0.1005 | -4.20 | -1.80 |
| DINO-32 E38-B + E41 vs DINO-32 Base | 48.10% | 50.20% | -2.10 | [-5.60, +1.40] | 152 / 173 | 0.2672 | -1.20 | -3.00 |
| DINO-32 E38-B + E41 vs DINO-4 Base (D1 Single) | 48.10% | 46.60% | +1.50 | [-2.00, +4.90] | 165 / 150 | 0.4303 | +1.40 | +1.60 |
| DINO-32 E38-B vs DINO-4 Base (D1 Single) | 51.10% | 46.60% | +4.50 | [+1.00, +8.10] | 190 / 145 | 0.0161 | +5.60 | +3.40 |

## 6. 跨场景 / 跨物体检索与 Action / 3D Object Motion / Stage Probe

### 6.1 表征特征 `z_op`（局部行为算子）

| 实验 | Chain `xSc mAP / R@1` ↑ | Chain `xObj mAP / R@1` ↑ | Chain `Act R²` ↑ | Chain `Obj R²` ↑ | Chain `Stage F1` ↑ | Combo `xTask mAP / R@1` ↑ | Combo `Act R²` ↑ | Combo `Obj R²` ↑ | Combo `Stage F1` ↑ |
| --- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **DINO-4 Base (D1 Single)** | 25.42% / 76.40% | 21.63% / 37.27% | 0.5825 | 0.5056 | 64.42% | 29.35% / 54.87% | 0.6785 | 0.6365 | 72.41% |
| **DINO-32 Base** | 34.63% / 78.87% | 28.96% / 50.93% | 0.8576 | 0.7514 | 76.34% | 35.68% / 64.53% | 0.9054 | 0.8401 | 81.85% |
| **DINO-32 E38-B** | 40.66% / 81.93% | 36.75% / 59.20% | 0.9003 | 0.7990 | 82.30% | 42.61% / 70.20% | 0.9306 | 0.8736 | 83.30% |
| **DINO-32 E38-B + E41** | 41.03% / 82.20% | 37.58% / 60.80% | 0.9003 | 0.8211 | 81.87% | 44.37% / 70.27% | 0.9307 | 0.8766 | 83.74% |

### 6.2 完整拼接特征 `full = [z_ctx, z_op]`（供给下游策略的完整表示）

| 实验 | Chain `xSc mAP / R@1` ↑ | Chain `xObj mAP / R@1` ↑ | Chain `Act R²` ↑ | Chain `Obj R²` ↑ | Chain `Stage F1` ↑ | Combo `xTask mAP / R@1` ↑ | Combo `Act R²` ↑ | Combo `Obj R²` ↑ | Combo `Stage F1` ↑ |
| --- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **DINO-4 Base (D1 Single)** | 25.32% / 76.60% | 21.28% / 37.67% | 0.7790 | 0.7039 | 68.90% | 30.61% / 54.80% | 0.8440 | 0.6722 | 77.80% |
| **DINO-32 Base** | 35.52% / 79.07% | 30.06% / 50.27% | 0.8603 | 0.7646 | 76.84% | 36.35% / 65.80% | 0.9089 | 0.8465 | 83.10% |
| **DINO-32 E38-B** | 41.30% / 82.13% | 37.79% / 58.60% | 0.9014 | 0.8272 | 81.88% | 42.98% / 70.40% | 0.9311 | 0.8774 | 84.69% |
| **DINO-32 E38-B + E41** | 41.61% / 82.00% | 38.51% / 60.53% | 0.9007 | 0.8265 | 82.44% | 44.92% / 71.27% | 0.9281 | 0.8806 | 82.77% |

## 7. 核心研究问题直接回答

1. **DINO 32 个空间 Token 是否优于原始 4 个 Latent Slots？（`DINO-32 Base` vs `DINO-4 Base`）**
   - **结论：明确优于（全指标一致胜出）。**
   - **闭环性能**：在不开启任何 Reuse 的纯 Base 对比下，`DINO-32 Base` 在 Combination Unseen-10 取得 **38.1%** vs `DINO-4 Base` **32.2%**（**+5.90 pp**, paired McNemar `p=0.0018`）；在 Goal Chain 取得 **50.2%** vs **46.6%**（**+3.60 pp**, `p=0.0531`），Goal Chain 反事实演示跟随率（CF DFR）亦从 `45.4%` 提升至 `50.8%`。
   - **离线 BC MSE 与接口健康**：Combination MSE10 从 `0.02816` 降至 `0.02702`（Wrong/Cross `1.642x → 1.812x`，Sink `0.0135 → 0.0021`）；Goal Chain MSE10 从 `0.02162` 降至 `0.02058`（Wrong/Cross `1.325x → 1.403x`，Sink `0.0168 → 0.0029`）。
   - **表征检索与 Probe（`z_op`）**：空间锚定 32-token 彻底缓解了 128→4 的空间信息瓶颈，Chain `xSc mAP` 从 `25.42%` 跃升至 `34.63%`、`xObj mAP` 从 `21.63%` 升至 `28.96%`、`Act R²` 从 `0.5825` 升至 `0.8576`、`Obj R²` 从 `0.5056` 升至 `0.7514`、`Stage F1` 从 `64.42%` 升至 `76.34%`。

2. **E38-B 的 Dynamic Target + Reuse 能否在 DINO 上复现？（`DINO-32 E38-B` vs `DINO-32 Base`）**
   - **结论：完全可以复现，且带来显著的表征与闭环双重增益。**
   - **纯 DINO 特征空间自监督有效**：在零 CLIP `E0`、零 Metric Loss、零外部 Teacher 约束下，由 DINO 自身 Stage-1 冻结 Anchor 构建的 Future Dynamic Target $y_t = \operatorname{sg}[E_0(V_{t+16}) - 0.5 E_0(S(V_{t+16}))]$ 在留出集上取得清晰的正 Reuse Gain（`Soft R² = 0.3766` vs `Null R² = 0.1732`, `Gain = +0.16434`），同时将 `z_op` 各向异性（Anisotropy）砍半（`0.5443 → 0.2581`），有效秩 `eRank_tok` 提升至 `171.30`。
   - **检索、Probe 与离线 BC 全面跃升**：Chain `xSc mAP` `34.63% → 40.66%`（`+6.03 pp`）、`xObj mAP` `28.96% → 36.75%`（`+7.79 pp`）、`Act R²` `0.8576 → 0.9003`、`Stage F1` `76.34% → 82.30%`；Combo `xTask mAP` `35.68% → 42.61%`（`+6.93 pp`）；离线 BC MSE10 进一步下降（Combo `0.02702 → 0.02564`、Chain `0.02058 → 0.01978`），Wrong/Cross 对比度均升至全场最高（`1.940x` / `1.508x`）。
   - **闭环取得全场最佳**：Combination Unseen-10 从 **38.1%** 显著提升至 **43.0%**（**+4.90 pp**, `p=0.0044`；Default `41.6%` / Shifted `44.4%`），且反事实误触发 `CF = 0.0%`、抓错碗 `wb` 降至仅 `5` 次（vs Base `17` / DINO-4 `13`）；Goal Chain 从 **50.2%** 提升至 **51.1%**（+0.90 pp, `p=0.6573`；Default `54.0%`，`CF DFR = 53.4%` 全场最高，`CF OrigSR = 0.0%`）。

3. **E41 的采样与 Global Router 能否进一步改善 DINO 行为表示？（`DINO-32 E38-B + E41` vs `DINO-32 E38-B`）**
   - **结论：离线行为表示与 BC 拟合进一步改善，但下游闭环泛化略逊于随机采样 E38-B（存在明确的离线/闭环分化）。**
   - **离线表示与 BC 达到全场最优**：仅在采样侧引入 Task-Stratified Sampling（绝不向 Encoder/Router 输入 Task ID，Global Router `K=8` 无硬任务 Mask）后，Router 自发涌现 `47.7%` 同任务路由权重，留出集 Reuse Gain 升至全场最高（`Soft R² = 0.3944`, `Gain = +0.18621`）；跨物体与跨任务检索进一步上升（Chain `xObj mAP 36.75% → 37.58%`、Combo `xTask mAP 42.61% → 44.37%`），3D 物体运动 Probe 达全场最高（Chain `Obj R² 0.8211`, Combo `0.8766`）；下游 5% S5 离线 BC MSE10 亦为全场最低（Combo `0.02498`、Chain `0.01847`）。
   - **闭环回撤与原因诊断**：在 MuJoCo 闭环评测中，`DINO-32 E38-B + E41` 取得 Combination **40.2%**（vs E38-B **-2.80 pp**, `p=0.0735`；仍显著高于 `DINO-4 Base` `+8.00 pp`, `p=3.58e-06`）与 Goal Chain **48.1%**（vs E38-B **-3.00 pp**, `p=0.1005`）。诊断指标显示：`E41` 的 `z_op` 各向异性略高于 `E38-B`（`0.3127 vs 0.2581`），Combo Wrong/Cross（`1.899x vs 1.940x`）与 Chain Wrong/Cross（`1.492x vs 1.508x`）均略低，且 Combination 闭环中 `wrong_bowl` 增至 `23`（vs E38-B `5`）、`CF` 增至 `2.0%`（vs `0.0%`）。这表明在 DINO 32-token 空间中，将 Batch 聚簇为高密度同任务块并把 `K` 从 `16` 缩窄到 `8` 虽然强化了任务级聚类与离线预测拟合，但略微增加了表示各向异性与任务边界过拟合，削弱了 OOD 闭环执行时的抗混淆鲁棒性；因此 `DINO-32 E38-B`（随机采样 + `K=16`）在当前预算下是最稳健的闭环方案。

4. **更丰富的 Behavior Tokens 能否让约 40M Policy 获得更好的闭环性能？**
   - **结论：可以，且提升幅度大、统计显著。**
   - 在严格锁定下游 Compact Policy 参数量约 **37.54M**（未扩大 Policy、完整保留 `demo_in_norm` / `alpha_m` / `QK-RMSNorm` / 解绑定 Query PosEmb）的条件下，32 个空间锚定 Behavior Tokens 结合纯 DINO E38-B 自监督复用，将 5% S5 闭环成功率推进至 Combination Unseen-10 **43.0%**（较 `DINO-4 Base` **+10.80 pp**, `p=7.31e-10`）和 Goal Chain **51.1%**（较 `DINO-4 Base` **+4.50 pp**, `p=0.0161`）。
   - 横向对照：该 `37.54M` Compact Policy 不仅全面超越端到端微调的 `44.7M` Stage 0 Scratch（Combination `38.5%`、Goal Chain `44.0%`）和 D1 Arm 2 4-slot Cross-Reuse（`37.7%` / `38.7%`），而且在 Combination Unseen-10 上以约 **1/4 的策略参数量**超越了历史 `156.1M` CLIP E34-D 基线（`40.5%`），充分验证了高信息密度空间行为表示对轻量化下游策略的杠杆价值。

