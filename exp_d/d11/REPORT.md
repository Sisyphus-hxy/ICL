# D11 — Context-Conditioned Compositional Reuse 实验报告

> **一句话总结**：在严格锁定 D3 底座（42.57M `D2SpatialBehaviorEncoder`、`W=0`、`32×768` 无门控导出、推理 `+0` 参数、纯视觉自监督、未改动 37.54M 5% S5 下游 `D2CompactPolicy`）下，**D11-A（独立候选池条件跨注意力复用）**在离线表征、冻结 Encoder 少样本重初始化 Reader 读取（`gShuf +0.087 vs D3 +0.064`）、下游 `z_op` 路由占比（`K_only Δz_op/Δz_ctx = 7.0× vs D3 0.13×`）以及较 D10-A 的闭环恢复（Combo `+3.4 pp, p=0.0476`；Chain `+1.2 pp`）上均取得明确正向改善，最终在官方 `N=1,000` 双基准上达到 **`43.2% / 52.8%`**（与 D3 `44.6% / 52.7%` 统计持平：`-1.4 pp, p=0.432` / `+0.1 pp, p=1.000`）；而主假设 **D11-B（同轨迹多阶段兄弟块复用）**在离线仅带来 `+0.001–0.0025` 微弱增量，在双基准闭环上显著落后 D11-A（`-7.2 pp / -7.6 pp`, 均 $p<3\times 10^{-5}$）与 D3（`36.0% / 45.2%`）。**D11 未能突破 D3 闭环平台；在表征和下游 `z_op` 路由已明确改善仍未兑现闭环突破的实证下，建议停止继续在冻结 Encoder 预训练侧叠加辅助机制。**

---

## 核心五问直接裁决（对应执行要求第九节）

1. **多阶段供体（D11-B）是否比独立供体（D11-A）提供额外复用价值？**
   **离线仅有极微弱预测增量，闭环明确为负。** 在 16K 预训练与冻结重初始化 Reader 探针中，`trajectory_group` 相对 `independent` 的净损失收益仅为 `+0.0012 ~ +0.0025`（约 `0.2% R²`）。而在官方 MuJoCo 闭环上，D11-B 显著劣于 D11-A：Combination `36.0% vs 43.2%`（**`-7.20 pp`, 95% CI `[-10.40, -4.10]`, Exact McNemar $p = 9.43\times 10^{-6}$**），Goal Chain `45.2% vs 52.8%`（**`-7.60 pp`, 95% CI `[-11.10, -4.10]`, $p = 2.70\times 10^{-5}$**）。机制根源已由 Phase 0 与 Phase 0F 双重锁定：(a) Phase 0 证实局部运动兼容供体中有 `73.0%–78.6%` 指向不同未来目标/二阶段，强行塞入同轨迹兄弟块会引入矛盾的未来意图；(b) 全池 4 候选均来自同一供体轨迹（相同背景/场景），剥夺了预训练 Reader 的跨轨迹负例判别，导致 D11-B 下游 `C2` 单阶段误差恶化（`0.04405 vs D11-A 0.03893`）、`B_C23_sym` `carry` 注意力跌至 `43.6%`，闭环抓取失败（`no_grasp`）翻倍（`100 vs 41`）。
2. **完整 768D 条件读取（D11-A vs D3）是否改善跨场景操作迁移？**
   **在离线表征、跨布局 Shifted 与抓取稳健性上有所改善，但未在闭环均值上形成对 D3 的统计超越。** `D11-A` 显著超越 `LAM_Base`（Combo `+5.1 pp, p=0.0031`；Chain `+2.6 pp, p=0.153`）、`Pure DINO 1.25Hz`（Combo `+6.9 pp`）与 `D10-A`（Combo `+3.4 pp, p=0.0476`；Chain `+1.2 pp, p=0.524`）；在 Combination `Shifted` 跨布局切片上达 `45.4%`（D3 `41.0%`，`+4.4 pp`），抓取清洁度创全系列最优（`CleanGrasp 95.5% vs D3 93.1%`，`wrong_bowl 4 vs 14`，120-ep `wrong_target` 仅 `1.67%`），Goal Chain `52.8%` 追平并略高于 D3（`52.7%`）。但 Phase 0F `C5` 跨布局动作误差整体与 D3 持平（Chain `+0.00130 vs +0.00121`，Combo `+0.02312 vs +0.02420`）。
3. **收益是否真正沉淀在冻结 Encoder，而非预训练 Reader？**
   **是，且由两套完全独立实验共同证实。**
   - **冻结 Encoder + 全新重初始化 Reader 少样本探针（5% 训练轨迹，600 步）**：完全丢弃预训练 Reader 后，`D11-A / D11-B` 在统一留出 `64×4` Mixed Val 上的 `gain_vs_shuffled` 达 **`+0.0846 ~ +0.0882`**、`pos_mass = 0.433 ~ 0.466`，明显高于 `D3-CellReuse`（`+0.0622 ~ +0.0659`，`0.401 ~ 0.419`）、`D10-A`（`+0.0605 ~ +0.0623`）和 `LAM_Base`（`+0.0465 ~ +0.0470`）。
   - **下游未改动 `D2CompactPolicy` Phase 0E-KV 归因**：D11 使下游策略从 D3/D10-A 的 `z_ctx` 静态背景主导路由彻底翻转至 `z_op` 操作流主导路由（Combination `K_only Δz_op / Δz_ctx` 从 D3 的 `0.13×` 升至 `D11-A 7.0×` / `D11-B 2.5×`），同时大幅提升 Chain `SameBG Stage Margin`（`0.0612 / 0.0635 vs D3 0.0389`）与 D6.1 同任务精细残差（`RelMomRes 0.339 / 0.335 vs D3 0.236`，`PairDiff 0.346 / 0.322 vs D3 0.238`）。
4. **是否同时改善空间放置精度与多阶段切换？**
   **否，两项均未相对 D3 获得显著净提升。**
   - **空间放置精度**：`D11-A` 在 Non-BiB（700）上与 D3 完全持平（`407 vs 406, +0.1 pp, p=1.000`），全部净损失集中在 BiB（300）精细套碗（`25 vs 40, -5.0 pp, p=0.053`）；在共同正确抓取子集（`n=907`）内，条件放置成功率从 D3 `47.5%` 降至 `44.8%`（`S→wp 129 vs wp→S 104`），120-ep 物理回放显示 `95.0%`（`57/60`）放置失败为局部几何控制误差（`near_goal_offset 19` + `release_or_collision 38`）。其直接机制对应 Phase 0F `C1 GoalCellLift` 从 D3 的 `+1.0982` 降至 `+0.9508`——全局跨注意力读取虽增强了 `z_op` 语义路由，但弱化了 D3 Per-Cell FiLM 的逐空间格点目标聚焦。
   - **多阶段切换**：`D11-A` 将 Goal Chain `Step 1 Ever` 从 D3 `76.7%` 提至 `80.3%`（`+3.6 pp`），并在 `both_step1 (n=665)` 子集内保持与 D3 持平（`69.62% vs 70.38%, -0.75 pp, p=0.761`），彻底修复了 D10-A 在 `both_step1` 内的真实二阶段退化（D10-A 曾较 D3 降 `-4.61 pp, p=0.020`），但仍未突破 D3；`D11-B` 则在 `both_step1` 内较 `D11-A` 显著退化 `-4.52 pp (p=0.037)`。
5. **是否突破 D3 闭环平台（`44.6% / 52.7%`）？**
   **未突破。** D11-A 为 `43.2% / 52.8%`，D11-B 为 `36.0% / 45.2%`。结合 D6 / D9.1 / D10 / D10.1 / D11 的跨代实证：**当冻结视觉 Encoder 已被验证在同背景阶段区分、同任务物理残差、少样本条件读取与下游 `z_op` 路由上全面超过 D3 却仍被 5% S5 下游策略锁死在 `~43–45% / ~52–53%` 平台时，继续在冻结 Encoder 预训练侧叠加新目标的边际回报已趋近于零。客观结论是停止继续改造 Encoder 辅助机制，后续若需突破，应面向下游策略架构、动作精细化控制或数据配比。**

---

## 一、Phase 0：D10.1 报告一致性修复与供体兼容性审计

### 1.1 D10.1 报告一致性修复与自动断言

经核查，[phase0a_closed_loop_audit.json](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/phase0a/phase0a_closed_loop_audit.json) 与 [table_0a_combo_tasks.csv](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/outputs/tables/table_0a_combo_tasks.csv) 内部完全一致，误差源于此前向 [exp_d/d10_1/REPORT.md](file:///data2/huangxiangyun/project/icl/exp_d/d10_1/REPORT.md) 转录 Markdown 表格时有 4 个任务行（及 120-ep `D10-B wrong_target_approach`）错抄。已在原报告中精确修正，并在 [report_consistency.py](file:///data2/huangxiangyun/project/icl/exp_d/d11/report_consistency.py) 中固化自动一致性断言（每次运行 `analyze_and_report.py` 均强制校验，全部通过）：
- 逐任务求和严格等于总表：`All = 446 / 398 / 367`，`BiB = 40 / 37 / 18`，`Non-BiB = 406 / 361 / 349`，`S→wp = 157`，`wp→S = 90`；
- D11 自身所有逐任务表、4×4 转移矩阵及 Chain 2×2 Step-1 划分表均接入同等自动断言，本次汇总检验 `ALL CONSISTENCY ASSERTIONS PASSED`。

### 1.2 D3 供体兼容性与局部→全轨迹意图延伸审计

数据产物：[phase0_donor_audit.json](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/phase0/phase0_donor_audit.json)、[phase0_matcher_comparison.csv](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/phase0/phase0_matcher_comparison.csv)（严格 Val-only，零测试集泄漏）。

![Phase 0 Donor Compatibility & Matcher Quality](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/figures/fig1_phase0_donor_compatibility.png)

1. **原始 D3 Active-Cell Router（Top-1 / Top-4 / Top-16）审计**：
   - **Combination Val**：Top-1 局部阶段兼容率 `76.2%`、跨布局率 `65.5%`、后续阶段兼容率 `78.5%`，但同目标位置率仅 `24.5%`——**在当前阶段相同的 Top-1 供体中，高达 `73.0%` 指向完全不同的放置目标位置**（其中 `approach / grasp` 阶段高达 `88.5% / 88.8%`，`carry / release` 仍达 `56.9% / 63.1%`）。
   - **Goal Chain Val**：Top-1 同阶段率 `67.9%`、同交互物体率 `73.0%`、跨布局率 `98.1%`，但同 Step-2 目标率仅 `17.4%`——**在同阶段且同交互物体的 Top-1 供体中，高达 `78.6%` 指向不同的第二阶段子目标**（`kin_stage 0 / 1` 高达 `88.7% / 85.7%`，即便进入后期 `kin_stage 3–5` 仍有 `58.9%–64.8%` 指向不同 Step-2）。
   - **关键推论**：**局部操作兼容绝不等价于完整轨迹意图兼容。** 这从源头上警示：若无条件把局部匹配供体的同轨迹未来兄弟块当作强正例，有 3/4 概率会把错误的未来目标混入条件上下文。

2. **无标签供体匹配器对比与 `64×4` 采样审计**：

| 无标签供体匹配器（严格仅用当前 16f 视觉） | Combo `64×4` SameStage | Combo `64×4` xLayout | Chain `64×4` SameStage | Chain `64×4` SameObj | Chain `64×4` SameStep2 | Mixed `64×4` SameBM (Ch/Co) | 独立供体轨迹覆盖率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dino_fg_delta`（纯冻结 DINO 前景差分） | `64.4%` | `72.3%` | `66.1%` | `70.8%` | `14.8%` | `89.3% / 64.0%` | `96.2%` |
| `dino_ms_curr`（纯冻结 DINO 多尺度） | `66.8%` | `75.1%` | `65.2%` | `64.4%` | `14.3%` | `84.2% / 47.4%` | `96.6%` |
| `d3_router_chunk`（原始 D3 Router 块池化） | `79.5%` | `74.5%` | `74.7%` | `76.4%` | `20.2%` | `92.4% / 81.0%` | `98.3%` |
| `e0_zop_view`（冻结 Stage-1 `E0` 视角池化） | `77.3%` | `62.1%` | `73.4%` | `81.9%` | `22.6%` | `94.8% / 89.1%` | `97.2%` |
| **`e0_view_detrend`（D11 选用：2D 去均值冻结 `E0`）** | **`78.3%`** | **`62.8%`** | **`73.7%`** | **`82.0%`** | **`23.0%`** | **`93.3%` 均值** | **`97.5%`** |

- 选定 **`e0_view_detrend`**（冻结共享 Stage-1 4K Anchor `E0(clip_curr).z_op` 做 2D 空间去均值后按 `cam0+cam1` 前景加权池化）：严格只读取当前 `16f` 视觉（零 `clip_fut`、零未来误差、零标签），在训练全程完全冻结无漂移，确保 D11-A 与 D11-B 逐批次、逐样本获得**逐比特完全一致**的跨轨迹正供体，且兼顾同/跨布局（Combo 跨布局 `62.8%`、Chain `98.1%`）与高独立轨迹多样性（`~97.5%`）。

---

## 二、D11 方法设计、双臂严格对照与单元测试

核心代码实现于 [exp_d/d11/](file:///data2/huangxiangyun/project/icl/exp_d/d11/)：
- **多轨迹多阶段采样（[data.py](file:///data2/huangxiangyun/project/icl/exp_d/d11/data.py)）**：每步采样 `64` 条轨迹（`44` Chain + `20` Combo），每条轨迹按相对时间四分位分层采样 `4` 个时间分散的 16 帧行为块（总计 `B=256`），每个块仍严格独立编码（`W=0`，推理零额外参数）。
- **条件 Reuse Reader（[model.py](file:///data2/huangxiangyun/project/icl/exp_d/d11/model.py)）**：轻量单层、4-head、无偏置可学习 `W_Q, W_K, W_V` + QK-RMSNorm 交叉注意力（训练期 `1.22M` Reader + `1.66M` 预测头，导出时完全丢弃）：
  - Query 为与下游对齐的当前起始两帧冻结 DINO 特征（`2×32×768`），严格不可见 Query 后续运动；
  - Memory 为 `4×32×768` 完整供体表征（含必要空间/视角与相对时间差编码，每样本对 4 个候选做无偏随机打乱以彻底消除候选顺序位置泄漏）；
  - 使用 PyTorch 2.8 内置 cuDNN FlashAttention（`SDPBackend.CUDNN_ATTENTION`）加速；
  - 保留 D3 原始 `LAM + Reuse` 两类目标、冻结 Anchor `E0` 未来动态靶标及 `{4250, 5000, 8500}` 梯度标定，零额外辅助损失；外挂完全梯度隔离的 `DetachedQueryOnlyProbe` 实时监控反捷径边际收益。
- **严格双臂对照**：
  - **D11-A (`d11_indep`)**：`1` 个跨轨迹正供体 + `3` 个来自另外 `3` 条轨迹、按相对时间/视觉相似度/动态强度分布匹配的独立候选块。
  - **D11-B (`d11_group`，主实验)**：完全相同的正供体 + 该供体同一轨迹内的其余 `3` 个跨阶段兄弟块。
  - 两臂共享 Stage-1 4K 初始化、逐比特一致的采样 batch 与正供体、相同 Reader/Predictor 结构、优化器与 16K 步数。
- **单元测试（[test_d11_core.py](file:///data2/huangxiangyun/project/icl/exp_d/d11/tests/test_d11_core.py)）**：`6/6` 全部通过（四分位采样覆盖与无重叠、双臂池不变量与零未来泄漏、候选顺序置换严格不变性 `max_diff = 7.45e-08` 与 bf16 SDPA 数值等价 `7.16e-04`、`z_ctx/z_op` 双流梯度联通与 `q_only_probe / anchor_encoder` 梯度隔离、`42,573,312` 参数 D3 兼容导出、D10.1 报告一致性）。

---

## 三、训练健康度、反捷径监控与 16K 预训练审计

![Pretraining Health & Anti-Shortcut Curves](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/figures/fig2_pretrain_health_antishortcut.png)

两臂均先完成 `4K → 5.2K` 短程反捷径健康度检查（零位置偏置、正供体注意显著高于随机、`Correct > Query-only > Null > Shuffled`、`z_ctx/z_op` 梯度均衡 `~51%/49%`），确认机制有效后跑满 `16K` 步并导出无门控 `32×768` 缓存（`62,583` chunks，`3.08 GB FP16`）。

| 16K 留出 Mixed Val 监控指标 | **D11-A (`d11_indep`)** | **D11-B (`d11_group`)** | 解读 |
|---|---:|---:|---|
| 硬件 / 特征驻留 / 速度 / 峰值显存 | RTX A6000 / CPU / `1.78 it/s` / `12.8 GiB` | RTX 6000D / GPU / `3.85 it/s` / `62.8 GiB` | GPU 驻留吞吐 `2.16×` |
| `Top-8 R²` (`Correct / Q-Only / Null / Shuffled`) | `0.355 / 0.309 / 0.274 / 0.245` | `0.356 / 0.308 / 0.273 / 0.248` | 严格满足 `C > Q > N > Sh`，无 Query-only 捷径 |
| 相对损失收益 (`vs Shuffled / vs Null / vs Q-Only`) | `+0.1271 / +0.0972 / +0.0600` | `+0.1238 / +0.0981 / +0.0611` | 两臂单供体主收益高度匹配 |
| 移除正供体 / 移除兄弟块 / 替换未来块 (`ΔLoss`) | `+0.1359 / -0.0016 / +0.0006` | `+0.1256 / -0.0001 / +0.0020` | 兄弟块总体贡献极小；D11-B 轻度利用未来兄弟块 |
| **同轨迹池相对独立池净收益 (`Grp > Ind`)** | **`-0.0018`** | **`+0.0025`** | 机制分化清晰，但 D11-B 净增幅仅 `+0.0025` |
| 正供体注意力 (`pos_mass` / `top1_is_pos` / `eff_cands`) | `0.487 / 88.3% / 3.30` | `0.463 / 83.8% / 3.36` | D11-A 跨轨迹定位更锐利（`+4.5 pp Top-1`） |
| 候选槽位位置偏置 (`pos_bias_max_dev`) | `0.0146` | `0.0144` | 零顺序泄漏（4 槽均 `0.246–0.252`） |
| 分布匹配精度 (`|Δrel_t| / |Δvis_sim| / |Δbeh_sim|`) | `0.044 / 0.024 / 0.036` | `0.044 / 0.024 / 0.036` | Arm A/B 候选分布高度对齐 |
| 16K 梯度 (`λ_anchor` / `Reuse Enc` / `z_ctx` 占比) | `0.2941 / 0.1339 (69.4%) / 53.9%` | `0.2853 / 0.1294 (67.3%) / 53.6%` | 双流梯度均衡，无单一子流坍塌 |
| 导出几何 `z_op (eRank / std / Aniso)` & `z_ctx eRank` | `153.9 / 0.688 / 0.444` & `117.8` | `153.1 / 0.688 / 0.445` & `116.7` | `op/ctx` 范数比均为 `1.17`（未现 D10 膨胀） |

---

## 四、离线表征诊断与冻结 Encoder 少样本 Reader 探针

![Frozen Encoder + Fresh Re-Init Reader Few-Shot Probe](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/figures/fig3_offline_and_fewshot_reader.png)

### 4.1 离线表征全套对比（复用 D10.1 / D6.1 / D6.3 体系）

| 模型 | Chain `SameBG Margin` (`z_op / full`) & `xPos R@1` | Chain `xSc / xObj mAP` (`full`) & `Stg F1` | Combo `xTask mAP` (`z_op / full`) & `Stg F1` | D6.1 `full` All-8 / BiB `vz` / BiB XY MAE | D6.1 `full` **`RelMomRes / PairDiff`** (`z_op`) | 10-Loc 容器 AUROC (`z_op_raw / full_raw`) | D6.3 `Bal3 Sw` (`z_op_cos / full_cos`, Flip%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LAM_Base` | `—` | `—` | `—` | `0.564 / 0.625 / 1.766 cm` | `0.311 / 0.272` (`0.306/0.266`) | `0.9928 / 0.9931` | `—` |
| `D3-CellReuse` | `0.0389 / 0.0698` & `73.9%` | `42.5% / 39.4%` & `80.5%` | `41.7% / 46.3%` & `83.4%` | `0.677 / 0.599 / 1.484 cm` | `0.236 / 0.238` (`0.098/0.042`) | `0.9953 / 0.9952` | `+1.192 / +1.163` |
| `D10-A (Diff)` | `0.0293 / 0.0408` & `—` | `—` | `—` | **`0.745 / 0.860 / 1.353 cm`** | `0.276 / 0.301` (`0.107/0.067`) | `— / 0.9970` | `+1.143 / —` |
| **`D11-A (Indep)`** | `0.0612 / 0.0804` & `73.0%` | `43.4% / 40.6%` & `76.8%` | `39.7% / 42.5%` & `81.1%` | `0.637 / 0.661 / 1.420 cm` | **`0.339 / 0.346`** (**`0.334/0.331`**) | **`0.9960 / 0.9960`** | `+1.172 / +1.216` (`87.8/88.2%`) |
| **`D11-B (Group)`** | **`0.0635 / 0.0834`** & **`74.1%`** | **`44.0% / 41.1%`** & `76.7%` | `39.8% / 42.4%` & `81.8%` | `0.628 / 0.675 / 1.516 cm` | `0.335 / 0.322` (`0.328/0.300`) | `0.9958 / 0.9960` | `+1.168 / +1.218` (`88.8/88.6%`) |

*(注：D11 与 D3/LAM 同口径在 [d11_d63_summary_seed42.json](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/diagnostics/d63/d11_d63_summary_seed42.json) 的 `bal3_all / test_unseen10` 报告 `Bal3 Sw`；`SameBG` 均为 `fixed_sign` 修正口径。)*

- **离线关键发现**：
  1. D11 彻底消除了 D10 的两大副作用：Chain `SameBG Stage Margin` 比 D3 提升 **`+57% ~ +63%`**（`z_op 0.0389 → 0.0612 / 0.0635`），D6.1 `z_op` 的同任务释放残差与配对差分（`RelMomRes / PairDiff`）从 D3 的 `0.098 / 0.042` 暴增至 **`0.334 / 0.331`**（全系列最高）。
  2. D11 两臂在离线表征上非常接近（`SameBG` 上 D11-B 略优，`D6.1` 上 D11-A 略优），**单纯离线表征几乎无法预警 D11-B 在闭环上会大跌 `-7.2 ~ -7.6 pp`**。

### 4.2 冻结 Encoder + 全新重初始化 Reader 少样本探针（5% 训练轨迹，600 步）

数据产物：[d11_fewshot_reader_seed42.json](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/diagnostics/fewshot_reader/d11_fewshot_reader_seed42.json)、[fewshot_reader_probe.csv](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/tables/fewshot_reader_probe.csv)。所有五模型共享完全冻结的 42.57M Encoder、相同随机种子重初始化 Reader、相同 5% 训练轨迹子集与相同留出 `64×4` Mixed Val 评估包：

| 冻结 Encoder | 训练池模式 | `R²_8` (`Correct / Shuffled / Null / Q-Only`) | `Gain vs Shuffled` | `Gain vs Q-Only` | `Grp > Ind` 净增益 | `pos_mass` |
|---|---|---:|---:|---:|---:|---:|
| `LAM_Base` | `independent` / `trajectory_group` | `0.222 / 0.181 / 0.193 / 0.174` (`0.222`) | `+0.0465 / +0.0470` | `+0.0572 / +0.0573` | `-0.0012 / +0.0019` | `0.437 / 0.407` |
| `D3-CellReuse` | `independent` / `trajectory_group` | `0.232 / 0.176 / 0.189 / 0.174` (`0.231`) | `+0.0659 / +0.0622` | `+0.0704 / +0.0691` | `-0.0025 / +0.0015` | `0.419 / 0.401` |
| `D10-A (Diff)` | `independent` / `trajectory_group` | `0.230 / 0.176 / 0.191 / 0.174` (`0.229`) | `+0.0623 / +0.0605` | `+0.0672 / +0.0659` | `-0.0014 / +0.0005` | `0.419 / 0.393` |
| **`D11-A (Indep)`** | `independent` / `trajectory_group` | **`0.238`** `/ 0.163 / 0.184 / 0.174` (`0.236`) | **`+0.0865 / +0.0846`** | **`+0.0770 / +0.0744`** | `-0.0018 / +0.0008` | **`0.466`** `/ 0.433` |
| **`D11-B (Group)`** | `independent` / `trajectory_group` | `0.237 / 0.161 / 0.185 / 0.174` (**`0.238`**) | **`+0.0882 / +0.0863`** | `+0.0753 /` **`+0.0763`** | `-0.0011 / +0.0012` | `0.460 /` **`0.445`** |

- **结论**：收益确实沉淀在冻结的 42.57M Encoder 中（丢弃预训练 Reader 后，`Gain vs Shuffled` 仍领先 D3 `+0.022 ~ +0.024`），且该增益主要来自**完整 768D 条件交叉注意力读取范式本身（D11 vs D3）**，而非 `trajectory_group` 相对 `independent` 的额外贡献（两臂 `Grp > Ind` 均仅约 `+0.001`）。

---

## 五、下游 5% S5 策略与 Phase 0E-KV / Phase 0F 条件读取诊断

![Phase 0F Downstream Conditional Reading](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/figures/fig4_phase0f_cond_reading.png)

### 5.1 原始 5% S5 下游策略（37.54M `D2CompactPolicy`，完全未修改）

| 基准 | 模型 | Best Step | Best Val Cross MSE10 ↓ | `Wrong/Cross` ↑ | `NoDemo/Cross` ↑ | Grip Acc | `Val Sink` ↓ | Gate 2 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Combination | `D3-CellReuse` | `16,000` | `0.02577` | `1.878×` | `3.428×` | `94.71%` | `0.0012` | PASS |
| Combination | `D10-A (Diff)` | `20,000` | **`0.02447`** | `1.924×` | `3.151×` | `94.96%` | `0.0018` | PASS |
| Combination | **`D11-A (Indep)`** | `18,000` | `0.02621` | `1.853×` | `2.978×` | `94.67%` | `0.0018` | PASS |
| Combination | **`D11-B (Group)`** | `14,000` | `0.02593` | **`1.980×`** | `3.384×` | `94.72%` | `0.0014` | PASS |
| Goal Chain | `D3-CellReuse` | `24,129` | `0.01941` | `1.474×` | `3.433×` | `96.28%` | `0.0028` | PASS |
| Goal Chain | `D10-A (Diff)` | `29,491` | `0.01909` | `1.493×` | `2.838×` | `96.26%` | `0.0118` | PASS |
| Goal Chain | **`D11-A (Indep)`** | `32,172` | **`0.01889`** | **`1.495×`** | `3.159×` | **`96.39%`** | `0.0033` | PASS |
| Goal Chain | **`D11-B (Group)`** | `26,810` | `0.02020` | `1.434×` | `2.253×` | `95.95%` | `0.0056` | PASS |

### 5.2 Phase 0E-KV：下游只读 Key/Value 路径 `z_op` vs `z_ctx` 归因

产物：[d11_phase0e_kv_seed42.json](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/diagnostics/phase0e_kv/d11_phase0e_kv_seed42.json)（完全一致的 `1,024` Val 查询与固定 DDIM 噪声）：

| 基准 | 模型 | `E0` MSE10 | `ΔMSE (KV zero z_op)` | `ΔMSE (K_only zero z_op)` | `ΔMSE (V_only zero z_op)` | `ΔMSE (KV zero z_ctx)` | `ΔMSE (K_only zero z_ctx)` | `ΔMSE (V_only zero z_ctx)` | `K_only` `z_op / z_ctx` 比值 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Combination | `D3-CellReuse` | `0.02576` | `+0.00322` | `+0.00189` | `+0.00140` | `+0.02741` | `+0.01449` | `+0.01947` | `0.13×` (`z_ctx` 主导) |
| Combination | `D10-A (Diff)` | `0.02448` | `+0.00568` | `+0.00353` | `+0.00262` | `+0.04378` | `+0.01139` | `+0.02379` | `0.31×` (`z_ctx` 主导) |
| Combination | **`D11-A (Indep)`** | `0.02616` | `+0.00474` | **`+0.00380`** | `+0.00147` | `+0.00399` | **`+0.00054`** | `+0.00336` | **`7.04×` (`z_op` 主导)** |
| Combination | **`D11-B (Group)`** | `0.02592` | `+0.00367` | `+0.00297` | `+0.00175` | `+0.00492` | `+0.00117` | `+0.00341` | **`2.54×` (`z_op` 主导)** |
| Goal Chain | `D3-CellReuse` | `0.01940` | `+0.00130` | `+0.00166` | `+0.00009` | `+0.01669` | `+0.00802` | `+0.00936` | `0.21×` (`z_ctx` 主导) |
| Goal Chain | `D10-A (Diff)` | `0.01908` | `+0.00266` | `+0.00216` | `+0.00137` | `+0.02280` | `+0.00971` | `+0.01038` | `0.22×` (`z_ctx` 主导) |
| Goal Chain | **`D11-A (Indep)`** | **`0.01889`** | `+0.00251` | `+0.00152` | `+0.00110` | `+0.00371` | `+0.00168` | `+0.00284` | `0.90×` (均衡) |
| Goal Chain | **`D11-B (Group)`** | `0.02020` | `+0.00228` | `+0.00186` | `+0.00082` | `+0.00330` | `+0.00151` | `+0.00218` | `1.23×` (均衡) |

- **机制洞察**：D11 预训练将完整 `32×768 = [z_ctx, z_op]` 联合馈入跨注意力读取（双流梯度 `54%/46%`），使下游策略摆脱了对静态 `z_ctx` 的单边依赖（置零 `z_ctx` 的损失增幅较 D3 下降 `5–7×`），并在 Combination 上实现了 `ReferenceReader` Key 寻址从 `z_ctx` 主导向 `z_op` 主导的根本翻转。

### 5.3 Phase 0F：条件读取、跨布局复用与分阶段寻址诊断

产物：[d11_phase0f_seed42.json](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/diagnostics/phase0f/d11_phase0f_seed42.json)、[phase0f_cond_reading.csv](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/tables/phase0f_cond_reading.csv)（严格匹配 D10.1 的 `1,024` Val 查询与 `C1–C8` 协议）：

| 基准 | 模型 | `C1` Full ↓ | `C2` StageOnly ↓ (`C2-C1`) | `C5` xScene ↓ | `C5` Gain vs Rand ↑ (`Place / Carry`) | `C1` `StgLift` / `GoalCellLift` | `B_C23_sym` Attn% / Top1% / MSE ↓ | `C4/C1` & `CF cos` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Combo | `D3-CellReuse` | `0.02572` | `0.03930 (+0.01358)` | **`0.03955`** | `+0.02420 (+0.0351 / +0.0277)` | `+1.220 /` **`+1.098`** | `53.48% / 59.4% / 0.04022` | `2.126 / 0.287` |
| Combo | `D10-A (Diff)` | **`0.02446`** | **`0.03582`** `(+0.01136)` | `0.04082` | **`+0.02505`** `(+0.0364 / +0.0259)` | `+1.227 / +1.072` | **`53.73%`** `/ 57.7% / 0.03986` | `2.138 / 0.295` |
| Combo | `D10-B (Rel)` | `0.02511` | `0.03813 (+0.01302)` | `0.04084` | `+0.02334 (+0.0367 / +0.0278)` | `+1.200 / +0.929` | `51.80% / 53.8% / 0.04180` | `2.177 / 0.287` |
| Combo | **`D11-A (Indep)`** | `0.02616` | `0.03893 (+0.01277)` | `0.04187` | `+0.02312 (+0.0369 / +0.0272)` | **`+1.259`** `/ +0.951` | `53.64% / 56.5% / 0.04176` | `2.096 / 0.291` |
| Combo | **`D11-B (Group)`** | `0.02592` | `0.04405 (+0.01813)` | `0.04139` | `+0.02425 (`**`+0.0388 / +0.0312`**`)` | `+1.200 / +0.950` | `51.04% / 51.7% / 0.04435` | `2.032 / 0.295` |
| Chain | `D3-CellReuse` | `0.01942` | `0.02570 (+0.00628)` | `0.02790` | `+0.00121` | `+1.173 / —` | `52.67% / 58.4% / 0.03018` | `2.222 / 0.285` |
| Chain | `D10-A (Diff)` | `0.01905` | `0.02532 (+0.00627)` | `0.02805` | `+0.00119` | `+1.239 / —` | `54.75% / 63.1% / 0.03054` | `2.418 / 0.297` |
| Chain | `D10-B (Rel)` | `0.01912` | `0.02520 (+0.00608)` | **`0.02713`** | **`+0.00238`** | **`+1.307`** `/ —` | **`55.20%`** `/ 62.6% / 0.03142` | `2.488 / 0.306` |
| Chain | **`D11-A (Indep)`** | **`0.01889`** | `0.02549 (+0.00660)` | `0.02743` | `+0.00130` | `+1.175 / —` | `52.23% / 57.9% / 0.03095` | `2.460 / 0.287` |
| Chain | **`D11-B (Group)`** | `0.02020` | `0.02733 (+0.00713)` | `0.02894` | `+0.00095` | `+1.156 / —` | `52.12% / 56.2% / 0.03166` | `2.433 / 0.285` |

- **精准对应闭环行为的三条 Phase 0F 诊断**：
  1. **`D11-A` vs `D11-B` 的分阶段读取鸿沟**：Combination 上 `D11-A` 在 `C1 StgLift (+1.259)` 与 `B_C23_sym`（`53.64% / Top-1 56.5% / MSE 0.04176`，`release` 阶段高达 `74.4%`）明显强于 `D11-B`（`51.04% / 51.7% / 0.04435`，`carry` 阶段跌破随机至 `43.6%`，`C2` 误差恶化至 `0.04405`）；Goal Chain 上 `D11-A` 在 `C1 (0.01889)`、`C2 (0.02549)`、`C5 (0.02743)`、`StgLift` 与 `B_C23` 上全面领先 `D11-B`。
  2. **BiB 精度回落的直接代理指标 (`GoalCellLift`)**：两臂的 `C1 GoalCellLift` 同步从 D3 的 `+1.098` 跌至 `+0.951 / +0.950`（与 D10-B `+0.929` 处于同一区间），清晰解释了为何 D11 两臂在 Combination BiB 精密套碗上同步回落。
  3. **合法反事实遵循 (`CF Following`)**：两臂均未以降低示范依赖换取表面鲁棒性（`cosC4 = +0.285 ~ +0.295`，与 D3 `0.285–0.287` 一致；闭环 Chain `CF OrigSR = 0.0%`、Combo `CF <= 0.5%`、`NoDemo = 0.0%`）。

---

## 六、官方 MuJoCo 闭环评测与严格配对检验（`N = 1,000 + CF + NoDemo`）

![Official Closed-Loop Dual-Benchmark Comparison](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/figures/fig5_closed_loop_paired.png)

### 6.1 双基准总表（历史基线 + D11 双臂）

| 模型 | Combo Pooled (`N=1000`) | Combo Def / Shf | Combo BiB (`300`) / Non-BiB (`700`) | Combo `CF / NoDemo` | Combo `wb / wp / ng` | Chain Pooled (`N=1000`) | Chain Def / Shf | Chain `CF DFR (Orig)` / `NoDemo` | Chain `Step1` / `S2\|S1` | Chain `s1_to / g_no_sg / s1_reg / ng` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Pure DINO 1.25Hz` | `36.3%` | `35.4% / 37.2%` | `14.0% (42) / 45.9% (321)` | `0.0% / 0.0%` | `11 / 527 / 99` | `—` | `—` | `—` | `—` | `—` |
| `LAM_Base` | `38.1%` | `36.6% / 39.6%` | **`21.0% (63)`** `/ 45.4% (318)` | `1.5% / 0.0%` | `17 / 501 / 101` | `50.2%` | `51.0% / 49.4%` | `50.8% (0.0%) / 0.0%` | `79.0% / 63.5%` | `253 / 199 / 35 / 11` |
| `D3-CellReuse` | **`44.6%`** | **`48.2%`** `/ 41.0%` | `13.3% (40) / 58.0% (406)` | `1.0% / 0.0%` | `14 / 485 / 55` | `52.7%` | **`53.4%`** `/ 52.0%` | **`53.8%`** `(0.0%) / 0.0%` | `76.7% /` **`68.7%`** | **`206`** `/ 227 / 30 / 6` |
| `D9.1-Selective` | `38.3%` | `39.2% / 37.4%` | `17.3% (52) / 47.3% (331)` | `0.0% / 0.0%` | `—` | `48.3%` | `50.2% / 46.4%` | `48.4% (0.0%) / 0.0%` | `77.8% / 62.1%` | `267 / 213 / 26 / 8` |
| `D10-A (Diff)` | `39.8%` | `41.8% / 37.8%` | `12.3% (37) / 51.6% (361)` | `1.0% / 0.0%` | **`2`** `/ 569 /` **`31`** | `51.6%` | `51.6% / 51.6%` | `53.0% (0.0%) / 0.0%` | **`84.9%`** `/ 60.8%` | `303 /` **`144`** `/ 30 / 7` |
| `D10-B (Rel)` | `36.7%` | `36.4% / 37.0%` | `6.0% (18) / 49.9% (349)` | `0.5% / 0.0%` | `8 / 569 / 56` | `50.6%` | `50.2% / 51.0%` | `49.6% (0.0%) / 0.0%` | `82.4% / 61.4%` | `289 / 172 / 29 / 4` |
| **`D11-A (Indep)`** | `43.2%` | `41.0% /` **`45.4%`** | `8.3% (25) /` **`58.1% (407)`** | **`0.0% / 0.0%`** | `4 / 523 / 41` | **`52.8%`** | `53.2% /` **`52.4%`** | `50.6% (0.0%) / 0.0%` | `80.3% / 65.8%` | `234 / 192 / 41 / 5` |
| **`D11-B (Group)`** | `36.0%` | `36.2% / 35.8%` | `5.3% (16) / 49.1% (344)` | `0.5% / 0.0%` | `5 / 535 / 100` | `45.2%` | `45.8% / 44.6%` | `45.2% (0.0%) / 0.0%` | `74.9% / 60.4%` | `271 / 245 / 26 / 6` |

### 6.2 严格配对检验（Bootstrap 95% CI & Exact McNemar，[paired_closed_loop_tests.csv](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/tables/paired_closed_loop_tests.csv)）

| 配对对比（A vs B） | Combination `Δpp` (`95% CI`) | Combo `n10 / n01`, `p` | Combo BiB / Non-BiB `Δpp (p)` | Goal Chain `Δpp` (`95% CI`) | Chain `n10 / n01`, `p` |
|---|---:|---:|---:|---:|---:|
| **`D11-B` vs `D11-A`** | **`-7.20 [-10.40, -4.10]`** | `94 / 166`, **`9.43e-6`** | `-3.0 (0.188)` / **`-9.0 (2.9e-5)`** | **`-7.60 [-11.10, -4.10]`** | `123 / 199`, **`2.70e-5`** |
| **`D11-A` vs `D3-CellReuse`** | `-1.40 [-4.60, +1.80]` | `130 / 144`, `0.432` | `-5.0 (0.053)` / `+0.1 (1.000)` | `+0.10 [-3.30, +3.50]` | `149 / 148`, `1.000` |
| **`D11-A` vs `D10-A (Diff)`** | **`+3.40 [+0.10, +6.70]`** | `156 / 122`, **`0.0476`** | `-4.0 (0.111)` / **`+6.6 (0.0029)`** | `+1.20 [-2.20, +4.50]` | `155 / 143`, `0.524` |
| **`D11-A` vs `LAM_Base`** | **`+5.10 [+1.80, +8.50]`** | `169 / 118`, **`0.0031`** | `-12.7 (4.0e-6)` / **`+12.7 (<1e-6)`** | `+2.60 [-0.90, +6.00]` | `166 / 140`, `0.153` |
| **`D11-B` vs `D3-CellReuse`** | **`-8.60 [-11.90, -5.30]`** | `104 / 190`, **`5.99e-7`** | **`-8.0 (5.4e-4)`** / **`-8.9 (9.9e-5)`** | **`-7.50 [-11.00, -4.10]`** | `120 / 195`, **`2.82e-5`** |
| **`D11-B` vs `D10-A (Diff)`** | **`-3.80 [-6.90, -0.70]`** | `107 / 145`, **`0.0196`** | `-7.0 (0.0038)` / `-2.4 (0.313)` | **`-6.40 [-10.00, -2.90]`** | `130 / 194`, **`4.48e-4`** |

### 6.3 Combination 深度分析：共同正确抓取、逐任务表与 120 局物理落点细分

1. **共同正确抓取子集（`Success + wrong_place` 同时满足）**：
   - `D3 → D11-A`：`n = 907`，条件放置成功率 `47.5% (431) → 44.8% (406)`，`S→wp = 129` vs `wp→S = 104`（净 `-25` 局）。D11-A 虽然抓取端较 D3 净赢 `+24` 局（`CleanGrasp 955 vs 931`，其中 `wrong_bowl 14 → 4`、`no_grasp 55 → 41`），但被落点偏移/释放碰撞抵消。
   - `D11-A → D11-B`：`n = 866`，条件放置成功率 `43.6% (378) → 40.1% (347)`（`S→wp = 112` vs `wp→S = 81`），且 `no_grasp` 暴增 `41 → 100`。
2. **Combination 逐任务成功数（每任务 `N=100`，[per_task_combination_sr.csv](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/tables/per_task_combination_sr.csv)）**：

| Combination Unseen-10 任务 | 类型 | `D3` | `D10-A` | **`D11-A`** | **`D11-B`** | `D11-A − D3` (`S→wp / wp→S`) | `D11-B − D11-A` |
|---|---|---:|---:|---:|---:|---:|---:|
| `from_table_center → on_cookie_box` | Non-BiB | `41` | `59` | `51` | `45` | `+10` (`13 / 24`) | `-6` |
| `in_top_drawer → on_plate` | Non-BiB | `71` | `38` | `70` | `62` | `-1` (`10 / 6`) | `-8` |
| `next_to_cookie_box → BiB:next_to_ramekin` | BiB | `1` | `0` | `3` | `0` | `+2` (`1 / 3`) | `-3` |
| `next_to_plate → on_stove` | Non-BiB | `70` | `78` | **`77`** | `48` | `+7` (`2 / 0`) | **`-29`** |
| `on_cookie_box → BiB:on_wooden_cabinet` | BiB | `17` | `20` | `14` | `11` | `-3` (`14 / 11`) | `-3` |
| `on_cookie_box → on_wooden_cabinet` | Non-BiB | `90` | `84` | `92` | `93` | `+2` (`5 / 9`) | `+1` |
| `on_plate → BiB:on_table_center` | BiB | **`22`** | `17` | `8` | `5` | **`-14`** (`19 / 5`) | `-3` |
| `on_plate → on_table_center` | Non-BiB | **`44`** | `11` | `23` | `21` | **`-21`** (`27 / 5`) | `-2` |
| `on_stove → on_ramekin` | Non-BiB | `30` | `50` | `38` | `5` | `+8` (`15 / 21`) | **`-33`** |
| `on_wooden_cabinet → between_plate_and_ramekin` | Non-BiB | `60` | `41` | `56` | `70` | `-4` (`23 / 20`) | `+14` |
| **合计（自动断言一致：`BiB + Non-BiB = All`）** | `300/700` | **`446`** (`40/406`) | `398` (`37/361`) | **`432`** (`25/407`) | **`360`** (`16/344`) | **`-14`** (`129 / 104`) | **`-72`** (`112 / 81`) |

- D11-A 全面修复了 D10-A 在 `in_top_drawer → on_plate`（`38 → 70`）与 `between_plate_and_ramekin`（`41 → 56`）上的退化，但在两个 `on_plate → table_center`（含 BiB 与 Non-BiB）任务上合计落后 D3 `-35` 局；D11-B 则在 `on_stove → on_ramekin`（`5`）和 `next_to_plate → on_stove`（`48`）上出现严重退化。

3. **120 局完全配对物理回放细分（[d11_indep](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/diagnostics/wp_breakdown/d11_indep/wp_refined_summary.json)、[d11_group](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/diagnostics/wp_breakdown/d11_group/wp_refined_summary.json)）**：

| 模型 | 120-Ep SR / cSR | `wp` / `ng` | `wrong_target` ↓ | `near_goal_offset` | `release_or_collision` | `drop` / `to+undet` | 局部执行占比 (`95% CI`) | `minXY ≤ 10cm` ↑ | BiB / Non-BiB cSR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D3-CellReuse` | `35.8% / 39.5%` | `66 / 11` | `5 (7.6%)` | `25 (37.9%)` | `33 (50.0%)` | `0 / 3` | `87.9% [77.9, 93.7]` | `—` | `—` |
| `D10-A (Diff)` | `41.7% / 43.5%` | `65 / 5` | `10 (15.4%)` | `20 (30.8%)` | `34 (52.3%)` | `0 / 1` | `83.1%` | `83.1%` | `8.3% / 59.5%` |
| `D10-B (Rel)` | `29.2% / 31.5%` | `74 / 9` | `4 (5.4%)` | `29 (39.2%)` | `38 (51.4%)` | `2 / 1` | `90.5%` | `83.8%` | `0.0% / 46.7%` |
| **`D11-A (Indep)`** | **`44.2% / 46.9%`** | `60 / 7` | **`1 (1.7%)`** | `19 (31.7%)` | `38 (63.3%)` | `1 / 1` | **`95.0% [86.3, 98.3]`** | **`93.3%`** | `11.1% (4/36) / 63.6%` |
| **`D11-B (Group)`** | `36.7% / 41.5%` | `62 / 14` | `2 (3.2%)` | `23 (37.1%)` | `35 (56.5%)` | `1 / 1` | `93.6% [84.6, 97.5]` | `82.3%` | `2.8% (1/36) / 61.4%` |

- `D11-A` 几乎消除了目标错选（`wrong_target` 仅 `1/60 = 1.67%`，`minXY ≤ 10cm` 达 `93.3%`），余下 `95.0%` 失败全部集中在毫米级释放碰撞（`knocked_goal_container 10`、`bowl_tipped_on_rim 9`、`released_too_high 9`、`rim_perch 6`）与近目标横向偏移（`19`）。

### 6.4 Goal Chain 深度分析：2×2 Step-1 选择偏差拆解与逐任务表

1. **2×2 Step-1 完成划分与无误差选择偏差代数分解（`N = 1,000`）**：

| 配对（Ref A → Target B） | `both_s1 / A_only / B_only / neither` | 表面 `S2\|S1` 差 (`B − A`) | **`both_step1` 真实配对差 (`95% CI`, `p`)** | 选择偏差项 (`新增稀释 + 退出效应`) |
|---|---|---:|---:|---:|
| **`D3` → `D11-A`** | `665 / 102 / 138 / 95` | `65.75% − 68.71% = -2.96 pp` | **`-0.75 pp [-4.66, +3.16]`, `p = 0.761`** (`463 vs 468`) | `-2.20 pp` (`-3.87 + +1.67`, 占 `74.3%`) |
| **`D10-A` → `D11-A`** | `717 / 132 / 86 / 65` | `65.75% − 60.78% = +4.98 pp` | **`+2.93 pp [-0.84, +6.69]`, `p = 0.152`** (`481 vs 460`) | `+2.05 pp` (`-1.33 + +3.38`) |
| **`D3` → `D11-B`** | `616 / 151 / 133 / 100` | `60.35% − 68.71% = -8.36 pp` | `-2.92 pp [-6.98, +1.14]`, `p = 0.179` (`403 vs 421`) | `-5.44 pp` (`-5.07 + -0.37`) |
| **`D11-A` → `D11-B`** | `641 / 162 / 108 / 89` | `60.35% − 65.75% = -5.41 pp` | **`-4.52 pp [-8.58, -0.31]`, `p = 0.037`** (`405 vs 434`) | `-0.88 pp` (`-2.84 + +1.95`) |

- **关键发现**：`D11-A` 相对 D3 的表面 `S2|S1` 差（`-2.96 pp`）有 **74.3%** 来自新进入 Step 2 的 138 局更难样本稀释（转化率 `47.1%`）；扣除选择偏差后，在 `both_step1 (n=665)` 共同子集上 `D11-A`（`69.62%`）与 `D3`（`70.38%`）几乎完全一致（`-0.75 pp, p=0.761`），显著修复了 D10-A 此前在 `both_step1` 中的真实退化（`-4.61 pp, p=0.020`）。相比之下，`D11-B` 在 `both_step1` 上显著劣于 `D11-A`（`-4.52 pp, p=0.037`），证实同轨迹多阶段兄弟块反而削弱了真实阶段二切换能力。

2. **Goal Chain 逐任务成功数（每任务 `N=100`，[per_task_chain_sr.csv](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/tables/per_task_chain_sr.csv)）**：

| Goal Chain 任务（10 项） | `LAM` | `D3` | `D10-A` | **`D11-A`** | **`D11-B`** | `D11-A − D3` | `D11-B − D11-A` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `open_middle_drawer → cream_cheese_on_stove` | `77` | `68` | `52` | `58` | `63` | `-10` | `+5` |
| `open_top_drawer → wine_bottle_on_cabinet` | `58` | `66` | `82` | **`84`** | `72` | **`+18`** | `-12` |
| `push_plate_to_stove → bowl_on_plate` | `1` | `0` | `1` | `0` | `0` | `0` | `0` |
| `bowl_on_plate → cream_cheese_in_bowl` | `1` | `1` | `0` | `0` | `0` | `-1` | `0` |
| `bowl_on_cabinet → cream_cheese_on_plate` | `69` | `30` | `28` | `45` | `51` | **`+15`** | `+6` |
| `cream_cheese_on_plate → bowl_on_cream_cheese` | `46` | `61` | `71` | `56` | `51` | `-5` | `-5` |
| `cream_cheese_on_cabinet → wine_bottle_in_bowl` | `58` | `60` | `58` | **`75`** | `37` | **`+15`** | **`-38`** |
| `wine_bottle_in_front_of_stove → bowl_on_stove` | `40` | `74` | `47` | `56` | `40` | `-18` | `-16` |
| `wine_bottle_on_rack → bowl_on_cabinet` | `67` | `72` | `88` | `59` | `41` | `-13` | `-18` |
| `turn_on_stove → bowl_on_stove` | `85` | `95` | `89` | `95` | `97` | `0` | `+2` |
| **合计（自动断言一致：`sum = Pooled`）** | `502` | `527` | `516` | **`528`** | `452` | **`+1`** | **`-76`** |

---

## 七、为什么表征改善却未能突破 D3 闭环平台？（机理综合与停止建议）

串联 Phase 0 → 预训练 → 离线探针 → 少样本重初始化 Reader → Phase 0E-KV / 0F → 闭环全链条，D11 给出了一条高度自洽的负结果/平台诊断链：

1. **为什么 D11-B（同轨迹多阶段）明显失败（`-7.2 / -7.6 pp`）**：
   - 在无标签纯视觉设定下，跨轨迹局部匹配块有 `73%–79%` 与查询块最终目标不同。将候选池 4 块全部锁定于同一供体轨迹时，模型同时遭受双重损害：(1) 缺乏跨轨迹/跨背景负例导致 Reader 跨场景判别压力不足；(2) 同轨迹未来兄弟块的高比例目标冲突直接污染条件上下文，反而让下游策略在隔离单阶段块（`C2` / `B_C23_sym`）和真实二阶段切换（`both_step1 -4.52 pp`）上双双退化。
2. **为什么 D11-A（独立池条件读取）显著好于 D10-A 却在 D3 平台（`44.6% / 52.7%`）止步（`43.2% / 52.8%`）**：
   - D11-A 成功解决了 D10 的结构性退化：冻结 Encoder 的条件读取收益、同背景阶段间隔、同任务残差、下游 `z_op` 路由比例以及 Combination 抓取/目标选对率（`98.3%`）均优于 D3。
   - 但 D11-A 在两个层面撞上了硬天花板：(a) 用全局 4-head 跨注意力替代 D3 的 Per-Cell FiLM 后，下游 `C1 GoalCellLift` 从 `+1.098` 降至 `+0.951`，对应 BiB 毫米级容器落点精度损失（`-5.0 pp`）；(b) 在剩余 `95%` 失败均为毫米级释放碰撞/横向偏移（Combination）和 5% 低样本双阶段泛化极限（Goal Chain 两项 `0%` 极难任务）的现状下，**保持下游 37.54M 5% S5 策略完全不动时，仅靠改变冻结视觉表征的预训练自监督目标已无法突破 D3 平台**。
3. **明确结论与行动建议**：
   - 依据第九节实验纪律：**停止继续在冻结 Encoder 预训练侧叠加更多辅助目标或复杂路由模块**（不擅自修改下游策略作为本轮补丁）。若后续开展新阶段研究，应将优化杠杆正式切换至下游策略侧（如精细空间几何控制 / 释放阶段接触反馈 / 动作头或数据配比）。

---

## 八、完整产物索引

- **代码与单测**：[exp_d/d11/__init__.py](file:///data2/huangxiangyun/project/icl/exp_d/d11/__init__.py)、[data.py](file:///data2/huangxiangyun/project/icl/exp_d/d11/data.py)、[model.py](file:///data2/huangxiangyun/project/icl/exp_d/d11/model.py)、[pretrain.py](file:///data2/huangxiangyun/project/icl/exp_d/d11/pretrain.py)、[phase0_donor_audit.py](file:///data2/huangxiangyun/project/icl/exp_d/d11/phase0_donor_audit.py)、[eval_diagnostics.py](file:///data2/huangxiangyun/project/icl/exp_d/d11/eval_diagnostics.py)、[train_policy.py](file:///data2/huangxiangyun/project/icl/exp_d/d11/train_policy.py)、[eval_cl.py](file:///data2/huangxiangyun/project/icl/exp_d/d11/eval_cl.py)、[eval_wp_breakdown.py](file:///data2/huangxiangyun/project/icl/exp_d/d11/eval_wp_breakdown.py)、[report_consistency.py](file:///data2/huangxiangyun/project/icl/exp_d/d11/report_consistency.py)、[analyze_and_report.py](file:///data2/huangxiangyun/project/icl/exp_d/d11/analyze_and_report.py)、[test_d11_core.py](file:///data2/huangxiangyun/project/icl/exp_d/d11/tests/test_d11_core.py)。
- **结构化汇总与 CSV 表**：[d11_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/d11_summary.json)、[phase0_matcher_comparison.csv](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/phase0/phase0_matcher_comparison.csv)、[fewshot_reader_probe.csv](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/tables/fewshot_reader_probe.csv)、[phase0f_cond_reading.csv](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/tables/phase0f_cond_reading.csv)、[paired_closed_loop_tests.csv](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/tables/paired_closed_loop_tests.csv)、[per_task_combination_sr.csv](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/tables/per_task_combination_sr.csv)、[per_task_chain_sr.csv](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/tables/per_task_chain_sr.csv)。
- **可视化图表**：[fig1_phase0_donor_compatibility.png](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/figures/fig1_phase0_donor_compatibility.png)、[fig2_pretrain_health_antishortcut.png](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/figures/fig2_pretrain_health_antishortcut.png)、[fig3_offline_and_fewshot_reader.png](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/figures/fig3_offline_and_fewshot_reader.png)、[fig4_phase0f_cond_reading.png](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/figures/fig4_phase0f_cond_reading.png)、[fig5_closed_loop_paired.png](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/figures/fig5_closed_loop_paired.png)。
- **预训练、策略与评测产物目录**：[outputs/pretrain/](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/pretrain/)、[outputs/policies/](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/policies/)、[outputs/eval/](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/eval/)、[outputs/diagnostics/](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/diagnostics/)、[outputs/logs/](file:///data2/huangxiangyun/project/icl/exp_d/d11/outputs/logs/)。
