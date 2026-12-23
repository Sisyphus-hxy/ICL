# D12.1 — Independent Contribution of Cross-Demo Reuse and Foreground Gating

- **状态**：全部完成（Phase 0 审计、Phase 1 2×2 缓存导出与位级校验、Phase 2 共 4 次下游训练 + 16 组 MuJoCo 闭环评测、Phase 3 四组统一表征/物理/双流/条件读取诊断、Phase 4 因果对照与置换检验）
- **产物目录**：[exp_d/d12_1/outputs/](file:///data2/huangxiangyun/project/icl/exp_d/d12_1/outputs/)（历史实验只读未改）
- **统一设置**：`seed=42`、零重训 Encoder、零下游架构改动、零超参搜索、`32×768`、`W=0`、`16f`、`1.25Hz`、5% S5、`37.54M D2CompactPolicy`、`H_pred=16`、`H_exec=12`

---

## 核心结论速览（直接回答 5 个关键问题）

1. **单纯给 `LAM_Base` 加导出前景门控（Arm B），能否达到 `D3-CellReuse`（Arm D）水平？**
   **不能。** 在完全相同的冻结 D3 E0 门控掩码（62,583 chunks / 2,002,656 cells 100.0% 逐元素一致）下，`D − B` 在两个 Benchmark 上均显著为正：
   - **Combination**：`44.60% vs 40.10%`（**`+4.50 pp`**，95% CI `[+1.2, +7.8]`，McNemar `p=0.0093`，BH `q=0.0186`）
   - **Goal Chain**：`52.70% vs 44.80%`（**`+7.90 pp`**，95% CI `[+4.4, +11.4]`，McNemar `p=0.000012`，BH `q=0.000096`）
   - 门控给 `LAM_Base` 带来 Combo `+2.00 pp`（不显著，`p=0.2422`）及 Chain **`-5.40 pp`（显著退化，`p=0.0022`）**。

2. **去掉导出门控后，`D3-CellReuse`（Arm C）是否仍然优于 `LAM_Base`（Arm A）？**
   **在表征、验证集、D6.1/D6.3 及 Non-BiB/Chain 上优于 `LAM_Base`，但在 Combination 整体（单种子）上受 BiB 拖累而持平：**
   - **离线验证集 `best_val_cross_mse10`**：Combo `C=0.02566` vs `A=0.02702`；Chain `C=0.01897` vs `A=0.02058`（均为四组最低）。
   - **Goal Chain 闭环**：`53.20% vs 50.20%`（`+3.00 pp`，CI `[-0.4, +6.5]`，McNemar `p=0.0983`，与 `D=52.70%` 基本持平）。但 `both_step1=655` 共同局上 `S2|S1` 差仅 `+0.46 pp`（`p=0.8806`，选择偏倚 `+5.27 pp`）。
   - **Combination 闭环**：整体 `38.70% vs 38.10%`（`+0.60 pp`，`p=0.7772`）。拆解后呈现强烈分化：**Non-BiB (700)** 上 `C − A = +5.57 pp`（`51.00% vs 45.43%`，`p=0.0146`）；**BiB (300)** 上 `C − A = -11.00 pp`（`10.00% vs 21.00%`，`p=8.8e-5`）。

3. **D3 的双流低冗余有多少来自导出门控？**
   **基本全部来自导出前景门控，而非 D3 预训练本身。**
   - **Phase 0E-KV 冗余比 `Δ_both / (Δ_op + Δ_ctx)`**：
     - Combination：`A=3.107 → B=1.227`（`-1.880`），`C=3.837 → D=0.964`（`-2.873`）
     - Goal Chain：`A=5.547 → B=1.575`（`-3.972`），`C=5.624 → D=1.404`（`-4.220`）
     - 无门控时，`D3-Off`（C）的双流冗余比反而略**高于** `LAM-Off`（A）。
   - **细胞级 `z_ctx`/`z_op` CKA（4 个中心格 / 8K 抽样格）**：
     - Combination：`A=0.7968 → B=0.0933`，`C=0.8905 → D=0.2482`
     - Goal Chain：`A=0.7952 → B=0.0619`，`C=0.8260 → D=0.1991`
   - 机制直接且清晰：导出门控将 `z_op` 在底部 24 个背景格压制到 `~0.04×` 而保持 `z_ctx` 不变，从而在统计和单支清零上强制制造了双流不对称（`KV_op_over_ctx` 在门控后从 `0.61–2.12` 骤降至 `0.08–0.19`）。

4. **Reuse 预训练与导出门控分别贡献多少，是否存在协同效应？**
   - **Combination（N=1,000）**：
     - `C − A` (无门控预训练)：`+0.60 pp`（`p=0.7772`）｜Non-BiB `+5.57 pp` (`p=0.0146`)，BiB `-11.00 pp` (`p=8.8e-5`)
     - `D − B` (同门控预训练)：`+4.50 pp`（`p=0.0093`）｜Non-BiB `+6.86 pp` (`p=0.0021`)，BiB `-1.00 pp` (`p=0.7838`)
     - `B − A` (LAM 门控)：`+2.00 pp`（`p=0.2422`）｜Non-BiB `+5.71 pp` (`p=0.0048`)，BiB `-6.67 pp` (`p=0.0245`)
     - `D − C` (D3 门控)：`+5.90 pp`（`p=0.0004`）｜Non-BiB `+7.00 pp` (`p=0.0009`)，BiB `+3.33 pp` (`p=0.2288`)
     - **`Interaction = (D−C)−(B−A)`**：`+3.90 pp`（CI `[-0.7, +8.6]`，50k 置换 `p=0.1085`）；在 `BiB` 上显著 `+10.00 pp`（`p=0.0112`），在 `Non-BiB` 上几乎可加（`+1.29 pp`，`p=0.6990`）。
   - **Goal Chain（N=1,000）**：
     - `C − A` (无门控预训练)：`+3.00 pp`（`p=0.0983`）
     - `D − B` (同门控预训练)：`+7.90 pp`（`p=0.000012`）
     - `B − A` (LAM 门控)：`-5.40 pp`（`p=0.0022`）
     - `D − C` (D3 门控)：`-0.50 pp`（`p=0.8147`）
     - **`Interaction = (D−C)−(B−A)`**：**`+4.90 pp`**（CI `[+0.3, +9.6]`，50k 置换 **`p=0.0467`**）
   - 两个 Benchmark 上交互项方向一致为正（`+3.90 pp`、`+4.90 pp`）：**D3 预训练显著提高了表征对导出前景门控的耐受性/适配度**（门控后 `z_op` eRank：D3 保留 `79.2 / 110.0`，LAM 坍缩至 `27.0 / 22.0`）。

5. **当前证据是否支持将 Cross-Demo Reuse 作为论文核心贡献？**
   - **支持“D3-CellReuse 整套预训练机制具有独立于导出门控的表征与控制价值”，但必须修正论文叙事并避免过度归因：**
     1. 论文不能再把“低 `z_ctx/z_op` CKA / 低双流冗余比”归因给 Cross-Demo Reuse 预训练——它本质上是导出前景门控的产物。
     2. 论文不能把 D3 的全部闭环增益归因给“纯跨示范监督（`L_reuse`）”本身——详见 Phase 0 差异核查，D3 与 `LAM_Base` 同时还存在 **`L_anchor`（梯度校准至 0.4517）**、**`L_reg`** 及 **Top-8 活跃格加权** 的差异。本次 2×2 分离的是 **D3 整套预训练机制** 与 **导出前景门控**，而非纯 `L_reuse` 单项（纯跨示范监督需结合历史 `D2 E38-B`、`D11-A` 讨论）。
     3. 更准确的核心叙事应为：**D3 预训练提供了更强的物理/阶段/目标定位表征（D6.1、D6.3、`GoalCellLift`、`val_mse` 一致领先），使 `z_op` 在导出前景门控下不致坍缩（eRank `2.9×–5.0×` 高于 gated LAM），两者在闭环控制中产生同向正协同（Combo `+3.9 pp`, Chain `+4.9 pp`），在 Non-BiB 上更是各自独立显著增益且近乎可加（`+5.6 ~ +7.0 pp`）。**
     4. 同时应诚实报告两个局限：Combination `BiB` 精细放置任务未获益（A 反而最高），且本次新增实验仅 `seed=42`（单种子 Combo 历史方差约 ±5–7 pp）。

---

## Phase 0：机制与代码核查

详情见 [phase0_audit.json](file:///data2/huangxiangyun/project/icl/exp_d/d12_1/outputs/phase0/phase0_audit.json)。

- **共有底座**：两者均从同一 `stage1_4000.pt`（4,000 步）继续训练 12,000 步至 16,000 步，同一 `D2SpatialBehaviorEncoder`（42,573,312 参数）、`seed=42`、`batch_size_global=256`、`lr=2e-4`、`wd=0.01`、`ema_decay=0.999`、冻结 Anchor E0 `sha256=7da3f4dfc0de06bb`、`target_y_rms=0.7252914905548096`。
- **预训练全部差异（`LAM_Base` vs `D3-CellReuse`）**：
  - `L_reuse`：LAM 关闭（`54.63M` 参数含未激活的 D2 chunk reuse 模块）；D3 开启 `D3CellReuseModule`（2D 去趋势跨位置全局路由 `K=16`、保留相机 ID、排除同轨迹、Top-8 活跃格 FiLM 未来预测、`0.80*L_soft + 0.40*L_top1 + 0.25*L_null + 0.05*L_bal`）。
  - `L_anchor`：LAM 关闭；D3 开启并经 `{4250, 5000, 8500}` 步梯度范数校准（`0.05 → 0.08844 → 0.4517`），作用于**未门控** `z_op`。
  - `L_reg`：LAM 关闭；D3 开启反坍缩正则，作用于**未门控** `b_curr`。
  - 导出门控：LAM 无；D3 在 `D3FrozenBehaviorEncoder` 中对导出 `z_op` 乘以基于下一块 `clip_fut` 的冻结 E0 软显著性门控。
- **D3 导出门控精确计算与边界处理**：
  - `safe_c = (arange(M)[:,None]*4 + arange(4)[None,:]).clamp_max(ln - 1)`
  - `safe_f = (base_c + 4).clamp_max(ln - 1)`（**末尾块钳位重复最后一帧 `ln-1`，不补零、不跳过**）
  - `tgt = (E0(clip_fut)[:,:,384:] - 0.5 * E0(static_twin(clip_fut))[:,:,384:]) / 0.7252914905548096`
  - `s_raw = ||tgt||_2` (fp32), `s_norm = s_raw / max(s_raw).clamp_min(1e-6)`
  - `top_idx = topk(s_raw, k=8, sorted=True)`, `gate = where(is_top, s_norm, 0.05 * s_norm)`
  - **作用范围**：仅 `z_op = z_op * gate.unsqueeze(-1)`；`z_ctx` **完全不改动**。

---

## Phase 1：缓存构建与逐元素一致性校验

详情见 [cache_parity_verification.json](file:///data2/huangxiangyun/project/icl/exp_d/d12_1/outputs/phase0/cache_parity_verification.json)（覆盖 Combo 1,539 + Chain 2,755 = **4,294 episodes / 62,583 chunks**，RTX 6000D）。

| 校验项 | 结果 |
|---|---|
| `anchor_e0` SHA256 一致性 | `7da3f4dfc0de06bb`（`stage1_4000` / `LAM` / `D3` 三者完全一致） |
| `A vs B` 门控前 `z_ctx` | **位级完全一致**（`torch.equal = True`；`B` 直接基于历史 `A` 缓存乘 E0 gate 构造） |
| `B vs D` Top-8 Active-Cell Mask | **62,583 / 62,583 chunks (100.0%)、2,002,656 cells (100.0%) 逐元素一致** |
| `C vs D` `z_ctx` 最大 / 平均绝对误差 | `0.0 / 0.0` |
| `C × gate` vs 历史 `D` `z_op` 最大绝对误差 / 余弦 | `0.0 / 1.0` |
| 在线编码 vs 缓存抽样 10 ep 最大平均误差 | B: `1.3e-5`, C: `0.0` |
| `z_op` 前景/背景范数比（`bot24 / top8`） | A `0.991` / B `0.0419` / C `0.9301` / D `0.0394` |
| 门控均值（内部 58,289 块 vs 末尾 4,294 块） | 内部 `top8=0.9003, bot24=0.0376`；末尾 `top8=0.9891, bot24=0.0470` |

---

## Phase 2：下游训练与闭环主结果（`seed=42`, `N=1,000`）

完整表格见 [closed_loop_4arm.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12_1/outputs/tables/closed_loop_4arm.csv)、[causal_contrasts.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12_1/outputs/tables/causal_contrasts.csv)、[combo_subgroup_contrasts.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12_1/outputs/tables/combo_subgroup_contrasts.csv)。

### 2.1 下游验证集 Gate 2（4/4 全部通过）

| Arm | 组合 | Combo `val_cross_mse10` | Combo Sink / Best Step | Chain `val_cross_mse10` | Chain Sink / Best Step |
|---|---|---:|---:|---:|---:|
| A | `LAM-Off` | `0.02702` | `0.0021` @20k | `0.02058` | `0.0029` @26.8k |
| B | `LAM-On` | `0.02651` | `0.0018` @18k | `0.01972` | `0.0036` @32.2k |
| C | `D3-Off` | **`0.02566`** | `0.0017` @20k | **`0.01897`** | `0.0041` @26.8k |
| D | `D3-On` | `0.02577` | `0.0012` @16k | `0.01941` | `0.0028` @24.1k |

### 2.2 Combination 闭环结果（`N=1,000` Default+Shifted，`CF/NoDemo N=200`）

| Arm | 组合 | SR | Default / Shifted | BiB (300) | Non-BiB (700) | Clean Grasp | Post-Grasp | wb / wp / ng | CF / NoDemo |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | `LAM-Off` | `38.10%` | `36.6% / 39.6%` | **`21.00%`** | `45.43%` | `88.2%` | `43.20%` | `17 / 501 / 101` | `1.5% / 0.0%` |
| B | `LAM-On` | `40.10%` | `38.8% / 41.4%` | `14.33%` | `51.14%` | `91.6%` | `43.78%` | `10 / 515 / 74` | `0.5% / 0.0%` |
| C | `D3-Off` | `38.70%` | `38.8% / 38.6%` | `10.00%` | `51.00%` | **`94.8%`** | `40.82%` | `11 / 561 / 41` | `0.0% / 0.0%` |
| D | `D3-On` | **`44.60%`** | `48.2% / 41.0%` | `13.33%` | **`58.00%`** | `93.1%` | **`47.91%`** | `14 / 485 / 55` | `1.0% / 0.0%` |

### 2.3 Goal Chain 闭环结果（`N=1,000` Default+Shifted，`CF N=500`, `NoDemo N=200`）

| Arm | 组合 | SR (DFR) | Default / Shifted | Step1 | Raw S2\|S1 | s1_to / s1_reg / g_nosg / ng | CF DFR / Orig | NoDemo |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | `LAM-Off` | `50.20%` | `51.0% / 49.4%` | **`79.0%`** | `63.54%` | `253 / 35 / 199 / 11` | `50.8% / 0.0%` | `0.0%` |
| B | `LAM-On` | `44.80%` | `45.4% / 44.2%` | `74.3%` | `60.30%` | `254 / 37 / 248 / 9` | `41.8% / 0.0%` | `0.0%` |
| C | `D3-Off` | **`53.20%`** | `50.6% / 55.8%` | `76.8%` | **`69.27%`** | `205 / 29 / 218 / 14` | `53.0% / 0.0%` | `0.0%` |
| D | `D3-On` | `52.70%` | `53.4% / 52.0%` | `76.7%` | `68.71%` | `206 / 30 / 227 / 6` | **`53.8% / 0.0%`** | `0.0%` |

**`both_step1` 配对拆解（Goal Chain）**：
- `C vs A`：`both_s1=655`，原始 `S2|S1` 差 `+5.73 pp`，共同局配对差 `+0.46 pp`（CI `[-3.51, +4.43]`, `p=0.8806`），选择偏倚 `+5.27 pp`
- `D vs B`：`both_s1=599`，原始 `S2|S1` 差 `+8.41 pp`，共同局配对差 `+2.34 pp`（CI `[-1.67, +6.34]`, `p=0.2885`），选择偏倚 `+6.07 pp`
- `B vs A`：`both_s1=635`，原始 `S2|S1` 差 `-3.25 pp`，共同局配对差 **`-4.57 pp`**（CI `[-8.35, -0.79]`, **`p=0.0270`**），选择偏倚 `+1.32 pp`
- `D vs C`：`both_s1=631`，原始 `S2|S1` 差 `-0.56 pp`，共同局配对差 `-1.74 pp`（CI `[-5.71, +2.06]`, `p=0.4096`），选择偏倚 `+1.18 pp`

---

## Phase 3：表征、物理探针、双流贡献与条件读取诊断

详情见 [repr_stats_4arm.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12_1/outputs/tables/repr_stats_4arm.csv)、[phase0e_kv_4arm.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12_1/outputs/tables/phase0e_kv_4arm.csv)、[phase0f_4arm.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12_1/outputs/tables/phase0f_4arm.csv) 及 `diagnostics/{d61,d63}/`。

### 3.1 表征几何与双流耦合（`repr_stats`）

| Benchmark | Arm | `z_op` eRank (cell) | `z_op` std | `CKA` pool / c4 / all32 | `R² c4` `c→o / o→c` |
|---|---|---:|---:|---:|---:|
| Combination | A (`LAM-Off`) | `124.95 (80.76)` | `0.6590` | `0.8674 / 0.7968 / 0.7377` | `0.8355 / 0.7936` |
| Combination | B (`LAM-On`) | `26.97 (16.55)` | `0.3450` | `0.7468 / 0.0933 / 0.0766` | `0.2531 / 0.2387` |
| Combination | C (`D3-Off`) | `114.05 (52.86)` | `0.7277` | `0.9432 / 0.8905 / 0.8428` | `0.9031 / 0.9146` |
| Combination | D (`D3-On`) | `79.22 (27.41)` | `0.3762` | `0.8386 / 0.2482 / 0.2061` | `0.4104 / 0.3155` |
| Goal Chain | A (`LAM-Off`) | `122.41 (78.91)` | `0.6442` | `0.8575 / 0.7952 / 0.7232` | `0.8385 / 0.8062` |
| Goal Chain | B (`LAM-On`) | `22.04 (14.12)` | `0.3413` | `0.7757 / 0.0619 / 0.0706` | `0.2178 / 0.2350` |
| Goal Chain | C (`D3-Off`) | `148.12 (68.55)` | `0.7474` | `0.9085 / 0.8260 / 0.7975` | `0.8737 / 0.9023` |
| Goal Chain | D (`D3-On`) | `109.95 (36.67)` | `0.3866` | `0.8340 / 0.1991 / 0.2021` | `0.3501 / 0.2941` |

### 3.2 D6.1 物理探针与 D6.3 阶段切换（Combination）

| Arm | `z_op` CL_all8 | `z_op` UT_all8 | `z_op` BiB_dxy_mae | `z_op` RelRes | `z_op` PairDiff | `full` UT_all8 | `z_op` SwitchScore | `z_op` Flip%(rob) | `z_op` ss_w% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A (`LAM-Off`) | `0.8387` | `0.5373` | `0.4764` | `0.3058` | `0.2658` | `0.5641` | `0.9468` | `82.0%` | `62.16%` |
| B (`LAM-On`) | `0.7923` | `0.5502` | `0.6264` | `0.1038` | `-0.0175` | `0.5916` | `0.5875` | `65.2%` | `63.96%` |
| C (`D3-Off`) | **`0.8743`** | **`0.6533`** | **`0.4631`** | **`0.3431`** | **`0.3393`** | `0.6680` | **`1.1384`** | **`84.8%`** | **`76.45%`** |
| D (`D3-On`) | `0.8290` | `0.6318` | `0.5650` | `0.0975` | `0.0420` | **`0.6767`** | `0.7292` | `72.2%` | `73.94%` |

*（`z_ctx` 位级一致性复核：D6.1 与 D6.3 上 `A == B` 且 `C == D` 精确到 4 位小数。）*

### 3.3 Phase 0E-KV 双流独立贡献与冗余比

| Benchmark | Arm | E0 MSE10 | `Δz_op` | `Δz_ctx` | `Δboth` | 冗余比 `KV` | `Δop/Δctx` | `K_only` 冗余比 | `ΔNoDemo` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Combination | A (`LAM-Off`) | `0.02701` | `+0.00280` | `+0.00461` | `+0.02302` | `3.107` | `0.607` | `4.671` | `+0.05024` |
| Combination | B (`LAM-On`) | `0.02651` | `+0.00284` | `+0.01467` | `+0.02148` | `1.227` | `0.194` | `1.330` | `+0.05545` |
| Combination | C (`D3-Off`) | `0.02574` | `+0.00495` | `+0.00234` | `+0.02797` | `3.837` | `2.115` | `8.092` | `+0.05464` |
| Combination | D (`D3-On`) | `0.02576` | `+0.00323` | `+0.02742` | `+0.02955` | **`0.964`** | `0.118` | `1.229` | **`+0.06255`** |
| Goal Chain | A (`LAM-Off`) | `0.02061` | `+0.00236` | `+0.00223` | `+0.02546` | `5.547` | `1.058` | `4.888` | `+0.03419` |
| Goal Chain | B (`LAM-On`) | `0.01972` | `+0.00190` | `+0.01265` | `+0.02291` | `1.575` | `0.150` | `1.296` | `+0.02772` |
| Goal Chain | C (`D3-Off`) | `0.01899` | `+0.00332` | `+0.00179` | `+0.02874` | `5.624` | `1.855` | `6.689` | `+0.03785` |
| Goal Chain | D (`D3-On`) | `0.01942` | `+0.00127` | `+0.01669` | `+0.02522` | **`1.404`** | `0.076` | `1.357` | **`+0.04718`** |

### 3.4 Phase 0F 条件读取与示范依赖度

| Benchmark | Arm | `C1` MSE10 | `StgLift` | `GoalCellLift` | `B_C23_sym` Top-1 | `C4/C1` | `CF cos` | `C8 − C1` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Combination | A (`LAM-Off`) | `0.02701` | `1.2239` | `0.8717` | `54.69%` | `1.995` | `0.2814` | `0.05024` |
| Combination | B (`LAM-On`) | `0.02651` | `1.1297` | `0.8562` | `57.62%` | `1.972` | `0.2831` | `0.05545` |
| Combination | C (`D3-Off`) | `0.02574` | `1.1503` | `0.9983` | `51.42%` | `2.109` | `0.2907` | `0.05465` |
| Combination | D (`D3-On`) | `0.02576` | `1.2202` | **`1.0982`** | **`59.38%`** | `2.123` | `0.2874` | **`0.06255`** |
| Goal Chain | A (`LAM-Off`) | `0.02061` | `1.1412` | — | `56.49%` | `2.236` | `0.2820` | `0.03419` |
| Goal Chain | B (`LAM-On`) | `0.01972` | `1.0919` | — | `51.95%` | `2.309` | `0.2782` | `0.02772` |
| Goal Chain | C (`D3-Off`) | `0.01899` | **`1.2050`** | — | `52.88%` | **`2.534`** | **`0.2984`** | `0.03785` |
| Goal Chain | D (`D3-On`) | `0.01942` | `1.1729` | — | **`58.40%`** | `2.224` | `0.2855` | **`0.04718`** |

---

## Phase 4：核心因果对照总结

| Benchmark | 对照 | 差值 (pp) | 95% Bootstrap CI | p 值（检验） | BH-FDR q |
|---|---|---:|---:|---:|---:|
| Combination | `C − A`（无门控预训练） | `+0.60` | `[-2.9, +4.1]` | `0.7772` (McNemar) | `0.8147` |
| Combination | **`D − B`（同门控预训练，核心）** | **`+4.50`** | **`[+1.2, +7.8]`** | **`0.0093` (McNemar)** | **`0.0186`** |
| Combination | `B − A`（LAM 门控） | `+2.00` | `[-1.2, +5.1]` | `0.2422` (McNemar) | `0.3229` |
| Combination | `D − C`（D3 门控） | **`+5.90`** | **`[+2.7, +9.1]`** | **`0.0004` (McNemar)** | **`0.0015`** |
| Combination | `Interaction = (D−C)−(B−A)` | `+3.90` | `[-0.7, +8.6]` | `0.1085` (50k perm) | — |
| Goal Chain | `C − A`（无门控预训练） | `+3.00` | `[-0.4, +6.5]` | `0.0983` (McNemar) | `0.1573` |
| Goal Chain | **`D − B`（同门控预训练，核心）** | **`+7.90`** | **`[+4.4, +11.4]`** | **`0.000012` (McNemar)** | **`0.000096`** |
| Goal Chain | `B − A`（LAM 门控） | **`-5.40`** | **`[-8.7, -2.1]`** | **`0.0022` (McNemar)** | **`0.0060`** |
| Goal Chain | `D − C`（D3 门控） | `-0.50` | `[-3.8, +2.9]` | `0.8147` (McNemar) | `0.8147` |
| Goal Chain | **`Interaction = (D−C)−(B−A)`** | **`+4.90`** | **`[+0.3, +9.6]`** | **`0.0467` (50k perm)** | — |

**Combination 子集拆解（BiB 300 vs Non-BiB 700）**：
- **Non-BiB (700)**：四项主效应全部显著且近乎可加——`C−A=+5.57 pp` (`p=0.0146`)、`D−B=+6.86 pp` (`p=0.0021`)、`B−A=+5.71 pp` (`p=0.0048`)、`D−C=+7.00 pp` (`p=0.0009`)、`Interaction=+1.29 pp` (`p=0.6990`)。
- **BiB (300)**：`C−A=-11.00 pp` (`p=8.8e-5`)、`B−A=-6.67 pp` (`p=0.0245`)、`D−B=-1.00 pp` (`p=0.7838`)、`D−C=+3.33 pp` (`p=0.2288`)、`Interaction=+10.00 pp` (`p=0.0112`)。

---

## 产物索引

- 主汇总：[d12_1_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d12_1/outputs/d12_1_summary.json)
- 表格：[closed_loop_4arm.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12_1/outputs/tables/closed_loop_4arm.csv) · [causal_contrasts.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12_1/outputs/tables/causal_contrasts.csv) · [combo_subgroup_contrasts.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12_1/outputs/tables/combo_subgroup_contrasts.csv) · [repr_stats_4arm.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12_1/outputs/tables/repr_stats_4arm.csv) · [phase0e_kv_4arm.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12_1/outputs/tables/phase0e_kv_4arm.csv) · [phase0f_4arm.csv](file:///data2/huangxiangyun/project/icl/exp_d/d12_1/outputs/tables/phase0f_4arm.csv)
- 缓存与策略：`exp_d/d12_1/outputs/{caches,policies,eval}/{arm_b_lam_gated,arm_c_d3_ungated}/`
- 诊断：`exp_d/d12_1/outputs/diagnostics/{repr_stats,d61,d63,phase0e_kv,phase0f}/`
