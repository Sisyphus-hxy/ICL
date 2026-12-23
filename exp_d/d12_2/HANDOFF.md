# D12.2 — Minimal NoReuse Ablation 打包与续跑说明

## 当前状态（已停止两路下游训练，随时可续跑）

| 阶段 | 状态 | 产物 |
| --- | --- | --- |
| Phase 0 审计 | ✅ 完成 | `outputs/phase0/phase0_audit.json` |
| Phase 1 预训练 (`4K -> 16K`, `B=256`, `seed=42`) | ✅ 完成 (`2585s`) | `outputs/pretrain/d12_2_noreuse/seed42/{encoder_ema.pt,config.json,metrics.json,step_log.jsonl,latest_full.pt}` |
| Phase 2a 双版本导出 + D3-E0 掩码校验 | ✅ 完成 (`299s`) | `outputs/caches/d12_2_noreuse/chunk_cache_{ungated,gated}_32x768.pt`、`outputs/phase0/{d3_e0_gates_all.pt,cache_parity_verification.json}` |
| Phase 2b 表征/D6.1/D6.3/前景格探针 | ✅ 完成 | `outputs/diagnostics/{repr_stats,d61,d63,cell_region}/` |
| Phase 3a/3b 下游策略训练 (Combo / Chain) | ⏸ 已按指令停止 | 半程权重已移至 `outputs/logs/stopped_partial_policies/`（Combo @6K, Chain @1.5K），续跑将从头按完整预算训练 |
| Phase 3c/3d 闭环评测 (`N=1000+CF+NoDemo`) | ⏳ 待跑 | 由 `resume_d12_2.sh` 自动执行 |
| Phase 3e `0E-KV` / `0F` + Phase 4 归因汇总 | ⏳ 待跑 | 由 `resume_d12_2.sh post` / `all` 自动执行 |

## 已产出的关键 Phase 1–2 结果

- **预训练 `@16K`**：`z_op eRank_tok=158.3`, `std=0.6844`, `aniso=0.4161`（对照 D3：`152.37 / 0.7452 / 0.2733`；LAM：`137.74 / 0.6550 / 0.5443`）；`GradDecomp @16K`: `lam=0.0804, anc=0.0520, reg=0.0001, reu=0.0`。
- **门控掩码校验（62,583 chunks / 2,002,656 cells）**：`D3-On` 与 `LAM-On` 均与本次 Blackwell 导出门控在 `2,001,794 / 2,002,656` 格（**`99.957%`**）和 `62,152 / 62,583` chunks（**`99.311%`**）一致，仅相同 862 格（431 处 rank-8/9 边界平局，`0.043%`）因跨卡 `bf16` 归约误差互换。`NoReuse-Off vs On` `z_ctx` 位级完全一致，`bot24/top8`: `0.958 -> 0.0406`。
- **门控后 `z_op` eRank**：
  - Combination：`LAM-On 27.0` → `NoReuse-On 54.1` → `D3-On 79.2`
  - Goal Chain：`LAM-On 22.0` → `NoReuse-On 68.7` → `D3-On 110.0`
- **D6.1 物理探针**：
  - `z_op` 未门控 `UT_all8` R²：`0.5373` → `0.5982` → `0.6533`；`BiB_dxy MAE`: `1.8840` → `1.7104` → `1.3981`；`RelRes`: `0.3058` → `0.3129` → `0.3431`
  - `full` 门控 `UT_all8` R²：`0.5916` → `0.6492` → `0.6767`
- **D6.3 阶段切换（门控 `z_op bal3_all test`）**：`SwitchScore`: `0.5875` → `0.6694` → `0.7292`；`Flip%(rob)`: `65.2%` → `70.0%` → `72.2%`。
- **Top-8 vs 非活跃格物理探针（未门控 `mean_pool UT_all8`）**：
  - `LAM_Base`：`top8=0.4347`, `rand8_in=0.4241`, `bot24=0.4329`（gap `+0.0106`）
  - `D12.2-NoReuse`：`top8=0.4924`, `rand8_in=0.4340`, `bot24=0.4818`（gap `+0.0584`）
  - `D3-CellReuse`：`top8=0.5397`, `rand8_in=0.4810`, `bot24=0.5475`（gap `+0.0587`）
  - 门控后 `mean_pool top8`：`LAM-On 0.4272` → `NoReuse-On 0.4887` → `D3-On 0.5347`。

## 远端续跑命令

```bash
cd /data4/buaahuangxiangyun/project/icl

# 单卡串行跑完全部（Phase 3 训练+评测 + 0E/0F + Phase 4 汇总）
bash exp_d/d12_2/scripts/resume_d12_2.sh all <GPU_UUID或编号> <EGL_ID> 16

# 或双卡并行
bash exp_d/d12_2/scripts/resume_d12_2.sh combo <GPU_A> <EGL_A> 16   # 终端 1
bash exp_d/d12_2/scripts/resume_d12_2.sh chain <GPU_B> <EGL_B> 16   # 终端 2
# 两边完成后执行：
bash exp_d/d12_2/scripts/resume_d12_2.sh post  <GPU_A> <EGL_A> 16
```

> 注：远端机器需具备已有的 D2/D3/D12.1 历史目录（`exp_d/d2/outputs/`、`exp_d/d3/outputs/`、`exp_d/d12_1/outputs/`）及 `caches/dinov2_reg_b14_s4_p4x4_liberogen` / `bpp/env/bpp-sm120` 才能直接运行 Phase 3–4；`resume_d12_2.sh` 会自动定位当前 `REPO_ROOT`。
