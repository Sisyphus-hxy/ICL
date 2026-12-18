# V-JEPA 2.1 Frozen Representation Probe

判断官方 V-JEPA 2.1 ViT-B 的冻结特征是否保留了可用于 Robot In-Context
Learning 的行为信息（执行阶段对齐 / 行为区分 / 布局鲁棒性）。
不训练、不微调任何模型；特征一次编码后缓存复用。

## 模型

- `checkpoints/vjepa2_1_vitb_dist_vitG_384.pt`：官方 checkpoint
  （`https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt`，
  ViT-B/16 @384、fpc64、ViT-G 蒸馏，`ema_encoder`）。
- 代码：`third_party/vjepa2`（facebookresearch/vjepa2 克隆），encoder 按
  `src/hub/backbones.py::vjepa2_1_vit_base_384` 的原配方构建；因该文件内置
  的 `VJEPA_BASE_URL` 是 localhost 占位，改为直接加载本地 .pt（与官方
  `torch.hub` 路径等效，`load_state_dict(strict=True)`）。

## 数据

| 组 | 来源 | 用途 |
| --- | --- | --- |
| `libero_spatial` ×10 task ×24 ep | `bpp/datasets/libero` hdf5 | 时序对齐（eef-DTW 伪 GT）、布局鲁棒性（init_state 物体位姿） |
| `libero_spatial_selected_combinations_view` ×10 task ×24 ep | 同上（LIBERO-Gen，含 per-demo `seed`） | 同上 |
| `obstacle`/`cup` 源 demo ×20 | `bpp/experiments/procedural_demos/outputs` mp4+traj csv | 行为区分（narrow/wide、normal/gentle）、语义相位对齐 |
| `cross_obstacle`/`cross_obstacle_grasped`/`cross_cup` rollout ×120 | 同上 | 行为区分（material×procedure 交叉去混杂）、相位对齐 |

注意：hdf5 `agentview_rgb` 按 OpenGL 底左原点存储，已 flipud；
mp4 256×128 中心裁剪 128×128；统一双线性 resize 到 384，
ImageNet mean/std（0–255 尺度，同官方 transform）。

## 特征（每 episode 一个 npz，`outputs/features/<name>.npz`）

| key | shape | 含义 |
| --- | --- | --- |
| `pooled` | (n_tub,768) | tubelet 内 24×24 patch 均值 —— global pooled embedding |
| `patch` | (n_tub,36,768) | 6×6 池化 token 网格 —— spatial patch tokens |
| `px` | (n_tub,768) | 16×16 RGB 像素基线（非 JEPA） |
| `eef` | (T,3) | 末端位置（伪 GT/传感器基线，非 JEPA） |
| `phase` | (n_tub,) | procedural 语义相位（grasp/transport/place） |
| `init_obj_xyz` | (n_obj,3) | states[0] free-joint 物体位姿（layout 距离） |

时序聚合变体在 eval 端由 `pooled` 派生：`smooth`（±2 tubelet 均值）、
`clip_embed`（mean‖std）、`tprofile`（10 个归一化时间 bin，时长不变量）。

## 实验与对照

1. **temporal_alignment**：跨 demo 帧检索。
   procedural 用语义相位命中率，libero 用 eef-DTW 伪 GT 的 ±2/±5 tub
   命中率和归一化相位误差。对照：`px` 像素、`normtime` 匀速先验、
   `episodevec`（整段单向量广播，度量"只靠全局外观"的捷径上限）、
   `eef` 本体感受基线。
2. **behavior_discrimination**：clip 嵌入（mean / meanstd / tprofile）做
   LOSO 最近邻、同叶负样本 LOSO、时长匹配 LOSO、跨 layout 3NN，
   及 triplet（同行为异布局 vs 同布局异行为）；`duration.csv` 报告纯时长
   基线以暴露时长捷径。
3. **layout_robustness**：同相位特征距离 vs init 物体位姿距离的
   Spearman；按 layout 距离分位的 same-phase/diff-phase 对比；
   clip 级任务聚类 sanity。

## 复现

```bash
bash vjepa_probe/run_all.sh 6          # 6 = 物理 GPU1(A6000) 的 CUDA id
```

分步：`extract_features.py` → `eval_temporal.py` → `eval_behavior.py`
→ `eval_layout.py` → `report.py`（汇总 `outputs/REPORT.md`）。
`extract_features.py` 跳过已存在的 npz，可安全重跑。

## 已知边界

- 评测只做 representation probe，不接 action policy。
- LIBERO 的"GT"是 eef-DTW 伪标签：同任务内合理，但会把与 EEF 无关的
  阶段差异判为错。procedural 的 phase 才是语义级 GT。
- `obstacle`/`cup` 源 demo 中 material 与 procedure 混杂
  （plastic↔narrow, glass↔wide）；结论以 cross_* 交叉数据为准。
"""
