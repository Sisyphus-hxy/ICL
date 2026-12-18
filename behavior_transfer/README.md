# ICL Behavior Transfer

数据根目录为 `datasets/behavior_transfer/`。从仓库根目录运行以下命令。构建和验收使用本地 CPU，依赖来自 ContextFlow 的 Python 3.11 环境。

```bash
ContextFlow/.venv/bin/python -m behavior_transfer.build --workers 8
ContextFlow/.venv/bin/python -m behavior_transfer.validate --workers 8
ContextFlow/.venv/bin/python -m behavior_transfer.report
ContextFlow/.venv/bin/python -m behavior_transfer.preview
```

## 文件与输入来源

| 文件 | 内容 |
|---|---|
| `tasks.json` | E1 任务、split、指令、BDDL、生成器步骤和测试 donor/query 角色 |
| `episodes.json` | 可审计的 episode 总索引，含源文件、成功依据、相机、频率、对象名、几何与 procedure 来源、排除原因 |
| `episodes/<benchmark>/<suite>/<task>/` | episode HDF5 及任务索引。以总索引的 `path` 定位当前主数据流 |
| `pairs.csv` | 通过训练隔离检查的 RGB 候选有序对及 E1 固定测试对，含双方 ID、procedure 判定和布局距离 |
| `roles/` | Dataset 实际使用的角色索引。测试 query 索引只保存定位当前观测所需的字段 |
| `statistics.json`、`task_statistics.csv` | 各 benchmark、split 和任务的示范数、正对、procedure 覆盖及布局分位数 |
| `missing_rgb.json` | BPP 缺失的完整源，每项含目标路径、固定 revision、URL、字节数及本地状态记录编号 |
| `checks/` | 真实 RGB、正对样例、布局分布和验收结果 |

**ContextFlow** 使用四个 suite 的 physical-intelligence/libero Parquet。每条记录包含两个相机的逐帧图像字节、8 维状态、7 维动作和来源时间戳。上游生成流程筛除了失败示范，发布 provenance 与 E1 本地回放通过分别记录。[LeRobot 转换脚本](../openpi/examples/libero/convert_libero_data_to_lerobot.py) · [上游成功筛选与去除 no-op 的实现](https://github.com/openvla/openvla/blob/main/experiments/robot/libero/regenerate_libero_dataset.py)

本地另有四套任务中部分 stock LIBERO HDF5。按完整动作序列匹配 OpenVLA 的 no-op 过滤规则，命中同一人类演示时计为一个 episode。训练侧优先采用此原始 HDF5 的同步 RGB 和实测几何，`lerobot_view` 保留完整 256px 发布版和独立时间轴。额外的 stock 记录按文件的终点 done/reward 纳入。测试侧始终使用 E1 指定的 LeRobot donor/query。对只有 LeRobot 视频与 E1 回放的记录，世界物体轨迹带有回放 provenance 和覆盖掩码；发布版末尾超过成功回放长度时填 NaN。没有可靠来源时，物体位姿字段缺省。

**BPP** 使用原始 HDF5 的成功 episode，逐条检查 terminal done 与 reward。生成任务带有配套 BDDL 和生成器的 execution_steps。清单中的文件若以原版任务名存在，本地副本必须通过发布清单的 SHA-256 才作为该文件使用。其余 E1 缓存仍保留可用的 EEF、动作、夹爪和初始几何。RGB 读取器仅索引有图像的 episode。原始 HDF5 经 external link 只读访问，源文件需要保留在记录的位置。

## 配对与隔离

任务身份采用 benchmark、suite 和 E1 任务条目的组合。训练正对要求两个有 RGB 的成功 episode 属于同一任务，具备同一物体级操作步骤，且具名物体初态有差异。平移阈值取 E1 的 0.1 mm，旋转阈值为 0.001 rad；任一具名物体超过其一即判为不同布局。距离统计为同名物体初态位置差的最大值，以及单位四元数的最大夹角，包含固定物体。每对内部的两条轨迹保持各自的长度和时间轴。

生成型 LIBERO-Gen 记录采用生成器执行步骤和源成功标志。人类示范以 BDDL 和轨迹中可检查的抓取、抬起、抽屉或炉钮运动为依据。两件物体的搬运还须确定实际先后顺序。CF 的回放支持抓取标注时，回放与原始 EEF 的第 95 百分位位置差须在 25 mm 内。这里的 procedure 粒度是物体、操作及顺序，路径风格和精细手势没有逐条人工标签。未能确认时保留候选行的 `layout` 与 `procedure_match`，仅 `status=positive` 可进入训练对。

两个官方 E1 manifest 的任务角色、显式排除项、48/120 个固定测试对原样复用。为共享 Encoder，训练索引额外排除与任一 benchmark 测试任务同义的任务、以该留出任务为动作或抓取参考的生成项，以及命中留出动作或初态几何的记录。文件仍留在审计索引内。测试对按 E1 顺序和角色选择，加载器使用全部固定测试对，独立于 query 的事后 procedure 判定。

## 动作与时间

统一动作为原控制器的七维 OSC delta command，次序是平移三维、轴角旋转三维和夹爪。保留原控制量及尺度，正夹爪命令代表闭合；原始 Cartesian 坐标留在各自的仿真坐标系。统一 `proprio` 为位置、轴角和两个指爪位置，`eef_pose` 与 `object_poses` 为 xyz 加 xyzw 四元数。原生 joint states、控制器参数、MJCF 和原始动作可从源 HDF5 读取。相机外参以来源的约定记录，MJCF 相机四元数为 wxyz。CF Parquet 的相机配置来自对应环境定义，逐 episode 标定缺省。主视角是 agentview，`camera="wrist"` 切换到腕部。

每条记录保持完整原始帧。默认 64 帧索引为 `round(linspace(0,T-1,64))`，首尾固定；短于 64 帧时重复邻近帧及其原时间戳。训练可在每个内部位置的时间区间内改变偏移。LeRobot 使用原 10 fps 时间戳，模拟控制器为 20 Hz；BPP 和 stock HDF5 使用记录的仿真时钟。E1 状态缓存只有按 20 Hz 推导的相对时间。原版 HDF5 的动作和图像经常相差一个控制步；构建时比对每条 episode 的原始关节状态。若图像记录在执行动作之后，当前帧 t 的训练监督取原动作 t+1，末帧只作为观测保存。

## 使用 Dataset

```python
from behavior_transfer.dataset import BehaviorPairs, EpisodeClips, dataloader, vjepa_input

train = BehaviorPairs(split="train", initial_geometry=True, oracle_supervision=True)
train.set_epoch(3)
batch = next(iter(dataloader(train, batch_size=2)))
video = vjepa_input(batch["inputs"]["demo_rgb"])  # B,3,64,384,384
actions = batch["targets"]["action"]              # B,7

test = BehaviorPairs(split="test")                # 默认当前帧 t=0
current = test.at(0, t=7)["inputs"]               # demo RGB/时间戳和当前 query RGB/proprio
```

`initial_geometry=True` 允许读取 query 初态具名物体几何。训练的 `targets.oracle_geometry` 带 `names, poses, valid`，补齐的对象槽、缺失记录和与发布视频近似匹配的 CF 回放均屏蔽。模型侧监督须使用 `valid`。测试读取 query 单帧，图像和 proprio 之外仅可显式启用初态几何。离线审计用的任务、成功和 procedure 信息保存在总清单。

`EpisodeClips` 按 episode 而非 pair 枚举可用 RGB。可通过 `prefer_lerobot=True` 访问 CF 原发布视图。离线特征可由后续冻结 encoder 计算，每组采样索引、源视图、相机、图像预处理和 encoder 配置分别缓存。示例中的 `features` 是调用方的冻结模型输出。

```python
from behavior_transfer.dataset import EpisodeClips, BehaviorPairs, save_feature
clips = EpisodeClips(split="train")
episode_id = clips.ids[0]
clip = clips.read(episode_id, phase=0.5)
signature = {"checkpoint_sha256": checkpoint_sha256, "layer": layer, "pool": pooling,
             "normalization": "ImageNet", "encoder": "V-JEPA-2.1-ViT-B-384"}
path = clips.cache_path(cache_dir, episode_id, clip["indices"], signature)
save_feature(path, features)
# 为需要的各个 episode 写完缓存后
pairs = BehaviorPairs(feature_cache=cache_dir, encoder_signature=signature)
```

默认缓存读取固定 64 帧。有限偏移库可通过 `sampling_phases=(0.125,0.5,0.875)` 配置，并用同一组 phase 逐 episode 预计算。图像接口返回 TCHW uint8，`vjepa_input` 生成归一化模型输入。当前构建产物为数据、索引和验收结果。
