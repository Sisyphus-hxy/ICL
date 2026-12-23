永远不要用agents，只由你自己完成任务

通过slurm提交任务，单卡，最长时间1天，使用人多的时候尽量减小总时长和gpu来“插队”

# 实验输出目录规范

`bpp/experiments/**` 下所有脚本产出一律按层级目录组织，禁止把实验参数全部编码进
超长文件名。参考实现：`procedural_constraints/data/{minimal,zero_shot,c0_baseline}`。

## 结构

```
<output_root>/
  <task>/                              # 实验任务/条件名，一层一个维度
    <task级汇总图>.png                  # 跨 layout/seed 的汇总图放任务层
    layout_XX/                         # 实验条件文件夹（布局、材质等逐层嵌套）
      seedY/                           # seed 作为子文件夹；无 seed 维度则省略
        <procedure>.{hdf5,mp4}         # 文件名只用 procedure/角色，参数全在路径里
        <procedure>_trajectory.csv
        <procedure>_contacts.json
        <procedure>_statistics.csv
        pair.png                       # 同层成对对比图，统一叫 pair.png
        teacher_forced.{csv,npz}
  # 顶层只放整个实验的汇总与元数据：
  invocation.json  model_loading.json  *_summary.{csv,json}  REPORT.md
  statistics.csv   manifest.json       config.json           initial_state.npz
  scene.xml        *_validation.json   rollout_results.csv   stage_results.csv
```

## 命名规则

- 目录即参数：task、layout、seed、procedure 等维度逐层做文件夹；
  叶子文件名只保留角色（`narrow` / `wide` / `normal` / `gentle` / `original`），
  不再出现 `rollout_<task>_query.._source.._<proc>_seed..` 这类全参数拼接名。
- 同一 leaf 目录内的一组产物共享前缀 + 固定后缀：
  `<name>.hdf5`、`<name>.mp4`、`<name>_trajectory.csv`、`<name>_contacts.json`、
  `<name>_statistics.csv`。
- 汇总表/元数据/hdf5 attrs 里的 `name` 字段 = 相对路径（不含扩展名），如
  `obstacle_clearance/layout_00/seed0/narrow`。这样 `output / f"{name}_trajectory.csv"`
  直接命中文件，行记录自定位；同时保证 `name` 在表里唯一。
- 画图、读轨迹等按行定位文件时，一律从 `name` 或 (task_id, layout_id, seed,
  procedure_id) 列重建路径，不要再拼平铺文件名。
- Recorder/落盘类约定接收 `(叶子目录, 文件前缀)`；目录由 `mkdir(parents=True, exist_ok=True)` 创建，调用方不手工拼路径。

## 迁移既有输出

- 文件按旧文件名解析（regex）移动到对应层级；顶层汇总文件原位不动。
- 同步更新 CSV 的 `name` 列、hdf5 `attrs["name"]`、validation/report JSON 里
  的 `name` 字段为新相对路径，否则 analyze/plot 阶段按 `name` 找文件会失配。
- 改完跑一次 `py_compile` + 路径命中自检（按新规则重建路径，确认文件存在）。

## 待整理

- `bpp/experiments/procedural_demos/outputs/`：仍是平铺长命名
  （`obstacle_l{N}_{material}_s{seed}_{procedure}.*`、`cup_layout{N}_{state}_{proc}.*`、
  `vis_*.png`、`traj_*.png`、`manifest.csv`），应按本规范改为
  `<task>/<condition>/<seed>/<procedure>.*` 结构并同步修改其生成脚本。
