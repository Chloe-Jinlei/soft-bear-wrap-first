# 复核与独立复算

使用 [dd713fe](https://github.com/Chloe-Jinlei/soft-bear-wrap-first/tree/dd713fe8cdb6302de64138c59f1742677de4729d) 上的代码，对两个已保存的运行分别重新核验，另从平铺衣片初态分别重新求解一次。主发布包保留首次发布的两条轨迹。此目录存放复算的核验数据。

| 核验来源 | 物理与过程核验 | 双掌同时完全穿出 | 最后激活点 | 末帧几何配准 |
|---|---:|---:|---:|---:|
| 保存轨迹 · 保持抓握 | 53/53 | 24.03–26.48 s | 35/68 | 0/68 |
| [独立复算 · 保持抓握](held/summary.json) | 51/53 | 24.69–26.48 s | 33/68 | 0/68 |
| 保存轨迹 · 撤爪 | 52/53 | 23.93–27.03 s | 37/68 | 0/68 |
| [独立复算 · 撤爪](released/summary.json) | 52/53 | 23.87–27.18 s | 36/68 | 0/68 |

**四组结果均只通过 3/9 项严格终态核验。** 从初态复算的保持抓握轨迹中，右手指外壳在 11.30、11.31、11.32 s 与布面相交。指垫 1 在 11.33–11.34 s 的区间检查也检出接触或相交。两份撤爪轨迹中，软熊回弹使部分右掌采样点反向穿过袖孔，未通过末次穿越朝外的检查。

## 重做核验

在解压后的 SoftBearWrapFirst 目录，使用 README 的运行环境。换一个尚未使用的目录保存输出。核验命令在严格终态未通过时返回非零状态。保留生成的报告并检查具体原因。

```bash
python soft_audit.py --run runs/held --output runs/check-held --jobs 5
python soft_audit.py --run runs/released --output runs/check-released --jobs 5
cmp runs/check-held/summary.json results/held/summary.json
cmp runs/check-held/frames.csv results/held/frames.csv
cmp runs/check-released/summary.json results/released/summary.json
cmp runs/check-released/frames.csv results/released/frames.csv
```

本次四次文件对比均一致。要从初态重新求解，可分别执行下列命令。

```bash
bash reproduce.sh runs/repeat-held held
bash reproduce.sh runs/repeat-released released
```

两个 `comparison.json` 报告与对应已发布轨迹的逐元素绝对差。坐标单位为 m，转动关节单位为 rad，粘合点数量为整数。两次复算的机器人指令最大差均小于 5 × 10⁻¹²。布节点的单坐标最大差在 11.25 s 和 11.24 s 首次超过 1 mm。双臂外拉阶段和终态均使用实际求解状态计量。独立复算各一次，无法据此估计成功概率。
