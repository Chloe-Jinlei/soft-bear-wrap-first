# 软体熊穿衣 · 先包裹，再拉出双掌

本案例继承[原项目](https://github.com/Chloe-Jinlei/bear-arms-reality-fem-ipc/tree/21e70088e0e138434a963f187d5f9ebb88848c9e)的熊、棉布、双 Franka Panda 及 Genesis + FEM–IPC 耦合求解器，使用独立的动作顺序、运行目录和核验结果。

两台 Panda 从桌上夹起平铺衣片，将其绕至玩具熊背后压合魔术贴。松开衣片后，两台机械臂转到身体两侧，经袖孔夹持熊掌，再向外拉出。控制器仅发送关节和手指位置指令。四个指垫通过柔性位姿约束跟随机械臂手指，抓取由 IPC 接触和摩擦承担。

## 材料与约束

| 项目 | 本案例设置 |
|---|---|
| 初态 | 原始下垂熊臂。衣片水平放置，布中面起始高度为桌面以上 1.48 mm |
| 熊 | Stable Neo-Hookean，0.49 kg，杨氏模量 18 kPa，泊松比 0.25 |
| 熊的网格 | 1,832 节点、7,623 四面体。底部 18 mm 内的 92 个节点固定，另外 1,740 个节点自由形变 |
| 棉布 | 原始 860 × 200 mm 双孔衣片，1,160 节点、2,112 三角形，面密度 180 g/m²，全厚度 1 mm，约 29.39 g |
| 薄壳 | StrainLimitingBaraffWitkinShell + DiscreteShellBending，经纬模量均为 1 MPa，剪切配置 30，弯曲刚度配置 5 × 10⁻⁵ N·m |
| 接触 | 熊、指垫、衣片之间及衣片自接触摩擦系数 0.45，桌面 0.50。IPC 作用距离 1 mm |
| 魔术贴 | 68 个源点到对侧三角面，间距 ≤ 5 mm，法向相对误差 ≤ 35°，朝向容差 1 mm，持续 80 ms。局部弹性连接刚度 500 N/m |
| 仿真 | Genesis 每次推进 10 个 1 ms 刚体子步，pyuipc CUDA 每次推进 10 ms，接触反力延迟一帧回传 |

[物理参数 JSON](physical-properties.json) · [模型装配](flat_solve.py) · [基础输入](config.toml) · [材料与摩擦配置](configs/fem_ipc.toml) · [求解器](fem_ipc/solver.py) · [抓衣与包裹](flat_path.py) · [拉掌轨迹](paw-plan.json) · [换抓规划](paw_path.py)

求解器回调逐步检查熊体固定范围及实际位置目标。禁止熊掌和袖口驱动，禁止把熊或衣片绑定至机械臂。布料的局部位置目标仅用于满足接触条件的魔术贴区域。材料为仿真近似值，未经实物标定。

## 从桌面初态复算

环境为 Linux x86_64、Python 3.11、Genesis 1.4.3、pyuipc 1.0.1。需要可运行 pyuipc CUDA 的 NVIDIA 显卡、EGL、FFmpeg、C++17、Noto Sans CJK 和 Noto Sans Mono。控制器和渲染器读取仓库中的 Panda 模型。

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install --torch-backend cpu -r requirements-lock.txt
bash reproduce.sh runs/new-soft
```

[复算脚本](reproduce.sh)保留完整轨迹、[核验](soft_audit.py)及[视频](soft_film.py)。严格条件未全部通过时，导出结束后脚本返回非零状态。GPU 接触求解存在数值差异，重跑请以本次产生的核验结果为准。
