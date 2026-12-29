# 软体熊穿衣 · 先包裹，再拉出双掌

本案例继承[原项目](https://github.com/Chloe-Jinlei/bear-arms-reality-fem-ipc/tree/21e70088e0e138434a963f187d5f9ebb88848c9e)的熊、棉布、双 Franka Panda 及 Genesis + FEM–IPC 耦合求解器，使用独立的动作顺序、运行目录和核验结果。

两台 Panda 从桌上夹起平铺衣片，将其绕至玩具熊背后压合魔术贴。松开衣片后，两台机械臂转到身体两侧，经袖孔夹持熊掌，再向外拉出。控制器仅发送关节和手指位置指令。四个指垫通过柔性位姿约束跟随机械臂手指，抓取由 IPC 接触和摩擦承担。

## v2　右腕避让与分侧抓掌实验

**严格验收未通过。** 双臂放开后，两只熊掌未能持续完全穿出，魔术贴也未能保持 68 对全部粘合且对齐。下表的两次运行都包含松手、撤爪和末段自由回弹。

[完整数据、源码和视频](https://github.com/Chloe-Jinlei/soft-bear-wrap-first/releases/download/soft-wrap-v2/SoftBearWrapV2.zip) · [主算视频](https://github.com/Chloe-Jinlei/soft-bear-wrap-first/releases/download/soft-wrap-v2/SoftBearWrapV2-main.mp4) · [独立复算视频](https://github.com/Chloe-Jinlei/soft-bear-wrap-first/releases/download/soft-wrap-v2/SoftBearWrapV2-repeat.mp4) · [SHA-256 清单](https://github.com/Chloe-Jinlei/soft-bear-wrap-first/releases/download/soft-wrap-v2/SoftBearWrapV2-SHA256SUMS.txt)

双臂先夹取桌面平铺的棉布，抬升并包裹躯干，在背部通过实际接触压合。双爪松开衣片后，分别进入袖口抓掌外拉。熊的原始下垂姿态、18 kPa 软体材料、底部 92 个固定节点、棉布和接触配置沿用 v1。控制器只给 Panda 关节发指令。没有对熊掌、袖口施加位置目标，也没有夹爪绑定。魔术贴只使用原有的接触激活机制。

[背部压合参数](seam-plan.json)将左右工具中心分别沿 Y 偏移 +0.35 mm 和 −8.35 mm，沿 Z 偏移 +2.35 mm 和 +6.65 mm。压合时右手绕世界 X 轴额外转动 −2.1°，旋转中心为工具中心。[抓掌路径](v2-paws.json)分别给出进爪、闭合、外拉、回落、张爪和撤离指令。初态到换抓的两次求解独立运行。两次分别在 11.18 秒检查松开衣片的手指命令，均采用第一条曲线。17.50 秒保存完整耦合状态以评估不同的抓掌动作。每次试验从自己的状态继续，所有节点均由求解器推进。

| 指标 | 主算 | 从桌面复算 |
|---|---|---|
| 完整状态数 | 3085 | 3085 |
| 双掌同时完全穿出（秒） | 24.84–27.02 | 23.49–26.96 |
| 四指垫持续脱离（秒） | 28.45–30.84 | 28.49–30.84 |
| 脱离后双掌完全穿出（帧） | 0/240 | 0/236 |
| 末帧左掌外侧采样点及深度 | 21/24，最小 -2.7 mm，平均 10.9 mm | 19/24，最小 -4.3 mm，平均 9.3 mm |
| 末帧右掌外侧采样点及深度 | 25/31，最小 -4.8 mm，平均 8.7 mm | 26/31，最小 -4.3 mm，平均 9.5 mm |
| 末帧激活粘合 / 几何对齐 / 同时满足 | 37 / 15 / 15 | 37 / 16 / 16 |
| 整个脱离段始终粘合且对齐的同一批点 | 15/68 | 16/68 |
| 指垫与衣片 / 熊体的几何异常数 | 0 / 0 | 0 / 0 |
| 机器人可视外壳发生相交的帧数 | 0 | 0 |
| 实际 TCP 最大跟踪误差 | 5.19 mm | 5.19 mm |
| 物理与过程核验 | 52/53 | 52/53 |
| 严格验收 | 3/9 | 3/9 |
| 物理与过程核验未通过项 | `all_paws_crossed_outwards` | `all_paws_crossed_outwards` |

两次均在 27.43 秒开始张爪，双掌在此之前已回缩。撤离后 240 帧与 236 帧均无双掌同时达标的时刻。对已保存的两条轨迹再运行一次完整核验，逐字节比对总表、逐帧 CSV、机器人和袖口报告、配准历史、点对和行表及配准 NPZ，结果一致。

每帧均按原阈值核验。完全穿出同时要求中心线穿过平面和三维袖口面、孔内留边大于 2 mm、掌部最小穿出深度大于 3 mm、平均深度大于 30 mm。外侧点数只表示带符号深度为正的点数。68 个源点到对侧三角面的粘合与 68 对材料点的对齐分别计数。指垫异常数包含采样帧相交、步间扫掠命中和未能判定的区间。机器人外壳逐帧按实际关节位置检测。实际追踪存在误差，`actual.json` 另列出未达到的 IK 参考精度。两个求解日志在第 791 步均出现过牛顿迭代达到 100 次上限的警告，复算另在第 2415 步触及上限。完整输出已保留，应结合这一数值风险理解结果。

[主算明细](results/v2/main/summary.json) · [复算明细](results/v2/repeat/summary.json) · [逐帧控制与松手区间核对](results/v2/cross-check.json) · [对照试验](results/v2/trials/trials.csv) · [材料参数](physical-properties.json)

![主算末帧，双夹爪撤离后的实际穿袖状态](results/v2/main/final.png)

### 独立复算与复核

沿用下方 v1 的 Linux、CUDA 和 Python 安装步骤。解压后在 `SoftBearWrapV2/` 内打开 `compare.html`。两段 1080p 视频按 30 fps 显示，定量核验覆盖 100 Hz 全部保存状态。时间轴可跳到松爪、持续脱离和末帧。

```bash
sha256sum -c SHA256SUMS
python verify_results.py runs/main runs/repeat
python check_v2.py runs/main runs/repeat
```

前两条检查文件与来源，第三条核对物理结论。要重新求解，在新目录中分别执行以下各行。严格验收未通过时脚本在导出后以非零状态结束，仍可单独执行下一条命令。

```bash
bash reproduce-v2.sh runs/fresh-a results/v2/main/release-profile.json
bash reproduce-v2.sh runs/fresh-b results/v2/repeat/release-profile.json
python check_v2.py runs/fresh-a runs/fresh-b --out fresh-check.json
python v2_metrics.py --run runs/fresh-a --repeat runs/fresh-b --output fresh.html
```

省略第二个参数时，脚本从同一耦合检查点试验松开衣片的指令，局部检查仅覆盖该时段的指垫扫掠和手指外壳。全程结果以独立的 `soft_audit.py` 为准。两份已发布的控制数组逐帧一致，GPU 接触求解仍可能产生不同的褶皱、抓取和粘合结果。控制数组和状态时间轴保存在各运行目录的 `replay-frames.npz` 中。

## 软熊独立实验 · v1

**[复算记录](results/repeat/README.md)**　两条已发布轨迹的核验报告和逐帧 CSV 经重新计算均逐字节一致。从桌面初态独立复算一次时，保持抓握为 51/53 项，松开衣片时检出右指外壳相交和一次指垫区间异常。撤爪复算为 52/53 项。下表仅对应发布视频中的两条轨迹。

[下载全部源代码、原始轨迹与视频](https://github.com/Chloe-Jinlei/soft-bear-wrap-first/releases/tag/soft-wrap-v1) · [保持抓握核验](results/held/summary.json) · [张爪撤离核验](results/released/summary.json)

双臂在 2.75 s 将衣片整体抬离桌面超过 10 mm，9.10 s 首次满足包裹判据，10.27 s 出现第一批魔术贴连接，17.51 s 转向熊掌，22.27 s 开始向外拉。包裹要求衣片下半部过半连续横排绕身体至少 0.9 圈，衣片两端均已到背后。

**夹持时双掌完全穿出。撤爪后软体回弹，末帧未达到双掌完全穿出的条件。两次运行均未通过全部严格终态检查。**

| 100 Hz 实测 | 保持抓握 | 张爪撤离 |
|---|---:|---:|
| 状态数 / 结束时间 | 2649 / 26.48 s | 3113 / 31.12 s |
| 双掌同时完全穿出 | 24.03–26.48 s | 23.93–27.03 s |
| 末帧在袖口外的掌部采样点，左 / 右 | 24／24 / 31／31 | 24／24 / 15／31 |
| 末帧最小穿出深度，左 / 右，mm | 18.2 / 10.6 | 0.2 / -16.6 |
| 末帧平均穿出深度，左 / 右，mm | 45.6 / 35.7 | 13.9 / 0.1 |
| 四个指垫全部脱离后的连续观察时长 | 未撤爪 | 2.12 s |
| 末帧激活粘合点 | 35/68 | 37/68 |
| 末帧满足几何配准的对应点 | 0/68 | 0/68 |
| 物理与过程核验 | 53/53 | 52/53 |
| 严格终态核验 | 3/9 | 3/9 |
| 相交计数，依次为机械臂外壳帧、指垫与布区间、指垫与熊区间、熊与布区间 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

![双臂保持抓握的最后一帧](results/held/final.png)

- 保持抓握通过 53 项物理与过程核验。撤爪实验中，右掌部分采样点随软体回弹缩回袖口，未通过 `all_paws_crossed_outwards`。从 29.00 s 到末帧，四个指垫均与熊、衣片脱离。
- 完全穿出要求手臂中心线通过袖孔平面和空间孔面，平面内留边大于 2 mm，全部掌部采样点最小穿出深度大于 3 mm，平均深度大于 30 mm。左右分别测量 24 和 31 点。负深度表示仍在袖孔内侧。
- 魔术贴按源点对三角面的接触与停留时间粘合。材料坐标一一对应的 68 对点另行测量，激活点数不能代替配准点数。两次轨迹均未达到 68 点完整配准粘合。
- 两次轨迹中，熊体位置目标数、袖口位置目标数、夹爪绑定数均始终为零。机械臂实际位姿会偏离逆运动学参考值，最大工具中心位置偏差约 5.19 mm。参考阈值超限详见 [保持抓握](results/held/actual.json) 和 [张爪撤离](results/released/actual.json)。外壳相交按每个记录帧检查，区间检查采用相邻状态之间的线性路径。
- 两条轨迹共用包裹阶段，在换抓前分支。11.18 s 的耦合状态用于筛选放下衣片时的手指张开曲线。17.50 s 保存求解器状态以测试不同关节轨迹。每次都从同一状态恢复后连续积分，保存初态至末帧的完整轨迹。返程从 26.49 s 开始，先把双掌降低再张爪，27.03 s 后双掌已无法同时满足完全穿出判据。视频由对应轨迹按时间取样，显示实际关节和柔性网格。

![撤爪观察的最后一帧](results/released/final.png)

## 材料与约束

[物理参数 JSON](physical-properties.json) · [原始软体熊与 V2 的逐项对比 JSON](results/v2/SoftBearWrapV2-PhysicsComparison.json)

与[原始软体熊方法 B](https://github.com/Chloe-Jinlei/bear-arms-reality-fem-ipc/blob/8368ee336dff57cadf5ccef0d5143854c7465fc4/README.md#L73-L78)相比，V2 沿用熊和棉布的网格、FEM 材料、底部 92 个固定节点、摩擦系数及魔术贴规则。原方法在接触后用柔性约束抓衣和抓掌，末帧仍握住熊掌。V2 靠指垫摩擦抓取并完全撤爪。指垫跟随刚度从 30,000 调至 5,200 N/m，指垫内侧加厚 1.4 mm。对比文件另列求解器容差和衣片初始摆放差异。两次 V2 运行都未达到松手后双掌持续完全穿出的要求。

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
bash reproduce.sh runs/new-held held
bash reproduce.sh runs/new-released released
```

[复算脚本](reproduce.sh)保留完整轨迹、[核验](soft_audit.py)及[视频](soft_film.py)。严格条件未全部通过时，导出结束后脚本返回非零状态。GPU 接触求解存在数值差异，重跑请以本次产生的核验结果为准。


## 读取发布包

解压后进入 `SoftBearWrapFirst/`，执行 `sha256sum -c SHA256SUMS` 检查文件，再用 `python verify_results.py runs/held runs/released` 验证轨迹与视频一致性。该脚本的退出码表示数据完整性，物理核验结论保留在各自的 `audit/summary.json`。

| 相对于每个运行目录的文件 | 内容 |
|---|---|
| `replay-frames.npz` | 100 Hz 的双臂关节、控制、指垫、反力、熊和衣片节点、粘合掩码与刚度、位置目标及约束记录 |
| `report.json`、`ik.json`、`actual.json`、`paw-ik.json` | 仿真参数、关节规划、实测追踪和几何间隙 |
| `paw-plan.json`、`release-profile.json`、`screen.json` | 拉掌动作、松开衣片的实际指令曲线及局部筛选结果 |
| `audit/frames.csv`、`audit/sleeves.json`、`audit/robots.json` | 逐帧数据、袖口穿越及外壳核验 |
| `audit/alignment-100hz.npz`、`audit/alignment-*.csv` | 魔术贴逐点、逐行和逐帧配准数据 |
| `film/sequence.mp4`、`film/render.json`、`film/*.png` | 1080p 30 fps 视频、视频帧与原始状态对应关系、关键帧 |

[保持抓握轨迹](paw-plan.json) 和 [撤离轨迹](release-plan.json) 以熊底中心为坐标原点，每行依次为阶段、持续秒数、左右对称的横向距离、纵向位置、高度、单指开度、偏航角、仰角和滚转角。长度用 mm，角度用度。数组中第一项对应左臂。复算脚本读取相同的[开爪曲线](release-profile.json)，覆盖 11.19–12.50 s 期间的手指指令。
