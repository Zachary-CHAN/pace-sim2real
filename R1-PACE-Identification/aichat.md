# XCBOT V14 真机 PACE 复现工作记录

更新于 2026-12-29。项目目录为 `R1-PACE-Identification`。本文按已确认的结论、证据和待办整理，供后续开发和实验交接使用。

## 当前结论

**默认并联踝已按方案二切换至 71 mm 新设计。** 用户确认 C₁、C₂ 来自 SolidWorks，277 mm 和 164.5 mm 是精确球心距。Python、修正版 C++、轨迹规划与独立闭环检查均采用这组设计尺寸。[旧 75 mm 精确杆长模型](reproduction/r1/parallel_ankle/reference/geometry_v14_rods.json)与原始 V14 网格单独保留。

历史日志中的角度映射与下轴 X = +6 mm 的[归档模型](reproduction/r1/parallel_ankle/reference/geometry_archive.json)吻合。日志中的 Pitch、Roll 由电机反馈换算，缺少独立足姿测量。仍需确认测试时的硬件和控制器版本，标定输出轴零位及行程。现阶段保持 `verified_for_r1=false`，尚未用两次独立台架采集完成 PACE 拟合与验证。

## 1. 项目目标和已确定的约束

基于 [ETH PACE](https://github.com/leggedrobotics/pace-sim2real) 和 [R1 复现分支](https://github.com/Zachary-CHAN/pace-sim2real)，将辨识流程适配到与 SuperMimic 一致的 XCBOT V14 模型。仓库负责离线规划、日志导入、拟合及验证，不包含真机通信和下发程序。

| 事项 | 当前约定 |
|---|---|
| 单关节 `single` | 从 29 轴中按完整名称指定一轴，日志、图表和查看器显示关节名，其余目标保持初值 |
| 下肢联动 `legs` | 双侧髋 Pitch、Roll、Yaw，膝，踝 Pitch、Roll，共 12 轴同时激励和拟合 |
| 姿态与激励 | 每条腿默认角为 `[-0.50, 0, 0, 0.77, -0.60, 0]` rad。围绕初值活动，训练默认 8 秒、0.2 至 3 Hz，独立验证默认 6 秒、3 至 0.4 Hz |
| 频率和限位 | 两项任务都处理双踝。关节激励、电机指令和最终 PD 激励轨迹均限制在 3 Hz 以内。保留原始反馈频谱。不设置软限位，保留 URDF 硬限位、执行器限矩和闭链可达性检查 |
| 试验假设 | 固定骨盆、无接触、关节空间位置 PD。若实机在上下电机轴独立运行 PD，需要另建控制模型 |
| 引擎与优化 | `fit` 默认 Isaac Lab / PhysX。`dual` 用相同数据分别拟合 PhysX 和 MuJoCo。CMA-ES 搜索传动惯量、阻尼、摩擦、编码器偏置及共享延迟 |

两次采集分别用于训练和验证。驱动已输出解耦角时用 `driver_joint`，避免重复转换。记录标定后的上下电机输出轴角时用 `motor`，保留非踝 25 轴和四个踝电机的实际指令及反馈。两种格式均保留未激励轴的实测反馈。使用同一时钟，先读反馈，再记录本次下发的目标。3 Hz 上限按指令更新时钟检查。详见[采集协议](docs/recording.md)和[双引擎对照](docs/compare.md)。

## 2. 并联踝模型与几何参数

坐标系固定在小腿，原点为 Pitch 和 Roll 轴交点。+X 向前、+Y 向左、+Z 向上。装配零位为 `[0, 0]`，辨识初始姿态为 `[−0.6, 0]` rad。左踝对右踝坐标的 Y 分量取反，X 和 Z 保持不变。

下表为右踝装配零位 XYZ，单位 mm。A 为输出轴上与 B 等 Y 的参考点，B 为摇臂球心，C 为脚掌球心。下标 1 表示上电机长杆支链，2 表示下电机短杆支链。

| 点 | 新设计 71 mm，按精确杆长闭合 | 旧设计 75 mm，按精确杆长闭合 |
|---|---|---|
| A₁ | −3, +51, 276.68 | −3, +53, 276.68 |
| B₁ | −57.999882, +51, 276.565996 | −57.999846, +53, 276.549726 |
| C₁ | −58, +35.5, 0 | −55, +37.5, 0 |
| A₂ | −6, −51, 163.68 | −6, −53, 163.68 |
| B₂ | −60.999929, −51, 163.768129 | −60.999996, −53, 163.658181 |
| C₂ | −61, −35.5, 0 | −55, −37.5, 0 |

新设计的脚掌球心沿 Y 相隔 71 mm，沿 X 相差 3 mm，三维直线距离为 71.063352 mm。默认辨识初姿下右电机角为 [−0.638349, +0.676409] rad，左侧反号。

电机 ID 按左上、左下、右上、右下排列为 `[5, 6, 11, 12]`。驱动到控制器输入同号。换算为绕统一 +Y 轴的几何转角时，左踝方向系数为 `[−1, +1]`，右踝为 `[+1, −1]`。

对每条支链，令 $v_i=B_i^0-A_i$、$L_i=\lVert B_i^0-C_i^0\rVert$、$\theta_i=s_i m_i$，则

$$
B_i=A_i+R_y(\theta_i)v_i,\qquad
C_i=R_y(p)R_x(r)C_i^0,\qquad
\lVert C_i-B_i\rVert=L_i.
$$

逆解由关节角求电机角，选取经过装配零位的解支。正解由电机角通过 Newton 迭代求 Pitch、Roll。取 $J=\partial m/\partial q$，则 $\dot m=J\dot q$，$\tau_q=J^T\tau_m$。当前 Python 实现遇到不可达、奇异或不收敛时显式报错。

[建模图](docs/ankle_model.png) · [公式推导](docs/ankle_kinematics.md) · [双侧 URDF、MJCF 和闭环验证](docs/ankle.md) · [网格拟合记录](reproduction/r1/assets/ankle/mesh_fit.json)

### 方案二的零位与验证

固定 A、C 和 55 mm 摇臂，在摇臂圆和杆长球面的交点中选取最接近水平的一支。上、下摇臂从 −X 方向绕 +Y 的角度分别为 −0.118763°、+0.091807°。这两个角已写入 B₁、B₂ 零位，电机角从装配零位起算，无需再次加偏置。

本机 `output/ankle-sw71/` 下有两侧 URDF、MJCF、网格副本、预览和复核报告。原整机 URDF 及旧网格未改，新设计的球心在导出的副本中对齐，外形和惯量尚无新版完整 CAD。每侧 1,681 个姿态中，1,583 个可达且正逆解通过，其余 98 个按几何条件拒绝。详见[指定杆长的几何复核](docs/ankle.md#指定杆长的几何复核)。

## 3. 真机日志复核结果

使用 `data/body_control_node.log` 和 `data/encos_driver_node.log`。反馈链为 `Q_a → p_to_s → q_a`，目标链为 `q_d → s_to_p → Q_d`。大写 Q 表示电机角，小写 q 表示关节角。分别核对同一转换前后的数值，避免把跟踪误差混入解耦误差。

两段 MOTION 共 10,389 个周期，其中 10,335 个有完整同步记录。四电机角度、速度、力矩连续相同时只保留首帧，得到 1,197 次反馈更新。按顺序与驱动同帧四电机报文匹配到 1,193 组。驱动日志缺少逐帧绝对时间，不能从匹配帧号估算控制延迟。

| 策略段 | 有同步记录的周期 | 去重后 | 驱动完整匹配 | 反馈末次变化 | 尾部重复时长 |
|---|---:|---:|---:|---:|---:|
| 1 | 4,877 | 628 | 628 | 6.67 s | 42.41 s |
| 2 | 5,458 | 569 | 565 | 5.87 s | 49.00 s |

**同一批反馈下，71 mm 新设计与历史控制器的输出差异增大。** 下表使用五种几何、左右两侧同时有效的样本计算四轴角度 RMSE，单位 mrad。78 组左踝反馈角超出 URDF 范围，未计入正解误差。

| 计算 | 共同周期数 | 旧 75 mm 精确杆长 | 新 71 mm 精确杆长 | 相对变化 |
|---|---:|---:|---:|---:|
| 控制器反馈正解 | 1,115 | 44.227 | 59.094 | +33.62% |
| 驱动反馈正解 | 1,115 | 44.241 | 59.107 | +33.60% |
| 反馈逆解 | 1,103 | 49.167 | 75.938 | +54.45% |
| 目标逆解 | 3,568 | 82.947 | 125.845 | +51.72% |

同一组电机反馈下，新旧模型对关节角的预测相差 17.954 mrad RMS。新模型 Python 与 C++ 回放结果的最大角度差小于 2.4×10⁻¹² rad。控制器输出仅供核对换算逻辑，不能给出实物足姿误差。

### 低速电机反馈的往返验证

两份日志均无四轴反馈速度严格为零的记录。驱动四电机同时处在最低速度档 ±0.004 rad/s 的 34,756 帧包含 116 组不同电机角。各组经同一版正解、逆解后，71 mm、75 mm、历史 +6 mm 三版 C++ 最大电机角残差分别为 1.243×10⁻¹⁴、8.438×10⁻¹⁵、6.895×10⁻⁶ rad。单独收紧历史迭代停止阈值后，第三项降至 6.891×10⁻¹² rad。两版精确杆长模型计算出的关节角相差 1.073° RMS，仍需独立测量足姿。见[完整对照](docs/ankle_roundtrip.md)。

### 连续反馈的角度、速度和力矩验算

两段同步周期 319–417 与 5050–5210 共 260 帧均有驱动配对。71 mm、75 mm 版的三个量从电机到关节再回到电机，最大误差均低于各自单位的 5×10⁻¹³。归档 +6 mm C++ 使用速度计算力矩，回算力矩 RMSE 为 8.002 N·m。单独更正输入后降至 1.012×10⁻⁶ N·m。实机日志与正确的力矩公式一致。以历史日志关节角反向验算时，71 mm 版在第 417、5125–5128 周期左踝短杆无法闭合。详见[连续反馈报告](docs/ankle_series.md)。

[左踝工作空间](docs/ankle_workspace.png) 显示 5 帧历史关节反馈都在仅旧版可达的区域。按左下支链单独替换尺寸，C₂ 的 X 向后移动 6 mm 使最短球心距增加 4.417–4.587 mm，随后缩小 Y 间距抵消 0.613–0.705 mm。第 5126 帧的最短球心距为 166.607 mm，超过精确杆长 2.107 mm。本机单独导出的五帧和核算见 [原始行](output/ankle-workspace/rejected_frames.csv) 与 [逐帧几何](output/ankle-workspace/closure.csv)。

### 必须区分的两个异常

1. **反馈长时间重复。** 两段尾部速度仍非零，角度、速度和力矩保持完全相同，目标继续变化。需排查缺报、缓存和同步逻辑。日志中速度指令与步态幅度均为零，无法单凭 MOTION 模式确认实际行走或接触状态。这批数据适合复核转换逻辑，不能直接用于正式台架拟合。
2. **不可达目标被写为零角。** 按历史几何，1,473 个周期至少一条支链无解，其中 56 个周期所有踝关节目标仍在硬限位内。1,533 个无解分支与相应电机目标为零的位置完全一致。第 89 个同步周期左踝目标为 `[−0.664314, +0.722430]` rad，上支链无解，日志给出零角。记录只能确认目标的生成，无法证明实际下发或执行。

[详细复核报告](docs/ankle_walk.md) · [日志分析程序](reproduction/r1/parallel_ankle/walk_check.py)

本机 `output/ankle-sw71-walk/` 下已有[角度对照图](output/ankle-sw71-walk/ankle_walk.png)、[逐帧 CSV](output/ankle-sw71-walk/cycles.csv)、[统计 JSON](output/ankle-sw71-walk/summary.json) 和 [C++ 逐帧核对结果](output/ankle-sw71-walk/cpp_replay.json)。原始日志和运行输出不随 Git 跟踪，换工作区后需提供原始数据并重新生成。

## 4. 下一步工作

| 优先级 | 工作 | 完成依据 |
|---|---|---|
| 1 | 核实历史采集和下一次台架试验对应的装机版本，记录在案 | 确认使用 71 mm 或 75 mm 设计，记录输出轴零位、方向、减速比、实际行程和几何文件哈希 |
| 2 | 取得部署版本的 `Xcbot_R1` 源码和 `motor_map.yaml`，重点检查 `body_control`、`hardwares_driver`、`CustomParallelAnkle` | 明确 PD 所在空间，定位重复反馈与无解返回零的原因，记录每轴时间戳、帧序号、更新状态和不可达标志 |
| 3 | 用独立关节编码器或小腿、脚掌两组刚体标记同步测量相对姿态 | 对照装配零位、单独 Pitch、单独 Roll、组合姿态和往返数据。先固定已确认的 CAD 尺寸，再辨识零偏和存疑参数，用另一段数据验证 |
| 4 | 核验后启动 PACE 台架辨识 | 建议按膝、髋、踝 Pitch、踝 Roll 的单轴顺序验证，再做下肢 12 轴联动。每项独立采集训练与验证数据，最后用另外的行走数据评估泛化 |

本次日志复算直接使用电机角及五套几何，未导入旧辨识结果。若另用 `--parameters-root` 将历史机械参数导入闭链台架，应核对原辨识几何与当前配置。该入口不会自动校验踝几何的哈希。

行程仍待核实。默认 8 秒下肢计划中，当前模型的电机指令绝对峰值约 1.026 rad，出现在右下电机。设备配置中的 ±0.8 rad 字段对应哪根轴、采用哪个零位尚未确认，当前 `motor_limits_rad` 为空。生成的轨迹仅供离线检查。

## 5. 常用入口与复现

从仓库根目录执行。以下命令只做离线检查，使用时间戳避免覆盖旧结果。

```bash
run="output/aichat-$(date +%Y%m%d-%H%M%S)"
bash scripts/r1.sh diagnostic ankle-urdf --check  # 原 V14 基准
.venv/bin/python -m tools.check_ankle_rods --output "$run/sw71"
bash scripts/r1.sh diagnostic ankle-check --output "$run/geometry"
bash scripts/r1.sh diagnostic cpp-check --eigen /usr/include/eigen3 --output "$run/cpp"
bash scripts/r1.sh diagnostic ankle-log --data data --output "$run/walk"
bash scripts/r1.sh diagnostic ankle-roundtrip --data data --output "$run/roundtrip"
bash scripts/r1.sh diagnostic ankle-series --data data --output "$run/series"
bash scripts/r1.sh diagnostic ankle-workspace --series "$run/series" --output "$run/workspace"
bash scripts/r1.sh test
bash scripts/r1.sh test-isaac
```

最近一次记录中，完整环境 85 项测试通过。轻量环境跳过 3 项。C++ 与 Python 对照覆盖 602 组样本，独立闭环验证也已通过。这些检查覆盖软件及数学模型的一致性，实机标定仍待完成。

| 入口 | 用途 |
|---|---|
| [README](README.md) 与 [统一脚本](scripts/r1.sh) | 环境、轨迹规划、日志检查、拟合、跨引擎对照 |
| [PACE 默认几何](reproduction/r1/parallel_ankle/geometry.json) 与 [V14 网格几何](reproduction/r1/assets/ankle/geometry.json) | 分别用于新设计默认解耦和原始 CAD 回归 |
| [Python 运动学](reproduction/r1/parallel_ankle/kinematics.py) 与 [C++ 参考目录](reproduction/r1/parallel_ankle/reference/) | 正逆解、速度与力矩映射、历史回归。归档 C++ 保留旧轴心及力矩回算问题，修正版按指定杆长独立求解闭环并修复力矩输入 |
| [激励](reproduction/r1/excitation.py)、[日志](reproduction/r1/recording.py)、[优化](reproduction/r1/pace.py)、[实验入口](reproduction/r1/r1_sysid.py) | 正式辨识流程与参数归档 |
