# XCBOT V14 离线日志

本工具读取已有日志、校验字段并解耦双踝，不连接机器人。支持单关节与下肢 12 轴联动，两种任务都保留全身反馈。不能用零值、目标值或仿真结果填补未采集的角度。

## 根据控制模式选择格式

两个入口均适用于**关节空间位置 PD**。如果实际控制器分别在上下电机轴上运行 PD，将角度做正解并不能把控制律转换成关节 PD。这类日志不能用于当前关节辨识入口。

| `ankle_coordinates` | 日志中双踝的指令和反馈 | 转换过程 |
|---|---|---|
| `motor` | 左右各有 upper、lower 两根已标定输出轴的角度 | 分别对指令和反馈做非线性正解，得到 pitch、roll，核对逆解与原始轴角 |
| `driver_joint` | 驱动器已经解耦，双踝各有 pitch、roll 关节角 | 保留驱动器输出，不重复解耦 |

在项目根目录生成空模板。每个命令会创建新目录，包含带表头的 `log.csv` 和待核对的 `log.json`，不会生成示例测量值。

```bash
bash scripts/r1.sh recording template --task legs --ankle-coordinates motor \
  --dt-s 0.0025 --command-dt-s 0.0025 --output output/legs-log

bash scripts/r1.sh recording template --task single --joint left_knee_joint \
  --ankle-coordinates driver_joint --output output/knee-log
```

## 填写元数据

- `robot=xcbot_v14`，`data_kind=hardware`，`control_mode=joint_pd`。模板的 `selected_joints` 按任务生成，单关节只有一个名称，下肢联动按左腿、右腿各六轴排序。
- 记录需对应固定基座、无接触台架。模板中的 `fixed_base=true`、`contacts=false`、`delay_mode=command` 与 `bias_convention=pace_closed_loop` 分别描述夹具、指令延迟和编码器偏置约定。编码器角等于物理角减偏置。
- `angle_unit=rad`，`time_unit=s`，`sample_order=feedback_then_command`。一行对应同一控制时刻，先读取反馈，再记录本次下发的目标角。指令与反馈必须已对齐到同一时钟。记录的目标角是延迟生效前的指令，以便拟合延迟。
- `dt_s` 为反馈采样间隔，`command_dt_s` 为指令更新间隔，必须是前者的正整数倍。首行对齐到指令更新时刻，更新之间重复保持目标。时间可从任意值开始，至少三行。导入时检查等间隔并归零，丢帧、乱序或异步采样不会被自动插值。
- `actuators` 的模板初值来自 SuperMimic。逐关节核对并填写这次采集使用的 `kp`、`kd`、`effort`（关节力矩限幅，Nm）和 `armature`（关节侧等效转动惯量初值，kg·m²），确认后才将 `actuators_confirmed` 设为 `true`。PD 的 `kd` 与待辨识的机械黏性阻尼是两个参数。
- 仅 `motor` 模式要求 `motor_order=["upper","lower"]` 和 `motor_coordinates=calibrated_output_shaft`。指令与实测均须已按设备标定处理零位、方向和减速比，单位为输出轴弧度，坐标与所选几何文件的电机轴约定一致。核对后将 `motor_calibration_confirmed` 设为 `true`。不要重复应用方向或减速比。

## 导入与复核

保持 CSV 列名、顺序及列数不变。CSV 与 JSON 文件使用相同文件名主体。下列命令假定已有对应实测数据，并且已确认元数据。

```bash
bash scripts/r1.sh recording convert --input output/knee-log/log.csv \
  --output output/knee.npz

bash scripts/r1.sh recording convert --input output/legs-log/log.csv \
  --geometry /path/to/calibrated-geometry.json --output output/legs.npz
```

`motor` 模式默认拒绝仓库内尚未实机核对的 [几何文件](../reproduction/r1/parallel_ankle/geometry.json)。正式分析应使用同结构、经过机械尺寸和装配分支校核、标明 `verified_for_r1=true` 的几何文件。仅在探索分析中可显式加 `--allow-unverified-geometry`。输出会标记 `exploratory_only=true`，重新读取时仍需显式允许。若原始元数据带有 `geometry_sha256`，也必须与几何文件匹配。

## 原始 NPZ 及统一输出

`convert --input` 也接受原始 NPZ。使用无 pickle 的 NumPy 数组，在 `metadata` 中存储与 JSON 模板内容一致的 JSON 字符串标量。硬件 NPZ 的原始数组如下。

| 数组 | 形状 | 内容 |
|---|---|---|
| `time` | `(N,)` | 秒，建议 float64 |
| `joint_names` | `(J,)` | [标准顺序](../reproduction/r1/assets/actuators.json)的名称字符串。驱动端已解耦时 J=29，电机模式去除四个踝关节后 J=25 |
| `des_dof_pos`、`dof_pos` | `(N,J)` | 关节目标与反馈 |
| `left_motor_command_rad`、`left_motor_position_rad`、`right_motor_command_rad`、`right_motor_position_rad` | 各 `(N,2)` | 仅电机模式，依次为上、下电机的输出轴角度 |

统一输出中 `joint_names`、`des_dof_pos`、`applied_dof_pos`、`dof_pos` 都按全身 29 关节排列。硬件导入不滤波，`applied_dof_pos` 取解耦后的实际下发目标。项目生成的 `data_kind=synthetic` 记录则保留独立的期望轨迹和实际输入，已完成解耦，不再做正解。

转换后的硬件 NPZ 保留原始电机数组、原始文件字节 `raw_log_bytes` 和 CSV 配套的 `raw_json_bytes`，并记录 `source_sha256` 和相应的 `source_json_sha256`。加载时从这些字节重新校验并对照输出。哈希只能用于一致性核对，不能证明测量来源或标定准确性。拟合和留出验证请分开记录并分别转换。

## 交给 ETH PACE 的自定义 XCBOT 任务

可选的 `pace-export` 使用 `ISAAC_PYTHON` 指向的 PyTorch 环境。输入为上面的 CSV、NPZ 或本项目采集的仿真响应。没有反馈的激励计划不能导出。导出示例如下。

```bash
bash scripts/r1.sh pace-export --input output/knee.npz --output output/pace-knee
bash scripts/r1.sh pace-export --input output/legs.npz --output output/pace-legs \
  --geometry /path/to/calibrated-geometry.json
```

- `chirp_data.pt` 只含三个 CPU float32 张量。时间 `time` 形状为 `(N,)`，编码器角度 `dof_pos` 和目标角度 `des_dof_pos` 均为 `(N,J)`，J 为 1 或 12。目标使用实际回放的 `applied_dof_pos`。所有物理采样帧都保留，包括指令保持期间的反馈。
- `chirp_data.json` 记录 `joint_order`、两个时钟、输入和输出哈希、数据来源及几何核验状态。导出不能证明实机有效性。未核实的电机几何仍需显式加 `--allow-unverified-geometry`，输出标记为仅供探索。

[官方拟合脚本](https://github.com/leggedrobotics/pace-sim2real/blob/7ad0f45db5ed01103543ddc25a812fef61a998ab/scripts/pace/fit.py#L55-L99) 从任务配置读取关节顺序，每行执行一次环境步进。请使用 XCBOT 专用任务，核对 `joint_order`、关节 PD、未选中关节的保持姿态和初始条件，设每次步进为 `dt_s`。不要再次按 `command_dt_s` 降采样，也不能直接套用默认 ANYmal 任务。导出只解决张量格式兼容，程序不导入外部 `.pt` 文件。
