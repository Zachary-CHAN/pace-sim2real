# XCBOT V14 的 PACE 参数辨识

从**两次独立采集**开始。用第一段指令和编码器反馈拟合参数，保留第二段做验证。[统一入口](scripts/r1.sh) 的 `fit` 默认使用 Isaac Lab / PhysX，`dual` 用同一份输入分别拟合 PhysX 和 MuJoCo，两边共享参数定义、评分和验证流程。

当前仓库实现离线流程，无 XCBOT 驱动、通信或在线下发功能。实验假设为固定骨盆、无接触、关节空间位置 PD。仓库内的踝几何尚未在真机上核验，合成测试不能当作实机标定结果。

| 辨识任务 | 激励与拟合 | 共同摩擦模型 | PhysX 分离静动摩擦 |
|---|---|---:|---:|
| `single` | 从 29 轴中按完整名称选一个，其他目标保持初值 | 5 维 | 6 维 |
| `legs` | 左右髋 Pitch / Roll / Yaw、膝、踝 Pitch / Roll 同时激励，12 轴联合拟合 | 49 维 | 61 维 |

## 准备环境

从项目根目录运行。轻量环境负责轨迹、日志、MuJoCo、对照和显示。可设置 `PACE_PYTHON` 指向已有环境，默认优先使用 `.venv/bin/python`。

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
bash scripts/r1.sh test
bash scripts/r1.sh sysid --list-joints
```

PhysX 拟合与 PyTorch 导出使用 `ISAAC_PYTHON`。本机脚本自动找到同级 `../IsaacLab/.venv/bin/python`。也可显式指定已安装 OVPhysX 的环境。

```bash
export ISAAC_PYTHON="$PWD/../IsaacLab/.venv/bin/python"
bash scripts/r1.sh test-isaac
PACE_TEST_DEVICE=cuda:0 bash scripts/r1.sh test-isaac -p test_isaac_backend.py
```

本机验证版本为 Python 3.12，Isaac Lab 3.1.0 源码 `6b20eac95db9a8775a7d150070c4cec6a7ac1404`，`isaaclab-ov 9.2.1`，`ovphysx 0.8.1.45833638316`，Torch 2.11.0+cu130，MuJoCo 3.15.0，NumPy 2.5.1 和 Matplotlib 3.10.8。新环境可在该版本的独立 Isaac Lab 工作区使用 `uv sync --extra ovphysx`，再确认该解释器可以导入 `mujoco`、`torch`、`matplotlib`。完整测试会检查扩展依赖，轻量测试会跳过缺失的 PyTorch 和 PhysX。两个环境可使用不同解释器，`dual` 会分别启动子进程。

## 先离线验证代码

以下示例在 MuJoCo 生成一对带已知参数扰动的短记录，检查协议后用两套引擎拟合。每次使用新输出目录。短预算适合检查数据流。

```bash
bash scripts/r1.sh collect --task legs --reference perturbed \
  --duration 2 --validation-duration 2 --output output/demo-data
logs=(--train output/demo-data/train.npz --validation output/demo-data/validation.npz)
bash scripts/r1.sh check "${logs[@]}"
bash scripts/r1.sh dual "${logs[@]}" --device cpu --population 24 --generations 16 \
  --output output/demo-pair
bash scripts/r1.sh view --run output/demo-pair/mujoco --split validation --audit-only
```

单关节把 `--task legs` 换成 `--task single --joint left_ankle_roll_joint`。关节名称显示在日志、图表、查看器和视频中。兼容入口 `sysid --task single --joint left_knee_joint --output output/knee-demo` 仅用于 MuJoCo 合成自测。

## 以真机日志为输入

**1. 生成离线审查用的轨迹和空表。** `plan` 写出训练、验证两个 CSV 和 NPZ 及 `protocol.json`，没有编码器测量。CSV 是关节 PD 参考，每个指令周期一行。NPZ 还保留双踝电机映射供审查。若使用标定后的几何，规划和后续导入均传同一 `--geometry`。这些文件未经过真机可执行性验证。

```bash
bash scripts/r1.sh plan --task legs --output output/legs-plan
bash scripts/r1.sh plan --task single --joint left_ankle_roll_joint --output output/ankle-plan
for split in train validation; do
  bash scripts/r1.sh recording template --task legs --ankle-coordinates driver_joint \
    --output "output/legs-log/$split"
done
```

**2. 根据采集接口选择坐标。** 详见[真机日志格式与转换](docs/recording.md)。两项任务都处理双踝。驱动端已解耦时填 `driver_joint`，保留 29 轴实际指令和反馈。若保存了上下电机输出轴角，用 `motor` 模板，记录非踝 25 轴和四个已标定电机的指令与反馈。两种格式均要求实际控制在关节空间闭环。独立电机 PD 需要另建控制模型。

**3. 填入分开采集的实测数据并核对 JSON。** 保持反馈与指令在同一时钟，先读反馈，再记录本次下发目标。确认全身 PD、力矩限幅、传动惯量初值与坐标标定，保留未激励关节反馈。按计划完整截取激励段，不在日志中拼入准备或收尾动作。硬件日志按实际发送的指令检查 3 Hz 以上的离散傅里叶幅值，允许 1e-6 rad 的量化误差。电机格式检查实际电机指令，反馈和正解后的中间量保留原样。以下示例假设已填写驱动解耦的空表。

```bash
logs=(--train output/legs-log/train/log.csv --validation output/legs-log/validation/log.csv)
bash scripts/r1.sh check "${logs[@]}"
bash scripts/r1.sh fit "${logs[@]}" --output output/isaac-legs
```

`check` 报告两个时钟、样本数、指令首帧与默认姿态及编码器的差值、超出 3 Hz 的最大频谱幅值和输入哈希。它检查任务、量纲、硬限位与偏置允许的范围，拒绝所选轴的重复指令或反馈。检查无法替代对数据来源、夹具、标定与实际采集过程的确认。电机日志在 `check`、`fit`、`dual` 和 `pace-export` 中均需指定标定文件。仓库默认几何只可显式配合 `--allow-unverified-geometry` 做探索。

**4. 选择对照方式。** 默认 `--device cuda:0`，也支持 `--device cpu`。两条命令可以分别运行。

```bash
# 同一对记录，两个引擎各自拟合，再自动汇总
bash scripts/r1.sh dual "${logs[@]}" --output output/paired
# PhysX 单独评估额外的动静摩擦比
bash scripts/r1.sh fit "${logs[@]}" --backend isaac --friction-model split --output output/isaac-split
```

如两次拟合已分开完成，使用 [compare 命令](docs/compare.md) 检查可比性。也可用 `pace-export` 导出上游格式的 `chirp_data.pt`，见[格式和任务适配说明](docs/recording.md#交给-eth-pace-的自定义-xcbot-任务)。

## 代码分工

| 模块 | 职责 |
|---|---|
| [experiments.py](reproduction/r1/experiments.py)、[excitation.py](reproduction/r1/excitation.py) | 分开生成指令计划、合成记录，预检训练与验证输入 |
| [recording.py](reproduction/r1/recording.py)、[parallel_ankle](reproduction/r1/parallel_ankle/) | 解析日志、保留原始字节，统一坐标和关节顺序 |
| [pace.py](reproduction/r1/pace.py) | 参数向量变换、共享延迟、CMA-ES、训练损失 |
| [isaac_backend.py](reproduction/r1/isaac_backend.py)、[r1_model.py](reproduction/r1/r1_model.py) | 共用 V14 刚体与执行器定义，分别执行原生 PhysX 和 MuJoCo 动力学 |
| [r1_sysid.py](reproduction/r1/r1_sysid.py) | 调用训练、独立验证和归档，追踪模型与输入来源 |
| [report.py](reproduction/r1/report.py)、[compare.py](reproduction/r1/compare.py)、[r1_view.py](reproduction/r1/r1_view.py) | 逐轴参数与误差、双引擎对照、查看轨迹 |

## 姿态、激励和解耦

[并联踝建模图与公式](docs/ankle_kinematics.md) 说明坐标、正逆解和雅可比。[独立模型和验证结果](docs/ankle.md) 提供左右 URDF、MuJoCo 闭链 XML 及复核命令。[默认几何](reproduction/r1/parallel_ankle/geometry.json)采用新方案的 SolidWorks 坐标，足端球心沿 Y 相距 71 mm，沿 X 相差 3 mm。固定 55 mm 摇臂和 277、164.5 mm 精确杆长，装配初始角已计入零位球心。单关节、12 关节和当前闭链预览共用此配置。原始 V14 网格及[旧版 75 mm 配置](reproduction/r1/parallel_ankle/reference/geometry_v14_rods.json)保留供对照。实机编码器和行程仍待核验。

- [默认姿态](reproduction/r1/assets/default_pose.json) 从 mjlab 的 `HNU_R1_DEFAULT_KEYFRAME` 同步。双腿分别为 `[-0.50, 0, 0, 0.77, -0.60, 0]` rad，上半身关节为零，初速度为零。
- [激励生成器](reproduction/r1/excitation.py) 默认拟合 8 秒，从 0.2 扫至 3 Hz，峰值 0.18 rad。独立验证 6 秒，从 3 降至 0.4 Hz，峰值 0.12 rad。各轴使用不同的相位或扫频规律，首尾指令等于初始角。双向指令相对初始角均值为零。
- 不设置软限位，保留 URDF 硬限位和执行器限矩。双肩 Roll 对称振幅最多 0.08 rad。双肘和双腕 Roll 初值恰在硬限位上，使用半频波形平方生成单侧往返。非激励轴由 PD 保持，受重力和动力学耦合影响，实测角度仍可能变化。
- 对每一侧，先将 Pitch / Roll 目标逆解为上、下电机指令。关节激励和电机指令均在**指令更新时钟**上去除 3 Hz 以上的傅里叶分量。再次限带可消除逆解引入的高频谐波。将电机指令正解回关节空间，对激励轴再次限带后送入关节 PD 控制器，未选轴目标保持初值。电机反馈也经正解还原，再计算关节误差。即使只激励一个踝轴，两个电机仍需配合。
- 期望关节角、电机指令和送入 PD 的激励轨迹均检查 3 Hz 上限。正解的中间结果、物理反馈和采样保持产生的频谱镜像可能包含高频分量。反馈数据保留原始频谱。
- 主任务采用理想无质量并联传动和关节侧等效动力学。[几何参数](reproduction/r1/parallel_ankle/geometry.json) 仍为 `verified_for_r1=false`，行程和方向待实机核验。独立电机延迟和实体闭链可通过下方诊断工具核查。

| 时序 | 反馈记录间隔 | 指令更新间隔 |
|---|---:|---:|
| `--timing pace` 默认 | 2.5 ms | 2.5 ms |
| `--timing supermimic` | 5 ms | 20 ms |

## 与上游 PACE 的对应关系

本项目参考 [PACE 的优化器](https://github.com/leggedrobotics/pace-sim2real/blob/7ad0f45db5ed01103543ddc25a812fef61a998ab/source/pace_sim2real/pace_sim2real/optim/cma_es.py) 和[拟合循环](https://github.com/leggedrobotics/pace-sim2real/blob/7ad0f45db5ed01103543ddc25a812fef61a998ab/scripts/pace/fit.py)，将任务改为 XCBOT 固定台架。Isaac Lab 通过 OVPhysX 无界面运行，无需 Kit。MuJoCo 解析 URDF，提供刚体质量、惯量、零位变换和显示模型。PhysX 自行推进 USD 关节系统，写入候选 armature 和原生静摩擦、动摩擦、黏性摩擦。XCBOT 驱动用实测配置中的 PD 和对称力矩上限建模，未建模速度相关的电机力矩曲线。

- 按参数分块排列 `armature[N], damping[N], frictionloss[N], bias[N], delay[1]`。分离摩擦模式追加 `friction_ratio[N]`，动摩擦等于静摩擦乘该比值。两套引擎都支持的模式使用相同的静动摩擦幅值。机械阻尼独立于 PD 的 Kd。
- 每段从本段首帧编码器读数加候选偏置开始，初速度为零。反馈与预测编码器角均为物理角减偏置。基线为训练参数搜索范围的中点，偏置范围与训练首帧满足 URDF 硬限位的范围取交集。
- 公共指令延迟搜索 0 至 10 个反馈采样间隔，保留连续估计，回放取非负整数部分。最初缺少的指令用首帧补齐。PhysX 在每个采样间隔内默认按不超过 1.25 ms 的子步更新显式 PD，子步间保持同一目标。400 Hz 记录对应两个子步。设置 `--physx-substeps 1` 可对照单步实现。腕部低惯量候选可能振荡，尤其当手腕 Pitch / Roll 的 armature 低于 0.0005 kg·m² 时，应增加子步复核。
- 目标为每帧所选关节编码器误差的平方和，再按时间平均。仅训练记录进入优化器。默认使用 CMA-ES 分布均值回放，`sigma=0.5`、种群 8、60 代、种子 0，默认不提前停止或精修。`--estimator best`、`--refine-steps` 用于额外对照。
- 上游 [ANYmal 示例](https://github.com/leggedrobotics/pace-sim2real/blob/7ad0f45db5ed01103543ddc25a812fef61a998ab/docs/examples/anymal.md) 的规模可用 `--population 4096 --generations 200 --epsilon 0.01` 配置。按显存设置 `--batch-size`，同一代分批打分后才更新 CMA。当前默认预算用于本机调试，不能据此认定参数收敛。

## 如何判断拟合结果

在 `dual` 的输出中，优先看 `comparison/validation.png`、`comparison/per_joint.csv` 和 `comparison/comparison.json`。对比每个引擎自身的 `baseline_validation_rmse_rad` 与 `validation_rmse_rad`，检查哪些关节变差。合成数据另有 `synthetic_parameter_recovery`，列出注入延迟和逐类参数误差。即使轨迹误差下降，多个参数也可能互相补偿。

| 各引擎的文件 | 用途 |
|---|---|
| `manifest.json` | 输入哈希、模型、时钟、参数顺序与范围、CMA 均值和最优个体、最终向量与验证误差 |
| `parameters.csv`、`errors.csv` | 参数和逐轴误差，联动时公共延迟只列一次，实测日志无真值列内容 |
| `ALL_JOINTS_BEFORE_AFTER.png`、`<关节名>/before_after.png` | 训练总览与逐轴训练、验证曲线 |
| `collection.npz`、`validation.npz`、`comparison.npz` | 两次输入与预测轨迹。单关节放在关节子目录，12 轴共用根目录 |
| `<关节名>/best_parameters.json` | 最终选用的参数、离散延迟和毫秒值 |

```bash
bash scripts/r1.sh view --run output/demo-pair/isaac --split validation --joint right_knee_joint
bash scripts/r1.sh view --run output/demo-pair/mujoco --split validation --record output/replay.mp4
```

空格暂停，数字 1 / 2 / 3 切换参考、拟合前、拟合后。参考与 PhysX 模式播放存档编码器轨迹，`--audit-only` 核对显示与存档。MuJoCo 拟合前后用 `mj_step` 重算并核对结果。录制需 ffmpeg 和 EGL。

## 模型同步与辅助诊断

[模型构建](reproduction/r1/r1_model.py) 使用随仓库提供的 XCBOT V14 资产。固定头部三轴，剔除五个独立传感器质量体，保留头部质量，增加脚尖坐标系。基准质量约 74.913 kg。关节惯量、PD 和力矩上限对齐 SuperMimic，机械阻尼与反馈 Kd 分离。

[同步工具](tools/sync_xcbot.py) 默认读取同级 `../XCBOT/xcbot_v14.urdf` 和 `../supermimic_ws/mjlab_research/src/mjlab/asset_zoo/robots/hnu_r1/`。支持 `--xcbot-root` 和 `--mjlab-root`。去掉 `--check` 可更新本地资产。

```bash
bash scripts/r1.sh sync-model --check
bash scripts/r1.sh diagnostic --help
bash scripts/r1.sh diagnostic ankle-log --data data --output "output/ankle-replay-$(date +%Y%m%d-%H%M%S)"
bash scripts/r1.sh diagnostic ankle-roundtrip --data data --output "output/ankle-roundtrip-$(date +%Y%m%d-%H%M%S)"
series="output/ankle-series-$(date +%Y%m%d-%H%M%S)"
bash scripts/r1.sh diagnostic ankle-series --data data --output "$series"
bash scripts/r1.sh diagnostic ankle-workspace --series "$series" --output "$series/workspace"
bash scripts/r1.sh diagnostic parallel-demo --parameters-root output/demo-pair/mujoco --output output/ideal
bash scripts/r1.sh diagnostic closed-chain --side left --parameters-root output/demo-pair/mujoco --output output/rigid
bash scripts/r1.sh diagnostic closed-chain-view --run output/rigid --axis pitch
bash scripts/r1.sh diagnostic parallel-fit --plant closed --side left --independent-motors \
  --data output/rigid/fit_data.npz --validation output/rigid/validation_data.npz --output output/delay
```

- [左踝工作空间](docs/ankle_series.md#左踝工作空间和无解原因) 对比 71 mm 和 75 mm 的几何可达边界，提取历史关节角中左踝短杆无法闭合的 5 帧。
- [连续反馈双向验算](docs/ankle_series.md) 在相同的时间段内逐帧验算角度、速度、力矩和两侧功率，区分归档代码与实机日志。
- [踝电机角往返验证](docs/ankle_roundtrip.md) 比较同一批低速反馈经各版正解和逆解后的残差。需要 g++ 和 Eigen。
- [真机踝角复核](docs/ankle_walk.md) 对照本次 `body_control_node.log` 和 `encos_driver_node.log`。控制器换算角与历史 +6 mm 版本吻合。旧 75 mm 与新 71 mm 设计对同一批反馈的四轴正解 RMSE 为 44.227、59.094 mrad。历史日志未确认实机版本，也没有独立足姿测量。
- [并联踝](reproduction/r1/parallel_ankle/) 和[实体闭链](reproduction/r1/parallel_ankle_physics/) 的独立诊断台架保留踝装配零位，和上述两个辨识任务分开。可选 `--parameters-root` 只读取本模型已完成且非探索性的 MuJoCo 拟合中的机械参数。闭链使用 0.5 ms 积分，附加杆件质量 0.8 kg，小腿质量未扣减，电机惯量与关节侧等效惯量可能重叠。
- `parallel-fit` 读取等间隔 `time_s[N]`、`motor_command_rad[N,2]`、`motor_position_rad[N,2]` 和 JSON 标量 `metadata`。示例元数据见诊断台架生成的 `fit_data.npz`。输入为校准过的电机输出轴弧度，须同步时间戳。闭链首帧位于装配零位。真实记录标注 `hardware`，几何核验前仅能显式使用 `--allow-unverified-geometry` 做探索分析。
- [跨引擎对照](reproduction/r1/cross_engine_reference/) 使用独立环境。`cpp-check` 分别验证归档 C++ 和采用指定杆长并修正力矩映射的 C++，各自与同几何的 Python 实现比较。另有[日志时间分析](reproduction/r1/timing/)。

```bash
uv venv --python 3.10 .venv-bullet
uv pip install --python .venv-bullet/bin/python -r reproduction/r1/cross_engine_reference/requirements-reference.txt
bash scripts/r1.sh diagnostic controlled-coupling check1
bash scripts/r1.sh diagnostic verify-reference output/check1_reference
bash scripts/r1.sh diagnostic verify-controlled --output output/check1_ablation
bash scripts/r1.sh diagnostic cpp-check --eigen /usr/include/eigen3 --output output/cpp
bash scripts/r1.sh diagnostic timing-demo --output output/timing
bash scripts/r1.sh diagnostic timing-analyze --help
```

历史实验与原始封存数据见 Git 提交 `dd8ea62`。来源与许可证见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
