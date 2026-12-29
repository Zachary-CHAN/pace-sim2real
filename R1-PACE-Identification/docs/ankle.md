# XCBOT 并联踝模型及运动学验证

**默认模型已切换到 SolidWorks 的 71 mm 新设计。** 方案二固定电机轴线、脚掌球心和 55 mm 摇臂，用精确的 277 mm、164.5 mm 球心距求出摇臂零位。右腿数据来自用户提供的设计坐标，左腿对 Y 取反。旧 V14 仍保留为 75 mm 设计的独立基准。历史[控制器日志](ankle_walk.md)未记录独立足姿，无法据此判断装机版本。

[运动学建模图和公式推导](ankle_kinematics.md) · [高清图](ankle_model.png) · [矢量图](ankle_model.svg)

## 模型

当前模型可通过[指定杆长的几何复核](#指定杆长的几何复核)生成左右踝 URDF 和 MJCF。预览命令默认显示 71 mm 设计。下表中的静态文件保留原始 **75 mm V14 网格基准**，便于复现旧实验。

| 部位 | URDF 树 | MJCF 闭链 |
|---|---|---|
| 左踝 | [left_ankle.urdf](../reproduction/r1/assets/ankle/left_ankle.urdf) | [left_ankle.xml](../reproduction/r1/assets/ankle/left_ankle.xml) |
| 右踝 | [right_ankle.urdf](../reproduction/r1/assets/ankle/right_ankle.urdf) | [right_ankle.xml](../reproduction/r1/assets/ankle/right_ankle.xml) |

请保留同目录下的 `meshes/`。单侧模型的根节点是 `*_knee_link`，即膝轴以下的小腿。保留 V14 的俯仰连杆、横滚连杆和脚掌网格。原模型中脚掌与 `*_ankle_roll_link` 是一个刚体。俯仰轴位于小腿原点正下方 405.68 mm，沿 Y，横滚轴与其相交，沿局部 X。两个关节均保留原始 ±0.8 rad 硬限位。

参考 [feidedao 的解析解与 MuJoCo 对照方法](https://github.com/feidedao/Parallel_Ankle_Joint/tree/1305e884a0ddfde147272985b477952cb1cc4dc6) 和[天工示例的两条闭合约束](https://github.com/feidedao/Parallel_Ankle_Joint/blob/1305e884a0ddfde147272985b477952cb1cc4dc6/5_tiangong/urdf/TG10-00.xml#L95-L98)。尺寸来自用户给出的 SolidWorks 坐标和本机 XCBOT 资产，未移植 G1 或天工的尺寸及动力学参数。

- 原小腿 STL 含两个静止的输出法兰及摇臂。沿两侧离中面 24 mm 的法兰接缝分离摇臂并封口，保留原装配姿态。旧基准的脚掌和 Pitch 网格与原文件逐字节相同。原始 STL 未包含跨越小腿的两根传动杆，按两端球心重建为圆柱。
- URDF 用树表示，足端球铰断开，`*_rod_tip` 和 `*_foot_tip` 是一对待重合的球心。每个摇臂末端用相交的两个被动转轴表示杆方向，省略不改变球心位置的杆轴自转。单独在 URDF 中改变 Pitch、Roll 不会自动带动电机，显示完整姿态时需要一并求出两个电机角和四个被动关节角。
- MJCF 用两条 `connect` 连接两对球心，8 个广义坐标受 6 个位置约束，常规姿态下有 2 个自由度。模型固定小腿，关闭重力及接触，适合检查运动学。原三个连杆的惯性沿用 URDF，新增摇臂和连杆惯性仅采用台架假设，固定小腿质量未扣除摇臂。原小腿保留少量非流形边，网格仅供外观和几何核对。不能从此模型直接推断传动惯量或碰撞安全性。

## 尺寸差异

以踝轴交点为原点，装配零位为 Pitch = Roll = 0。以下是右踝 XYZ，单位 mm。左踝对 Y 取反。A 取输出轴上与 B 等 Y 的参考点。B 是摇臂球心，C 是足端球心。

| 点 | 新设计 71 mm，按精确杆长闭合 | 旧设计 75 mm，按精确杆长闭合 |
|---|---|---|
| A₁ | −3, +51, 276.68 | −3, +53, 276.68 |
| B₁ | −57.999882, +51, 276.565996 | −57.999846, +53, 276.549726 |
| C₁ | −58, +35.5, 0 | −55, +37.5, 0 |
| A₂ | −6, −51, 163.68 | −6, −53, 163.68 |
| B₂ | −60.999929, −51, 163.768129 | −60.999996, −53, 163.658181 |
| C₂ | −61, −35.5, 0 | −55, −37.5, 0 |

新设计的 C₁、C₂ 横向相隔 71 mm，前后相差 3 mm。按三维坐标计算，直线距离为 71.063352 mm。两条支链各自的 B、C 之间仍有 15.5 mm 横向偏移。仅移动轴上的参考点 A 不改变运动学，方案变更还改变了 B、C 的实际位置。

- [默认几何](../reproduction/r1/parallel_ankle/geometry.json)用于单关节、下肢 12 关节、独立预览与闭链台架。方向系数按上、下电机排列，左踝 [−1,+1]，右踝 [+1,−1]。
- [上一版几何](../reproduction/r1/parallel_ankle/reference/geometry_v14_rods.json)保留 75 mm 设计和精确杆长的组合作为回归对照。[原始网格配置](../reproduction/r1/assets/ankle/geometry.json)按 V14 STL 球心取整，推算杆长约 277.130、164.522 mm，来源见[拟合记录](../reproduction/r1/assets/ankle/mesh_fit.json)。
- [当前 C++](../reproduction/r1/parallel_ankle/reference/CustomParallelAnkle_torque_fixed.cpp)根据新设计独立计算 B₁、B₂，正解直接求两杆的闭环方程。[归档 C++](../reproduction/r1/parallel_ankle/reference/CustomParallelAnkle.cpp)继续保留下轴 X = +6 mm 的历史实现。旧轨迹和旧日志应匹配当时的几何文件。

## 指定杆长的几何复核

若两条摇臂均取水平，BC 分别为 277.113826 和 164.412264 mm。固定 A 与 C，并以水平指向 −X 的摇臂为参考，按绕 +Y 的右手定则取角度。选摇臂圆和杆长球面最接近水平的交点。

$$
B_i^0=A_i+(-55\cos\phi_i,0,55\sin\phi_i)^T,\qquad
\|B_i^0-C_i^0\|=L_i.
$$

上下摇臂装配角分别为 **−0.118763°、+0.091807°**。角度已计入配置的 B₁、B₂，装配零位对应模型电机角 0。实机编码器零偏、方向、减速比和行程仍待实测，保留 `verified_for_r1=false`。

[复核脚本](../tools/check_ankle_rods.py)从右侧设计点独立重算两侧几何，并与默认配置核对。新目录中生成 `geometry.json`、两侧 URDF、闭链 XML、网格和 `report.json`。旧 V14 原件保持不变。导出时只在网格副本上移动球头和颈部，保持法兰位置，补偿 8 mm 轴向偏移与零位相位。新模型的安装座外形仅供示意，整机原始 URDF 和惯量仍沿用 V14，没有从新装配图重建。MuJoCo 导入后重新拟合 4 个球面，与约束点最大差小于 0.000002 mm。这一数值只验证生成的可视化和几何约束对齐。

```bash
# 有原始 XCBOT 资产时可重新拟合并核对已有记录
.venv/bin/python tools/extract_ankle_meshes.py --xcbot-root ../XCBOT --check
# 下列命令只依赖项目内已核对的网格与拟合记录
out="output/ankle-rods-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m tools.check_ankle_rods --output "$out"
bash scripts/r1.sh plan --task legs --output "$out/plan"
```

要在 MuJoCo 查看新方案的闭链，沿用上一步的输出目录。右踝和左踝分别对应 `right_ankle.xml` 和 `left_ankle.xml`。同名 URDF 供独立求解器使用。

```bash
.venv/bin/python -m mujoco.viewer --mjcf "$out/right_ankle.xml"
```

## 验证方法及结果

[独立求解器](../reproduction/r1/parallel_ankle/validation.py) 直接读取 URDF 中球心坐标和关节轴，用 MuJoCo 提供的刚体位置和点雅可比消除六个球心坐标残差。逆解固定 Pitch、Roll，求两个电机角和四个被动角。正解固定两个电机角，求 Pitch、Roll 和四个被动角。独立求解都不使用待测解耦函数作为初值。另用摇臂圆与连杆球面的相交条件判定几何可达性，并检查 MJCF 的六行约束残差。

两侧各在 [−0.8, +0.8] rad 内按 0.04 rad 间隔取 41 × 41 个姿态，另从 [−0.4, +0.4] rad 的电机空间独立取 17 × 17 组输入。以下为两侧最大绝对误差，含独立电机采样。

| 几何 | 每侧可达 | 每侧不可达 | 逆解 rad | 正解 rad | 雅可比元素 |
|---|---:|---:|---:|---:|---:|
| 71 mm 默认 | 1583 | 98 | ≤ 3.18e−12 | ≤ 4.52e−13 | ≤ 3.19e−9 |
| V14 网格 | 1632 | 49 | ≤ 4.0e−13 | ≤ 4.1e−13 | ≤ 6.4e−11 |

默认配置与 V14 网格闭链 MJCF 的球心约束分量误差最大分别约 1.97e−14 m 和 1.9e−14 m。这里的误差衡量数学模型的一致性，未考虑实际行程、干涉、弹性或间隙。原正解从零初值出发，在左踝 (−0.79, +0.58) rad 等可达边界姿态会因中间迭代越出可达区域而报错。现已按装配零位固定逆解分支，对越界迭代单独回退，同时拒绝整圈错位的输出轴角。

**跨几何对照**　固定 Pitch = −0.6、Roll = 0 rad，将每套配置的左踝逆解代入同一个 V14 网格模型。下表的残差为两端球心间距减去网格模型中的短杆公称长度。右踝的两个电机角分别反号，残差不变。

| 几何 | 上电机 rad | 下电机 rad | 短杆残差 mm |
|---|---:|---:|---:|
| 归档 +6 mm | +0.601157 | −0.481250 | +5.720 |
| 改前 −6 mm | +0.601157 | −0.597812 | +0.101 |
| 旧 75 mm 精确杆长 | +0.600483 | −0.600072 | −0.00335 |
| 新 71 mm 精确杆长 | +0.638349 | −0.676409 | −3.43062 |
| V14 网格 | +0.600000 | −0.600000 | 0.000 |

表中短杆残差来自跨版本混用。右踝在默认姿态的电机角为 [−0.638349,+0.676409] rad。将 71 mm 方案的电机角直接代入旧 V14 网格模型时，两杆长度各差 −1.72532 和 −3.43062 mm。两套几何共同可达 1,583 点，仅旧网格可达 49 点，只有新模型可达的点为 0。共同可达点的上、下电机角最大差约 0.17721、0.33913 rad。

**行程待核实**　默认 8 秒下肢 12 轴计划最高 3 Hz，默认配置的峰值约 1.026 rad，出现在右下电机。旧 75 mm 精确杆长版本峰值约 0.907 rad。设备配置中的 ±0.8 rad 字段所指轴和零位尚未确认，`motor_limits_rad` 仍为空。以上仅为离线轨迹，不代表实机可用行程。

## 复跑

在项目根目录执行，验证时指定新输出目录。`validation.json` 中 `configured` 和 `mesh` 分别表示默认配置与网格配置。`geometry_difference.csv` 逐点列出共同可达姿态的电机角差和杆长残差。预览以每帧闭环求解的姿态渲染，视频插值只用于展示。

```bash
bash scripts/r1.sh diagnostic ankle-urdf --check  # 检查旧 75 mm V14 资产
out="output/ankle-check-$(date +%Y%m%d-%H%M%S)"
bash scripts/r1.sh diagnostic ankle-check --output "$out"
bash scripts/r1.sh diagnostic ankle-preview --side left --video --output "$out/preview"
bash scripts/r1.sh diagnostic ankle-preview --side right --video --output "$out/preview"
```

加上 `--v14` 可预览原始 75 mm 网格。网格已经随项目提供。只有重新提取时才需要外部 XCBOT 目录。下面第一条命令复核原始网格，去掉 `--check` 可重新提取。第二条从项目内的 URDF、旧网格几何和网格生成两侧 URDF 与 XML。

```bash
.venv/bin/python tools/extract_ankle_meshes.py --xcbot-root ../XCBOT --check
bash scripts/r1.sh diagnostic ankle-urdf
```

若要离线查看 V14 旧网格几何对计划的影响，可显式选择该文件。

```bash
bash scripts/r1.sh plan --task legs --geometry reproduction/r1/assets/ankle/geometry.json \
  --output output/legs-mesh-plan
```
