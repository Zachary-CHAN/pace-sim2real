# XCBOT 并联踝的几何关系与解耦

[机构总图](ankle_model.svg) · [绕 Y 轴旋转](ankle_rotation.svg) · [两圆交点图](ankle_circles.svg) · [逆解符号图](ankle_ik.svg) · [几何参数](../reproduction/r1/parallel_ankle/geometry.json) · [Python 实现](../reproduction/r1/parallel_ankle/kinematics.py) · [URDF 闭环验证](ankle.md)

![XCBOT 左踝在装配零位的两条支链、默认姿态下的下摇臂运动和两侧球铰横向偏移](ankle_model.png)

沿着任意一条支链看，电机使摇臂球心 $B_i$ 绕固定轴画圆，脚掌姿态决定球心 $C_i$ 的位置。两个球心之间的距离始终等于杆长 $L_i$。**把两根杆各写一个等长约束，就能联立两个电机角和两个踝关节角。**

## 1　坐标、零位与左右脚

坐标系固定在小腿上，原点 $O$ 是 Pitch 和 Roll 轴的交点，$+X$ 向前、$+Y$ 向左、$+Z$ 向上。以下坐标相对 $O$。若要在 V14 小腿连杆坐标系中表达同一点，沿 Z 加上 $-405.68$ mm。文中长度用 mm，代码用 m。标有 ° 的角度以度表示，代码中的角度用 rad。

当前参数取自新方案的右腿 SolidWorks 坐标，左侧只对 Y 取反。脚掌球心的 Y 向间距为 71 mm，X 向相差 3 mm，空间距离为 71.063352 mm。旧 V14 网格的 75 mm 间距仅用于对照。

装配零位取 $q=(p,r)^T=(0,0)^T$、$m=(m_1,m_2)^T=(0,0)^T$。$p$ 为 Pitch，$r$ 为 Roll。辨识轨迹的起点为 $(-0.6,0)$，对应图中间的实线。上标 $0$ 始终指装配零位。

| 左踝支链 | 轴心 $A_i$ | 摇臂球心 $B_i^0$ | 脚掌球心 $C_i^0$ |
|---|---|---|---|
| 1 上电机，长杆 | (−3, −51, 276.68) | (−57.999882, −51, 276.565996) | (−58, −35.5, 0) |
| 2 下电机，短杆 | (**−6**, +51, 163.68) | (−60.999929, +51, 163.768129) | (−61, +35.5, 0) |

两根电机轴都平行于 Y。在各自轴线上取与摇臂球心等 Y 的点为 $A_i$。换点不改变轴线。电机输出轴角 $m_i$ 乘以方向系数 $s_i$ 后，才是绕统一 $+Y$ 方向的几何转角 $\theta_i$。

$$
\theta_i=s_i m_i,\qquad
s_{\mathrm L}=(-1,+1),\qquad s_{\mathrm R}=(+1,-1).
$$

右踝的三个零位点均乘以 $S=\operatorname{diag}(1,-1,1)$。只对 Y 取反，因此两侧下轴的 X 均为 −6 mm。镜像动作满足 $m_{\mathrm R}(p,-r)=-m_{\mathrm L}(p,r)$。这是模型的方向约定，实机编码器的正方向与零偏仍需核验。

## 2　用摇臂半径和杆长确定装配零位

定义 $v_i=B_i^0-A_i$。摇臂转动时沿 Y 的分量不变。球心轨迹的圆心位于电机轴上的 $H_i=A_i+v_{iy}e_y$，半径为球心到这条轴线的垂直距离。

$$
\rho_i=\sqrt{v_{ix}^2+v_{iz}^2},\qquad
\|B_i^0-A_i\|=\sqrt{\rho_i^2+v_{iy}^2},\qquad
L_i=\|B_i^0-C_i^0\|.
$$

给定 $\rho_i=55$ mm 和两杆的球心距。由于 $v_{iy}=0$，有 $H_i=A_i$。以水平指向 $-X$ 的摇臂为基准，绕 $+Y$ 转过 $\phi_i$ 后，$v_i=(-55\cos\phi_i,0,55\sin\phi_i)^T$。将其代入杆长约束，取最接近水平参考方向的交点。

| 支链 | $v_i$，mm | 半径 $\rho_i$，mm | 初始角 $\phi_i$ | 杆长 $L_i$，mm |
|---|---|---:|---:|---:|
| 1 | (−54.999882, 0, −0.114004) | 55 | −0.118763° | 277 |
| 2 | (−54.999929, 0, +0.088129) | 55 | +0.091807° | 164.5 |

初始角已包含在 $B_i^0$ 和 $v_i$ 中。电机转角从该装配零位计起，正逆解均只施加 $\theta_i=s_i m_i$。图右的 15.50 mm 是零位两球心沿 Y 的间距。即使 $v_{iy}=0$，计算杆长也要保留这一项。例如

$$
L_2\simeq\sqrt{(-60.999929+61)^2+(51-35.5)^2+163.768129^2}
\simeq164.5\ \mathrm{mm}.
$$

## 3　空间闭环方程

使用右手系、列向量。Pitch 绕固定 $+Y$ 轴，Roll 绕俯仰后的局部 $+X$ 轴。正 Pitch 使脚尖下压，正 Roll 使脚掌的 $+Y$ 一侧抬起。点坐标的旋转矩阵为

$$
R_y(t)=
\begin{bmatrix}
\cos t&0&\sin t\\
0&1&0\\
-\sin t&0&\cos t
\end{bmatrix},\qquad
R_x(t)=
\begin{bmatrix}
1&0&0\\
0&\cos t&-\sin t\\
0&\sin t&\cos t
\end{bmatrix}.
$$

### 怎样展开摇臂的旋转矩阵

把电机轴上的 $A$ 当作局部原点。零位摇臂向量为 $\mathbf v=B^0-A$，旋转后为 $\mathbf v'=B-A$。坐标轴固定，只旋转向量。侧视图中 X 向右，Z 向上，正 Y 指向纸内。按右手定则，绕正 Y 轴转正角，在图上看是顺时针。

![蓝色 X 分量转向右下，橙色 Z 分量转向右上，两者相加得到旋转后的向量](ankle_rotation.png)

[放大查看旋转矩阵图](ankle_rotation.svg) · [绘图脚本](../tools/plot_ankle_rotation.py)

图中用 $\mathbf v=(3,0,4)^T$、$\theta=+30^\circ$ 演示，方便看清两个分量。**先转每个分量，再把它们相加。**

1. **蓝色部分。** 原来沿正 X 的箭头从水平方向转过 $\theta$。水平投影为邻边 $v_x\cos\theta$，竖直投影为对边，向下取负，得到 $-v_x\sin\theta$。
2. **橙色部分。** 原来沿正 Z 的箭头从竖直方向转过同一个角。这次竖直投影才是邻边 $v_z\cos\theta$，水平投影向右，得到 $v_z\sin\theta$。
3. **紫色合向量。** 把同一轴上的投影按符号相加。绕 Y 轴转动不会改变 Y 分量，即使 $v_y$ 非零也一样。

矩阵的每一列给出一根单位坐标轴旋转后的方向。分别乘以原向量的三个分量后相加，得到

$$
\begin{aligned}
R_y(\theta)\mathbf v
&=v_x\begin{bmatrix}\cos\theta\\0\\-\sin\theta\end{bmatrix}
+v_y\begin{bmatrix}0\\1\\0\end{bmatrix}
+v_z\begin{bmatrix}\sin\theta\\0\\\cos\theta\end{bmatrix}\\[4pt]
&=\begin{bmatrix}
v_x\cos\theta+v_z\sin\theta\\
v_y\\
-v_x\sin\theta+v_z\cos\theta
\end{bmatrix}.
\end{aligned}
$$

**换回左踝下摇臂。** 本项目的零位摇臂几乎沿 $-X$，所以 $v_x$ 为负。默认姿态的几何转角 $\theta_2=-0.676409$ rad 也为负。将带符号的量直接代入，$-v_x\sin\theta_2$ 约为 $-34.430$ mm，$v_z\cos\theta_2$ 约为 $+0.069$ mm，两项合计 $-34.361$ mm。摇臂球心比轴心低约 34.36 mm。

$$
\mathbf v_2\simeq(-55.000,0,+0.088)^T\ \mathrm{mm}
\quad\longrightarrow\quad
\mathbf v'_2\simeq(-42.946,0,-34.361)^T\ \mathrm{mm}.
$$

最后加回轴心坐标 $A_2$，就得到相对踝轴交点的球心坐标 $B_2\simeq(-48.946,51,129.319)^T$ mm。计算杆向量时，直接用 $\mathbf p=C-A$ 减去上面展开的 $\mathbf v'$，即 $\mathbf D=\mathbf p-\mathbf v'$。

### 两端球心与杆长

电机端和脚掌端分别给出两个球心的位置。注意 $B_i$ 绕过 $A_i$ 的轴转动，$C_i$ 绕过 $O$ 的轴转动。

$$
B_i=A_i+R_y(\theta_i)v_i,\qquad
C_i=R_y(p)R_x(r)C_i^0.
$$

例如 $C_i^0=(x_i,y_i,0)^T$ 时，直接得到

$$
C_i=\begin{bmatrix}
x_i\cos p+y_i\sin r\sin p\\
y_i\cos r\\
-x_i\sin p+y_i\sin r\cos p
\end{bmatrix}.
$$

两根杆的向量都从 $B_i$ 指向 $C_i$。令 $D_i=C_i-B_i$，则每根杆满足

$$
\boxed{f_i(p,r,m_i)=D_i^T D_i-L_i^2=0},\qquad i=1,2.
$$

用侧视图也能做几何检查。摇臂球心在平面 $y=B_{iy}^0$ 上绕 $H_i$ 画圆。以 $C_i$ 为球心、$L_i$ 为半径的球面与该平面的截圆半径为
$\sqrt{L_i^2-(C_{iy}-B_{iy}^0)^2}$。两个圆的交点给出 $B_i$。横滚时 $C_{iy}$ 会变，所以一般不能把 XZ 投影长度当作常数。

## 4　逆解，由 Pitch、Roll 求上下电机角

给定踝姿态 $q$ 后，脚掌球心 $C$ 的位置就确定了。电机轴心 $A$ 固定在小腿上。**逆解要找的是摇臂末端的球心 $B$，让它既能接上摇臂，又能接上固定长度的连杆。** 两条支链可分别计算，下面取左踝下支链为例。

### 先找两个圆的交点，再读出转角

把脚掌固定在 Pitch = −0.6 rad、Roll = 0。想象先把短杆拆下，只转摇臂。此时可以直接量两球心 $B,C$ 的三维距离，看看 164.5 mm 的短杆能否装上。

| 摇臂从装配零位向下转过 | 两球心距离 | 与短杆相比 |
|---|---:|---|
| 30° | 171.43 mm | 两球心相距太远 |
| 38.7554° | 164.50 mm | 正好接上 |
| 40° | 163.59 mm | 两球心相距太近 |

![左图用两个圆找到摇臂球心，右图放大电机轴心处的两个夹角](ankle_circles.png)

[放大查看两圆交点图](ankle_circles.svg) · [绘图及核对程序](../tools/plot_ankle_circles.py)

**左图用两次画圆代替试转。** 摇臂长 55 mm，$B$ 必须在以 $A$ 为圆心的蓝圆上。将 $C$ 沿 Y 轴投影到摇臂平面得到 $C'$。由于两球心沿 Y 相差 15.5 mm，侧视图中连杆的投影长为

$$
BC'=\sqrt{BC^2-CC'^2}
=\sqrt{164.5^2-15.5^2}=163.7681\ \mathrm{mm}.
$$

以 $C'$ 为圆心、$BC'$ 为半径画橙圆。两个交点 $B$ 和 $B^*$ 都能接上杆。从装配零位出发，让脚掌连续转到当前姿态，原来的摇臂球心 $B^0$ 会沿蓝圆走到 $B$。另一个交点属于另一种装配。

**右图只看 A 点发出的三条线。** 蓝色虚线 $AB^0$ 表示摇臂零位，绿色实线 $AB$ 表示当前摇臂，深色虚线 $AC'$ 指向脚掌球心的投影。由已知坐标可得 $AC'=203.0254$ mm，零位方向与 $AC'$ 的夹角为 $77.4754^\circ$。三角形 $ABC'$ 的三边都已知，用余弦定理求橙色内角

$$
\angle BAC'=\arccos\left(
\frac{AB^2+AC'^2-BC'^2}{2\,AB\,AC'}
\right)=38.7200^\circ.
$$

本例绿色实线位于两条虚线之间，因此绿色转角大小为 $77.4754^\circ-38.7200^\circ=38.7554^\circ$。按绕 $+Y$ 的右手定则，从指向后方的零位向下转取负号。左下电机的方向系数为 $+1$，所以 $m_2=\theta_2=-0.676409$ rad。其他姿态要按有向角和装配分支判断，下文给出通用公式。

### 两个夹角如何对应代码中的系数

下图与上图使用相同姿态，省略支链下标。粗体 $\mathbf p=C-A$ 表示从轴心指向脚掌球心的向量，斜体 $p$ 表示 Pitch 角。图中的 $\mathbf v=B^0-A$ 从轴心指向零位摇臂球心。它们分别对应[归档 C++](../reproduction/r1/parallel_ankle/reference/CustomParallelAnkle.cpp#L55) 中的 `p`、`v`。代码里的三个标量 `A`、`B`、`C` 在图中写为小写 $a,b,c$，大写字母留给几何点。

![左踝下支链的空间向量、三个有符号投影及逆解系数](ankle_ik.png)

[放大查看矢量图](ankle_ik.svg) · [绘图及数值核对程序](../tools/plot_ankle_ik.py)

### 从三维杆长得到三个系数

杆向量满足 $\mathbf D=\mathbf p-R_y(\theta)\mathbf v$。将等长约束展开可得

$$
\|\mathbf p-R_y(\theta)\mathbf v\|^2=L^2
\quad\Longrightarrow\quad
\mathbf p^T R_y(\theta)\mathbf v=\frac{\|\mathbf p\|^2+\|\mathbf v\|^2-L^2}{2}.
$$

把不随摇臂旋转的 Y 项移到右边，得到

$$
\begin{aligned}
a&=p_xv_x+p_zv_z,\\
b&=p_xv_z-p_zv_x,\\
c&=\frac{\|\mathbf p\|^2+\|\mathbf v\|^2-L^2}{2}-p_yv_y,\\
a\cos\theta+b\sin\theta&=c.
\end{aligned}
$$

$c$ 中与 Y 有关的部分为 $\tfrac12(p_y-v_y)^2=\tfrac12(C_y-B_y^0)^2$。沿输出轴移动参考点 $A$ 时，$A_y$ 会抵消。当前姿态下 $v_y=0$，仍需计入 $C_y-B_y^0=-15.5$ mm。

### 在图中读出三个投影

令 $\mathbf p_{xz}=(p_x,p_z)^T$，在 XZ 平面内定义三个单位方向

$$
\mathbf e_1=\frac{(v_x,v_z)^T}{\rho},\qquad
\mathbf e_2=\frac{(v_z,-v_x)^T}{\rho},\qquad
\mathbf e_\theta=\cos\theta\,\mathbf e_1+\sin\theta\,\mathbf e_2.
$$

在闭合姿态，$\mathbf p_{xz}$ 沿这三个方向的有符号投影分别为

$$
\mathbf p_{xz}^T\mathbf e_1=\frac{a}{\rho},\qquad
\mathbf p_{xz}^T\mathbf e_2=\frac{b}{\rho},\qquad
\mathbf p_{xz}^T\mathbf e_\theta=\frac{a\cos\theta+b\sin\theta}{\rho}=\frac{c}{\rho}.
$$

图中 $\mathbf e_2$ 朝上，橙色投影朝下，所以 $b/\rho$ 为负。由 $C_{xz}$ 向当前摇臂所在直线作垂线，垂足为 $F$。本例 $AF=158.40$ mm，大于 $AB=55$ mm，因而 $F$ 位于 $AB$ 的延长线上。逆解时先用杆长算出 $c$，再找出能产生这一投影的摇臂方向。

### 从系数求电机角

回到两圆交点图，$\alpha$ 是从零位摇臂指向 $AC'$ 的有向角，$\beta$ 是三角形在 $A$ 处的内角。令 $d=AC'$，则 $h=\rho d$，$c=(\rho^2+d^2-BC'^2)/2$。因此代码中的 $\beta=\arccos(c/h)$ 正是上面的余弦定理。本例 $\alpha=-77.4754^\circ$，$\beta=38.7200^\circ$，所以 $\theta=\alpha+\beta=-38.7554^\circ$。

令 $h=\sqrt{a^2+b^2}$，$\alpha=\operatorname{atan2}(b,a)$。于是 $h\cos(\theta-\alpha)=c$。若 $h=0$ 方程退化，若 $|c|>h$ 则几何不可达。正常情况下有两支候选解，选取与装配零位连续的一支。

$$
\sigma=-\operatorname{sgn}\big((v\times(C^0-A))_y\big),\qquad
\theta=\operatorname{wrap}_{[-\pi,\pi)}
\left(\alpha+\sigma\arccos(c/h)\right),\qquad
\boxed{m=s\theta}.
$$

当前两条支链的 $\sigma$ 均为 $+1$。它由装配零位确定，与电机方向 $s$ 分开处理。相切时两根解重合，需要检查传动奇异性。

### 用图中下支链复算一次

在左踝 $p=-0.6,\ r=0$ 时，$C_2=(-50.345473,35.5,-34.443191)$ mm。代入下轴坐标后，

$$
\begin{aligned}
\mathbf p_2&=(-44.345473,-15.5,-198.123191)^T\ \mathrm{mm},\\
(a,b,c)&=(2421.538,-10900.670,8712.160)\ \mathrm{mm}^2,\\
\theta_2&=-1.35220025+0.67579134=-0.67640890\ \mathrm{rad}.
\end{aligned}
$$

左踝下电机 $s_2=+1$，所以 $m_2=-0.67640890$ rad。回代得 $B_2=(-48.945530,51,129.318954)$ mm，两球心相距 164.5 mm。上电机同理得到 $m_1=+0.63834854$ rad。

## 5　雅可比、速度和力矩

约定 $J=\partial m/\partial q$，行按上、下电机排列，列按 Pitch、Roll 排列。设 $e_y=(0,1,0)^T$，$e_r=R_y(p)e_x=(\cos p,0,-\sin p)^T$。对杆长约束求导，

$$
\begin{aligned}
0&=D_i^T(\dot C_i-\dot B_i),\\
\dot C_i&=(e_y\dot p+e_r\dot r)\times C_i,\\
\dot B_i&=s_i\dot m_i\, e_y\times(B_i-A_i).
\end{aligned}
$$

利用标量三重积交换顺序，第 $i$ 行为

$$
J_{i,:}=
\frac{s_i}{e_y^T[(B_i-A_i)\times D_i]}
\begin{bmatrix}
e_y^T(C_i\times D_i) & e_r^T(C_i\times D_i)
\end{bmatrix}.
$$

在默认姿态，左踝的局部雅可比约为

$$
J_{\mathrm L}(-0.6,0)=
\begin{bmatrix}
-1.085625&0.664477\\
1.173480&0.682927
\end{bmatrix}.
$$

所以在此姿态附近，单独增加 Pitch 时两电机角一减一增，单独增加 Roll 时两电机角都增加。实际映射随姿态变化。理想传动下由功率守恒得到

$$
\dot m=J\dot q,\qquad \tau_q=J^T\tau_m,\qquad
\tau_m=J^{-T}\tau_q.
$$

反向求速度和力矩时分别求解 $J\dot q=\dot m$ 和 $J^T\tau_m=\tau_q$。分母趋近零或 $J$ 病态时应停止求解，不能用固定的加减比例替代。

## 6　正解，由两个电机角还原踝姿态

对应 `ParallelAnkle.forward`。给定输出轴反馈 $m_{\rm obs}$，联立两条支链。代码用逆解函数的残差做 Newton 迭代。

$$
J(q_k)\Delta q_k=m_{\rm IK}(q_k)-m_{\rm obs},\qquad
q_{k+1}=q_k-\lambda_k\Delta q_k.
$$

默认从装配零位启动，也可传入上一帧姿态。单步范数最多 0.15 rad，试探点受 URDF 硬限位约束，无法闭合时缩小步长。电机残差最大绝对值小于 $10^{-11}$ rad 时返回，40 轮内不收敛则报错。绝对电机反馈不按整圈回绕。

### 复核与重绘

在仓库根目录执行。重绘需要 Matplotlib 能找到 Noto Sans CJK 字体。脚本读取当前几何和默认姿态，绘图前核对三维杆长、三个投影长度及正负号，并与实际逆解比较转角。

```bash
.venv/bin/python -m tools.plot_ankle
.venv/bin/python -m tools.plot_ankle_rotation
.venv/bin/python -m tools.plot_ankle_ik
.venv/bin/python -m tools.plot_ankle_circles
bash scripts/r1.sh diagnostic ankle-check --output output/ankle-report
bash scripts/r1.sh diagnostic cpp-check --eigen /usr/include/eigen3 --output output/ankle-cpp
```

独立闭环核验使用与待测配置相同的几何。切到整套 V14 网格尺寸后的变化见[尺寸差异和验证结果](ankle.md#尺寸差异)。以上各图只表示运动学关系，未标定实机零位、方向和行程。
