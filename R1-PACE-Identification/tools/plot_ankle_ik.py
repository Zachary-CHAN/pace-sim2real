"""Plot the XCBOT lower linkage and three signed projections. Run as python -m tools.plot_ankle_ik."""

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np

from reproduction.r1.parallel_ankle.kinematics import ParallelAnkle
from tools.plot_ankle import INK, LIGHT, MID, ROOT, ry

BLUE, ORANGE, TEAL, PURPLE = "#205ea5", "#b54813", "#00786a", "#7046a6"
W, H = 1720, 1090


def example():
    """Positions in mm. e1, e2 are an orthonormal basis of the XZ plane."""
    ankle = ParallelAnkle("left")
    pose = json.loads((ROOT / "reproduction/r1/assets/default_pose.json").read_text())
    q = np.array([pose[f"left_ankle_{axis}_joint"] for axis in ("pitch", "roll")])
    A, B0 = (points[1] * 1000 for points in (ankle.A, ankle.B0))
    C = ankle._foot_points(q)[1] * 1000
    L = ankle.length[1] * 1000
    v, p = B0 - A, C - A
    rho = np.hypot(v[0], v[2])
    e1 = v[[0, 2]] / rho
    e2 = np.array([e1[1], -e1[0]])  # rotate about +Y by +pi/2
    a = p[0] * v[0] + p[2] * v[2]
    b = p[0] * v[2] - p[2] * v[0]
    c = (p @ p + v @ v - L**2) / 2 - p[1] * v[1]
    alpha = np.arctan2(b, a)
    beta = np.arccos(c / np.hypot(a, b))
    theta = alpha + beta  # branch through the assembled lower crank at zero
    B = A + ry(theta) @ v
    et = np.cos(theta) * e1 + np.sin(theta) * e2
    abc = np.array([a, b, c])
    np.testing.assert_allclose(
        abc / rho, np.array([e1, e2, et]) @ p[[0, 2]], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(np.linalg.norm(C - B), L, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        ankle.inverse(q)[1] * ankle.directions[1], theta, atol=1e-12
    )
    return q, A, B0, B, C, L, rho, abc, (e1, e2, et), theta


def draw():
    q, A, B0, B, C, L, rho, abc, (e1, e2, et), theta = example()
    p, v = C - A, B0 - A
    mpl.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
            "mathtext.fontset": "dejavusans",
            "svg.hashsalt": "XCBOT-IK",
        }
    )
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.axis("off")

    def text(x, y, s, size=21, color=INK, ha="left", bold=False):
        ax.text(
            x,
            y,
            s,
            fontsize=size * 0.72,
            ha=ha,
            va="center",
            color=color,
            weight="bold" if bold else "normal",
            zorder=12,
        )

    def line(a, b, color=LIGHT, lw=1.5, dash=False, z=2):
        ax.plot(
            *zip(a, b),
            lw=lw * 0.72,
            color=color,
            solid_capstyle="round",
            linestyle=(0, (4, 4)) if dash else "-",
            zorder=z,
        )

    def arrow(a, b, color=MID, lw=2, head=13, gap=0, dash=False):
        a, b = np.asarray(a), np.asarray(b)
        u = (b - a) / np.linalg.norm(b - a)
        n = np.array([-u[1], u[0]])
        tip = b - gap * u
        end = tip - head * u
        line(a, end + u, color, lw, dash, z=4)
        ax.add_patch(
            Polygon(
                [tip, end + 0.4 * head * n, end - 0.4 * head * n], color=color, zorder=5
            )
        )

    def pin(xy, color=INK, r=6, fill="white"):
        ax.add_patch(Circle(xy, r, lw=1.9, ec=color, fc=fill, zorder=7))

    def crank_angle(center, radius):
        # X right and Z up on the page. Positive rotation about +Y appears clockwise.
        start = np.arctan2(-e1[1], e1[0])
        t = np.linspace(start, start + theta, 48)
        arc = center + radius * np.column_stack([np.cos(t), np.sin(t)])
        ax.plot(*arc[:-7].T, color=TEAL, lw=1.6, zorder=6)
        arrow(arc[-9], arc[-1], TEAL, 2, 10)
        xy = center + (radius + 25) * np.array(
            [np.cos(start + theta / 2), np.sin(start + theta / 2)]
        )
        text(*xy, r"$\theta$", 24, TEAL, "center")

    text(44, 55, "XCBOT    并联踝逆解的几何关系", 36, bold=True)
    text(
        650,
        56,
        f"左踝下支链     /     Pitch {q[0]:.2f} rad     /     Roll {q[1]:.2f} rad".replace(
            "-", "−"
        ),
        21,
        MID,
    )
    text(W - 45, 55, r"$a\,\cos\theta+b\,\sin\theta=c$", 34, INK, "right")
    line((44, 102), (W - 44, 102), INK, 2.3)
    for x in (516, 1118):
        line((x, 130), (x, 1051))
    for x, title, hint in [
        (44, "01    支链的空间向量", "A  电机轴心     B  摇臂球心     C  脚掌球心"),
        (
            550,
            "02    在 XZ 平面上作投影",
            "有符号投影长度（mm）等于系数除以摇臂半径 ρ。",
        ),
        (
            1150,
            "03    由杆长约束求转角",
            "向量分量用 mm 表示，系数 a、b、c 的单位为 mm²。",
        ),
    ]:
        text(x, 150, title, 26, bold=True)
        text(x, 196, hint, 19, MID)

    # Oblique view: the XZ plane is undistorted. Y recedes to the lower left.
    proj = np.array([[1, -0.70, 0], [0, 0.40, -1]])

    def space(x):
        return np.array([330, 292]) + 2.62 * proj @ (x - A)

    a, b0, b, c, o = map(space, (A, B0, B, C, np.zeros(3)))
    line(a, a + [75, -43], MID, 1.7, True)
    text(411, 241, "Y 轴", 18, MID)
    line(o, c, MID, 5)
    pin(o, INK, 8)
    pin(o, INK, 2, INK)
    text(*(o + [-2, -29]), r"$O$", 23, INK, "center")
    text(*(o + [0, 32]), "踝轴交点", 17, MID, "center")
    arrow(a, b0, BLUE, 3.2, 15, 8, True)
    arrow(a, b, TEAL, 6, 19, 9)
    arrow(a, c, PURPLE, 4, 16, 50)
    line(a, c, PURPLE, 4)
    arrow(b, c, INK, 4, 17, 12)
    crank_angle(a, 78)
    pin(a, INK, 11)
    pin(a, INK, 3, INK)
    pin(b0, BLUE, 6)
    pin(b, TEAL, 7, TEAL)
    pin(c, INK, 8)
    text(*(a + [16, 21]), r"$A$", 24)
    text(*(b0 + [-16, -2]), r"$B^0$", 24, BLUE, "right")
    text(*(b + [-18, 5]), r"$B$", 25, TEAL, "right")
    text(*(c + [-19, 4]), r"$C$", 25, INK, "right")
    text(248, 261, r"$\mathbf{v}$", 26, BLUE, "center")
    text(121, 292, "零位", 18, BLUE, "right")
    line(b + 0.36 * (a - b) + [1, 6], (265, 394), TEAL, 1.6)
    text(262, 414, r"$R_y(\theta)\mathbf{v}$", 23, TEAL, "center")
    text(333, 500, r"$\mathbf{p}=C-A$", 23, PURPLE)
    text(333, 536, "轴心到脚掌球心", 18, MID)
    line((300, 505), (326, 505), PURPLE, 1.5)
    text(188, 500, r"$\mathbf{D}=C-B$", 22, INK, "right")
    text(188, 536, rf"$L={L:g}\ \mathrm{{mm}}$", 21, INK, "right")
    line((196, 505), (217, 505), INK, 1.5)
    origin = np.array([103, 713])
    for d, off, name in zip(proj.T, [(22, 0), (-6, 18), (0, -17)], ["+X", "+Y", "+Z"]):
        pt = origin + 57 * d
        arrow(origin, pt, MID, 1.8, 10)
        text(*(pt + off), name, 17, MID, "center")

    # Side view of the same linkage, showing signed distances to the projection feet.
    base = np.array([972, 303])

    def screen(xz):
        return base + 2.45 * np.array([1, -1]) * xz

    end = screen(p[[0, 2]])
    u, w, h = [screen(d * x / rho) for d, x in zip((e1, e2, et), abc)]
    for foot in (u, w, h):
        line(foot, end, MID, 1.8, True)
        d1 = (base - foot) / np.linalg.norm(base - foot)
        d2 = (end - foot) / np.linalg.norm(end - foot)
        line(foot + 13 * d1, foot + 13 * (d1 + d2), MID, 1.5)
        line(foot + 13 * d2, foot + 13 * (d1 + d2), MID, 1.5)
    arrow(base, screen(e1 * 149), MID, 1.8)
    arrow(base, screen(e2 * 27), MID, 1.8)
    arrow(base, screen(et * 174), MID, 1.8)
    text(584, 302, r"$\mathbf{e}_1$", 21, MID, "center")
    text(992, 237, r"$\mathbf{e}_2$", 21, MID)
    text(588, 559, r"$\mathbf{e}_{\theta}$", 23, MID)
    arrow(base, u, BLUE, 4.6, 15, 0)
    arrow(base, w, ORANGE, 4.6, 16, 0)
    arrow(base, h, TEAL, 4.6, 17, 0)
    arrow(base, end, PURPLE, 4, 19, 8)
    crank_angle(base, 46)
    pin(base, INK, 8)
    pin(end, INK, 7)
    pin(screen(et * rho), TEAL, 6, TEAL)
    text(993, 301, r"$A$", 24)
    text(*(screen(et * rho) + [-22, -14]), r"$B$", 22, TEAL)
    text(*(end + [-17, 5]), r"$C_{xz}$", 23, INK, "right")
    text(920, 664, r"$\mathbf{p}_{xz}$", 23, PURPLE)
    text(912, 244, r"$a\,/\,\rho$", 24, BLUE, "center")
    text(912, 275, f"{abc[0] / rho:+.2f}", 20, BLUE, "center")
    text(995, 510, r"$b\,/\,\rho$", 24, ORANGE)
    text(995, 546, f"{abc[1] / rho:+.2f}".replace("-", "−"), 20, ORANGE)
    text(705, 383, r"$c\,/\,\rho$", 25, TEAL, "center")
    text(705, 416, f"{abc[2] / rho:+.2f}", 20, TEAL, "center")
    line((721, 433), base + 0.70 * (h - base), TEAL, 1.5)
    text(563, 679, r"$\rho=\sqrt{v_x^2+v_z^2}$", 23, INK)
    text(563, 722, rf"$\rho={rho:.0f}\ \mathrm{{mm}}$", 22, INK)
    text(563, 763, "虚线表示垂线", 18, MID)
    text(*(h + [-14, -18]), r"$F$", 22, TEAL, "right")

    # Color-coded scalar coefficients and the assembled solution.
    text(1150, 265, r"$\Vert\mathbf{p}-R_y(\theta)\mathbf{v}\Vert^2=L^2$", 29)
    for y, title, formula, value, color, direction in [
        (340, "沿零位摇臂方向", r"$a=p_xv_x+p_zv_z$", abc[0], BLUE, r"$\mathbf{e}_1$"),
        (
            504,
            "将零位摇臂绕 +Y 旋转 90° 所得的方向",
            r"$b=p_xv_z-p_zv_x$",
            abc[1],
            ORANGE,
            r"$\mathbf{e}_2$",
        ),
        (
            668,
            "沿当前摇臂方向，垂足 F 在 AB 延长线上",
            r"$c=\dfrac{\Vert\mathbf{p}\Vert^2+\Vert\mathbf{v}\Vert^2-L^2}{2}-p_yv_y$",
            abc[2],
            TEAL,
            r"$\mathbf{e}_{\theta}$",
        ),
    ]:
        line((1150, y - 36), (1676, y - 36))
        text(1150, y, direction, 24, color)
        text(1198, y, title, 20, MID)
        text(1150, y + 54, formula, 26, color)
        text(
            1150,
            y + (112 if color == TEAL else 98),
            rf"$={value:.3f}\ \mathrm{{mm}}^2$",
            23,
            color,
        )

    for x1, x2 in ((44, 483), (550, 1085), (1150, 1676)):
        line((x1, 838), (x2, 838), INK, 1.9)
    text(44, 883, "向量分量   /   mm", 22, bold=True)
    text(44, 936, r"$\mathbf{v}=B^0-A$", 22, BLUE)
    text(44, 983, r"$\mathbf{p}=C-A$", 22, PURPLE)
    for y, vec, color in ((936, v, BLUE), (983, p, PURPLE)):
        text(175, y, rf"$=({vec[0]:.2f},{vec[1]:g},{vec[2]:.2f})$", 20, color)
    text(
        44,
        1030,
        r"$\mathbf{D}=\mathbf{p}-R_y(\theta)\mathbf{v},\quad \Vert\mathbf{D}\Vert=L$",
        22,
    )
    text(550, 883, "沿 Y 轴移动 A，球心间距不变", 22, bold=True)
    text(550, 938, r"$p_y-v_y=(C_y-A_y)-(B_y^0-A_y)$", 23)
    text(663, 984, rf"$= C_y-B_y^0 = {p[1] - v[1]:.1f}\ \mathrm{{mm}}$", 23)
    text(550, 1031, "A 和 B 的 Y 坐标相同时，杆长仍包含这段偏移。", 19, MID)
    text(1150, 883, "选择与装配零位连续的解", 22, bold=True)
    text(1150, 936, r"$h=\sqrt{a^2+b^2},\quad \alpha=\mathrm{atan2}(b,a)$", 23)
    text(1150, 982, r"$\theta=\alpha+\arccos(c/h)$", 24)
    text(1150, 1030, rf"$\theta={theta:.6f}\ \mathrm{{rad}}$", 27, TEAL)
    return fig


if __name__ == "__main__":
    plot = draw()
    for ext in ("svg", "png"):
        plot.savefig(
            ROOT / f"docs/ankle_ik.{ext}",
            dpi=195,
            metadata={"Date": None} if ext == "svg" else None,
        )
    plt.close(plot)
