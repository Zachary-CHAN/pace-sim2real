"""Plot the PACE ankle dimensions and default pose. Run with python -m tools.plot_ankle."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np

from reproduction.r1.parallel_ankle.kinematics import ParallelAnkle

ROOT = Path(__file__).resolve().parents[1]
INK, MID, LIGHT = "#122d45", "#49657b", "#b9cbd6"
UPPER, LOWER = "#007670", "#b54813"
COLORS = (UPPER, LOWER)


def ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def draw():
    ankle = ParallelAnkle("left")
    pose = json.loads((ROOT / "reproduction/r1/assets/default_pose.json").read_text())
    p, r = (pose[f"left_ankle_{axis}_joint"] for axis in ("pitch", "roll"))
    if r != 0:
        raise ValueError("The pitch-only side view assumes zero default roll")
    theta = ankle.inverse([p, r]) * ankle.directions
    A, B0, C0 = (x * 1000 for x in (ankle.A, ankle.B0, ankle.C0))
    B = A + [ry(t) @ v for t, v in zip(theta, B0 - A)]
    C = C0 @ ry(p).T
    L = 1000 * ankle.length
    rho = np.linalg.norm((B0 - A)[:, [0, 2]], axis=1)
    np.testing.assert_allclose(np.linalg.norm(B - C, axis=1), L, atol=1e-10, rtol=0)

    mpl.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
            "mathtext.fontset": "dejavusans",
            "svg.hashsalt": "XCBOT",
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(16.8, 10), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1680), ylim=(1000, 0))
    ax.axis("off")

    def label(x, y, s, size=18, color=INK, align="left", bold=False):
        ax.text(
            x,
            y,
            s,
            va="center",
            ha=align,
            fontsize=size * 0.72,
            color=color,
            fontweight="bold" if bold else "normal",
            zorder=10,
        )

    def line(a, b, color=LIGHT, w=1.6, dash=False):
        ax.plot(
            *zip(a, b),
            color=color,
            lw=w * 0.72,
            solid_capstyle="round",
            linestyle=(0, (4, 4)) if dash else "-",
        )

    def arrow(a, b, color=MID, style="-|>"):
        ax.annotate(
            "",
            xy=b,
            xytext=a,
            arrowprops=dict(
                arrowstyle=style,
                color=color,
                lw=1.25,
                shrinkA=0,
                shrinkB=0,
                mutation_scale=13,
            ),
            zorder=3,
        )

    def mark(xy, kind, color, name="", dx=0, dy=0):
        if kind == "C":
            ax.add_patch(
                Polygon(
                    xy + np.array([[0, -10], [10, 0], [0, 10], [-10, 0]]),
                    ec=color,
                    fc="white",
                    lw=2.5,
                    zorder=5,
                )
            )
        else:
            radius = {"A": 11, "B": 8, "O": 9, "ref": 5}[kind]
            ax.add_patch(
                Circle(
                    xy,
                    radius,
                    ec=color,
                    fc=color if kind == "B" else "white",
                    lw=2,
                    zorder=5,
                )
            )
            if kind in ("O", "A"):
                ax.add_patch(Circle(xy, 3.7, color=color, zorder=6))
        if name:
            label(xy[0] + dx, xy[1] + dy, name, 20, color, "center", True)

    # The side and top projections stay orthographic, with no stretch of either axis.
    label(46, 55, "XCBOT   并联踝运动学", 36, bold=True)
    label(473, 56, "左踝    /    长度 mm    /    角度 rad", 19, MID)
    for x, kind, text in (
        (923, "O", "踝轴交点"),
        (1102, "A", "电机轴心"),
        (1282, "B", "摇臂球心"),
        (1468, "C", "脚掌球心"),
    ):
        mark((x, 55), kind, INK)
        label(x + 21, 55, f"{kind}  {text}", 18)
    line((46, 102), (1634, 102), INK, 2.4)
    for x in (551, 1099):
        line((x, 132), (x, 908), LIGHT, 1.2)
    for x, title, hint in (
        (46, "01    两条支链", "装配零位    p = r = 0    ·    轴测图"),
        (586, "02    下支链运动", "沿 +Y 观察    ·    XZ 投影    ·    虚线为零位"),
        (
            1134,
            "03    球铰与轴心的横向偏移",
            "沿 −Z 俯视    ·    XY 投影    ·    装配零位",
        ),
    ):
        label(x, 144, title, 24, bold=True)
        label(x, 183, hint, 18, MID)

    # Left: tilted orthographic view, fixed shafts parallel to the Y axis.
    elevation, azimuth = np.deg2rad([28, 64])
    u, v = np.cos(azimuth), np.sin(azimuth)
    proj = np.array(
        [
            [u, -v, 0],
            [-v * np.sin(elevation), -u * np.sin(elevation), -np.cos(elevation)],
        ]
    )
    origin = np.array([299, 769])

    def iso(point):
        return origin + 2.08 * proj @ point

    for direction, name, offset in (
        ([0, 0, 286], "+Z  上", (0, -19)),
        ([96, 0, 0], "+X  前", (43, 0)),
        ([0, 100, 0], "+Y  左", (-22, -19)),
    ):
        end = iso(direction)
        arrow(origin, end)
        label(*(end + offset), name, 17, MID, "center")
    ax.add_patch(Polygon([origin, *map(iso, C0)], color="#e7eff4", zorder=1))
    line(iso(C0[0]), iso(C0[1]), MID, 2.5)
    for i, color in enumerate(COLORS):
        a, b, c = map(iso, (A[i], B0[i], C0[i]))
        line(iso(A[i] * [1, 0, 1]), iso(A[i] * [1, 1.6, 1]), MID, 1.5, True)
        line(a, b, color, 10)
        line(b, c, color, 5)
        line(origin, c, MID, 2.5)
        d = 1 if i == 0 else -1
        for point, kind, y in [(a, "A", -22), (b, "B", 5), (c, "C", 16)]:
            mark(point, kind, color, kind + "₁₂"[i], d * 30, y)
        center = (b + c) / 2
        tx = center[0] + d * 27
        edge = "left" if i == 0 else "right"
        label(tx, center[1] - 15, ("上支链", "下支链")[i], 19, color, edge, True)
        label(tx, center[1] + 15, f"L{'₁₂'[i]}  {L[i]:.3f}", 17, color, edge)
    mark(origin, "O", INK, "O", -24, -18)
    label(46, 888, "A 固定在小腿上，C 随脚掌转动。", 18, MID)

    # Middle: an actual pose superimposed on the assembly datum, viewed from -Y.
    def side(point):
        return np.array([885, 718]) + np.array([2.61, -2.61]) * np.array(point)[[0, 2]]

    o = side([0, 0, 0])
    a, b0, b, c0, c = map(side, (A[1], B0[1], B[1], C0[1], C[1]))
    arrow((885, 820), (885, 223))
    arrow((628, 718), (1012, 718))
    line((885, a[1]), (1031, a[1]), LIGHT, dash=True)
    line((1015, c0[1]), (1037, c0[1]), LIGHT, dash=True)
    arrow((1031, a[1]), (1031, c0[1]), MID, "<->")
    label(1016, 536, f"{A[1, 2]:.2f} mm", 17, MID, "right")
    label(906, 231, "+Z", 18, MID)
    label(1044, 718, "+X", 18, MID)
    for start, end in ((a, b0), (b0, c0), (o, c0)):
        line(start, end, MID, 2.2, True)
    line(a, b, LOWER, 10)
    line(b, c, LOWER, 5)
    line(o, c, INK, 5)
    for center, x0, x1, radius, color in ((a, b0, b, 77, LOWER), (o, c0, c, 67, INK)):
        angles = np.linspace(
            *(np.arctan2(*(x - center)[::-1]) % (2 * np.pi) for x in (x0, x1)), 48
        )
        arc = center + radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        ax.plot(*arc.T, color=color, lw=1.5)
        arrow(arc[-7], arc[-1], color)
    mark(a, "A", LOWER, "A₂", 43, -22)
    mark(b0, "ref", MID, "B₂⁰", -37, 1)
    mark(c0, "ref", MID, "C₂⁰", -37, -19)
    mark(b, "B", LOWER, "B₂", -62, 11)
    mark(c, "C", LOWER, "C₂", -29, 12)
    mark(o, "O", INK, "O", 23, -20)
    label(751, 315, "θ₂", 20, LOWER)
    label(788, 743, "p", 20)
    label(906, 378, f"θ₂ = {theta[1]:.4f}", 17, LOWER)
    label(906, 408, f"p = {p:.2f}", 18)
    label(906, 438, "r = 0", 18)
    label(809, 533, "D₂", 20, LOWER)
    arrow(b + (c - b) * 0.18 + [27, 0], b + (c - b) * 0.75 + [27, 0], LOWER)
    label(587, 888, "两条转轴均平行于 Y，分别经过 A₂ 和 O。", 18, MID)

    # Right: upper and lower crank offsets along Y. Only the neutral pose is shown.
    def top(point):
        return np.array([1446, 445]) + np.array([3.28, -3.28]) * np.array(point)[:2]

    o = top([0, 0, 0])
    arrow((1446, 658), (1446, 222))
    arrow((1155, 445), (1598, 445))
    label(1464, 229, "+Y", 18, MID)
    label(1610, 445, "+X", 18, MID)
    for i, color in enumerate(COLORS):
        a, b, c = map(top, (A[i], B0[i], C0[i]))
        line(a, b, color, 8)
        line(b, c, color, 4)
        line(c, o, MID, 2.3)
        d = 1 if i == 0 else -1
        for point, kind, dx, dy in [
            (a, "A", 41, 0),
            (b, "B", -35, 0),
            (c, "C", -34, -6 * d),
        ]:
            mark(point, kind, color, kind + "₁₂"[i], dx, dy)
        for point in (b, c):
            line(point + [12, 0], [1546, point[1]], LIGHT, 1.4, True)
        arrow([1546, b[1]], [1546, c[1]], MID, "<->")
        label(1561, (b[1] + c[1]) / 2, f"{abs(B0[i, 1] - C0[i, 1]):.2f}", 16, MID)
    mark(o, "O", INK, "O", 21, -19)
    line((1134, 689), (1633, 689))
    for x, title in (
        (1134, "支链"),
        (1260, "轴心 X"),
        (1390, "半径 ρ"),
        (1530, "初始角 φ"),
    ):
        label(x, 726, title, 18, MID)
    for i, color in enumerate(COLORS):
        y = 771 + i * 45
        label(1134, y, ("上  1", "下  2")[i], 19, color, bold=True)
        label(1260, y, f"{A[i, 0]:+.0f}", 20, color, bold=True)
        label(1390, y, f"{rho[i]:.3f}", 19, color)
        phase = np.degrees(np.arctan2(B0[i, 2] - A[i, 2], A[i, 0] - B0[i, 0]))
        label(1530, y, f"{phase:+.4f}°", 19, color)
    dx, dy = np.abs(C0[1] - C0[0])[:2]
    label(1134, 888, f"C₁ 与 C₂ 沿 Y 相隔 {dy:g} mm，沿 X 相差 {dx:g} mm。", 18, MID)
    line((46, 930), (1634, 930), INK, 1.8)
    label(46, 964, "闭环约束", 19, bold=True)
    label(159, 964, r"$B_i=A_i+R_y(\theta_i)\,v_i$", 21)
    label(501, 964, r"$C_i=R_y(p)\,R_x(r)\,C_i^0$", 21)
    label(862, 964, r"$D_i=C_i-B_i,\quad\Vert D_i\Vert=L_i$", 21)
    label(1634, 964, "PACE 默认几何    /    未经实机标定", 17, MID, "right")
    return fig


if __name__ == "__main__":
    figure = draw()
    for ext in ("svg", "png"):
        figure.savefig(
            ROOT / f"docs/ankle_model.{ext}",
            dpi=160,
            metadata={"Date": None} if ext == "svg" else None,
        )
    plt.close(figure)
