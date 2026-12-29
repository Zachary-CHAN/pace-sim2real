"""Build the color-coded Y rotation figure. Run python -m tools.plot_ankle_rotation."""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np

from tools.plot_ankle import INK, LIGHT, MID, ROOT, ry
from tools.plot_ankle_ik import BLUE, ORANGE, PURPLE

# Use a 3-4-5 triangle to keep the two contributions visible. Dimensions are illustrative.
V = np.array([3.0, 0.0, 4.0])
THETA = np.deg2rad(30.0)


def draw():
    mpl.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
            "mathtext.fontset": "dejavusans",
            "svg.hashsalt": "XCBOT-Ry",
        }
    )
    fig = plt.figure(figsize=(15, 9.8), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1500), ylim=(980, 0))
    ax.axis("off")

    def label(x, y, s, size=22, color=INK, ha="left", bold=False):
        ax.text(
            x,
            y,
            s,
            va="center",
            ha=ha,
            color=color,
            fontsize=size * 0.72,
            weight="bold" if bold else "normal",
            zorder=12,
        )

    def line(p, t, color=LIGHT, w=1.6, dashed=False, z=2):
        ax.plot(
            *zip(p, t),
            color=color,
            lw=0.72 * w,
            solid_capstyle="round",
            linestyle=(0, (4, 3)) if dashed else "-",
            zorder=z,
        )

    def arrow(p, t, color, w=2, head=13, dashed=False):
        p, t = np.array(p), np.array(t)
        u = (t - p) / np.linalg.norm(t - p)
        n = np.array([-u[1], u[0]])
        base = t - head * u
        line(p, base + u, color, w, dashed, 4)
        ax.add_patch(
            Polygon(
                [t, base + 0.39 * head * n, base - 0.39 * head * n],
                fc=color,
                ec=color,
                zorder=5,
            )
        )

    def axes(o, x, z):
        arrow(o + (-38, 0), o + (x, 0), MID, 1.55, 10)
        arrow(o + (0, 25), o + (0, -z), MID, 1.55, 10)
        label(*(o + (x + 9, 0)), "+X", 18, MID)
        label(*(o + (-13, -z)), "+Z", 18, MID, "right")
        ax.add_patch(Circle(o, 5.5, ec="white", fc=INK, lw=1, zorder=8))

    def angle(o, original):
        start = np.arctan2(original[1], original[0])
        t = start + np.linspace(0, THETA, 65)
        coords = o + 71 * np.column_stack([np.cos(t), np.sin(t)])
        ax.plot(*coords[:-8].T, color=INK, lw=1.5)
        arrow(coords[-10], coords[-1], INK, 1.7, 9)
        pos = o + 107 * np.array([np.cos(start + THETA / 2), np.sin(start + THETA / 2)])
        label(*pos, r"$\theta$", 25, INK, "center")

    def project(o, vec, initial, color):
        # The right angle is at the intermediate point of the two signed components.
        elbow = o + vec * np.array([0, 1] if initial == 0 else [1, 0])
        arrow(o, elbow, color, 2.6, 12)
        arrow(elbow, o + vec, color, 2.6, 12)
        u = (o - elbow) / np.linalg.norm(o - elbow)
        v = (o + vec - elbow) / np.linalg.norm(o + vec - elbow)
        line(elbow + 12 * u, elbow + 12 * (u + v), color, 1.5)
        line(elbow + 12 * v, elbow + 12 * (u + v), color, 1.5)
        arrow(o, o + vec, color, 5, 19)

    label(39, 51, "绕 Y 轴旋转，X 和 Z 分量怎样变化？", 33, bold=True)
    label(
        1461,
        52,
        "+Y 指向纸内     /     正角顺时针     /     虚线为旋转前的方向",
        20,
        MID,
        "right",
    )
    line((39, 96), (1461, 96), INK, 2.3)
    for x in (492, 983):
        line((x, 124), (x, 584))
    label(39, 139, "①   原来沿 X 的分量", 25, BLUE, bold=True)
    label(526, 139, "②   原来沿 Z 的分量", 25, ORANGE, bold=True)
    label(1015, 139, "③   将两段首尾相接", 25, PURPLE, bold=True)

    rot = ry(THETA)

    # X to the right, Z upwards. All arrows in a given panel have the same scale.
    def view(v):
        return v[[0, 2]] * np.array([1, -1])

    x0 = np.array([V[0], 0, 0])
    z0 = np.array([0, 0, V[2]])
    x = rot @ x0
    z = rot @ z0
    total = rot @ V
    np.testing.assert_allclose(x + z, total, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        total, [3 * np.sqrt(3) / 2 + 2, 0, -1.5 + 2 * np.sqrt(3)], atol=1e-12, rtol=0
    )

    o = np.array([153, 304])
    old, vec = 84 * view(x0), 84 * view(x)
    axes(o, 282, 96)
    arrow(o, o + old, BLUE, 3, 14, True)
    project(o, vec, 0, BLUE)
    angle(o, old)
    label(285, 269, r"$v_x$", 28, BLUE, "center")
    label(135, 374, r"$-v_x\sin\theta$", 23, BLUE, "right")
    label(264, 462, r"$v_x\cos\theta$", 24, BLUE, "center")
    label(39, 552, "向右的箭头转向右下方。", 21, INK)
    label(39, 585, "向下是负 Z，所以正弦项带负号。", 20, BLUE)

    o = np.array([610, 478])
    old, vec = 70 * view(z0), 70 * view(z)
    axes(o, 298, 302)
    arrow(o, o + old, ORANGE, 3, 14, True)
    project(o, vec, 1, ORANGE)
    angle(o, old)
    label(581, 328, r"$v_z$", 28, ORANGE, "center")
    label(771, 359, r"$v_z\cos\theta$", 24, ORANGE)
    label(683, 510, r"$v_z\sin\theta$", 24, ORANGE, "center")
    label(526, 552, "向上的箭头转向右上方。", 21, INK)
    label(526, 585, "向右是正 X，所以正弦项带正号。", 20, ORANGE)

    o = np.array([1084, 422])
    old, dx, dz = [61 * view(t) for t in (V, x, z)]
    axes(o, 322, 246)
    arrow(o, o + old, MID, 2.7, 14, True)
    arrow(o, o + dx, BLUE, 4.8, 17)
    arrow(o + dx, o + dx + dz, ORANGE, 4.8, 17)
    arrow(o, o + dx + dz, PURPLE, 5, 19)
    angle(o, old)
    label(*(o + old + [15, 0]), r"$\mathbf{v}$", 27, MID)
    label(*(o + dx + dz + [15, -3]), r"$\mathbf{v}^{\prime}$", 27, PURPLE)
    label(1147, 490, "①", 24, BLUE, "center", True)
    label(1314, 464, "②", 24, ORANGE, "center", True)
    label(1015, 552, "横向相加得到新的 X 分量。", 21, INK)
    label(1015, 585, "竖向一上一下，相加时保留正负号。", 20, PURPLE)

    # Each colored column acts on the input of the same color.
    line((39, 622), (1461, 622), INK, 2)
    label(39, 667, "矩阵的每一行与向量逐项相乘，再相加", 23, bold=True)
    label(1461, 667, "绕 Y 轴转动，Y 分量保持不变。", 20, MID, "right")

    def bracket(x1, x2):
        for pos, sign in [(x1, 1), (x2, -1)]:
            line((pos, 706), (pos, 863), INK, 2.2)
            for y in (706, 863):
                line((pos, y), (pos + sign * 12, y), INK, 2.2)

    rows = [730, 784, 838]

    def entry(px, i, s, color=INK):
        label(px, rows[i], s, 28, color, "center")

    label(38, 784, r"$\mathbf{v}^\prime=R_y(\theta)\,\mathbf{v}=$", 31)
    bracket(296, 638)
    bracket(669, 758)
    bracket(856, 1284)
    bracket(1370, 1461)
    for i, (left, mid, right, item, tone) in enumerate(
        [
            (r"$\cos\theta$", "0", r"$\sin\theta$", r"$v_x$", BLUE),
            ("0", "1", "0", r"$v_y$", INK),
            (r"$-\sin\theta$", "0", r"$\cos\theta$", r"$v_z$", ORANGE),
        ]
    ):
        entry(368, i, left, BLUE if i != 1 else MID)
        entry(470, i, mid, INK if i == 1 else MID)
        entry(568, i, right, ORANGE if i != 1 else MID)
        entry(713, i, item, tone)
    entry(807, 1, "=")
    entry(1327, 1, "=")
    entry(963, 0, r"$v_x\cos\theta$", BLUE)
    entry(963, 2, r"$-v_x\sin\theta$", BLUE)
    entry(1072, 0, "+")
    entry(1072, 1, r"$v_y$")
    entry(1072, 2, "+")
    entry(1181, 0, r"$v_z\sin\theta$", ORANGE)
    entry(1181, 2, r"$v_z\cos\theta$", ORANGE)
    for i, k in enumerate(("x", "y", "z")):
        entry(1416, i, rf"$v^\prime_{k}$", PURPLE)
    line((39, 894), (1461, 894))
    label(39, 934, "示例", 21, bold=True)
    label(125, 934, r"$\mathbf{v}=(3,0,4)^T,\quad \theta=+30^\circ$", 23)
    label(545, 934, rf"$v^\prime_x={x[0]:.3f}+{z[0]:.3f}={total[0]:.3f}$", 23)
    label(1015, 934, rf"$v^\prime_z={x[2]:.3f}+{z[2]:.3f}={total[2]:.3f}$", 23)
    return fig


if __name__ == "__main__":
    figure = draw()
    for ext in ("svg", "png"):
        figure.savefig(
            ROOT / f"docs/ankle_rotation.{ext}",
            dpi=205,
            metadata={"Date": None} if ext == "svg" else None,
        )
    plt.close(figure)
