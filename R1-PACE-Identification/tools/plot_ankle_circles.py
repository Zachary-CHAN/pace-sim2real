"""Draw the inverse problem as two circles, using the same pose as plot_ankle_ik."""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np

from tools.plot_ankle import INK, LIGHT, MID, ROOT, ry
from tools.plot_ankle_ik import BLUE, ORANGE, TEAL, example


def intersections():
    """Construct both possible ball centers in the crank plane, in mm."""
    q, A, B0, expected, C, L, r, _, _, theta = example()
    C1 = C.copy()
    C1[1] = B0[1]
    offset = C1[1] - C[1]
    length = np.sqrt(L**2 - offset**2)
    d = np.linalg.norm(C1 - A)
    axis = (C1 - A) / d
    normal = np.cross([0, 1, 0], axis)
    along = (r**2 + d**2 - length**2) / (2 * d)
    height = np.sqrt(r**2 - along**2)
    B = A + along * axis + height * normal
    other = A + along * axis - height * normal
    angle = np.arccos(np.dot(B0 - A, axis) / r)
    inside = np.arccos(along / r)
    for point in (B, other):
        np.testing.assert_allclose(
            [
                np.linalg.norm(point - A),
                np.linalg.norm(point - C1),
                np.linalg.norm(point - C),
            ],
            [r, length, L],
            rtol=0,
            atol=1e-10,
        )
    np.testing.assert_allclose(B, expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(inside - angle, theta, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        A + ry(-angle - inside) @ (B0 - A), other, rtol=0, atol=1e-10
    )
    return q, A, B0, B, other, C1, r, L, offset, length, d, angle, inside


def draw():
    q, A, B0, B, other, C1, r, L, offset, length, d, angle, inside = intersections()
    change = angle - inside
    mpl.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
            "mathtext.fontset": "dejavusans",
            "svg.hashsalt": "XCBOT-circles",
        }
    )
    fig = plt.figure(figsize=(13.6, 8.9), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1360), ylim=(890, 0))
    ax.axis("off")

    def text(x, y, s, size=22, color=INK, ha="left", bold=False):
        ax.text(
            x,
            y,
            s,
            va="center",
            ha=ha,
            color=color,
            fontsize=0.72 * size,
            weight="bold" if bold else "normal",
            zorder=11,
        )

    def line(p, t, color=MID, w=1.5, dash=False):
        ax.plot(
            *zip(p, t),
            color=color,
            lw=0.72 * w,
            solid_capstyle="round",
            linestyle=(0, (4, 4)) if dash else "-",
            zorder=4,
        )

    def dot(p, c, r=7, hollow=False):
        ax.add_patch(
            Circle(
                p,
                r,
                fc="white" if hollow else c,
                ec=c if hollow else "white",
                lw=1.9,
                zorder=7,
            )
        )

    text(42, 53, "杆长固定，摇臂要转到哪里？", 34, bold=True)
    text(
        1318,
        55,
        f"XCBOT  左踝下支链     /     Pitch {q[0]:.2f} rad     /     Roll {q[1]:.0f} rad".replace(
            "-", "−"
        ),
        21,
        MID,
        "right",
    )
    line((42, 98), (1318, 98), INK, 2)
    line((676, 128), (676, 849), LIGHT)
    text(42, 142, "先找到摇臂球心 B", 27, bold=True)
    text(714, 142, "再看摇臂从零位转过多少", 27, bold=True)

    # Project C onto the crank plane. The orange circle extends beyond this view.
    center = np.array([349, 322])
    scale = 1.78

    def view(p):
        return center + scale * (p - A)[[0, 2]] * [1, -1]

    a, b, b2, c = map(view, (A, B, other, C1))
    ax.add_patch(Circle(a, r * scale, fc="#f1f7fd", ec="none", zorder=1))
    ax.add_patch(Circle(a, r * scale, fc="none", ec=BLUE, lw=2.0, zorder=1.9))
    t = np.linspace(-2.51, -0.61, 200)
    arc = c + length * scale * np.column_stack([np.cos(t), np.sin(t)])
    ax.plot(*arc.T, color=ORANGE, lw=2.2, zorder=2)
    ax.add_patch(Polygon([a, b, c], fc="#e3f3f0", zorder=1.5))
    line(a, b2, MID, 2, True)
    line(b2, c, MID, 2, True)
    line(a, c, INK, 1.9, True)
    line(a, b, TEAL, 6)
    line(b, c, ORANGE, 4)
    dot(a, INK, 9, True)
    dot(a, INK, 3)
    dot(b, TEAL, 10)
    dot(b2, MID, 8, True)
    dot(c, ORANGE, 9, True)
    dot(c, ORANGE, 3)
    text(*(a + [14, -18]), "A", 24, INK, bold=True)
    text(*(b + [-21, -23]), "B", 26, TEAL, "right", True)
    text(*(b2 + [34, -4]), "B*", 22, MID, bold=True)
    text(*(c + [0, 32]), "C′", 25, ORANGE, "center", True)
    text(45, 251, "摇臂绕 A 转动", 21, BLUE, "left", True)
    text(45, 286, rf"$AB={r:.0f}\ \mathrm{{mm}}$", 21, BLUE)
    line((202, 262), a + scale * r * np.array([-0.86, -0.51]), BLUE)
    text(47, 525, "从 C′ 量出杆长投影", 20, ORANGE, "left", True)
    text(47, 559, rf"$BC^\prime={length:.2f}\ \mathrm{{mm}}$", 21, ORANGE)
    line((184, 498), b + 0.35 * (c - b) + [-7, 0], ORANGE)
    text(416, 525, "B* 也能接上杆", 21, MID)
    text(416, 561, "但对应另一种装配", 21, MID)
    line((434, 500), b2 + [8, 15], MID, 1.6)
    text(373, 641, rf"$AC^\prime={d:.2f}\ \mathrm{{mm}}$", 21, INK)
    line((363, 639), a + 0.86 * (c - a), INK, 1.3)

    # Magnified view of the two adjacent angles about A, preserving XZ aspect.
    ref = (B0 - A)[[0, 2]] * [1, -1] / r
    start = np.arctan2(ref[1], ref[0])
    origin = np.array([1186, 285])

    def ray(t, radius):
        return origin + radius * np.stack(
            [np.cos(start - t), np.sin(start - t)], axis=-1
        )

    def sector(low, high, fill, color, label):
        ts = np.linspace(low, high, 65)
        ax.add_patch(Polygon([origin, *ray(ts, 268)], fc=fill, zorder=1))
        ax.plot(*ray(ts, 114).T, lw=2, color=color, zorder=3)
        text(*ray((low + high) / 2, 196), label, 26, color, "center", True)

    sector(0, change, "#e2f4f0", TEAL, f"{np.degrees(change):.2f}°")
    sector(change, angle, "#fdf0df", ORANGE, f"{np.degrees(inside):.2f}°")
    zero, now, foot = ray(0, 320), ray(change, 320), ray(angle, 370)
    line(origin, zero, BLUE, 3, True)
    line(origin, foot, INK, 2.3, True)
    line(origin, now, TEAL, 6)
    dot(origin, INK, 10, True)
    dot(origin, INK, 3)
    dot(zero, BLUE, 7, True)
    dot(now, TEAL, 9)
    text(*(origin + [20, -12]), "A", 25, bold=True)
    text(*(zero + [-17, -2]), "B⁰", 24, BLUE, "right", True)
    text(943, 250, "摇臂零位", 21, BLUE)
    text(*(now + [-17, 9]), "B", 25, TEAL, "right", True)
    text(*(now + [-22, 46]), "当前摇臂", 21, TEAL, "right")
    text(*(foot + [14, 6]), "指向 C′", 21, INK)
    t = np.linspace(0, angle, 100)
    ax.plot(*ray(t, 85).T, color=INK, lw=1.25)
    line((1226, 426), ray(0.94, 85), INK, 1.5)
    text(1233, 452, "总夹角", 20, INK, "center")
    text(1233, 484, f"{np.degrees(angle):.2f}°", 23, INK, "center", True)
    text(714, 618, "用三条边求出内角", 21, ORANGE)
    text(714, 662, rf"$\angle BAC^\prime={np.degrees(inside):.2f}^\circ$", 23, ORANGE)

    for left, right in ((42, 642), (714, 1318)):
        line((left, 726), (right, 726), INK, 1.8)
    text(42, 771, "侧视图中，C′ 是脚掌球心 C 的投影。", 21)
    text(
        42,
        826,
        rf"$\sqrt{{{L:g}^2-{abs(offset):g}^2}}={length:.2f}\ \mathrm{{mm}}$",
        26,
        ORANGE,
    )
    text(
        714,
        773,
        f"{np.degrees(angle):.2f}°  −  {np.degrees(inside):.2f}°  =  {np.degrees(change):.2f}°",
        30,
        TEAL,
        bold=True,
    )
    text(714, 831, "左下电机从零位向下转取负号。", 20, MID)
    text(1316, 831, rf"$\theta=-{change:.6f}\ \mathrm{{rad}}$", 23, TEAL, "right")
    return fig


if __name__ == "__main__":
    fig = draw()
    for ext in ("svg", "png"):
        fig.savefig(
            ROOT / f"docs/ankle_circles.{ext}",
            dpi=180,
            metadata={"Date": None} if ext == "svg" else None,
        )
    plt.close(fig)
