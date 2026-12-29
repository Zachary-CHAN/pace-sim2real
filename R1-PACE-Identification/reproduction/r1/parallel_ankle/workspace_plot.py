"""Static Pitch–Roll workspace, with an enlarged view of the five logged poses."""

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from .walk_plot import _CJK

INK, SLATE, GRID = "#132D46", "#456078", "#d1dce5"
TEAL, OLD, RED = "#00756e", "#885117", "#bb3024"
BOTH, ONLY, NEITHER = "#ddf2ed", "#ffe8b9", "#edf0f5"


def panel(ax, p, cur, prev):
    ax.set_facecolor(NEITHER)
    ax.fill_between(p, *prev.T, color=ONLY, lw=0, zorder=0)
    ax.fill_between(p, *cur.T, color=BOTH, lw=0, zorder=0)
    ax.grid(color=SLATE, alpha=0.14, linewidth=0.65)
    for bound, color, style in [(prev, OLD, (0, (5, 3))), (cur, TEAL, "-")]:
        for r in bound.T:
            visible = np.abs(r) < 0.8 - 1e-10
            ax.plot(p, np.where(visible, r, np.nan), color=color, lw=2, ls=style)
    ax.tick_params(colors=SLATE, length=0, labelsize=9.7, pad=6)
    ax.set_xlabel("Pitch  俯仰角 (rad)", color=INK, fontsize=10.5, labelpad=7)
    ax.set_ylabel("Roll  横滚角 (rad)", color=INK, fontsize=10.5, labelpad=6)
    for spine in ax.spines.values():
        spine.set_color("#8ca0af")


@mpl.rc_context(
    {"font.family": _CJK, "axes.unicode_minus": True, "svg.fonttype": "path"}
)
def draw(output, pitch, current, previous, data):
    p, r = data["pitch_rad"], data["roll_rad"]
    ids = data["synced_cycle"]
    fig = Figure(figsize=(14, 10.6), facecolor="white")
    fig.text(
        0.048,
        0.944,
        "XCBOT 左踝   |   新旧方案的 Pitch–Roll 工作空间",
        fontsize=20,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.048,
        0.908,
        f"{len(ids)} 帧历史关节角均位于两条边界之间。黄色区域内，旧方案有解，新方案无法同时闭合两根连杆。",
        fontsize=12,
        color=SLATE,
    )
    legend = [
        Patch(facecolor=BOTH, label="两版均可达"),
        Patch(facecolor=ONLY, label="仅旧版可达"),
        Patch(facecolor=NEITHER, label="两版均不可达"),
        Line2D([], [], lw=2.1, color=TEAL, label="新版 71 mm"),
        Line2D([], [], lw=2.1, ls=(0, (5, 3)), color=OLD, label="旧版 75 mm"),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=7,
            color=RED,
            label="日志关节角",
        ),
    ]
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.04, 0.888),
        ncol=6,
        columnspacing=2.1,
        handlelength=2.1,
        labelcolor=INK,
        fontsize=10,
        frameon=False,
    )
    full = fig.add_axes([0.09, 0.355, 0.333, 0.44])
    detail = fig.add_axes([0.523, 0.355, 0.43, 0.44])
    for ax in (full, detail):
        panel(ax, pitch, current, previous)
    for ax, title in [
        (full, "01    双轴硬限位内的几何工作空间"),
        (detail, "02    负 Pitch、负 Roll 区域放大"),
    ]:
        ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=12, pad=13)
    full.set(
        xlim=(-0.8, 0.8),
        ylim=(-0.8, 0.8),
        xticks=np.linspace(-0.8, 0.8, 5),
        yticks=np.linspace(-0.8, 0.8, 5),
    )
    full.set_aspect("equal")
    full.axhline(0, color=SLATE, lw=0.7, alpha=0.45)
    full.axvline(0, color=SLATE, lw=0.7, alpha=0.45)
    full.text(0.04, 0.13, "两版均可达", fontsize=12, color=TEAL)
    full.plot(p, r, "o", ms=3.2, color=RED, zorder=6)
    box = (-0.8, -0.66, -0.70, -0.34)
    x0, x1, y0, y1 = box
    full.add_patch(
        Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            fill=False,
            edgecolor=RED,
            lw=1.4,
            clip_on=False,
            zorder=5,
        )
    )
    full.annotate(
        "放大区域",
        xy=(x1, (y0 + y1) / 2),
        xytext=(-0.49, -0.44),
        fontsize=10.5,
        color=RED,
        arrowprops=dict(arrowstyle="-", color=RED, lw=1.1),
    )
    detail.set(
        xlim=box[:2],
        ylim=box[2:],
        xticks=np.linspace(x0, x1, 8),
        yticks=np.arange(-0.7, -0.34, 0.05),
    )
    detail.text(
        -0.704, -0.374, "两版均可达", ha="center", va="center", color=TEAL, fontsize=11
    )
    detail.text(-0.788, -0.675, "两版均不可达", color=SLATE, fontsize=10)
    detail.text(-0.702, -0.606, "仅旧版可达", color=OLD, ha="center", fontsize=11)
    # Keep both almost coincident observations at their actual coordinates.
    labels = {
        "417": (-0.754, -0.470),
        "5125": (-0.787, -0.480),
        "5126": (-0.778, -0.550),
        "5127": (-0.739, -0.576),
        "5128": (-0.705, -0.520),
    }
    for cycle, x, y in zip(ids, p, r, strict=True):
        outer = cycle == "417"
        detail.plot(
            x,
            y,
            marker="o",
            ms=11 if outer else 6.6,
            markeredgewidth=1.35,
            mfc="none" if outer else RED,
            mec=RED if outer else "white",
            zorder=6,
        )
        detail.annotate(
            cycle,
            xy=(x, y),
            xytext=labels.get(cycle, (x, y + 0.015)),
            color=RED,
            fontsize=10.5,
            ha="center",
            va="center",
            weight="bold",
            zorder=5,
            arrowprops=dict(arrowstyle="-", shrinkA=2, shrinkB=4, color=RED, lw=1),
        )
    headers = (
        "同步周期",
        "Pitch (rad)",
        "Roll (rad)",
        "旧版 Roll 下界",
        "新版 Roll 下界",
        "旧版最短球心距",
        "新版最短球心距",
        "新版缺口",
    )
    fields = (
        "synced_cycle",
        "pitch_rad",
        "roll_rad",
        "previous_roll_min_rad",
        "current_roll_min_rad",
        "previous_lower_min_mm",
        "current_lower_min_mm",
        "current_lower_margin_mm",
    )
    positions = (0.092, 0.203, 0.32, 0.439, 0.562, 0.685, 0.805, 0.916)
    for i, (x, label) in enumerate(zip(positions, headers, strict=True)):
        fig.text(x, 0.252, label, fontsize=10.3, ha="center", color=INK, weight="bold")
        for j, num in enumerate(data[fields[i]]):
            text = str(num) if i == 0 else f"{num:.6f}" if i < 5 else f"{abs(num):.3f}"
            fig.text(
                x,
                0.216 - 0.033 * j,
                text,
                ha="center",
                color=RED if i == 7 else INK,
                fontfamily="DejaVu Sans Mono",
                fontsize=10,
            )
    for i in range(len(ids) + 1):
        y = 0.24 - i * 0.033
        fig.add_artist(Line2D([0.05, 0.95], [y, y], color=GRID, lw=0.85))
    fig.text(
        0.05,
        0.038,
        "Roll 下界为相同 Pitch 下的相切角 (rad)。表中距离指左踝短杆两端球心距 (mm)，缺口等于新版最短球心距减去 164.5 mm。未计入电机行程和机械干涉。",
        fontsize=10,
        color=SLATE,
    )
    for fmt in ("png", "svg"):
        fig.savefig(output / ("workspace." + fmt), dpi=180)
