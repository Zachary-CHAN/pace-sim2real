"""Time-domain replay plots for the two independent MOTION records."""

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

from .walk_plot import _CJK

INK, GREY, TEAL, VIOLET, RED = "#132D46", "#536881", "#007F80", "#7355A0", "#D04627"
LABELS = ("角度  (rad)", "速度  (rad/s)", "力矩  (N·m)")


@mpl.rc_context({"font.family": _CJK, "axes.unicode_minus": False})
def draw(output, elapsed, selected, motor, forward):
    """Separate the acquisition segments. Exact zeros have no position on a log scale."""
    versions = (
        ("current", "当前 71 mm", TEAL),
        ("previous", "上一版 75 mm", VIOLET),
        ("legacy", "归档 +6 mm", RED),
    )
    for residual in (False, True):
        title = (
            "四个踝电机每帧的最大绝对回算误差"
            if residual
            else "左踝上电机的实测反馈与回算结果"
        )
        subtitle = (
            "每帧取四轴误差绝对值的最大值。纵轴为对数刻度，恰好为零的点不绘制。"
            if residual
            else "电机 → 关节 → 电机，三个量使用同一时刻的反馈。71 mm 与 75 mm 的回算曲线和输入重合。"
        )
        fig = Figure(figsize=(max(9, 6.8 * len(selected)), 8.5), facecolor="white")
        grid = fig.add_gridspec(
            3,
            len(selected),
            left=0.092,
            right=0.973,
            bottom=0.098,
            top=0.749,
            hspace=0.245,
            wspace=0.098,
        )
        fig.text(0.038, 0.936, title, size=18, color=INK, weight="bold")
        fig.text(0.038, 0.887, subtitle, size=11, color=GREY)
        if residual:
            styles = {label: dict(color=c, lw=1.35) for k, label, c in versions}
        else:
            styles = {
                "驱动反馈（控制器记录）": dict(color=INK, lw=3.2),
                "当前 71 mm": dict(
                    color=TEAL,
                    lw=0,
                    marker="o",
                    ms=4,
                    markerfacecolor="white",
                    markeredgewidth=1.2,
                ),
                "上一版 75 mm": dict(color=VIOLET, lw=1.7, ls="--"),
                "归档 +6 mm": dict(color=RED, lw=1.55, ls=(0, (3, 2))),
            }
        fig.legend(
            handles=[Line2D([], [], label=k, **style) for k, style in styles.items()],
            loc="upper left",
            bbox_to_anchor=(0.031, 0.874),
            ncol=4,
            frameon=False,
            fontsize=10,
            labelcolor=INK,
            columnspacing=2.5,
        )
        first = {}
        for col, ids in enumerate(selected):
            t = elapsed[ids]
            fig.text(
                grid[0, col].get_position(fig).x0,
                0.765,
                f"第 {col + 1} 段    {t[0]:.3f} – {t[-1]:.3f} s    ·    {len(t)} 帧",
                size=11,
                color=INK,
                weight="bold",
            )
            for j, units in enumerate(LABELS):
                ax = fig.add_subplot(grid[j, col], sharey=first.get(j))
                if not col:
                    first[j] = ax
                    ax.set_ylabel(units, color=INK, fontsize=10)
                else:
                    ax.tick_params(labelleft=False)
                if residual:
                    for k, label, _ in versions:
                        err = abs(forward[k][1][ids, j] - motor[ids, j]).max(1)
                        ax.plot(t, np.where(err > 0, err, np.nan), **styles[label])
                    ax.set_yscale("log")
                    ticks = [-16, -12, -8, -4, 0] if j == 2 else [-16, -13, -10, -7, -4]
                    ax.set_ylim(1e-18, 1e3 if j == 2 else 1e-3)
                    ax.yaxis.set_major_locator(FixedLocator(10.0 ** np.asarray(ticks)))
                    ax.yaxis.set_major_formatter(
                        FuncFormatter(lambda v, _: f"$10^{{{round(np.log10(v))}}}$")
                    )
                else:
                    ax.plot(t, motor[ids, j, 0], **styles["驱动反馈（控制器记录）"])
                    for k, label, _ in reversed(versions):
                        ax.plot(
                            t,
                            forward[k][1][ids, j, 0],
                            markevery=max(1, len(ids) // 22),
                            **styles[label],
                        )
                    ax.yaxis.set_major_locator(MaxNLocator(5))
                ax.set_xlim(t[0], t[-1])
                ax.xaxis.set_major_locator(MaxNLocator(6))
                ax.tick_params(
                    labelsize=9, labelbottom=j == 2, colors=GREY, length=0, pad=5
                )
                ax.spines[:].set_visible(False)
                ax.set_axisbelow(True)
                ax.grid(color="#E1E8EE", lw=0.8)
                if j == 2:
                    ax.set_xlabel(
                        "距本段首帧的时间  (s)", size=10, color=GREY, labelpad=6
                    )
        fig.savefig(output / ("errors.png" if residual else "replay.png"), dpi=150)
