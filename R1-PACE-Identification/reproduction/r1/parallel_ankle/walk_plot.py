"""Static ankle-angle comparison of motor feedback and controller output."""

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

_FONTS = {font.name for font in fontManager.ttflist}
_CJK = next(
    (name for name in ("Noto Sans CJK SC", "Noto Sans CJK JP") if name in _FONTS), "sans-serif"
)


@mpl.rc_context({"font.family": _CJK})
def draw(output, segment, time, fresh, paired, q, legacy, previous, current):
    """Pair each angle trace with the signed effect of the geometry change."""
    ink, muted, accent = "#172C40", "#526579", "#007F86"
    models = (legacy, previous, current)
    common = (fresh & paired)[:, None] & np.isfinite(q)
    for model in models:
        common &= np.isfinite(model)
    delta = np.where(common, 1000 * (current - previous), np.nan)
    labels = ("左踝俯仰", "左踝横滚", "右踝俯仰", "右踝横滚")
    segments = np.unique(segment)
    fig = Figure(figsize=(max(14, 7 * len(segments)), 14.5), facecolor="white")
    grid = fig.add_gridspec(
        4, len(segments), left=0.086, right=0.974, bottom=0.113, top=0.825, hspace=0.37, wspace=0.09
    )
    fig.text(
        0.04, 0.963, "XCBOT   |   踝关节正解与控制器日志对照", size=18, weight="bold", color=ink
    )
    fig.text(
        0.04,
        0.936,
        "同一组电机反馈，三套正解。日志未标明硬件版本，控制器踝角也由电机角解算，缺少独立的足部姿态测量。",
        size=11,
        color=muted,
    )
    traces = [
        dict(color=ink, lw=2.4, label="控制器日志"),
        dict(color="#F5A634", lw=1.35, ls=(0, (3, 2)), label="历史  下轴 X = +6 mm"),
        dict(color="#754CA1", lw=1.1, ls=(0, (4, 3)), zorder=3, label="旧方案  足端 Y 间距 75 mm"),
        dict(color=accent, lw=2.0, label="新方案  足端 Y 间距 71 mm"),
    ]
    missing = dict(marker="o", ms=4.5, mfc="none", color="#72879A", ls="none", label="驱动未匹配")
    rejected = dict(marker=".", ms=5, color="#C14248", ls="none", label="日志角超限")
    fig.legend(
        handles=[Line2D([], [], **style) for style in [*traces, missing, rejected]],
        loc="upper left",
        bbox_to_anchor=(0.033, 0.924),
        frameon=False,
        ncol=6,
        columnspacing=1.45,
        handlelength=2.5,
        labelcolor=ink,
        fontsize=10,
    )
    left = {}
    for col, number in enumerate(segments):
        active = np.flatnonzero((segment == number) & fresh)
        if not len(active):
            raise ValueError(f"No fresh feedback in segment {number}")
        index = slice(active[0], active[-1] + 1)
        t = time[index]
        ok = fresh[index] & paired[index]
        gap = fresh[index] & ~paired[index]
        header = f"策略段 {number}     ·     {t[-1]:.2f} s     ·     驱动日志匹配 {ok.sum()} / {len(active)} 帧"
        fig.text(
            grid[0, col].get_position(fig).x0, 0.863, header, color=ink, size=12, weight="bold"
        )
        for j, label in enumerate(labels):
            panel = grid[j, col].subgridspec(2, 1, height_ratios=(2.45, 1), hspace=0.09)
            ax = fig.add_subplot(panel[0], sharey=left.get((j, 0)))
            diff = fig.add_subplot(panel[1], sharex=ax, sharey=left.get((j, 1)))
            if not col:
                left[j, 0], left[j, 1] = ax, diff
                ax.set_ylabel("角度 (rad)", color=muted, size=9.5)
                diff.set_ylabel("差值 (mrad)", color=accent, size=9.5)
            y = q[index, j]
            keep = common[index, j]
            outside = fresh[index] & (np.abs(y) > 0.8)
            ax.plot(t, y, **traces[0])
            for model, style in zip(models, traces[1:]):
                ax.plot(t, np.where(keep, model[index, j], np.nan), **style)
            ax.plot(t[gap], y[gap], **missing)
            ax.plot(t[outside], y[outside], **rejected)
            ax.set_title(
                label + ("  Roll" if j % 2 else "  Pitch"), loc="left", color=ink, fontsize=11
            )
            if keep.any():
                errors = [
                    1000 * np.sqrt(np.mean((model[index, j][keep] - y[keep]) ** 2))
                    for model in models
                ]
                text = f"n = {keep.sum()}     RMSE   {errors[0]:.4f}  /  {errors[1]:.2f}  /  {errors[2]:.2f} mrad"
                ax.set_title(text, loc="right", color=muted, fontsize=9.5)
            diff.set_facecolor("#F1F7F7")
            diff.axhline(0, color="#839DA4", lw=0.8)
            diff.fill_between(t, 0, delta[index, j], color="#B5E4DF")
            diff.plot(t, delta[index, j], color=accent, lw=1.05)
            diff.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 4, 5, 10]))
            ax.set_xlim(0, t[-1] + 0.04)
            for row in (ax, diff):
                row.margins(y=0.1)
                row.set_axisbelow(True)
                row.grid(color="#DEE6EB", linewidth=0.6)
                row.spines[:].set_visible(False)
                row.tick_params(length=0, pad=5, colors=muted, labelsize=9, labelleft=not col)
                row.tick_params(labelbottom=row is diff and j == 3)
        diff.set_xlabel("段内时间 (s)", labelpad=6, color=muted)

    changes = []
    for j, label in enumerate(labels):
        values = delta[common[:, j], j]
        rms = f"{np.sqrt(np.mean(values**2)):.3f}" if len(values) else "—"
        changes.append(f"{label}  {rms}")
    fig.text(
        0.04,
        0.063,
        "新旧方案正解之间的均方根差 (mrad)      " + "       ".join(changes),
        color=accent,
        weight="bold",
        size=11,
    )
    fig.text(
        0.04,
        0.04,
        "上图 RMSE 依次为历史、旧方案、新方案相对控制器日志的均方根差。下图显示同帧正解差值（新方案 − 旧方案）。",
        color=muted,
        size=10,
    )
    fig.text(
        0.04,
        0.019,
        "已截去冻结尾段。n 为五套模型同侧共同有效帧数。反馈重复、驱动未匹配、同侧日志角超出 ±0.8 rad 或正解被拒绝时，复算曲线留空。",
        color=muted,
        size=10,
    )
    fig.savefig(output / "ankle_walk.png", dpi=180)
