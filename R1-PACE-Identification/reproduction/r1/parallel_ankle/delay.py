"""延迟入口统一使用毫秒，明确是指令晚执行，而非力矩传感器晚到。"""

import numpy as np


def steps_to_ms(steps, dt_s):
    if not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("Invalid timestep")
    return np.asarray(steps, dtype=float) * dt_s * 1000.0


def delayed_commands(time_s, commands, delay_ms, mode="integer"):
    """返回在每个物理步实际送往两个电机的目标，起点之前保持首个目标。

    integer：与现有PACE离散命令缓冲一致，只允许整步延迟。
    linear：分数步延迟的线性插值近似，不代表已经有亚毫秒测量精度。
    """
    t = np.asarray(time_s, dtype=float)
    u = np.asarray(commands, dtype=float)
    d = np.asarray(delay_ms, dtype=float)
    if t.ndim != 1 or len(t) < 3 or u.shape != (len(t), 2):
        raise ValueError("Expected time[N], commands[N,2]")
    dt = t[1] - t[0]
    if dt <= 0 or not np.isfinite(t).all() or not np.allclose(np.diff(t), dt, atol=1e-10, rtol=1e-7):
        raise ValueError("Uniform increasing sampling required")
    if d.shape[-1:] != (2,) or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("Delay must be finite nonnegative (...,2) milliseconds")
    steps = d / (1000 * dt)
    if mode == "integer":
        if not np.allclose(steps, np.round(steps), atol=1e-8):
            raise ValueError("Noninteger delay: select linear approximation explicitly")
        index = np.maximum(
            np.arange(len(t))[None, :, None] - np.round(steps).reshape(-1, 1, 2).astype(int), 0
        )
        result = np.take_along_axis(np.broadcast_to(u, (len(index),) + u.shape), index, axis=1)
    elif mode == "linear":
        flat = d.reshape(-1, 2)
        result = np.stack(
            [np.column_stack([np.interp(t - x[i] / 1000, t, u[:, i]) for i in range(2)]) for x in flat]
        )
    else:
        raise ValueError("mode must be integer/linear")
    return result.reshape(d.shape[:-1] + u.shape)
