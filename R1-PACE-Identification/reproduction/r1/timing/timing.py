"""固定CMA，把时钟、通信和软件队列分开。
四时间戳角色参考RFC5905第8节。本模块只实现独立区间推导，
不是完整NTP协议，也不自动保证真机已经校时。
"""

import numpy as np


def fit_clock_interval(exchanges, reference_s, drift_ppm=0.0, stamp_error_ms=0.0, max_width_ms=2.5):
    """每行[t1控制端发,t2机器人收,t3机器人回,t4控制端收]，单位秒。
    偏置theta=机器人钟-控制端钟。只假设传输耗时非负，不假设往返对称。
    单次约束 t3-t4 <= theta <= t2-t1；多次取交集。
    给定漂移上界后，把旧约束扩大到reference时刻。时间戳本身若各有
    ±e误差，两时间相减最多±2e。所有这些误差上界需要外部依据。
    """
    x = np.asarray(exchanges, float)
    if x.ndim != 2 or x.shape[1] != 4 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Need finite Nx4 matched exchanges, N>=2")
    if (
        not np.isfinite([reference_s, drift_ppm, stamp_error_ms, max_width_ms]).all()
        or drift_ppm < 0
        or drift_ppm >= 1e6
        or stamp_error_ms < 0
        or max_width_ms <= 0
    ):
        raise ValueError("Invalid timing bounds")
    e = stamp_error_ms / 1000
    rho = drift_ppm * 1e-6
    if np.any(x[:, 3] < x[:, 0] - 2 * e) or np.any(x[:, 2] < x[:, 1] - 2 * e):
        raise ValueError("Timestamp event order invalid")
    if np.any(x[:, 3] > reference_s + 1e-12):
        raise ValueError("Calibration cannot read future exchange")
    widen = rho * (reference_s - x[:, 0]) + 2 * e
    lower = (x[:, 2] - x[:, 3] - widen) * 1000
    upper = (x[:, 1] - x[:, 0] + widen) * 1000
    lo = float(max(lower))
    hi = float(min(upper))
    valid = lo <= hi + 1e-9
    return dict(
        valid=bool(valid),
        reference_s=float(reference_s),
        drift_ppm=float(drift_ppm),
        stamp_error_ms=float(stamp_error_ms),
        offset_interval_ms=[lo, hi] if valid else None,
        offset_midpoint_ms=(lo + hi) / 2 if valid else None,
        width_ms=max(0.0, hi - lo) if valid else None,
        precise_enough=bool(valid and hi - lo <= max_width_ms),
        max_width_ms=float(max_width_ms),
        exchanges=len(x),
        reason="Consistent with stated drift, timestamp errors, matched events and nonnegative transport"
        if valid
        else "Clock jump, outlier, mismatched exchange or invalid assumptions: intersection empty",
        not_a_statistical_confidence_interval=True,
    )


def stage_delay_intervals(events, clock):
    """每行[控制端发令,机器人收令,机器人采用,机器人采样,控制端收反馈]。
    必须是同一个周期、同一sequence ID的事件。接口不能凭数值判断ID配错。
    “采用”只代表日志记录的指令采用事件，不代表机械开始响应的时刻。
    """
    x = np.asarray(events, float)
    if x.ndim != 2 or x.shape[1] != 5 or not np.isfinite(x).all():
        raise ValueError("Need finite Nx5 matched event cycles")
    if not clock.get("valid", False):
        return dict(valid=False, reason="No consistent clock interval", intervals_ms=None)
    e = float(clock["stamp_error_ms"]) / 1000
    rho = float(clock["drift_ppm"]) * 1e-6
    ref = float(clock["reference_s"])
    bounds = np.asarray(clock["offset_interval_ms"]) / 1000
    if np.any(x[:, 4] < x[:, 0] - 2 * e) or np.any(np.diff(x[:, 1:4], axis=1) < -2 * e):
        raise ValueError("Stage event order invalid")
    # 机器人事件均位于发送到接收反馈的周期内，用整个周期覆盖漂移。
    age = np.maximum(abs(x[:, 0] - ref), abs(x[:, 4] - ref))
    low = bounds[0] - rho * age
    high = bounds[1] + rho * age
    cmd = x[:, 1] - x[:, 0]
    total = x[:, 2] - x[:, 0]
    feedback = x[:, 4] - x[:, 3]
    queue = x[:, 2] - x[:, 1]
    result = {}
    for name, raw, sign in [
        ("command_transport", cmd, -1),
        ("send_to_apply", total, -1),
        ("feedback_transport", feedback, 1),
    ]:
        lo = raw - high - 2 * e if sign < 0 else raw + low - 2 * e
        hi = raw - low + 2 * e if sign < 0 else raw + high + 2 * e
        if np.any(hi < -1e-10):
            return dict(
                valid=False,
                reason="Negative stage-delay upper bound; timestamp correspondence inconsistent",
                intervals_ms=None,
            )
        result[name] = np.column_stack((np.maximum(0, lo), np.maximum(0, hi))) * 1000
    # 同一机器人钟的差值不受常量偏置影响，但仍受计时误差/频率漂移影响。
    result["robot_queue"] = (
        np.column_stack(
            (np.maximum(0, queue - 2 * e) / (1 + rho), np.maximum(0, queue + 2 * e) / (1 - rho))
        )
        * 1000
    )
    return dict(
        valid=True,
        intervals_ms={k: v.tolist() for k, v in result.items()},
        scope="Software event delays only;not mechanical response or motor-current-loop delay",
    )
