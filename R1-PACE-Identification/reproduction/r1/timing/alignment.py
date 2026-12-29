"""把收到的采样时间，对应到已经存在的模型历史。
这里不辨识物理参数，也不能自己消除未知的两台机器时钟差。
"""

import numpy as np


def sample_past(history, query_s, now, dt_s, mode="linear"):
    """只读取now及以前的历史，返回(角度,有效标志)。
    例如模型每2.5ms记一次，而目标时刻落在两条记录之间：
    linear按时间远近加权；nearest选更近的一条。
    时间超出已有历史就拒绝，不能拿未来记录来补。
    """
    values = np.asarray(history, float)
    query = np.asarray(query_s, float)
    now = np.asarray(now, int)
    if values.ndim != 2 or query.ndim != 1 or query.shape != now.shape or dt_s <= 0:
        raise ValueError("Invalid history/query/time step")
    if mode not in ["linear", "nearest"]:
        raise ValueError("Unknown sampling mode")
    if np.any(now < 0) or np.any(now >= len(values)):
        raise ValueError("Current index outside history")
    x = query / dt_s
    valid = np.isfinite(x) & (x >= -1e-9) & (x <= now + 1e-9)
    safe = np.clip(np.where(valid, x, 0.0), 0, now)
    rounded = np.rint(safe)
    safe = np.where(abs(safe - rounded) < 1e-9, rounded, safe)
    if mode == "nearest":
        lo = hi = np.rint(safe).astype(int)
        weight = np.zeros_like(safe)
    else:
        lo = np.floor(safe).astype(int)
        hi = np.ceil(safe).astype(int)
        weight = safe - lo
    result = values[lo] * (1 - weight[:, None]) + values[hi] * weight[:, None]
    result[~valid] = 0.0
    return result, valid


def corrected_estimate(
    shadow, observed, received_source_s, assumed_clock_ms, has_measurement, dt_s, mode="linear"
):
    """固定模型角度修正，增加分数时刻配对和越界拒绝。
    缺包/时间越界时保持上一次修正，不把不合法时间硬夹到当前时刻。
    这只是已记录控制输入下的离线估计，函数没有给真实机器人发控制。
    """
    past, valid = sample_past(
        shadow,
        np.asarray(received_source_s) - assumed_clock_ms / 1000,
        np.arange(len(shadow)),
        dt_s,
        mode,
    )
    valid &= np.asarray(has_measurement, bool)
    innovation = np.asarray(observed) - past
    innovation[~valid] = 0.0
    filtered = np.zeros_like(innovation)
    a = dt_s / (0.005 + dt_s)
    for k in range(len(shadow)):
        old = filtered[k - 1] if k else np.zeros(shadow.shape[1])
        filtered[k] = a * innovation[k] + (1 - a) * old if valid[k] else old
    estimate = observed + np.clip(shadow + filtered - observed, -0.05, 0.05)
    return dict(
        estimate=estimate, paired_model=past, valid=valid, innovation=innovation, filtered=filtered
    )


def assess_clock(assumed_offset_ms, independently_verified=False, uncertainty_ms=None):
    """不给“我知道仿真真值”冒充实机校准。未知就明确记录未知。
    不用运动拟合误差最低点反推真实时钟差，因为模型误差也会影响它。
    """
    if not np.isfinite(assumed_offset_ms):
        raise ValueError("Nonfinite clock offset")
    if independently_verified and (
        uncertainty_ms is None or not np.isfinite(uncertainty_ms) or uncertainty_ms < 0
    ):
        raise ValueError("Verified clock requires measured uncertainty")
    return dict(
        assumed_offset_ms=float(assumed_offset_ms),
        independently_verified=bool(independently_verified),
        uncertainty_ms=uncertainty_ms,
        hardware_delay_calibration_supported=bool(independently_verified),
        reason="External clock alignment required; motion fitting alone confounds model mismatch and timing.",
    )
