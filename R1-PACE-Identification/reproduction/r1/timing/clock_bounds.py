"""把时钟校准的不确定性保留下来，避免把仿真给定值写成实机标定值。"""

import numpy as np


def packet_delay_bounds(source_s, receive_s, clock):
    """单向时间戳只直接给出receive-source，真实延迟还要加源时钟偏置。
    偏置未知：只报表观时间差，不给认证的绝对延迟。
    偏置已独立测量且给出误差上界：返回延迟中位数的区间。
    这个区间只传播给定的时钟误差上界；不包含未提供的时间戳抖动、
    时钟漂移或统计置信误差，因此不是完整95%置信区间。
    """
    source = np.asarray(source_s, float)
    receive = np.asarray(receive_s, float)
    if (
        source.ndim != 1
        or source.shape != receive.shape
        or len(source) < 10
        or not np.isfinite(source).all()
        or not np.isfinite(receive).all()
    ):
        raise ValueError("Need at least ten finite paired timestamps")
    observed = (receive - source) * 1000
    central = float(np.median(observed))
    result = dict(
        sample_count=len(source),
        apparent_receive_minus_source_median_ms=central,
        absolute_delay_supported=False,
        delay_median_ms=None,
        delay_interval_ms=None,
        interval_scope="Clock-error bound only;not a statistical confidence interval",
    )
    if not clock.get("independently_verified", False):
        return result
    offset = clock.get("assumed_offset_ms")
    uncertainty = clock.get("uncertainty_ms")
    if (
        offset is None
        or uncertainty is None
        or not np.isfinite(offset)
        or not np.isfinite(uncertainty)
        or uncertainty < 0
    ):
        raise ValueError("Verified external clock needs finite offset and uncertainty")
    low = central + offset - uncertainty
    high = central + offset + uncertainty
    if low < 0:
        raise ValueError("Clock bound permits negative delay; synchronization evidence insufficient")
    result.update(
        absolute_delay_supported=True, delay_median_ms=central + offset, delay_interval_ms=[low, high]
    )
    return result
