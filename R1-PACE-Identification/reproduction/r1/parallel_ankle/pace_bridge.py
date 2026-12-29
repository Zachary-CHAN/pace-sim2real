"""给PACE原有time/des_dof_pos/dof_pos数据字典替换脚踝通道。

必须提供原来的全关节记录，不能凭空填零冒充其他关节的实测数据。
当前桥接的是numpy采集层，之后可由既有加载器转为torch。
"""

import numpy as np


def patch_pace_numpy(base_data, joint_order, decoded, side, *, joint_encoder_bias_rad):
    """电机侧输入已由dataset.load_dataset解耦，此处只替换指定侧pitch/roll。

    若PACE使用关节编码器坐标，需减去已知/离线辨识的关节编码器偏置。
    这个偏置不是电机零位，也不是减速比，不能把二者混用。
    """
    if side not in ("left", "right"):
        raise ValueError("Unknown side")
    t = np.asarray(base_data["time"])
    if t.shape != decoded["time_s"].shape or not np.allclose(t, decoded["time_s"], atol=1e-10, rtol=0):
        raise ValueError("PACE and motor data must share the same timebase")
    n = len(joint_order)
    bias = np.asarray(joint_encoder_bias_rad, dtype=float)
    if bias.shape != (2,) or not np.isfinite(bias).all():
        raise ValueError("Explicit pitch/roll encoder bias required")
    selected = [list(joint_order).index(side + "_ankle_" + x + "_joint") for x in ["pitch", "roll"]]
    result = dict(base_data)
    for key, new in [
        ("des_dof_pos", decoded["joint_command_rad"]),
        ("dof_pos", decoded["joint_position_rad"]),
    ]:
        if not isinstance(base_data[key], np.ndarray) or base_data[key].shape != (len(t), n):
            raise ValueError("Full numpy joint record required")
        result[key] = base_data[key].copy()
        result[key][:, selected] = new - bias
    return result
