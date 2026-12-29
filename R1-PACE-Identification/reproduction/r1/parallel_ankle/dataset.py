"""电机采集数据进入辨识前，先解耦到pitch/roll，不把电机直接当关节。"""

import json

import numpy as np


def load_dataset(path, ankle):
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k].copy() for k in f.files}
    for name in ("time_s", "motor_command_rad", "motor_position_rad", "metadata"):
        if name not in data:
            raise ValueError("Dataset missing " + name)
    meta = json.loads(str(data["metadata"].item()))
    if meta.get("side") != ankle.side:
        raise ValueError("Dataset side differs from geometry side")
    if meta.get("motor_order") != ["upper", "lower"] or meta.get("angles") != "rad":
        raise ValueError("Motor order/units must be explicit")
    if meta.get("timestamps") != "synchronized_command_and_encoder":
        raise ValueError(
            "Command/encoder timebase must be synchronized; unknown clock offset is confounded with delay"
        )
    if meta.get("motor_coordinates") != "calibrated_output_shaft":
        raise ValueError("Calibrated output-shaft angle required (zero/sign/gear ratio)")
    t = np.asarray(data["time_s"], dtype=float)
    if t.ndim != 1 or len(t) < 3 or not np.isfinite(t).all():
        raise ValueError("Invalid time vector")
    dt = t[1] - t[0]
    if dt <= 0 or not np.allclose(np.diff(t), dt, atol=1e-10, rtol=1e-7):
        raise ValueError("Resample to a uniform timebase explicitly before fitting")
    for key in ("motor_command_rad", "motor_position_rad", "motor_velocity_rad_s", "motor_torque_nm"):
        if key not in data:
            continue
        if data[key].shape != (len(t), 2) or not np.isfinite(data[key]).all():
            raise ValueError("Invalid " + key)
    data["joint_position_rad"] = ankle.forward(data["motor_position_rad"])
    data["joint_command_rad"] = ankle.forward(data["motor_command_rad"])
    if "motor_velocity_rad_s" in data:
        result = ankle.motor_to_joint(
            data["motor_position_rad"],
            velocity=data["motor_velocity_rad_s"],
            torque=data.get("motor_torque_nm"),
        )
        data["joint_velocity_rad_s"] = result["velocity"]
        if "torque" in result:
            data["joint_torque_nm"] = result["torque"]
    elif "motor_torque_nm" in data:
        data["joint_torque_nm"] = ankle.motor_to_joint(
            data["motor_position_rad"], torque=data["motor_torque_nm"]
        )["torque"]
    data["meta"] = meta
    return data
