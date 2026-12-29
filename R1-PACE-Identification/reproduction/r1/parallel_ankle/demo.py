"""纯仿真端到端验证：已知延迟只用于采集和事后评分，不传入优化器。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ..excitation import motor_commands, waveform
from .dataset import load_dataset
from .fit_delay import fit
from .kinematics import ParallelAnkle
from .simulator import AnkleDelaySimulator


def collect(sim, path, delays, *, duration=8.0, validation=False, seed=1, noise=2e-5, mode="integer"):
    t = np.arange(round(duration / sim.sample_dt)) * sim.sample_dt
    f0, f1 = (3.0, 0.45) if validation else (0.2, 2.2)
    q = np.broadcast_to(sim.hold[sim.selected], (len(t), 2)).copy()
    # 仍保持“一次只给一个虚拟关节运动指令”，但并联两电机必须协调动作。
    axis = 0 if sim.ankle.side == "left" else 1
    q[:, axis] += (0.12 if validation else 0.16) * waveform(t, duration, f0, f1, channel=axis)
    commands = motor_commands(sim.ankle, q, sim.sample_dt)
    skeleton = dict(time_s=t, motor_command_rad=commands, joint_position_rad=q)
    physical, motors = sim.predict(skeleton, delays, mode)
    measured = motors[0] + np.random.default_rng(seed).normal(0, noise, motors[0].shape)
    metadata = dict(
        side=sim.ankle.side,
        motor_order=["upper", "lower"],
        angles="rad",
        timestamps="synchronized_command_and_encoder",
        motor_coordinates="calibrated_output_shaft",
        data_kind="synthetic",
        excited_virtual_axis=["pitch", "roll"][axis],
        joint_sweep_hz=[f0, f1],
        noise_std_motor_rad=noise,
        geometry_verified_for_r1=False,
        note="Ideal massless transmission with frozen XCBOT joint-side mechanics. Not hardware data.",
    )
    np.savez_compressed(
        path,
        time_s=t,
        motor_command_rad=commands,
        motor_position_rad=measured,
        metadata=json.dumps(metadata),
    )
    return physical[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--parameters-root", type=Path)
    p.add_argument("--generations", type=int, default=20)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    evaluation = []
    for side, true_delay in [("left", [7.5, 12.5]), ("right", [10.0, 5.0])]:
        folder = a.output / side
        folder.mkdir()
        ankle = ParallelAnkle(side)
        sim = AnkleDelaySimulator(ankle, folder / "r1_model.xml", a.parameters_root)
        try:
            collect(sim, folder / "fit_data.npz", true_delay, seed=101)
            collect(
                sim, folder / "validation_data.npz", true_delay, duration=6.0, validation=True, seed=202
            )
            train = load_dataset(folder / "fit_data.npz", ankle)
            valid = load_dataset(folder / "validation_data.npz", ankle)
            # fit只收到记录和冻结模型；true_delay没有作为优化参数初值或输入。
            result = fit(
                sim,
                train,
                valid,
                folder / "identification",
                independent=True,
                generations=a.generations,
                seed=10,
            )
            result.update(
                source_data_sha256=hashlib.sha256((folder / "fit_data.npz").read_bytes()).hexdigest(),
                validation_data_sha256=hashlib.sha256(
                    (folder / "validation_data.npz").read_bytes()
                ).hexdigest(),
            )
            (folder / "identification/result.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n"
            )
            row = dict(
                side=side,
                synthetic_true_delay_ms=true_delay,
                identified_delay_ms=result["delay_ms"],
                maximum_delay_error_ms=float(np.max(np.abs(np.array(result["delay_ms"]) - true_delay))),
                validation_before=result["validation_before"],
                validation_after=result["validation_after"],
            )
            evaluation.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        finally:
            sim.close()
    record = dict(
        status="completed",
        synthetic=True,
        hardware_validated=False,
        geometry_verified_for_r1=False,
        online_identification=False,
        results=evaluation,
    )
    (a.output / "evaluation_only.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
