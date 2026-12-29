"""同一个闭链仿真对象上：离线拟合两电机延迟，换轨迹验证，无在线辨识。"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ..excitation import bandlimit, motor_commands, waveform
from ..parallel_ankle.search import search_delays
from ..r1_model import provenance
from .model import DEFAULT_DYNAMICS, DEFAULT_GEOMETRY
from .simulator import ClosedChainSimulator


def command(ankle, dt, duration, validation=False, axis="both"):
    t = np.arange(round(duration / dt)) * dt
    if axis not in ("pitch", "roll", "both"):
        raise ValueError("Expected pitch, roll or both")
    # 频段独立于实验时长。验证时反向扫频，且两轴采用不同相位。
    bands = ((1.55, 0.65), (1.8, 0.5)) if validation else ((0.35, 1.63), (0.6, 1.48))
    amplitudes = (0.135, 0.065) if validation else (0.13, 0.075)
    q = np.zeros((len(t), 2))
    for i, name in enumerate(("pitch", "roll")):
        if axis in (name, "both"):
            q[:, i] = amplitudes[i] * waveform(t, duration, *bands[i], channel=i)
    return dict(time_s=t, motor_command_rad=motor_commands(ankle, q, dt), joint_command_rad=q)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def run(
    output,
    duration=4.0,
    generations=12,
    population=8,
    side="left",
    geometry=DEFAULT_GEOMETRY,
    dynamics=DEFAULT_DYNAMICS,
    seed=42,
    parameters_root=None,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    sim = ClosedChainSimulator(output / "r1_closed_chain.xml", side, geometry, dynamics, parameters_root)
    try:
        dt_ms = sim.sample_dt * 1000
        # 真值只用于合成数据和最终评估；下面优化器不读取此变量。
        true_delay = np.array([7.5, 17.5])
        train = command(sim.ankle, sim.sample_dt, duration)
        valid = command(sim.ankle, sim.sample_dt, duration, True)
        datasets = [train, valid]
        for k, dataset in enumerate(datasets):
            q, m, states = sim.predict(dataset, true_delay, full=True)
            rng = np.random.default_rng(seed + 100 + k)
            dataset["joint_position_rad"] = q[0]
            dataset["motor_position_rad"] = m[0] + rng.normal(0, 0.0002, m[0].shape)
            dataset["clean_motor_position_rad"] = m[0]
            metadata = dict(
                side=side,
                motor_order=["upper", "lower"],
                angles="rad",
                timestamps="synchronized_command_and_encoder",
                motor_coordinates="calibrated_output_shaft",
                data_kind="synthetic",
                plant="closed",
                noise_std_motor_rad=0.0002,
            )
            np.savez_compressed(
                output / ("validation_data.npz" if k else "fit_data.npz"),
                metadata=json.dumps(metadata),
                **dataset,
            )
            if k:
                validation_states = states[0]
        best, _, cma_key, cache, history = search_delays(
            sim, train, independent=True, generations=generations, population=population, seed=seed
        )
        cases = {
            "zero_delay": [0.0, 0.0],
            "old_shared_initial_delay": [12.5, 12.5],
            "fitted_independent_delay": best.tolist(),
        }
        metrics = {}
        responses = {
            "time_s": valid["time_s"],
            "reference_joint": valid["joint_position_rad"],
            "reference_motor": valid["motor_position_rad"],
        }
        for label, delay in cases.items():
            q, m = sim.predict(valid, delay)
            metrics[label] = dict(
                delay_ms=delay,
                joint_rmse_rad=rmse(q[0], valid["joint_position_rad"]),
                motor_rmse_rad=rmse(m[0], valid["motor_position_rad"]),
                joint_axis_rmse_rad=np.sqrt(
                    np.mean((q[0] - valid["joint_position_rad"]) ** 2, axis=0)
                ).tolist(),
            )
            responses[label + "_joint"] = q[0]
            responses[label + "_motor"] = m[0]
        # 额外保存“只激励pitch/只激励roll”验证，不把它们用于选延迟。
        for axis in ["pitch", "roll"]:
            dataset = command(sim.ankle, sim.sample_dt, duration, True, axis)
            q, m, states = sim.predict(dataset, true_delay, full=True)
            q_fit, m_fit = sim.predict(dataset, best)
            np.savez_compressed(
                output / (axis + "_single_joint.npz"),
                **dataset,
                joint_position_rad=q[0],
                motor_position_rad=m[0],
                states=states[0],
            )
            metrics[axis + "_single_joint_holdout"] = dict(
                joint_rmse_rad=rmse(q[0], q_fit[0]), motor_rmse_rad=rmse(m[0], m_fit[0])
            )
        # 解耦与延迟补偿分开做消融，所有控制方案使用同一个闭链对象和真实延迟。
        # naive是故意错误的“upper直接当pitch，lower直接当roll”，用于解释解耦作用。
        naive = dict(valid, motor_command_rad=valid["joint_command_rad"].copy())
        q_naive, _ = sim.predict(naive, true_delay)
        # 参考轨迹事先给定时，可提前发送各电机目标；这不是对未知未来反馈作预测。
        shifted = np.column_stack(
            [
                np.interp(
                    valid["time_s"] + best[i] / 1000,
                    valid["time_s"],
                    valid["motor_command_rad"][:, i],
                )
                for i in range(2)
            ]
        )
        # 预览插值后再次限带，并保持原有装配零位。
        m0 = valid["motor_command_rad"][0]
        preview = dict(
            valid, motor_command_rad=m0 + bandlimit(shifted - m0, sim.sample_dt, normalize=False)
        )
        q_preview, _, preview_states = sim.predict(preview, true_delay, full=True)
        control = dict(
            naive_motor_axis_mapping_rmse_rad=rmse(q_naive[0], valid["joint_command_rad"]),
            geometry_mapping_rmse_rad=rmse(valid["joint_position_rad"], valid["joint_command_rad"]),
            geometry_and_delay_preview_rmse_rad=rmse(q_preview[0], valid["joint_command_rad"]),
            preview_scope="Known reference trajectory only; no future measurements used",
        )
        np.savez_compressed(
            output / "control_ablation.npz",
            time_s=valid["time_s"],
            target=valid["joint_command_rad"],
            naive=q_naive[0],
            mapped=valid["joint_position_rad"],
            mapped_with_preview=q_preview[0],
        )
        np.savez_compressed(
            output / "preview_animation_states.npz", states=preview_states[0], time_s=valid["time_s"]
        )
        audit = sim.audit(validation_states, stride=5)
        assert audit["max_closure_gap_m"] < 1e-4, audit
        assert not audit["has_direct_ankle_actuation"]
        assert np.max(np.abs(best - true_delay)) <= dt_ms, (best, true_delay)
        # 记录约束更硬且积分步长减半的结果，检查是否依赖单一求解器设置。
        refined_cfg = dict(
            sim.cfg,
            physics_dt_s=sim.model.opt.timestep / 2,
            connect_time_constant_s=sim.cfg["connect_time_constant_s"] / 2,
        )
        refined_path = output / "refined_dynamics.json"
        refined_path.write_text(json.dumps(refined_cfg, indent=2) + "\n")
        fine = ClosedChainSimulator(
            output / "r1_closed_chain_refined.xml", side, geometry, refined_path, parameters_root
        )
        try:
            qfine, mfine, sfine = fine.predict(valid, true_delay, full=True)
            convergence = dict(
                joint_rmse_rad=rmse(qfine[0], valid["joint_position_rad"]),
                motor_rmse_rad=rmse(mfine[0], valid["clean_motor_position_rad"]),
                fitted_model_joint_rmse_rad=rmse(responses["fitted_independent_delay_joint"], qfine[0]),
                zero_delay_model_joint_rmse_rad=rmse(responses["zero_delay_joint"], qfine[0]),
                refined_audit=fine.audit(sfine[0], stride=10),
            )
        finally:
            fine.close()
        np.savez_compressed(output / "validation_responses.npz", **responses)
        np.savez_compressed(
            output / "animation_states.npz", states=validation_states, time_s=valid["time_s"]
        )
        result = dict(
            side=side,
            synthetic=True,
            model="XCBOT V14 rigid-link closed-chain ankle",
            source=provenance(),
            hardware_validated=False,
            geometry_verified_for_r1=sim.ankle.config["verified_for_r1"],
            true_delay_ms=true_delay.tolist(),
            fitted_delay_ms=best.tolist(),
            cma_delay_ms=list(cma_key),
            selection="CMA-ES plus complete training-only integer grid",
            delay_resolution_ms=dt_ms,
            metrics=metrics,
            physical_audit=audit,
            solver_convergence=convergence,
            control_ablation=control,
            all_mechanical_parameters_frozen=True,
            online_identification=False,
            encoder_noise_std_rad=0.0002,
            geometry_sha256=hashlib.sha256(Path(geometry).read_bytes()).hexdigest(),
            dynamics_sha256=hashlib.sha256(Path(dynamics).read_bytes()).hexdigest(),
            model_sha256=hashlib.sha256((output / "r1_closed_chain.xml").read_bytes()).hexdigest(),
            mechanical_parameters=sim.parameters,
            nominal_dynamics=sim.cfg,
            coordinate_convention="Physical joint angles at geometric zero; no encoder bias or joint-side delay applied",
            mass_accounting="Nominal crank/rod masses are added to the existing URDF; original shin mass is not redistributed",
            note="Same plant/mechanics for before and after. Same-model synthetic recovery is a pipeline check, not independent model validation.",
            wall_seconds=time.perf_counter() - start,
        )
        (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        (output / "delay_profile.json").write_text(
            json.dumps([dict(delay_ms=k, mse_rad2=v) for k, v in sorted(cache.items())], indent=2) + "\n"
        )
        plot(output, result)
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in [
                        "fitted_delay_ms",
                        "metrics",
                        "physical_audit",
                        "solver_convergence",
                        "wall_seconds",
                    ]
                },
                indent=2,
            )
        )
        return result
    finally:
        sim.close()


def plot(output, result):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(output / "validation_responses.npz") as z:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
        for row, axis in enumerate(["Pitch", "Roll"]):
            axes[row, 0].plot(
                z["time_s"], z["reference_joint"][:, row], "k", label="Closed-chain synthetic response"
            )
            for key, color, label in [
                ("zero_delay", "#c44e52", "Assume zero delay"),
                ("old_shared_initial_delay", "#dd9933", "Assume shared 12.5 ms"),
                ("fitted_independent_delay", "#2878b5", "Offline fitted motor delays"),
            ]:
                axes[row, 0].plot(
                    z["time_s"], z[key + "_joint"][:, row], color=color, ls="--", label=label
                )
                axes[row, 1].plot(
                    z["time_s"],
                    z[key + "_joint"][:, row] - z["reference_joint"][:, row],
                    color=color,
                    label=label,
                )
            axes[row, 0].set(ylabel=axis + " angle [rad]", xlabel="Time [s]")
            axes[row, 1].set(ylabel=axis + " response error [rad]", xlabel="Time [s]")
            for ax in axes[row]:
                ax.grid(alpha=0.25)
                ax.legend(fontsize=8)
        fig.suptitle(
            "R1 physical parallel ankle: independent held-out trajectory\nRigid links + closed-loop constraints + motor-side actuation; nominal link masses"
        )
        fig.savefig(output / "closed_chain_before_after.png", dpi=150)
        plt.close(fig)
    with np.load(output / "control_ablation.npz") as z:
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
        for row, axis in enumerate(["Pitch", "Roll"]):
            axes[row].plot(z["time_s"], z["target"][:, row], "k", label="Desired joint trajectory")
            for key, label in [
                ("naive", "Incorrect one-motor-per-axis mapping"),
                ("mapped", "Geometry decoupling; no delay preview"),
                ("mapped_with_preview", "Geometry + offline delay preview"),
            ]:
                axes[row].plot(z["time_s"], z[key][:, row], label=label)
            axes[row].set(ylabel=axis + " [rad]", xlabel="Time [s]")
            axes[row].legend(fontsize=8)
            axes[row].grid(alpha=0.25)
        fig.suptitle(
            "Same closed-chain plant / same motor delays / same reference\nDecoupling and delay compensation are separate changes"
        )
        fig.savefig(output / "control_ablation.png", dpi=150)
        plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--duration", type=float, default=4.0)
    p.add_argument("--generations", type=int, default=12)
    p.add_argument("--population", type=int, default=8)
    p.add_argument("--side", choices=["left", "right"], default="left")
    p.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    p.add_argument("--parameters-root", type=Path)
    p.add_argument("--dynamics", type=Path, default=DEFAULT_DYNAMICS)
    a = p.parse_args(argv)
    if a.duration < 2 or a.generations < 1 or a.population < 4:
        p.error("Invalid experiment budget")
    run(
        a.output,
        a.duration,
        a.generations,
        a.population,
        a.side,
        a.geometry,
        a.dynamics,
        parameters_root=a.parameters_root,
    )


if __name__ == "__main__":
    main()
