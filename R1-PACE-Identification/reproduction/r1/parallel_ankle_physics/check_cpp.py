"""核验归档 C++ 和脚掌两球心横向间距 71 mm 的当前 C++。

Eigen只需要头文件；使用--eigen指定包含Eigen/Core的目录，无需安装系统软件。
归档版只用于复核历史几何和旧力矩错误。
"""

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np

from ..parallel_ankle.kinematics import (
    ARCHIVE_GEOMETRY,
    DEFAULT_GEOMETRY,
    PREVIOUS_GEOMETRY,
    V14_RODS_GEOMETRY,
    ParallelAnkle,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def python_outputs(path, q, v, tau):
    expected = np.zeros((len(q), 12))
    for side, indices in [("left", [0, 1]), ("right", [2, 3])]:
        m = ParallelAnkle(side, path).joint_to_motor(
            q[:, indices], v[:, indices], tau[:, indices]
        )
        for offset, key in [(0, "position"), (4, "velocity"), (8, "torque")]:
            expected[:, np.array(indices) + offset] = m[key]
    return expected


def run_probe(exe, inputs, *, forward=False, reject=None):
    stream = io.StringIO()
    np.savetxt(stream, inputs, fmt="%.17g")
    command = [str(exe.resolve())] + (["--forward"] if forward else [])
    run = subprocess.run(
        command, input=stream.getvalue(), capture_output=True, text=True
    )
    if reject:
        if run.returncode != 3 or reject not in run.stderr:
            raise AssertionError(
                f"Expected probe to reject {inputs} with {reject}, got {run.stderr}"
            )
        return
    if run.returncode:
        raise RuntimeError(f"{exe.name} failed: {run.stderr}")
    actual = np.loadtxt(io.StringIO(run.stdout), ndmin=2)
    if actual.shape != (len(inputs), 24) or not np.isfinite(actual).all():
        raise ValueError(f"Invalid probe output from {exe}")
    return actual


def check_assembly(exe):
    def grid(lim, n):
        axis = np.linspace(-lim, lim, n)
        return np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)

    # Cover the joint rectangle, with roll mirrored for the right side.
    left, right = ParallelAnkle("left"), ParallelAnkle("right")
    poses = grid(0.8, 41)
    _, valid = left._angles(poses)
    q = poses[valid]
    mirror = q * [1, -1]
    motor = np.c_[left.inverse(q), right.inverse(mirror)]
    inputs = np.c_[q, mirror, np.zeros((len(q), 8))]
    result = run_probe(exe, inputs)
    ik_error = float(np.max(abs(result[:, :4] - motor)))
    roundtrip_error = float(np.max(abs(result[:, 12:16] - inputs[:, :4])))

    # Independent motor samples exercise p_to_s without calling s_to_p first.
    m = grid(0.4, 17)
    inputs = np.c_[m, -m, np.zeros((len(m), 8))]
    fk = run_probe(exe, inputs, forward=True)
    fk_error = float(
        np.max(abs(fk[:, 12:16] - np.c_[left.forward(m), right.forward(-m)]))
    )
    if max(ik_error, roundtrip_error, fk_error) > 1e-9:
        raise AssertionError("Current C++ and Python assembly branches disagree")

    invalid = [
        ([-0.8, 0.8], False, "Unreachable"),
        ([0.81, 0], False, "Joint limit"),
        ([2 * np.pi, 0], True, "outside assembly"),
        ([2.8, 0], True, "wrong assembly"),
        ([1.8, 1.8], True, "did not converge"),
    ]
    for angles, forward, message in invalid:
        mirrored = np.array(angles) * ([-1, -1] if forward else [1, -1])
        for pair, offset in [(angles, 0), (mirrored, 2)]:
            case = np.zeros((1, 12))
            case[0, offset : offset + 2] = pair
            run_probe(exe, case, forward=forward, reject=message)
    return dict(
        reachable_joint_poses_per_side=len(q),
        independent_motor_pairs_per_side=len(m),
        rejection_checks_per_side=len(invalid),
        inverse_max_error_rad=ik_error,
        roundtrip_max_error_rad=roundtrip_error,
        independent_forward_max_error_rad=fk_error,
    )


def check(eigen, output):
    output = Path(output)
    reference = DEFAULT_GEOMETRY.parent / "reference"
    provenance = json.loads((reference / "provenance.json").read_text())
    current = provenance["current_reference"]
    source_hashes = {
        **provenance["archive_sources_sha256"],
        current["source"]: current["sha256"],
    }
    for name, expected_hash in source_hashes.items():
        if digest(reference / name) != expected_hash:
            raise ValueError(f"Unexpected reference source hash for {name}")
    baselines = {"previous": PREVIOUS_GEOMETRY, "v14_rods": V14_RODS_GEOMETRY}
    for label, path in {"archive": ARCHIVE_GEOMETRY, **baselines}.items():
        if digest(path) != provenance[f"{label}_geometry_sha256"]:
            raise ValueError(f"Unexpected geometry hash for {path.name}")
    geometry = json.loads(DEFAULT_GEOMETRY.read_text())
    if (
        geometry["left_A"][1][0] != -0.006
        or geometry["right_mirror"] != [1, -1, 1]
        or current["lower_axis_x_m"] != -0.006
        or provenance["archive_lower_axis_x_m"] != 0.006
        or current["rod_lengths_m"] != [0.277, 0.1645]
        or geometry.get("rod_lengths_m") != current["rod_lengths_m"]
        or current["crank_radius_m"] != 0.055
    ):
        raise ValueError("Unexpected current or archived ankle geometry")
    right = ParallelAnkle("right")
    np.testing.assert_allclose(right.A, current["right_A_m"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(right.C0, current["right_C0_m"], rtol=0, atol=1e-12)
    a = ParallelAnkle("left")
    np.testing.assert_allclose(a.v[:, 1], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        np.linalg.norm(a.v[:, ::2], axis=1), 0.055, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        np.linalg.norm(a.B0 - a.C0, axis=1), a.length, rtol=0, atol=1e-12
    )
    if not (Path(eigen) / "Eigen/Core").is_file():
        raise FileNotFoundError("Eigen/Core not found; pass --eigen /path/to/eigen3")
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(20261215)
    q = rng.uniform(-0.30, 0.30, (300, 4))
    v = rng.normal(0, 0.5, q.shape)
    tau = rng.normal(0, 8, q.shape)
    # Both default ankles with zero velocities and nonzero torques. This
    # separates the p_to_s input error from the change in motor position.
    q = np.vstack((q, [-0.6, 0, -0.6, 0]))
    v = np.vstack((v, np.zeros(4)))
    tau = np.vstack((tau, [1, -2, 1, -2]))
    inputs = np.c_[q, v, tau]
    probe = Path(__file__).with_name("cpp_probe.cpp")
    records = dict(
        current_reference="torque_fixed",
        archived_zip_sha256_as_recorded=provenance["archive_sha256"],
        geometry_sha256=digest(DEFAULT_GEOMETRY),
        previous_geometry_sha256=digest(PREVIOUS_GEOMETRY),
        v14_rods_geometry_sha256=digest(V14_RODS_GEOMETRY),
        archive_geometry_sha256=digest(ARCHIVE_GEOMETRY),
        right_A_m=right.A.tolist(),
        right_C0_m=right.C0.tolist(),
        right_B0_m=right.B0.tolist(),
        rod_lengths_m=current["rod_lengths_m"],
        crank_radius_m=current["crank_radius_m"],
        header_sha256=source_hashes["CustomParallelAnkle.hpp"],
        probe_sha256=digest(probe),
        source_hashes_verified=True,
        static_input_torque_Nm=tau[-1].tolist(),
    )
    predictions = {
        "torque_fixed": python_outputs(DEFAULT_GEOMETRY, q, v, tau),
        "original": python_outputs(ARCHIVE_GEOMETRY, q, v, tau),
    }
    for label, filename in [
        ("original", "CustomParallelAnkle.cpp"),
        ("torque_fixed", current["source"]),
    ]:
        expected = predictions[label]
        exe = output / ("probe_" + label)
        command = [
            "g++",
            "-O2",
            "-std=c++14",
            "-I" + str(eigen),
            "-I" + str(reference),
            str(reference / filename),
            str(probe),
            "-o",
            str(exe),
        ]
        subprocess.run(command, check=True)
        actual = run_probe(exe, inputs)
        if label == "torque_fixed":
            records["current_assembly_checks"] = check_assembly(exe)
        np.savetxt(
            output / (label + "_outputs.csv"),
            actual,
            delimiter=",",
            header="motor_q[4],motor_velocity[4],motor_torque[4],recovered_q[4],recovered_velocity[4],recovered_torque[4]",
        )

        def error(a, b):
            return float(np.max(np.abs(a - b)))

        records[label] = dict(
            lower_axis_x_m=(
                current["lower_axis_x_m"]
                if label == "torque_fixed"
                else provenance["archive_lower_axis_x_m"]
            ),
            default_motor_position_rad=actual[-1, :4].tolist(),
            static_recovered_torque_Nm=actual[-1, 20:24].tolist(),
            motor_position_max_error_rad=error(actual[:, :4], expected[:, :4]),
            motor_velocity_max_error_rad_s=error(actual[:, 4:8], expected[:, 4:8]),
            motor_torque_max_error_Nm=error(actual[:, 8:12], expected[:, 8:12]),
            recovered_position_max_error_rad=error(actual[:, 12:16], q),
            recovered_velocity_max_error_rad_s=error(actual[:, 16:20], v),
            recovered_torque_max_error_Nm=error(actual[:, 20:24], tau),
            source_sha256=source_hashes[filename],
            compile_command=command,
        )
        # The archived FK stops at a motor residual of 1e-5 rad.
        for metric, limit in [
            ("motor_position_max_error_rad", 1e-10),
            ("motor_velocity_max_error_rad_s", 1e-9),
            ("motor_torque_max_error_Nm", 1e-8),
            ("recovered_position_max_error_rad", 5e-5),
            ("recovered_velocity_max_error_rad_s", 5e-5),
        ]:
            if records[label][metric] >= limit:
                raise AssertionError(f"{label}: {metric} exceeded {limit}")
    fixed = records["torque_fixed"]
    original = records["original"]
    if fixed["recovered_torque_max_error_Nm"] >= 1e-8:
        raise AssertionError("Current reference failed torque recovery")
    np.testing.assert_array_equal(original["static_recovered_torque_Nm"], np.zeros(4))
    delta = np.subtract(
        fixed["default_motor_position_rad"], original["default_motor_position_rad"]
    )
    if np.min(abs(delta)) <= 1e-5:
        raise AssertionError(
            "Expected the closed geometry to change both motor angles on both ankles"
        )
    np.testing.assert_allclose(delta[:2], -delta[2:], atol=1e-12, rtol=0)
    records["default_motor_delta_rad"] = delta.tolist()
    # These intermediate geometries have no separate C++ source in this tree.
    records["python_baselines"] = {}
    for label, path in baselines.items():
        angles = np.concatenate(
            [ParallelAnkle(side, path).inverse(q[-1, :2]) for side in ("left", "right")]
        )
        change = fixed["default_motor_position_rad"] - angles
        if np.min(abs(change)) <= 1e-5:
            raise AssertionError(f"Expected both motor angles to differ from {label}")
        np.testing.assert_allclose(change[:2], -change[2:], atol=1e-12, rtol=0)
        records["python_baselines"][label] = dict(
            default_motor_position_rad=angles.tolist(),
            current_minus_baseline_rad=change.tolist(),
        )
    records["tested_configurations"] = len(q) * 2
    records["scope"] = (
        "Each side uses 300 random poses within +/-0.30 rad and one static (-0.6, 0) rad pose. "
        "Each C++ variant uses its own matching Python geometry."
    )
    records["passed"] = True
    (output / "cpp_python_comparison.json").write_text(
        json.dumps(records, indent=2) + "\n"
    )
    print(json.dumps(records, indent=2))
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eigen", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    check(a.eigen, a.output)
