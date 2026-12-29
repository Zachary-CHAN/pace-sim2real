"""Bidirectional ankle state checks using the three retained XCBOT C++ sources.

The archived +6 mm solver reports no convergence flag. Its finite results,
including divergent angles and zero fallbacks, are retained for residual checks.
The two rod-length solvers reject invalid poses explicitly. No output directory,
prebuilt binary or Python kinematics implementation is needed.
"""

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_REF = _ROOT / "reproduction/r1/parallel_ankle/reference"
# Exact source digest in the 75 mm cpp-check report, before the 71 mm update.
_V14_RODS_SHA256 = "46bfd62be7b98b8cd154eee5e3479f0186f174be0c8612b5f133df596076ac42"

# Native float64 rows on stdin/stdout. Run each ankle with the other side at
# zero so a domain rejection cannot mask a valid pair on the opposite side.
_RUNNER = r"""
#include "CustomParallelAnkle.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) {
    const bool from_joint = argc == 2 && std::string(argv[1]) == "--joint";
    if (argc != 1 && !from_joint) return 2;
    static_assert(sizeof(double) == 8, "Expected 64-bit doubles");
    CustomParallelAnkle ankle;
    double row[3][4], output[2][3][4];
    while (std::cin.read(reinterpret_cast<char*>(row), sizeof row)) {
        for (auto &state : output)
            for (auto &field : state)
                for (double &x : field) x = std::numeric_limits<double>::quiet_NaN();
        for (int i : {0, 2}) {
            const auto finite = [i](const auto &x) {
                return std::isfinite(x[i]) && std::isfinite(x[i+1]);
            };
            if (!finite(row[0]) || !finite(row[1]) || !finite(row[2])) continue;
            std::array<double, 4> x[3]{};
            for (int k : {0, 1, 2})
                for (int j : {i, i+1}) x[k][j] = row[k][j];
            const auto save = [&](int stage, const auto &p, const auto &v, const auto &t) {
                if (!finite(p) || !finite(v) || !finite(t)) return false;
                for (int j : {i, i+1}) {
                    output[stage][0][j] = p[j];
                    output[stage][1][j] = v[j];
                    output[stage][2][j] = t[j];
                }
                return true;
            };
            try {
                if (from_joint) {
                    const MotorSpace m = ankle.s_to_p({x[0], x[1], x[2]});
                    if (!save(0, m.q_a_p, m.qdot_a_p, m.tor_a_p)) continue;
                    const JointSpace back = ankle.p_to_s(m);
                    save(1, back.q_a_s, back.qdot_a_s, back.tor_a_s);
                } else {
                    const JointSpace q = ankle.p_to_s({x[0], x[1], x[2]});
                    if (!save(0, q.q_a_s, q.qdot_a_s, q.tor_a_s)) continue;
                    const MotorSpace back = ankle.s_to_p(q);
                    save(1, back.q_a_p, back.qdot_a_p, back.tor_a_p);
                }
            } catch (const std::domain_error&) {
                // Preserve a valid first step if only the return step failed.
            }
        }
        std::cout.write(reinterpret_cast<const char*>(output), sizeof output);
    }
    return std::cin.eof() && std::cin.gcount() == 0 && std::cout ? 0 : 1;
}
"""


def cpp_versions():
    """Return JSON-ready source identities for legacy (+6), previous (75), current (71)."""
    info = json.loads((_REF / "provenance.json").read_text())
    archive = info["archive_sources_sha256"]
    current = info["current_reference"]
    header = "CustomParallelAnkle.hpp"
    if hashlib.sha256((_REF / header).read_bytes()).hexdigest() != archive[header]:
        raise ValueError(f"Unexpected header hash for {header}")
    original = "CustomParallelAnkle.cpp"
    versions = {}
    for label, filename, expected in [
        ("legacy", original, archive[original]),
        ("previous", "CustomParallelAnkle_v14_rods.cpp", _V14_RODS_SHA256),
        ("current", current["source"], current["sha256"]),
    ]:
        source = _REF / filename
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected source hash for {filename}")
        versions[label] = {
            "source": str(source.relative_to(_ROOT)),
            "source_sha256": expected,
            "header_sha256": archive[header],
        }
    return versions


def cpp_roundtrip(motor, eigen="/usr/include/eigen3"):
    """Return {version: (joint, motor_back)} in radians, with N×4 arrays.

    Motor columns are left upper/lower, right upper/lower. Joint columns are
    left pitch/roll, right pitch/roll. A missing or rejected pair yields NaNs
    on that side. No clipping, wrapping or tolerance filter is applied here.
    """
    rows = np.ascontiguousarray(motor, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != 4:
        raise ValueError("Expected an N×4 array of motor angles in radians")
    zeros = np.zeros_like(rows)
    return {
        label: (joint[:, 0].copy(), back[:, 0].copy())
        for label, (joint, back) in cpp_state_roundtrip(
            rows, zeros, zeros, eigen
        ).items()
    }


def cpp_state_roundtrip(position, velocity, torque, eigen="/usr/include/eigen3"):
    """Run p_to_s then s_to_p without replacing the intermediate state.

    Inputs are three N×4 arrays in rad, rad/s and N·m, left upper/lower then
    right upper/lower. Each version returns (joint, motor_back) as two N×3×4
    arrays, with position, velocity and torque on axis 1. The joint columns
    are left pitch/roll then right pitch/roll. A failed ankle yields NaNs on
    its side only. The archived implementation's torque defect is preserved.
    """
    fields = [np.asarray(a, dtype=np.float64) for a in (position, velocity, torque)]
    if any(
        a.ndim != 2 or a.shape[1] != 4 or a.shape != fields[0].shape for a in fields
    ):
        raise ValueError(
            "Expected equal N×4 motor position, velocity and torque arrays"
        )
    return _compile_and_run(np.stack(fields, axis=1), None, eigen)[0]


def cpp_both_roundtrips(motor, joint, eigen="/usr/include/eigen3"):
    """Run both measured inputs independently after compiling each source once.

    Each input is N×3×4 (position, velocity, torque) in cpp_state_roundtrip
    order. Return two version-indexed dictionaries with (joint, motor_back)
    and (motor, joint_back), respectively. All arrays retain the input shape.
    """
    motor = np.asarray(motor, dtype=np.float64)
    joint = np.asarray(joint, dtype=np.float64)
    if motor.shape[1:] != (3, 4) or joint.shape != motor.shape:
        raise ValueError("Expected matching N×3×4 motor and joint states")
    return _compile_and_run(motor, joint, eigen)


def _compile_and_run(motor, joint, eigen):
    eigen = Path(eigen).resolve()
    if not (eigen / "Eigen/Core").is_file():
        raise FileNotFoundError(f"Missing Eigen/Core in {eigen}")
    motor_results, joint_results = {}, {}

    def run(exe, rows, *flags):
        output = subprocess.run(
            [str(exe), *flags], input=rows.tobytes(), stdout=subprocess.PIPE, check=True
        ).stdout
        values = np.frombuffer(output, dtype=np.float64).reshape(len(rows), 2, 3, 4)
        return values[:, 0].copy(), values[:, 1].copy()

    with tempfile.TemporaryDirectory(prefix="ankle-roundtrip-") as tmp:
        main = Path(tmp) / "runner.cpp"
        main.write_text(_RUNNER)
        for label, version in cpp_versions().items():
            exe = Path(tmp) / label
            subprocess.run(
                [
                    "g++",
                    "-O2",
                    "-std=c++14",
                    f"-I{eigen}",
                    f"-I{_REF}",
                    str(_ROOT / version["source"]),
                    str(main),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            motor_results[label] = run(exe, motor)
            if joint is not None:
                joint_results[label] = run(exe, joint, "--joint")
    return motor_results, joint_results
