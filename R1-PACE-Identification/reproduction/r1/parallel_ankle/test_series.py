"""Time-series regressions without test logs or an attached robot."""

import shutil
import unittest
from pathlib import Path

import numpy as np

from .kinematics import DEFAULT_GEOMETRY
from .series import admissible, evaluate, longest_run, power, summarize, windows
from .test_walk_check import body_sample
from .walk_check import parse_body


class SeriesTests(unittest.TestCase):
    def test_window_does_not_bridge_rejection_clock_gap_or_missing_cycle(self):
        t = 0.01 * np.arange(12)
        t[3:] += 0.04
        cycles = np.arange(12)
        cycles[6:] += 1
        valid = np.ones(12, dtype=bool)
        self.assertEqual(longest_run(cycles, t, valid).tolist(), list(range(6, 12)))
        changed = valid.copy()
        changed[7] = False
        selected, report = windows(
            np.arange(1, 13), cycles, t, np.ones(12), {"a": valid, "b": changed}
        )
        self.assertEqual(selected[0].tolist(), [8, 9, 10, 11])
        self.assertEqual(report[0]["longest_paired"]["unavailable"]["b"], 1)
        self.assertEqual(report[0]["longest_common"]["samples"], 4)

    def test_timestamp_ids_and_velocity_mismatch(self):
        raw = body_sample()
        for key, speed, torque in (
            (b"Q_a", b"Qdot_a", b"Tor_a"),
            (b"q_a", b"qdot_a", b"tor_a"),
        ):
            for i in (5, 6, 11, 12):
                base = key + f": {i:.6f}, ".encode()
                raw = raw.replace(
                    base + b"other fields",
                    base + speed + b": 0.000000, " + torque + b": 0.000000",
                )
        *_, info = parse_body(raw, include_timeline=True)
        self.assertEqual(info["control_ids"], [2])
        for key in (b"Qdot_a", b"Tor_a"):
            with self.assertRaisesRegex(ValueError, "feedback"):
                parse_body(
                    raw.replace(key + b": 0.", key + b": 1.", 1), include_timeline=True
                )

    def test_power_keeps_ankles_separate_and_rejects_unreachable_pose(self):
        joint = np.zeros((2, 3, 4))
        joint[0, 1] = [2, 1, 1, 2]
        joint[0, 2] = [3, 4, -2, -4]
        joint[1, 0] = [-0.770848, -0.486979, 0, 0]
        np.testing.assert_equal(power(joint), [[10, -10], [0, 0]])
        np.testing.assert_equal(
            admissible(joint, np.zeros_like(joint), DEFAULT_GEOMETRY), [True, False]
        )

    @unittest.skipUnless(
        shutil.which("g++") and Path("/usr/include/eigen3/Eigen/Core").exists(),
        "C++ replay requires g++ and Eigen",
    )
    def test_both_native_paths_with_nonzero_torque(self):
        motor = np.array(
            [
                [
                    [0.2, -0.23, -0.34, 0.25],
                    [1.0, -2.0, 3.0, 4.0],
                    [11.0, 3.0, -8.0, -2.0],
                ]
            ]
        )
        joint = np.array(
            [[[-0.4, 0.1, -0.25, -0.1], [0.5, -2.0, 0.0, 1.0], [3.0, 7.0, 2.0, 4.0]]]
        )
        forward, reverse, valid, iv = evaluate(motor, joint, "/usr/include/eigen3")
        for key in ("current", "previous"):
            self.assertTrue(valid[key][0] and iv[key][0])
            np.testing.assert_allclose(forward[key][1], motor, atol=1e-10, rtol=0)
            np.testing.assert_allclose(reverse[key][1], joint, atol=1e-10, rtol=0)
            np.testing.assert_allclose(
                power(forward[key][0]), power(motor), atol=1e-10, rtol=0
            )
        # The immutable archive is a negative control for torque-as-speed mistakes.
        self.assertGreater(abs(forward["legacy"][1][:, 2] - motor[:, 2]).max(), 5.0)
        result = summarize(np.arange(1), motor, joint, forward, reverse, iv)
        self.assertEqual(result["joint_common_frames"], 1)
