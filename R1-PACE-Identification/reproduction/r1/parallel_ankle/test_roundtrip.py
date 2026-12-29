"""Motor feedback replay regressions independent of the private logs."""

import unittest

import numpy as np

from tools.ankle_roundtrip_cpp import cpp_versions

from .roundtrip import GEOMETRIES, groups, python_roundtrip, speed_selection, summarize


class RoundtripTest(unittest.TestCase):
    def test_speed_bins_and_repeated_positions(self):
        speeds = np.array([[4, -4, -4, 4], [4, -4, 13, 4], [-4] * 4, [4] * 4]) / 1000
        mask, info = speed_selection(speeds)
        self.assertEqual(info["exact_zero"], 0)
        np.testing.assert_equal(mask, [True, False, True, True])
        mask, info = speed_selection(np.vstack((np.zeros(4), speeds)))
        self.assertEqual(info["exact_zero"], 1)
        np.testing.assert_equal(mask, [True, False, False, False, False])
        motor = np.array([[0.19] * 4, [-0.1] * 4, [0.19] * 4, [0.05] * 4, [-0.1] * 4])
        first, group, count = groups(motor)
        np.testing.assert_equal(first, [0, 1, 3])
        np.testing.assert_equal(count, [2, 2, 1])
        np.testing.assert_equal(motor[first][group], motor)

    def test_feedback_roundtrip_keeps_unrounded_intermediate(self):
        self.assertEqual(set(cpp_versions()), set(GEOMETRIES))
        motor = np.array(
            [[0.247387, -0.357252, -0.383192, 0.400358], [4, 0, -0.383192, 0.400358]]
        )
        for version, geometry in GEOMETRIES.items():
            with self.subTest(version=version):
                q, back = python_roundtrip(motor, geometry)
                np.testing.assert_allclose(back[0], motor[0], atol=1e-11, rtol=0)
                self.assertTrue(np.isnan(back[1, :2]).all())
                np.testing.assert_equal(q[0, 2:], q[1, 2:])
                np.testing.assert_equal(back[0, 2:], back[1, 2:])

    def test_common_comparison_excludes_failures_but_keeps_large_errors(self):
        motor = np.zeros((3, 4))
        recovered = motor.copy()
        recovered[0, 0] = 0.2
        q = motor.copy()
        q[1, 0] = np.nan
        q[2, 1] = 0.81
        report = summarize(
            motor,
            {"current_python": (q, recovered), "previous_python": (motor, motor)},
            np.tile([-0.8, 0.8], (4, 1)),
        )
        self.assertEqual(report["common"], 1)
        current = report["models"]["current_python"]
        self.assertEqual((current["rejected"], current["outside_urdf"]), (1, 1))
        self.assertAlmostEqual(current["common_error_rad"]["overall_rmse"], 0.1)
        self.assertAlmostEqual(current["max_abs_rad"], 0.2)
