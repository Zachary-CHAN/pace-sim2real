"""Reproducible mechanism limits independent of the private log files."""

import unittest
import numpy as np
from .kinematics import (
    DEFAULT_GEOMETRY,
    V14_RODS_GEOMETRY,
    KinematicsError,
    ParallelAnkle,
)
from .workspace import lower_x_swap, margin, roll_bounds
from .walk_check import rod_distance_range


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.new = ParallelAnkle("left", DEFAULT_GEOMETRY)
        self.old = ParallelAnkle("left", V14_RODS_GEOMETRY)
        self.pose = np.array([-0.761908, -0.533431])

    def test_sphere_circle_test_and_inverse(self):
        for a, expected in [(self.new, 166.607449), (self.old, 162.751617)]:
            lo, hi = rod_distance_range(a, a._foot_points(self.pose))
            self.assertAlmostEqual(lo[1] * 1000, expected, places=5)
            self.assertGreater(hi[1], a.length[1])
            self.assertGreater(margin(a, self.pose)[0], 0)
        with self.assertRaisesRegex(KinematicsError, "Unreachable"):
            self.new.inverse(self.pose)
        self.old.inverse(self.pose)

    def test_x_and_y_separately(self):
        self.assertAlmostEqual(
            lower_x_swap(self.old, self.new, self.pose), 167.287117, places=5
        )
        self.assertAlmostEqual(
            lower_x_swap(self.new, self.old, self.pose), 162.057605, places=5
        )

    def test_ik_switches_at_tangency_and_mirrors(self):
        p = self.pose[0]
        for a, geometry, limit in (
            (self.new, DEFAULT_GEOMETRY, -0.43642988),
            (self.old, V14_RODS_GEOMETRY, -0.60872741),
        ):
            lo, hi = roll_bounds(a, p)
            self.assertAlmostEqual(lo, limit, places=7)
            self.assertAlmostEqual(margin(a, np.array([p, lo]))[1], 0, places=10)
            a.inverse([p, lo + 1e-5])
            with self.assertRaises(KinematicsError):
                a.inverse([p, lo - 1e-5])
            np.testing.assert_allclose(
                roll_bounds(ParallelAnkle("right", geometry), p), [-hi, -lo]
            )
            np.testing.assert_allclose(roll_bounds(a, 0), [-0.8, 0.8])
