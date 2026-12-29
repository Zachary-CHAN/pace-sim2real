"""Independent verification of XCBOT geometry, URDF and companion loop constraints."""

import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ..r1_model import ASSETS
from .kinematics import (
    DEFAULT_GEOMETRY,
    PREVIOUS_GEOMETRY,
    V14_RODS_GEOMETRY,
    ParallelAnkle,
)
from .urdf import FOLDER, MESH_GEOMETRY, SIDES, build_tree, verify_mesh_source
from .validation import LoopSolver, check_grid, configured_models


class AnkleUrdfTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = {}
        cls.closed = {}
        for side in SIDES:
            path = FOLDER / f"{side}_ankle.urdf"
            cls.solver[side] = LoopSolver(mujoco.MjModel.from_xml_path(str(path)), side)
            cls.closed[side] = mujoco.MjModel.from_xml_path(
                str(path.with_suffix(".xml"))
            )

    def test_source_meshes_axes_limits_and_inertia(self):
        verify_mesh_source()
        source = ET.parse(ASSETS / "xcbot_v14.urdf")
        for side in SIDES:
            path = FOLDER / f"{side}_ankle.urdf"
            self.assertEqual(path.read_bytes(), build_tree(side))
            tree = ET.parse(path)
            self.assertEqual(len(tree.findall("link")), 13)
            self.assertEqual(len(tree.findall("joint")), 12)
            for suffix in ("ankle_pitch", "ankle_roll", "knee"):
                key = f"link[@name='{side}_{suffix}_link']/inertial"
                for field in ("origin", "mass", "inertia"):
                    query = f"{key}/{field}"
                    self.assertEqual(tree.find(query).attrib, source.find(query).attrib)
                if suffix != "knee":
                    key = f"joint[@name='{side}_{suffix}_joint']"
                    for field in ("parent", "child", "origin", "axis", "limit"):
                        query = f"{key}/{field}"
                        self.assertEqual(
                            tree.find(query).attrib, source.find(query).attrib
                        )
            self.assertEqual(self.solver[side].model.nmesh, 5)
            self.assertEqual(self.closed[side].neq, 2)
            self.assertFalse(self.closed[side].geom_contype.any())

    def test_cartesian_solution_matches_cad_and_previous_assembly(self):
        for side in SIDES:
            with self.subTest(side=side):
                stats, _, _ = check_grid(
                    self.solver[side],
                    ParallelAnkle(side, MESH_GEOMETRY),
                    9,
                    self.closed[side],
                )
                self.assertEqual(stats["reachable"], 73)
                self.assertLess(stats["mjcf_max_closure_m"], 1e-11)
                self.assertLess(stats["motor_grid_fk_max_rad"], 1e-9)
                # Archived crank dimensions differ from CAD. Only the
                # kinematic frames are relevant to this regression.
                tree = ET.fromstring(build_tree(side, PREVIOUS_GEOMETRY))
                for link in tree.findall("link"):
                    for elem in link.findall("visual") + link.findall("collision"):
                        link.remove(elem)
                previous = mujoco.MjModel.from_xml_string(
                    ET.tostring(tree, encoding="unicode")
                )
                stats, _, _ = check_grid(
                    LoopSolver(previous, side),
                    ParallelAnkle(side, PREVIOUS_GEOMETRY),
                    9,
                )
                self.assertEqual(stats["reachable"], 73)
                self.assertEqual(stats["rejected_no_closure"], 8)
                self.assertLess(stats["motor_grid_fk_max_rad"], 1e-9)

    def _check_assembly(self, side, geometry, reachable):
        ankle = ParallelAnkle(side, geometry)
        solver, closed, assembly = configured_models(ankle, geometry)
        np.testing.assert_array_equal(ankle.A[:, 1], ankle.B0[:, 1])
        np.testing.assert_allclose(
            1000 * np.linalg.norm(ankle.v, axis=1), 55, atol=1e-9, rtol=0
        )
        np.testing.assert_allclose(assembly["crank_radius_mm"], 55, atol=1e-9, rtol=0)
        np.testing.assert_allclose(
            1000 * solver.lengths, [277, 164.5], atol=1e-9, rtol=0
        )
        phase = np.degrees(np.arctan2(ankle.v[:, 2], -ankle.v[:, 0]))
        np.testing.assert_allclose(
            assembly["crank_phase_deg"], phase, atol=1e-9, rtol=0
        )
        np.testing.assert_allclose(ankle.inverse([0, 0]), 0, atol=1e-12)
        self.assertLess(assembly["visual_max_center_error_mm"], 1e-4)
        stats, _, _ = check_grid(solver, ankle, 9, closed)
        self.assertEqual(stats["reachable"], reachable)
        self.assertEqual(stats["rejected_no_closure"], 81 - reachable)
        self.assertLess(stats["mjcf_max_closure_m"], 1e-11)
        self.assertLess(stats["motor_grid_fk_max_rad"], 1e-9)
        default = [-0.6, 0]
        motors = solver.solve(default)[solver.m]
        # Apply the assembled motor angles to the untouched V14 linkage.
        errors = 1000 * self.solver[side].length_errors(default, motors)
        return ankle, assembly, motors, errors

    def test_solidworks_assembly_and_mesh_alignment(self):
        for side, sign in zip(SIDES, (1, -1)):
            with self.subTest(side=side):
                ankle, assembly, motors, errors = self._check_assembly(
                    side, DEFAULT_GEOMETRY, reachable=72
                )
                # The supplied XYZ points are for the right ankle. Only Y mirrors.
                mirror = [1, -sign, 1]
                np.testing.assert_allclose(
                    ankle.A * 1000,
                    np.array([[-3, 51, 276.68], [-6, -51, 163.68]]) * mirror,
                    atol=1e-9,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    assembly["foot_centers_mm"],
                    np.array([[-58, 35.5, 0], [-61, -35.5, 0]]) * mirror,
                    atol=1e-9,
                    rtol=0,
                )
                self.assertAlmostEqual(assembly["foot_transverse_spacing_mm"], 71)
                self.assertAlmostEqual(
                    assembly["foot_center_distance_mm"], np.hypot(71, 3)
                )
                np.testing.assert_allclose(
                    assembly["crank_phase_deg"],
                    [-0.11876304705, 0.09180742891],
                    atol=1e-9,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    assembly["zero_motor_jacobian"],
                    [
                        [-sign * 1.054547720924, 0.645455932635],
                        [sign * 1.109092332121, 0.645455373612],
                    ],
                    atol=1e-10,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    assembly["visual_offset_mm"],
                    [[0, 8 * sign, 0], [0, -8 * sign, 0]],
                    atol=1e-10,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    motors,
                    sign * np.array([0.638348540275, -0.676408904699]),
                    atol=1e-10,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    errors, [-1.72532024556, -3.43061958893], atol=1e-8, rtol=0
                )

    def test_archived_v14_assembly_and_mesh_alignment(self):
        for side, sign in zip(SIDES, (1, -1)):
            with self.subTest(side=side):
                ankle, assembly, motors, errors = self._check_assembly(
                    side, V14_RODS_GEOMETRY, reachable=73
                )
                mesh = ParallelAnkle(side, MESH_GEOMETRY)
                # The Y translation changes only the point representing the shaft.
                np.testing.assert_array_equal(ankle.A[:, [0, 2]], mesh.A[:, [0, 2]])
                np.testing.assert_array_equal(ankle.C0, mesh.C0)
                self.assertAlmostEqual(assembly["foot_transverse_spacing_mm"], 75)
                np.testing.assert_allclose(
                    assembly["crank_phase_deg"],
                    [-0.135711999, -0.022730255],
                    atol=1e-9,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    assembly["visual_offset_mm"],
                    [[0, 10 * sign, 0], [0, -10 * sign, 0]],
                    atol=1e-10,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    motors,
                    sign * np.array([0.6004831923141, -0.6000722824232]),
                    atol=1e-10,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    errors, [-0.02205663049, -0.00334613690], atol=1e-8, rtol=0
                )

    def test_previous_motor_axes_and_remaining_ball_center_differences(self):
        default = np.array([-0.6, 0.0])
        for side, sign in zip(SIDES, (1, -1)):
            solver = self.solver[side]
            configured = ParallelAnkle(side, PREVIOUS_GEOMETRY)
            mesh = ParallelAnkle(side, MESH_GEOMETRY)
            np.testing.assert_array_equal(configured.A, mesh.A)
            self.assertEqual(configured.A[1, 0], -0.006)
            # The two CAD crank radii equal the fore-aft offset of both foot balls.
            # At pure pitch this gives an independent, simple identity.
            for pitch in (-0.78, -0.6, -0.1, 0, 0.25, 0.65):
                expected = np.array([-pitch, pitch]) * sign
                state = solver.solve([pitch, 0])
                np.testing.assert_allclose(
                    state[solver.m], expected, rtol=0, atol=1e-10
                )
                fk = solver.solve(expected, "fk")
                np.testing.assert_allclose(fk[solver.q], [pitch, 0], rtol=0, atol=1e-10)
            motors = configured.inverse(default)
            np.testing.assert_allclose(
                motors,
                sign * np.array([0.60115661017713, -0.59781241749042]),
                atol=1e-10,
                rtol=0,
            )
            # Both remaining offsets are small but signed, even with identical axes.
            np.testing.assert_allclose(
                1000 * solver.length_errors(default, motors),
                [-0.05278340656, 0.10135414551],
                atol=1e-8,
                rtol=0,
            )
            np.testing.assert_allclose(
                configured.forward(solver.solve(default)[solver.m]),
                [-0.60052015569, -sign * 0.00243832132],
                atol=1e-10,
                rtol=0,
            )
