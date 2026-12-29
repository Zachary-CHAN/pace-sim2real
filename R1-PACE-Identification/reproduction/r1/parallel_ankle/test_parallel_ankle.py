"""不仅测试正逆解，还检查速度导数、虚功和原C++的力矩变量错误。"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ..excitation import motor_commands, waveform
from .delay import delayed_commands, steps_to_ms
from .kinematics import (
    DEFAULT_GEOMETRY,
    PREVIOUS_GEOMETRY,
    V14_RODS_GEOMETRY,
    KinematicsError,
    ParallelAnkle,
)
from .pace_bridge import patch_pace_numpy

STL_GEOMETRY = (
    Path(__file__).resolve().parents[1] / "assets" / "ankle" / "geometry.json"
)
GEOMETRIES = (DEFAULT_GEOMETRY, V14_RODS_GEOMETRY, STL_GEOMETRY, PREVIOUS_GEOMETRY)


class Checks(unittest.TestCase):
    def test_mirrored_workspace_edges_and_mixed_batches(self):
        # All these poses close. Without backtracking, Newton attempts an
        # unreachable intermediate step and rejects the whole batch.
        for geometry, edge in (
            (DEFAULT_GEOMETRY, [[-0.8, 0.508], [0.8, -0.656], [-0.8, -0.389]]),
            (V14_RODS_GEOMETRY, [[-0.79, 0.58], [0.8, -0.71], [-0.8, 0.57]]),
            (PREVIOUS_GEOMETRY, [[-0.79, 0.58], [0.8, -0.71], [-0.8, 0.57]]),
            (STL_GEOMETRY, [[-0.655, 0.73], [0.8, 0.735], [-0.8, -0.575]]),
        ):
            poses = np.array([[0.0, 0.0], [-0.6, 0.0], [-0.78, 0.18], *edge]).reshape(
                2, 3, 2
            )
            left = ParallelAnkle("left", geometry)
            for side, sign in (("left", 1), ("right", -1)):
                with self.subTest(geometry=geometry, side=side):
                    a = ParallelAnkle(side, geometry)
                    q = poses * [1, sign]
                    m = a.inverse(q)
                    np.testing.assert_allclose(
                        m, sign * left.inverse(poses), atol=1e-12
                    )
                    for start in (None, [-0.6, 0.0]):
                        np.testing.assert_allclose(
                            a.forward(m, start), q, atol=1e-10, rtol=0
                        )
                    np.testing.assert_allclose(
                        a.forward(m[-1, 0]), q[-1, 0], atol=1e-10
                    )
                    for pitch in (-0.8, 0.8):
                        for roll in (-0.8, 0.8):
                            with self.assertRaisesRegex(KinematicsError, "Unreachable"):
                                a.inverse([pitch, roll])

    def test_reachability_depends_on_rod_length_and_zero_pose(self):
        # The 71 mm assembly has a smaller workspace on the 41 x 41 grid.
        # The two 75 mm models have equal counts, but different boundaries.
        for side, sign in (("left", 1), ("right", -1)):
            configured = ParallelAnkle(side)
            v14_rods = ParallelAnkle(side, V14_RODS_GEOMETRY)
            previous = ParallelAnkle(side, PREVIOUS_GEOMETRY)
            mesh = ParallelAnkle(side, STL_GEOMETRY)
            for valid, invalid, pitch, roll in (
                (mesh, configured, -0.8, 0.509),
                (mesh, configured, 0.8, -0.657),
                (mesh, configured, -0.8, -0.390),
                (v14_rods, mesh, 0.76, -0.76),
                (mesh, v14_rods, -0.6, -0.76),
                (previous, mesh, 0.8, 0.76),
                (mesh, previous, -0.8, -0.575),
            ):
                q = [pitch, sign * roll]
                np.testing.assert_allclose(
                    valid.forward(valid.inverse(q)), q, atol=1e-10, rtol=0
                )
                with self.assertRaisesRegex(KinematicsError, "Unreachable"):
                    invalid.inverse(q)

    def test_rod_lengths_require_the_assembled_crank_zero(self):
        cfg = json.loads(DEFAULT_GEOMETRY.read_text())
        self.assertEqual(cfg["rod_lengths_m"], [0.277, 0.1645])
        # The horizontal drawing is only a reference. Its BC is longer
        # than the upper rod but shorter than the lower rod.
        b = np.array(cfg["left_A"]) + [-0.055, 0, 0]
        np.testing.assert_allclose(
            1000 * np.linalg.norm(b - cfg["left_C0"], axis=1),
            [277.11382571066, 164.41226353286],
            atol=1e-10,
            rtol=0,
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "horizontal.json"
            for i in range(2):
                horizontal = np.array(cfg["left_B0"])
                horizontal[i] = b[i]
                path.write_text(json.dumps(dict(cfg, left_B0=horizontal.tolist())))
                with self.assertRaisesRegex(KinematicsError, "Rod lengths"):
                    ParallelAnkle("left", path)

    def test_absolute_motor_feedback_and_limits(self):
        for geometry in GEOMETRIES:
            a = ParallelAnkle("left", geometry)
            m = a.inverse([[0, 0], [-0.6, 0]])
            for extra_turn in (2 * np.pi, -2 * np.pi):
                bad = m.copy()
                bad[1, 0] += extra_turn
                with self.assertRaisesRegex(KinematicsError, "branch"):
                    a.forward(bad)
            a.config["motor_limits_rad"] = [[-0.5, 0.5], [-0.5, 0.5]]
            with self.assertRaisesRegex(KinematicsError, "Motor limit"):
                a.forward(m)
            with self.assertRaisesRegex(KinematicsError, "Motor limit"):
                a.inverse([-0.6, 0])

    def test_default_leg_sweeps_on_both_command_clocks(self):
        for dt in (0.0025, 0.020):
            for duration, f0, f1, amplitude in ((8, 0.2, 3, 0.18), (6, 3, 0.4, 0.12)):
                t = np.arange(round(duration / dt)) * dt
                for side, channels in (("left", (4, 5)), ("right", (10, 11))):
                    wave = np.column_stack(
                        [waveform(t, duration, f0, f1, channel=i) for i in channels]
                    )
                    q = [-0.6, 0] + amplitude * wave
                    for geometry in GEOMETRIES:
                        with self.subTest(
                            dt=dt, duration=duration, side=side, geometry=geometry
                        ):
                            ankle = ParallelAnkle(side, geometry)
                            m = motor_commands(ankle, q, dt)
                            decoded = ankle.forward(m, q[0])
                            np.testing.assert_allclose(
                                ankle.forward(m), decoded, atol=1e-10, rtol=0
                            )
                            np.testing.assert_allclose(
                                ankle.inverse(decoded), m, atol=1e-10, rtol=0
                            )
                            spectrum = abs(np.fft.rfft(m, axis=0)) / len(m)
                            self.assertLess(
                                spectrum[np.fft.rfftfreq(len(m), dt) > 3].max(), 1e-10
                            )

    def test_both_sides_roundtrip_and_analytic_jacobian(self):
        q = np.random.default_rng(3).uniform(-0.35, 0.35, (300, 2))
        h = 1e-6
        for side in ["left", "right"]:
            a = ParallelAnkle(side)
            np.testing.assert_allclose(a.forward(a.inverse(q)), q, atol=1e-10)
            numerical = np.stack(
                [
                    (a.inverse(q + np.eye(2)[i] * h) - a.inverse(q - np.eye(2)[i] * h))
                    / (2 * h)
                    for i in range(2)
                ],
                axis=-1,
            )
            np.testing.assert_allclose(a.jacobian(q), numerical, atol=2e-8)

    def test_velocity_torque_and_power(self):
        rng = np.random.default_rng(6)
        q = rng.uniform(-0.25, 0.25, (100, 2))
        v = rng.normal(size=q.shape)
        tau = rng.normal(size=q.shape)
        for side in ["left", "right"]:
            a = ParallelAnkle(side)
            motor = a.joint_to_motor(q, v, tau)
            joint = a.motor_to_joint(
                motor["position"], motor["velocity"], motor["torque"]
            )
            np.testing.assert_allclose(joint["velocity"], v, atol=1e-10)
            np.testing.assert_allclose(joint["torque"], tau, atol=1e-10)
            np.testing.assert_allclose(
                np.sum(v * tau, axis=-1),
                np.sum(motor["velocity"] * motor["torque"], axis=-1),
                atol=1e-10,
            )

    def test_torque_is_not_velocity(self):
        a = ParallelAnkle()
        m = a.inverse([0.1, -0.1])
        tau = np.array([3.0, 5.0])
        r = a.motor_to_joint(m, velocity=[0, 0], torque=tau)
        np.testing.assert_allclose(
            r["torque"], a.jacobian([0.1, -0.1]).T @ tau, atol=1e-10
        )
        self.assertGreater(np.linalg.norm(r["torque"]), 1.0)

    def test_paper_symmetric_reference_configuration(self):
        # 论文Table 1/Table 3：lbar=.085, lrod=.135, spacing=.043；并非R1尺寸。
        cfg = json.loads(DEFAULT_GEOMETRY.read_text())
        cfg.update(
            left_A=[[0, -0.0215, 0.135], [0, 0.0215, 0.135]],
            left_B0=[[-0.085, -0.0215, 0.135], [-0.085, 0.0215, 0.135]],
            left_C0=[[-0.085, -0.0215, 0], [-0.085, 0.0215, 0]],
            rod_lengths_m=[0.135, 0.135],
            joint_limits_rad=[[-1.2, 1.2], [-0.8, 0.8]],
            motor_directions={"left": [1, 1], "right": [1, 1]},
        )
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "paper.json"
            p.write_text(json.dumps(cfg))
            a = ParallelAnkle("left", p)
            actual = np.sort(np.rad2deg(a.inverse(np.deg2rad([-50, 15]))))
            np.testing.assert_allclose(
                actual, np.sort([-46.38490723, -53.91584432]), atol=1e-7
            )

    def test_delay_units_and_history(self):
        self.assertEqual(float(steps_to_ms(5, 0.0025)), 12.5)
        t = np.arange(10) * 0.0025
        u = np.column_stack((np.arange(10), 10 + np.arange(10)))
        v = delayed_commands(t, u, [5.0, 7.5])
        np.testing.assert_array_equal(v[:, 0], u[np.maximum(np.arange(10) - 2, 0), 0])
        np.testing.assert_array_equal(v[:, 1], u[np.maximum(np.arange(10) - 3, 0), 1])
        with self.assertRaises(ValueError):
            delayed_commands(t, u, [1.0, 1.0])

    def test_different_motor_delays_create_cross_axis_motion(self):
        a = ParallelAnkle()
        t = np.arange(500) * 0.0025
        q = np.column_stack((0.12 * np.sin(6 * t), np.zeros(len(t))))
        delayed = delayed_commands(t, a.inverse(q), [0, 10])
        recovered = a.forward(delayed)
        self.assertGreater(np.max(np.abs(recovered[:, 1])), 0.001)

    def test_invalid_is_not_silently_zero(self):
        a = ParallelAnkle()
        with self.assertRaises(KinematicsError):
            a.inverse([1.0, 0])
        with self.assertRaises(KinematicsError):
            a.forward([2.0, 2.0])

    def test_pace_bridge_preserves_other_joints_and_bias_convention(self):
        t = np.arange(20) * 0.0025
        names = [
            "hip",
            "left_ankle_pitch_joint",
            "left_ankle_roll_joint",
            "right_ankle_pitch_joint",
        ]
        base = dict(time=t, des_dof_pos=np.ones((20, 4)), dof_pos=np.full((20, 4), 2.0))
        decoded = dict(
            time_s=t,
            joint_command_rad=np.tile([0.2, 0.3], (20, 1)),
            joint_position_rad=np.tile([0.1, 0.2], (20, 1)),
        )
        result = patch_pace_numpy(
            base, names, decoded, "left", joint_encoder_bias_rad=[0.01, 0.02]
        )
        np.testing.assert_allclose(
            result["des_dof_pos"][:, 1:3], np.tile([0.19, 0.28], (20, 1))
        )
        np.testing.assert_array_equal(
            result["dof_pos"][:, [0, 3]], base["dof_pos"][:, [0, 3]]
        )
        np.testing.assert_array_equal(base["dof_pos"], np.full((20, 4), 2.0))
        with self.assertRaises(ValueError):
            patch_pace_numpy(
                dict(base, time=t + 0.01),
                names,
                decoded,
                "left",
                joint_encoder_bias_rad=[0, 0],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
