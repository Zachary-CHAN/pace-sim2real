"""检查模型是否真闭合、真传力，以及运动是不是物理积分算出来的。"""

import json
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from ..parallel_ankle.kinematics import ParallelAnkle
from .experiment import command
from .model import DEFAULT_DYNAMICS, build_model
from .simulator import ClosedChainSimulator


class PhysicsChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_geometry_really_closes_both_sides(self):
        model, _, _, _ = build_model(self.root / "model.xml")
        d = mujoco.MjData(model)
        rng = np.random.default_rng(5)
        for side in ["left", "right"]:
            ankle = ParallelAnkle(side)
            for q in rng.uniform(-0.25, 0.25, (20, 2)):
                mujoco.mj_resetData(model, d)
                for axis, value in zip(["pitch", "roll"], q):
                    d.joint(side + "_ankle_" + axis + "_joint").qpos[0] = value
                m = ankle.inverse(q)
                C = ankle._foot_points(q)
                for i, motor in enumerate(["upper", "lower"]):
                    prefix = side + "_" + motor
                    theta = m[i] * ankle.directions[i]
                    c, s = np.cos(theta), np.sin(theta)
                    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
                    B = ankle.A[i] + rotation @ (ankle.B0[i] - ankle.A[i])
                    v0 = ankle.C0[i] - ankle.B0[i]
                    v1 = rotation.T @ (C[i] - B)
                    a, b = v0 / np.linalg.norm(v0), v1 / np.linalg.norm(v1)
                    quat = np.r_[1 + np.dot(a, b), np.cross(a, b)]
                    quat /= np.linalg.norm(quat)
                    d.joint(prefix + "_motor").qpos[0] = m[i]
                    d.joint(prefix + "_ball").qpos[:] = quat
                mujoco.mj_forward(model, d)
                for motor in ["upper", "lower"]:
                    prefix = side + "_" + motor
                    np.testing.assert_allclose(
                        d.site(prefix + "_rod_tip").xpos, d.site(prefix + "_foot_tip").xpos, atol=1e-12
                    )

    def test_direct_drives_removed_and_mass_is_physical(self):
        model, _, _, cfg = build_model(self.root / "model.xml")
        self.assertEqual(model.neq, 4)
        for side in ["left", "right"]:
            for axis in ["pitch", "roll"]:
                self.assertEqual(
                    mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_ACTUATOR, "pd_" + side + "_ankle_" + axis + "_joint"
                    ),
                    -1,
                )
            for motor in ["upper", "lower"]:
                self.assertAlmostEqual(
                    model.body(side + "_" + motor + "_rod").mass[0], cfg["rod_mass_kg"]
                )
                self.assertGreater(model.body(side + "_" + motor + "_rod").inertia.min(), 0)

    def test_live_steps_match_rollout(self):
        sim = ClosedChainSimulator(self.root / "model.xml")
        try:
            dataset = command(sim.ankle, sim.sample_dt, 2.0)
            _, _, states = sim.predict(dataset, [5, 15], full=True)
            controls = sim.controls(dataset, [5, 15])[0]
            data = mujoco.MjData(sim.model)
            mujoco.mj_setState(sim.model, data, sim.initial, mujoco.mjtState.mjSTATE_FULLPHYSICS)
            for k in range(0, 200):
                np.testing.assert_allclose(data.qpos, states[0, k, 1 : 1 + sim.model.nq], atol=1e-10)
                for substep in range(sim.substeps):
                    data.ctrl[:] = controls[k * sim.substeps + substep]
                    mujoco.mj_step(sim.model, data)
            report = sim.audit(states[0])
            self.assertLess(report["max_closure_gap_m"], 1e-4)
            self.assertEqual(report["warnings_in_audit"], 0)
        finally:
            sim.close()

    def test_disconnecting_rods_breaks_motor_to_foot_transmission(self):
        sim = ClosedChainSimulator(self.root / "model.xml")
        try:
            dataset = command(sim.ankle, sim.sample_dt, 2.0, axis="pitch")
            q, _ = sim.predict(dataset, [0, 0])
            # 物理负对照：去掉闭链约束后，电机仍可转，但不能再通过杆驱动脚板。
            disconnected = ClosedChainSimulator(self.root / "disconnected.xml")
            try:
                disconnected.model.eq_active0[:] = 0
                q_without, _ = disconnected.predict(dataset, [0, 0])
                self.assertGreater(np.sqrt(np.mean((q - q_without) ** 2)), 0.01)
            finally:
                disconnected.close()
        finally:
            sim.close()

    def test_rod_mass_changes_dynamics(self):
        sim = ClosedChainSimulator(self.root / "model.xml")
        try:
            dataset = command(sim.ankle, sim.sample_dt, 2.0)
            q, _ = sim.predict(dataset, [0, 0])
            cfg = json.loads(DEFAULT_DYNAMICS.read_text())
            cfg["rod_mass_kg"] *= 5
            path = self.root / "heavy.json"
            path.write_text(json.dumps(cfg))
            heavy = ClosedChainSimulator(self.root / "heavy.xml", dynamics=path)
            try:
                qheavy, _ = heavy.predict(dataset, [0, 0])
                self.assertGreater(np.sqrt(np.mean((q - qheavy) ** 2)), 1e-5)
            finally:
                heavy.close()
        finally:
            sim.close()


if __name__ == "__main__":
    unittest.main()
