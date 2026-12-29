"""Regression tests for the shared fixed-base model and the two ankle plants."""

import json
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from .parallel_ankle.kinematics import ParallelAnkle
from .parallel_ankle.search import search_delays
from .parallel_ankle.simulator import AnkleDelaySimulator
from .parallel_ankle_physics.experiment import command
from .parallel_ankle_physics.simulator import ClosedChainSimulator
from .r1_model import (
    ASSETS,
    BOUNDS,
    PARAMETERS,
    ROOT,
    TIMING,
    R1Simulator,
    load_mechanics,
    prepare_model,
    provenance,
)


class XCBOTTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.model, self.names = prepare_model(self.path / "v14.xml")

    def test_complete_fixture(self):
        model = self.model
        self.assertEqual((model.nq, model.nv, model.nu), (29, 29, 29))
        self.assertAlmostEqual(model.body_mass.sum(), 74.9130267, places=5)
        np.testing.assert_allclose(model.body("pelvis").ipos, [-0.019374, -0.015075, -0.006826])
        np.testing.assert_allclose(model.joint("right_hip_yaw_joint").range, [-1.99, 2.7])
        self.assertEqual(model.nmesh, 0)
        self.assertFalse(np.any(model.geom_contype | model.geom_conaffinity))
        for head in provenance()["fixed_joints"]:
            self.assertNotIn(head, self.names)
            self.assertGreater(model.body(head.replace("_joint", "_link")).mass[0], 0)
        self.assertEqual(sum("_foot" in model.geom(i).name for i in range(model.ngeom)), 14)

    def test_joint_side_actuators_and_search_range(self):
        configs = json.loads((ASSETS / "actuators.json").read_text())
        self.assertEqual(list(configs), self.names)
        self.assertEqual(configs["left_knee_joint"]["armature"], 0.2748)
        self.assertEqual(
            configs["left_ankle_pitch_joint"], dict(kp=51.0, kd=3.3, effort=90.0, armature=0.0483)
        )
        for name, c in configs.items():
            j = self.model.joint(name)
            a = self.model.actuator("pd_" + name)
            self.assertEqual(a.trnid[0], j.id)
            self.assertEqual(a.gainprm[0], c["kp"])
            np.testing.assert_allclose(a.biasprm[:3], [0, -c["kp"], -c["kd"]])
            np.testing.assert_allclose(a.forcerange, [-c["effort"], c["effort"]])
            np.testing.assert_allclose(self.model.jnt_actfrcrange[j.id], a.forcerange)
            self.assertEqual(self.model.dof_armature[j.dofadr[0]], c["armature"])
            self.assertTrue(BOUNDS[0, 0] < c["armature"] < BOUNDS[0, 1])
        np.testing.assert_array_equal(self.model.dof_damping, 0.0)
        np.testing.assert_array_equal(self.model.dof_frictionloss, 0.0)

    def test_commands_and_delay_clocks(self):
        for dt, decimation in TIMING.values():
            model, names = prepare_model(self.path / "clock.xml", dt=dt)
            sim = R1Simulator(model, names, threads=1, decimation=decimation, reference="perturbed")
            self.addCleanup(sim.close)
            np.testing.assert_allclose(sim.truth[:, 4] * dt, 0.010)
            for i, name in enumerate(names):
                t, cmd = sim.commands(name, duration=2.0)
                self.assertAlmostEqual(t[1] - t[0], dt)
                changes = np.flatnonzero(np.diff(cmd[:, i])) + 1
                self.assertGreater(len(changes), 0)
                self.assertFalse(np.any(changes % decimation))
                self.assertTrue(np.all(cmd >= model.jnt_range[:, 0]))
                self.assertTrue(np.all(cmd <= model.jnt_range[:, 1]))

    def test_partial_fit_only_overrides_mechanics(self):
        name = "left_ankle_pitch_joint"
        p = dict(armature=0.072, damping=0.45, frictionloss=0.03, bias=0.01, delay=8)
        folder = self.path / name
        folder.mkdir()
        (folder / "best_parameters.json").write_text(json.dumps(dict(joint=name, parameters=p)))
        manifest = dict(
            status="completed",
            source=provenance(),
            parameters=PARAMETERS,
            selected_joints=[name],
            completed_joints=[name],
            joint_names=self.names,
        )
        (self.path / "manifest.json").write_text(json.dumps(manifest))
        ideal = AnkleDelaySimulator(ParallelAnkle(), self.path / "ideal.xml", self.path)
        self.addCleanup(ideal.close)
        closed = ClosedChainSimulator(self.path / "closed.xml", parameters_root=self.path)
        self.addCleanup(closed.close)
        self.assertEqual(ideal.parameters, closed.parameters)
        self.assertEqual(set(ideal.parameters[name]), set(PARAMETERS[:3]))
        np.testing.assert_array_equal(ideal.hold, closed.hold)
        for file in ["ideal.xml", "closed.xml"]:
            model = mujoco.MjModel.from_xml_path(str(self.path / file))
            i = model.joint(name).dofadr[0]
            self.assertAlmostEqual(model.dof_armature[i], 0.072)
            self.assertAlmostEqual(model.dof_damping[i], 0.45)
            self.assertAlmostEqual(model.dof_frictionloss[i], 0.03)
            self.assertAlmostEqual(
                model.dof_armature[model.joint("right_ankle_pitch_joint").dofadr[0]], 0.0483
            )

    def test_reject_old_or_incomplete_parameters(self):
        for status, source in [("completed", {"model": "R1"}), ("running", provenance())]:
            data = dict(status=status, source=source, parameters=PARAMETERS, joint_names=self.names)
            (self.path / "manifest.json").write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_mechanics(self.path)

    def test_closed_chain_motor_delays(self):
        sim = ClosedChainSimulator(self.path / "closed.xml", side="right")
        self.addCleanup(sim.close)
        train = command(sim.ankle, sim.sample_dt, 1.5)
        _, motors = sim.predict(train, [5.0, 2.5])
        train["motor_position_rad"] = motors[0]
        best, _, _, cache, _ = search_delays(
            sim, train, independent=True, generations=1, population=4, seed=42, max_delay_ms=5.0
        )
        self.assertEqual(len(cache), 9)
        np.testing.assert_allclose(best, [5.0, 2.5])

    def test_local_supermimic_parity(self):
        """Extra source-side check when the matching mjlab workspace is available."""
        xml = (
            ROOT.parents[2]
            / "supermimic_ws/mjlab_research/src/mjlab/asset_zoo/robots/hnu_r1/xmls/hnu_r1.xml"
        )
        if not xml.is_file() or not (xml.parent / "meshes").is_dir():
            self.skipTest("Optional SuperMimic model and STL assets not present")
        ref = mujoco.MjModel.from_xml_path(str(xml))
        self.assertEqual(self.names, [ref.joint(i).name for i in range(1, ref.njnt)])
        for key in ("jnt_axis", "jnt_range", "jnt_actfrcrange"):
            np.testing.assert_allclose(getattr(self.model, key), getattr(ref, key)[1:])
        self.assertEqual(self.model.nbody, ref.nbody)
        for i in range(1, ref.nbody):
            body = ref.body(i)
            actual = self.model.body(body.name)
            for key in ("mass", "ipos", "iquat", "inertia", "quat", "pos"):
                if key == "pos" and body.name == "pelvis":
                    continue
                np.testing.assert_allclose(
                    getattr(actual, key), getattr(body, key), atol=1e-7, err_msg=body.name
                )
