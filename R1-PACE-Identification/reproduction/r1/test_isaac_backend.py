"""Integration with a real, headless Isaac Lab OVPhysX scene when installed."""

import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from .excitation import waveform
from .isaac_backend import IsaacSimulator
from .r1_model import ASSETS, LEG_JOINTS, SAMPLE_DT, default_pose


@unittest.skipUnless(find_spec("isaaclab_ov") and find_spec("ovphysx"), "Requires Isaac Lab OVPhysX")
class IsaacBackendTests(unittest.TestCase):
    def test_parallel_fixture_properties_and_replay(self):
        cfg = json.loads((ASSETS / "actuators.json").read_text())
        names = list(cfg)
        joints = LEG_JOINTS[::-1]  # Deliberately different from the USD and recording orders.
        columns = [names.index(name) for name in joints]
        pose = default_pose(names)
        t = np.arange(0, 1, SAMPLE_DT)
        targets = np.tile(pose, (len(t), 1))
        targets[:, columns] += 0.1 * waveform(t, 1, 0.2, 3)[:, None]
        nominal = [[cfg[j]["armature"], 0.4, 0.2, 0.005, 1, 0.5] for j in joints]
        params = np.array([nominal] * 5)
        params[1, :, 5] = 1
        params[2, :, 0] = 0.1
        params[3, :, 4] = 4
        params[4, :, 1] = 0

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        device = os.environ.get("PACE_TEST_DEVICE", "cpu")
        sim = IsaacSimulator(Path(tmp.name), names, SAMPLE_DT, len(params), device, cfg)
        self.addCleanup(sim.close)
        self.assertEqual(sim.info["substeps"], 2)
        self.assertEqual(sim.info["integration_dt_s"], 0.00125)
        self.assertIn("wrist", sim.info["stability_warning"])
        self.assertTrue(sim._pos.is_fixed_base)
        native = list(sim._pos.dof_names)
        self.assertCountEqual(native, names)
        masses = sim._view.get_attribute("articulation_body_mass").numpy()
        np.testing.assert_allclose(masses.sum(axis=1), sim.info["mass_kg"], rtol=1e-6)

        y = sim.simulate(joints, params, targets, full=True, initial=pose)
        self.assertEqual(y.shape, (len(params), len(t), 29))
        np.testing.assert_allclose(y[:, 0], np.tile(pose, (len(params), 1)), atol=1e-7)
        # Wrist roll should settle near the rest pose under the nominal PD.
        self.assertLess(np.max(np.abs(y[:, :, names.index("left_wrist_roll_joint")])), 0.05)
        for k in range(1, len(params)):
            self.assertGreater(np.max(np.abs(y[0] - y[k])), 1e-6)
        armature = sim._view.get_attribute("articulation_dof_armature").numpy()
        friction = sim._view.get_attribute("articulation_dof_friction_properties").numpy()
        for i, name in enumerate(native):
            if name in joints:
                p = params[:, joints.index(name)]
                np.testing.assert_allclose(armature[:, i], p[:, 0])
                np.testing.assert_allclose(friction[:, i], np.c_[p[:, 2], p[:, 2] * p[:, 5], p[:, 1]])
            else:
                np.testing.assert_allclose(armature[:, i], cfg[name]["armature"])
                np.testing.assert_array_equal(friction[:, i], 0)

        # A shorter, five-field replay must match ratio=1 with all state reset.
        replay = sim.simulate(joints, params[:1, :, :5], targets, initial=pose)
        np.testing.assert_allclose(replay, y[1:2, :, columns], atol=1e-6)
        params[0, 0, 4] += 1
        with self.assertRaisesRegex(ValueError, "shared"):
            sim.simulate(joints, params, targets, initial=pose)

        # Independent clock check. Two PD updates per recorded command must
        # agree with one update per duplicated command and twice the delay.
        sim.close()
        with self.assertRaisesRegex(ValueError, "substeps"):
            IsaacSimulator(Path(tmp.name), names, SAMPLE_DT, 1, device, cfg, substeps=0)
        fine = IsaacSimulator(Path(tmp.name), names, SAMPLE_DT / 2, 1, device, cfg, substeps=1)
        self.addCleanup(fine.close)
        self.assertEqual(fine.info["substeps"], 1)
        p = params[3:4].copy()
        p[:, :, 4] *= 2
        dense = fine.simulate(joints, p, np.repeat(targets[:100], 2, axis=0), initial=pose)
        np.testing.assert_allclose(dense[:, ::2], y[3:4, :100, columns], atol=1e-6)
