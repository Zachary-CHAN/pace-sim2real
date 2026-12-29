"""用独立合成轨迹检查：只估延迟、固定物理参数、验证数据不参与选参。"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .dataset import load_dataset
from .demo import collect
from .fit_delay import fit, main
from .kinematics import ParallelAnkle
from .simulator import AnkleDelaySimulator


class PipelineChecks(unittest.TestCase):
    def test_delay_only_recovery_and_frozen_mechanics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = ParallelAnkle()
            sim = AnkleDelaySimulator(a, root / "model.xml")
            try:
                original = (
                    sim.model.dof_damping.copy(),
                    sim.model.dof_frictionloss.copy(),
                    sim.model.dof_armature.copy(),
                )
                collect(sim, root / "fit.npz", [5.0, 10.0], duration=3.0, noise=0.0, seed=401)
                collect(
                    sim,
                    root / "val.npz",
                    [5.0, 10.0],
                    duration=2.5,
                    noise=0.0,
                    validation=True,
                    seed=402,
                )
                train = load_dataset(root / "fit.npz", a)
                valid = load_dataset(root / "val.npz", a)
                result = fit(
                    sim, train, valid, root / "result", independent=True, generations=4, population=4
                )
                np.testing.assert_allclose(result["delay_ms"], [5.0, 10.0])
                self.assertLess(result["validation_after"]["motor_rmse_rad"], 1e-9)
                for before, after in zip(
                    original, [sim.model.dof_damping, sim.model.dof_frictionloss, sim.model.dof_armature]
                ):
                    np.testing.assert_array_equal(before, after)
                self.assertFalse(result["online_identification"])
            finally:
                sim.close()

    def test_unverified_geometry_does_not_silently_become_hardware_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = ParallelAnkle()
            t = np.arange(10) * 0.0025
            m = np.tile(a.inverse([0.0, 0.0]), (10, 1))
            meta = dict(
                side="left",
                motor_order=["upper", "lower"],
                angles="rad",
                timestamps="synchronized_command_and_encoder",
                motor_coordinates="calibrated_output_shaft",
                data_kind="hardware",
            )
            np.savez(
                root / "one.npz",
                time_s=t,
                motor_command_rad=m,
                motor_position_rad=m,
                metadata=json.dumps(meta),
            )
            meta["record"] = "second"
            np.savez(
                root / "two.npz",
                time_s=t,
                motor_command_rad=m,
                motor_position_rad=m,
                metadata=json.dumps(meta),
            )
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(
                    [
                        "--data",
                        str(root / "one.npz"),
                        "--validation",
                        str(root / "two.npz"),
                        "--side",
                        "left",
                        "--output",
                        str(root / "out"),
                    ]
                )
            self.assertEqual(error.exception.code, 2)
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
