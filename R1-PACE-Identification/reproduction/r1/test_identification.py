"""Two task contracts, command clocks, bilateral ankle logs and joint fitting."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import r1_sysid
from .r1_model import LEG_JOINTS, TIMING, R1Simulator, load_mechanics, prepare_model


class IdentificationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def simulator(self, clock="pace", reference="nominal"):
        dt, decimation = TIMING[clock]
        model, names = prepare_model(self.path / "robot.xml", dt=dt)
        sim = R1Simulator(model, names, threads=1, decimation=decimation, reference=reference)
        self.addCleanup(sim.close)
        return sim

    def assert_bandlimited(self, x, sim):
        # Test on the command clock, irrespective of the physical integrator.
        u = x[:: sim.decimation]
        np.testing.assert_array_equal(np.repeat(u, sim.decimation, axis=0), x)
        np.testing.assert_allclose(u[0], u[-1], atol=1e-14)
        spectrum = abs(np.fft.rfft(u - u[0], axis=0)) / len(u)
        freq = np.fft.rfftfreq(len(u), d=sim.dt * sim.decimation)
        self.assertLess(spectrum[freq > 3 + 1e-12].max(), 1e-12)

    def test_all_single_commands_hold_default_and_use_only_hard_limits(self):
        sim = self.simulator()
        q0 = np.array([-0.50, 0, 0, 0.77, -0.60, 0] * 2 + [0] * 17)
        np.testing.assert_array_equal(sim.hold, q0)
        for j, name in enumerate(sim.names):
            with self.subTest(joint=name):
                _, cmd = sim.commands(name)
                self.assert_bandlimited(cmd, sim)
                np.testing.assert_array_equal(cmd[0], q0)
                np.testing.assert_array_equal(np.flatnonzero(np.ptp(cmd, axis=0)), [j])
                offsets = cmd[:, j] - q0[j]
                if "elbow" in name or "wrist_roll" in name:
                    self.assertAlmostEqual(np.ptp(offsets), 0.18)
                    self.assertEqual(offsets.min() * offsets.max(), 0)
                else:
                    self.assertAlmostEqual(np.mean(offsets), 0)
                    expected = 0.08 if "shoulder_roll" in name else 0.18
                    self.assertAlmostEqual(np.max(np.abs(offsets)), expected)
        for f0, f1 in [(3.01, 1), (1, 3.01), (0.2, np.inf)]:
            with self.assertRaisesRegex(ValueError, "3 Hz"):
                sim.commands(sim.names[0], f0=f0, f1=f1)

    def test_joint_and_motor_commands_and_decoded_observations(self):
        for clock in TIMING:
            sim = self.simulator(clock, "perturbed")
            for selection in [
                LEG_JOINTS,
                "left_ankle_pitch_joint",
                "right_ankle_roll_joint",
                "left_knee_joint",
            ]:
                for duration, f0, f1 in [(8, 0.2, 3), (6, 3, 0.4)]:
                    with self.subTest(clock=clock, task=selection, f0=f0):
                        z = sim.collect(
                            selection,
                            duration=duration,
                            f0=f0,
                            f1=f1,
                            amplitude=0.18 if duration == 8 else 0.12,
                        )
                        self.assert_bandlimited(z["des_dof_pos"], sim)
                        self.assert_bandlimited(z["applied_dof_pos"], sim)
                        np.testing.assert_allclose(z["applied_dof_pos"].mean(0), sim.hold, atol=1e-12)
                        np.testing.assert_array_equal(
                            np.ptp(z["des_dof_pos"], axis=0) > 0,
                            np.ptp(z["applied_dof_pos"], axis=0) > 0,
                        )
                        np.testing.assert_allclose(z["dof_pos"][0], sim.hold, atol=1e-10)
                        if selection == LEG_JOINTS:
                            cmd = z["des_dof_pos"] - sim.hold
                            self.assertEqual(np.linalg.matrix_rank(cmd[:, :12]), 12)
                            np.testing.assert_array_equal(cmd[:, 12:], 0)
                            self.assertGreater(
                                np.sum(np.all(abs(cmd[:, :12]) > 1e-4, axis=1)), len(cmd) // 4
                            )
                        for side, (ankle, indices) in sim.ankles.items():
                            m = z[f"{side}_motor_command_rad"]
                            self.assert_bandlimited(m, sim)
                            moving = selection == LEG_JOINTS or selection.startswith(f"{side}_ankle_")
                            self.assertEqual(bool(np.all(np.ptp(m, axis=0) > 0.05)), moving)
                            np.testing.assert_allclose(
                                ankle.forward(m), z[f"{side}_decoded_target_rad"], atol=1e-10
                            )
                            np.testing.assert_allclose(
                                ankle.forward(z[f"{side}_motor_position_rad"]),
                                z["dof_pos"][:, indices]
                                + sim.reference_parameters(selection)[indices, 3],
                                atol=1e-10,
                            )

    def test_task_selection_and_name_display(self):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            r1_sysid.main(["run", "--list-joints"])
        self.assertEqual(log.getvalue().splitlines(), self.simulator().names)
        for args in [
            ["--scope", "all"],
            ["--task", "single"],
            ["--joint", "typo"],
            ["--task", "legs", "--joint", "left_knee_joint"],
        ]:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                r1_sysid.main(["run", "--output", str(self.path / "bad"), *args])
        self.assertFalse((self.path / "bad").exists())

    def test_shared_fit_and_single_fit(self):
        for args, chosen in [
            (["--task", "legs"], list(LEG_JOINTS)),
            (["--joint", "right_ankle_roll_joint"], ["right_ankle_roll_joint"]),
        ]:
            out = self.path / str(len(chosen))
            log = io.StringIO()
            with contextlib.redirect_stdout(log), patch.object(r1_sysid, "export"):
                r1_sysid.main(
                    [
                        "run",
                        *args,
                        "--output",
                        str(out),
                        "--timing",
                        "supermimic",
                        "--duration",
                        "2",
                        "--generations",
                        "1",
                        "--population",
                        "4",
                        "--refine-steps",
                        "1",
                    ]
                )
            self.assertIn(chosen[0], log.getvalue())
            meta = json.loads((out / "manifest.json").read_text())
            self.assertEqual(meta["completed_joints"], chosen)
            self.assertEqual(meta["search_dimension"], 4 * len(chosen) + 1)
            self.assertEqual(len(list(out.rglob("collection.npz"))), 1)
            self.assertEqual(len(list(out.rglob("comparison.npz"))), 1)
            self.assertEqual(meta["ankle_decoupling"]["sides"], ["left", "right"])
            self.assertFalse(meta["excitation"]["soft_limits"])
            self.assertLessEqual(meta["metrics"]["rmse_rad"], meta["metrics"]["baseline_rmse_rad"])
            fitted = json.loads((out / "summary.json").read_text())
            self.assertEqual({row["delay_ms"] for row in fitted}, {meta["shared_delay_ms"]})
            self.assertEqual(len(load_mechanics(out)), 29)
            with np.load(out / meta["data_dir"] / "comparison.npz") as z:
                delta = z["validation_reference"] - z["validation_after"]
                indices = [meta["joint_names"].index(name) for name in chosen]
                self.assertAlmostEqual(
                    np.sqrt(np.mean(delta[:, indices] ** 2)), meta["metrics"]["validation_rmse_rad"]
                )
