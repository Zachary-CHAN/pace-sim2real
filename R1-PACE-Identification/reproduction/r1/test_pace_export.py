"""Verify the three-tensor PACE interchange contract if PyTorch is installed."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .pace_export import export
from .parallel_ankle.kinematics import DEFAULT_GEOMETRY
from .r1_model import ASSETS, LEG_JOINTS
from .recording import CONVENTIONS, MOTORS


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PACE export requires torch")
class PaceExportTests(unittest.TestCase):
    def test_unverified_motor_fixture_requires_opt_in(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.npz"
            out = Path(folder) / "pace"
            cfg = json.loads((ASSETS / "actuators.json").read_text())
            names = [j for j in cfg if "_ankle_" not in j]
            meta = dict(
                robot="xcbot_v14",
                task="single",
                selected_joints=["left_ankle_pitch_joint"],
                data_kind="hardware",
                dt_s=0.0025,
                command_dt_s=0.0025,
                actuators=cfg,
                actuators_confirmed=True,
                **CONVENTIONS,
                ankle_coordinates="motor",
                motor_order=["upper", "lower"],
                motor_coordinates="calibrated_output_shaft",
                motor_calibration_confirmed=True,
            )
            q = np.zeros((4, len(names)))
            np.savez(
                path,
                metadata=json.dumps(meta),
                joint_names=names,
                time=np.arange(4) * 0.0025,
                dof_pos=q,
                des_dof_pos=q,
                **{k: q[:, :2] for k in MOTORS},
            )
            with self.assertRaisesRegex(ValueError, "Unverified"):
                export(path, out)
            self.assertFalse(out.exists())
            info = export(path, out, allow_unverified_geometry=True)
            self.assertFalse(info["geometry_verified_for_r1"])
            self.assertFalse(info["hardware_validated"])
            self.assertTrue(info["exploratory_only"])

    def test_selected_columns_clocks_and_source(self):
        import torch

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "in.npz"
            cfg = json.loads((ASSETS / "actuators.json").read_text())
            names = list(cfg)
            command = np.arange(29 * 8).reshape(8, 29) / 200
            applied = np.repeat(command[::2], 2, axis=0)
            for task, selection in [
                ("single", ["right_wrist_pitch_joint"]),
                ("legs", list(LEG_JOINTS)),
            ]:
                meta = dict(
                    robot="xcbot_v14",
                    task=task,
                    selected_joints=selection,
                    data_kind="synthetic",
                    dt_s=0.005,
                    command_dt_s=0.01,
                    actuators=cfg,
                    **CONVENTIONS,
                    ankle_coordinates="synthetic_ideal",
                    geometry_sha256=hashlib.sha256(DEFAULT_GEOMETRY.read_bytes()).hexdigest(),
                )
                np.savez(
                    path,
                    metadata=json.dumps(meta),
                    joint_names=names,
                    time=np.arange(8) * 0.005,
                    dof_pos=command,
                    des_dof_pos=applied + 0.01,
                    applied_dof_pos=applied,
                    **{k: applied[:, :2] for k in MOTORS},
                )
                out = Path(folder) / task
                export(path, out)
                target = out / "chirp_data.pt"
                # Only load the test's own generated archive.
                payload = torch.load(target, weights_only=True, map_location="cpu")
                self.assertEqual(set(payload), {"time", "des_dof_pos", "dof_pos"})
                ix = [names.index(n) for n in selection]
                for k, x in [
                    ("time", np.arange(8) * 0.005),
                    ("dof_pos", command[:, ix]),
                    ("des_dof_pos", applied[:, ix]),
                ]:
                    torch.testing.assert_close(payload[k], torch.tensor(x, dtype=torch.float32))
                info = json.loads((out / "chirp_data.json").read_text())
                self.assertEqual(info["joint_order"], selection)
                self.assertEqual(info["dt_s"], 0.005)
                self.assertEqual(info["command_dt_s"], 0.01)
                self.assertEqual(
                    info["input_sha256"], hashlib.sha256(path.read_bytes()).hexdigest()
                )
                self.assertEqual(
                    info["chirp_data_sha256"], hashlib.sha256(target.read_bytes()).hexdigest()
                )
                self.assertTrue(info["exploratory_only"])
                self.assertFalse(info["hardware_validated"])
                with self.assertRaises(FileExistsError):
                    export(path, out)
