"""Offline import checks. Generated fixtures exercise the schema only, never hardware."""

import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .parallel_ankle.kinematics import DEFAULT_GEOMETRY, ParallelAnkle
from .r1_model import ASSETS, LEG_JOINTS, default_pose
from .recording import load_record, main


class RecordingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.actuators = json.loads((ASSETS / "actuators.json").read_text())
        self.names = list(self.actuators)
        self.time = 1.7e9 + np.arange(16) * 0.0025
        self.command = np.tile(default_pose(self.names), (16, 1))
        self.command[:, :12] += np.arange(16)[:, None] * 0.001
        self.position = self.command - 0.002
        self.meta = dict(
            robot="xcbot_v14",
            task="legs",
            selected_joints=list(LEG_JOINTS),
            dt_s=0.0025,
            command_dt_s=0.0025,
            actuators=self.actuators,
            data_kind="hardware",
            ankle_coordinates="driver_joint",
            control_mode="joint_pd",
            angle_unit="rad",
            time_unit="s",
            sample_order="feedback_then_command",
            actuators_confirmed=True,
        )
        self.raw = dict(
            time=self.time, joint_names=self.names, dof_pos=self.position, des_dof_pos=self.command
        )
        self.motors = {}
        for side, i in [("left", 4), ("right", 10)]:
            ankle = ParallelAnkle(side)
            for signal, q in [("position", self.position), ("command", self.command)]:
                self.motors[f"{side}_motor_{signal}_rad"] = ankle.inverse(q[:, i : i + 2])

    def write(self, data, meta):
        path = self.path / "raw.npz"
        np.savez(path, metadata=json.dumps(meta), **data)
        return path

    def test_driver_and_invalid_metadata(self):
        log = load_record(self.write(self.raw, self.meta))
        self.assertEqual(log["joint_names"], self.names)
        np.testing.assert_array_equal(log["time"], np.arange(16) * 0.0025)
        np.testing.assert_array_equal(log["applied_dof_pos"], self.command)
        np.testing.assert_array_equal(log["dof_pos"], self.position)
        for override in [
            dict(selected_joints=list(reversed(LEG_JOINTS))),
            dict(robot="R1"),
            dict(task="all"),
            dict(data_kind="unknown"),
            dict(dt_s=0.005),
            dict(command_dt_s=0.003),
            dict(command_dt_s=0.005),
            dict(control_mode="motor_pd"),
            dict(angle_unit="degrees"),
            dict(ankle_coordinates=None),
            dict(time_unit="ms"),
            dict(sample_order="command_then_feedback"),
            dict(actuators_confirmed=False),
            dict(actuators={}),
            dict(truth=[0]),
            dict(motor_order=["upper", "lower"]),
        ]:
            with self.subTest(keys=list(override)), self.assertRaises(ValueError):
                load_record(self.write(self.raw, self.meta | override))
        for override in [
            dict(time=np.arange(16) * 0.002501),
            dict(time=self.time[::-1]),
            dict(dof_pos=self.position[:, :28]),
            dict(dof_pos=self.position * np.nan),
            dict(joint_names=self.names[::-1]),
            self.motors,
        ]:
            with self.subTest(keys=list(override)), self.assertRaises(ValueError):
                load_record(self.write(self.raw | override, self.meta))

    def test_motor_csv_template_conversion_and_tampering(self):
        folder = self.path / "template"
        with contextlib.redirect_stdout(io.StringIO()):
            main(
                [
                    "template",
                    "--task",
                    "legs",
                    "--ankle-coordinates",
                    "motor",
                    "--output",
                    str(folder),
                ]
            )
        path = folder / "log.csv"
        metadata = path.with_suffix(".json")
        meta = json.loads(metadata.read_text())
        indices = [i for i, j in enumerate(self.names) if "_ankle_" not in j]
        columns = [self.time, self.command[:, indices], self.position[:, indices]]
        for side in ("left", "right"):
            for kind in ("command", "position"):
                columns.append(self.motors[f"{side}_motor_{kind}_rad"])
        with path.open("a", newline="") as f:
            csv.writer(f).writerows(np.column_stack(columns))
        with self.assertRaisesRegex(ValueError, "actuators_confirmed"):
            load_record(path)
        meta.update(actuators_confirmed=True, motor_calibration_confirmed=True)
        metadata.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "Unverified"):
            load_record(path)
        out = self.path / "converted.npz"
        with contextlib.redirect_stdout(io.StringIO()):
            main(
                [
                    "convert",
                    "--input",
                    str(path),
                    "--output",
                    str(out),
                    "--allow-unverified-geometry",
                ]
            )
        with self.assertRaisesRegex(ValueError, "Unverified"):
            load_record(out)
        log = load_record(out, allow_unverified_geometry=True)
        self.assertTrue(log["metadata"]["exploratory_only"])
        self.assertEqual(log["raw_log_bytes"].tobytes(), path.read_bytes())
        self.assertEqual(log["raw_json_bytes"].tobytes(), metadata.read_bytes())
        self.assertEqual(
            log["metadata"]["source_sha256"], hashlib.sha256(path.read_bytes()).hexdigest()
        )
        np.testing.assert_allclose(log["applied_dof_pos"], self.command, atol=1e-10)
        np.testing.assert_allclose(log["dof_pos"], self.position, atol=1e-10)
        with np.load(out) as z:
            changed = dict(z)
        changed["dof_pos"][3, 5] += 0.1
        np.savez(out, **changed)
        with self.assertRaisesRegex(ValueError, "differs"):
            load_record(out, allow_unverified_geometry=True)
        path.write_text(path.read_text().replace("command_left_hip_pitch_joint_rad", "bad", 1))
        with self.assertRaisesRegex(ValueError, "CSV columns"):
            load_record(path, allow_unverified_geometry=True)

    def test_motor_npz_requires_calibration_geometry_and_correct_turns(self):
        names = [j for j in self.names if "_ankle_" not in j]
        ix = [self.names.index(name) for name in names]
        data = self.motors | dict(
            joint_names=names,
            time=self.time,
            des_dof_pos=self.command[:, ix],
            dof_pos=self.position[:, ix],
        )
        meta = self.meta | dict(
            ankle_coordinates="motor",
            motor_order=["upper", "lower"],
            motor_coordinates="calibrated_output_shaft",
            motor_calibration_confirmed=True,
        )
        for override in [
            dict(motor_order=["lower", "upper"]),
            dict(motor_coordinates="raw"),
            dict(motor_calibration_confirmed=False),
            dict(geometry_sha256="wrong"),
        ]:
            with self.subTest(keys=list(override)), self.assertRaises(ValueError):
                load_record(self.write(data, meta | override), allow_unverified_geometry=True)
        geometry = self.path / "fixture.json"
        geometry.write_text(
            json.dumps(json.loads(DEFAULT_GEOMETRY.read_text()) | {"verified_for_r1": True})
        )
        log = load_record(self.write(data, meta), geometry=geometry)
        self.assertFalse(log["metadata"]["exploratory_only"])
        np.testing.assert_allclose(log["dof_pos"], self.position, atol=1e-10)
        data["left_motor_position_rad"][2, 1] += 2 * np.pi
        with self.assertRaisesRegex(ValueError, "branch"):
            load_record(self.write(data, meta), geometry=geometry)

    def test_synthetic_retains_distinct_applied_signal(self):
        meta = self.meta | dict(
            data_kind="synthetic",
            ankle_coordinates="synthetic_ideal",
            task="single",
            selected_joints=["left_ankle_pitch_joint"],
        )
        data = self.raw | self.motors | dict(applied_dof_pos=self.command - 0.001)
        log = load_record(self.write(data, meta))
        np.testing.assert_array_equal(log["applied_dof_pos"], self.command - 0.001)
        np.testing.assert_array_equal(log["dof_pos"], self.position)
        del data["left_motor_position_rad"]
        with self.assertRaisesRegex(ValueError, "left_motor_position_rad"):
            load_record(self.write(data, meta))
