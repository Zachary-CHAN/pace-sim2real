"""Shared PACE semantics and offline intake. Hardware-shaped logs here are test fixtures only."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from . import r1_sysid
from .experiments import save_record, sha
from .pace import ParameterSpace, pace_scores, refine
from .parallel_ankle.kinematics import DEFAULT_GEOMETRY
from .r1_model import ASSETS, LEG_JOINTS, R1Simulator, default_pose, prepare_model
from .recording import CONVENTIONS, load_record


class ParameterTests(unittest.TestCase):
    def test_pace_blocks_and_shared_truncated_delay(self):
        for split in (True, False):
            space = ParameterSpace(LEG_JOINTS, np.zeros(12), np.tile([-1, 1], (12, 1)), split)
            self.assertEqual(len(space.order), 61 if split else 49)
            self.assertEqual(space.order[48], "delay")
            x = np.linspace(-1, 1, len(space.bounds))
            x[48] = -0.41  # 2.95 frames becomes 2 frames, even in split mode
            p = space.vector(x)[0]
            rows = space.unpack(x)[0]
            np.testing.assert_array_equal(rows[:, 4], 2)
            np.testing.assert_array_equal(rows[:, :4].T.ravel(), p[:48])
            if split:
                np.testing.assert_array_equal(rows[:, 5], p[49:])
        err = np.array([[[1, 2], [0, -2]], [[1, 1], [1, 1]]])
        np.testing.assert_array_equal(pace_scores(err), [4.5, 2.0])

    def test_discrete_refinement_keeps_delay_at_integer_boundaries(self):
        space = ParameterSpace(["j"], np.zeros(1), np.array([[-1, 1]]))
        for k in range(11):
            x = np.zeros(5)
            x[4] = min(1, (k + 0.1) / 5 - 1)
            y, _ = refine(x, lambda p: space.unpack(p)[:, :, 4:] - k, space, 1)
            self.assertEqual(space.unpack(y)[0, 0, 4], k)

    def test_bias_affects_initial_state_and_pd_feedback(self):
        with tempfile.TemporaryDirectory() as folder:
            model, names = prepare_model(Path(folder) / "model.xml")
            sim = R1Simulator(model, names, threads=1)
            self.addCleanup(sim.close)
            j = names.index("left_knee_joint")
            start = sim.hold.copy()
            start[j] += 0.01
            target = np.tile(sim.hold, (9, 1))
            target[1:, j] += 0.04
            params = sim.nominal[None, [j]].copy()
            params[0, 0, 3:] = [0.035, 2]
            pred = sim.simulate([names[j]], params, target, full=True, initial=start)[0]
            bias = np.zeros(len(names))
            bias[j] = params[0, 0, 3]
            state = mujoco.MjData(model)
            state.qpos[sim.qids] = start + bias
            for i, q in enumerate(pred):
                np.testing.assert_allclose(q, state.qpos[sim.qids] - bias, rtol=0, atol=1e-12)
                state.ctrl[sim.aids] = target[max(0, i - 2)] + bias
                mujoco.mj_step(model, state)


class OfflineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.train, self.valid = self.folder / "train.npz", self.folder / "valid.npz"
        self.inputs = ["--train", str(self.train), "--validation", str(self.valid)]
        cfg = json.loads((ASSETS / "actuators.json").read_text())
        names = list(cfg)
        self.joint = "left_knee_joint"
        self.col = names.index(self.joint)
        self.meta = dict(
            robot="xcbot_v14",
            task="single",
            selected_joints=[self.joint],
            data_kind="hardware",
            actuators=cfg,
            actuators_confirmed=True,
            dt_s=0.0025,
            command_dt_s=0.0025,
            ankle_coordinates="driver_joint",
            **CONVENTIONS,
        )
        self.t = np.arange(800) * self.meta["dt_s"]
        self.pose = np.tile(default_pose(names), (len(self.t), 1))
        self.names = names
        self.record(self.train, 1)
        self.record(self.valid, 2)

    def record(self, path, freq, *, change=0, other=False):
        # Deterministic numerical fixtures test only the hardware parser and data flow.
        u = self.pose.copy()
        u[:, self.col] += 0.1 * np.sin(2 * np.pi * freq * self.t)
        if other:
            u[:, 0] += 0.01 * np.cos(2 * np.pi * self.t)
        q = self.pose + (u - self.pose) * 0.93
        q[10:, self.col] += change
        save_record(
            path,
            dict(metadata=self.meta, time=self.t, joint_names=self.names, des_dof_pos=u, dof_pos=q),
        )

    def invoke(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            r1_sysid.main(list(args))
        return out.getvalue()

    def test_plan_is_not_recording_and_custom_geometry_is_traceable(self):
        geo = self.folder / "geometry.json"
        geo.write_bytes(DEFAULT_GEOMETRY.read_bytes() + b"\n")
        plan = self.folder / "plan"
        self.invoke("plan", "--task", "legs", "--geometry", str(geo), "--output", str(plan))
        with np.load(plan / "train.npz") as raw:
            self.assertNotIn("dof_pos", raw)
            self.assertEqual(json.loads(raw["metadata"].item())["geometry_sha256"], sha(geo))
        with self.assertRaises(ValueError):
            load_record(plan / "train.npz")

    def test_preflight_checks_task_and_band_before_simulation(self):
        report = json.loads(self.invoke("check", *self.inputs))
        self.assertEqual(report["selected_joints"], [self.joint])
        self.assertFalse(report["hardware_validated"])
        for freq, other, expected in [(1, False, "distinct"), (4, False, "3 Hz"), (2, True, "axes")]:
            self.record(self.valid, freq, other=other)
            with self.assertRaisesRegex(ValueError, expected):
                self.invoke("check", *self.inputs)

    def test_hardware_fixture_and_selection_checks(self):
        for field, value in (
            ("fixed_base", False),
            ("contacts", True),
            ("delay_mode", "effort"),
            ("bias_convention", "q+b"),
        ):
            self.meta[field] = value
            self.record(self.valid, 2)
            with self.assertRaisesRegex(ValueError, field):
                self.invoke("check", *self.inputs)
            del self.meta[field]
        self.pose[:, 0] += 1e-8
        self.record(self.valid, 1)
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.invoke("check", *self.inputs)
        self.pose[:, self.col] += 50
        self.record(self.valid, 2)
        with self.assertRaisesRegex(ValueError, "URDF"):
            self.invoke("check", *self.inputs)

    def test_validation_feedback_does_not_affect_estimate(self):
        with patch.object(r1_sysid, "fit") as call:
            self.invoke("fit", *self.inputs, "--output", str(self.folder / "default"))
            self.assertEqual(call.call_args.args[0].backend, "isaac")
        estimates = []
        for k in [0, 1]:
            dest = self.folder / f"fit{k}"
            self.record(self.valid, 2, change=k * 0.035)
            with patch.object(r1_sysid, "export"):
                self.invoke(
                    "fit",
                    *self.inputs,
                    "--output",
                    str(dest),
                    "--backend",
                    "mujoco",
                    "--population",
                    "5",
                    "--batch-size",
                    "2",
                    "--generations",
                    "2",
                )
            m = json.loads((dest / "manifest.json").read_text())
            self.assertEqual(m["selected_vector"], m["cma_mean_vector"])
            self.assertEqual(m["refine_steps"], 0)
            self.assertFalse(m["hardware_validated"])
            self.assertNotIn("synthetic_truth", json.loads((dest / "summary.json").read_text())[0])
            self.assertAlmostEqual(m["metrics"]["pace_score"], m["metrics"]["rmse_rad"] ** 2)
            estimates.append(m)
        a, b = estimates
        self.assertEqual(a["selected_vector"], b["selected_vector"])
        self.assertNotEqual(a["metrics"]["validation_rmse_rad"], b["metrics"]["validation_rmse_rad"])
