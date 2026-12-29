"""Replay contracts with in-memory fixture values. No hardware or Isaac Lab I/O."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .r1_model import R1Simulator, prepare_model
from .r1_view import Replay


class ReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        model, names = prepare_model(root / "r1_mujoco.xml")
        sim = R1Simulator(model, names, threads=1)
        self.addCleanup(sim.close)
        joint = "left_ankle_roll_joint"
        j = names.index(joint)
        self.folder = root / joint
        self.folder.mkdir()
        self.args = SimpleNamespace(run=root, joint=joint, split="train", variant="before")
        self.path = root / "manifest.json"
        # Deliberately use a nonzero midpoint bias and an initial encoder reading
        # different from the initial target. No synthetic truth field is present.
        params = np.array([[[0.2, 5, 0.25, 0.01, 5]], [[0.06, 0.12, 0.04, -0.02, 2]]])
        self.meta = dict(
            schema_version=2,
            backend="mujoco",
            data_kind="hardware",
            exploratory_only=True,
            task="single",
            selected_joints=[joint],
            joint_names=names,
            data_dir=joint,
            dt_s=sim.dt,
            midpoint_parameters=params[0].tolist(),
            metrics={},
        )
        (self.folder / "best_parameters.json").write_text(
            json.dumps(dict(parameter_vector=params[1, 0].tolist()))
        )
        predictions = {}
        for split, prefix, offset in (("train", "", 0.013), ("validation", "validation_", -0.01)):
            initial = sim.hold.copy()
            initial[j] += offset
            time = np.arange(48) * sim.dt
            targets = np.tile(sim.hold, (len(time), 1))
            targets[:, j] += 0.025 * np.sin(2 * np.pi * time)
            reference = np.tile(initial, (len(time), 1))
            np.savez(
                self.folder / ("validation.npz" if prefix else "collection.npz"),
                joint_names=names,
                time=time,
                applied_dof_pos=targets,
                des_dof_pos=targets,
                dof_pos=reference,
                metadata=json.dumps(dict(data_kind="hardware", split=split)),
            )
            rollouts = sim.simulate([joint], params, targets, full=True, initial=initial)
            for i, key in enumerate(("before", "after")):
                predictions[prefix + key] = rollouts[i]
                metric = ("baseline_" if i == 0 else "") + prefix + "rmse_rad"
                self.meta["metrics"][metric] = float(
                    np.sqrt(np.mean((rollouts[i, :, j] - reference[:, j]) ** 2))
                )
        np.savez(self.folder / "comparison.npz", **predictions)
        self.path.write_text(json.dumps(self.meta))

    def test_native_replay_with_unmeasured_parameters(self):
        for split in ("train", "validation"):
            self.args.split = split
            view = Replay(self.args)
            for variant in ("before", "reference", "after"):
                with self.subTest(split=split, variant=variant):
                    view.reset(variant)
                    report = view.audit()
                    self.assertFalse(report["synthetic"])
                    self.assertTrue(report["exploratory_only"])
                    self.assertEqual(report["joint"], self.args.joint)
                    self.assertEqual(report["dynamics_recomputed"], variant != "reference")
                    if variant != "reference":
                        self.assertLess(report["live_vs_rollout_max_abs_error"], 1e-10)

    def test_isaac_is_encoder_playback_only(self):
        self.path.write_text(json.dumps(self.meta | {"backend": "isaac"}))
        (self.folder / "best_parameters.json").unlink()
        with patch("mujoco.mj_step", side_effect=AssertionError("Physics step during playback")):
            view = Replay(self.args)
            for variant in ("reference", "before", "after"):
                view.reset(variant)
                report = view.audit()
                self.assertFalse(report["dynamics_recomputed"])
                self.assertEqual(report["playback_vs_record_max_abs_error"], 0)
                self.assertNotIn("live_vs_rollout_max_abs_error", report)
            view.reset("before")
            view.manifest["metrics"]["baseline_rmse_rad"] += 0.01
            with self.assertRaisesRegex(ValueError, "baseline_rmse_rad"):
                view.audit()

    def test_invalid_focus_rejected(self):
        self.args.joint = "left_knee_joint"
        with self.assertRaisesRegex(ValueError, "was not fitted"):
            Replay(self.args)
