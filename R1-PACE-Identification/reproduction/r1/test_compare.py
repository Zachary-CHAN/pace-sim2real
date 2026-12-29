"""Analytical synthetic fixtures test reporting only. No simulation or robot I/O."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .compare import OBJECTIVE, PARAMETERS, compare


class PairedRunTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a, self.b = self.root / "isaac", self.root / "mujoco"
        self.out = self.root / "audit"
        self.make_pair()

    def make_pair(self, legs=False):
        names = list(json.loads((Path(__file__).parent / "assets/actuators.json").read_text()))
        selected = names[:12] if legs else names[4:5]
        task = "legs" if legs else "single"
        t = np.arange(40) * 0.0025
        q = np.sin(t[:, None]) * np.ones((1, len(names)))
        for folder, error in ((self.a, 0.002), (self.b, 0.003)):
            data = folder if legs else folder / selected[0]
            data.mkdir(parents=True, exist_ok=True)
            metadata = dict(data_kind="synthetic", task=task, selected_joints=selected)
            np.savez(
                data / "collection.npz",
                metadata=json.dumps(dict(metadata, reference_engine="mujoco")),
                joint_names=names,
                time=t,
                des_dof_pos=q,
                applied_dof_pos=q,
                dof_pos=q,
            )
            np.savez(
                data / "validation.npz",
                metadata=json.dumps(dict(metadata, reference_engine="mujoco")),
                joint_names=names,
                time=t,
                des_dof_pos=-q,
                applied_dof_pos=-q,
                dof_pos=-q,
            )
            np.savez(
                data / "comparison.npz",
                before=q + 0.05,
                after=q + error,
                validation_time=t,
                validation_command=-q,
                validation_applied_dof_pos=-q,
                validation_reference=-q,
                validation_before=-q + 0.08,
                validation_after=-q + 2 * error,
            )
            metrics = dict(
                rmse_rad=error,
                baseline_rmse_rad=0.05,
                validation_rmse_rad=2 * error,
                baseline_validation_rmse_rad=0.08,
            )
            manifest = dict(
                **metadata,
                robot="xcbot_v14",
                backend=folder.name,
                status="completed",
                joint_names=names,
                actuators=json.loads((Path(__file__).parent / "assets/actuators.json").read_text()),
                source={"model": "xcbot_v14"},
                geometry_sha256="a" * 64,
                train_sha256="1" * 64,
                validation_sha256="2" * 64,
                dt_s=0.0025,
                command_dt_s=0.0025,
                parameters=PARAMETERS,
                parameter_order=[f"{k}/{name}" for k in PARAMETERS[:4] for name in selected]
                + ["delay"],
                vector_bounds=[
                    limit
                    for limit in [[1e-6, 0.4], [0.0, 10.0], [0.0, 0.5], [-0.1, 0.1]]
                    for _ in selected
                ]
                + [[0.0, 10.0]],
                midpoint_parameters=[[0.2000005, 5.0, 0.25, 0.0, 5.0] for _ in selected],
                bounds=[[1e-6, 0.4], [0.0, 10.0], [0.0, 0.5], [-0.1, 0.1], [0.0, 10.0]],
                bias_convention="physical minus bias",
                delay_mode="command",
                friction_model="coulomb",
                objective=OBJECTIVE,
                baseline="bounds_midpoint",
                estimator="mean",
                population=4,
                generations=3,
                refine_steps=0,
                seed=7,
                epsilon=0,
                exploratory_only=True,
                data_dir=str(data.relative_to(folder)),
                shared_delay_ms=5.0,
                metrics=dict(
                    **metrics,
                    pace_score=len(selected) * error**2,
                    validation_pace_score=len(selected) * (2 * error) ** 2,
                ),
            )
            summary = [
                dict(
                    joint=j,
                    parameters=dict(zip(PARAMETERS, [0.05, 1.0, 0.05, error, 2.0])),
                    delay_ms=5.0,
                    synthetic_truth=dict(zip(PARAMETERS, [0.05, 1.0, 0.05, 0.0, 4.0])),
                    **metrics,
                )
                for j in selected
            ]
            (folder / "summary.json").write_text(json.dumps(summary))
            (folder / "manifest.json").write_text(json.dumps(manifest))

    def test_joint_and_global_metrics(self):
        for legs in (False, True):
            if legs:
                self.make_pair(legs=True)
            dest = self.out / str(legs)
            compare(self.a, self.b, dest)
            report = json.loads((dest / "comparison.json").read_text())
            self.assertEqual(len(report["per_joint"]), 12 if legs else 1)
            self.assertAlmostEqual(
                report["global"]["mujoco"]["validation_pace_score"],
                (0.006**2) * (12 if legs else 1),
            )
            self.assertAlmostEqual(report["per_joint"][0]["isaac_minus_mujoco"]["bias"], -0.001)
            self.assertEqual(report["synthetic_parameter_recovery"]["injected_delay_ms"], 10.0)
            self.assertEqual(
                report["synthetic_parameter_recovery"]["absolute_delay_error_ms"]["isaac"], 5.0
            )
            self.assertTrue(report["protocol"]["exploratory_only"])
            self.assertEqual(report["protocol"]["reference_engine"], "mujoco")
            self.assertFalse(report["hardware_provenance_verified"])
            self.assertTrue((dest / "validation.png").is_file())
            self.assertTrue((dest / "per_joint.csv").is_file())

    def test_protocol_changes_rejected(self):
        path = self.b / "manifest.json"
        m = json.loads(path.read_text())
        for key, value in dict(
            train_sha256="3" * 64,
            validation_sha256="4" * 64,
            objective="sum",
            baseline="zero",
            command_dt_s=0.01,
            population=8,
            refine_steps=4,
            estimator="best",
            seed=2,
            geometry_sha256="c" * 64,
            bias_convention="offset",
            friction_model="split",
            actuators={},
            vector_bounds=[],
            midpoint_parameters=[],
            data_kind="hardware",
            simulator={"backend": "Isaac Lab OVPhysX"},
            exploratory_only=False,
            selected_joints=m["joint_names"][:1],
        ).items():
            with self.subTest(key=key):
                path.write_text(json.dumps(m | {key: value}))
                with self.assertRaises(ValueError):
                    compare(self.a, self.b, self.out)
                self.assertFalse(self.out.exists())

    def test_synthetic_mislabel_rejected_even_if_manifests_agree(self):
        for folder in (self.a, self.b):
            path = folder / "manifest.json"
            path.write_text(json.dumps(json.loads(path.read_text()) | {"data_kind": "hardware"}))
        with self.assertRaisesRegex(ValueError, "data_kind"):
            compare(self.a, self.b, self.out)

    def test_reject_changed_pose_and_metric_even_with_identical_hash_labels(self):
        path = next(self.b.glob("*/comparison.npz"))
        with np.load(path) as z:
            data = dict(z)
        for key in ("validation_applied_dof_pos", "validation_reference", "validation_after"):
            with self.subTest(key=key):
                np.savez(path, **(data | {key: data[key] + 0.0001}))
                with self.assertRaisesRegex(
                    ValueError, key if key != "validation_after" else "validation_rmse_rad"
                ):
                    compare(self.a, self.b, self.out)

    def test_reject_relabelled_validation(self):
        path = next(self.b.glob("*/validation.npz"))
        with np.load(path) as z:
            data = dict(z)
        for key, value in (("reference_engine", "isaac"), ("data_kind", "hardware")):
            with self.subTest(key=key):
                meta = json.loads(data["metadata"].item())
                np.savez(path, **(data | {"metadata": json.dumps(meta | {key: value})}))
                with self.assertRaisesRegex(ValueError, key):
                    compare(self.a, self.b, self.out)
