"""核实严格配对试验的数据来源、数值收敛，以及保存数组与报告是否一致。"""

import argparse
import ast
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
from .protocol import STEP_DT, write, model_hashes, resolve_reference, verify_records
from ..excitation import MAX_HZ
from .signals import validate_signal


def reference_audit(reference):
    from .reference import BulletFixture
    from .controlled_reference import SeparateAxesFixture

    manifest = verify_records(reference)
    protocol = json.loads((reference / "protocol.json").read_text())
    if model_hashes() != protocol["model_sha256"]:
        raise ValueError("Reference model changed since generation")
    imports = []
    for file in (
        "reference.py",
        "controlled_reference.py",
        "protocol.py",
        "signals.py",
        "../excitation.py",
    ):
        for node in ast.walk(ast.parse((Path(__file__).parent / file).read_text())):
            if isinstance(node, ast.Import):
                imports.extend(x.name for x in node.names)
            if isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
    assert not any(
        any(
            bad in module
            for bad in ("mujoco", "controlled_ablation", "r1_model", "parallel_ankle_physics")
        )
        for module in imports
    )
    # 不只是“每份模型各用同样的轨迹”，两类台架之间的电机指令也逐点相同。
    for kind in [*protocol["train"], *protocol["holdout"]]:
        common = None
        for obj in protocol["reference_objects"]:
            for side in ("left", "right"):
                for seed in protocol["noise_seeds"]:
                    with np.load(reference / obj / side / f"{kind}_seed{seed}.npz") as z:
                        motors = z["motor_command_rad"]
                        validate_signal(z["time_s"], motors, protocol["sample_dt_s"])
                    if common is None:
                        common = motors
                    else:
                        assert np.array_equal(common, motors)
    first_seed = protocol["noise_seeds"][0]
    convergence = {}
    with tempfile.TemporaryDirectory(prefix="r1_controlled_ref_audit_") as name:
        folder = Path(name)
        for obj in protocol["reference_objects"]:
            for side in ("left", "right"):
                with np.load(reference / obj / side / f"train_chirp_seed{first_seed}.npz") as z:
                    t, motors = z["time_s"].copy(), z["motor_command_rad"].copy()
                with np.load(reference / obj / side / "train_chirp_clean.npz") as z:
                    coarse = z["clean_joint_rad"].copy()
                sim = (
                    BulletFixture(folder, side, dt=STEP_DT / 2)
                    if obj == "parallel_linkage"
                    else SeparateAxesFixture(folder, side, dt=STEP_DT / 2)
                )
                try:
                    fine, _, audit = sim.run(t, motors, protocol["delays_ms"][side])
                finally:
                    sim.close()
                error = (fine - coarse) * 1000
                convergence[obj + "/" + side] = {
                    "dt_halving_rmse_mrad": float(np.sqrt(np.mean(error**2))),
                    "dt_halving_max_abs_mrad": float(np.max(np.abs(error))),
                    "fine_physics_audit": audit,
                }
                assert np.max(np.abs(error)) < 0.2, convergence[obj + "/" + side]
    report = {
        "frozen_data_hashes_verified": len(manifest["files"]),
        "reference_generator_imports_no_candidate_model": True,
        "same_direct_motor_inputs_across_both_objects_and_sides": True,
        "verified_max_excitation_hz": MAX_HZ,
        "train_dt_halving": convergence,
        "passed": True,
    }
    write(reference / "controlled_reference_audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def result_audit(out):
    p = json.loads((out / "protocol.json").read_text())
    reference = resolve_reference(out, p)
    manifest = verify_records(reference)
    rp = json.loads((reference / "protocol.json").read_text())
    assert p["model_sha256"] == rp["model_sha256"]
    assert p["holdout"] == rp["holdout"] and p["seeds"] == rp["noise_seeds"]
    rows = json.loads((out / "all_cases.json").read_text())
    if len(rows) != len(p["objects"]) * 2 * len(p["modes"]) * len(p["seeds"]) * len(p["holdout"]):
        raise ValueError("Unexpected validation row count")
    fits_csv = []
    largest_difference = 0.0
    for obj in p["objects"]:
        for side in ("left", "right"):
            for seed in p["seeds"]:
                fits = [
                    json.loads((out / obj / side / m / f"seed{seed}/fit.json").read_text())
                    for m in p["modes"]
                ]
                train_hash = manifest["files"][f"{obj}/{side}/train_chirp_seed{seed}.npz"]
                for mode, fit in zip(p["modes"], fits):
                    assert (fit["object"], fit["side"], fit["mode"], fit["seed"]) == (
                        obj,
                        side,
                        mode,
                        seed,
                    )
                    assert fit["training_sha256"] == train_hash
                    assert fit["candidate_evaluations"] == p["cma_evaluations_each"]
                    assert (
                        fit["delay_grid_candidates"] == p["training_only_delay_grid_each"]
                        and not fit["holdout_used_for_selection"]
                    )
                    fits_csv.append(
                        {
                            "object": obj,
                            "side": side,
                            "mode": mode,
                            "seed": seed,
                            **dict(zip(p["parameters"], fit["parameters"])),
                        }
                    )
                for kind in p["holdout"]:
                    with np.load(reference / obj / side / f"{kind}_seed{seed}.npz") as z:
                        y = z["observed_encoder_rad"].copy()
                    with np.load(out / obj / side / "evaluation" / f"{kind}_seed{seed}.npz") as z:
                        assert np.array_equal(y, z["reference_rad"])
                        for mode in p["modes"]:
                            e = z[mode + "_rad"] - y
                            r = next(
                                r
                                for r in rows
                                if (r["object"], r["side"], r["seed"], r["trajectory"], r["mode"])
                                == (obj, side, seed, kind, mode)
                            )
                            assert (
                                r["reference_sha256"]
                                == manifest["files"][f"{obj}/{side}/{kind}_seed{seed}.npz"]
                            )
                            values = {
                                "rmse_mrad": np.sqrt(np.mean(e**2)) * 1000,
                                "pitch_rmse_mrad": np.sqrt(np.mean(e[:, 0] ** 2)) * 1000,
                                "roll_rmse_mrad": np.sqrt(np.mean(e[:, 1] ** 2)) * 1000,
                                "max_abs_error_mrad": np.max(np.abs(e)) * 1000,
                            }
                            for key, v in values.items():
                                largest_difference = max(largest_difference, abs(v - r[key]))
                                assert abs(v - r[key]) < 1e-9
    with (out / "parameters.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fits_csv[0]))
        w.writeheader()
        w.writerows(fits_csv)
    report = {
        "all_24_fit_budgets_equal": True,
        "same_training_bytes_for_each_pair": True,
        "same_validation_bytes_for_each_pair": True,
        "recomputed_metric_rows": len(rows),
        "maximum_metric_difference_mrad": float(largest_difference),
        "passed": True,
    }
    write(out / "controlled_result_audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if not (a.reference or a.output):
        p.error("choose --reference or --output")
    if a.reference:
        reference_audit(a.reference)
    if a.output:
        result_audit(a.output)
