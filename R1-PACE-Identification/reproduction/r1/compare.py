"""Recompute paired Isaac and MuJoCo encoder prediction errors from two offline runs."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .recording import check_distinct

# Neither the fitted parameters nor the numerically predicted baseline are shared.
COMMON = (
    "task",
    "data_kind",
    "train_sha256",
    "validation_sha256",
    "selected_joints",
    "joint_names",
    "source",
    "geometry_sha256",
    "actuators",
    "dt_s",
    "command_dt_s",
    "parameters",
    "parameter_order",
    "bounds",
    "bias_convention",
    "delay_mode",
    "friction_model",
    "objective",
    "baseline",
    "estimator",
    "population",
    "generations",
    "refine_steps",
    "epsilon",
    "seed",
    "exploratory_only",
)
OPTIONAL = (
    "schema_version",
    "sigma",
    "batch_size",
    "vector_bounds",
    "midpoint_parameters",
    "reference",
    "reference_engine",
    "control_mode",
    "timing",
    "fixed_base",
    "contacts",
    "delay_unit",
    "delay_discretization",
    "shared_delay",
    "search_dimension",
    "ankle_decoupling",
    "excitation",
    "hardware_identification",
    "ankle_coordinates",
)
RESPONSES = {"before", "after", "validation_before", "validation_after"}
PARAMETERS = ["armature", "damping", "frictionloss", "bias", "delay"]
OBJECTIVE = "mean_time_sum_squared_encoder_error_rad2"


def _manifest(path, backend):
    m = json.loads((path / "manifest.json").read_text())
    required = (*COMMON, "metrics", "shared_delay_ms", "data_dir")
    missing = [key for key in required if key not in m]
    if missing:
        raise ValueError(f"{backend} missing protocol fields: {', '.join(missing)}")
    expected = dict(
        robot="xcbot_v14",
        backend=backend,
        status="completed",
        friction_model="coulomb",
        delay_mode="command",
        objective=OBJECTIVE,
        baseline="bounds_midpoint",
        parameters=PARAMETERS,
    )
    for key, value in expected.items():
        if m.get(key) != value:
            raise ValueError(f"{backend} requires {key}={value!r}")
    sim = m.get("simulator", {})
    engine = sim.get("engine", sim.get("backend"))
    if engine and backend not in engine.lower():
        raise ValueError("Simulator details conflict with backend")
    if m["data_kind"] not in ("synthetic", "hardware") or not isinstance(
        m["exploratory_only"], bool
    ):
        raise ValueError("Invalid data_kind or exploratory_only")
    if not m["source"] or not m["parameter_order"] or not m["bias_convention"]:
        raise ValueError("Missing model or parameter conventions")
    if m["estimator"] not in ("mean", "best"):
        raise ValueError("Unsupported estimator")
    for key in ("train_sha256", "validation_sha256", "geometry_sha256"):
        if (
            key == "geometry_sha256"
            and m[key] is None
            and m.get("ankle_coordinates") == "driver_joint"
        ):
            continue
        if not re.fullmatch("[0-9a-f]{64}", str(m[key])):
            raise ValueError(f"Invalid {key}")
    if m["train_sha256"] == m["validation_sha256"]:
        raise ValueError("Validation must be independent of training")
    selected, names = m["selected_joints"], m["joint_names"]
    if (
        len(names) != len(set(names))
        or not set(selected) <= set(names)
        or len(set(selected)) != len(selected)
    ):
        raise ValueError(f"{backend} invalid joint_names or selected_joints")
    if len(names) != 29 or set(m["actuators"]) != set(names):
        raise ValueError("Expected actuator parameters for all 29 XCBOT joints")
    if len(selected) != {"single": 1, "legs": 12}.get(m["task"]):
        raise ValueError(f"{backend} inconsistent task and joint count")
    order = [f"{key}/{name}" for key in PARAMETERS[:4] for name in selected] + ["delay"]
    if m["parameter_order"] != order or m.get("search_dimension", len(order)) != len(order):
        raise ValueError("Expected shared-delay PACE parameter_order")
    if m.get("completed_joints", selected) != selected or not m.get("shared_delay", True):
        raise ValueError(f"{backend} incomplete joint selection or missing shared delay")
    if (
        m["dt_s"] <= 0
        or m["command_dt_s"] < m["dt_s"]
        or not np.isclose(m["command_dt_s"] / m["dt_s"], round(m["command_dt_s"] / m["dt_s"]))
    ):
        raise ValueError("Invalid simulation and command clocks")
    if m["population"] < 2 or m["generations"] < 1 or m["refine_steps"] < 0 or m["epsilon"] < 0:
        raise ValueError("Invalid optimization budget")
    completed = m.get("cma_generations", m.get("current_generation", m["generations"]))
    if not 1 <= completed <= m["generations"] or (
        completed < m["generations"] and not m["epsilon"]
    ):
        raise ValueError("Invalid completed CMA budget")
    if len(m.get("refinement_rmse_rad", [])) > m["refine_steps"]:
        raise ValueError("Exceeded refinement budget")
    return m


def _check_kind(obj, kind):
    if obj.get("data_kind", kind) != kind:
        raise ValueError("Inconsistent data_kind in record and manifest")
    if kind == "synthetic" and (
        obj.get("hardware_identification") or obj.get("hardware_validated")
    ):
        raise ValueError("Synthetic data mislabeled as hardware identification")
    if kind == "hardware" and (
        any(obj.get(k) is not None for k in ("truth", "synthetic_truth", "reference_engine"))
        or obj.get("ankle_coordinates") == "synthetic_ideal"
        or obj.get("ankle_decoupling", {}).get("source") == "synthetic_ideal"
    ):
        raise ValueError("Synthetic data present in a hardware record")


def _record(path, m, split):
    """Read the exact normalized records used for the replay, including any CSV sidecar."""
    with np.load(path, allow_pickle=False) as z:
        if z["joint_names"].tolist() != m["joint_names"]:
            raise ValueError(f"{path.name} joint_names differ from manifest")
        meta = json.loads(z["metadata"].item())
        data = {k: z[k] for k in z.files if k not in ("joint_names", "metadata")}
    _check_kind(meta, m["data_kind"])
    if meta.get("data_kind") != m["data_kind"] or meta.get("split", split) != split:
        raise ValueError(f"Invalid data_kind or split in {path.name}")
    if meta.get("exploratory_only") and not m["exploratory_only"]:
        raise ValueError("Exploratory-only record mislabeled")
    for field in (
        "robot",
        "task",
        "selected_joints",
        "dt_s",
        "command_dt_s",
        "actuators",
        "geometry_sha256",
        "reference_engine",
        "reference",
        "control_mode",
    ):
        if field == "geometry_sha256" and meta.get("ankle_coordinates") == "driver_joint":
            continue  # No local FK was applied to joint angles supplied by the driver.
        if field in meta:
            m.setdefault(field, meta[field])
            if meta[field] != m[field]:
                raise ValueError(f"Record metadata {field} disagrees with manifest")
    if m["data_kind"] == "hardware":
        for key, field in (
            ("raw_log_bytes", "source_sha256"),
            ("raw_json_bytes", "source_json_sha256"),
        ):
            if key == "raw_json_bytes" and key not in data and field not in meta:
                continue
            if key not in data or hashlib.sha256(data[key]).hexdigest() != meta.get(field):
                raise ValueError(f"{path.name} invalid {field}")
    return data


def _load(path, m):
    folder = (path / m["data_dir"]).resolve()
    if not folder.is_relative_to(path.resolve()):
        raise ValueError("data_dir must be inside the run directory")
    _check_kind(m, m["data_kind"])
    inputs = _record(folder / "collection.npz", m, "train")
    with np.load(folder / "comparison.npz", allow_pickle=False) as z:
        responses = {k: z[k] for k in RESPONSES}
        inputs.update(
            {k: z[k] for k in z.files if k.startswith("validation_") and k not in RESPONSES}
        )
    valid = folder / "validation.npz"
    if valid.exists() or m["data_kind"] == "hardware" or m.get("schema_version") == 2:
        for key, arr in _record(valid, m, "validation").items():
            saved = "validation_" + {"dof_pos": "reference", "des_dof_pos": "command"}.get(key, key)
            if not np.array_equal(arr, inputs.setdefault(saved, arr)):
                raise ValueError(f"{saved} differs from validation.npz")
    for prefix, fields in [
        ("", ("des_dof_pos", "applied_dof_pos", "dof_pos")),
        ("validation_", ("command", "applied_dof_pos", "reference")),
    ]:
        t = inputs[prefix + "time"]
        if t.ndim != 1 or len(t) < 2 or not np.allclose(np.diff(t), m["dt_s"], rtol=1e-3, atol=0):
            raise ValueError(f"{prefix}time does not match dt_s")
        shape = (len(t), len(m["joint_names"]))
        for key in fields:
            if inputs[prefix + key].shape != shape:
                raise ValueError(f"Invalid {prefix}{key} dimensions")
        for key in ("before", "after"):
            if responses[prefix + key].shape != shape:
                raise ValueError(f"Invalid {prefix}{key} dimensions")
    for key, array in (inputs | responses).items():
        if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
            raise ValueError(f"Invalid values in {key}")
    columns = [m["joint_names"].index(name) for name in m["selected_joints"]]
    check_distinct(
        columns,
        inputs["applied_dof_pos"],
        inputs["validation_applied_dof_pos"],
        inputs["dof_pos"],
        inputs["validation_reference"],
    )
    rows = json.loads((path / "summary.json").read_text())
    if [row["joint"] for row in rows] != m["selected_joints"]:
        raise ValueError("summary.json joint selection differs from manifest")
    bounds = np.asarray(m["bounds"], float)
    if (
        bounds.shape != (len(PARAMETERS), 2)
        or not np.isfinite(bounds).all()
        or np.any(bounds[:, 0] >= bounds[:, 1])
    ):
        raise ValueError("Malformed parameter bounds")
    # PACE intersects each individual bias range with the physical initial pose.
    axis_bounds = np.tile(bounds, (len(rows), 1, 1))
    if "vector_bounds" in m:
        packed = np.asarray(m["vector_bounds"], float)
        if (
            packed.shape != (4 * len(rows) + 1, 2)
            or not np.isfinite(packed).all()
            or np.any(packed[:, 0] >= packed[:, 1])
        ):
            raise ValueError("Invalid vector_bounds")
        axis_bounds[:, :4] = packed[:-1].reshape(4, len(rows), 2).transpose(1, 0, 2)
        axis_bounds[:, 4] = packed[-1]
        if np.any(axis_bounds[..., 0] < bounds[:, 0]) or np.any(axis_bounds[..., 1] > bounds[:, 1]):
            raise ValueError("vector_bounds outside parameter bounds")
    if "midpoint_parameters" in m:
        midpoint = axis_bounds.mean(axis=-1)
        midpoint[:, 4] = np.floor(midpoint[:, 4])
        if midpoint.shape != np.shape(m["midpoint_parameters"]) or not np.allclose(
            midpoint, m["midpoint_parameters"], rtol=0, atol=1e-10
        ):
            raise ValueError("Baseline differs from bounds midpoint")
    for row, limits in zip(rows, axis_bounds):
        _check_kind(row, m["data_kind"])
        if row.get("source_data_sha256", m["train_sha256"]) != m["train_sha256"]:
            raise ValueError("Joint source file hash differs from manifest")
        v = np.asarray([row["parameters"][key] for key in PARAMETERS], float)
        if (
            not np.isfinite(v).all()
            or np.any(v < limits[:, 0] - 1e-10)
            or np.any(v > limits[:, 1] + 1e-10)
            or not np.array_equal(v, row.get("parameter_vector", v))
        ):
            raise ValueError("Invalid or inconsistent fitted parameter vector")
        if (
            not v[-1].is_integer()
            or not np.isclose(row["delay_ms"], m["shared_delay_ms"])
            or not np.isclose(v[-1] * m["dt_s"] * 1000, row["delay_ms"])
        ):
            raise ValueError("Inconsistent shared delay")
    if "selected_vector" in m:
        packed = [r["parameters"][k] for k in PARAMETERS[:4] for r in rows]
        packed.append(rows[0]["parameters"]["delay"])
        v = np.asarray(m["selected_vector"], float)
        if v.shape != (len(packed),) or not np.array_equal([*v[:-1], np.floor(v[-1])], packed):
            raise ValueError("Selected vector differs from joint summaries")
    return inputs, responses, rows


def _metrics(inputs, responses, ids, reported, global_score=False):
    """Average squared error over all time/axis pairs for RMSE, only over time for PACE."""
    out = {}
    for prefix, ref in (("", "dof_pos"), ("validation_", "validation_reference")):
        for stage, label in (("before", "baseline_"), ("after", "")):
            error = np.asarray(responses[prefix + stage][:, ids], float) - inputs[ref][:, ids]
            key = label + prefix + "rmse_rad"
            out[key] = float(np.sqrt(np.mean(error**2)))
            if global_score and stage == "after":
                out[prefix + "pace_score"] = float(np.mean(np.sum(error**2, axis=1)))
    for k, value in out.items():
        if k not in reported or not np.isclose(value, reported[k], rtol=2e-5, atol=1e-11):
            raise ValueError(f"Saved {k} disagrees with replay arrays")
    return out


def _plot(out, m, records, responses):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    joints = m["selected_joints"]
    cols = min(3, len(joints))
    rows = len(joints) // cols
    t = records["validation_time"]
    fig, axes = plt.subplots(
        rows, cols, figsize=(14 if cols > 1 else 9, 2.55 * rows + 1.6), squeeze=False, sharex=True
    )
    for ax, name in zip(axes.flat, joints):
        j = m["joint_names"].index(name)
        ax.plot(
            t,
            records["validation_reference"][:, j],
            color="#202431",
            lw=2.5,
            label="Encoder reference",
        )
        for engine, color, ls in [("isaac", "#BD5019", "--"), ("mujoco", "#00787F", ":")]:
            ax.plot(
                t,
                responses[engine]["validation_after"][:, j],
                color=color,
                ls=ls,
                lw=1.7,
                label={"isaac": "Isaac Lab", "mujoco": "MuJoCo"}[engine],
            )
        ax.set_title(
            name.removesuffix("_joint").replace("_", " ").capitalize(), loc="left", fontsize=10
        )
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    label = "Synthetic" if m["data_kind"] == "synthetic" else "Hardware-labeled, unverified"
    if m.get("reference_engine"):
        source = {"mujoco": "MuJoCo", "isaac": "Isaac Lab"}.get(
            m["reference_engine"], m["reference_engine"]
        )
        label += f" ({source} reference)"
    if m["exploratory_only"]:
        label += " · Exploratory only"
    fig.suptitle(f"Held-out encoder predictions  |  {label}", x=0.055, ha="left", fontsize=14)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), ncol=3, loc="lower center", frameon=False)
    fig.supxlabel("Time (s)", y=0.52 / fig.get_figheight(), fontsize=10)
    fig.supylabel("Joint angle (rad)", fontsize=10)
    fig.tight_layout(rect=(0.01, 0.78 / fig.get_figheight(), 1, 0.98))
    fig.savefig(out / "validation.png", dpi=160)
    plt.close(fig)


def compare(isaac, mujoco, output):
    paths = {"isaac": Path(isaac), "mujoco": Path(mujoco)}
    configs = {k: _manifest(path, k) for k, path in paths.items()}
    a, b = configs.values()
    records, responses, summaries = {}, {}, {}
    for k, path in paths.items():
        records[k], responses[k], summaries[k] = _load(path, configs[k])
    for key in COMMON + OPTIONAL:
        if a.get(key) != b.get(key):
            raise ValueError(f"Unpaired runs: {key} differs")
    inputs = records["isaac"]
    if inputs.keys() != records["mujoco"].keys():
        raise ValueError("Different training or validation record fields")
    for key, value in inputs.items():
        if not np.array_equal(value, records["mujoco"][key]):
            raise ValueError(f"Different records: {key}")
    ids = [a["joint_names"].index(j) for j in a["selected_joints"]]
    report = {
        "protocol": {key: a[key] for key in COMMON + OPTIONAL if key in a},
        "hardware_provenance_verified": False,
        "parameter_comparison": (
            "Isaac minus MuJoCo. Model-specific friction and integration conventions "
            "limit physical interpretation of fitted parameter differences."
        ),
        "global": {},
        "per_joint": [],
    }
    for k, m in configs.items():
        completed = m.get("cma_generations", m.get("current_generation", m["generations"]))
        report["global"][k] = {
            **_metrics(inputs, responses[k], ids, m["metrics"], global_score=True),
            "shared_delay_ms": m["shared_delay_ms"],
            "generations_completed": completed,
            "cma_candidates": completed * m["population"],
            "refinement_steps_accepted": len(m.get("refinement_rmse_rad", [])),
            "simulator": m.get("simulator"),
        }
    if a["data_kind"] == "synthetic":
        truth = [row.get("synthetic_truth") for row in summaries["isaac"]]
        if truth != [row.get("synthetic_truth") for row in summaries["mujoco"]]:
            raise ValueError("Inconsistent synthetic reference parameters")
        if all(truth):
            delay_ms = float(truth[0]["delay"] * a["dt_s"] * 1000)
            report["synthetic_parameter_recovery"] = {
                "injected_delay_ms": delay_ms,
                "absolute_delay_error_ms": {
                    k: abs(config["shared_delay_ms"] - delay_ms) for k, config in configs.items()
                },
                "mean_absolute_error": {
                    k: {
                        field: float(
                            np.mean(
                                [
                                    abs(row["parameters"][field] - ref[field])
                                    for row, ref in zip(rows, truth, strict=True)
                                ]
                            )
                        )
                        for field in PARAMETERS[:4]
                    }
                    for k, rows in summaries.items()
                },
            }
    report["isaac_minus_mujoco"] = {
        key: report["global"]["isaac"][key] - report["global"]["mujoco"][key]
        for key in ("validation_pace_score", "validation_rmse_rad", "shared_delay_ms")
    }
    for n, j in enumerate(ids):
        row = {"joint": a["joint_names"][j]}
        for k in paths:
            saved = summaries[k][n]
            row[k] = _metrics(inputs, responses[k], [j], saved) | {
                "parameters": saved["parameters"]
            }
        row["isaac_minus_mujoco"] = {
            key: row["isaac"]["parameters"][key] - row["mujoco"]["parameters"][key]
            for key in PARAMETERS
        }
        row["isaac_minus_mujoco"]["validation_rmse_rad"] = (
            row["isaac"]["validation_rmse_rad"] - row["mujoco"]["validation_rmse_rad"]
        )
        report["per_joint"].append(row)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    (out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (out / "per_joint.csv").open("w", newline="") as f:
        table = [
            {
                "joint": r["joint"],
                "data_kind": a["data_kind"],
                "exploratory_only": a["exploratory_only"],
                **{
                    f"{engine}_{field}": value
                    for engine in paths
                    for field, value in r[engine].items()
                    if field != "parameters"
                },
                **{f"isaac_minus_mujoco_{key}": v for key, v in r["isaac_minus_mujoco"].items()},
            }
            for r in report["per_joint"]
        ]
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    _plot(out, a, inputs, responses)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("isaac", "mujoco", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    try:
        report = compare(args.isaac, args.mujoco, args.output)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "hardware_provenance_verified": False,
                "data_kind": report["protocol"]["data_kind"],
                "reference_engine": report["protocol"].get("reference_engine"),
                "exploratory_only": report["protocol"]["exploratory_only"],
                **{
                    k: {f: v for f, v in r.items() if f != "simulator"}
                    for k, r in report["global"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
