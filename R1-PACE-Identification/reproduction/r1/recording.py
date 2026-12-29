"""Validate offline V14 logs and reconstruct joint-space ankle command and feedback."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .parallel_ankle.kinematics import DEFAULT_GEOMETRY, ParallelAnkle
from .r1_model import ASSETS, LEG_JOINTS, provenance

CONVENTIONS = dict(
    angle_unit="rad", time_unit="s", sample_order="feedback_then_command", control_mode="joint_pd"
)
FIXTURE = dict(
    fixed_base=True, contacts=False, delay_mode="command", bias_convention="pace_closed_loop"
)
MOTORS = [
    f"{side}_motor_{signal}_rad" for side in ("left", "right") for signal in ("command", "position")
]
SHAFTS = ["upper", "lower"]


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _metadata(value):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate metadata keys")
        return result

    meta = json.loads(value, object_pairs_hook=unique)
    if not isinstance(meta, dict):
        raise ValueError("Expected metadata object")
    json.dumps(meta, allow_nan=False)
    return meta


def _validate_metadata(meta, names):
    kind = meta.get("data_kind")
    if meta.get("robot") != "xcbot_v14" or kind not in ("hardware", "synthetic"):
        raise ValueError("Expected robot=xcbot_v14 and hardware or synthetic data_kind")
    task, selected = meta.get("task"), meta.get("selected_joints")
    if not (
        (
            task == "single"
            and isinstance(selected, list)
            and len(selected) == 1
            and selected[0] in names
        )
        or (task == "legs" and selected == list(LEG_JOINTS))
    ):
        raise ValueError("Wrong task or selected_joints order")
    cfg = meta.get("actuators")
    if not isinstance(cfg, dict) or set(cfg) != set(names):
        raise ValueError("Explicit actuator parameters required for all 29 joints")
    for name, row in cfg.items():
        if (
            not isinstance(row, dict)
            or set(row) != {"kp", "kd", "effort", "armature"}
            or not all(_number(v) and v >= 0 for v in row.values())
            or min(row["kp"], row["effort"]) <= 0
        ):
            raise ValueError(f"Invalid actuator parameters for {name}")
    dt, command_dt = meta.get("dt_s"), meta.get("command_dt_s")
    if not all(_number(v) and v > 0 for v in (dt, command_dt)):
        raise ValueError("Expected positive dt_s and command_dt_s in seconds")
    ratio = command_dt / dt
    if not math.isfinite(ratio) or ratio < 1 or abs(ratio - round(ratio)) > 1e-8:
        raise ValueError("command_dt_s must be an integer multiple of dt_s")
    for key, value in CONVENTIONS.items():
        if meta.get(key) != value:
            raise ValueError(f"Expected {key}={value}")
    for key, value in FIXTURE.items():
        if key in meta and (type(meta[key]) is not type(value) or meta[key] != value):
            raise ValueError(f"Incompatible experiment: expected {key}={value}")
    if kind == "synthetic":
        if meta.get("hardware_identification"):
            raise ValueError("Synthetic data cannot claim hardware identification")
        if meta.get("ankle_coordinates") != "synthetic_ideal":
            raise ValueError("Invalid synthetic ankle_coordinates")
    else:
        if any(meta.get(k) is not None for k in ("truth", "synthetic_truth", "reference_engine")):
            raise ValueError(
                "Hardware metadata cannot contain synthetic truth or a reference engine"
            )
        if meta.get("actuators_confirmed") is not True:
            raise ValueError("Confirm actual joint PD parameters in actuators_confirmed")
        if meta.get("ankle_coordinates") == "motor":
            if (
                meta.get("motor_order") != SHAFTS
                or meta.get("motor_coordinates") != "calibrated_output_shaft"
                or meta.get("motor_calibration_confirmed") is not True
            ):
                raise ValueError("Expected calibrated_output_shaft angles in [upper, lower] order")
        elif meta.get("ankle_coordinates") != "driver_joint" or any(
            k.startswith("motor_") for k in meta
        ):
            raise ValueError(
                "Explicit ankle_coordinates required. Do not mix driver_joint and motor logs"
            )
    return round(ratio)


def _columns(joints, motor):
    fields = ["time_s"]
    fields.extend(f"{signal}_{j}_rad" for signal in ("command", "position") for j in joints)
    if motor:
        fields.extend(f"{key[:-4]}_{shaft}_rad" for key in MOTORS for shaft in SHAFTS)
    return fields


def _joints(names, motor):
    return [j for j in names if "_ankle_" not in j] if motor else names


def _csv(content, meta, names):
    if meta.get("data_kind") != "hardware":
        raise ValueError("CSV expects hardware metadata")
    motor = meta.get("ankle_coordinates") == "motor"
    joints = _joints(names, motor)
    header = _columns(joints, motor)
    rows = csv.reader(io.StringIO(content.decode("utf-8-sig")), strict=True)
    if next(rows, None) != header:
        raise ValueError("Unexpected CSV columns or order. Use the recording template")
    values = np.array(list(rows), dtype=float)
    if values.ndim != 2 or values.shape[1] != len(header):
        raise ValueError("Missing CSV samples or channels")
    split = 1 + len(joints)
    data = dict(
        time=values[:, 0],
        joint_names=np.array(joints),
        des_dof_pos=values[:, 1:split],
        dof_pos=values[:, split : split + len(joints)],
    )
    if motor:
        data.update(zip(MOTORS, np.split(values[:, -8:], 4, axis=1)))
    return data


def _npz(content):
    archive = np.load(io.BytesIO(content), allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("Expected a compressed or uncompressed NPZ archive")
    with archive:
        if len(set(archive.files)) != len(archive.files):
            raise ValueError("Duplicate NPZ arrays")
        data = {k: archive[k] for k in archive.files}
    raw = data.pop("metadata", None)
    if raw is None or raw.shape != () or raw.dtype.kind not in "SU":
        raise ValueError("Expected scalar JSON metadata")
    return data, _metadata(raw.item())


def _measurements(data, key, shape):
    a = data.get(key)
    if a is None or a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"Expected finite numeric {key} with shape {shape}")
    return a.astype(float, copy=False)


def _clock(data, dt):
    t = data.get("time")
    if t is None or t.ndim != 1 or t.size < 3:
        raise ValueError("Expected at least three synchronized samples")
    t = _measurements(data, "time", t.shape)
    # Allow rounding in epoch timestamps without accepting dropped or reordered samples.
    tol = min(0.001 * dt, max(1e-7 * dt, 2 * np.spacing(np.max(abs(t)))))
    grid = np.arange(t.size) * dt
    if (
        not np.isfinite(grid).all()
        or np.any(abs(np.diff(t) - dt) > tol)
        or np.any(abs((t - t[0]) - grid) > tol)
    ):
        raise ValueError("Nonuniform timestamps or inconsistent dt_s. Align logs before fitting")
    return grid


def _decode(data, meta, names, geometry, allow_unverified):
    geometry = Path(geometry)
    digest = hashlib.sha256(geometry.read_bytes()).hexdigest()
    if meta.get("geometry_sha256", digest) != digest:
        raise ValueError("Ankle geometry hash mismatch")
    config = _metadata(geometry.read_bytes())
    if config.get("units") != "m, rad, N m":
        raise ValueError("Geometry units must be m, rad, N m")
    verified = config.get("verified_for_r1") is True
    if not verified and not allow_unverified:
        raise ValueError(
            "Unverified ankle geometry. Use --allow-unverified-geometry for exploration only"
        )
    meta.update(
        geometry_sha256=digest,
        geometry_verified_for_r1=verified,
        exploratory_only=not verified or meta.get("exploratory_only") is True,
    )
    # Fill every output column from measured values or FK. Never synthesize missing feedback.
    for signal, key in (("command", "des_dof_pos"), ("position", "dof_pos")):
        channels = dict(zip(_joints(names, True), data[key].T, strict=True))
        for side in ("left", "right"):
            ankle = ParallelAnkle(side, geometry)
            m = data[f"{side}_motor_{signal}_rad"]
            q = ankle.forward(m)
            # Check the absolute shaft angles again after decoding both channels.
            if not np.allclose(ankle.inverse(q), m, atol=1e-9, rtol=0):
                raise ValueError(f"Unexpected shaft angle branch in {side} motor {signal}")
            channels[f"{side}_ankle_pitch_joint"], channels[f"{side}_ankle_roll_joint"] = q.T
        data[key] = np.column_stack([channels[name] for name in names])


def _raw(content, sidecar, names, geometry, allow_unverified, *, archive=None):
    if sidecar is None:
        data, meta = _npz(content) if archive is None else archive
    else:
        meta = _metadata(sidecar)
        data = _csv(content, meta, names)
    repeat = _validate_metadata(meta, names)
    motor = meta.get("ankle_coordinates") == "motor"
    hardware = meta["data_kind"] == "hardware"
    joints = _joints(names, motor)
    if "joint_names" not in data or data["joint_names"].tolist() != joints:
        raise ValueError("Wrong joint_names or column order")
    data["time"] = _clock(data, meta["dt_s"])
    n = len(data["time"])
    fields = {"des_dof_pos": len(joints), "dof_pos": len(joints)}
    if not hardware:
        fields["applied_dof_pos"] = len(joints)
    if motor or not hardware:
        fields.update({k: 2 for k in MOTORS})
    if hardware and set(data) != {"time", "joint_names", *fields}:
        raise ValueError("Missing or unexpected hardware arrays. Do not mix coordinate systems")
    if not hardware:
        for side in ("left", "right"):
            key = f"{side}_decoded_target_rad"
            if key in data:
                fields[key] = 2
    for key, width in fields.items():
        x = _measurements(data, key, (n, width))
        if repeat > 1 and (
            key.endswith("_command_rad") or key in ("des_dof_pos", "applied_dof_pos")
        ):
            if not np.allclose(x, x[(np.arange(n) // repeat) * repeat], atol=1e-10, rtol=0):
                raise ValueError(f"{key} changed between command updates")
        data[key] = x
    if hardware:
        if motor:
            _decode(data, meta, names, geometry, allow_unverified)
        data["applied_dof_pos"] = data["des_dof_pos"].copy()
        # Preserve the exact source, including clock origin, CSV precision and metadata.
        data["raw_log_bytes"] = np.frombuffer(content, dtype=np.uint8)
        meta["source_sha256"] = hashlib.sha256(content).hexdigest()
        if sidecar is not None:
            data["raw_json_bytes"] = np.frombuffer(sidecar, dtype=np.uint8)
            meta["source_json_sha256"] = hashlib.sha256(sidecar).hexdigest()
    data.update(metadata=meta, joint_names=names)
    return data


def load_record(path, *, geometry=DEFAULT_GEOMETRY, allow_unverified_geometry=False):
    """Load a hardware CSV + JSON, raw NPZ, converted hardware NPZ or synthetic NPZ."""
    path = Path(path)
    provenance()
    names = list(json.loads((ASSETS / "actuators.json").read_text()))
    options = (names, geometry, allow_unverified_geometry)
    content = path.read_bytes()
    if path.suffix.lower() == ".csv":
        return _raw(content, path.with_suffix(".json").read_bytes(), *options)
    if path.suffix.lower() != ".npz":
        raise ValueError("Expected .csv or .npz")
    packed, meta = _npz(content)
    if "raw_log_bytes" not in packed:
        return _raw(content, None, *options, archive=(packed, meta))
    # Recompute from the embedded source. A converted file cannot bypass the geometry gate.
    log = packed["raw_log_bytes"].tobytes()
    sidecar = packed["raw_json_bytes"].tobytes() if "raw_json_bytes" in packed else None
    data = _raw(log, sidecar, *options)
    if meta != data["metadata"] or set(packed) != set(data) - {"metadata"}:
        raise ValueError("Converted metadata or source hash mismatch")
    for key in packed:
        if not np.array_equal(packed[key], data[key]):
            raise ValueError(f"Converted {key} differs from the original log")
    return data


def check_distinct(columns, u1, u2, q1, q2):
    """Reject repeated trials, including a shortened copy and unselected-axis edits."""
    for a, b, reason in (
        (u1, u2, "Use a distinct held-out command trajectory"),
        (q1, q2, "Duplicate training and validation feedback"),
    ):
        size = min(len(a), len(b))
        if np.allclose(a[:size, columns], b[:size, columns], rtol=0, atol=1e-9):
            raise ValueError(reason)


def template(args):
    names = list(json.loads((ASSETS / "actuators.json").read_text()))
    motor = args.ankle_coordinates == "motor"
    if args.task == "legs" and args.joint:
        raise ValueError("--task legs does not accept --joint")
    meta = dict(
        robot="xcbot_v14",
        data_kind="hardware",
        task=args.task,
        selected_joints=list(LEG_JOINTS) if args.task == "legs" else [args.joint],
        dt_s=args.dt_s,
        command_dt_s=args.command_dt_s if args.command_dt_s is not None else args.dt_s,
        actuators=json.loads((ASSETS / "actuators.json").read_text()),
        actuators_confirmed=True,
        ankle_coordinates=args.ankle_coordinates,
        **CONVENTIONS,
        **FIXTURE,
    )
    if motor:
        meta.update(
            motor_order=SHAFTS,
            motor_coordinates="calibrated_output_shaft",
            motor_calibration_confirmed=True,
        )
    _validate_metadata(meta, names)
    meta["actuators_confirmed"] = False
    if motor:
        meta["motor_calibration_confirmed"] = False
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "log.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (args.output / "log.csv").open("x", newline="") as stream:
        csv.writer(stream).writerow(_columns(_joints(names, motor), motor))
    print(f"Created empty hardware template in {args.output}. Check metadata before use.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    create = subs.add_parser("template", help="Create an empty hardware log.csv and log.json")
    create.add_argument("--task", choices=["single", "legs"], required=True)
    create.add_argument("--joint", help="Required for single")
    create.add_argument("--ankle-coordinates", choices=["motor", "driver_joint"], required=True)
    create.add_argument("--dt-s", type=float, default=0.0025)
    create.add_argument("--command-dt-s", type=float, help="Defaults to --dt-s")
    create.add_argument("--output", type=Path, required=True, help="New template directory")
    convert = subs.add_parser("convert", help="Validate an offline log and write a new NPZ")
    convert.add_argument("--input", type=Path, required=True)
    convert.add_argument("--output", type=Path, required=True)
    convert.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    convert.add_argument(
        "--allow-unverified-geometry", action="store_true", help="Exploration only"
    )
    args = parser.parse_args(argv)
    try:
        if args.action == "template":
            template(args)
            return
        if args.output.suffix.lower() != ".npz":
            raise ValueError("--output must end in .npz")
        data = load_record(
            args.input,
            geometry=args.geometry,
            allow_unverified_geometry=args.allow_unverified_geometry,
        )
        meta = data.pop("metadata")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, metadata=json.dumps(meta), **data)
        status = " (exploratory only)" if meta.get("exploratory_only") else ""
        print(f"{args.output}: {len(data['time'])} {meta['data_kind']} samples{status}")
    except (OSError, ValueError, KeyError, csv.Error, BadZipFile, EOFError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
