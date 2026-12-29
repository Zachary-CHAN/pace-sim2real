"""Offline command plans, synthetic fixtures and shared input checks. No hardware I/O."""

import csv
import hashlib
import json
from contextlib import closing
from pathlib import Path

import numpy as np

from .excitation import MAX_HZ
from .r1_model import (
    ASSETS,
    LEG_JOINTS,
    TIMING,
    R1Simulator,
    prepare_model,
    provenance,
    validate_recordings,
    default_pose,
)
from .recording import CONVENTIONS, FIXTURE, MOTORS, load_record, check_distinct


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix(".pending.json")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_record(path, record):
    arrays = dict(record)
    arrays["metadata"] = json.dumps(record["metadata"], allow_nan=False)
    np.savez_compressed(path, **arrays)


def generate(args, folder, *, plan_only=False):
    """Create disjoint fitting/holdout commands. Plans never contain fake measured positions."""
    chosen = list(LEG_JOINTS) if args.task == "legs" else [args.joint]
    folder.mkdir(parents=True, exist_ok=False)
    dt, decimation = TIMING[args.timing]
    model, names = prepare_model(folder / "r1_mujoco.xml", dt=dt)
    kind = "plan" if plan_only else "synthetic"
    print(f"[{kind}] {', '.join(chosen)}", flush=True)
    with closing(
        R1Simulator(model, names, 1, decimation, args.reference, geometry=args.geometry)
    ) as sim:
        common = dict(
            robot="xcbot_v14",
            task=args.task,
            selected_joints=chosen,
            dt_s=dt,
            command_dt_s=dt * decimation,
            timing=args.timing,
            data_kind=kind,
            hardware_identification=False,
            ankle_coordinates="synthetic_ideal",
            geometry_sha256=sha(args.geometry),
            source=provenance(),
            geometry_verified_for_r1=sim.ankles["left"][0].config["verified_for_r1"],
            actuators=json.loads((ASSETS / "actuators.json").read_text()),
            **CONVENTIONS,
            **FIXTURE,
        )
        if plan_only and common["geometry_verified_for_r1"] is not True:
            print("[plan] 踝几何未核验，轨迹仅用于离线审查。", flush=True)
        if not plan_only:
            common.update(
                reference=args.reference,
                truth=sim.reference_parameters(chosen).tolist(),
                reference_engine="mujoco",
            )
        protocols = dict(
            train=dict(duration=args.duration, f0=0.2, f1=MAX_HZ, amplitude=0.18),
            validation=dict(duration=args.validation_duration, f0=MAX_HZ, f1=0.4, amplitude=0.12),
        )
        for label, options in protocols.items():
            signals = sim.plan(chosen, **options) if plan_only else sim.collect(chosen, **options)
            meta = dict(common, split=label, excitation=options)
            save_record(folder / f"{label}.npz", dict(metadata=meta, joint_names=names, **signals))
            if plan_only:
                # A reviewable joint-space reference, one row per command tick.
                # Raw motor angles in the NPZ are for auditing the mapping only.
                with (folder / f"{label}.csv").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["time_s", *(f"command_{name}_rad" for name in names)])
                    rows = np.column_stack((signals["time"], signals["applied_dof_pos"]))
                    writer.writerows(rows[::decimation])
        write(
            folder / "protocol.json",
            dict(
                **common,
                excitation=protocols,
                initial_pose_rad=sim.hold.tolist(),
                max_hz=MAX_HZ,
                soft_limits=False,
                offline_only=True,
                files={k: sha(folder / f"{k}.npz") for k in protocols},
            ),
        )
    print(f"[{kind}] {folder.resolve()}", flush=True)


def check_excitation(record):
    """Check issued commands at their clock. Never filter measured responses."""
    meta = record["metadata"]
    dt = meta["command_dt_s"]
    stride = round(dt / meta["dt_s"])
    if dt * MAX_HZ >= 0.5 or len(record["time"]) < 2 * stride:
        raise ValueError("Inadequate command sample clock or too few samples")
    command = record["applied_dof_pos"][::stride]
    chosen = [record["joint_names"].index(n) for n in meta["selected_joints"]]
    span = np.ptp(command, axis=0)
    if np.any(span[chosen] < 1e-7):
        raise ValueError("Missing excitation for a selected axis")
    motor = meta.get("ankle_coordinates") == "motor"
    # With motor logs, FK can induce small off-axis motion and harmonics.
    # Test the actual issued motor angles, not the derived FK representation.
    driven = np.ones(command.shape[1], dtype=bool)
    if motor:
        for side in ("left", "right"):
            if not any(n.startswith(side + "_ankle_") for n in meta["selected_joints"]):
                if np.ptp(record[side + "_motor_command_rad"], axis=0).max() > 1e-6:
                    raise ValueError(f"Unexpected command changes at the {side} ankle")
        driven = np.array(["_ankle_" not in n for n in record["joint_names"]])
    inactive = driven.copy()
    inactive[chosen] = False
    if np.any(span[inactive] > 1e-6):
        raise ValueError("Commanded axes differ from the declared identification task")
    issued = [command[:, driven], record["des_dof_pos"][::stride, driven]]
    issued.extend(record[k][::stride] for k in MOTORS if "command" in k and k in record)
    u = np.column_stack(issued)
    freq = np.fft.rfftfreq(len(u), d=dt)
    spectrum = abs(np.fft.rfft(u - u[0], axis=0)) / len(u)
    high = float(spectrum[freq > MAX_HZ + 1e-10].max(initial=0))
    # Recorded setpoints can be quantized. This tolerance is on Fourier
    # amplitudes (rad), not on encoder readings or the simulated response.
    if high > (1e-6 if meta["data_kind"] == "hardware" else 1e-10):
        raise ValueError(
            f"Commands above 3 Hz ({high:.4g} rad). Check the command clock and crop to the planned interval"
        )
    return {
        "max_above_3hz_rad": high,
        "command_samples": len(u),
        "initial_command_default_gap_rad": float(
            abs(command[0] - default_pose(record["joint_names"])).max()
        ),
        "initial_command_encoder_gap_rad": float(abs(command[0] - record["dof_pos"][0]).max()),
    }


def load_pair(args):
    """Verify experiment compatibility before starting either simulator."""
    records, hashes, checks = [], [], []
    for label, path in (("train", args.train), ("validation", args.validation)):
        digest = sha(path)
        record = load_record(
            path, geometry=args.geometry, allow_unverified_geometry=args.allow_unverified_geometry
        )
        if digest != sha(path):
            raise ValueError(f"{path} changed during import")
        meta = record["metadata"]
        if meta.get("split", label) != label:
            raise ValueError(f"Unexpected record split for {label}")
        if meta["data_kind"] == "synthetic":
            if meta.get("source") != provenance() or meta.get("geometry_sha256") != sha(args.geometry):
                raise ValueError("Synthetic model or geometry does not match this run")
            if meta.get("bias_convention") != "pace_closed_loop":
                raise ValueError("Use a new closed-loop synthetic recording")
        records.append(record)
        hashes.append(digest)
        checks.append(check_excitation(record))
    train, valid = records
    a, b = train["metadata"], valid["metadata"]
    keys = (
        "robot",
        "task",
        "selected_joints",
        "data_kind",
        "dt_s",
        "command_dt_s",
        "actuators",
        "control_mode",
        "ankle_coordinates",
        "geometry_sha256",
        "reference",
        "reference_engine",
        "truth",
        "bias_convention",
    )
    for key in keys:
        if a.get(key) != b.get(key):
            raise ValueError(f"Training and validation disagree on {key}")
    columns = [train["joint_names"].index(n) for n in a["selected_joints"]]
    check_distinct(
        columns, train["applied_dof_pos"], valid["applied_dof_pos"], train["dof_pos"], valid["dof_pos"]
    )
    if a["data_kind"] == "hardware":
        validate_recordings(train, valid)
    return (
        train,
        valid,
        dict(
            train_source_json_sha256=a.get("source_json_sha256"),
            validation_source_json_sha256=b.get("source_json_sha256"),
            train_sha256=hashes[0],
            validation_sha256=hashes[1],
            input_checks=dict(train=checks[0], validation=checks[1]),
        ),
    )
