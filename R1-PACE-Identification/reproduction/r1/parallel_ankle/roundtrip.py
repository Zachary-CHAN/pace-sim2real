"""Audit logged ankle motor angles with FK then IK of the same model, in radians."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.ankle_roundtrip_cpp import cpp_roundtrip, cpp_versions

from .kinematics import (
    ARCHIVE_GEOMETRY,
    DEFAULT_GEOMETRY,
    V14_RODS_GEOMETRY,
    KinematicsError,
    ParallelAnkle,
)
from .walk_check import (
    JOINT,
    MOTOR,
    feedback_updates,
    match_driver,
    metrics,
    parse_body,
    read_driver,
)

GEOMETRIES = dict(
    current=DEFAULT_GEOMETRY, previous=V14_RODS_GEOMETRY, legacy=ARCHIVE_GEOMETRY
)


def speed_selection(speed):
    """Track exact zero separately from the smallest printed magnitude on all four axes."""
    mag = np.abs(speed)
    level = mag.min()
    nearest = (mag == level).all(axis=1)
    info = dict(
        total=len(speed),
        exact_zero=int((mag == 0).all(axis=1).sum()),
        minimum_abs_rad_s=float(level),
        simultaneous_minimum=int(nearest.sum()),
    )
    return nearest, info


def groups(motor):
    """One row per distinct four-angle input, ordered by its first occurrence."""
    _, first, ids, counts = np.unique(
        motor, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    order = first.argsort()
    return first[order], order.argsort()[ids.ravel()], counts[order]


def python_roundtrip(motor, geometry):
    """Solve each side from zero separately so convergence cannot depend on batch size."""
    q, back = (np.full(motor.shape, np.nan) for _ in range(2))
    for i, side in enumerate(("left", "right")):
        model = ParallelAnkle(side, geometry)
        col = slice(2 * i, 2 * i + 2)
        pairs, inv = np.unique(motor[:, col], axis=0, return_inverse=True)
        angles, recovered = (np.full(pairs.shape, np.nan) for _ in range(2))
        for j, m in enumerate(pairs):
            try:
                angles[j] = model.forward(m)
                recovered[j] = model.inverse(angles[j])
            except KinematicsError:
                continue
        q[:, col], back[:, col] = angles[inv.ravel()], recovered[inv.ravel()]
    return q, back


def summarize(motor, results, limits):
    """Compare on the common four-axis subset. Never discard a large finite residual."""
    common = np.ones(len(motor), dtype=bool)
    models = {}
    for key, (q, back) in results.items():
        finite = np.isfinite(q).all(1) & np.isfinite(back).all(1)
        inside = ((q >= limits[:, 0]) & (q <= limits[:, 1])).all(1)
        ok = finite & inside
        common &= ok
        models[key] = dict(
            rejected=int((~finite).sum()),
            outside_urdf=int((finite & ~inside).sum()),
            valid_error_rad=metrics((back - motor)[ok]),
        )
    for key, (q, back) in results.items():
        err = (back - motor)[common]
        models[key]["common_error_rad"] = metrics(err)
        if len(err):
            models[key]["max_abs_rad"] = float(abs(err).max())
    diff = results["current_python"][0] - results["previous_python"][0]
    return dict(
        samples=len(motor),
        common=int(common.sum()),
        models=models,
        current_minus_previous_joint_rad=metrics(diff[common]),
    )


def save_csv(path, columns):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns.keys())
        writer.writerows(zip(*columns.values(), strict=True))


def write_results(path, info, motor, speed, results):
    def add(prefix, axes, values):
        info.update(
            {f"{prefix}_{axis}": col for axis, col in zip(axes, values.T, strict=True)}
        )

    add("speed", MOTOR, speed)
    add("motor", MOTOR, motor)
    for name, (q, back) in results.items():
        add(name, JOINT, q)
        add(name + "_back", MOTOR, back)
        add(name + "_error", MOTOR, back - motor)
    save_csv(path, info)


def check(data, output, eigen):
    if output.exists():
        raise FileExistsError(f"Choose a new directory: {output}")
    raw = (data / "body_control_node.log").read_bytes()
    values, _, segment, report = parse_body(raw)
    report["body_sha256"] = hashlib.sha256(raw).hexdigest()
    del raw
    records, report["driver"] = read_driver(data / "encos_driver_node.log")
    near, report["driver_speed"] = speed_selection(records[:, 2::3])
    if not near.any():
        raise ValueError("No complete driver frame in the lowest speed bin on all axes")
    low = records[near]
    first, group, count = groups(low[:, 1::3])

    # Use actual feedback Q_a even for the supplementary zero-command comparison.
    feedback = values[:, 0]
    slow, report["body_motor_speed"] = speed_selection(feedback[:, :, 1])
    _, report["body_joint_speed"] = speed_selection(values[:, 1, :, 1])
    fresh = feedback_updates(feedback, segment)
    frame = match_driver(records, feedback, fresh)
    zero_command = (values[:, 2:, :, 1] == 0).all((1, 2))
    paired = (frame > 0) & zero_command
    report.update(
        zero_command_cycles=int(zero_command.sum()),
        fresh_zero_command=int((fresh & zero_command).sum()),
        paired_zero_command=int(paired.sum()),
        motor_order=MOTOR,
        joint_order=JOINT,
        errors="IK(FK(measured_motor)) minus measured_motor in radians. No intermediate rounding.",
        geometry_sha256={
            k: hashlib.sha256(f.read_bytes()).hexdigest() for k, f in GEOMETRIES.items()
        },
        cpp=cpp_versions(),
    )
    if not paired.any():
        raise ValueError("No matched zero-command controller feedback")
    body = feedback[paired]
    motor = np.vstack((low[first, 1::3], body[:, :, 0]))
    results = {k + "_cpp": v for k, v in cpp_roundtrip(motor, eigen).items()}
    for k, geometry in GEOMETRIES.items():
        results[k + "_python"] = python_roundtrip(motor, geometry)
    limits = np.tile(ParallelAnkle().limits, (2, 1))

    def subset(rows):
        return {k: (q[rows], back[rows]) for k, (q, back) in results.items()}

    n = len(first)
    main = np.arange(n)
    command = np.arange(n, len(motor))
    tiny = command[slow[paired]]
    for key, rows in (
        ("driver_distinct", main),
        ("driver_frame_weighted", group),
        ("body_lowest_speed", tiny),
        ("body_zero_command", command),
    ):
        report[key] = summarize(motor[rows], subset(rows), limits)
    report["body_lowest_speed"]["distinct_inputs"] = len(np.unique(motor[tiny], axis=0))
    output.mkdir(parents=True, exist_ok=False)
    write_results(
        output / "driver_distinct.csv",
        dict(
            group=main + 1,
            first_frame=low[first, 0].astype(int),
            frames=count,
        ),
        motor[main],
        low[first, 2::3],
        subset(main),
    )
    save_csv(
        output / "driver_frames.csv",
        dict(
            frame=low[:, 0].astype(int),
            group=group + 1,
            **{f"speed_{k}": v for k, v in zip(MOTOR, low[:, 2::3].T, strict=True)},
        ),
    )
    write_results(
        output / "controller.csv",
        dict(
            synced_cycle=np.flatnonzero(paired) + 1,
            segment=segment[paired],
            driver_frame=frame[paired],
            lowest_speed=slow[paired],
        ),
        motor[command],
        body[:, :, 1],
        subset(command),
    )
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eigen", type=Path, default=Path("/usr/include/eigen3"))
    args = parser.parse_args()
    report = check(args.data, args.output, args.eigen)
    print("Driver speeds (rad/s)", report["driver_speed"])
    for name, result in report["driver_distinct"]["models"].items():
        stats = result["common_error_rad"]
        print(
            name,
            stats["n"],
            "RMSE",
            stats.get("overall_rmse"),
            "max",
            result.get("max_abs_rad"),
        )
