"""Replay XCBOT p_to_s / s_to_p log pairs. Neither channel measures foot attitude independently."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .kinematics import (
    ARCHIVE_GEOMETRY,
    DEFAULT_GEOMETRY,
    PREVIOUS_GEOMETRY,
    V14_RODS_GEOMETRY,
    KinematicsError,
    ParallelAnkle,
)
from .urdf import MESH_GEOMETRY

IDS = (5, 6, 11, 12)
TORQUE_NM_PER_A = 2.1
MOTOR = ("left_upper", "left_lower", "right_upper", "right_lower")
JOINT = ("left_pitch", "left_roll", "right_pitch", "right_roll")
# The ROS logger can interrupt stdout even inside a multibyte character or a number.
ROS = re.compile(rb"\[[A-Z]+\] \[(\d+\.\d+)\] \[body_control_node\]: ([^\n]*)\n")
VALUE = rb"(-?\d+\.\d{6})"
PACKET = re.compile(
    rb"motor_id=(5|6|11|12) pos=(-?[\d.]+) spd=(-?[\d.]+) cur=(-?[\d.]+) "
    rb"temperature=\S+ error_code=0 info_code=1"
)
FRAME_END = "帧motorstate_frame\n".encode()


def parse_body(raw, *, include_timeline=False):
    """Pair consecutive eight-channel blocks and verify them against the four ID tables."""
    cycles = []
    control_ids = []
    control_id = 0
    synced = False
    stamp = None

    def take_ros(match):
        nonlocal stamp, synced, control_id
        msg = match[2]
        if msg.startswith("------主控循环-频率".encode()):
            stamp, synced = match[1], False
            control_id += 1
        elif msg.startswith("有同步的消息robot_states".encode()):
            synced = True
        elif msg == "------MOTION 发布------".encode():
            cycles.append(stamp if synced else None)
            if synced:
                control_ids.append(control_id)
        return b""

    data = ROS.sub(take_ros, raw)
    stamps = np.array([float(t) for t in cycles if t])
    n = len(stamps)
    if not n or np.any(np.diff(stamps) <= 0):
        raise ValueError("Missing or unordered MOTION cycles")
    labels = [
        f"{side}踝{part}".encode()
        for parts in (("上电机", "下电机"), ("pitch", "roll"))
        for side in ("左", "右")
        for part in parts
    ]

    # Match each block as a unit. Missing fields must never shift the next cycle.
    def pattern(marker, names, suffix):
        field = b": q_" + suffix + b": " + VALUE
        field += (
            b", qdot_" + suffix + b": " + VALUE + b", tor_" + suffix + b": " + VALUE
        )
        return (
            marker
            + rb"\n[^\n]*\n"
            + rb"[^\n]*\n".join(
                b"".join(name + field + rb"\n" for name in group)
                for group in (names[:4], names[4:])
            )
        )

    pair = re.compile(
        pattern(b"p_to_s", labels, b"a")
        + rb".*?"
        + pattern(b"s_to_p", labels[4:] + labels[:4], b"d"),
        re.S,
    )
    if data.count(b"p_to_s") != n or data.count(b"s_to_p") != n:
        raise ValueError(
            "Different counts for synced MOTION cycles and ankle conversions"
        )
    rows = pair.findall(data)
    if len(rows) != n:
        raise ValueError("Incomplete or disordered ankle conversion blocks")
    values = np.array(rows, dtype=float).reshape(n, 4, 4, 3)
    # Check angles in the surrounding motor and joint tables against the named channels.
    named = re.findall(rb"^id: (5|6|11|12), ([Qq]_[ad]): " + VALUE + b",", data, re.M)
    expected = [
        (str(i).encode(), tag) for tag in (b"Q_a", b"q_a", b"q_d", b"Q_d") for i in IDS
    ]
    if len(named) != n * 16 or any(
        row[:2] != expected[j % 16] for j, row in enumerate(named)
    ):
        raise ValueError("Incomplete or disordered ankle ID tables")
    if not np.array_equal([float(row[2]) for row in named], values[..., 0].ravel()):
        raise ValueError("ID table angles disagree with the conversion block")
    if include_timeline:
        # A time-series replay uses velocity and torque as well as position.
        for i, names in enumerate(
            ((b"Q_a", b"Qdot_a", b"Tor_a"), (b"q_a", b"qdot_a", b"tor_a"))
        ):
            fields = b", ".join(name + b": " + VALUE for name in names)
            lines = re.findall(rb"^id: (?:5|6|11|12), " + fields, data, re.M)
            if not np.array_equal(
                np.asarray(lines, dtype=float), values[:, i].reshape(-1, 3)
            ):
                raise ValueError(
                    "ID table feedback disagrees with the conversion block"
                )

    def column(name):
        matches = re.findall(name.encode() + b": " + VALUE, data)
        if len(matches) != n:
            raise ValueError(f"Missing or extra {name} fields")
        return np.array(matches, dtype=float)

    timer = column("当前时间timer")
    segment = np.cumsum(np.r_[True, np.diff(timer) <= 0])
    commands = np.column_stack(
        [
            column(k)
            for k in ("command_vel_x", "command_vel_y", "command_vel_z", "gait_a")
        ]
    )
    return (
        values,
        stamps,
        segment,
        dict(
            motion_cycles=len(cycles),
            synced_cycles=n,
            skipped_cycles=len(cycles) - n,
            command_xyz_gait_abs_max=np.max(abs(commands), axis=0).tolist(),
            **(dict(control_ids=control_ids) if include_timeline else {}),
        ),
    )


def read_driver(path):
    """Keep only queue frames carrying all four ankle packets. Never fill missing IDs."""
    digest = hashlib.sha256()
    number = 0
    tail = b""
    rows = []
    with path.open("rb") as stream:
        while chunk := stream.read(4 << 20):
            digest.update(chunk)
            *frames, tail = (tail + chunk).split(FRAME_END)
            for frame in frames:
                number += 1
                packets = PACKET.findall(frame)
                if tuple(int(p[0]) for p in packets) == IDS:
                    rows.append([number, *(float(x) for p in packets for x in p[1:])])
    if not rows:
        raise ValueError("No complete ankle frames in driver log")
    return np.array(rows), dict(
        sha256=digest.hexdigest(), queue_frames=number, complete_ankle_frames=len(rows)
    )


def feedback_updates(motors, segment):
    """Keep the first frame of each run of identical motor feedback."""
    return np.r_[
        True,
        (np.diff(segment) != 0) | np.any(np.diff(motors, axis=0) != 0, axis=(1, 2)),
    ]


def match_driver(records, motors, fresh):
    """First ordered match of 12 printed fields. Frame number is not a timestamp."""
    # All four XCBOT motor_map.yaml torque constants are 2.1 Nm/A.
    query = (motors / [1, 1, TORQUE_NM_PER_A]).reshape(-1, 12)
    result = np.zeros(len(query), dtype=int)
    # Driver prints 3 decimals, controller prints 6.
    tol = 0.000501
    start = 0
    for i in np.flatnonzero(fresh):
        choices = start + np.flatnonzero(abs(records[start:, 1] - query[i, 0]) <= tol)
        valid = choices[np.all(abs(records[choices, 1:] - query[i]) <= tol, axis=1)]
        if valid.size:
            result[i] = int(records[valid[0], 0])
            start = valid[0] + 1
    return result


def rod_distance_range(ankle, c):
    """Exact distance extrema from the moving foot balls to the two crank circles."""
    rho = np.hypot(ankle.v[:, 0], ankle.v[:, 2])
    u = c - ankle.A
    radial = np.hypot(u[..., 0], u[..., 2])
    axial = u[..., 1] - ankle.v[:, 1]
    return np.hypot(radial - rho, axial), np.hypot(radial + rho, axial)


def geometry_check(ankle, q, m):
    """Check logged pairs directly in 3D, including pose values outside URDF bounds.

    A branch is impossible if the sphere around C misses B's circle about the Y shaft.
    No extrapolated angle is returned as a valid command or feedback estimate.
    """
    c = ankle._foot_points(q)
    v = ankle.v
    theta = m * ankle.directions
    ct, st = np.cos(theta), np.sin(theta)
    b = np.broadcast_to(ankle.B0, c.shape).copy()
    b[..., 0] = ankle.A[:, 0] + ct * v[:, 0] + st * v[:, 2]
    b[..., 2] = ankle.A[:, 2] - st * v[:, 0] + ct * v[:, 2]
    lengths = np.linalg.norm(c - b, axis=-1)
    near, far = rod_distance_range(ankle, c)
    possible = (near <= ankle.length) & (far >= ankle.length)
    return (lengths - ankle.length) * 1000, possible


def predict(fn, x, mask):
    """Isolate any rejected samples, with no clipping, interpolation or zero fallback."""
    result = np.full_like(x, np.nan, dtype=float)

    def run(ids):
        if not len(ids):
            return
        try:
            result[ids] = fn(x[ids])
        except KinematicsError:
            if len(ids) > 1:
                for group in np.array_split(ids, 2):
                    run(group)

    run(np.flatnonzero(mask))
    return result


def metrics(error):
    return (
        dict(
            n=len(error),
            rmse=np.sqrt(np.mean(error**2, axis=0)).tolist(),
            overall_rmse=float(np.sqrt(np.mean(error**2))),
            max_abs=np.max(abs(error), axis=0).tolist(),
            bias=np.mean(error, axis=0).tolist(),
        )
        if len(error)
        else dict(n=0)
    )


def common_samples(columns, task):
    """A side is comparable only if every model returned its two angles."""
    return np.logical_and.reduce(
        [np.isfinite(c[task]).reshape(-1, 2, 2).all(2) for c in columns.values()]
    )


def replay(models, values, raw_motor):
    motor, q, qd, md = values[:, :, :, 0].transpose(1, 0, 2)
    paired = np.isfinite(raw_motor).all(1)
    result = {}
    columns = {}
    limits = models["current"][0].limits
    q_ok = np.all(
        (q.reshape(-1, 2, 2) >= limits[:, 0]) & (q.reshape(-1, 2, 2) <= limits[:, 1]),
        axis=2,
    )
    d_ok = np.all(
        (qd.reshape(-1, 2, 2) >= limits[:, 0]) & (qd.reshape(-1, 2, 2) <= limits[:, 1]),
        axis=2,
    )
    for name, ankles in models.items():
        left = ankles[0]
        spacing = (left.C0[1] - left.C0[0]) * 1000
        report = dict(
            geometry_name=left.config["name"],
            foot_ball_y_spacing_mm=float(abs(spacing[1])),
            foot_ball_distance_mm=float(np.linalg.norm(spacing)),
            rod_lengths_mm=(left.length * 1000).tolist(),
        )
        fk, raw_fk, ik, cmd = (np.full_like(q, np.nan) for _ in range(4))
        possible = np.zeros_like(qd, dtype=bool)
        residual = np.zeros_like(q)
        for i, ankle in enumerate(ankles):
            if not np.array_equal(ankle.limits, limits):
                raise ValueError(
                    "All compared geometries must share the same joint limits"
                )
            axes = slice(2 * i, 2 * i + 2)
            mask = paired & q_ok[:, i]
            residual[:, axes], can_feedback = geometry_check(
                ankle, q[:, axes], motor[:, axes]
            )
            _, possible[:, axes] = geometry_check(ankle, qd[:, axes], md[:, axes])
            # Attempt all paired motor angles even when the controller's answer
            # exceeds the URDF limits. Only compare errors on the common domain.
            observed = predict(ankle.forward, motor[:, axes], paired)
            fk[mask, axes] = observed[mask]
            raw_fk[:, axes] = predict(ankle.forward, raw_motor[:, axes], mask)
            ik[:, axes] = predict(ankle.inverse, q[:, axes], mask & can_feedback.all(1))
            cmd[:, axes] = predict(
                ankle.inverse, qd[:, axes], d_ok[:, i] & possible[:, axes].all(1)
            )
            report[ankle.side] = dict(
                lower_axis_x_mm=float(ankle.A[1, 0] * 1000),
                paired_outside_urdf=int((paired & ~q_ok[:, i]).sum()),
                fk_rejected_all_paired=int(
                    (paired & ~np.isfinite(observed).all(1)).sum()
                ),
                fk_rejected_inside_urdf=int(
                    (mask & ~np.isfinite(fk[:, axes]).all(1)).sum()
                ),
                feedback_ik_rejected_inside_urdf=int(
                    (mask & ~np.isfinite(ik[:, axes]).all(1)).sum()
                ),
                command_ik_rejected_inside_urdf=int(
                    (d_ok[:, i] & ~np.isfinite(cmd[:, axes]).all(1)).sum()
                ),
                paired_rod_error_mm=metrics(residual[paired, axes]),
            )
        report.update(
            no_closure_command_cycles=int((~possible.all(1)).sum()),
            no_closure_paired_command_cycles=int((paired & ~possible.all(1)).sum()),
            no_closure_inside_urdf_cycles=int((d_ok.all(1) & ~possible.all(1)).sum()),
            no_closure_by_motor=(~possible).sum(0).tolist(),
            zero_vs_no_closure_disagreements=int(
                np.count_nonzero((md == 0) != ~possible)
            ),
        )
        columns[name] = dict(
            fk=fk,
            driver_fk=raw_fk,
            feedback_ik=ik,
            command_ik=cmd,
            command_possible=possible,
            rod_mm=residual,
        )
        result[name] = report

    # Exclude failed solves for every model on the same cycles, including the
    # historical controller's zero-on-unreachable commands.
    comparisons = {}
    for task, target in (
        ("fk", q),
        ("driver_fk", q),
        ("feedback_ik", motor),
        ("command_ik", md),
    ):
        common = common_samples(columns, task)
        bilateral = common.all(1)
        for name, c in columns.items():
            err = c[task] - target
            for i, side in enumerate(("left", "right")):
                axes = slice(2 * i, 2 * i + 2)
                result[name][side][task + "_rad"] = metrics(err[common[:, i], axes])
            result[name][task + "_bilateral_rad"] = metrics(err[bilateral])
            if task == "command_ik":
                result[name]["command_ik_paired_rad"] = metrics(err[paired & bilateral])
        # Aggregate all four axes only on the intersection of left and right.
        group = task + "_bilateral_rad"
        before = result["previous"][group]
        after = result["current"][group]
        if before["n"]:
            delta = after["overall_rmse"] - before["overall_rmse"]
            comparisons[task] = dict(
                n=before["n"],
                previous_rmse_rad=before["overall_rmse"],
                current_rmse_rad=after["overall_rmse"],
                delta_rad=delta,
                prediction_difference_rad=metrics(
                    columns["current"][task][bilateral]
                    - columns["previous"][task][bilateral]
                ),
                change_percent=100 * delta / before["overall_rmse"]
                if before["overall_rmse"]
                else None,
            )
    return (
        dict(
            reference="controller_log",
            logged_hardware_revision=None,
            independent_foot_measurement=False,
            all_feedback_outside_urdf=int((~q_ok.all(1)).sum()),
            all_commands_outside_urdf=int((~d_ok.all(1)).sum()),
            paired_commands_outside_urdf=int((paired & ~d_ok.all(1)).sum()),
            driver_minus_control_motor_rad=metrics(raw_motor[paired] - motor[paired]),
            comparison=comparisons,
            logged_zero_command_by_motor=(md == 0).sum(0).tolist(),
            models=result,
        ),
        columns,
    )


def load_models():
    # Only legacy and axis_only share B0 and C0. Keep the exact V14 rods
    # distinct from the raw mesh and from the new SolidWorks design.
    return {
        name: [ParallelAnkle(s, path) for s in ("left", "right")]
        for name, path in (
            ("legacy", ARCHIVE_GEOMETRY),
            ("axis_only", PREVIOUS_GEOMETRY),
            ("previous", V14_RODS_GEOMETRY),
            ("current", DEFAULT_GEOMETRY),
            ("mesh", MESH_GEOMETRY),
        )
    }


def check(data, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    body = (data / "body_control_node.log").read_bytes()
    values, stamps, segment, report = parse_body(body)
    report["body_sha256"] = hashlib.sha256(body).hexdigest()
    del body
    motors = values[:, 0]
    fresh = feedback_updates(motors, segment)
    records, report["driver"] = read_driver(data / "encos_driver_node.log")
    driver = match_driver(records, motors, fresh)
    paired = driver > 0
    if not paired.any():
        raise ValueError("No complete driver records match the control feedback")
    elapsed = np.zeros_like(stamps)
    sections = []
    for s in np.unique(segment):
        mask = segment == s
        ids = np.flatnonzero(mask)
        start, end = ids[0], ids[-1]
        last = np.flatnonzero(mask & fresh)[-1]
        elapsed[mask] = stamps[mask] - stamps[start]
        sections.append(
            dict(
                cycles=len(ids),
                fresh=int(fresh[mask].sum()),
                paired=int(paired[mask].sum()),
                duration_s=float(elapsed[end]),
                last_change_s=float(elapsed[last]),
                identical_tail_including_first=int(end - last + 1),
                tail_s=float(stamps[end] - stamps[last]),
                final_velocity_rad_s=motors[end, :, 1].tolist(),
            )
        )
    models = load_models()
    raw_motor = np.full((len(driver), 4), np.nan)
    raw_motor[paired] = records[np.searchsorted(records[:, 0], driver[paired]), 1::3]
    stats, columns = replay(models, values, raw_motor)
    report.update(
        stats,
        segments=sections,
        motor_ids=IDS,
        motor_order=MOTOR,
        joint_order=JOINT,
        unique_updates=int(fresh.sum()),
        complete_matches=int(paired.sum()),
        canonical_config_sha256={
            k: hashlib.sha256(
                json.dumps(v[0].config, sort_keys=True).encode()
            ).hexdigest()
            for k, v in models.items()
        },
    )
    out = dict(
        cycle=np.arange(1, len(segment) + 1),
        segment=segment,
        control_unix_s=stamps,
        elapsed_s=elapsed,
        fresh=fresh,
        driver_match_frame=driver,
    )

    def append(prefix, labels, fields):
        for label, nums in zip(labels, fields.T):
            out[f"{prefix}_{label}"] = nums

    append("driver", MOTOR, raw_motor)
    for j, key in enumerate(("motor", "joint", "joint_target", "motor_target")):
        append(key, MOTOR if j in (0, 3) else JOINT, values[:, j, :, 0])
    for name, series in columns.items():
        for key, fields in series.items():
            append(f"{name}_{key}", JOINT if key.endswith("fk") else MOTOR, fields)
    output.mkdir(parents=True)
    with (output / "cycles.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(out)
        writer.writerows(zip(*out.values()))
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    from .walk_plot import draw

    # The figure shows three traces but uses the same five-model domain as the report.
    valid = common_samples(columns, "fk").repeat(2, axis=1)
    draw(
        output,
        segment,
        elapsed,
        fresh,
        paired,
        values[:, 1, :, 0],
        *(
            np.where(valid, columns[name]["fk"], np.nan)
            for name in ("legacy", "previous", "current")
        ),
    )
    print(
        f"{len(values)} cycles, {fresh.sum()} feedback updates, {paired.sum()} matches with all four driver packets"
    )
    for name, model in report["models"].items():
        print(
            name,
            "FK RMSE [rad]",
            [model[side]["fk_rad"].get("rmse") for side in ("left", "right")],
        )
    print("RMSE relative to controller log, V14 rods (75 mm Y) -> SolidWorks (71 mm Y)")
    for key, comp in report["comparison"].items():
        print(
            f"{key} ({comp['n']} common cycles): {comp['previous_rmse_rad']:.8f} -> "
            f"{comp['current_rmse_rad']:.8f} rad, delta {comp['delta_rad']:+.8f} rad"
        )
    print("Unknown hardware revision. No independent ankle measurement.", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(args.data, args.output)
