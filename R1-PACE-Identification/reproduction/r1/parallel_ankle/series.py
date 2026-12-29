"""Replay contiguous XCBOT ankle feedback in both directions, preserving real timing."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.ankle_roundtrip_cpp import cpp_both_roundtrips, cpp_versions

from .kinematics import ParallelAnkle
from .roundtrip import GEOMETRIES, save_csv
from .walk_check import (
    JOINT,
    MOTOR,
    TORQUE_NM_PER_A,
    feedback_updates,
    geometry_check,
    match_driver,
    metrics,
    parse_body,
    read_driver,
)

FIELDS = ("position", "velocity", "torque")
# Body control runs at 100 Hz. Use ROS cycle counters as well as wall-clock time.
MIN_DT, MAX_DT = 0.005, 0.015


def longest_run(cycles, seconds, valid):
    """A rejected sample, a missing ROS cycle or a timing gap breaks a run."""
    idx = np.flatnonzero(valid)
    dt = np.diff(seconds[idx])
    cut = (np.diff(cycles[idx]) != 1) | (dt < MIN_DT) | (dt > MAX_DT)
    return max(np.split(idx, np.flatnonzero(cut) + 1), key=len)


def power(state):
    """Instantaneous mechanical power in W, separately per ankle."""
    return (state[:, 1] * state[:, 2]).reshape(-1, 2, 2).sum(axis=2)


def errors(delta):
    return {k: metrics(delta[:, i]) for i, k in enumerate(FIELDS)}


def admissible(joint, motor, geometry):
    """Check the two rod spheres as well as return status (legacy may silently return zero)."""
    ok = np.isfinite(joint).all((1, 2)) & np.isfinite(motor).all((1, 2))
    for i, side in enumerate(("left", "right")):
        a = ParallelAnkle(side, geometry)
        axes = slice(2 * i, 2 * i + 2)
        q = joint[:, 0, axes]
        ok &= ((q >= a.limits[:, 0]) & (q <= a.limits[:, 1])).all(1)
        _, possible = geometry_check(a, q, motor[:, 0, axes])
        ok &= possible.all(1)
    return ok


def evaluate(motor, joint, eigen):
    forward, reverse = cpp_both_roundtrips(motor, joint, eigen)
    valid, inverse_valid = {}, {}
    for name, geom in GEOMETRIES.items():
        q, m_back = forward[name]
        m, q_back = reverse[name]
        valid[name] = admissible(q, m_back, geom)
        inverse_valid[name] = admissible(joint, m, geom) & admissible(q_back, m, geom)
    return forward, reverse, valid, inverse_valid


def describe(ids, synced, elapsed, valid):
    dt = np.diff(elapsed[ids])
    return dict(
        samples=len(ids),
        first_synced_cycle=int(synced[ids[0]]),
        last_synced_cycle=int(synced[ids[-1]]),
        start_s=float(elapsed[ids[0]]),
        end_s=float(elapsed[ids[-1]]),
        min_dt_s=float(dt.min()),
        max_dt_s=float(dt.max()),
        unavailable={k: int((~v[ids]).sum()) for k, v in valid.items()},
    )


def windows(synced, cycles, seconds, segment, valid):
    """Report raw runs too, so selecting the fully solvable windows never hides failure counts."""
    common = np.logical_and.reduce(list(valid.values()))
    report = []
    selected = []
    for number in np.unique(segment):
        mask = segment == number
        raw = longest_run(cycles, seconds, mask)
        active = longest_run(cycles, seconds, mask & common)
        if len(active) < 2:
            raise ValueError(f"No contiguous common window in segment {number}")
        selected.append(active)
        report.append(
            dict(
                segment=int(number),
                longest_paired=describe(raw, synced, seconds, valid),
                longest_common=describe(active, synced, seconds, valid),
            )
        )
    return selected, report


def summarize(ids, motor, joint, forward, reverse, inverse_valid):
    """All motor-origin runs use the same frames. Reverse runs can have a smaller domain."""
    rev = ids[np.logical_and.reduce(list(inverse_valid.values()))[ids]]
    report = dict(
        motor_frames=len(ids),
        joint_common_frames=len(rev),
        logged_power_difference_W=metrics(power(joint[ids]) - power(motor[ids])),
        motor_input=errors(motor[ids]),
        versions={},
    )
    for key, (q, back) in forward.items():
        m, returned = reverse[key]
        report["versions"][key] = dict(
            motor_roundtrip=errors(back[ids] - motor[ids]),
            joint_roundtrip=errors(returned[rev] - joint[rev]),
            joint_rejected=int((~inverse_valid[key][ids]).sum()),
            forward_minus_log=errors(q[ids] - joint[ids]),
            inverse_minus_log=errors(m[rev] - motor[rev]),
            power_difference_W=metrics(power(q[ids]) - power(motor[ids])),
        )
    return report


def python_replay(motor, forward):
    """Run the production Python paths and check the +6 mm Jacobian on logged motor states."""
    out = {}
    for name, geom in GEOMETRIES.items():
        q, back = np.empty_like(motor), np.empty_like(motor)
        for i, side in enumerate(("left", "right")):
            a = ParallelAnkle(side, geom)
            axes = slice(2 * i, 2 * i + 2)
            # Independent, zero-start solve per state; no smoothing or warm start.
            for j, state in enumerate(motor):
                result = a.motor_to_joint(*state[:, axes])
                q[j, :, axes] = [result[k] for k in FIELDS]
                recovered = a.joint_to_motor(*q[j, :, axes])
                back[j, :, axes] = [recovered[k] for k in FIELDS]
        out[name] = dict(
            motor_roundtrip=errors(back - motor),
            joint_minus_cpp=errors(q - forward[name]),
            power_difference_W=metrics(power(q) - power(motor)),
        )
    return out


def torque_check(motor, logged, legacy_q, legacy_back):
    """Isolate the legacy torque-input substitution with the exact same FK angles and Jacobians."""
    joint_torque, recovered = np.empty_like(motor[:, 2]), np.empty_like(motor[:, 2])
    for i, side in enumerate(("left", "right")):
        a = ParallelAnkle(side, GEOMETRIES["legacy"])
        axes = slice(2 * i, 2 * i + 2)
        q = legacy_q[:, 0, axes]
        jac_f = a._jacobian(q, motor[:, 0, axes])
        jac_b = a._jacobian(q, legacy_back[:, 0, axes])
        tq = np.einsum("nji,nj->ni", jac_f, motor[:, 2, axes])
        joint_torque[:, axes] = tq
        recovered[:, axes] = np.linalg.solve(jac_b.transpose(0, 2, 1), tq[..., None])[
            ..., 0
        ]
    return dict(
        corrected_minus_logged_Nm=metrics(joint_torque - logged[:, 2]),
        corrected_roundtrip_Nm=metrics(recovered - motor[:, 2]),
        original_back_minus_speed_numeric=metrics(legacy_back[:, 2] - motor[:, 1]),
    )


def save_series(
    path, ids, timing, motor, joint, forward, reverse, valid, inverse_valid
):
    columns = {k: v[ids] for k, v in timing.items()}

    def add(prefix, data, axes):
        for i, field in enumerate(FIELDS):
            for j, axis in enumerate(axes):
                columns[f"{prefix}_{field}_{axis}"] = data[ids, i, j]

    add("motor", motor, MOTOR)
    add("joint_log", joint, JOINT)
    for key, (q, back) in forward.items():
        columns[key + "_motor_valid"] = valid[key][ids]
        columns[key + "_joint_valid"] = inverse_valid[key][ids]
        add(key + "_fk", q, JOINT)
        add(key + "_motor_back", back, MOTOR)
        add(key + "_motor_error", back - motor, MOTOR)
        m, q_back = reverse[key]
        add(key + "_ik", m, MOTOR)
        add(key + "_joint_back", q_back, JOINT)
        add(key + "_joint_error", q_back - joint, JOINT)
    save_csv(path, columns)


def check(data, output, eigen):
    if output.exists():
        raise FileExistsError(f"Choose a new directory: {output}")
    raw = (data / "body_control_node.log").read_bytes()
    values, stamps, segment, report = parse_body(raw, include_timeline=True)
    report["body_sha256"] = hashlib.sha256(raw).hexdigest()
    del raw
    control = np.asarray(report.pop("control_ids"))
    elapsed = stamps.copy()
    for number in np.unique(segment):
        mask = segment == number
        elapsed[mask] -= stamps[mask][0]
    records, report["driver"] = read_driver(data / "encos_driver_node.log")
    fresh = feedback_updates(values[:, 0], segment)
    frames = match_driver(records, values[:, 0], fresh)
    rows = np.flatnonzero(frames > 0)
    if not len(rows):
        raise ValueError("No feedback matches the driver")
    motor, joint = values[rows, :2].transpose(1, 0, 3, 2)
    ids = np.searchsorted(records[:, 0], frames[rows])
    driver = records[ids, 1:].reshape(-1, 4, 3).transpose(0, 2, 1)
    driver[:, 2] *= TORQUE_NM_PER_A
    forward, reverse, valid, inverse_valid = evaluate(motor, joint, eigen)
    selected, parts = windows(
        rows + 1, control[rows], elapsed[rows], segment[rows], valid
    )
    chosen = np.concatenate(selected)
    same = np.logical_and.reduce(list(valid.values()))
    all_valid = np.flatnonzero(same)
    for part, indices in zip(parts, selected, strict=True):
        part["errors"] = summarize(
            indices, motor, joint, forward, reverse, inverse_valid
        )
    report.update(
        motor_order=MOTOR,
        joint_order=JOINT,
        units=["rad", "rad/s", "N m"],
        cpp=cpp_versions(),
        geometry_sha256={
            k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in GEOMETRIES.items()
        },
        fresh=int(fresh.sum()),
        paired=len(rows),
        timing_bounds_s=[MIN_DT, MAX_DT],
        driver_minus_controller=errors(driver[chosen] - motor[chosen]),
        windows=parts,
        selected=summarize(chosen, motor, joint, forward, reverse, inverse_valid),
        all_common=summarize(all_valid, motor, joint, forward, reverse, inverse_valid),
        reverse_rejected_cycles={
            k: (rows[chosen[~v[chosen]]] + 1).tolist() for k, v in inverse_valid.items()
        },
        python=python_replay(
            motor[chosen], {k: q[chosen] for k, (q, _) in forward.items()}
        ),
        legacy_torque_check=torque_check(
            motor[chosen], joint[chosen], *(x[chosen] for x in forward["legacy"])
        ),
    )
    timing = dict(
        synced_cycle=rows + 1,
        control_cycle=control[rows],
        segment=segment[rows],
        elapsed_s=elapsed[rows],
        stamp_s=stamps[rows],
        driver_frame=frames[rows],
        selected=np.isin(np.arange(len(rows)), chosen),
    )
    output.mkdir(parents=True, exist_ok=False)
    save_series(
        output / "series.csv",
        chosen,
        timing,
        motor,
        joint,
        forward,
        reverse,
        valid,
        inverse_valid,
    )
    save_csv(
        output / "selection.csv",
        dict(**timing, **{k + "_valid": v for k, v in valid.items()}),
    )
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    from .series_plot import draw

    draw(output, timing["elapsed_s"], selected, motor, forward)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eigen", type=Path, default=Path("/usr/include/eigen3"))
    args = parser.parse_args()
    stats = check(args.data, args.output, args.eigen)
    for part in stats["windows"]:
        print("Segment", part["segment"], part["longest_common"])
    print("Motor roundtrip RMSE [rad, rad/s, N m]")
    for name, record in stats["selected"]["versions"].items():
        print(name, [record["motor_roundtrip"][k]["overall_rmse"] for k in FIELDS])
