"""Compare the two XCBOT crank workspaces at the rejected left-ankle feedback poses."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .kinematics import ParallelAnkle
from .roundtrip import GEOMETRIES, save_csv
from .walk_check import rod_distance_range


def margin(ankle, q):
    """Signed distance margin per rod, in metres. Both margins must be nonnegative."""
    near, far = rod_distance_range(ankle, ankle._foot_points(q))
    return np.minimum(ankle.length - near, far - ankle.length)


def roll_bounds(ankle, pitch):
    """Bracket both tangencies of the interval containing neutral roll, within URDF bounds."""
    pitch = np.asarray(pitch, dtype=float)
    if np.any((pitch < ankle.limits[0, 0]) | (pitch > ankle.limits[0, 1])):
        raise ValueError("Pitch outside URDF")
    edge = np.broadcast_to(ankle.limits[1], pitch.shape + (2,)).copy()
    inside = np.zeros_like(edge)
    p = np.broadcast_to(pitch[..., None], edge.shape)

    def closes(r):
        return (margin(ankle, np.stack((p, r), axis=-1)) >= 0).all(-1)

    if not closes(inside).all():
        raise ValueError("Neutral roll does not close on this pitch slice")
    hard = closes(edge)
    for _ in range(40):
        mid = (edge + inside) * 0.5
        ok = closes(mid)
        inside = np.where(ok, mid, inside)
        edge = np.where(ok, edge, mid)
    return np.where(hard, edge, inside)


def workspace(ankle, pitches):
    bounds = roll_bounds(ankle, pitches)
    # Verify the single-interval assumption and both corners against the actual IK.
    t = np.linspace(*ankle.limits[0], 401)
    r = np.linspace(*ankle.limits[1], 401)
    grid = np.stack(np.meshgrid(t, r, indexing="ij"), axis=-1)
    lo, hi = roll_bounds(ankle, t).T
    predicted = (r >= lo[:, None]) & (r <= hi[:, None])
    _, allowed = ankle._angles(grid)
    if not np.array_equal(allowed, predicted):
        raise ValueError("Geometric cross sections disagree with the IK solver")
    area = np.trapezoid(bounds[:, 1] - bounds[:, 0], pitches)
    rectangle = np.prod(ankle.limits[:, 1] - ankle.limits[:, 0])
    return bounds, dict(
        area_rad2=float(area),
        percent_of_urdf=float(100 * area / rectangle),
        ik_grid_checks=int(allowed.size),
    )


def lower_x_swap(ankle, other, q):
    """Move C2 along the neutral foot X only; the circle, rod and Y values stay fixed."""
    c = ankle._foot_points(q)
    dx = other.C0[1, 0] - ankle.C0[1, 0]
    c[..., 1, 0] += dx * np.cos(q[..., 0])
    c[..., 1, 2] -= dx * np.sin(q[..., 0])
    return 1000 * rod_distance_range(ankle, c)[0][..., 1]


def rejected(series):
    info = json.loads((series / "summary.json").read_text())
    for k in ("current", "previous"):
        if (
            hashlib.sha256(GEOMETRIES[k].read_bytes()).hexdigest()
            != info["geometry_sha256"][k]
        ):
            raise ValueError(
                "Geometry changed since the replay. Rerun ankle-series first."
            )
    with (series / "series.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["current_joint_valid"] == "False"]
    if (
        not rows
        or [int(r["synced_cycle"]) for r in rows]
        != info["reverse_rejected_cycles"]["current"]
    ):
        raise ValueError("Missing or inconsistent rejected cycles")
    return rows


def details(rows, new, old):
    def column(name):
        return np.array([float(row[name]) for row in rows])

    def joints(side, prefix="joint_log_position"):
        return np.column_stack(
            [column(f"{prefix}_{side}_{axis}") for axis in ("pitch", "roll")]
        )

    q = joints("left")
    data = {
        name: [r[name] for r in rows]
        for name in ("synced_cycle", "segment", "elapsed_s", "driver_frame")
    }
    data.update(pitch_rad=q[:, 0], roll_rad=q[:, 1])
    for name, model in (("current", new), ("previous", old)):
        low, high = rod_distance_range(model, model._foot_points(q))
        possible = (low <= model.length) & (model.length <= high)
        if not (possible == [True, name == "previous"]).all():
            raise ValueError(
                "The selected comparison requires an isolated left short-rod failure"
            )
        _, allowed = model._angles(q)
        if not np.array_equal(allowed, possible.all(1)):
            raise ValueError("Position IK and rod limits disagree")
        # Check the contralateral ankle and the independently computed motor-origin poses.
        ParallelAnkle("right", GEOMETRIES[name]).inverse(joints("right"))
        fk = joints("left", name + "_fk_position")
        model.inverse(fk)
        rmin = roll_bounds(model, q[:, 0])[:, 0]
        data.update(
            {
                name + "_roll_min_rad": rmin,
                name + "_roll_margin_deg": np.rad2deg(q[:, 1] - rmin),
                name + "_upper_min_mm": low[:, 0] * 1000,
                name + "_upper_max_mm": high[:, 0] * 1000,
                name + "_lower_min_mm": low[:, 1] * 1000,
                name + "_lower_max_mm": high[:, 1] * 1000,
                name + "_lower_margin_mm": (model.length[1] - low[:, 1]) * 1000,
                name + "_motor_fk_pitch_rad": fk[:, 0],
                name + "_motor_fk_roll_rad": fk[:, 1],
            }
        )
    data["old_with_new_x_lower_min_mm"] = lower_x_swap(old, new, q)
    data["old_with_new_y_lower_min_mm"] = lower_x_swap(new, old, q)
    return data


def check(series, output):
    if output.exists():
        raise FileExistsError(f"Choose a new directory: {output}")
    rows = rejected(series)
    new, old = (ParallelAnkle("left", GEOMETRIES[k]) for k in ("current", "previous"))
    data = details(rows, new, old)
    if not np.array_equal(new.limits, old.limits):
        raise ValueError("Expected common joint limits")
    pitch = np.linspace(*new.limits[0], 10001)
    current, cur_stats = workspace(new, pitch)
    previous, prev_stats = workspace(old, pitch)
    if np.any(current[:, 0] < previous[:, 0] - 1e-10) or np.any(
        current[:, 1] > previous[:, 1] + 1e-10
    ):
        raise ValueError("Workspace comparison no longer nested")
    report = dict(
        source_sha256=hashlib.sha256((series / "series.csv").read_bytes()).hexdigest(),
        limits_rad=new.limits.tolist(),
        cycles=[int(x) for x in data["synced_cycle"]],
        side="left",
        failed_branch="lower",
        pitch_sections=len(pitch),
        scope="Rod closure within URDF limits. No motor travel, collision or load limits.",
        current=cur_stats,
        previous=prev_stats,
    )
    output.mkdir(parents=True)
    with (output / "rejected_frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_csv(output / "closure.csv", data)
    (output / "workspace.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    from .workspace_plot import draw

    draw(output, pitch, current, previous, data)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, default=Path("output/ankle-series"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.series, args.output), indent=2))
