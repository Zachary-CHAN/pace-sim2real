"""Check XCBOT decoupling against the imported shank, foot and two complete rods."""

import argparse
import csv
import hashlib
import json
import tempfile
import xml.etree.ElementTree as ET
from contextlib import closing
from pathlib import Path

import mujoco
import numpy as np

from tools.check_ankle_rods import (
    RODS_MM,
    calculate,
    check_visual_centers,
    prepare_meshes,
    write_closure,
)

from ..r1_model import ASSETS, LEG_JOINTS, R1Simulator, prepare_model
from .kinematics import DEFAULT_GEOMETRY, KinematicsError, ParallelAnkle
from .urdf import BRANCHES, FOLDER, MESH_GEOMETRY, SIDES, build_tree, verify_mesh_source


class LoopSolver:
    """Solve the six Cartesian ball-center constraints of the imported URDF.

    Only MuJoCo body transforms and point Jacobians are used here. Neither the
    trigonometric inverse nor the Newton routine under test seeds these solves.
    """

    def __init__(self, model, side):
        self.model = model
        self.data = mujoco.MjData(model)
        prefixes = [f"{side}_{m}" for m in BRANCHES]
        self.rods = [model.body(p + "_rod_tip").id for p in prefixes]
        self.feet = [model.body(p + "_foot_tip").id for p in prefixes]
        self.cranks = [model.body(p + "_crank").id for p in prefixes]
        self.balls = [model.body(p + "_swivel").id for p in prefixes]
        self.q = [model.joint(f"{side}_ankle_{a}_joint").id for a in ("pitch", "roll")]
        self.m = [model.joint(p + "_motor").id for p in prefixes]
        self.passive = [model.joint(p + "_swing_" + a).id for p in prefixes for a in ("x", "y")]
        if model.nv != 8 or not np.array_equal(model.jnt_qposadr, np.arange(8)):
            raise ValueError("Expected eight one-axis joint coordinates")
        self._jac = np.empty((6, 8))
        self._work = np.empty((3, 8))
        self._residual(np.zeros(8))
        self.lengths = np.linalg.norm(
            self.data.xpos[self.rods] - self.data.xpos[self.balls], axis=1
        )

    def _residual(self, state):
        self.data.qpos[:] = state
        mujoco.mj_kinematics(self.model, self.data)
        return (self.data.xpos[self.rods] - self.data.xpos[self.feet]).ravel()

    def constraints(self):
        mujoco.mj_comPos(self.model, self.data)
        for i, (r, f) in enumerate(zip(self.rods, self.feet)):
            j = self._jac[3 * i : 3 * i + 3]
            mujoco.mj_jacBody(self.model, self.data, j, None, r)
            mujoco.mj_jacBody(self.model, self.data, self._work, None, f)
            j -= self._work
        return self._jac

    def solve(self, values, mode="ik"):
        if mode not in ("ik", "fk"):
            raise ValueError("Choose ik or fk")
        held, free = (self.q, self.m) if mode == "ik" else (self.m, self.q)
        unknown = free + self.passive
        x = np.zeros(8)
        x[held] = values
        if mode == "fk":
            # Start both rods near vertical, cancelling their parent crank rotations.
            x[self.passive[1::2]] = -x[self.m] * self.model.jnt_axis[self.m, 1]
        for _ in range(40):
            r = self._residual(x)
            norm = np.linalg.norm(r)
            if norm < 2e-14:
                return x
            delta = np.linalg.solve(self.constraints()[:, unknown], -r)
            scale = min(1.0, 0.45 / np.max(abs(delta)))
            while scale >= 1e-6:
                y = x.copy()
                y[unknown] += scale * delta
                if np.linalg.norm(self._residual(y)) < norm:
                    x = y
                    break
                scale *= 0.5
            else:
                break
        raise ValueError(f"Closure {mode} did not converge at {values}")

    def jacobian(self, state):
        self._residual(state)
        j = self.constraints()
        return np.linalg.solve(j[:, self.m + self.passive], -j[:, self.q])[:2]

    def length_errors(self, q, m):
        state = np.zeros(8)
        state[self.q], state[self.m] = q, m
        self._residual(state)
        return (
            np.linalg.norm(self.data.xpos[self.feet] - self.data.xpos[self.balls], axis=1)
            - self.lengths
        )

    def assembly(self):
        """Measure both linkages in the neutral ankle frame after URDF import."""
        zero = np.zeros(8)
        jac = self.jacobian(zero)
        origin = self.data.xanchor[self.q[0]]
        a, b, c = (
            1000 * (self.data.xpos[ids] - origin) for ids in (self.cranks, self.balls, self.feet)
        )
        crank = b - a
        return dict(
            rod_lengths_mm=(1000 * self.lengths).tolist(),
            crank_radius_mm=np.linalg.norm(crank[:, [0, 2]], axis=1).tolist(),
            crank_phase_deg=np.degrees(np.arctan2(crank[:, 2], -crank[:, 0])).tolist(),
            foot_centers_mm=c.tolist(),
            foot_transverse_spacing_mm=float(abs(c[0, 1] - c[1, 1])),
            foot_center_distance_mm=float(np.linalg.norm(c[0] - c[1])),
            zero_motor_jacobian=jac.tolist(),
        )

    def reachable(self, q):
        # B moves on a circle around the motor axis. A fixed length BC can
        # close iff it lies between the nearest and farthest points from C.
        state = np.zeros(8)
        state[self.q] = q
        self._residual(state)
        a, b, c = (self.data.xpos[idx] for idx in (self.cranks, self.balls, self.feet))
        axis = self.data.xaxis[self.m]
        center = a + axis * np.sum((b - a) * axis, axis=1, keepdims=True)
        radius = np.linalg.norm(b - center, axis=1)
        axial = np.sum((c - center) * axis, axis=1)
        radial = np.linalg.norm(c - center - axial[:, None] * axis, axis=1)
        return bool(
            np.all(
                (np.hypot(radial - radius, axial) <= self.lengths + 1e-13)
                & (self.lengths <= np.hypot(radial + radius, axial) + 1e-13)
            )
        )


def configured_models(ankle, geometry=DEFAULT_GEOMETRY):
    """Build a second, assembled fixture without touching the measured CAD baseline."""
    side = ankle.side
    fit = json.loads((FOLDER / "mesh_fit.json").read_text())
    alignment = calculate(fit["sides"][side], geometry=geometry)
    tree = ET.fromstring(build_tree(side, geometry, crank_alignment=alignment))
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / f"{side}_ankle.urdf"
        prepare_meshes(path.parent, {side: alignment})
        ET.ElementTree(tree).write(path, encoding="utf-8", xml_declaration=True)
        solver = LoopSolver(mujoco.MjModel.from_xml_path(str(path)), side)
        closed = write_closure(tree, path, side)
    if not np.allclose(1000 * solver.lengths, RODS_MM, atol=1e-9, rtol=0):
        raise ValueError("Assembled URDF does not have the specified rod lengths")
    # Test the imported mesh coordinates, not just the invisible constraint markers.
    stats = solver.assembly()
    stats.update(
        visual_offset_mm=[alignment[k]["visual_offset_mm"] for k in BRANCHES],
        visual_rotation_rad=[alignment[k]["visual_rotation_rad"] for k in BRANCHES],
        visual_max_center_error_mm=max(
            check_visual_centers(model, ankle) for model in (solver.model, closed)
        ),
    )
    return solver, closed, stats


def maximum(values):
    return float(np.max(np.abs(values)))


def grid(low, high, count):
    t = np.linspace(low, high, count)
    return np.stack(np.meshgrid(t, t), axis=-1).reshape(-1, 2)


def check_grid(solver, ankle, samples, closed=None):
    """Separate lack of reachability from actual mismatches. Never skip solver failures."""
    positions = grid(-0.8, 0.8, samples)
    valid = np.array([solver.reachable(q) for q in positions])
    for q in positions[~valid]:
        try:
            ankle.inverse(q)
        except KinematicsError as error:
            if "Unreachable" not in str(error):
                raise
        else:
            raise ValueError(f"Analytic IK accepted a pose with no closure: {q}")
    q = positions[valid]
    ik = ankle.inverse(q)
    jac = ankle.jacobian(q)
    # Reconstruct all motor and passive coordinates from independent constraints.
    states = np.stack([solver.solve(x) for x in q])
    motors = states[:, solver.m]
    reference_jac = np.stack([solver.jacobian(x) for x in states])
    length_errors = np.stack([solver.length_errors(x, u) for x, u in zip(q, ik)])
    recovered = ankle.forward(motors)
    fk = np.stack([solver.solve(m, "fk")[solver.q] for m in motors])
    if maximum(fk - q) > 1e-8:
        raise ValueError("Closed-loop FK left the assembly branch")
    # The second forward test never obtains motor inputs from inverse kinematics.
    independent = grid(-0.4, 0.4, 17)
    motor_grid_fk = np.stack([solver.solve(m, "fk")[solver.q] for m in independent])
    metrics = dict(
        grid_samples=len(valid),
        reachable=len(q),
        rejected_no_closure=int((~valid).sum()),
        ik_max_rad=maximum(ik - motors),
        fk_max_rad=maximum(fk - recovered),
        motor_grid_samples=len(independent),
        motor_grid_fk_max_rad=maximum(motor_grid_fk - ankle.forward(independent)),
        length_error_max_m=maximum(length_errors),
        jacobian_max_error=maximum(jac - reference_jac),
        peak_condition_number=float(np.max(np.linalg.cond(jac))),
    )
    if closed is not None:
        # Verify the companion MJCF actually enforces both connections. Compare
        # its six equality rows after placing it at the URDF solution.
        data = mujoco.MjData(closed)
        order = [solver.model.joint(closed.joint(i).name).id for i in range(closed.njnt)]
        peak = 0.0
        for state in states:
            data.qpos[:] = state[order]
            mujoco.mj_forward(closed, data)
            if data.nefc != 6 or np.any(data.efc_type != mujoco.mjtConstraint.mjCNSTR_EQUALITY):
                raise ValueError("Expected exactly two active point connections")
            peak = max(peak, maximum(data.efc_pos))
        metrics["mjcf_max_closure_m"] = peak
    for key, limit in (
        ("ik_max_rad", 1e-8),
        ("fk_max_rad", 1e-8),
        ("motor_grid_fk_max_rad", 1e-8),
        ("length_error_max_m", 1e-10),
        ("mjcf_max_closure_m", 1e-10),
        ("jacobian_max_error", 1e-6),
    ):
        if key in metrics and not metrics[key] <= limit:
            raise ValueError(f"Exceeded tolerance {key}={metrics[key]} > {limit}")
    return metrics, positions, valid


def compare_geometries(side, solver, configured, mesh, default, positions, cfg_ok, mesh_ok, writer):
    """Nonzero residuals here are expected when the two models disagree."""
    q = positions[cfg_ok & mesh_ok]
    m = configured.inverse(q)
    motor_error = mesh.inverse(q) - m
    rod_error = np.stack([solver.length_errors(x, u) for x, u in zip(q, m)])
    for pos, diff, dr in zip(q, motor_error, rod_error):
        writer.writerow([side, *pos, *diff, *dr])
    mesh_motor = solver.solve(default)[solver.m]
    configured_motor = configured.inverse(default)
    return dict(
        pose_rad=default.tolist(),
        configured_motor_rad=configured_motor.tolist(),
        mesh_motor_rad=mesh_motor.tolist(),
        configured_fk_from_mesh_motor_rad=configured.forward(mesh_motor).tolist(),
        configured_motor_in_mesh_rod_error_mm=(
            1000 * solver.length_errors(default, configured_motor)
        ).tolist(),
        common_poses=len(q),
        configured_only_poses=int(np.sum(cfg_ok & ~mesh_ok)),
        mesh_only_poses=int(np.sum(mesh_ok & ~cfg_ok)),
        peak_motor_difference_rad=np.max(abs(motor_error), axis=0).tolist(),
        peak_rod_error_mm=(1000 * np.max(abs(rod_error), axis=0)).tolist(),
        same_geometry=maximum(motor_error) < 1e-8,
    )


def sweep_check(geometry):
    """Use the actual PACE planning pipeline, including the band limit after IK."""
    with tempfile.TemporaryDirectory() as d:
        model, names = prepare_model(Path(d) / "fixture.xml")
        with closing(R1Simulator(model, names, threads=1, geometry=geometry)) as sim:
            plan = sim.plan(LEG_JOINTS)
            stats = {}
            for side, (ankle, ids) in sim.ankles.items():
                issued = plan[f"{side}_motor_command_rad"]
                decoded = ankle.forward(issued)
                residual = maximum(ankle.inverse(decoded) - issued)
                f = np.fft.rfftfreq(len(issued), sim.dt)
                high = maximum(np.fft.rfft(issued, axis=0)[f > 3.0]) / len(issued)
                if residual > 1e-9 or high > 1e-10:
                    raise ValueError("Ankle command sweep failed")
                stats[side] = dict(
                    frames=len(issued),
                    dt_s=sim.dt,
                    peak_motor_command_rad=np.max(abs(issued), axis=0).tolist(),
                    max_above_3hz_rad=high,
                    absolute_motor_roundtrip_error_rad=residual,
                    projection_change_rad=maximum(decoded - plan["applied_dof_pos"][:, ids]),
                    hardware_travel_checked=False,
                )
    return stats


def validate(output, samples=41):
    verify_mesh_source()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    pose = json.loads((ASSETS / "default_pose.json").read_text())
    geometries = {"configured": DEFAULT_GEOMETRY, "mesh": MESH_GEOMETRY}
    report = dict(
        hardware_validated=False,
        angle_unit="rad",
        motor_order=list(BRANCHES),
        joint_order=["pitch", "roll"],
        scope=(
            "SolidWorks assembly versus original V14 mesh. Geometric closure only. "
            "Motor directions, encoder zeros and travel are not hardware-verified."
        ),
        grid_points_per_axis=samples,
        motor_grid_range_rad=[-0.4, 0.4],
        mujoco=mujoco.__version__,
        geometry_files={k: str(path.relative_to(ASSETS.parent)) for k, path in geometries.items()},
        pace_legs_plan={k: sweep_check(path) for k, path in geometries.items()},
        sides={},
        sha256={},
    )
    files = [
        DEFAULT_GEOMETRY,
        MESH_GEOMETRY,
        FOLDER / "mesh_fit.json",
        ASSETS / "xcbot_v14.urdf",
        ASSETS / "default_pose.json",
    ]
    with (output / "geometry_difference.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "side",
                "pitch_rad",
                "roll_rad",
                "upper_mesh_minus_configured_rad",
                "lower_mesh_minus_configured_rad",
                "upper_length_error_m",
                "lower_length_error_m",
            ]
        )
        for side in SIDES:
            path = FOLDER / f"{side}_ankle.urdf"
            if path.read_bytes() != build_tree(side):
                raise ValueError(f"Stale {path}")
            files.extend([path, path.with_suffix(".xml")])
            solver = LoopSolver(mujoco.MjModel.from_xml_path(str(path)), side)
            closed = mujoco.MjModel.from_xml_path(str(path.with_suffix(".xml")))
            configured = ParallelAnkle(side, DEFAULT_GEOMETRY)
            mesh = ParallelAnkle(side, MESH_GEOMETRY)
            cfg_solver, cfg_closed, assembly = configured_models(configured)
            cfg_stats, _, cfg_ok = check_grid(cfg_solver, configured, samples, cfg_closed)
            cfg_stats.update(assembly)
            mesh_stats, positions, mesh_ok = check_grid(solver, mesh, samples, closed)
            mesh_stats.update(solver.assembly())
            default = np.array([pose[f"{side}_ankle_{axis}_joint"] for axis in ("pitch", "roll")])
            diff = compare_geometries(
                side, solver, configured, mesh, default, positions, cfg_ok, mesh_ok, writer
            )
            report["sides"][side] = dict(configured=cfg_stats, mesh=mesh_stats, comparison=diff)
            for key, stats in (("configured", cfg_stats), ("mesh", mesh_stats)):
                print(
                    f"{side} {key}: {stats['reachable']}/{len(positions)} reachable | "
                    f"IK {stats['ik_max_rad']:.3g}, FK {stats['fk_max_rad']:.3g} rad | "
                    f"independent motor inputs {stats['motor_grid_fk_max_rad']:.3g} rad"
                )
            print(
                f"{side} configured motors at default pose in V14 mesh linkage: "
                f"rod errors {np.round(diff['configured_motor_in_mesh_rod_error_mm'], 4)} mm"
            )
    for path in files:
        report["sha256"][str(path.relative_to(ASSETS.parent))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    report["numerical_tests_passed"] = True
    (output / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for key, sides in report["pace_legs_plan"].items():
        peak = max(max(item["peak_motor_command_rad"]) for item in sides.values())
        print(f"{key} PACE legs peak motor command {peak:.5f} rad. Hardware travel not verified.")
    print(f"Numerical checks passed. See {output}/validation.json for geometry differences.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for JSON and CSV")
    parser.add_argument("--samples", type=int, default=41, help="Joint grid points per axis")
    args = parser.parse_args()
    if args.samples < 3:
        parser.error("At least three samples per axis are required")
    validate(args.output, args.samples)


if __name__ == "__main__":
    main()
