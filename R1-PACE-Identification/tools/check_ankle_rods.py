"""Reconstruct the SolidWorks 71 mm layout and verify the two exact rod lengths.

Run as python -m tools.check_ankle_rods --output output/ankle-rods. All generated
models are written separately from the measured mesh fixture and the PACE defaults.
"""

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from reproduction.r1.parallel_ankle.kinematics import DEFAULT_GEOMETRY, ParallelAnkle
from reproduction.r1.parallel_ankle.urdf import (
    BRANCHES,
    FOLDER,
    MESH_GEOMETRY,
    SIDES,
    build_tree,
    closed_xml,
    verify_mesh_source,
)
from tools.extract_ankle_meshes import fit_radius, read_stl, write_stl

RODS_MM = (277.0, 164.5)
CRANK_MM = 55.0
# Right side, in the neutral ankle frame. A is on the shaft at B.y.
# These are the supplied SolidWorks dimensions, independent of the old V14 mesh.
RIGHT_AC_MM = {
    "upper": ([-3.0, 51.0, 276.68], [-58.0, 35.5, 0.0]),
    "lower": ([-6.0, -51.0, 163.68], [-61.0, -35.5, 0.0]),
}


def close_branch(a, b, c, length):
    """Intersect the crank circle and the rod sphere in the plane y = B.y, in mm."""
    pivot = a.copy()
    pivot[1] = b[1]
    v = (b - pivot)[[0, 2]]
    u = (c - pivot)[[0, 2]]
    distance = np.linalg.norm(u)
    radius = np.linalg.norm(v)
    projected_sq = length**2 - (b[1] - c[1]) ** 2
    if length <= 0 or projected_sq <= 0 or distance == 0 or radius == 0:
        raise ValueError("Degenerate crank circle or rod sphere")
    along = (distance**2 + radius**2 - projected_sq) / (2 * distance)
    if abs(along) >= radius:
        raise ValueError("No regular intersection for this rod length")
    unit = u / distance
    normal = np.array([-unit[1], unit[0]])
    height = np.sqrt(radius**2 - along**2)
    roots = along * unit + np.array([[-height], [height]]) * normal
    selected = roots[np.argmin(np.linalg.norm(roots - v, axis=1))]
    ball = pivot.copy()
    ball[[0, 2]] += selected
    np.testing.assert_allclose(
        [np.linalg.norm(ball - pivot), np.linalg.norm(ball - c)],
        [radius, length],
        atol=1e-10,
        rtol=0,
    )
    return pivot, ball


def phase(vector):
    """Positive about +Y, with the horizontal crank pointing along -X at zero."""
    return np.arctan2(vector[2], -vector[0])


def calculate(measurements, *, geometry=DEFAULT_GEOMETRY):
    """Solve the nearest assembly. The V14 mesh is only an appearance reference."""
    cfg = json.loads(Path(geometry).read_text())
    width = abs(np.diff(np.asarray(cfg["left_C0"])[:, 1]).item()) * 1000
    if not np.isclose(width, 71) and not np.isclose(width, 75):
        raise ValueError("Expected a 71 mm SolidWorks or a 75 mm V14 layout")
    historical = np.isclose(width, 75)
    mirror = np.array([1, np.sign(measurements["upper"]["B"]["center_mm"][1]), 1])
    result = {}
    for branch, length in zip(BRANCHES, RODS_MM):
        points = measurements[branch]
        flange, old_b, old_c = (np.array(points[k]["nominal_mm"]) for k in "ABC")
        b_fit, c_fit = (np.array(points[k]["center_mm"]) for k in "BC")
        if historical:
            a, b, c = flange, old_b, old_c
        else:
            a, c = np.array(RIGHT_AC_MM[branch]) * mirror
            b = a + [-CRANK_MM, 0, 0]
        pivot, ball = close_branch(a, b, c, length)
        theta = phase(ball - pivot)
        # Keep the old flange at its original location. Align the visual stud
        # in Y separately, then rotate it by the difference from its STL phase.
        delta = theta - phase(b_fit - flange)
        result[branch] = dict(
            v14_B_mm=b_fit.tolist(),
            v14_C_mm=c_fit.tolist(),
            v14_BC_mm=float(np.linalg.norm(b_fit - c_fit)),
            horizontal_BC_mm=float(np.linalg.norm(b - c)),
            supplied_BC_mm=length,
            A_mm=pivot.tolist(),
            B0_mm=ball.tolist(),
            C0_mm=c.tolist(),
            crank_radius_mm=np.linalg.norm(ball - pivot),
            phase_from_horizontal_deg=np.degrees(theta),
            visual_offset_mm=(flange - pivot).tolist(),
            visual_rotation_rad=delta,
            crank_stud_shift_mm=(b - old_b).tolist(),
            foot_stud_shift_mm=(c - old_c).tolist(),
        )
    return result


def _move_stud(path, center, offset):
    """Translate the exposed ball and collar of a copied V14 visual, in mm.

    The 77 ball vertices and 36 collar vertices move together. The connecting
    facets meet the original mounting face. This is a kinematic illustration,
    not the new CAD housing or a source of inertial / collision geometry.
    """
    if not np.any(offset):
        return
    faces = read_stl(path.read_bytes()).copy()
    xyz = faces["v"].astype(float) * 1000
    relative = xyz - center
    # The mounting plane is 10 mm inboard of the old ball center.
    mask = (np.hypot(relative[..., 0], relative[..., 2]) < 5.1) & (
        relative[..., 1] * np.sign(center[1]) > -9.99
    )
    if len(np.unique(xyz[mask], axis=0)) != 113:
        raise ValueError(f"Unexpected V14 stud geometry in {path.name}")
    faces["v"][mask] = (xyz[mask] + offset) / 1000
    # Only the faces joining the moved collar to its mount change shape.
    boundary = mask.any(axis=1) & ~mask.all(axis=1)
    u, v, w = faces["v"][boundary].astype(float).transpose(1, 0, 2)
    normals = np.cross(v - u, w - u)
    size = np.linalg.norm(normals, axis=1)
    if not size.size or np.any(size < 1e-15):
        raise ValueError("Invalid stud transition")
    faces["normal"][boundary] = normals / size[:, None]
    path.write_bytes(write_stl(faces))


def prepare_meshes(output, sides):
    """Create an isolated copy; never move studs in the measured assets."""
    folder = Path(output) / "meshes"
    shutil.copytree(FOLDER / "meshes", folder)
    for side, info in sides.items():
        for name in BRANCHES:
            row = info[name]
            local = np.asarray(row["v14_B_mm"]) - row["A_mm"] - row["visual_offset_mm"]
            _move_stud(
                folder / f"{side}_{name}_crank.STL", local, row["crank_stud_shift_mm"]
            )
            _move_stud(
                folder / f"{side}_ankle_roll_link.STL",
                row["v14_C_mm"],
                row["foot_stud_shift_mm"],
            )


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_closure(tree, path, side):
    """Retain the URDF translations at full precision across MJCF serialization."""
    xml = ET.fromstring(closed_xml(path, side))
    # MjSpec.to_xml rounds coordinates to six significant digits. The two
    # non-horizontal crank offsets and their rod endpoints must stay paired.
    for joint in tree.findall("joint"):
        child = joint.find("child").get("link")
        body = xml.find(f".//body[@name='{child}']")
        body.set("pos", joint.find("origin").get("xyz"))
    target = path.with_suffix(".xml")
    ET.ElementTree(xml).write(target, encoding="utf-8")
    return mujoco.MjModel.from_xml_path(str(target))


def check_visual_centers(model, ankle):
    """Re-fit all four visible studs after the engine has applied the visual transforms."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    origin = data.body(f"{ankle.side}_ankle_pitch_link").xpos
    errors = []
    for i, branch in enumerate(BRANCHES):
        for link, center in (
            (branch + "_crank", ankle.B0[i]),
            ("ankle_roll_link", ankle.C0[i]),
        ):
            mesh = model.mesh(f"{ankle.side}_{link}").id
            (geom,) = np.flatnonzero(
                (model.geom_dataid == mesh) & (model.geom_group == 1)
            )
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
            world = (
                vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            )
            points = (world - origin) * 1000
            radii = np.linalg.norm(points - center * 1000, axis=1)
            surface = np.unique(points[abs(radii - 4.7625) < 0.001], axis=0)
            if len(surface) != 77:
                raise ValueError(f"Misaligned {link} ball surface")
            measured, _ = fit_radius(surface)
            errors.append(float(np.linalg.norm(measured - center * 1000)))
    if max(errors) > 0.001:
        raise ValueError(
            "Visual ball and constraint center differ by more than 0.001 mm"
        )
    return max(errors)


def check(output):
    from reproduction.r1.parallel_ankle.validation import LoopSolver, check_grid

    verify_mesh_source()
    fit = json.loads((FOLDER / "mesh_fit.json").read_text())
    sides = {s: calculate(fit["sides"][s]) for s in SIDES}
    cfg = json.loads(MESH_GEOMETRY.read_text())
    cfg.update(
        rod_lengths_m=[length / 1000 for length in RODS_MM], verified_for_r1=False
    )
    for key in ("A", "B0", "C0"):
        left = np.array([sides["left"][k][key + "_mm"] for k in BRANCHES])
        right = np.array([sides["right"][k][key + "_mm"] for k in BRANCHES])
        np.testing.assert_allclose(
            left * cfg["right_mirror"], right, atol=1e-10, rtol=0
        )
        cfg["left_" + key] = (left / 1000).round(15).tolist()

    np.testing.assert_allclose(
        np.abs(np.diff(np.array(cfg["left_C0"]), axis=0)[0] * 1000),
        [3, 71, 0],
        atol=1e-10,
        rtol=0,
    )
    # Plans and recordings identify the geometry by its raw file hash. Verify
    # all physical fields independently, then preserve the exact file bytes.
    default = json.loads(DEFAULT_GEOMETRY.read_text())
    cfg.update(name=default["name"], source=default["source"])
    if cfg != default:
        raise ValueError(
            "Reconstructed rod assembly differs from the PACE default geometry"
        )
    output.mkdir(parents=True, exist_ok=False)
    geometry = output / "geometry.json"
    shutil.copyfile(DEFAULT_GEOMETRY, geometry)
    prepare_meshes(output, sides)
    for side in SIDES:
        ankle = ParallelAnkle(side, geometry)
        np.testing.assert_allclose(ankle.length * 1000, RODS_MM, atol=1e-9, rtol=0)
        np.testing.assert_allclose(ankle.inverse([0, 0]), 0, atol=1e-12)
        tree = ET.fromstring(build_tree(side, geometry, crank_alignment=sides[side]))
        for branch in BRANCHES:
            stats = sides[side][branch]
            print(
                f"{side} {branch}: horizontal {stats['horizontal_BC_mm']:.6f} mm, "
                f"rod {stats['supplied_BC_mm']} mm, phase {stats['phase_from_horizontal_deg']:.6f} deg"
            )

        path = output / f"{side}_ankle.urdf"
        ET.indent(tree)
        ET.ElementTree(tree).write(path, encoding="utf-8", xml_declaration=True)
        closed = write_closure(tree, path, side)
        solver = LoopSolver(mujoco.MjModel.from_xml_path(str(path)), side)
        np.testing.assert_allclose(solver.lengths * 1000, RODS_MM, atol=1e-9, rtol=0)
        sides[side]["assembly"] = solver.assembly()
        grid, _, _ = check_grid(solver, ankle, 41, closed)
        grid["visual_max_center_error_mm"] = max(
            check_visual_centers(model, ankle) for model in (solver.model, closed)
        )
        sides[side]["grid"] = grid
        sides[side]["motor_rad_at_pitch_minus_0p6_roll_zero"] = ankle.inverse(
            [-0.6, 0]
        ).tolist()
        print(
            f"{side} checked {grid['reachable']} reachable poses out of {grid['grid_samples']}"
        )
    write_json(
        output / "report.json",
        dict(
            source_urdf_sha256=fit["urdf_sha256"],
            design=cfg["name"],
            visual_source="Adapted V14 studs for visualization. No new CAD housings or inertial properties.",
            hardware_validated=False,
            sides=sides,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="A new directory for the assembly and report",
    )
    check(parser.parse_args().output)
