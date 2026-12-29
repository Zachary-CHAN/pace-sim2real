"""Extract the two XCBOT V14 shanks and add kinematic parallel linkages.

The URDF cuts each loop at its foot ball. The companion MJCF reconnects the
two pairs of frames. Added inertias only make these *kinematic* fixtures loadable.
"""

import argparse
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from ..r1_model import ASSETS, provenance

FOLDER = ASSETS / "ankle"
MESH_GEOMETRY = FOLDER / "geometry.json"
BRANCHES = ("upper", "lower")
SIDES = ("left", "right")


def vec(values):
    return " ".join(f"{v:.14g}" for v in values)


def joint(robot, name, parent, child, xyz, axis=None):
    element = ET.SubElement(robot, "joint", name=name, type="continuous" if axis else "fixed")
    ET.SubElement(element, "parent", link=parent)
    ET.SubElement(element, "child", link=child)
    ET.SubElement(element, "origin", xyz=vec(xyz), rpy="0 0 0")
    if axis:
        ET.SubElement(element, "axis", xyz=vec(axis))


def segment(link, offset, radius, mass, color, *, filename=None):
    """Cylinder approximation about the link COM, in the local link frame."""
    length = np.linalg.norm(offset)
    direction = offset / length
    along = mass * radius**2 / 2
    transverse = mass * (3 * radius**2 + length**2) / 12
    tensor = transverse * np.eye(3) + (along - transverse) * np.outer(direction, direction)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=vec(offset / 2))
    ET.SubElement(inertial, "mass", value=str(mass))
    ET.SubElement(
        inertial,
        "inertia",
        **{
            "i" + a + b: f"{tensor[i, j]:.14g}"
            for i, a in enumerate("xyz")
            for j, b in enumerate("xyz")
            if j >= i
        },
    )
    visual = ET.SubElement(link, "visual")
    if filename:
        ET.SubElement(ET.SubElement(visual, "geometry"), "mesh", filename=f"meshes/{filename}")
    else:
        x, y, z = direction
        rpy = [0, math.atan2(math.hypot(x, y), z), math.atan2(y, x)]
        ET.SubElement(visual, "origin", xyz=vec(offset / 2), rpy=vec(rpy))
        ET.SubElement(
            ET.SubElement(visual, "geometry"),
            "cylinder",
            radius=str(radius),
            length=f"{length:.14g}",
        )
    ET.SubElement(
        ET.SubElement(visual, "material", name=link.get("name") + "_color"), "color", rgba=color
    )


def verify_mesh_source():
    """Check the measured axes, ball centers and hashes, including the right side."""
    fit = json.loads((FOLDER / "mesh_fit.json").read_text())
    if fit["urdf_sha256"] != hashlib.sha256((ASSETS / "xcbot_v14.urdf").read_bytes()).hexdigest():
        raise ValueError("Mesh fit belongs to a different URDF")
    for filename, expected in fit["files_sha256"].items():
        if hashlib.sha256((FOLDER / "meshes" / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Mesh mismatch: {filename}")
    cfg = json.loads(MESH_GEOMETRY.read_text())
    for side in SIDES:
        mirror = np.ones(3) if side == "left" else np.asarray(cfg["right_mirror"])
        for i, branch in enumerate(BRANCHES):
            for key, field in [("A", "left_A"), ("B", "left_B0"), ("C", "left_C0")]:
                expected = fit["sides"][side][branch][key]["nominal_mm"]
                if not np.allclose(1000 * mirror * cfg[field][i], expected, atol=1e-10, rtol=0):
                    raise ValueError(f"{side} {branch} {key} differs from measured mesh")


def build_tree(side, geometry=MESH_GEOMETRY, *, crank_alignment=None):
    """Return a tree for the original CAD files or an assembled linkage.

    For a rod-length assembly, use prepare_meshes from tools.check_ankle_rods
    alongside the tree. The 71 mm design has different ball studs from V14.
    """
    if side not in SIDES:
        raise ValueError("Expected left or right")
    provenance()
    source = ET.parse(ASSETS / "xcbot_v14.urdf").getroot()
    cfg = json.loads(Path(geometry).read_text())
    if (
        cfg["motor_order"] != list(BRANCHES)
        or cfg["joint_order"] != ["pitch", "roll"]
        or cfg["rotation"] != "Ry(pitch) @ Rx(roll)"
        or cfg["units"] != "m, rad, N m"
    ):
        raise ValueError("Incompatible linkage convention")
    dynamics = json.loads((ASSETS.parent / "parallel_ankle_physics/dynamics.json").read_text())
    robot = ET.Element("robot", name=f"xcbot_v14_{side}_ankle")
    robot.append(
        ET.Comment(" Kinematic tree. Join each *_rod_tip to *_foot_tip in the companion MJCF. ")
    )
    robot.append(
        ET.Comment(" Added rotating link inertias are illustrative. No hardware calibration. ")
    )
    mj = ET.SubElement(robot, "mujoco")
    ET.SubElement(
        mj,
        "compiler",
        strippath="false",
        discardvisual="false",
        fusestatic="false",
        balanceinertia="true",
    )
    shank = f"{side}_knee_link"
    foot = f"{side}_ankle_roll_link"
    for name in [shank, f"{side}_ankle_pitch_link", foot]:
        link = source.find(f"link[@name='{name}']")
        link.find("visual/material").set("name", name + "_color")
        robot.append(link)
    for i, axis in enumerate(("pitch", "roll")):
        j = source.find(f"joint[@name='{side}_ankle_{axis}_joint']")
        xyz = np.fromstring(j.find("origin").get("xyz"), sep=" ")
        limits = [float(j.find("limit").get(k)) for k in ("lower", "upper")]
        if (
            j.find("axis").get("xyz") != ("0 1 0", "1 0 0")[i]
            or j.find("origin").get("rpy") != "0 0 0"
            or i
            and np.any(xyz)
            or limits != cfg["joint_limits_rad"][i]
        ):
            raise ValueError(f"Unexpected {side} {axis} transform or limits")
        if i == 0:
            origin = xyz
        robot.append(j)

    mirror = np.ones(3) if side == "left" else np.asarray(cfg["right_mirror"])
    a, b, c = (np.asarray(cfg["left_" + k]) * mirror for k in ("A", "B0", "C0"))
    if "rod_lengths_m" in cfg and not np.allclose(
        np.linalg.norm(b - c, axis=1), cfg["rod_lengths_m"], rtol=0, atol=1e-12
    ):
        raise ValueError("Assembled URDF rod lengths disagree with the zero pose")
    if crank_alignment is None and "rod_lengths_m" in cfg:
        from tools.check_ankle_rods import calculate

        fit = json.loads((FOLDER / "mesh_fit.json").read_text())
        crank_alignment = calculate(fit["sides"][side], geometry=geometry)
    for i, motor in enumerate(BRANCHES):
        prefix = f"{side}_{motor}"
        crank, swivel, rod = [prefix + suffix for suffix in ("_crank", "_swivel", "_rod")]
        color = ("0.03 0.63 0.60 1", "0.98 0.40 0.08 1")[i]
        crank_link = ET.SubElement(robot, "link", name=crank)
        segment(
            crank_link,
            b[i] - a[i],
            dynamics["crank_radius_m"],
            dynamics["crank_mass_kg"],
            color,
            filename=crank + ".STL",
        )
        if crank_alignment is not None:
            # STL origin is the outer flange. Move the visual back along Y
            # and rotate it once. B0 already encodes the assembled crank angle.
            align = crank_alignment[motor]
            expected = [align[key] for key in ("A_mm", "B0_mm", "C0_mm")]
            if not np.allclose(1000 * np.array([a[i], b[i], c[i]]), expected, atol=1e-9, rtol=0):
                raise ValueError(f"{prefix} geometry disagrees with assembled crank")
            offset = np.asarray(align["visual_offset_mm"]) / 1000
            rpy = [0, align["visual_rotation_rad"], 0]
            crank_link.find("visual").insert(0, ET.Element("origin", xyz=vec(offset), rpy=vec(rpy)))
        joint(
            robot,
            prefix + "_motor",
            shank,
            crank,
            origin + a[i],
            [0, cfg["motor_directions"][side][i], 0],
        )
        # Two passive axes through B orient the rod. Spin about its length
        # has no effect on the center of the distal ball and is omitted.
        swivel_link = ET.SubElement(robot, "link", name=swivel)
        ball = ET.SubElement(swivel_link, "inertial")
        ET.SubElement(ball, "mass", value="0.001")
        ET.SubElement(
            ball, "inertia", ixx="1e-8", iyy="1e-8", izz="1e-8", ixy="0", ixz="0", iyz="0"
        )
        joint(robot, prefix + "_swing_x", crank, swivel, b[i] - a[i], [1, 0, 0])
        segment(
            ET.SubElement(robot, "link", name=rod),
            c[i] - b[i],
            dynamics["rod_radius_m"],
            dynamics["rod_mass_kg"] - 0.001,
            color,
        )
        joint(robot, prefix + "_swing_y", swivel, rod, [0, 0, 0], [0, 1, 0])
        for parent, offset, name in [(rod, c[i] - b[i], "rod_tip"), (foot, c[i], "foot_tip")]:
            # Pure reference frames. Explicit zeros prevent importers from
            # assigning a default 1 kg to each massless, fixed marker.
            marker = ET.SubElement(robot, "link", name=prefix + "_" + name)
            inertia = ET.SubElement(marker, "inertial")
            ET.SubElement(inertia, "mass", value="0")
            ET.SubElement(inertia, "inertia", ixx="0", iyy="0", izz="0", ixy="0", ixz="0", iyz="0")
            joint(robot, prefix + "_" + name + "_fixed", parent, prefix + "_" + name, offset)
    ET.indent(robot)
    return ET.tostring(robot, encoding="utf-8", xml_declaration=True) + b"\n"


def closed_xml(path, side):
    """Reuse the imported URDF transforms. Add the two missing spherical connections."""
    spec = mujoco.MjSpec.from_file(str(path))
    for geom in list(spec.geoms):
        if geom.group == 0:
            spec.delete(geom)  # The original collision STL duplicates the visual.
        else:
            geom.contype = geom.conaffinity = 0
    spec.option.gravity[:] = 0
    for motor in BRANCHES:
        key = f"{side}_{motor}"
        spec.add_equality(
            name=key + "_closure",
            type=mujoco.mjtEq.mjEQ_CONNECT,
            objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1=key + "_rod_tip",
            name2=key + "_foot_tip",
            data=[0.0] * 11,
        )
    spec.compile()
    return spec.to_xml().encode()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check files without writing")
    args = parser.parse_args(argv)
    verify_mesh_source()
    for side in SIDES:
        path = FOLDER / f"{side}_ankle.urdf"
        data = build_tree(side)
        if args.check:
            if data != path.read_bytes():
                raise ValueError(f"Stale {path}")
        else:
            path.write_bytes(data)
        xml = path.with_suffix(".xml")
        if not args.check:
            xml.write_bytes(closed_xml(path, side))
        elif xml.read_bytes() != closed_xml(path, side):
            raise ValueError(f"Stale {xml}. Rebuild with the MuJoCo version in requirements.txt.")
        model = mujoco.MjModel.from_xml_path(str(xml))
        if model.neq != 2 or model.nv != 8:
            raise ValueError(f"Bad loop topology in {xml}")
        print(f"{side}: {path}, {xml.name} ({model.nv} coordinates, {model.neq} ball connections)")


if __name__ == "__main__":
    main()
