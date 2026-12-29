"""Sync XCBOT V14 and the joint-side SuperMimic configuration without importing mjlab."""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = Path("src/mjlab/asset_zoo/robots/hnu_r1")
HEAD = ("head_roll_joint", "head_pitch_joint", "head_yaw_joint")


def config_calls(source):
    """Read configuration expressions without loading the simulator or executing Python."""
    return {
        stmt.targets[0].id: stmt.value
        for stmt in ast.parse(source).body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.Call)
    }


def actuator_groups(calls):
    """Read only the position actuators included in the active articulation."""
    articulation = {kw.arg: kw.value for kw in calls["HNU_R1_ARTICULATION"].keywords}
    for ref in articulation["actuators"].elts:
        call = calls[ref.id]
        if (
            not isinstance(call.func, ast.Name)
            or call.func.id != "BuiltinPositionActuatorCfg"
        ):
            raise ValueError(f"{ref.id}: expected BuiltinPositionActuatorCfg")
        cfg = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
        params = dict(
            kp=float(cfg["stiffness"]),
            kd=float(cfg["damping"]),
            effort=float(cfg["effort_limit"]),
            armature=float(cfg["armature"]),
        )
        if not all(math.isfinite(v) and v > 0 for v in params.values()):
            raise ValueError(f"{ref.id}: invalid actuator values {params}")
        yield cfg["target_names_expr"], params


def extract_actuators(urdf, xml, calls):
    joints = [j for j in urdf.findall("joint") if j.get("type") != "fixed"]
    if {j.get("name") for j in joints}.intersection(HEAD) != set(HEAD):
        raise ValueError("Expected three moving XCBOT head joints")
    joints = [j for j in joints if j.get("name") not in HEAD]
    hinges = [j for j in xml.iter("joint") if j.get("type") != "free"]
    names = [j.get("name") for j in joints]
    if (
        len(names) != 29
        or len(set(names)) != 29
        or names != [h.get("name") for h in hinges]
    ):
        raise ValueError(
            "Expected 29 distinct joints in the same order in URDF and mjlab XML"
        )

    groups = list(actuator_groups(calls))
    result = {}
    for name, joint, hinge in zip(names, joints, hinges):
        matches = [
            p for patterns, p in groups if any(re.fullmatch(r, name) for r in patterns)
        ]
        if len(matches) != 1:
            raise ValueError(f"{name}: expected one actuator, found {len(matches)}")
        if joint.get("type") != "revolute" or hinge.get("type", "hinge") != "hinge":
            raise ValueError(f"{name}: expected a revolute joint")
        axis = list(map(float, joint.find("axis").attrib["xyz"].split()))
        limit = joint.find("limit").attrib
        effort = float(limit["effort"])
        fields = {
            "axis": (axis, hinge.get("axis", "0 0 1")),
            "range": (
                [float(limit["lower"]), float(limit["upper"])],
                hinge.get("range"),
            ),
            "actuatorfrcrange": ([-effort, effort], hinge.get("actuatorfrcrange")),
        }
        for key, (expected, actual) in fields.items():
            if not actual or expected != list(map(float, actual.split())):
                raise ValueError(
                    f"{name}: {key} differs in URDF {expected} and mjlab XML {actual}"
                )
        if effort != matches[0]["effort"]:
            raise ValueError(
                f"{name}: actuator effort differs from URDF limit {effort}"
            )
        result[name] = matches[0]
    return result


def extract_pose(urdf, names, calls):
    """Expand the keyframe's regexes in the same order as the actuator channels."""
    keyframe = calls["HNU_R1_DEFAULT_KEYFRAME"]
    fields = {kw.arg: kw.value for kw in keyframe.keywords}
    angles = ast.literal_eval(fields["joint_pos"])
    limits = {j.get("name"): j.find("limit") for j in urdf.findall("joint")}
    pose = {}
    for name in names:
        matches = [
            value for regex, value in angles.items() if re.fullmatch(regex, name)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"{name}: expected one keyframe angle, found {len(matches)}"
            )
        angle = float(matches[0])
        limit = limits[name].attrib
        if not float(limit["lower"]) <= angle <= float(limit["upper"]):
            raise ValueError(f"{name}: keyframe angle {angle} outside URDF range")
        pose[name] = angle
    return pose


def encode(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(xcbot_root, mjlab_root):
    robot = mjlab_root / ROBOT_DIR
    model = (xcbot_root / "xcbot_v14.urdf").read_bytes()
    cfg = (robot / "hnu_r1_constants.py").read_bytes()
    mjcf = (robot / "xmls/hnu_r1.xml").read_bytes()
    urdf, xml = ET.fromstring(model), ET.fromstring(mjcf)
    if urdf.get("name") != "xcbot_v14" or xml.get("model") != "xcbot_v14":
        raise ValueError("Both model names must be xcbot_v14")

    calls = config_calls(cfg)
    actuators = extract_actuators(urdf, xml, calls)
    pose = extract_pose(urdf, actuators, calls)
    links = {link.attrib["name"] for link in urdf.findall("link")}
    excluded = links - {b.attrib["name"] for b in xml.iter("body")}
    fixed = {
        j.find("child").attrib["link"] for j in urdf.findall("joint[@type='fixed']")
    }
    if excluded != fixed:
        raise ValueError(
            f"Expected only fixed sensor links to be excluded, found {excluded}"
        )

    display = {}
    for body in xml.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("name", "").endswith("_collision"):
                name = body.attrib["name"]
                if name not in links or "mesh" in geom.attrib:
                    raise ValueError(f"{name}: expected a primitive on a URDF link")
                display.setdefault(name, []).append(geom.attrib)
    if not display:
        raise ValueError("No mjlab collision primitives found")

    files = {
        "xcbot_v14.urdf": model,
        "actuators.json": encode(actuators),
        "default_pose.json": encode(pose),
    }
    provenance = {
        "model": "xcbot_v14",
        "fixed_joints": HEAD,
        "excluded_links": sorted(excluded),
        "source_sha256": {
            "XCBOT/xcbot_v14.urdf": sha(model),
            f"mjlab_research/{ROBOT_DIR.as_posix()}/hnu_r1_constants.py": sha(cfg),
            f"mjlab_research/{ROBOT_DIR.as_posix()}/xmls/hnu_r1.xml": sha(mjcf),
        },
        "files_sha256": {name: sha(data) for name, data in files.items()},
        "display_sha256": sha(encode(display)),
    }
    files["display.json"] = encode(display)
    files["provenance.json"] = encode(provenance)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xcbot-root", type=Path, default=ROOT.parent / "XCBOT")
    parser.add_argument(
        "--mjlab-root", type=Path, default=ROOT.parent / "supermimic_ws/mjlab_research"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "reproduction/r1/assets")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare with local sources without writing",
    )
    args = parser.parse_args()
    try:
        files = snapshot(args.xcbot_root, args.mjlab_root)
    except (OSError, KeyError, ValueError, SyntaxError, ET.ParseError) as exc:
        parser.error(str(exc))

    if args.check:
        stale = [
            name
            for name, data in files.items()
            if not (args.output / name).is_file()
            or (args.output / name).read_bytes() != data
        ]
        if stale:
            parser.error("Missing or out-of-date assets: " + ", ".join(stale))
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (args.output / name).write_bytes(data)
    print(
        f"XCBOT V14: 29 joints, {'checked' if args.check else 'updated'} {args.output}"
    )


if __name__ == "__main__":
    main()
