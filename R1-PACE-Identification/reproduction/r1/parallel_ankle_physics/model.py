"""使用所选几何配置中的 A/B/C 坐标构建 MuJoCo 有质量闭链。

先保留R1原来的pitch/roll轴和脚板惯性，再从小腿分出两个电机摇臂。
每根摇臂末端用球铰连接长杆，长杆另一端用connect约束连接脚板。
因此电机力矩必须通过杆和约束传到脚板，不能再直接驱动pitch/roll。
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from ..parallel_ankle.kinematics import DEFAULT_GEOMETRY, ParallelAnkle
from ..r1_model import load_mechanics, prepare_model

DEFAULT_DYNAMICS = Path(__file__).with_name("dynamics.json")


def vec(value):
    return " ".join(f"{float(x):.15g}" for x in value)


def build_model(path, geometry=DEFAULT_GEOMETRY, dynamics=DEFAULT_DYNAMICS, parameters_root=None):
    """生成全身R1模型，两只脚都改成电机—摇臂—连杆—脚板闭链。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    parameters = load_mechanics(parameters_root)
    _, names = prepare_model(path, mechanics=parameters)
    root = ET.parse(path).getroot()
    cfg = json.loads(Path(dynamics).read_text())
    positive = [
        "physics_dt_s",
        "sample_dt_s",
        "crank_mass_kg",
        "rod_mass_kg",
        "crank_radius_m",
        "rod_radius_m",
        "motor_armature_kg_m2",
        "motor_kp_Nm_rad",
        "motor_kd_Nm_s_rad",
        "motor_effort_limit_Nm",
        "connect_time_constant_s",
        "connect_damping_ratio",
    ]
    if any(not np.isfinite(cfg[k]) or cfg[k] <= 0 for k in positive):
        raise ValueError("Masses, dimensions, timesteps and gains must be positive")
    if cfg["collision_enabled"]:
        raise ValueError("This fixture intentionally excludes collision/contact")
    if not np.isclose(
        cfg["sample_dt_s"] / cfg["physics_dt_s"], round(cfg["sample_dt_s"] / cfg["physics_dt_s"])
    ):
        raise ValueError("sample dt must be an integer multiple of physics dt")
    option = root.find("option")
    option.set("timestep", str(cfg["physics_dt_s"]))
    option.set("iterations", "100")
    option.set("tolerance", "1e-10")
    option.set("solver", "Newton")
    option.set("jacobian", "dense")
    actuator = root.find("actuator")
    equality = ET.SubElement(root, "equality")
    for side in ["left", "right"]:
        ankle = ParallelAnkle(side, geometry)
        pitch = root.find(f".//body[@name='{side}_ankle_pitch_link']")
        foot = root.find(f".//body[@name='{side}_ankle_roll_link']")
        parent = next(b for b in root.iter("body") if pitch in list(b))
        origin = np.fromstring(pitch.get("pos", "0 0 0"), sep=" ")
        # R1这两根轴同原点，且没有初始旋转；不匹配时拒绝偷偷拼接。
        if pitch.get("quat", "1 0 0 0") != "1 0 0 0" or not np.allclose(
            np.fromstring(foot.get("pos", "0 0 0"), sep=" "), 0
        ):
            raise ValueError("Unsupported ankle frame; explicit transform required")
        for axis in ["pitch", "roll"]:
            drive = actuator.find(f"*[@name='pd_{side}_ankle_{axis}_joint']")
            if drive is None:
                raise ValueError("Missing direct ankle actuator")
            actuator.remove(drive)
        for i, motor in enumerate(["upper", "lower"]):
            prefix = f"{side}_{motor}"
            A, B, C = ankle.A[i], ankle.B0[i], ankle.C0[i]
            crank = ET.SubElement(parent, "body", name=prefix + "_crank", pos=vec(origin + A))
            ET.SubElement(
                crank,
                "joint",
                name=prefix + "_motor",
                type="hinge",
                axis=vec([0, ankle.directions[i], 0]),
                limited="false",
                armature=str(cfg["motor_armature_kg_m2"]),
                damping=str(cfg["motor_viscous_damping_Nm_s_rad"]),
                frictionloss=str(cfg["motor_coulomb_friction_Nm"]),
            )
            ET.SubElement(
                crank,
                "geom",
                type="capsule",
                fromto=vec(np.r_[np.zeros(3), B - A]),
                size=str(cfg["crank_radius_m"]),
                mass=str(cfg["crank_mass_kg"]),
                rgba=".95 .55 .15 1",
                contype="0",
                conaffinity="0",
            )
            # 球铰允许杆随脚板偏转，杆绕自身的自由转动留给物理求解器。
            rod = ET.SubElement(crank, "body", name=prefix + "_rod", pos=vec(B - A))
            ET.SubElement(
                rod,
                "joint",
                name=prefix + "_ball",
                type="ball",
                damping=str(cfg["ball_joint_damping_Nm_s_rad"]),
            )
            ET.SubElement(
                rod,
                "geom",
                type="capsule",
                fromto=vec(np.r_[np.zeros(3), C - B]),
                size=str(cfg["rod_radius_m"]),
                mass=str(cfg["rod_mass_kg"]),
                rgba=(".2 .85 .65 1" if i == 0 else ".85 .3 .55 1"),
                contype="0",
                conaffinity="0",
            )
            ET.SubElement(rod, "site", name=prefix + "_rod_tip", pos=vec(C - B), size=".008")
            ET.SubElement(foot, "site", name=prefix + "_foot_tip", pos=vec(C), size=".008")
            ET.SubElement(
                equality,
                "connect",
                name=prefix + "_closure",
                site1=prefix + "_rod_tip",
                site2=prefix + "_foot_tip",
                solref=vec([cfg["connect_time_constant_s"], cfg["connect_damping_ratio"]]),
                solimp=vec(cfg["connect_solimp"]),
            )
            kp, kd, limit = (
                cfg[k] for k in ["motor_kp_Nm_rad", "motor_kd_Nm_s_rad", "motor_effort_limit_Nm"]
            )
            ET.SubElement(
                actuator,
                "general",
                name="pd_" + prefix + "_motor",
                joint=prefix + "_motor",
                gainprm=str(kp),
                biastype="affine",
                biasprm=f"0 {-kp} {-kd}",
                forcelimited="true",
                forcerange=f"{-limit} {limit}",
            )
    ET.ElementTree(root).write(path, encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(path))
    return model, names, parameters, cfg
