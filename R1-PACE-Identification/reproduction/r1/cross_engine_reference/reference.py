"""在 Bullet 里独立组装 XCBOT 脚踝，生成封存的输入—响应记录。

注意：这是另一个物理引擎里的虚拟台架，不是实测数据，也不是“绝对真值”。
几何尺寸和 XCBOT V14 URDF 是共同的对象规格；不读取任何版本的预测曲线、MJCF、
已辨识参数或 ParallelAnkle 类。机构逆解用长度约束的数值求根重新实现。
"""

import json
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from .protocol import GEOMETRY, URDF, MOTOR, KP, KD, EFFORT, STEP_DT, SAMPLE_DT, SAMPLE_MS


def bullet_module():
    import pybullet

    return pybullet


def command_history(time_s, motors, delays_ms, dt):
    n = round(SAMPLE_DT / dt)
    if n < 1 or not np.isclose(n * dt, SAMPLE_DT) or not np.allclose(np.diff(time_s), SAMPLE_DT):
        raise ValueError("Incompatible integration and sampling periods")
    lags = np.asarray(delays_ms) / SAMPLE_MS
    if not np.allclose(np.round(lags), lags) or np.any(lags < 0):
        raise ValueError("Expected nonnegative integer sample delays")
    delayed = np.column_stack(
        [motors[np.maximum(np.arange(len(motors)) - round(d), 0), i] for i, d in enumerate(lags)]
    )
    return n, delayed


def rotation(q):
    p, r = q
    return Rotation.from_euler("y", p).as_matrix() @ Rotation.from_euler("x", r).as_matrix()


def geometry(side):
    cfg = json.loads(GEOMETRY.read_text())
    mirror = np.array([1.0, 1.0, 1.0]) if side == "left" else np.asarray(cfg["right_mirror"])
    return {k: np.asarray(cfg["left_" + k]) * mirror for k in ("A", "B0", "C0")} | {
        "directions": np.asarray(cfg["motor_directions"][side])
    }


def motor_points(g, motors):
    return np.array(
        [
            a + Rotation.from_rotvec([0.0, d * m, 0.0]).apply(b - a)
            for a, b, d, m in zip(g["A"], g["B0"], g["directions"], motors)
        ]
    )


def inverse_from_lengths(g, q, initial):
    """不复用被测版本的解析逆解：直接让两根杆的长度等于装配长度。"""
    C = (rotation(q) @ g["C0"].T).T
    lengths2 = np.sum((g["B0"] - g["C0"]) ** 2, axis=1)

    def residual(m):
        return (np.sum((motor_points(g, m) - C) ** 2, axis=1) - lengths2) / lengths2

    # 每根杆只约束自己的电机。标量括区间求根避免“从几乎为0的初值
    # 启动二维求根时，数值差分认为步长太小而停住”的问题。
    result = np.asarray(initial).copy()
    for i in range(2):

        def scalar(value):
            m = result.copy()
            m[i] = value
            return residual(m)[i]

        result[i] = brentq(scalar, initial[i] - 0.1, initial[i] + 0.1, xtol=1e-14)
    if np.max(np.abs(residual(result))) > 1e-9:
        raise ValueError("Independent length-constraint inverse kinematics did not converge")
    if np.max(np.abs(result - initial)) > 0.3:
        raise ValueError("Assembly branch jumped")
    return result


def hold_angle(name):
    if "knee" in name:
        return 0.4
    if "elbow" in name:
        return -1.2
    if "shoulder_roll" in name:
        return 0.3 if name.startswith("left") else -0.3
    if "wrist_roll" in name:
        return -0.3 if name.startswith("left") else 0.3
    return 0.0


def fixture_urdf(path, side):
    """直接读原始 URDF；把其余关节固定在统一保持角，做单脚踝台架。

    固定关节与“让其他关节靠有限 PD 保持”有区别，会在报告里单列。
    不通过任何一个候选版本的 prepare_model/build_model 来生成模型。
    """
    tree = ET.parse(URDF)
    r = tree.getroot()
    mj = r.find("mujoco")
    if mj is not None:
        r.remove(mj)
    excluded = json.loads(URDF.with_name("provenance.json").read_text())["excluded_links"]
    for j in r.findall("joint"):
        if j.find("child").get("link") in excluded:
            if j.get("type") != "fixed":
                raise ValueError("Only fixed sensor links may be omitted")
            r.remove(j)
    for link in r.findall("link"):
        if link.get("name") in excluded:
            r.remove(link)
            continue
        for tag in ("visual", "collision"):
            for item in list(link.findall(tag)):
                link.remove(item)
    for j in r.findall("joint"):
        if j.get("name") in [f"{side}_ankle_{a}_joint" for a in ("pitch", "roll")]:
            ET.SubElement(j, "dynamics", damping="0", friction="0")
            continue
        if j.get("type") != "fixed":
            ori = j.find("origin")
            q = hold_angle(j.get("name"))
            R = Rotation.from_euler("xyz", np.fromstring(ori.get("rpy", "0 0 0"), sep=" "))
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
            ori.set("rpy", " ".join(map(str, (R * Rotation.from_rotvec(axis * q)).as_euler("xyz"))))
            j.set("type", "fixed")
            for tag in ("axis", "limit", "dynamics"):
                for item in list(j.findall(tag)):
                    j.remove(item)
    tree.write(path, encoding="unicode")


def body_inertia(mass, vector, radius, rotor=0.0):
    """独立用均匀圆柱惯性；用特征分解把非对角惯性传给 Bullet。"""
    length = np.linalg.norm(vector)
    u = vector / length
    transverse = mass * (length * length / 12 + radius * radius / 4)
    axial = mass * radius * radius / 2
    inertia = transverse * np.eye(3) + (axial - transverse) * np.outer(u, u)
    # 一个物理薄盘等效转子，不能冒充完全等同 MuJoCo 的 dof_armature。
    inertia += np.diag([rotor / 2, rotor, rotor / 2])
    values, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    return values, Rotation.from_matrix(axes).as_quat()


class BulletFixture:
    def __init__(self, folder, side, dt=STEP_DT):
        self.p = p = bullet_module()
        self.client = p.connect(p.DIRECT)
        self.side, self.dt = side, dt
        self.g = g = geometry(side)
        p.setTimeStep(dt)
        p.setGravity(0, 0, -9.81)
        p.setPhysicsEngineParameter(
            numSolverIterations=200, deterministicOverlappingPairs=1, solverResidualThreshold=1e-10
        )
        path = folder / f"bullet_fixture_{side}.urdf"
        fixture_urdf(path, side)
        self.robot = p.loadURDF(str(path), useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE)
        self.joints = {
            p.getJointInfo(self.robot, i)[1].decode(): i for i in range(p.getNumJoints(self.robot))
        }
        self.jids = [self.joints[f"{side}_ankle_{a}_joint"] for a in ("pitch", "roll")]
        for i in range(p.getNumJoints(self.robot)):
            p.changeDynamics(self.robot, i, linearDamping=0, angularDamping=0, jointDamping=0)
        p.setJointMotorControlArray(self.robot, self.jids, p.VELOCITY_CONTROL, forces=[0, 0])
        foot_state = p.getLinkState(self.robot, self.jids[1], computeForwardKinematics=True)
        self.origin = np.asarray(foot_state[4])
        self.R0 = Rotation.from_quat(foot_state[5])
        self.motors = []
        self.endpoints = []
        self.constraint_ids = []
        crank_mass = MOTOR["crank_mass_kg"]
        rod_mass = MOTOR["rod_mass_kg"]
        for i in range(2):
            a, b, c = g["A"][i], g["B0"][i], g["C0"][i]
            crank_I, crank_Q = body_inertia(
                crank_mass, b - a, MOTOR["crank_radius_m"], rotor=MOTOR["motor_armature_kg_m2"]
            )
            rod_I, rod_Q = body_inertia(rod_mass, c - b, MOTOR["rod_radius_m"])
            bid = p.createMultiBody(
                baseMass=0,
                basePosition=self.origin + self.R0.apply(a),
                baseOrientation=self.R0.as_quat(),
                linkMasses=[crank_mass, rod_mass],
                linkCollisionShapeIndices=[-1, -1],
                linkVisualShapeIndices=[-1, -1],
                linkPositions=[[0, 0, 0], b - a],
                linkOrientations=[[0, 0, 0, 1]] * 2,
                linkInertialFramePositions=[(b - a) / 2, (c - b) / 2],
                linkInertialFrameOrientations=[crank_Q, rod_Q],
                linkParentIndices=[0, 1],
                linkJointTypes=[p.JOINT_REVOLUTE, p.JOINT_SPHERICAL],
                linkJointAxis=[[0, float(g["directions"][i]), 0], [0, 0, 0]],
            )
            for j, inertia in enumerate((crank_I, rod_I)):
                p.changeDynamics(
                    bid,
                    j,
                    localInertiaDiagonal=inertia,
                    linearDamping=0,
                    angularDamping=0,
                    jointDamping=0,
                )
            p.setJointMotorControl2(bid, 0, p.VELOCITY_CONTROL, force=0)
            p.setJointMotorControlMultiDof(
                bid,
                1,
                p.POSITION_CONTROL,
                targetPosition=[0, 0, 0, 1],
                positionGain=0,
                velocityGain=0,
                force=[0, 0, 0],
            )
            point = self.origin + self.R0.apply(c)
            rod_local = self.local_point(bid, 1, point)
            foot_local = self.local_point(self.robot, self.jids[1], point)
            cid = p.createConstraint(
                bid, 1, self.robot, self.jids[1], p.JOINT_POINT2POINT, [0, 0, 0], rod_local, foot_local
            )
            p.changeConstraint(cid, maxForce=1e5, erp=0.2)
            self.constraint_ids.append(cid)
            self.motors.append(bid)
            self.endpoints.append((bid, rod_local, foot_local))

    def local_point(self, body, link, world):
        # createConstraint 的点用惯性/质心坐标，不能直接塞 URDF link 坐标。
        s = self.p.getLinkState(body, link, computeForwardKinematics=True)
        return Rotation.from_quat(s[1]).inv().apply(world - np.asarray(s[0]))

    def world_point(self, body, link, local):
        s = self.p.getLinkState(body, link, computeForwardKinematics=True)
        return np.asarray(s[0]) + Rotation.from_quat(s[1]).apply(local)

    def gap(self):
        return max(
            np.linalg.norm(self.world_point(b, 1, r) - self.world_point(self.robot, self.jids[1], f))
            for b, r, f in self.endpoints
        )

    def run(self, time_s, motors, delays_ms):
        p = self.p
        n, delayed = command_history(time_s, motors, delays_ms, self.dt)
        q = np.empty_like(motors)
        actual_motor = np.empty_like(motors)
        gaps = []
        for k in range(len(time_s)):
            q[k] = [s[0] for s in p.getJointStates(self.robot, self.jids)]
            actual_motor[k] = [p.getJointState(b, 0)[0] for b in self.motors]
            if k % 10 == 0:
                gaps.append(self.gap())
            for _ in range(n):
                # 只驱动摇臂电机；脚板没有位置伺服器，传力要真的经过杆。
                for i, b in enumerate(self.motors):
                    pos, vel = p.getJointState(b, 0)[:2]
                    torque = np.clip(KP * (delayed[k, i] - pos) - KD * vel, -EFFORT, EFFORT)
                    torque -= MOTOR["motor_viscous_damping_Nm_s_rad"] * vel + MOTOR[
                        "motor_coulomb_friction_Nm"
                    ] * np.tanh(vel / 0.005)
                    p.setJointMotorControl2(b, 0, p.TORQUE_CONTROL, force=float(torque))
                states = p.getJointStates(self.robot, self.jids)
                velocities = np.array([s[1] for s in states])
                friction = np.array([0.065, 0.045]) * np.tanh(velocities / 0.005)
                damping = np.array([4.2, 3.3]) * velocities
                p.setJointMotorControlArray(
                    self.robot, self.jids, p.TORQUE_CONTROL, forces=(-friction - damping).tolist()
                )
                p.stepSimulation()
        if not np.isfinite(q).all() or np.max(np.abs(q)) > 0.65:
            raise ValueError("Reference unstable or outside declared fixture range")
        return (
            q,
            actual_motor,
            {"max_closure_gap_m": float(max(gaps)), "num_constraints": len(self.constraint_ids)},
        )

    def close(self):
        self.p.disconnect(self.client)
