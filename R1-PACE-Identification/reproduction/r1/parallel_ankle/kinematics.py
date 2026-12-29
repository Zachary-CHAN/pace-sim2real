"""论文闭环约束的几何实现，支持一侧的两个电机与pitch/roll之间转换。

q=[pitch,roll]，m=[upper,lower]，J=dm/dq。
因此 mdot=J*qdot，tau_joint=J.T*tau_motor。别把速度当力矩！
不把不可达、奇异或不收敛默默替换成零，避免给辨识器喂一条假的曲线。
"""

import json
from pathlib import Path

import numpy as np

DEFAULT_GEOMETRY = Path(__file__).with_name("geometry.json")
ARCHIVE_GEOMETRY = DEFAULT_GEOMETRY.parent / "reference/geometry_archive.json"
PREVIOUS_GEOMETRY = DEFAULT_GEOMETRY.parent / "reference/geometry_previous.json"
V14_RODS_GEOMETRY = DEFAULT_GEOMETRY.parent / "reference/geometry_v14_rods.json"


class KinematicsError(ValueError):
    pass


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


class ParallelAnkle:
    def __init__(self, side="left", geometry=DEFAULT_GEOMETRY):
        if side not in ("left", "right"):
            raise ValueError("side must be left/right")
        self.config = json.loads(Path(geometry).read_text())
        if (
            self.config["joint_order"] != ["pitch", "roll"]
            or self.config["motor_order"] != ["upper", "lower"]
            or self.config["rotation"] != "Ry(pitch) @ Rx(roll)"
        ):
            raise ValueError("Unsupported ankle axis, motor order or rotation convention")
        self.side = side
        mirror = np.ones(3) if side == "left" else np.asarray(self.config["right_mirror"])
        self.A = np.asarray(self.config["left_A"]) * mirror
        self.B0 = np.asarray(self.config["left_B0"]) * mirror
        self.C0 = np.asarray(self.config["left_C0"]) * mirror
        # B0 already contains the crank phase that closes both rods at q = m = 0.
        # Both the inverse and the forward Newton steps rotate from this same pose.
        self.v = self.B0 - self.A
        assembled = np.linalg.norm(self.B0 - self.C0, axis=-1)
        # Historical and mesh-only geometries infer lengths from their two ball centers.
        self.length = np.asarray(self.config.get("rod_lengths_m", assembled), dtype=float)
        if (
            self.length.shape != (2,)
            or not np.all(np.isfinite(self.length) & (self.length > 0))
            or not np.allclose(self.length, assembled, rtol=0, atol=1e-9)
        ):
            raise KinematicsError("Rod lengths do not close at the configured zero pose")
        self.directions = np.asarray(self.config["motor_directions"][side], dtype=float)
        self.limits = np.asarray(self.config["joint_limits_rad"])
        if not np.all(np.isin(self.directions, [-1, 1])):
            raise ValueError("Directions must be +/-1")
        # At q=0 the crank angle relative to B0 is zero, hence alpha +/- beta = 0.
        # Fix that sign per crank instead of choosing a new root at every pose.
        b0 = np.cross(self.v, self.C0 - self.A)[:, 1]
        if np.any(np.abs(b0) < 1e-10):
            raise KinematicsError("Singular assembly at zero")
        self._branch = -np.sign(b0)

    @staticmethod
    def _array(q):
        q = np.asarray(q, dtype=float)
        if not q.size or q.shape[-1:] != (2,) or not np.isfinite(q).all():
            raise KinematicsError("Expected finite (...,2) radians")
        return q

    def _foot_points(self, q):
        p, r = q[..., 0, None], q[..., 1, None]
        c = self.C0
        # 先绕x转roll，再绕固定y转pitch，顺序不能交换。
        x = np.broadcast_to(c[:, 0], q.shape[:-1] + (2,))
        y = np.cos(r) * c[:, 1] - np.sin(r) * c[:, 2]
        z = np.sin(r) * c[:, 1] + np.cos(r) * c[:, 2]
        return np.stack((np.cos(p) * x + np.sin(p) * z, y, -np.sin(p) * x + np.cos(p) * z), axis=-1)

    def _angles(self, q):
        """Return the assembly solution and a per-sample closure mask for Newton trials."""
        if np.any(q < self.limits[:, 0] - 1e-10) or np.any(q > self.limits[:, 1] + 1e-10):
            raise KinematicsError("Joint limit exceeded; do not extrapolate geometry")
        p = self._foot_points(q) - self.A
        v = self.v
        a = p[..., 0] * v[:, 0] + p[..., 2] * v[:, 2]
        b = p[..., 0] * v[:, 2] - p[..., 2] * v[:, 0]
        c = (
            0.5 * (np.sum(p * p, axis=-1) + np.sum(v * v, axis=-1) - self.length**2)
            - p[..., 1] * v[:, 1]
        )
        radius = np.hypot(a, b)
        reachable = np.all((radius >= 1e-12) & (np.abs(c) <= radius + 1e-12), axis=-1)
        alpha = np.arctan2(b, a)
        beta = np.arccos(np.clip(c / np.maximum(radius, 1e-12), -1.0, 1.0))
        return wrap(alpha + self._branch * beta) * self.directions, reachable

    def _check_motor(self, m):
        if np.any(np.abs(m) > np.pi):
            raise KinematicsError("Motor angle outside calibrated shaft branch")
        limits = self.config.get("motor_limits_rad")
        if limits is not None and (
            np.any(m < np.asarray(limits)[:, 0]) or np.any(m > np.asarray(limits)[:, 1])
        ):
            raise KinematicsError("Motor limit exceeded")

    def inverse(self, q):
        """关节角转两个电机角，采用包含零位的装配分支。"""
        result, reachable = self._angles(self._array(q))
        if not np.all(reachable):
            raise KinematicsError("Unreachable linkage pose")
        self._check_motor(result)
        return result

    def jacobian(self, q):
        """解析雅可比；检查传动奇异性，而不是夹紧分母假装有效。"""
        q = self._array(q)
        return self._jacobian(q, self.inverse(q))

    def _jacobian(self, q, m):
        theta = m * self.directions
        c, s = np.cos(theta), np.sin(theta)
        v = self.v
        bar = np.stack(
            (
                c * v[:, 0] + s * v[:, 2],
                np.broadcast_to(v[:, 1], theta.shape),
                -s * v[:, 0] + c * v[:, 2],
            ),
            axis=-1,
        )
        B = self.A + bar
        C = self._foot_points(q)
        rod = C - B
        denominator = np.cross(bar, rod)[..., 1]
        if np.any(np.abs(denominator) < 1e-10):
            raise KinematicsError("Inverse-kinematic singularity")
        K = np.cross(C, rod)
        pitch = q[..., 0, None]
        J = (
            np.stack((K[..., 1], K[..., 0] * np.cos(pitch) - K[..., 2] * np.sin(pitch)), axis=-1)
            / denominator[..., None]
        )
        J *= self.directions[..., None]
        if np.any(np.linalg.cond(J) > self.config["max_jacobian_condition"]):
            raise KinematicsError("Ill-conditioned transmission")
        return J

    def forward(self, m, initial=None):
        """电机反馈转关节角：Newton迭代；失败时明确报错，不输出未收敛结果。"""
        m = self._array(m)
        self._check_motor(m)
        q = (
            np.zeros_like(m)
            if initial is None
            else np.broadcast_to(self._array(initial), m.shape).copy()
        )
        predicted, reachable = self._angles(q)
        if not np.all(reachable):
            raise KinematicsError("Unreachable initial linkage pose")
        for _ in range(40):
            # Calibrated shaft angles are absolute. Wrapping would accept a
            # feedback error of an entire shaft revolution as a valid pose.
            err = predicted - m
            jacobian = self._jacobian(q, predicted)
            if np.max(np.abs(err)) < 1e-11:
                return q
            delta = np.linalg.solve(jacobian, err[..., None])[..., 0]
            scale = np.minimum(1.0, 0.15 / np.maximum(np.linalg.norm(delta, axis=-1), 1e-15))
            candidate = np.clip(q - delta * scale[..., None], self.limits[:, 0], self.limits[:, 1])
            # The URDF rectangle includes corners where the rods cannot close.
            # Backtrack just the offending trials, never alter the measured m.
            for _ in range(16):
                predicted, reachable = self._angles(candidate)
                if np.all(reachable):
                    break
                candidate = np.where(reachable[..., None], candidate, 0.5 * (candidate + q))
            else:
                raise KinematicsError("No reachable forward-kinematics step")
            q = candidate
        raise KinematicsError("Forward kinematics did not converge")

    def joint_to_motor(self, q, velocity=None, torque=None):
        q = self._array(q)
        J = self.jacobian(q)
        result = {"position": self.inverse(q)}
        if velocity is not None:
            result["velocity"] = np.einsum("...ij,...j->...i", J, self._array(velocity))
        if torque is not None:
            result["torque"] = np.linalg.solve(np.swapaxes(J, -1, -2), self._array(torque)[..., None])[
                ..., 0
            ]
        return result

    def motor_to_joint(self, m, velocity=None, torque=None):
        q = self.forward(m)
        J = self.jacobian(q)
        result = {"position": q}
        if velocity is not None:
            result["velocity"] = np.linalg.solve(J, self._array(velocity)[..., None])[..., 0]
        if torque is not None:
            result["torque"] = np.einsum("...ji,...j->...i", J, self._array(torque))
        return result
