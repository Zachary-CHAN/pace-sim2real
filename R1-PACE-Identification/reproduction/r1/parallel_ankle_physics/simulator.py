"""全身R1闭链仿真：只给物理电机下目标，脚踝运动由MuJoCo积分得到。"""

import copy

import mujoco
import numpy as np
from mujoco import rollout

from ..parallel_ankle.delay import delayed_commands
from ..parallel_ankle.kinematics import DEFAULT_GEOMETRY, ParallelAnkle
from ..r1_model import assembly_pose
from .model import DEFAULT_DYNAMICS, build_model


class ClosedChainSimulator:
    def __init__(
        self,
        path,
        side="left",
        geometry=DEFAULT_GEOMETRY,
        dynamics=DEFAULT_DYNAMICS,
        parameters_root=None,
        threads=2,
    ):
        self.model, self.names, self.parameters, self.cfg = build_model(
            path, geometry, dynamics, parameters_root
        )
        self.ankle = ParallelAnkle(side, geometry)
        self.sample_dt = self.cfg["sample_dt_s"]
        self.substeps = round(self.sample_dt / self.model.opt.timestep)
        self.qids = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in self.names])
        self.selected = [
            self.names.index(side + "_ankle_" + axis + "_joint") for axis in ["pitch", "roll"]
        ]
        self.motor_qids = np.array(
            [
                self.model.jnt_qposadr[self.model.joint(side + "_" + k + "_motor").id]
                for k in ["upper", "lower"]
            ]
        )
        self.motor_aids = np.array(
            [self.model.actuator("pd_" + side + "_" + k + "_motor").id for k in ["upper", "lower"]]
        )
        self.hold = assembly_pose(self.names)
        data = mujoco.MjData(self.model)
        data.qpos[self.qids] = self.hold
        mujoco.mj_forward(self.model, data)
        self.initial = np.empty(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        mujoco.mj_getState(self.model, data, self.initial, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.pool = rollout.Rollout(nthread=threads)
        self.datas = [mujoco.MjData(self.model) for _ in range(threads)]
        self.models = []

    def controls(self, dataset, delays_ms, mode="integer"):
        t = dataset["time_s"]
        if len(t) < 2 or not np.allclose(np.diff(t), self.sample_dt, atol=1e-10, rtol=0):
            raise ValueError("Sample times must be uniform and match sample_dt_s")
        if not np.allclose(dataset["motor_command_rad"][0], 0, atol=1e-10):
            raise ValueError("This excitation starts from the zero ankle assembly")
        motors = delayed_commands(t, dataset["motor_command_rad"], np.atleast_2d(delays_ms), mode)
        controls = np.zeros((*motors.shape[:2], self.model.nu))
        for i, name in enumerate(self.names):
            if "_ankle_" not in name:
                controls[:, :, self.model.actuator("pd_" + name).id] = self.hold[i]
        controls[:, :, self.motor_aids] = motors
        return np.repeat(controls, self.substeps, axis=1)

    def predict(self, dataset, delays_ms, mode="integer", full=False):
        u = self.controls(dataset, delays_ms, mode)
        batch = len(u)
        while len(self.models) < batch:
            self.models.append(copy.copy(self.model))
        initial = np.tile(self.initial, (batch, 1))
        state, _ = self.pool.rollout(self.models[:batch], self.datas, initial, u)
        # rollout保存步进后的状态；数据统一记录“下发本次指令之前”的状态。
        start = np.concatenate((initial[:, None], state[:, :-1]), axis=1)[:, :: self.substeps]
        physical = start[:, :, 1 : 1 + self.model.nq]
        if not np.isfinite(physical).all():
            raise FloatingPointError("Nonfinite closed-chain state")
        q = physical[:, :, self.qids[self.selected]]
        limits = self.ankle.limits
        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            raise FloatingPointError("Trajectory left the configured ankle range")
        m = physical[:, :, self.motor_qids]
        if full:
            return q, m, start
        return q, m

    def audit(self, states, stride=10):
        """量两端是否真的接在一起，并核对物理电机角与几何逆解是否一致。"""
        d = mujoco.MjData(self.model)
        gaps, geometry_errors, warning_counts = [], [], []
        for state in states[::stride]:
            mujoco.mj_setState(self.model, d, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
            mujoco.mj_forward(self.model, d)
            for side in ["left", "right"]:
                for motor in ["upper", "lower"]:
                    prefix = side + "_" + motor
                    gaps.append(
                        np.linalg.norm(
                            d.site(prefix + "_rod_tip").xpos - d.site(prefix + "_foot_tip").xpos
                        )
                    )
            q = d.qpos[self.qids[self.selected]]
            geometry_errors.append(np.max(np.abs(d.qpos[self.motor_qids] - self.ankle.inverse(q))))
            warning_counts.append(sum(w.number for w in d.warning))
        return {
            "max_closure_gap_m": float(max(gaps)),
            "max_motor_geometry_error_rad": float(max(geometry_errors)),
            "warnings_in_audit": int(max(warning_counts)),
            "has_direct_ankle_actuation": any(
                self.model.actuator(i).name.startswith(("pd_left_ankle_", "pd_right_ankle_"))
                for i in range(self.model.nu)
            ),
            "rigid_link_dynamics": True,
            "added_link_mass_kg": 4 * (self.cfg["crank_mass_kg"] + self.cfg["rod_mass_kg"]),
        }

    def close(self):
        self.pool.close()
