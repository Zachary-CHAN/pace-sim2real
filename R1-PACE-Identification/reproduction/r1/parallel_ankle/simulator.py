"""接入已有本地PACE/R1 MuJoCo模型，仅改变并联踝的电机指令延迟。

这是一层理想、无质量传动的运动学适配，不是补造闭链连杆动力学。
已有CMA参数仍是关节侧等效参数，不能改名当成两个物理电机的惯量/摩擦。
"""

import copy

import mujoco
import numpy as np
from mujoco import rollout

from ..r1_model import assembly_pose, load_mechanics, prepare_model
from .delay import delayed_commands


class AnkleDelaySimulator:
    def __init__(self, ankle, model_path, parameters_root=None):
        self.ankle = ankle
        self.parameters = load_mechanics(parameters_root)
        self.model, self.names = prepare_model(model_path, mechanics=self.parameters)
        self.sample_dt = self.model.opt.timestep
        self.qids = np.array([self.model.joint(n).qposadr[0] for n in self.names])
        self.aids = np.array([self.model.actuator("pd_" + n).id for n in self.names])
        self.selected = [
            self.names.index(ankle.side + "_ankle_" + axis + "_joint") for axis in ["pitch", "roll"]
        ]
        self.hold = assembly_pose(self.names)
        self.pool = rollout.Rollout(nthread=1)
        self.data = [mujoco.MjData(self.model)]
        self.models = []

    def predict(self, dataset, delays_ms, mode="integer"):
        delays = np.atleast_2d(delays_ms)
        if delays.shape[1] != 2:
            raise ValueError("Two motor delays required")
        t = dataset["time_s"]
        dt = t[1] - t[0]
        if not np.isclose(dt, self.sample_dt, atol=1e-10, rtol=1e-7):
            raise ValueError("Dataset dt must match MuJoCo dt=0.0025s")
        motor_targets = delayed_commands(t, dataset["motor_command_rad"], delays, mode)
        joint_targets = self.ankle.forward(motor_targets)
        batch, steps = joint_targets.shape[:2]
        while len(self.models) < batch:
            self.models.append(copy.copy(self.model))
        states = np.zeros((batch, mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)))
        states[:, 1 + self.qids] = self.hold
        states[:, 1 + self.qids[self.selected]] = dataset["joint_position_rad"][0]
        controls = np.broadcast_to(self.hold, (batch, steps, len(self.names))).copy()
        controls[:, :, self.selected] = joint_targets
        u = np.empty_like(controls)
        u[:, :, self.aids] = controls
        result, _ = self.pool.rollout(self.models[:batch], self.data, states, u)
        physical = np.concatenate(
            (states[:, None, 1 : 1 + self.model.nq], result[:, :-1, 1 : 1 + self.model.nq]), axis=1
        )
        q = physical[:, :, self.qids[self.selected]]
        if not np.isfinite(q).all():
            raise FloatingPointError("Nonfinite simulation")
        return q, self.ankle.inverse(q)

    def close(self):
        self.pool.close()
