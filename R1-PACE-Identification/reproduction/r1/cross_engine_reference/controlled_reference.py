"""为“只改交叉传动项”的试验，先生成两类 Bullet 记录。

一类真的是并联连杆，一类是两电机独立驱动的反向检查对象。
后者不是R1实物模型，只用于检查测试是否不管什么对象都偏爱耦合模型。
生成器不导入待比较的MuJoCo预测器。输入、参数、种子在辨识前固定。
"""

import argparse
from pathlib import Path

import numpy as np
from .protocol import MOTOR, KP, KD, EFFORT, STEP_DT, SAMPLE_DT, SAMPLE_MS, write, sha, model_hashes
from .reference import (
    BulletFixture,
    bullet_module,
    fixture_urdf,
    geometry,
    inverse_from_lengths,
    command_history,
)

from ..excitation import MAX_HZ
from .signals import KINDS, signal

SEEDS = [71, 83, 97]
OBJECTS = ["parallel_linkage", "separate_axes_control"]


def numerical_zero_jacobian(g):
    """从独立杆长求根得到零位传动比，参考生成不读取候选的解析Jacobian。"""
    h = 1e-5
    columns = []
    for axis in range(2):
        q = np.zeros(2)
        q[axis] = h
        columns.append(
            (inverse_from_lengths(g, q, np.zeros(2)) - inverse_from_lengths(g, -q, np.zeros(2)))
            / (2 * h)
        )
    return np.column_stack(columns)


class SeparateAxesFixture:
    """反向检查：电机upper仅驱动pitch，lower仅驱动roll。

    仍保留URDF中的刚体惯性耦合；只取消传动的交叉项，别把这两种耦合混为一谈。
    这里用等效理想齿轮传递电机力矩，不虚构实体并联连杆。
    """

    def __init__(self, folder, side, dt=STEP_DT):
        self.p = p = bullet_module()
        self.client = p.connect(p.DIRECT)
        self.dt = dt
        p.setTimeStep(dt)
        p.setGravity(0, 0, -9.81)
        p.setPhysicsEngineParameter(
            numSolverIterations=200, deterministicOverlappingPairs=1, solverResidualThreshold=1e-10
        )
        path = folder / f"bullet_separate_{side}.urdf"
        fixture_urdf(path, side)
        self.robot = p.loadURDF(str(path), useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE)
        names = {p.getJointInfo(self.robot, i)[1].decode(): i for i in range(p.getNumJoints(self.robot))}
        self.jids = [names[f"{side}_ankle_{axis}_joint"] for axis in ("pitch", "roll")]
        for i in range(p.getNumJoints(self.robot)):
            p.changeDynamics(self.robot, i, linearDamping=0, angularDamping=0, jointDamping=0)
        p.setJointMotorControlArray(self.robot, self.jids, p.VELOCITY_CONTROL, forces=[0, 0])
        self.T = np.diag(np.diag(numerical_zero_jacobian(geometry(side))))

    def run(self, time_s, motors, delays_ms):
        p = self.p
        n, delayed = command_history(time_s, motors, delays_ms, self.dt)
        output = np.empty_like(motors)
        for k in range(len(time_s)):
            output[k] = [s[0] for s in p.getJointStates(self.robot, self.jids)]
            for _ in range(n):
                state = p.getJointStates(self.robot, self.jids)
                q = np.asarray([s[0] for s in state])
                v = np.asarray([s[1] for s in state])
                motor_torque = np.clip(
                    KP * (delayed[k] - self.T @ q) - KD * (self.T @ v), -EFFORT, EFFORT
                )
                torque = (
                    self.T.T @ motor_torque
                    - np.array([4.2, 3.3]) * v
                    - np.array([0.065, 0.045]) * np.tanh(v / 0.005)
                )
                p.setJointMotorControlArray(
                    self.robot, self.jids, p.TORQUE_CONTROL, forces=torque.tolist()
                )
                p.stepSimulation()
        if not np.isfinite(output).all() or np.max(np.abs(output)) > 0.65:
            raise ValueError("Unstable separate-axis reference")
        return (
            output,
            output @ self.T.T,
            {
                "transmission_matrix": self.T.tolist(),
                "cross_transmission_zero": True,
                "num_parallel_constraints": 0,
            },
        )

    def close(self):
        self.p.disconnect(self.client)


def generate(out):
    out.mkdir(parents=True, exist_ok=False)
    protocol = {
        "reference_objects": OBJECTS,
        "train": ["train_chirp"],
        "holdout": KINDS[1:],
        "noise_seeds": SEEDS,
        "sample_dt_s": SAMPLE_DT,
        "max_excitation_hz": MAX_HZ,
        "physics_dt_s": STEP_DT,
        "duration_s": 4.0,
        "noise_std_rad": 0.0002,
        "viscous_joint_Nm_s_rad": [4.2, 3.3],
        "coulomb_joint_Nm": [0.065, 0.045],
        "friction_law": "tanh(v/0.005)",
        "delays_ms": {"left": [4 * SAMPLE_MS, 7 * SAMPLE_MS], "right": [7 * SAMPLE_MS, 3 * SAMPLE_MS]},
        "motor_kp": KP,
        "motor_kd": KD,
        "motor_effort_limit_Nm": EFFORT,
        "nominal_dynamics": MOTOR,
        "model_sha256": model_hashes(),
        "hardware_calibrated": False,
        "reference_engine": "Bullet",
        "candidate_models_not_imported": True,
        "input_domain": "direct motor-angle excitation; same motor commands across both reference object types and both sides",
        "input_not_generated_by_model_inverse": True,
        "negative_control": "separate_axes_control is a counterexample fixture, NOT the actual R1 parallel ankle",
        "data_purpose": "new confirmatory trajectories for a predeclared matched model ablation; simulation only",
        "sources": {
            name: sha(Path(__file__).with_name(name))
            for name in ("controlled_reference.py", "reference.py", "protocol.py", "signals.py")
        },
    }
    protocol["sources"]["excitation.py"] = sha(Path(__file__).resolve().parents[1] / "excitation.py")
    write(out / "protocol.json", protocol)
    manifest = {"protocol.json": sha(out / "protocol.json")}
    for obj in OBJECTS:
        for side in ("left", "right"):
            folder = out / obj / side
            folder.mkdir(parents=True)
            for index, kind in enumerate(KINDS):
                t, motors = signal(kind)
                if obj == "parallel_linkage":
                    fixture = BulletFixture(folder, side)
                else:
                    fixture = SeparateAxesFixture(folder, side)
                try:
                    y, physical_motor, audit = fixture.run(t, motors, protocol["delays_ms"][side])
                finally:
                    fixture.close()
                if obj == "parallel_linkage":
                    assert audit["max_closure_gap_m"] < 1e-4
                clean = folder / f"{kind}_clean.npz"
                np.savez_compressed(
                    clean, time_s=t, clean_joint_rad=y, physical_motor_rad=physical_motor
                )
                manifest[str(clean.relative_to(out))] = sha(clean)
                for seed in SEEDS:
                    rng = np.random.default_rng(
                        seed * 100003 + index * 31 + OBJECTS.index(obj) * 79 + (side == "right") * 17
                    )
                    noise = rng.normal(0, 0.0002, y.shape)
                    noise[0] = 0
                    path = folder / f"{kind}_seed{seed}.npz"
                    np.savez_compressed(
                        path, time_s=t, motor_command_rad=motors, observed_encoder_rad=y + noise
                    )
                    manifest[str(path.relative_to(out))] = sha(path)
                write(folder / f"{kind}_audit.json", audit)
                print("FROZEN_RECORD", obj, side, kind, flush=True)
            for path in folder.glob("*.urdf"):
                manifest[str(path.relative_to(out))] = sha(path)
    write(
        out / "frozen_reference_manifest.json",
        {"files": manifest, "count": len(manifest), "candidate_fitting_started": False},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    generate(a.output)
