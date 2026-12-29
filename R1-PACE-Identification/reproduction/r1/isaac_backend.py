"""Headless Isaac Lab / OVPhysX candidate rollouts for the XCBOT fixed fixture.

Isaac Lab 3.1 exposes native PhysX through isaaclab_ov without launching Kit.
The common URDF parser supplies the rigid bodies. Only PhysX advances the state.
"""

from contextlib import ExitStack, closing
from importlib.metadata import version
from math import ceil
from pathlib import Path

import numpy as np


def _write_fixture(path):
    """Author a collision-free USD articulation with one explicit world anchor."""
    import mujoco
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    from .r1_model import _compile_urdf, provenance

    model = _compile_urdf(provenance())
    data = mujoco.MjData(model)
    # Pure kinematics at the URDF zero configuration for USD's world transforms.
    mujoco.mj_kinematics(model, data)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = "/XCBOT"
    asset = UsdGeom.Xform.Define(stage, root).GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(asset)
    stage.SetDefaultPrim(asset)
    paths = [None] + [f"{root}/{model.body(i).name}" for i in range(1, model.nbody)]
    for i in range(1, model.nbody):
        body = UsdGeom.Xform.Define(stage, paths[i])
        body.AddTranslateOp().Set(Gf.Vec3d(*data.xpos[i].tolist()))
        body.AddOrientOp().Set(Gf.Quatf(*data.xquat[i].tolist()))
        prim = body.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(float(model.body_mass[i]))
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*model.body_ipos[i].tolist()))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*model.body_inertia[i].tolist()))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(*model.body_iquat[i].tolist()))
        prim.AddAppliedSchema("PhysxRigidBodyAPI")
        for key in ("linearDamping", "angularDamping"):
            prim.CreateAttribute(f"physxRigidBody:{key}", Sdf.ValueTypeNames.Float).Set(0.0)
        parent = model.body_parentid[i]
        if model.body_jntnum[i] == 0:
            joint = UsdPhysics.FixedJoint.Define(stage, f"{root}/fix_{model.body(i).name}")
        else:
            index = model.body_jntadr[i]
            axis = model.jnt_axis[index]
            if (
                model.body_jntnum[i] != 1
                or model.jnt_type[index] != mujoco.mjtJoint.mjJNT_HINGE
                or not np.array_equal(axis, np.eye(3)[axis.argmax()])
                or np.any(model.jnt_pos[index])
            ):
                raise ValueError(f"Unsupported joint frame on {paths[i]}")
            joint = UsdPhysics.RevoluteJoint.Define(stage, f"{root}/{model.joint(index).name}")
            joint.CreateAxisAttr("XYZ"[axis.argmax()])
            lo, hi = np.rad2deg(model.jnt_range[index])
            joint.CreateLowerLimitAttr(float(lo))
            joint.CreateUpperLimitAttr(float(hi))
        if parent:
            joint.CreateBody0Rel().SetTargets([paths[parent]])
        joint.CreateBody1Rel().SetTargets([paths[i]])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*model.body_pos[i].tolist()))
        joint.CreateLocalRot0Attr(Gf.Quatf(*model.body_quat[i].tolist()))
    if not stage.GetRootLayer().Export(str(path)):
        raise OSError(f"Cannot write XCBOT fixture to {path}")
    return float(model.body_mass.sum())


class IsaacSimulator:
    """One independent XCBOT articulation per population row, in a single PhysX scene."""

    def __init__(
        self,
        workdir: Path,
        names: list[str],
        dt: float,
        population: int,
        device: str,
        actuators: dict,
        substeps: int | None = None,
    ):
        import torch
        from isaaclab_ov.physics import OvPhysxCfg
        from isaaclab_ov.sim.views import OvPhysxView
        from isaaclab.sim import SimulationCfg, build_simulation_context

        if population < 1 or not np.isfinite(dt) or dt <= 0:
            raise ValueError("Expected positive population and simulation timestep")
        # The nominal wrist gains and small reflected inertias need a faster
        # feedback loop than 400 Hz. Keep recording and delay units unchanged.
        if substeps is None:
            substeps = ceil(dt / 0.00125)
        if not isinstance(substeps, int) or isinstance(substeps, bool) or substeps < 1:
            raise ValueError("Expected a positive integer number of PhysX substeps")
        self.substeps = substeps
        if len(names) != 29 or set(names) != set(actuators):
            raise ValueError("Expected the 29 XCBOT joints and all actuator settings")
        self.names = list(names)
        self.device = "cuda:0" if device == "cuda" else device
        self.population = population
        usd = Path(workdir).resolve() / "xcbot_physx.usda"
        usd.parent.mkdir(exist_ok=True, parents=True)
        total_mass = _write_fixture(usd)
        cfg = SimulationCfg(
            physics=OvPhysxCfg(), device=self.device, dt=dt / substeps, save_logs_to_file=False
        )
        cfg.visualizer_cfgs.headless = True
        with ExitStack() as resources:
            self._sim = resources.enter_context(build_simulation_context(sim_cfg=cfg))
            paths = [f"/World/Robot_{i}" for i in range(population)]
            for path in paths:
                self._sim.stage.DefinePrim(path, "Xform").GetReferences().AddReference(str(usd))
            self._sim.reset()
            view = OvPhysxView(
                self._sim.backend_manager.get_physx_instance(), prim_paths=paths, device=self.device
            )
            self._view = resources.enter_context(closing(view))
            self._pos = view.binding_for("articulation_dof_position")
            self._vel = view.binding_for("articulation_dof_velocity")
            self._force = view.binding_for("articulation_dof_actuation_force")
            order = list(self._pos.dof_names)
            if (
                not self._pos.is_fixed_base
                or self._pos.count != population
                or len(order) != len(names)
                or set(order) != set(names)
            ):
                raise RuntimeError(f"Unexpected PhysX articulation order or topology: {order}")
            self._to_native = [names.index(n) for n in order]
            self._to_user = [order.index(n) for n in names]
            self._armature = np.asarray([actuators[n]["armature"] for n in order], dtype=np.float32)
            self._kp, self._kd, self._limit = [
                torch.tensor([actuators[n][key] for n in order], dtype=torch.float32, device=self.device)
                for key in ("kp", "kd", "effort")
            ]
            self.info = dict(
                backend="Isaac Lab OVPhysX",
                isaaclab=version("isaaclab"),
                isaaclab_ov=version("isaaclab_ov"),
                ovphysx=version("ovphysx"),
                device=self.device,
                dt_s=dt,
                substeps=substeps,
                integration_dt_s=dt / substeps,
                population=population,
                fixed_base=True,
                contacts=False,
                mass_kg=total_mass,
                native_joint_order=order,
                drive="explicit PD on q - bias updated each substep, symmetric effort cap",
                friction_order=["static", "dynamic", "viscous"],
                delay="shared command delay in dt_s samples, prehistory holds first target",
                stability_warning=(
                    "Explicit PD may oscillate for low armature. Check wrist pitch/roll candidates below "
                    "0.0005 kg m^2 at 1.25 ms by increasing substeps. At 2.5 ms even the nominal "
                    "0.001 kg m^2 wrist can oscillate. These empirical thresholds depend on the gains and motion."
                ),
            )
            self._resources = resources.pop_all()

    def simulate(self, joints, params, targets, full=False, *, initial):
        """Sample before each recorded interval and hold its delayed target across PD substeps."""
        import torch
        import warp as wp

        params = np.asarray(params, dtype=np.float32)
        targets = np.asarray(targets, dtype=np.float32)
        initial = np.asarray(initial, dtype=np.float32)
        if (
            params.ndim != 3
            or params.shape[1] != len(joints)
            or params.shape[2] not in (5, 6)
            or not 1 <= len(params) <= self.population
            or not joints
            or len(set(joints)) != len(joints)
            or targets.ndim != 2
            or len(targets) == 0
            or targets.shape[1] != len(self.names)
            or initial.shape != (len(self.names),)
            or not all(np.isfinite(x).all() for x in (params, targets, initial))
        ):
            raise ValueError("Bad PhysX batch, target or encoder shape, or non-finite inputs")
        delays = params[:, :, 4]
        if np.any(delays < 0) or np.any(delays != np.floor(delays)) or np.any(delays != delays[:, :1]):
            raise ValueError("Expected a shared nonnegative integer command delay")
        if np.any(params[:, :, :3] < 0) or np.any((params[:, :, 5:] < 0) | (params[:, :, 5:] > 1)):
            raise ValueError("Invalid armature, friction, damping or dynamic/static ratio")

        selected = [self._to_user[self.names.index(n)] for n in joints]
        batch = len(params)
        # Fill unused rows with the first candidate so all rows get a complete reset.
        if batch < self.population:
            params = np.concatenate((params, np.repeat(params[:1], self.population - batch, axis=0)))
        shape = (self.population, len(self.names))
        armature = np.broadcast_to(self._armature, shape).copy()
        friction = np.zeros((*shape, 3), dtype=np.float32)
        bias = np.zeros(shape, dtype=np.float32)
        armature[:, selected] = params[:, :, 0]
        friction[:, selected, 0] = params[:, :, 2]
        ratio = params[:, :, 5] if params.shape[2] == 6 else 1.0
        friction[:, selected, 1] = params[:, :, 2] * ratio
        friction[:, selected, 2] = params[:, :, 1]
        bias[:, selected] = params[:, :, 3]
        # Property bindings are CPU-resident even for GPU PhysX.
        self._view.set_attribute("articulation_dof_armature", armature)
        self._view.set_attribute("articulation_dof_friction_properties", friction)
        bias = torch.as_tensor(bias, device=self.device)
        position = torch.as_tensor(initial[self._to_native], device=self.device) + bias
        velocity = torch.zeros_like(position)
        torque = torch.zeros_like(position)
        pos, vel, force = [wp.from_torch(x) for x in (position, velocity, torque)]
        self._pos.write(pos)
        self._vel.write(vel)
        commands = torch.as_tensor(targets[:, self._to_native].copy(), device=self.device)
        delay = torch.as_tensor(params[:, 0, 4], dtype=torch.long, device=self.device)
        indices = (torch.arange(len(targets), device=self.device)[:, None] - delay).clamp_min_(0)
        order = self._to_user if full else selected
        readings = position.new_empty((len(targets), batch, len(order)))
        columns = torch.tensor(order, device=self.device)
        for i in range(len(targets)):
            command = commands[indices[i]]
            for step in range(self.substeps):
                self._pos.read(pos)
                self._vel.read(vel)
                encoder = position - bias
                if step == 0:
                    readings[i] = torch.index_select(encoder[:batch], 1, columns)
                torque.copy_(self._kp * (command - encoder) - self._kd * velocity)
                torque.clamp_(-self._limit, self._limit)
                self._force.write(force)
                self._sim.step(render=False)
        result = readings.transpose(0, 1).cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("Non-finite PhysX trajectory")
        return result

    def close(self):
        self._resources.close()
